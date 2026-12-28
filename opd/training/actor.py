# Derived from RUCBM/G-OPD (Apache-2.0) for On-Policy Distillation.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 Bytedance Ltd. and/or its affiliates.
# Copyright 2022 The HuggingFace Team. All rights reserved.
# Copyright 2023-2024 SGLang Team.
# Copyright 2025 ModelBest Inc. and/or its affiliates.
from __future__ import annotations
import logging
import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor
import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_dtypes import PrecisionType
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig
from ..objectives.topk import topk_intersection_counts, topk_log_probs_from_log_probs, topk_policy_loss
import json
import os
from functools import lru_cache
from pathlib import Path

logger=logging.getLogger(__name__)


@lru_cache(maxsize=1)
def training_setting():
    path = os.environ.get("OPD_RESOLVED_CONFIG")
    return json.loads(Path(path).read_text()) if path else {}


def mean_tokens_per_rank(response_mask):
    # FSDP averages gradients across ranks, so each local sum needs the same denominator.
    count = response_mask.bool().sum()
    if not torch.distributed.is_initialized():
        return float(count.item())
    if torch.cuda.is_available():
        count = count.to(get_device_id())
    torch.distributed.all_reduce(count)
    return count.item() / torch.distributed.get_world_size()


class OPDActor(BasePPOActor):
    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer=None):
        """Use the module as a reference policy when no optimizer is supplied."""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        role = 'Ref' if actor_optimizer is None else 'Actor'
        self.use_remove_padding = self.config.get('use_remove_padding', False)
        if torch.distributed.get_rank() == 0:
            print(f'{role} use_remove_padding={self.use_remove_padding}')
        self.use_fused_kernels = self.config.get('use_fused_kernels', False)
        if torch.distributed.get_rank() == 0:
            print(f'{role} use_fused_kernels={self.use_fused_kernels}')
        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1
        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits
        self.compute_entropy_from_logits = torch.compile(entropy_from_logits, dynamic=True) if self.config.get('use_torch_compile', True) else entropy_from_logits
        self.device_name = get_device_name()
        self.param_dtype = PrecisionType.to_dtype(self.config.fsdp_config.get('dtype', 'bfloat16'))
        if self.param_dtype == torch.float16:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False, top_k: int = 0,
                             student_top_k_ids: torch.Tensor | None = None, return_topk: bool = False,
                             collect_overlap: bool = False):
        """Return response scores, optional Top-K data, and counts when requested."""
        if student_top_k_ids is not None:
            if student_top_k_ids.ndim != 3:
                raise ValueError('student_top_k_ids must have shape [batch, response, top_k]')
            top_k = int(student_top_k_ids.shape[-1])
        if collect_overlap and (student_top_k_ids is None or not return_topk):
            raise ValueError('overlap scoring requires student Top-K IDs on the same prefixes')
        if top_k < 0:
            raise ValueError('top_k cannot be negative')
        if top_k > 0 and self.use_fused_kernels:
            raise ValueError('Student Top-K distillation does not support fused actor kernels')
        if top_k > 0 and self.use_ulysses_sp:
            raise ValueError('Student Top-K distillation currently requires sequence parallel size 1')
        rank_on_logits = training_setting().get("observe_topk_overlap", False)
        response_length = micro_batch['responses'].size(-1)
        with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
            input_ids = micro_batch['input_ids']
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch['attention_mask']
            position_ids = micro_batch['position_ids']
            entropy = None
            topk_ids = None
            topk_log_probs = None
            if position_ids.dim() == 3:
                position_ids = position_ids.transpose(0, 1)
            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, 'c b s ... -> (b s) c ...'), indices).transpose(0, 1).unsqueeze(1)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), 'b s ... -> (b s) ...'), indices).transpose(0, 1)
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)
                if self.use_ulysses_sp:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(input_ids_rmpad, position_ids_rmpad=position_ids_rmpad, sp_size=self.ulysses_sequence_parallel_size)
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(input_ids_rmpad_rolled, position_ids_rmpad=None, sp_size=self.ulysses_sequence_parallel_size)
                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args['temperature'] = temperature
                    extra_args['return_dict'] = True
                output = self.actor_module(input_ids=input_ids_rmpad, attention_mask=None, position_ids=position_ids_rmpad, use_cache=False, **extra_args)
                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)
                    entropy_rmpad = output.entropy.squeeze(0)
                else:
                    logits_rmpad = output.logits.squeeze(0)
                    logits_rmpad.div_(temperature)
                    if top_k > 0:
                        all_log_probs = torch.log_softmax(logits_rmpad, dim=-1, dtype=torch.float32)
                        log_probs = torch.gather(all_log_probs, dim=-1, index=input_ids_rmpad_rolled.unsqueeze(-1)).squeeze(-1)
                        packed_target_ids = None
                        if student_top_k_ids is not None:
                            if student_top_k_ids.shape[:2] != (batch_size, response_length):
                                raise ValueError('student_top_k_ids batch/response shape does not match inputs')
                            full_target_ids = torch.zeros((batch_size, seqlen, top_k), dtype=student_top_k_ids.dtype, device=student_top_k_ids.device)
                            full_target_ids[:, -response_length - 1:-1, :] = student_top_k_ids
                            packed_target_ids = index_first_axis(rearrange(full_target_ids, 'b s k -> (b s) k'), indices)
                        topk_ids_rmpad, topk_log_probs_rmpad = topk_log_probs_from_log_probs(
                            all_log_probs, top_k=top_k, target_ids=packed_target_ids,
                            ranking_logits=logits_rmpad if rank_on_logits else None,
                        )
                        if collect_overlap:
                            teacher_ids = torch.topk(logits_rmpad, k=top_k, dim=-1).indices
                            overlap_rmpad = topk_intersection_counts(packed_target_ids, teacher_ids)
                    else:
                        log_probs = logprobs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled, inplace_backward=not calculate_entropy)
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits_rmpad)
                if self.use_ulysses_sp:
                    log_probs = gather_outputs_and_unpad(log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(entropy_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                if calculate_entropy:
                    full_entropy = pad_input(hidden_states=entropy_rmpad.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen)
                full_log_probs = pad_input(hidden_states=log_probs.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen)
                if top_k > 0:
                    full_topk_ids = pad_input(hidden_states=topk_ids_rmpad, indices=indices, batch=batch_size, seqlen=seqlen)
                    full_topk_log_probs = pad_input(hidden_states=topk_log_probs_rmpad, indices=indices, batch=batch_size, seqlen=seqlen)
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1:-1]
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1:-1]
                if top_k > 0:
                    topk_ids = full_topk_ids[:, -response_length - 1:-1, :]
                    topk_log_probs = full_topk_log_probs[:, -response_length - 1:-1, :]
                    if collect_overlap:
                        full_overlap = pad_input(hidden_states=overlap_rmpad.unsqueeze(-1), indices=indices,
                                                 batch=batch_size, seqlen=seqlen)
                        overlap_counts = full_overlap.squeeze(-1)[:, -response_length - 1:-1]
            else:
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args['temperature'] = temperature
                    extra_args['return_dict'] = True
                output = self.actor_module(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False, **extra_args)
                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1:-1]
                    entropy = output.entropy[:, -response_length - 1:-1]
                else:
                    logits = output.logits
                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1:-1, :]
                    if top_k > 0:
                        all_log_probs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
                        log_probs = torch.gather(all_log_probs, dim=-1, index=micro_batch['responses'].unsqueeze(-1)).squeeze(-1)
                        topk_ids, topk_log_probs = topk_log_probs_from_log_probs(
                            all_log_probs, top_k=top_k, target_ids=student_top_k_ids,
                            ranking_logits=logits if rank_on_logits else None,
                        )
                        if collect_overlap:
                            teacher_ids = torch.topk(logits, k=top_k, dim=-1).indices
                            overlap_counts = topk_intersection_counts(student_top_k_ids, teacher_ids)
                    else:
                        log_probs = logprobs_from_logits(logits, micro_batch['responses'])
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)
            if return_topk:
                scores = (entropy, log_probs, topk_ids, topk_log_probs)
                return (*scores, overlap_counts) if collect_overlap else scores
            return (entropy, log_probs)

    def _optimizer_step(self):
        assert self.config.grad_clip is not None
        if self.scaler is not None:
            self.scaler.unscale_(self.actor_optimizer)
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()
        if self.scaler is not None:
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        elif not torch.isfinite(grad_norm):
            print(f'WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}')
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role='dp actor', logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False, *, collect_overlap=False):
        """Score response tokens and optional student-selected Top-K candidates."""
        self.actor_module.eval()
        micro_batch_size = data.meta_info['micro_batch_size']
        temperature = data.meta_info['temperature']
        use_dynamic_bsz = data.meta_info['use_dynamic_bsz']
        top_k = int(data.meta_info.get('log_prob_top_k', 0))
        target_ids_key = str(data.meta_info.get('top_k_target_ids_key', ''))
        if target_ids_key and target_ids_key in data.batch.keys():
            top_k = int(data.batch[target_ids_key].shape[-1])
        select_keys = ['responses', 'input_ids', 'attention_mask', 'position_ids']
        if target_ids_key and target_ids_key in data.batch.keys():
            select_keys.append(target_ids_key)
        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=[])
        if use_dynamic_bsz:
            max_token_len = data.meta_info['max_token_len'] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)
        log_probs_lst = []
        entropy_lst = []
        topk_ids_lst = []
        topk_log_probs_lst = []
        overlaps = []
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            target_ids = model_inputs.get(target_ids_key) if target_ids_key else None
            with torch.no_grad():
                entropy, log_probs, topk_ids, topk_log_probs, *observation = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy,
                    top_k=top_k, student_top_k_ids=target_ids, return_topk=True,
                    collect_overlap=collect_overlap,
                )
            if collect_overlap:
                overlaps.append(observation[0])
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)
            if top_k > 0:
                topk_ids_lst.append(topk_ids)
                topk_log_probs_lst.append(topk_log_probs)
        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        topk_ids_tensor = torch.concat(topk_ids_lst, dim=0) if top_k > 0 else None
        topk_log_probs_tensor = torch.concat(topk_log_probs_lst, dim=0) if top_k > 0 else None
        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)
            if top_k > 0:
                topk_ids_tensor = restore_dynamic_batch(topk_ids_tensor, batch_idx_list)
                topk_log_probs_tensor = restore_dynamic_batch(topk_log_probs_tensor, batch_idx_list)
        scores = (log_probs, entropys, topk_ids_tensor, topk_log_probs_tensor)
        if collect_overlap:
            counts = torch.cat(overlaps)
            if use_dynamic_bsz:
                counts = restore_dynamic_batch(counts, batch_idx_list)
            return (*scores, counts)
        return scores

    def _micro_batch_policy_loss(self, inputs, temperature, on_policy):
        if training_setting().get("objective") == "full_vocabulary":
            from ..objectives.full_vocabulary import micro_batch_loss
            return micro_batch_loss(self, inputs, temperature, on_policy)
        mask=inputs["response_mask"]
        ids=inputs.get("student_top_k_ids")
        if ids is None:
            old=inputs["old_log_probs"]
            entropy,sampled=self._forward_micro_batch(inputs,temperature,calculate_entropy=self.config.entropy_coeff!=0)
            current=sampled
        else:
            old=inputs["student_top_k_log_probs"]
            entropy,sampled,_,current=self._forward_micro_batch(inputs,temperature,calculate_entropy=self.config.entropy_coeff!=0,top_k=int(ids.shape[-1]),student_top_k_ids=ids,return_topk=True)
        if not (hasattr(self.config,"use_rollout_log_probs") and self.config.use_rollout_log_probs) and on_policy:
            old=current.detach()
        if "opd_teacher_advantages" not in inputs:
            raise RuntimeError("OPD coefficients were not frozen on the complete rollout")
        advantages=inputs["opd_teacher_advantages"]
        if ids is not None:
            if inputs.get("rollout_is_weights") is not None:
                raise ValueError("Top-K OPD disables sampled-token rollout correction")
            pg,upper,kl,lower=topk_policy_loss(old_log_prob=old,log_prob=current,advantages=advantages,
                response_mask=mask,cliprange=self.config.clip_ratio,cliprange_low=self.config.clip_ratio_low,
                cliprange_high=self.config.clip_ratio_high,clip_ratio_c=self.config.clip_ratio_c,
                loss_agg_mode=self.config.loss_agg_mode)
            metrics={"actor/pg_clipfrac":upper.detach().item(),"actor/ppo_kl":kl.detach().item(),
                     "actor/pg_clipfrac_lower":lower.detach().item()}
        else:
            loss_fn=get_policy_loss_fn(self.config.policy_loss.get("loss_mode","vanilla"))
            pg,metrics=loss_fn(old_log_prob=old,log_prob=current,advantages=advantages,response_mask=mask,loss_agg_mode=self.config.loss_agg_mode,config=self.config,rollout_is_weights=inputs.get("rollout_is_weights"))
        loss=pg
        if self.config.entropy_coeff!=0:
            loss=loss-self.config.entropy_coeff*agg_loss(loss_mat=entropy,loss_mask=mask,loss_agg_mode=self.config.loss_agg_mode)
        if self.config.use_kl_loss:
            kl=agg_loss(loss_mat=kl_penalty(sampled,inputs["ref_log_prob"],self.config.kl_loss_type),loss_mask=mask,loss_agg_mode=self.config.loss_agg_mode)
            loss=loss+self.config.kl_loss_coef*kl
            metrics["actor/kl_loss"]=kl.detach().item()
        return loss,pg,metrics

    @GPUMemoryLogger(role="opd actor",logger=logger)
    def update_policy(self,data):
        self.actor_module.train()
        keys=["responses","response_mask","input_ids","attention_mask","position_ids","old_log_probs","advantages"]
        optional=["ref_log_prob","rollout_is_weights","rollout_log_probs","opd_teacher_advantages","student_top_k_ids","student_top_k_log_probs"]
        keys.extend(key for key in optional if key in data.batch)
        data=data.select(batch_keys=keys,non_tensor_batch_keys=[])
        batches=data.split(self.config.ppo_mini_batch_size)
        on_policy=len(batches)==1 and self.config.ppo_epochs==1
        metrics={}
        observation = training_setting().get("observe_gradients")
        is_full_vocab = training_setting().get("objective") == "full_vocabulary"
        chunks = []
        for epoch in range(self.config.ppo_epochs):
            for batch_index, batch in enumerate(batches):
                if self.config.loss_agg_mode == "token-mean":
                    minibatch_valid_tokens = mean_tokens_per_rank(batch.batch["response_mask"])
                if self.config.use_dynamic_bsz:
                    micros,_=prepare_dynamic_batch(batch,max_token_len=self.config.ppo_max_token_len_per_gpu*self.ulysses_sequence_parallel_size)
                else:
                    self.gradient_accumulation=self.config.ppo_mini_batch_size//self.config.ppo_micro_batch_size_per_gpu
                    micros=batch.split(self.config.ppo_micro_batch_size_per_gpu)
                self.actor_optimizer.zero_grad()
                observer = None
                if observation:
                    from ..diagnostics.gradients import GradientObserver
                    observer = GradientObserver(self, observation)
                has_active_advantages = is_full_vocab
                for micro in micros:
                    micro = micro.to(get_device_id())
                    inputs = {**micro.batch, **micro.non_tensor_batch}
                    if self.config.loss_agg_mode == "token-mean":
                        micro_valid_tokens = float(inputs["response_mask"].bool().sum().item())
                        factor = (micro_valid_tokens / minibatch_valid_tokens) if minibatch_valid_tokens > 0 else 0.0
                    else:
                        factor=inputs["response_mask"].shape[0]/self.config.ppo_mini_batch_size if self.config.use_dynamic_bsz else 1/self.gradient_accumulation
                    if not has_active_advantages and "opd_teacher_advantages" in inputs:
                        adv = inputs["opd_teacher_advantages"]
                        mask = inputs["response_mask"].bool()
                        active_mask = mask.unsqueeze(-1) if adv.ndim == 3 else mask
                        if (adv.ne(0) & active_mask).any().item():
                            has_active_advantages = True
                    if is_full_vocab:
                        inputs.update(opd_step=data.meta_info.get("opd_trainer_step", 0), opd_chunks=chunks)
                    loss,pg,values=self._micro_batch_policy_loss(inputs,data.meta_info["temperature"],on_policy)
                    scaled=loss*factor
                    (self.scaler.scale(scaled) if self.scaler is not None else scaled).backward()
                    if observer is not None:
                        observer.after_backward(inputs["response_mask"].device)
                    values["actor/pg_loss"]=pg.detach().item()*factor
                    append_to_dict(metrics,values)
                if observer is not None:
                    observer.write(os.environ["OPD_METADATA_ROOT"], data.meta_info["opd_trainer_step"],
                                   epoch * len(batches) + batch_index)
                if chunks:
                    from ..config import write_json
                    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                    path = Path(os.environ["OPD_METADATA_ROOT"]) / "coefficients"
                    write_json(path / f"step_{inputs['opd_step']:08d}_rank_{rank}.json", chunks)
                before=[p.detach().clone() for p in self.actor_module.parameters() if p.requires_grad]
                norm=self._optimizer_step()
                change=torch.zeros((),dtype=torch.float64,device=get_device_id())
                for old,p in zip(before,(p for p in self.actor_module.parameters() if p.requires_grad)):
                    change+=((p.detach()-old).double().square()).sum()
                active_flag = torch.tensor(1 if has_active_advantages else 0, dtype=torch.int64, device=get_device_id())
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(change)
                    torch.distributed.all_reduce(active_flag)
                has_active = active_flag.item() > 0
                finite = bool(torch.isfinite(norm).item()) and bool(torch.isfinite(change).item())
                succeeded = finite and (change.item() > 0 or not has_active)
                append_to_dict(metrics,{
                    "actor/grad_norm":norm.detach().item(),
                    "opd/update_norm":change.sqrt().item(),
                    "opd/update_succeeded":float(succeeded),
                    "opd/zero_advantage_minibatch":float(not has_active),
                })
                if not succeeded:
                    raise RuntimeError("OPD optimizer update was nonfinite or zero")
        self.actor_optimizer.zero_grad()
        return metrics
