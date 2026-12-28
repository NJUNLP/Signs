"""Full-vocabulary reverse KL and its one-update sign/magnitude intervention."""

from __future__ import annotations

import torch


class _VocabularyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, sign_teacher, magnitude_teacher, valid, temperature, chunk, transform):
        if (student.ndim != 2 or valid.shape != student.shape[:1] or
                any(t.ndim != 2 or t.shape[0] != student.shape[0] or
                    t.shape[-1] < student.shape[-1] for t in (sign_teacher, magnitude_teacher))):
            raise ValueError("full-vocabulary OPD requires aligned logits and teacher support")
        dtype = torch.float64 if student.dtype == torch.float64 else torch.float32
        losses = torch.zeros(student.shape[0], dtype=dtype, device=student.device)
        gradient = torch.zeros_like(student)
        width = student.shape[-1]
        for rows in valid.nonzero(as_tuple=True)[0].split(chunk):
            if not rows.numel():
                continue
            log_p = (student[rows].to(dtype) / temperature).log_softmax(-1)
            # Normalize each teacher over its complete vocabulary.
            log_sign = sign_teacher[rows].to(dtype).log_softmax(-1)[:, :width]
            log_magnitude = None
            if sign_teacher is not magnitude_teacher:
                log_magnitude = magnitude_teacher[rows].to(dtype).log_softmax(-1)[:, :width]
            if transform is not None:
                gap = transform(log_p, log_sign, log_magnitude)
            else:
                gap = log_sign - log_p
                if log_magnitude is not None:
                    gap = gap.sign() * (log_magnitude - log_p).abs()
            p = log_p.exp()
            mean = (p * gap).sum(-1)
            losses[rows] = -mean
            gradient[rows] = (-(p / temperature) * (gap - mean[:, None])).to(student.dtype)
        if not torch.isfinite(losses).all() or not torch.isfinite(gradient).all():
            raise ValueError("nonfinite full-vocabulary loss or gradient")
        ctx.save_for_backward(gradient)
        return losses

    @staticmethod
    def backward(ctx, upstream):
        (gradient,) = ctx.saved_tensors
        return gradient * upstream[:, None], None, None, None, None, None, None


def vocabulary_loss(student, sign_teacher, magnitude_teacher, valid, temperature=1.0, chunk=128, *, transform=None):
    """Exact RKL when sources agree, detached sign/magnitude surrogate otherwise."""
    if temperature <= 0 or chunk < 1 or valid.dtype != torch.bool:
        raise ValueError("expected a boolean mask, positive temperature and positive chunk size")
    sign = sign_teacher.detach()
    magnitude = sign if magnitude_teacher is sign_teacher else magnitude_teacher.detach()
    return _VocabularyLoss.apply(student, sign, magnitude, valid, temperature, chunk, transform)


# The backend places the reference and actor workers in one Ray process per rank.
_reference = None


def register_reference(worker):
    global _reference
    _reference = worker


def micro_batch_loss(actor, inputs, temperature, on_policy):
    from verl.trainer.ppo.core_algos import agg_loss
    from verl.utils.fsdp_utils import fsdp_version

    if (not on_policy or actor.config.ppo_epochs != 1 or actor.config.entropy_coeff != 0 or
            actor.config.use_kl_loss or actor.use_fused_kernels or actor.use_ulysses_sp or
            not actor.use_remove_padding or "rollout_is_weights" in inputs):
        raise ValueError("full-vocabulary OPD requires one on-policy update with unfused packed logits")
    if _reference is None:
        raise RuntimeError("full-vocabulary OPD requires the colocated reference worker")
    if any((isinstance(m, torch.nn.Dropout) and m.p) or getattr(m, "attention_dropout", 0)
           for m in actor.actor_module.modules()):
        raise ValueError("dropout is incompatible with the full-vocabulary on-policy objective")

    ids, attention, positions = (inputs[k] for k in ("input_ids", "attention_mask", "position_ids"))
    response_mask = inputs["response_mask"]
    response_length = response_mask.shape[-1]
    if positions.shape != ids.shape or response_length >= ids.shape[-1]:
        raise ValueError("expected text-only positions and a prompt token before each response")
    indices = attention.reshape(-1).bool().nonzero(as_tuple=True)[0]
    prediction_mask = torch.zeros_like(attention, dtype=torch.bool)
    prediction_mask[:, -response_length - 1:-1] = response_mask.bool()
    if (prediction_mask & ~attention.bool()).any():
        raise ValueError("valid response prediction falls on padding")
    kwargs = dict(input_ids=ids.reshape(-1)[indices].unsqueeze(0),
                  position_ids=positions.reshape(-1)[indices].unsqueeze(0),
                  attention_mask=None, use_cache=False)

    def score(module):
        module.eval()
        with torch.no_grad(), torch.autocast(device_type=actor.device_name, dtype=torch.bfloat16):
            logits = module(**kwargs).logits.squeeze(0)
        if _reference.world_size > 1:
            if fsdp_version(module) == 1:
                module._handle.reshard(True)
            elif fsdp_version(module) == 2:
                module.reshard()
        return logits

    from ..training.actor import training_setting
    sign = score(_reference.ref_policy.actor_module)
    setting = training_setting()
    sources = setting["coefficient_sources"]
    transform = None
    if ":" in setting.get("transform", {}).get("name", ""):
        from .transforms import transform_candidates

        def transform(student_lp, teacher_lp, reference_lp):
            if setting.get("observer_teacher") and reference_lp is None:
                reference_lp = teacher_lp
            gap, result = transform_candidates(setting, student_lp, teacher_lp, reference_lp, inputs["opd_step"])
            inputs["opd_chunks"].append(result.audit)
            return gap
    magnitude = sign
    if ((transform or sources["sign_model"] != sources["magnitude_model"]) and
            setting["paths"]["teacher"] != setting["paths"]["second_teacher"]):
        if _reference.base_ref_policy is None:
            raise RuntimeError("full-vocabulary sign swap requires the configured magnitude teacher")
        magnitude = score(_reference.base_ref_policy.actor_module)
    with torch.autocast(device_type=actor.device_name, dtype=torch.bfloat16):
        student = actor.actor_module(**kwargs).logits.squeeze(0)
    packed = vocabulary_loss(student, sign, magnitude, prediction_mask.flatten()[indices], temperature,
                             transform=transform)
    token_loss = packed.new_zeros(ids.numel()).scatter(0, indices, packed).reshape_as(ids)
    loss = agg_loss(token_loss[:, -response_length - 1:-1], response_mask, actor.config.loss_agg_mode)
    return loss, loss, {"actor/full_vocabulary_loss": loss.detach().item()}
