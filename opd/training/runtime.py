"""OPD-only TaskRunner: freeze coefficients before actor partitioning."""
from __future__ import annotations

import json
import os
from pathlib import Path
from functools import wraps


def install_driver_hooks():
    import numpy as np
    import torch
    from verl.trainer import main_ppo
    from verl.trainer.ppo import ray_trainer
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.trainer.ppo.core_algos import register_adv_est
    from ..diagnostics.tokens import summarize_dual_teacher_advantages, summarize_rl_shift
    from ..objectives.sampled import rollout_batch_sha256, sampled_token_coefficients
    from ..objectives.topk import student_topk_advantages, summarize_topk_overlap
    from ..objectives.transforms import RolloutLogProbs, apply_transform, transform_candidates
    from ..probe import PROBE_SPEC_KEYS, ProbeSpec, run_probe, run_probe_topk

    if getattr(RayPPOTrainer, "_opd_driver_hooks_installed", False):
        return
    original = RayPPOTrainer.init_workers
    # OPD always scores a teacher, including when the optional KL penalty is
    # disabled. Upstream otherwise creates a reference worker only for KL.
    main_ppo.need_reference_policy = lambda config: True
    ray_trainer.need_reference_policy = lambda config: True

    @register_adv_est("opd")
    def placeholder(token_level_rewards, response_mask, **kwargs):
        # The exact detached OPD coefficient is installed at the whole-batch
        # actor boundary. No outcome reward or group-based estimator is used.
        zero = torch.zeros_like(token_level_rewards)
        return zero, zero

    @wraps(original)
    def init_workers(self):
        # The pinned trainer otherwise re-renders prompts with the primary
        # teacher's template whenever a reference model path is configured.
        self.use_ref_retokenization = False
        result = original(self)
        actor_update = self.actor_rollout_wg.update_actor
        setting = json.loads(Path(os.environ["OPD_RESOLVED_CONFIG"]).read_text())
        # Workers already initialized the optimizer with the full schedule.
        if "stop_at" in setting:
            self.total_training_steps = setting["stop_at"]
        output = Path(os.environ["OPD_METADATA_ROOT"]) / "coefficients"
        output.mkdir(parents=True, exist_ok=True)

        def update(data):
            step = int(self.global_steps)
            kind = setting["objective"]
            top_k = setting["top_k"]
            overlap = None
            metrics = {}
            audit = {}
            batch = data.batch
            distinct_teachers = setting["paths"]["teacher"] != setting["paths"]["second_teacher"]
            sources = setting["coefficient_sources"]
            use_sign_swap = distinct_teachers and sources.get("sign_model") != sources.get("magnitude_model")
            secondary_key = "secondary_on_student_log_probs" if top_k != 0 else "base_ref_log_prob"
            if kind != "full_vocabulary" and distinct_teachers and secondary_key not in batch:
                scorer = self.actor_rollout_wg if self.ref_in_actor else self.ref_policy_wg
                data = data.union(scorer.compute_base_ref_log_prob(data))
                batch = data.batch
            elif setting.get("observer_teacher") and not distinct_teachers:
                # The same-teacher control has an exactly known second score.
                batch["base_ref_log_prob"] = batch["ref_log_prob"]
                if top_k:
                    batch["secondary_on_student_log_probs"] = batch["teacher_on_student_log_probs"]
            if setting["paths"].get("base_policy") and "base_log_prob" not in batch:
                data = data.union(self.actor_rollout_wg.compute_base_log_prob(data))
                batch = data.batch
            probe = setting.get("probe")
            transform = setting.get("transform")

            def fp32(value):
                return value.detach().float().cpu().numpy()

            if top_k != 0:
                secondary_lp = batch[secondary_key] if use_sign_swap else None
                if probe:
                    spec = ProbeSpec.from_dict({k: v for k, v in probe.items() if k in PROBE_SPEC_KEYS})
                    identity = rollout_batch_sha256(batch["input_ids"], batch["attention_mask"])
                    weights, signs, audit = run_probe_topk(
                        batch["student_top_k_log_probs"], batch["teacher_on_student_log_probs"],
                        batch["response_mask"], spec, magnitude_log_probs=secondary_lp,
                        seed=setting["intervention_seed"] + setting["seed"], step=step,
                        batch_identity=identity,
                    )
                    audit.update(probe=probe, rollout_batch_sha256=identity)
                    if signs is not None:
                        batch["opd_direction_flip_sign"] = signs
                        metrics = {f"probe/{key}": float(audit[key]) for key in (
                            "configured_ratio", "realized_flip_fraction",
                            "flipped_position_count", "active_position_count")}
                    else:
                        metrics = {f"probe/{key}": float(audit[key]) for key in (
                            "valid_token_count", "active_candidate_count", "masked_candidate_count")}
                elif transform and ":" in transform["name"]:
                    valid = batch["response_mask"].bool()
                    student = batch["student_top_k_log_probs"].float()
                    identity = rollout_batch_sha256(batch["input_ids"], batch["attention_mask"])
                    gap, result = transform_candidates(
                        setting, student[valid], batch["teacher_on_student_log_probs"][valid],
                        batch[secondary_key][valid] if secondary_key in batch else None, step,
                        ids=batch["student_top_k_ids"][valid], identity=identity,
                    )
                    weights = torch.zeros_like(student)
                    weights[valid] = gap * student[valid].softmax(-1)
                    if result.target_mask is not None:
                        target = torch.zeros_like(student, dtype=torch.bool)
                        target[valid] = torch.from_numpy(result.target_mask).to(student.device)
                        batch["probe_target"] = target
                    audit = {**result.audit, "transform": transform, "rollout_batch_sha256": identity}
                else:
                    weights = student_topk_advantages(
                        batch["student_top_k_log_probs"], batch["teacher_on_student_log_probs"],
                        secondary_lp, sign_operation="keep",
                    )
                batch["opd_teacher_advantages"] = weights
            elif kind == "full_vocabulary":
                # Vocabulary-sized teacher logits stay within the actor microbatch.
                audit["coefficient_scope"] = "actor_microbatch"
                if transform:
                    audit["transform"] = transform
                    audit["rollout_batch_sha256"] = rollout_batch_sha256(batch["input_ids"], batch["attention_mask"])
            elif probe:
                spec = ProbeSpec.from_dict({k: v for k, v in probe.items() if k in PROBE_SPEC_KEYS})
                identity = rollout_batch_sha256(batch["input_ids"], batch["attention_mask"])
                probe_result = run_probe(
                    fp32(batch["old_log_probs"]), fp32(batch["ref_log_prob"]),
                    fp32(batch.get("base_ref_log_prob", batch["ref_log_prob"])),
                    batch["response_mask"].detach().cpu().numpy(),
                    spec,
                    base_policy=fp32(batch["base_log_prob"]) if "base_log_prob" in batch else None,
                    student_entropy=fp32(batch["entropys"]) if "entropys" in batch else None,
                    seed=setting["intervention_seed"] + setting["seed"],
                    step=step, batch_identity=identity,
                    log_prob_floor=setting["log_prob_floor"],
                    advantage_clip=tuple(setting["advantage_clip"]),
                )
                batch["opd_teacher_advantages"] = torch.from_numpy(probe_result.coefficients).to(batch["old_log_probs"].device)
                batch["probe_target"] = torch.from_numpy(probe_result.target).to(batch["response_mask"].device)
                audit = {**probe_result.audit, "probe": probe, "rollout_batch_sha256": identity}
                metrics = {f"probe/{key}": float(audit[key]) for key in (
                    "valid_token_count", "target_token_count", "changed_token_count", "masked_token_count")}
            elif transform and transform["name"] not in ("standard", "sign_swap"):
                identity = rollout_batch_sha256(batch["input_ids"], batch["attention_mask"])
                rollout = RolloutLogProbs(
                    student=fp32(batch["old_log_probs"]),
                    teacher=fp32(batch["ref_log_prob"]),
                    valid_mask=batch["response_mask"].detach().cpu().numpy(),
                    reference=fp32(batch["base_ref_log_prob"]) if "base_ref_log_prob" in batch else None,
                    base_policy=fp32(batch["base_log_prob"]) if "base_log_prob" in batch else None,
                    student_entropy=fp32(batch["entropys"]) if "entropys" in batch else None,
                    step=step,
                    seed=setting["intervention_seed"] + setting["seed"],
                    batch_identity=identity,
                    log_prob_floor=setting["log_prob_floor"],
                    advantage_clip=tuple(setting["advantage_clip"]),
                )
                transformed = apply_transform(transform, rollout)
                batch["opd_teacher_advantages"] = torch.from_numpy(transformed.advantages).to(batch["old_log_probs"].device)
                if transformed.target_mask is not None:
                    batch["probe_target"] = torch.from_numpy(transformed.target_mask).to(batch["response_mask"].device)
                audit = {**transformed.audit, "transform": transform, "rollout_batch_sha256": identity}
                metrics = {f"opd/{key}": float(audit[key])
                           for key in ("reward_mean", "reward_abs_mean", "reward_rms", "masked_token_count")}
            else:
                coefficient, audit = sampled_token_coefficients(
                    batch["old_log_probs"], batch["ref_log_prob"], batch["response_mask"],
                    magnitude_teacher=batch["base_ref_log_prob"] if use_sign_swap else None,
                    log_prob_floor=setting["log_prob_floor"], advantage_clip=setting["advantage_clip"],
                )
                batch["opd_teacher_advantages"] = coefficient
                audit["rollout_batch_sha256"] = rollout_batch_sha256(batch["input_ids"], batch["attention_mask"])
                metrics = {f"opd/{key}": audit[key]
                           for key in ("reward_mean", "reward_abs_mean", "reward_rms")}
                if transform:
                    # The named controls must match the native estimator's subtraction
                    # precision, including workers that return bf16 log probabilities.
                    audit.update(transform=transform, transform_name=transform["name"],
                                 transform_params=transform["params"])
                    metrics["opd/masked_token_count"] = audit["masked_token_count"]
            if kind != "full_vocabulary" and (distinct_teachers or setting.get("observer_teacher")):
                # Sampled positions have the same diagnostic definition across estimators.
                dual_diag = summarize_dual_teacher_advantages(
                    fp32(batch["old_log_probs"]),
                    fp32(batch["ref_log_prob"]),
                    fp32(batch["base_ref_log_prob"]),
                    batch["response_mask"].detach().cpu().numpy(),
                )
                if "base_log_prob" in batch:
                    shift = summarize_rl_shift(
                        fp32(batch["old_log_probs"]), fp32(batch["ref_log_prob"]),
                        fp32(batch["base_ref_log_prob"]), fp32(batch["base_log_prob"]),
                        batch["response_mask"].detach().cpu().numpy(),
                    )
                    dual_diag["rl_shift"] = shift
                    for key in ("disagreement_rate", "disagreement_rate_in_top20"):
                        if shift[key] is not None:
                            metrics[f"rl_shift/{key}"] = shift[key]
                audit["dual_teacher_diagnostics"] = dual_diag
                comp = dual_diag["comparison"]
                for key in ("disagreement_rate", "probability_sandwich_rate",
                            "top20_overlap_rate", "disagreement_rate_in_ref_top20"):
                    if comp.get(key) is not None:
                        metrics[f"diag/{key}"] = float(comp[key])
            arrays = {}
            tensor_dtypes = {}
            if setting.get("observe_topk_overlap"):
                overlap = summarize_topk_overlap(batch["topk_overlap_counts"], batch["response_mask"],
                                                 top_k=top_k, training_step=step)
            if overlap is not None and not setting.get("observer_teacher"):
                keys = ("response_mask", "topk_overlap_counts")
            else:
                keys = ("input_ids", "attention_mask", "response_mask", "old_log_probs", "entropys",
                        "topk_overlap_counts", "rollout_log_probs", "rollout_is_weights",
                        "ref_log_prob", "base_ref_log_prob", "base_log_prob", "opd_teacher_advantages",
                        "student_top_k_ids", "student_top_k_log_probs", "teacher_on_student_log_probs",
                        "secondary_on_student_log_probs", "opd_direction_flip_sign", "responses", "probe_target")
            for key in keys:
                if key in data.batch:
                    value = data.batch[key].detach().cpu()
                    tensor_dtypes[key] = str(value.dtype)
                    arrays[key] = value.float().numpy() if value.dtype == torch.bfloat16 else value.numpy()
            np.savez_compressed(output / f"step_{step:08d}.npz", **arrays)
            audit.update(trainer_global_step=step, actor_update_status="not_started",
                         objective=kind, tensor_dtypes=tensor_dtypes,
                         coefficient_sources=setting["coefficient_sources"],
                         source_config=os.environ["OPD_RESOLVED_CONFIG"])
            audit_path=output / f"step_{step:08d}.json"
            audit_path.write_text(json.dumps(audit, indent=2, default=lambda value: value.tolist() if hasattr(value, "tolist") else float(value)) + "\n")
            data.meta_info["opd_trainer_step"] = step
            updated = actor_update(data)
            if overlap is not None:
                metrics["opd/topk_overlap"] = overlap["overlap_ratio"]
                audit["topk_overlap"] = overlap
            updated.meta_info.setdefault("metrics",{}).update(metrics)
            audit.update(actor_update_status="complete",actor_update_metrics=dict(updated.meta_info.get("metrics", {})))
            audit_path.write_text(json.dumps(audit, indent=2, default=lambda value: value.tolist() if hasattr(value, "tolist") else float(value)) + "\n")
            return updated

        self.actor_rollout_wg.update_actor = update
        return result

    RayPPOTrainer.init_workers = init_workers
    RayPPOTrainer._opd_driver_hooks_installed = True


def main():
    import hydra
    import ray
    import verl
    from verl.trainer import main_ppo

    class OPDTaskRunner(main_ppo.TaskRunner):
        def add_ref_policy_worker(self, config, ref_policy_cls):
            from verl.trainer.ppo.utils import Role
            self.role_worker_mapping[Role.RefPolicy] = ray.remote(ref_policy_cls)
            self.mapping[Role.RefPolicy] = "global_pool"

        def run(self, config):
            install_driver_hooks()
            return super().run(config)

    config_dir = str(Path(verl.__file__).resolve().parent / "trainer/config")

    @hydra.main(config_path=config_dir, config_name="ppo_trainer", version_base=None)
    def run(config):
        main_ppo.run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(OPDTaskRunner))

    run()


if __name__ == "__main__":
    main()
