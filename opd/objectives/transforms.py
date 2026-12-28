"""Transform token advantages before splitting a rollout into mini-batches."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from ..config import load_callable
import json
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

PLUGIN_TARGET_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$')


@dataclass(frozen=True)
class RolloutLogProbs:
    """Sampled [batch, response] or candidate [valid positions, candidates] log probabilities."""

    student: np.ndarray
    teacher: np.ndarray
    valid_mask: np.ndarray
    reference: np.ndarray | None = None
    base_policy: np.ndarray | None = None
    student_entropy: np.ndarray | None = None
    step: int = 0
    seed: int = 42
    batch_identity: str = ""
    log_prob_floor: float = -10.0
    advantage_clip: tuple[float, float] = (-10.0, 10.0)

    objective: str = "sampled_token_k1"
    candidate_ids: np.ndarray | None = None

    def raw_advantages(self) -> np.ndarray:
        """Return clipped (teacher - student) log-prob gaps, zeroed outside valid_mask."""
        import numpy as np

        valid = np.asarray(self.valid_mask, dtype=bool)
        if self.objective != "sampled_token_k1":
            return self.teacher - self.student
        student = np.maximum(np.asarray(self.student, dtype=np.float32), self.log_prob_floor)
        teacher = np.maximum(np.asarray(self.teacher, dtype=np.float32), self.log_prob_floor)
        gap = np.clip(teacher - student, self.advantage_clip[0], self.advantage_clip[1]).astype(np.float32)
        return np.where(valid, gap, np.float32(0.0))

    def reference_advantages(self) -> np.ndarray:
        """Return clipped (reference - student) log-prob gaps, zeroed outside valid_mask."""
        import numpy as np

        if self.reference is None:
            raise ValueError("this transform requires a second/reference teacher")
        valid = np.asarray(self.valid_mask, dtype=bool)
        if self.objective != "sampled_token_k1":
            return self.reference - self.student
        student = np.maximum(np.asarray(self.student, dtype=np.float32), self.log_prob_floor)
        ref = np.maximum(np.asarray(self.reference, dtype=np.float32), self.log_prob_floor)
        gap = np.clip(ref - student, self.advantage_clip[0], self.advantage_clip[1]).astype(np.float32)
        return np.where(valid, gap, np.float32(0.0))


@dataclass(frozen=True)
class TransformResult:
    """Modified token advantages and audit metadata returned by a transform."""

    advantages: np.ndarray
    audit: dict[str, Any] = field(default_factory=dict)
    target_mask: np.ndarray | None = None


def _builtin_standard(rollout: RolloutLogProbs) -> TransformResult:
    return TransformResult(advantages=rollout.raw_advantages())


def _builtin_sign_swap(rollout: RolloutLogProbs) -> TransformResult:
    import numpy as np

    sign_gap = rollout.raw_advantages()
    mag_gap = rollout.reference_advantages()
    advantages = (np.sign(sign_gap) * np.abs(mag_gap)).astype(np.float32)
    return TransformResult(advantages=advantages)


def _builtin_probe(rollout: RolloutLogProbs, **params: Any) -> TransformResult:
    from ..probe import ProbeSpec, run_probe

    spec = ProbeSpec.from_dict(params)
    reference = rollout.reference if rollout.reference is not None else rollout.teacher
    result = run_probe(
        rollout.student,
        rollout.teacher,
        reference,
        rollout.valid_mask,
        spec,
        base_policy=rollout.base_policy,
        student_entropy=rollout.student_entropy,
        seed=rollout.seed,
        step=rollout.step,
        batch_identity=rollout.batch_identity,
        log_prob_floor=rollout.log_prob_floor,
        advantage_clip=rollout.advantage_clip,
    )
    return TransformResult(
        advantages=result.coefficients,
        audit={**result.audit, "probe": spec.to_dict()},
        target_mask=result.target,
    )


BUILTIN_TRANSFORMS = {
    "standard": _builtin_standard,
    "sign_swap": _builtin_sign_swap,
    "probe": _builtin_probe,
}


def resolve_transform_spec(
    spec: str | Mapping[str, Any],
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and normalize a built-in or ``module.path:callable`` transform spec."""
    if isinstance(spec, str):
        name = spec.strip()
        merged_params: dict[str, Any] = {}
    elif isinstance(spec, Mapping):
        raw = dict(spec)
        name = str(raw.get("name", "")).strip()
        extra = raw.get("params", {})
        if not isinstance(extra, Mapping):
            raise ValueError("transform params must be a JSON object")
        merged_params = dict(extra)
        unknown = set(raw) - {"name", "params"}
        if unknown:
            raise ValueError(f"unknown transform spec fields: {', '.join(sorted(unknown))}")
    else:
        raise ValueError("transform spec must be a name/import string or mapping")

    if params is not None:
        if not isinstance(params, Mapping):
            raise ValueError("transform config must be a JSON object")
        merged_params.update(params)

    if name not in BUILTIN_TRANSFORMS and not PLUGIN_TARGET_RE.fullmatch(name):
        raise ValueError(
            f"invalid transform {name!r}: use a built-in ({', '.join(BUILTIN_TRANSFORMS)}) "
            "or a Python callable path 'module.submodule:function'"
        )
    if name == "probe":
        from ..probe import ProbeSpec
        ProbeSpec.from_dict(merged_params)
    elif name in ("standard", "sign_swap") and merged_params:
        raise ValueError(f"{name} takes no transform parameters")
    try:
        json.dumps(merged_params)
    except TypeError as exc:
        raise ValueError(f"transform params must be JSON-serializable: {exc}") from exc
    return {"name": name, "params": merged_params}


def load_transform(name: str):
    """Resolve a built-in transform or dynamically import ``module:callable``."""
    if name in BUILTIN_TRANSFORMS:
        return BUILTIN_TRANSFORMS[name]
    return load_callable(name)


def apply_transform(spec: Mapping[str, Any], rollout: RolloutLogProbs) -> TransformResult:
    """Check the transformed advantages and preserve the loss denominator."""
    import numpy as np

    normalized = resolve_transform_spec(spec)
    valid = np.asarray(rollout.valid_mask, dtype=bool)
    student = np.asarray(rollout.student, dtype=np.float32)
    teacher = np.asarray(rollout.teacher, dtype=np.float32)
    reference = None if rollout.reference is None else np.asarray(rollout.reference, dtype=np.float32)
    base_policy = None if rollout.base_policy is None else np.asarray(rollout.base_policy, dtype=np.float32)
    entropy = None if rollout.student_entropy is None else np.asarray(rollout.student_entropy, dtype=np.float32)
    arrays = tuple(x for x in (student, teacher, reference, base_policy, entropy) if x is not None)
    if valid.ndim != 2 or not valid.any() or any(x.shape != valid.shape for x in arrays):
        raise ValueError("AdvantageTransform requires matching [batch, response] arrays and valid tokens")
    if not all(np.isfinite(x[valid]).all() for x in arrays):
        raise ValueError("AdvantageTransform received nonfinite valid log probabilities")

    clean_rollout = RolloutLogProbs(
        # NumPy views can share CPU storage with the actual trainer batch.
        student=student.copy(),
        teacher=teacher.copy(),
        valid_mask=valid.copy(),
        reference=None if reference is None else reference.copy(),
        base_policy=None if base_policy is None else base_policy.copy(),
        student_entropy=None if entropy is None else entropy.copy(),
        objective=rollout.objective,
        candidate_ids=None if rollout.candidate_ids is None else rollout.candidate_ids.copy(),
        step=rollout.step,
        seed=rollout.seed,
        batch_identity=rollout.batch_identity,
        log_prob_floor=rollout.log_prob_floor,
        advantage_clip=rollout.advantage_clip,
    )
    fn = load_transform(normalized["name"])
    raw_out = fn(clean_rollout, **normalized["params"])
    if isinstance(raw_out, TransformResult):
        advantages = np.asarray(raw_out.advantages, dtype=np.float32)
        plugin_audit = dict(raw_out.audit)
        target_mask = None if raw_out.target_mask is None else np.asarray(raw_out.target_mask, dtype=bool)
    else:
        advantages = np.asarray(raw_out, dtype=np.float32)
        plugin_audit = {}
        target_mask = None

    if advantages.shape != valid.shape:
        raise ValueError(
            f"transform {normalized['name']!r} returned shape {advantages.shape}, expected {valid.shape}"
        )
    if target_mask is not None and target_mask.shape != valid.shape:
        raise ValueError(
            f"transform {normalized['name']!r} returned target_mask shape {target_mask.shape}, expected {valid.shape}"
        )
    if not np.isfinite(advantages[valid]).all():
        raise ValueError(f"transform {normalized['name']!r} produced nonfinite valid advantages")

    advantages = np.where(valid, advantages, np.float32(0.0))
    if target_mask is not None:
        target_mask = target_mask & valid

    baseline = rollout.raw_advantages()[valid]
    final = advantages[valid]
    n = int(final.size)
    audit = {
        **plugin_audit,
        "transform_name": normalized["name"],
        "transform_params": normalized["params"],
        "valid_token_count": n,
        "active_token_count": int(np.count_nonzero(final != 0)),
        "masked_token_count": int(np.count_nonzero((baseline != 0) & (final == 0))),
        "positive_token_count": int(np.count_nonzero(final > 0)),
        "negative_token_count": int(np.count_nonzero(final < 0)),
        "reward_mean": float(final.mean()),
        "reward_abs_mean": float(np.abs(final).mean()),
        "reward_rms": float(np.sqrt(np.mean(final * final))),
        "loss_denominator_token_count": n,
    }
    if rollout.objective != "sampled_token_k1":
        for key in ("valid", "active", "masked", "positive", "negative"):
            audit[key + "_candidate_count"] = audit.pop(key + "_token_count")
        audit["valid_token_count"] = audit["loss_denominator_token_count"] = valid.shape[0]
    return TransformResult(advantages=advantages, audit=audit, target_mask=target_mask)


def transform_candidates(setting, student, teacher, reference, step, *, ids=None, identity=""):
    """Apply the same plugin to unweighted candidate gaps before probability weighting."""
    import numpy as np
    import torch

    rollout = RolloutLogProbs(
        student=student.detach().float().cpu().numpy(),
        teacher=teacher.detach().float().cpu().numpy(),
        reference=None if reference is None else reference.detach().float().cpu().numpy(),
        valid_mask=np.ones(student.shape, dtype=bool),
        objective=setting["objective"], candidate_ids=None if ids is None else ids.cpu().numpy(),
        seed=setting["intervention_seed"] + setting["seed"], step=step, batch_identity=identity,
    )
    result = apply_transform(setting["transform"], rollout)
    return torch.from_numpy(result.advantages).to(student.device), result
