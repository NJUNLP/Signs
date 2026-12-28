"""Select tokens and modify their advantage signs or magnitudes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


SELECTIONS = ("top_mag", "bottom_mag", "random", "top_entropy", "lowest_prob")
MATCH_TARGETS = ("top_mag", "bottom_mag", "within_selection_polarity")
SIGN_OPERATIONS = ("keep", "flip", "flip_rest", "replace", "mask", "pos_only", "neg_only")
GLOBAL_SIGN_OPERATIONS = ("keep", "pos_only", "neg_only")
MAGNITUDE_OPERATIONS = ("original", "equalize")
RANK_BY = ("reference", "probed", "historical_shift")
ELIGIBLE = (
    "all",
    "active",
    "disagreement",
    "agreement",
    "nonzero_both",
    "positive_disagreement",
    "negative_disagreement",
)
WITHIN_SELECTION_ELIGIBLE = ("disagreement", "agreement", "nonzero_both")

PROBE_SPEC_KEYS = (
    "selection",
    "sign_operation",
    "magnitude_operation",
    "magnitude_scale",
    "ratio",
    "rank_by",
    "eligible",
    "match",
)

PROBE_PRESETS: dict[str, dict[str, Any]] = {
    "fixed-magnitude": {
        "sign_operation": "keep",
        "magnitude_operation": "equalize",
        "magnitude_scale": 1.0,
    },
    "random-flip": {
        "selection": "random",
        "sign_operation": "flip",
        "magnitude_operation": "original",
        "ratio": 0.4,
        "eligible": "active",
    },
    "top20-flip": {
        "selection": "top_mag",
        "ratio": 0.2,
        "sign_operation": "flip",
        "magnitude_operation": "equalize",
    },
    "random20-flip": {
        "selection": "random",
        "match": "top_mag",
        "ratio": 0.2,
        "sign_operation": "flip",
        "magnitude_operation": "equalize",
    },
    "top20-replace": {
        "selection": "top_mag",
        "ratio": 0.2,
        "eligible": "disagreement",
        "sign_operation": "replace",
        "magnitude_operation": "equalize",
    },
    "random20-replace": {
        "selection": "random",
        "match": "top_mag",
        "ratio": 0.2,
        "eligible": "disagreement",
        "sign_operation": "replace",
        "magnitude_operation": "equalize",
    },
    "top20-flip-rest": {
        "selection": "top_mag",
        "ratio": 0.2,
        "sign_operation": "flip_rest",
        "magnitude_operation": "equalize",
    },
    "random20-flip-rest": {
        "selection": "random",
        "match": "top_mag",
        "ratio": 0.2,
        "sign_operation": "flip_rest",
        "magnitude_operation": "equalize",
    },
    "top20-mask": {
        "selection": "top_mag",
        "ratio": 0.2,
        "eligible": "disagreement",
        "sign_operation": "mask",
        "magnitude_operation": "equalize",
    },
    "random20-mask": {
        "selection": "random",
        "match": "top_mag",
        "ratio": 0.2,
        "eligible": "disagreement",
        "sign_operation": "mask",
        "magnitude_operation": "equalize",
    },
    "top20-matched-disagree-mask": {
        "selection": "top_mag",
        "ratio": 0.2,
        "eligible": "disagreement",
        "match": "within_selection_polarity",
        "sign_operation": "mask",
        "magnitude_operation": "equalize",
    },
    "top20-matched-random-mask": {
        "selection": "top_mag",
        "ratio": 0.2,
        "eligible": "nonzero_both",
        "match": "within_selection_polarity",
        "sign_operation": "mask",
        "magnitude_operation": "equalize",
    },
    "top20-matched-agree-mask": {
        "selection": "top_mag",
        "ratio": 0.2,
        "eligible": "agreement",
        "match": "within_selection_polarity",
        "sign_operation": "mask",
        "magnitude_operation": "equalize",
    },
    "top20-rl-shift-mask": {
        "selection": "top_mag",
        "ratio": 0.2,
        "rank_by": "historical_shift",
        "eligible": "disagreement",
        "sign_operation": "mask",
        "magnitude_operation": "equalize",
    },
    "pos-only": {
        "sign_operation": "pos_only",
        "magnitude_operation": "original",
    },
    "neg-only": {
        "sign_operation": "neg_only",
        "magnitude_operation": "original",
    },
}


@dataclass(frozen=True)
class ProbeSpec:
    """Token selection and advantage updates for one probe."""

    selection: str | None = "top_mag"
    sign_operation: str = "flip"
    magnitude_operation: str = "original"
    magnitude_scale: float = 1.0
    ratio: float | None = 0.2
    rank_by: str = "reference"
    eligible: str = "all"
    match: str | None = None

    @property
    def uses_position_selection(self) -> bool:
        return self.sign_operation not in GLOBAL_SIGN_OPERATIONS

    @property
    def requires_distinct_teachers(self) -> bool:
        return self.sign_operation == "replace" or self.eligible in (
            "disagreement",
            "agreement",
            "nonzero_both",
            "positive_disagreement",
            "negative_disagreement",
        )

    @property
    def requires_base_policy(self) -> bool:
        return self.rank_by == "historical_shift"

    def __post_init__(self) -> None:
        if self.sign_operation not in SIGN_OPERATIONS:
            raise ValueError(f"unknown probe sign_operation: {self.sign_operation!r}")
        if self.magnitude_operation not in MAGNITUDE_OPERATIONS:
            raise ValueError(f"unknown probe magnitude_operation: {self.magnitude_operation!r}")
        if self.rank_by not in RANK_BY:
            raise ValueError(f"unknown probe rank_by: {self.rank_by!r}")
        if self.eligible not in ELIGIBLE:
            raise ValueError(f"unknown probe eligible filter: {self.eligible!r}")
        if (isinstance(self.magnitude_scale, bool) or
                not isinstance(self.magnitude_scale, (int, float)) or
                not math.isfinite(self.magnitude_scale) or self.magnitude_scale <= 0):
            raise ValueError("probe magnitude_scale must be a positive finite number")
        if self.magnitude_operation != "equalize" and self.magnitude_scale != 1.0:
            raise ValueError("probe --magnitude-scale requires --magnitude-operation equalize")

        if self.uses_position_selection:
            if self.selection not in SELECTIONS:
                raise ValueError(f"unknown probe selection: {self.selection!r}")
            if (self.ratio is None or isinstance(self.ratio, bool) or
                    not isinstance(self.ratio, (int, float)) or
                    not math.isfinite(self.ratio) or not 0 <= self.ratio <= 1):
                raise ValueError("probe ratio must be in [0, 1]")
        else:
            if self.selection is not None and self.selection not in SELECTIONS:
                raise ValueError(f"unknown probe selection: {self.selection!r}")
            if self.ratio is not None and (
                isinstance(self.ratio, bool) or
                not isinstance(self.ratio, (int, float)) or
                not math.isfinite(self.ratio) or not 0 <= self.ratio <= 1
            ):
                raise ValueError("probe ratio must be in [0, 1]")

        if self.match is not None:
            if self.match not in MATCH_TARGETS:
                raise ValueError(f"unknown probe match target: {self.match!r}")
            if self.match in ("top_mag", "bottom_mag"):
                if self.selection != "random":
                    raise ValueError(f"probe --match {self.match} requires --selection random")
            elif self.match == "within_selection_polarity":
                if not self.uses_position_selection or self.selection == "random":
                    raise ValueError(
                        "probe --match within_selection_polarity requires a deterministic position selection"
                    )
                if self.eligible not in WITHIN_SELECTION_ELIGIBLE:
                    raise ValueError(
                        "probe --match within_selection_polarity requires --eligible in "
                        f"{WITHIN_SELECTION_ELIGIBLE}"
                    )
                if self.sign_operation == "flip_rest":
                    raise ValueError(
                        "probe --match within_selection_polarity does not support sign_operation='flip_rest'"
                    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProbeSpec:
        """Apply overrides to a probe preset."""
        raw = dict(data)
        preset = raw.pop("preset", None)
        merged: dict[str, Any] = {}
        if preset is not None:
            if preset not in PROBE_PRESETS:
                raise ValueError(f"unknown probe preset: {preset!r}")
            merged.update(PROBE_PRESETS[preset])
        unknown = set(raw).difference(PROBE_SPEC_KEYS)
        if unknown:
            raise ValueError(f"unknown probe options: {', '.join(sorted(unknown))}")
        merged.update({key: value for key, value in raw.items() if value is not None})
        operation = merged.get("sign_operation", "flip")
        if operation in GLOBAL_SIGN_OPERATIONS:
            merged.setdefault("selection", None)
            merged.setdefault("ratio", None)
        else:
            merged.setdefault("selection", "top_mag")
            merged.setdefault("ratio", 0.2)
        return cls(**merged)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProbeResult:
    """Probe results for one rollout."""

    coefficients: np.ndarray
    selected: np.ndarray
    target: np.ndarray
    audit: dict[str, Any]


def quintile_indices(values: np.ndarray, *, side: str = "top") -> np.ndarray:
    """Top or bottom bin of a stable five-way split, matching the paper's 20% bins."""
    import numpy as np

    if side not in ("top", "bottom"):
        raise ValueError(f"unknown quintile side: {side!r}")
    bins = np.array_split(np.argsort(values, kind="stable"), 5)
    return bins[-1] if side == "top" else bins[0]


def top_quintile(values: np.ndarray) -> np.ndarray:
    """Highest bin of a stable five-way split, as in the paper's experiments."""
    return quintile_indices(values, side="top")


def rank_positions(scores: np.ndarray, ratio: float, *, side: str = "top") -> np.ndarray:
    """Return a boolean mask over 1D valid tokens for the top/bottom fraction."""
    import numpy as np

    if side not in ("top", "bottom"):
        raise ValueError(f"unknown rank side: {side!r}")
    n = len(scores)
    selected = np.zeros(n, dtype=bool)
    if ratio == 0.2:
        ids = quintile_indices(scores, side=side)
    else:
        count = math.floor(ratio * n + 0.5)
        order = np.argsort(scores, kind="stable")
        ids = order[::-1][:count] if side == "top" else order[:count]
    selected[ids] = True
    return selected


def eligible_mask(
    base_sign: np.ndarray,
    ref_sign: np.ndarray,
    native: np.ndarray,
    *,
    eligible: str,
    magnitude_operation: str,
) -> np.ndarray:
    """Filter valid response tokens to the requested probe eligibility set."""
    import numpy as np

    candidates = np.ones(len(base_sign), dtype=bool)
    if eligible == "all":
        return candidates
    if eligible == "disagreement":
        return base_sign * ref_sign == -1
    if eligible == "agreement":
        return base_sign * ref_sign == 1
    if eligible == "nonzero_both":
        return (base_sign != 0) & (ref_sign != 0)
    if eligible == "positive_disagreement":
        return (base_sign > 0) & (ref_sign < 0)
    if eligible == "negative_disagreement":
        return (base_sign < 0) & (ref_sign > 0)
    if eligible == "active":
        return (base_sign if magnitude_operation == "equalize" else native) != 0
    raise ValueError(f"unknown probe eligible filter: {eligible!r}")


def select_positions(
    rank_scores: np.ndarray,
    base_sign: np.ndarray,
    candidates: np.ndarray,
    spec: ProbeSpec,
    *,
    ref_sign: np.ndarray | None = None,
    seed: int = 42,
    step: int = 0,
    batch_identity: str = "",
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Select positions across the full rollout."""
    import numpy as np

    n = len(rank_scores)
    seed_key = f"probe\0{seed}\0{step}\0{batch_identity}".encode()
    if spec.match == "within_selection_polarity":
        seed_key += f"\0matched-v1\0{spec.eligible}".encode()
    derived_seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:8], "little")

    if not spec.uses_position_selection:
        return np.zeros(n, dtype=bool), derived_seed, {}

    assert spec.ratio is not None
    if spec.match == "within_selection_polarity":
        if ref_sign is None:
            raise ValueError("within_selection_polarity matching requires ref_sign")
        side = "top" if spec.selection in ("top_mag", "top_entropy") else "bottom"
        region = rank_positions(rank_scores, spec.ratio, side=side)
        both_nonzero = region & (base_sign != 0) & (ref_sign != 0)
        selected = np.zeros(n, dtype=bool)
        polarity_budgets: dict[str, dict[str, int]] = {}
        for sign in (-1, 1):
            pop = both_nonzero & (base_sign == sign)
            disagree_count = int(np.count_nonzero(pop & (ref_sign == -sign)))
            agree_count = int(np.count_nonzero(pop & (ref_sign == sign)))
            budget = min(disagree_count, agree_count)
            polarity_budgets[str(sign)] = {
                "disagree_count": disagree_count,
                "agree_count": agree_count,
                "matched_budget": budget,
            }
            if budget:
                pool = np.flatnonzero(pop & candidates)
                # Each arm and polarity draws independently of the other pools' sizes.
                rng = np.random.default_rng([derived_seed, int(sign > 0)])
                selected[rng.permutation(pool)[:budget]] = True
        return selected, derived_seed, {
            "region_token_count": int(region.sum()),
            "polarity_budgets": polarity_budgets,
        }

    if spec.selection in ("top_mag", "bottom_mag", "top_entropy", "lowest_prob"):
        side = "top" if spec.selection in ("top_mag", "top_entropy") else "bottom"
        return rank_positions(rank_scores, spec.ratio, side=side), derived_seed, {}

    selected = np.zeros(n, dtype=bool)
    rng = np.random.default_rng(derived_seed)
    if spec.match in ("top_mag", "bottom_mag"):
        side = "top" if spec.match == "top_mag" else "bottom"
        target = rank_positions(rank_scores, spec.ratio, side=side) & candidates
        if spec.sign_operation in ("replace", "mask"):
            # Match eligible intervention counts within each original sign polarity.
            for sign in (-1, 0, 1):
                pool = np.flatnonzero(candidates & (base_sign == sign))
                count = np.count_nonzero(target & (base_sign == sign))
                selected[rng.permutation(pool)[:count]] = True
        else:
            pool = np.flatnonzero(candidates)
            selected[rng.permutation(pool)[:int(target.sum())]] = True
        return selected, derived_seed, {}

    pool = np.flatnonzero(candidates)
    count = math.floor(spec.ratio * len(pool) + 0.5)
    selected[rng.permutation(pool)[:count]] = True
    return selected, derived_seed, {}


def apply_intervention(
    base_sign: np.ndarray,
    ref_sign: np.ndarray,
    native: np.ndarray,
    selected: np.ndarray,
    candidates: np.ndarray,
    spec: ProbeSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the sign and magnitude changes."""
    import numpy as np

    if spec.magnitude_operation == "equalize":
        base = base_sign * np.float32(spec.magnitude_scale)
    else:
        base = native.astype(np.float32, copy=False)
    final = base.copy()

    if spec.sign_operation == "keep":
        target = np.zeros(len(base), dtype=bool)
    elif spec.sign_operation == "pos_only":
        target = base < 0
        final[target] = 0
    elif spec.sign_operation == "neg_only":
        target = base > 0
        final[target] = 0
    else:
        target = (~selected if spec.sign_operation == "flip_rest" else selected) & candidates
        if spec.sign_operation in ("flip", "flip_rest"):
            final[target] *= -1
        elif spec.sign_operation == "replace":
            final[target] = np.abs(base[target]) * ref_sign[target]
        elif spec.sign_operation == "mask":
            final[target] = 0
    return base, final, target


def run_probe(
    student: Any,
    teacher: Any,
    reference: Any,
    valid: Any,
    spec: ProbeSpec,
    *,
    base_policy: Any = None,
    student_entropy: Any = None,
    seed: int = 42,
    step: int = 0,
    batch_identity: str = "",
    log_prob_floor: float = -10.0,
    advantage_clip: tuple[float, float] = (-10.0, 10.0),
) -> ProbeResult:
    """Compute token coefficients and selection statistics for one rollout."""
    import numpy as np

    if not isinstance(spec, ProbeSpec):
        raise TypeError("spec must be a ProbeSpec instance")
    valid_mask = np.asarray(valid, dtype=bool)
    arrays = [np.asarray(x, dtype=np.float32) for x in (student, teacher, reference)]
    if valid_mask.ndim != 2 or not valid_mask.any() or any(x.shape != valid_mask.shape for x in arrays):
        raise ValueError("probe requires matching [batch, response] arrays and valid tokens")
    if not all(np.isfinite(x[valid_mask]).all() for x in arrays):
        raise ValueError("probe received nonfinite valid log probabilities")

    old, probe, ref = (x[valid_mask] for x in arrays)
    base_gap = probe - old
    if spec.rank_by == "historical_shift":
        if base_policy is None:
            raise ValueError("probe rank_by='historical_shift' requires base_policy log probabilities")
        pi0_arr = np.asarray(base_policy, dtype=np.float32)
        if pi0_arr.shape != valid_mask.shape or not np.isfinite(pi0_arr[valid_mask]).all():
            raise ValueError("probe received invalid or nonfinite base_policy log probabilities")
        ref_gap = ref - pi0_arr[valid_mask]
    else:
        ref_gap = ref - old

    base_sign, ref_sign = np.sign(base_gap), np.sign(ref_gap)
    native = np.clip(
        np.maximum(probe, log_prob_floor) - np.maximum(old, log_prob_floor),
        advantage_clip[0],
        advantage_clip[1],
    )
    candidates = eligible_mask(
        base_sign, ref_sign, native,
        eligible=spec.eligible, magnitude_operation=spec.magnitude_operation,
    )
    if spec.selection == "top_entropy":
        if student_entropy is None:
            raise ValueError("probe selection 'top_entropy' requires student_entropy")
        entropy_arr = np.asarray(student_entropy, dtype=np.float32)
        if entropy_arr.shape != valid_mask.shape or not np.isfinite(entropy_arr[valid_mask]).all():
            raise ValueError("probe received invalid or nonfinite student_entropy")
        rank_scores = entropy_arr[valid_mask]
    elif spec.selection == "lowest_prob":
        rank_scores = old
    elif spec.rank_by == "probed":
        rank_scores = np.abs(base_gap)
    else:
        rank_scores = np.abs(ref_gap)

    selected_1d, derived_seed, selection_meta = select_positions(
        rank_scores, base_sign, candidates, spec,
        ref_sign=ref_sign, seed=seed, step=step, batch_identity=batch_identity,
    )
    base, final, target_1d = apply_intervention(
        base_sign, ref_sign, native, selected_1d, candidates, spec,
    )

    coefficients = np.zeros(valid_mask.shape, dtype=np.float32)
    coefficients[valid_mask] = final
    selected_mask = np.zeros_like(valid_mask)
    selected_mask[valid_mask] = selected_1d
    target_mask = np.zeros_like(valid_mask)
    target_mask[valid_mask] = target_1d
    n = len(old)
    masked_count = int(np.count_nonzero((base != 0) & (final == 0)))
    audit: dict[str, Any] = {
        "valid_token_count": n,
        "eligible_token_count": int(candidates.sum()),
        "selected_token_count": int(selected_1d.sum()),
        "target_token_count": int(target_1d.sum()),
        "changed_token_count": int(np.count_nonzero(final != base)),
        "masked_token_count": masked_count,
        "positive_target_count": int(np.count_nonzero(target_1d & (base_sign > 0))),
        "negative_target_count": int(np.count_nonzero(target_1d & (base_sign < 0))),
        "magnitude_scale": float(spec.magnitude_scale),
        "loss_denominator_token_count": n,
        "derived_seed": derived_seed,
        **selection_meta,
    }
    # Masked tokens still count in the loss denominator. Keep the original response_mask.
    return ProbeResult(coefficients=coefficients, selected=selected_mask, target=target_mask, audit=audit)


def apply_probe(
    student: Any,
    teacher: Any,
    reference: Any,
    valid: Any,
    *,
    selection: str | None = "top_mag",
    sign_operation: str = "flip",
    magnitude_operation: str = "original",
    magnitude_scale: float = 1.0,
    ratio: float | None = 0.2,
    rank_by: str = "reference",
    eligible: str = "all",
    match: str | None = None,
    base_policy: Any = None,
    student_entropy: Any = None,
    seed: int = 42,
    step: int = 0,
    batch_identity: str = "",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Functional shortcut for ``run_probe`` returning ``(coefficients, target, audit)``."""
    spec = ProbeSpec(
        selection=selection,
        sign_operation=sign_operation,
        magnitude_operation=magnitude_operation,
        magnitude_scale=magnitude_scale,
        ratio=ratio,
        rank_by=rank_by,
        eligible=eligible,
        match=match,
    )
    result = run_probe(
        student, teacher, reference, valid, spec,
        base_policy=base_policy, student_entropy=student_entropy,
        seed=seed, step=step, batch_identity=batch_identity,
    )
    return result.coefficients, result.target, result.audit


def run_probe_topk(
    student_log_probs: Any,
    teacher_log_probs: Any,
    response_mask: Any,
    spec: ProbeSpec,
    *,
    magnitude_log_probs: Any = None,
    seed: int = 42,
    step: int = 0,
    batch_identity: str = "",
) -> tuple[Any, Any | None, dict[str, Any]]:
    """Apply Top-K probe interventions (magnitude equalization, random flip, or polarity filtering)."""
    import numpy as np
    import torch
    from .objectives.topk import student_topk_advantages

    if not isinstance(spec, ProbeSpec):
        raise TypeError("spec must be a ProbeSpec instance")
    operation = spec.sign_operation
    if spec.magnitude_operation == "equalize":
        if operation != "keep":
            raise ValueError("Top-K magnitude equalization supports only sign_operation='keep'")
    elif spec.magnitude_scale != 1.0:
        raise ValueError("Top-K probe magnitude_scale requires magnitude_operation='equalize'")

    raw_weights = student_topk_advantages(
        student_log_probs, teacher_log_probs, magnitude_log_probs, sign_operation="keep",
    )
    valid = response_mask.bool()
    if valid.shape != raw_weights.shape[:2]:
        raise ValueError("Top-K probe requires matching candidate and response shapes")
    if not torch.isfinite(raw_weights[valid]).all():
        raise ValueError("Top-K advantages contain non-finite valid values")

    top_k = int(raw_weights.shape[-1])
    valid_tokens = int(valid.sum().item())

    if operation == "flip":
        if spec.selection != "random" or spec.match is not None or spec.ratio is None:
            raise ValueError("Top-K probe flip supports only unmatched random position selection")
        active = valid & raw_weights.ne(0).any(dim=-1)
        indices = np.flatnonzero(active.detach().cpu().numpy())
        if not len(indices):
            raise ValueError("Top-K probe flip requires at least one active response position")
        seed_key = f"probe-topk-random-flip\0{seed}\0{step}\0{batch_identity}".encode()
        derived_seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:8], "little")
        count = math.floor(spec.ratio * len(indices) + 0.5)
        selected = indices[np.random.default_rng(derived_seed).permutation(len(indices))[:count]]
        signs = torch.ones(response_mask.numel(), dtype=raw_weights.dtype, device=raw_weights.device)
        signs[torch.as_tensor(selected, device=signs.device)] = -1
        signs = signs.reshape_as(response_mask)
        weights = raw_weights * signs.unsqueeze(-1)
        audit = {
            "top_k": top_k,
            "valid_token_count": valid_tokens,
            "active_position_count": len(indices),
            "flipped_position_count": count,
            "configured_ratio": float(spec.ratio),
            "realized_flip_fraction": count / len(indices),
            "loss_denominator_token_count": valid_tokens,
            "derived_seed": derived_seed,
        }
        return weights, signs, audit

    if operation in ("keep", "pos_only", "neg_only"):
        weights = student_topk_advantages(
            student_log_probs,
            teacher_log_probs,
            magnitude_log_probs,
            sign_operation=operation,
            magnitude_operation=spec.magnitude_operation,
            magnitude_scale=spec.magnitude_scale,
        )
    else:
        raise ValueError(f"unsupported Top-K probe sign_operation: {operation!r}")

    raw_valid, final_valid = raw_weights[valid], weights[valid]
    audit = {
        "top_k": top_k,
        "valid_token_count": valid_tokens,
        "active_candidate_count": int((raw_valid != 0).sum().item()),
        "masked_candidate_count": int(((raw_valid != 0) & (final_valid == 0)).sum().item()),
        "magnitude_operation": spec.magnitude_operation,
        "magnitude_scale": float(spec.magnitude_scale),
        "loss_denominator_token_count": valid_tokens,
    }
    return weights, None, audit
