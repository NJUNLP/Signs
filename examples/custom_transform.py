"""Example usage:

    bash scripts/opd.sh train --experiment math-7b \
      --transform examples.custom_transform:soft_negative_scaling \
      --transform-config '{"neg_scale": 0.2}' --dry-run
"""
from __future__ import annotations

import numpy as np

from opd.objectives.transforms import RolloutLogProbs, TransformResult


def soft_negative_scaling(
    rollout: RolloutLogProbs,
    *,
    neg_scale: float = 0.25,
) -> TransformResult:
    """Scale negative teacher advantages by neg_scale to test asymmetric update weighting."""
    if neg_scale < 0:
        raise ValueError("neg_scale must be nonnegative")
    raw = rollout.raw_advantages()
    scaled = np.where(raw < 0, raw * np.float32(neg_scale), raw).astype(np.float32)
    return TransformResult(
        advantages=scaled,
        audit={"neg_scale": float(neg_scale)},
    )


def disagreement_margin_gate(
    rollout: RolloutLogProbs,
    *,
    min_abs_gap: float = 0.5,
) -> TransformResult:
    """Zero out tokens where two teachers disagree and the gap exceeds min_abs_gap."""
    raw = rollout.raw_advantages()
    ref = rollout.reference_advantages()
    disagree = (np.sign(raw) * np.sign(ref)) < 0
    gated = disagree & (np.abs(ref) >= min_abs_gap) & rollout.valid_mask
    final = np.where(gated, np.float32(0.0), raw).astype(np.float32)
    return TransformResult(
        advantages=final,
        target_mask=gated,
        audit={
            "min_abs_gap": float(min_abs_gap),
            "gated_token_count": int(gated.sum()),
        },
    )
