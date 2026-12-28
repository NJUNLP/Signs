"""Freeze sampled-token OPD and cross-teacher sign-swapping coefficients on complete rollouts."""

from __future__ import annotations

import hashlib

import numpy as np
import torch


def rollout_batch_sha256(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> str:
    """Identify the ordered rollout batch using only unpadded token IDs."""
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("input IDs and attention mask must be matching rank-2 tensors")
    ids = input_ids.detach().to(device="cpu", dtype=torch.int64).numpy()
    mask = attention_mask.detach().to(device="cpu", dtype=torch.bool).numpy()
    batch_digest = hashlib.sha256()
    for row_ids, row_mask in zip(ids, mask, strict=True):
        tokens = row_ids[row_mask]
        row_digest = hashlib.sha256(np.asarray([len(tokens)], dtype=np.int64).tobytes())
        row_digest.update(tokens.tobytes())
        batch_digest.update(row_digest.digest())
    return batch_digest.hexdigest()


def sampled_token_coefficients(student, sign_teacher, response_mask, *, magnitude_teacher=None,
                               log_prob_floor=-10.0, advantage_clip=(-10.0, 10.0)):
    """Use the sign teacher's gap and, for a swap, the magnitude teacher's absolute gap."""
    valid = response_mask.bool()
    teachers = (sign_teacher,) if magnitude_teacher is None else (sign_teacher, magnitude_teacher)
    if (student.ndim != 2 or valid.shape != student.shape or not valid.any() or
            any(teacher.shape != student.shape for teacher in teachers)):
        raise ValueError("sampled-token OPD requires matching [batch, response] tensors and valid tokens")
    if not all(torch.isfinite(values[valid]).all() for values in (student, *teachers)):
        raise ValueError("sampled-token OPD received nonfinite valid log probabilities")

    student = student[valid].clamp_min(log_prob_floor)
    gaps = [(teacher[valid].clamp_min(log_prob_floor) - student).float().clamp(*advantage_clip)
            for teacher in teachers]
    sign_gap = gaps[0]
    values = sign_gap if magnitude_teacher is None else sign_gap.sign() * gaps[1].abs()
    coefficients = torch.zeros_like(response_mask, dtype=torch.float32)
    coefficients[valid] = values.detach()

    audit = {
        "valid_token_count": values.numel(),
        "loss_denominator_token_count": values.numel(),
        "masked_token_count": int(((sign_gap != 0) & (values == 0)).sum().item()),
        "active_token_count": int((values != 0).sum().item()),
        "positive_token_count": int((values > 0).sum().item()),
        "negative_token_count": int((values < 0).sum().item()),
        "reward_mean": values.mean().item(),
        "reward_abs_mean": values.abs().mean().item(),
        "reward_rms": values.square().mean().sqrt().item(),
    }
    if magnitude_teacher is not None:
        sign_product = sign_gap.sign() * gaps[1].sign()
        audit.update(agreement_token_count=int((sign_product > 0).sum().item()),
                     disagreement_token_count=int((sign_product < 0).sum().item()))
    return coefficients, audit
