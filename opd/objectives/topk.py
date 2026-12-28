# SPDX-License-Identifier: Apache-2.0
# Copyright 2026
"""Student Top-K OPD advantages, policy loss, and overlap metrics."""

from __future__ import annotations

import torch


def topk_log_probs_from_log_probs(
    log_probs: torch.Tensor,
    *,
    top_k: int,
    target_ids: torch.Tensor | None = None,
    ranking_logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select Student Top-K IDs or query normalized log-probs on fixed IDs."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if target_ids is None:
        if ranking_logits is None:
            values, ids = torch.topk(log_probs, k=top_k, dim=-1)
            return ids, values
        target_ids = torch.topk(ranking_logits, k=top_k, dim=-1).indices
    if (
        target_ids.shape[:-1] != log_probs.shape[:-1]
        or target_ids.shape[-1] != top_k
    ):
        raise ValueError(
            "target_ids must match log_probs except for a final Top-K dimension"
        )
    return target_ids, torch.gather(log_probs, dim=-1, index=target_ids)


def student_topk_advantages(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    magnitude_log_probs: torch.Tensor | None = None,
    *,
    sign_operation: str = "keep",
    magnitude_operation: str = "original",
    magnitude_scale: float = 1.0,
) -> torch.Tensor:
    """Compute student-normalized Top-K OPD advantages."""
    if student_log_probs.ndim != 3:
        raise ValueError(
            "student_log_probs must have shape [batch, response, top_k]"
        )
    if student_log_probs.shape != teacher_log_probs.shape:
        raise ValueError(
            "student and teacher Top-K log-prob tensors must have identical shapes"
        )
    student_log_probs = student_log_probs.detach().float()
    teacher_log_probs = teacher_log_probs.detach().float()
    normalized_student_weights = torch.softmax(student_log_probs, dim=-1)
    gap = teacher_log_probs - student_log_probs
    if magnitude_log_probs is not None:
        if magnitude_log_probs.shape != student_log_probs.shape:
            raise ValueError("magnitude teacher must score the same student Top-K candidates")
        gap = gap.sign() * (magnitude_log_probs.detach() - student_log_probs).abs()
    if magnitude_operation == "equalize":
        gap = gap.sign() * float(magnitude_scale)
    elif magnitude_operation != "original":
        raise ValueError("unsupported Top-K magnitude operation")
    if sign_operation == "pos_only":
        gap = gap.clamp_min(0)
    elif sign_operation == "neg_only":
        gap = gap.clamp_max(0)
    elif sign_operation != "keep":
        raise ValueError("unsupported Top-K sign operation")
    return gap * normalized_student_weights


def topk_policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    cliprange=None,
    cliprange_low=None,
    cliprange_high=None,
    clip_ratio_c=3.0,
    loss_agg_mode: str = "token-mean",
):
    """Clip candidate importance ratios, sum the K losses per position, then reduce."""
    import verl.utils.torch_functional as verl_F
    from verl.trainer.ppo.core_algos import agg_loss

    assert clip_ratio_c > 1.0, (
        "The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0,"
        f" but get the value: {clip_ratio_c}."
    )
    negative_approx_kl = torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)
    loss_mask = response_mask.unsqueeze(-1).expand_as(log_prob) if log_prob.ndim == 3 else response_mask
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, loss_mask)
    pg_losses1 = -advantages * ratio
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange
    pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), loss_mask)
    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = verl_F.masked_mean(
        torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(), loss_mask
    )
    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    if pg_losses.ndim == 3:
        pg_losses = torch.sum(pg_losses, dim=-1)
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
    return (pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower)


def topk_intersection_counts(student_ids: torch.Tensor, teacher_ids: torch.Tensor) -> torch.Tensor:
    """Count each common candidate once per prediction position."""
    if student_ids.shape != teacher_ids.shape or not student_ids.shape[-1]:
        raise ValueError("student and teacher Top-K IDs must have the same shape")
    k = student_ids.shape[-1]
    student = student_ids.reshape(-1, k)
    teacher = teacher_ids.reshape(-1, k)
    counts = [(s.unsqueeze(-1) == t.unsqueeze(-2)).any(dim=-1).sum(dim=-1).to(torch.int16)
              for s, t in zip(student.split(512), teacher.split(512), strict=True)]
    return torch.cat(counts).reshape(student_ids.shape[:-1])


def summarize_topk_overlap(counts: torch.Tensor, response_mask: torch.Tensor, *,
                           top_k: int, training_step: int) -> dict:
    """Summarize pre-update overlap with valid response positions as the unit."""
    if counts.shape != response_mask.shape or counts.dtype not in (torch.int16, torch.int32, torch.int64):
        raise ValueError("Top-K overlap counts must align with the response mask")
    if top_k < 1 or training_step < 1:
        raise ValueError("overlap requires positive Top-K and trainer step")
    valid = counts[response_mask.bool()]
    if not len(valid) or (valid < 0).any() or (valid > top_k).any():
        raise ValueError("invalid Top-K overlap counts on response positions")
    intersections = int(valid.sum().item())
    return {
        "policy_step": training_step - 1,
        "top_k": top_k,
        "valid_response_tokens": len(valid),
        "intersection_count": intersections,
        "overlap_ratio": intersections / (top_k * len(valid)),
    }
