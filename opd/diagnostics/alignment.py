"""Compare initial OPD gradients or trained parameter changes with an RL update."""
from __future__ import annotations

import numpy as np
import torch

from ..probe import top_quintile
from .tokens import load_rollouts


def matched_groups(gap, reference, seed):
    critical = np.zeros(gap.size, dtype=bool)
    critical[top_quintile(abs(reference))] = True
    groups = {}
    for region, mask in (("critical", critical), ("other", ~critical)):
        for label, sign in (("agree", 1), ("disagree", -1)):
            groups[f"{region}_{label}"] = mask & (gap * reference * sign > 0)
    rng = np.random.default_rng(seed)
    weights = np.zeros((3, len(groups), gap.size), dtype=np.int8)
    for polarity in (-1, 1):
        pools = [np.flatnonzero(mask & (gap * polarity > 0)) for mask in groups.values()]
        count = min(map(len, pools))
        for repeat in weights:
            for row, pool in zip(repeat, pools):
                row[rng.choice(pool, count, replace=False)] = polarity
    if not weights.any():
        raise ValueError("no positions with matching polarity budgets across the four groups")
    return list(groups), weights


def projections(model, direction, path, seed):
    with np.load(path, allow_pickle=False) as batch:
        valid = batch["response_mask"].astype(bool)
        old = batch["old_log_probs"][valid]
        names, weights = matched_groups(batch["ref_log_prob"][valid] - old,
                                        batch["base_ref_log_prob"][valid] - old, seed)
    count = np.count_nonzero(weights[0, 0])
    params = tuple(model.parameters())
    norm = sum(d.square().sum() for d in direction).sqrt()
    if not norm.isfinite() or norm == 0:
        raise ValueError("invalid RL direction")
    scores = torch.zeros(weights.shape[:2], device=norm.device, dtype=torch.float64)
    offset = 0
    for ids, start in load_rollouts(path):
        if start == len(ids):
            continue
        tokens = torch.tensor(ids, device=norm.device)
        logits = model(tokens[None, :-1], use_cache=False).logits[0, start - 1:]
        logp = -torch.nn.functional.cross_entropy(logits, tokens[start:], reduction="none")
        w = torch.as_tensor(weights[:, :, offset:offset + len(logp)], device=norm.device)
        offset += len(logp)
        for i, j in np.ndindex(weights.shape[:2]):
            last = i == len(weights) - 1 and j == len(names) - 1
            grads = torch.autograd.grad((logp * w[i, j]).sum(), params, retain_graph=not last)
            scores[i, j] += sum((g * d).sum() for g, d in zip(grads, direction))
            del grads
    scores /= norm * count
    return {"positions_per_group": count, "seed": seed, "groups": names,
            "positive_per_group": int((weights[0, 0] > 0).sum()),
            "projections": scores.tolist(), "mean": scores.mean(0).tolist()}


def run(args):
    from transformers import AutoModelForCausalLM

    def load(path):
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval().to(args.device)

    initial = load(args.student)
    params = dict(initial.named_parameters())

    def delta(path):
        other = dict(load(path).named_parameters())
        if other.keys() != params.keys() or any(other[k].shape != p.shape for k, p in params.items()):
            raise ValueError("unaligned model parameters")
        return [other[k].detach() - p.detach() for k, p in params.items()
                if args.rollouts or ".layers." in k]

    direction = delta(args.rl)
    if args.rollouts:
        return projections(initial, direction, args.rollouts, args.seed)
    update = delta(args.trained)
    dot = sum((a * b).sum() for a, b in zip(direction, update))
    scale = sum(a.square().sum() for a in direction) * sum(b.square().sum() for b in update)
    if not direction or not scale.isfinite() or scale <= 0:
        raise ValueError("expected nonzero Transformer layer updates")
    return {"layer_cosine": (dot / scale.sqrt()).item()}
