"""Track how micro-batch gradients add up."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def summarize_gram(gram):
    gram = np.asarray(gram, dtype=np.float64)
    if (gram.ndim != 2 or gram.shape[0] != gram.shape[1] or
            not np.isfinite(gram).all() or (np.diag(gram) < 0).any() or
            not np.allclose(gram, gram.T)):
        raise ValueError("expected a finite symmetric gradient Gram matrix")
    norms = np.sqrt(np.diag(gram))
    i, j = np.tril_indices(len(gram), k=-1)
    dots = gram[i, j]
    denominators = norms[i] * norms[j]
    usable = denominators > 0
    conflict = float((dots[usable] < 0).mean()) if usable.any() else None
    norm_sum = float(norms.sum())
    retained = float(np.sqrt(max(gram.sum(), 0)))
    return {
        "pairwise_gradient_similarity": float((dots[usable] / denominators[usable]).clip(-1, 1).mean())
        if usable.any() else None,
        "conflict_rate": conflict,
        "conflict_rate_nonzero_pairs": conflict,
        "conflict_rate_all_pairs": float((dots < 0).mean()) if len(dots) else None,
        "valid_cosine_pairs": int(usable.sum()),
        "total_pairs": len(dots),
        "micro_batch_count": len(gram),
        "gradient_retention": min(retained / norm_sum, 1.0) if norm_sum else None,
        "micro_batch_norms": norms.tolist(),
    }


def summarize_file(path):
    with np.load(path, allow_pickle=False) as data:
        return summarize_gram(data["gram"])


class GradientObserver:
    """Sample fixed, stratified FSDP coordinates without modifying gradients."""

    def __init__(self, actor, count):
        import hashlib
        import torch

        if actor.config.use_dynamic_bsz or actor.scaler is not None:
            raise ValueError("gradient observation requires static, unscaled micro-batches")
        self.distributed = torch.distributed.is_initialized()
        rank = torch.distributed.get_rank() if self.distributed else 0
        params = tuple((name, p) for name, p in actor.actor_module.named_parameters() if p.requires_grad)
        total = sum(p.numel() for _, p in params)
        count = min(count, total)
        self.layout = []
        self.increments = []
        self.previous = None
        if not count:
            self.weight = 0
            return
        offset = int(hashlib.sha256(f"42:{rank}".encode()).hexdigest()[:8], 16) / 2**32
        indices = np.floor((np.arange(count) + offset) * total / count).astype(np.int64)
        self.weight = total / count
        start = 0
        for name, param in params:
            end = start + param.numel()
            local = indices[np.searchsorted(indices, start):np.searchsorted(indices, end)] - start
            if len(local):
                self.layout.append((name, param, torch.as_tensor(local, device=param.device), param.numel()))
            start = end

    def after_backward(self, device):
        import torch

        pieces = []
        for name, param, indices, expected_size in self.layout:
            if param.numel() != expected_size:
                raise RuntimeError(f"FSDP gradient shard changed shape: {name}")
            piece = (torch.zeros_like(indices, dtype=torch.float32) if param.grad is None
                     else param.grad.detach().reshape(-1)[indices].float())
            pieces.append(piece.to(device))
        current = torch.cat(pieces) if pieces else torch.empty(0, device=device)
        self.increments.append(current if self.previous is None else current - self.previous)
        self.previous = current

    def write(self, destination, step, minibatch):
        import torch

        samples = torch.stack(self.increments).double()
        gram = (samples @ samples.T) * self.weight
        if self.distributed:
            torch.distributed.all_reduce(gram)
            if torch.distributed.get_rank() != 0:
                return
        values = gram.cpu().numpy()
        summary = summarize_gram(values)
        root = Path(destination) / "gradients"
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"step_{step:08d}_minibatch_{minibatch:03d}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, gram=values)
        path.with_suffix(".json").write_text(json.dumps({
            **summary, "trainer_step": step, "minibatch": minibatch,
            "scope": "rank-reduced fixed gradient coordinates",
        }, indent=2) + "\n")
