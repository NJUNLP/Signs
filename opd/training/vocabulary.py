"""Constrain synchronous vLLM sampling to shared teacher/student token IDs."""
from __future__ import annotations

from functools import wraps
import importlib
import os
from typing import Any


def guarded_sampling_factory(original: Any, bound: int):
    """Return real SamplingParams objects while enforcing common support."""
    if bound <= 0:
        raise ValueError("shared vocabulary bound must be positive")
    if not hasattr(original(), "allowed_token_ids"):
        raise RuntimeError("installed vLLM SamplingParams lacks allowed_token_ids; vocabulary guard unavailable")
    allowed = list(range(bound))

    @wraps(original)
    def factory(*args: Any, **kwargs: Any):
        if args:
            raise ValueError("guarded SamplingParams requires keyword arguments")
        supplied = kwargs.get("allowed_token_ids")
        if supplied is not None and list(supplied) != allowed:
            raise ValueError("sampling override conflicts with the shared vocabulary bound")
        kwargs["allowed_token_ids"] = allowed
        return original(**kwargs)

    factory._opd_shared_vocab_size = bound
    return factory


def validate_response_token_ids(responses: Any, bound: int) -> None:
    """Accept torch tensors (runtime) or NumPy arrays (CPU inspection)."""
    count = responses.numel() if callable(getattr(responses, "numel", None)) else responses.size
    if count and (int(responses.min().item()) < 0 or int(responses.max().item()) >= bound):
        raise RuntimeError("rollout produced a token outside the shared teacher/student vocabulary")


def install(module: Any, bound: int) -> None:
    """Patch only the selected runtime module, idempotently within each worker."""
    previous = getattr(module, "_opd_shared_vocab_size", None)
    if previous is not None:
        if previous != bound:
            raise RuntimeError("cannot reuse a worker with a different shared vocabulary bound")
        return
    module.SamplingParams = guarded_sampling_factory(module.SamplingParams, bound)
    original_generate = module.vLLMRollout.generate_sequences

    @wraps(original_generate)
    def generate_sequences(self: Any, *args: Any, **kwargs: Any):
        result = original_generate(self, *args, **kwargs)
        responses = result.batch["responses"]
        validate_response_token_ids(responses, bound)
        return result

    module.vLLMRollout.generate_sequences = generate_sequences
    module._opd_shared_vocab_size = bound
    print(f"[opd-vocab] synchronous_sampling_guard=installed shared_vocab_size={bound}", flush=True)


def install_from_environment() -> None:
    raw = os.environ.get("OPD_SHARED_VOCAB_SIZE")
    if not raw:
        raise RuntimeError("OPD_SHARED_VOCAB_SIZE is required when vocabulary guard is enabled")
    bound = int(raw)
    module = importlib.import_module("verl.workers.rollout.vllm_rollout.vllm_rollout_spmd")
    install(module, bound)


if os.environ.get("OPD_ENABLE_VOCAB_GUARD") == "1":
    install_from_environment()
