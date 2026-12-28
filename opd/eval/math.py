"""Math prompts and boxed-answer scoring."""
from __future__ import annotations
from typing import Any
from .answer_extraction import strip_think_block, remove_boxed, last_boxed_only_string, verify_boxed_answer

MATH_INSTRUCTION = 'Please reason step by step, and put your final answer within \\boxed{}.'


def render_prompt(tokenizer: Any, problem: str) -> str:
    messages = [{'role': 'user', 'content': problem + '\n' + MATH_INSTRUCTION}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)


def boxed_answer_for_scoring(response: str) -> str | None:
    return remove_boxed(last_boxed_only_string(strip_think_block(response)))


def score_boxed_answer(boxed_answer: str | None, ground_truth: str) -> bool:
    return verify_boxed_answer(boxed_answer, ground_truth)


def pass_at_k(n: int, correct: int, k: int) -> float:
    """Unbiased per-problem estimator for k draws from n sampled responses."""
    from math import comb

    if not 1 <= k <= n or not 0 <= correct <= n:
        raise ValueError("require 1 <= k <= n and 0 <= correct <= n")
    return 1.0 if n - correct < k else 1.0 - comb(n - correct, k) / comb(n, k)


def aggregate_counts(counts, n, ks=()):
    """Return equally weighted benchmark scores and the macro average."""
    from statistics import fmean

    by_bench = {bench: fmean(x / n for x in values) * 100 for bench, values in counts.items()}
    results = {"by_benchmark": by_bench, f"macro_avg@{n}": fmean(by_bench.values())}
    if ks:
        by_k = {
            bench: {k: fmean(pass_at_k(n, c, k) for c in values) * 100 for k in ks}
            for bench, values in counts.items()
        }
        results.update(
            pass_at_k_by_benchmark=by_k,
            macro_pass_at_k={k: fmean(scores[k] for scores in by_k.values()) for k in ks},
        )
    return results
