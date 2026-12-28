"""Extract and score boxed answers after removing the thinking block."""

from __future__ import annotations

import re
import sys
from typing import Optional


_THINK_BLOCK_RE = re.compile(
    r"<think>.*?</think>", re.DOTALL | re.IGNORECASE,
)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)


def strip_think_block(text: str) -> str:
    """Exclude completed or truncated reasoning blocks before answer extraction."""
    if not text:
        return text
    open_match = _THINK_OPEN_RE.search(text)
    close_token = "</think>"
    low = text.lower()
    has_close = close_token in low
    if open_match and not has_close:
        return text[: open_match.start()]
    if not has_close:
        return text
    if open_match is None:
        # Dangling close (prompt-injected <think>): keep only the segment
        # after the final </think>.
        return text[low.rfind(close_token) + len(close_token):]
    result = _THINK_BLOCK_RE.sub("", text)
    leftover = _THINK_OPEN_RE.search(result)
    if leftover:
        result = result[: leftover.start()]
    return result


def _boxed_span_at(text: str, idx: int) -> Optional[str]:
    open_braces = 0
    for i in range(idx, len(text)):
        if text[i] == "{":
            open_braces += 1
        elif text[i] == "}":
            open_braces -= 1
            if open_braces == 0:
                return text[idx : i + 1]
    return None


def last_boxed_only_string(text: str) -> Optional[str]:
    last_any: Optional[str] = None
    last_nonempty: Optional[str] = None
    search_start = 0
    while True:
        b = text.find("\\boxed", search_start)
        f = text.find("\\fbox", search_start)
        candidates = [p for p in (b, f) if p >= 0]
        if not candidates:
            break
        idx = min(candidates)
        span = _boxed_span_at(text, idx)
        if span is None:
            break
        last_any = span
        if remove_boxed(span) not in (None, ""):
            last_nonempty = span
        search_start = idx + len(span)

    return last_nonempty if last_nonempty is not None else last_any


def remove_boxed(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    for prefix in ("\\boxed{", "\\fbox{"):
        if text.startswith(prefix) and text.endswith("}"):
            return text[len(prefix) : -1]
    return None


def verify_boxed_answer(
    predicted: Optional[str], ground_truth: str,
) -> bool:
    """Score with math_verify, falling back to stripped string equality on error."""
    if predicted is None or not str(predicted).strip():
        return False
    gt_str = "" if ground_truth is None else str(ground_truth)
    if not gt_str.strip():
        print(
            "[verify_boxed_answer] WARN: empty ground_truth; "
            "treating as unverifiable (returning False)",
            file=sys.stderr,
        )
        return False
    try:
        from math_verify import parse, verify

        return verify(
            parse("\\boxed{" + gt_str + "}"),
            parse("\\boxed{" + predicted + "}"),
        )
    except Exception:
        return predicted.strip() == gt_str.strip()
