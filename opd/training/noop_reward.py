"""Return zero task reward for OPD."""
from typing import Any


def reward_func(data_source: str, solution_str: str, ground_truth: Any,
                extra_info: dict[str, Any] | None = None, **_: Any) -> dict[str, float]:
    return {"score": 0.0}
