"""Projected parquet cache for the large LiveCodeBench v6 execution-test column."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable


def cache_dir(env_var: str = "LCB_CACHE_DIR", default: str = "") -> Path:
    fallback = default or str(Path(tempfile.gettempdir()) / "opd-eval/lcb-cache")
    return Path(os.environ.get(env_var, fallback)).expanduser()


def cache_key(recipe: tuple, shard_paths: Iterable[Path]) -> str:
    from ..config import digest

    signature = {
        "recipe": list(recipe),
        "shards": sorted(
            [p.name, p.stat().st_size, digest(p)] for p in shard_paths
        ),
    }
    return hashlib.sha1(
        json.dumps(signature, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def cache_path(namespace: str, key: str, *, root: Path | None = None) -> Path:
    root = root if root is not None else cache_dir()
    return root / f"{namespace.replace('/', '_')}__{key}.parquet"


def _build_table(rows: list[dict]) -> Any:
    import pyarrow as pa

    # Use large_string to avoid Arrow's 2 GiB string offset limit on test payloads.
    if not rows:
        return pa.table({})
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    arrays: list[Any] = []
    for key in keys:
        values = [row.get(key) for row in rows]
        sample = next((v for v in values if v is not None), None)
        if isinstance(sample, str):
            arrays.append(pa.array(values, type=pa.large_string()))
        else:
            arrays.append(pa.array(values))
    return pa.Table.from_arrays(arrays, names=keys)


def _write_parquet(path: Path, rows: list[dict]) -> None:
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(_build_table(rows), tmp)
    tmp.replace(path)


def _read_parquet(path: Path, *, drop_columns: "set[str] | None" = None) -> list[dict]:
    import pyarrow.parquet as pq

    columns: "list[str] | None" = None
    if drop_columns:
        names = pq.read_schema(path).names
        columns = [name for name in names if name not in drop_columns]
    return pq.read_table(path, columns=columns).to_pylist()


def load_or_build(
    namespace: str,
    recipe: tuple,
    shard_paths: list[Path],
    build_fn: Callable[[], list[dict]],
    *,
    drop_columns: "set[str] | None" = None,
    root: Path | None = None,
    log: "Callable[[str, str], Any] | None" = None,
) -> "tuple[list[dict], str]":
    """Return projected (rows, status_tag) from parquet cache or build_fn."""

    def _emit(level: str, msg: str) -> None:
        if log is not None:
            log(level, msg)

    path = cache_path(namespace, cache_key(recipe, shard_paths), root=root)

    try:
        if path.is_file():
            return _read_parquet(path, drop_columns=drop_columns), "cache hit"
    except Exception as exc:
        _emit("info", f"{namespace}: cache read skipped ({exc})")

    rows = build_fn()
    try:
        _write_parquet(path, rows)
        return _read_parquet(path, drop_columns=drop_columns), "built+cached"
    except Exception as exc:
        _emit("info", f"{namespace}: cache write skipped ({exc})")
        if drop_columns:
            rows = [
                {k: v for k, v in row.items() if k not in drop_columns} for row in rows
            ]
        return rows, "built (uncached)"
