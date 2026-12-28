"""Profile sampled-token sign mismatches across response stages, token categories, and selectors."""

from __future__ import annotations

import re

import numpy as np

from ..probe import top_quintile


STAGES = ("beginning", "middle", "end")
TOKEN_CATEGORIES = ("other", "format_token", "math_symbol", "logical_transition")
OTHER, FORMAT, MATH, TRANSITION = range(len(TOKEN_CATEGORIES))
FORMATTING = re.compile(
    r"[\r\n\t]+|```+|\$+|\\[\[\]()]|\\(?:boxed|begin|end)\b|</?(?:think|answer)>"
    r"|(?m:^[ \t]*(?:#{1,6}(?= )|[-*](?= )|\d+\.(?= )))"
)
MATH_SYMBOLS = re.compile(
    r"\\(?:frac|dfrac|tfrac|sqrt|times|cdot|div|pm|mp|leq?|geq?|neq|approx|equiv|infty|sum|prod|int|"
    r"lim|log|sin|cos|tan|binom|theta|alpha|beta|pi|in|notin|cup|cap)\b"
    r"|[=+−±∓×÷^<>≤≥≠≈≡∞∈∉∪∩∑∏√∫→⇒∴]"
    r"|(?:(?<=[\d)}])|(?<=\b[A-Za-z]))[-*/](?=\d|[({]|[A-Za-z]\b)"
    r"|(?<=\S)[ \t]+[-*/](?=[ \t]+\S)|(?<!\w)-(?=\d)"
)
TRANSITIONS = re.compile(
    r"\b(?:therefore|however|thus|hence|consequently|otherwise|nevertheless|because|"
    r"in other words|on the other hand|as a result|it follows that|by contrast|"
    r"first|next|then|finally|wait)\b",
    flags=re.IGNORECASE,
)


def load_batch(paths, *, include_responses=True):
    keys = ("response_mask", "old_log_probs", "ref_log_prob", "base_ref_log_prob")
    if include_responses:
        keys = ("responses", *keys)
    parts = {key: [] for key in keys}
    for rank, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as data:
            missing = sorted(set(keys) - set(data.files))
            if missing:
                raise ValueError(f"{path}: missing NPZ arrays {', '.join(missing)}")
            if len(paths) > 1 or {"rank", "world_size"}.intersection(data.files):
                if not {"rank", "world_size"}.issubset(data.files):
                    raise ValueError(f"{path}: expected rank and world_size for a rollout shard")
                if (int(data["rank"]), int(data["world_size"])) != (rank, len(paths)):
                    raise ValueError(f"{path}: provide all shards of one batch in rank order")
            shape = data["response_mask"].shape
            if len(shape) != 2:
                raise ValueError(f"{path}: expected a 2-D response mask")
            if include_responses and not np.issubdtype(data["responses"].dtype, np.integer):
                raise ValueError(f"{path}: expected integer response token IDs")
            for key in keys:
                values = data[key]
                if values.shape != shape:
                    raise ValueError(f"{path}: {key} must have the same shape as response_mask")
                parts[key].append(values)
    return tuple(parts[key][0] if len(paths) == 1 else np.concatenate(parts[key]) for key in keys)


def load_gaps(paths, *, include_responses=True):
    parts = load_batch(paths, include_responses=include_responses)
    responses, valid, student, probed, reference = parts if include_responses else (None, *parts)
    valid = valid.astype(bool)
    student, probed, reference = (values[valid].astype(np.float32) for values in (student, probed, reference))
    if not student.size or not all(np.isfinite(values).all() for values in (student, probed, reference)):
        raise ValueError(f"{paths[0]}: expected finite log probabilities at valid response positions")
    return responses, valid, probed - student, reference - student


def summarize_overlap(batches):
    """Measure overlap between probed-teacher and reference-teacher top-20% and mask-target sets."""
    names = ("top20", "mask_targets")
    totals = np.zeros((len(names), 4), dtype=np.int64)
    valid_total = 0
    reports = []

    def metrics(counts):
        probed, reference, intersection, union = map(int, counts)
        return {
            "probed_token_count": probed,
            "reference_token_count": reference,
            "intersection_token_count": intersection,
            "union_token_count": union,
            "jaccard": intersection / union if union else None,
            "overlap": intersection / min(probed, reference) if min(probed, reference) else None,
        }

    for paths in batches:
        _, valid, probed_gap, reference_gap = load_gaps(paths, include_responses=False)
        probed_top = np.zeros(probed_gap.size, dtype=bool)
        reference_top = np.zeros(reference_gap.size, dtype=bool)
        probed_top[top_quintile(np.abs(probed_gap))] = True
        reference_top[top_quintile(np.abs(reference_gap))] = True
        disagreement = np.sign(probed_gap) * np.sign(reference_gap) == -1
        populations = (
            (probed_top, reference_top),
            (probed_top & disagreement, reference_top & disagreement),
        )
        counts = np.array([
            [probed.sum(), reference.sum(), (probed & reference).sum(), (probed | reference).sum()]
            for probed, reference in populations
        ], dtype=np.int64)
        totals += counts
        valid_total += int(valid.sum())
        reports.append({
            "rollout_batch": [str(path.resolve()) for path in paths],
            "valid_token_count": int(valid.sum()),
            **{name: metrics(row) for name, row in zip(names, counts, strict=True)},
        })
    return {
        "selection_scope": "valid sampled response positions within each complete rollout batch",
        "probed_log_prob_field": "ref_log_prob",
        "reference_log_prob_field": "base_ref_log_prob",
        "valid_token_count": valid_total,
        **{name: metrics(row) for name, row in zip(names, totals, strict=True)},
        "per_batch": reports,
    }


def response_categories(ids, conflict, tokenizer, special_ids):
    """Track character spans across raw tokens, preserving multi-token UTF-8 sequences."""
    from tokenizers.decoders import DecodeStream

    stream = DecodeStream(skip_special_tokens=False)
    chunks, spans = [], []
    position = pending = 0
    for index, token_id in enumerate(ids):
        decoded = stream.step(tokenizer, token_id)
        if decoded is not None:
            end = position + len(decoded)
            spans.extend([(position, end)] * (index + 1 - pending))
            chunks.append(decoded)
            pending = index + 1
            position = end
    if pending < len(ids):
        tail = tokenizer.decode(ids[pending:], skip_special_tokens=False)
        spans.extend([(position, position + len(tail))] * (len(ids) - pending))
        chunks.append(tail)
    response = "".join(chunks)
    labels = np.zeros(len(response), dtype=np.uint8)
    for pattern, label in ((MATH_SYMBOLS, MATH), (FORMATTING, FORMAT), (TRANSITIONS, TRANSITION)):
        for match in pattern.finditer(response):
            labels[match.start():match.end()] = label
    for index in np.flatnonzero(conflict):
        start, end = spans[index]
        if ids[index] in special_ids or response[start:end].isspace():
            yield FORMAT
        else:
            yield int(labels[start:end].max(initial=OTHER))


def summarize(batches, tokenizer, rank_by):
    """Profile top-20% sign mismatches by response third (beginning/middle/end) and lexical class."""
    counts = np.zeros((3, len(STAGES)), dtype=np.int64)
    categories = np.zeros(len(TOKEN_CATEGORIES), dtype=np.int64)
    special_ids = {idx for idx, token in tokenizer.get_added_tokens_decoder().items() if token.special}
    for paths in batches:
        responses, valid, probed_gap, reference_gap = load_gaps(paths)
        rank_gap = reference_gap if rank_by == "reference" else probed_gap
        top = np.zeros(probed_gap.size, dtype=bool)
        top[top_quintile(np.abs(rank_gap))] = True
        conflict = top & (np.sign(probed_gap) * np.sign(reference_gap) == -1)

        lengths = valid.sum(axis=1)
        boundaries = np.cumsum(lengths)
        for ids, row_top, row_conflict in zip(
            (row[mask] for row, mask in zip(responses, valid, strict=True)),
            np.split(top, boundaries[:-1]),
            np.split(conflict, boundaries[:-1]),
            strict=True,
        ):
            if not len(ids):
                continue
            # Partition valid tokens into three equal-length response thirds by token midpoint.
            stage = 3 * (2 * np.arange(len(ids)) + 1) // (2 * len(ids))
            for totals, index in zip(counts, (stage, stage[row_top], stage[row_conflict]), strict=True):
                totals += np.bincount(index, minlength=len(STAGES))
            if row_conflict.any():
                labels = list(response_categories(ids.tolist(), row_conflict, tokenizer, special_ids))
                categories += np.bincount(labels, minlength=len(TOKEN_CATEGORIES))

    def ratio(numerator, denominator):
        return int(numerator) / int(denominator) if denominator else None

    valid_total, top_total, conflict_total = (int(row.sum()) for row in counts)
    return {
        "valid_token_count": valid_total,
        "top20_token_count": top_total,
        "conflict_token_count": conflict_total,
        "stages": {
            name: {
                "valid_token_count": int(valid_count),
                "top20_token_count": int(top_count),
                "conflict_token_count": int(conflict_count),
                "conflict_share": ratio(conflict_count, conflict_total),
                "conflict_rate": ratio(conflict_count, valid_count),
                "conflict_rate_within_top20": ratio(conflict_count, top_count),
            }
            for name, (valid_count, top_count, conflict_count) in zip(STAGES, counts.T, strict=True)
        },
        "token_categories": {
            name: {"count": int(count), "conflict_share": ratio(count, conflict_total)}
            for name, count in zip(TOKEN_CATEGORIES, categories, strict=True)
        },
    }


def run(args):
    batches = [[path] for path in args.rollouts] if args.rollouts else args.shards
    paths = [path.resolve() for batch in batches for path in batch]
    if len(paths) != len(set(paths)):
        raise ValueError("each rollout NPZ may be used only once")
    if args.overlap_only:
        return {
            "rollout_batches": [[str(path.resolve()) for path in batch] for batch in batches],
            **summarize_overlap(batches),
        }
    from tokenizers import Tokenizer

    return {
        "rollout_batches": [[str(path.resolve()) for path in batch] for batch in batches],
        "tokenizer": str(args.tokenizer.resolve()),
        "ranking_log_prob_field": "base_ref_log_prob" if args.rank_by == "reference" else "ref_log_prob",
        **summarize(batches, Tokenizer.from_file(str(args.tokenizer)), args.rank_by),
    }
