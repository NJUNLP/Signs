"""Score shared student prefixes with two frozen teachers and diagnose advantage sign mismatches."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..probe import top_quintile


def _gap_distribution(gaps: np.ndarray) -> dict:
    abs_gaps = np.abs(gaps)
    return {
        "positive_rate": float((gaps > 0).mean()),
        "negative_rate": float((gaps < 0).mean()),
        "zero_rate": float((gaps == 0).mean()),
        "mean": float(gaps.mean()),
        "abs_mean": float(abs_gaps.mean()),
        "rms": float(np.sqrt(np.mean(gaps * gaps))),
        "abs_quantiles": {
            "p50": float(np.quantile(abs_gaps, 0.50)),
            "p80": float(np.quantile(abs_gaps, 0.80)),
            "p95": float(np.quantile(abs_gaps, 0.95)),
        },
    }


def summarize_dual_teacher_advantages(
    student_lp,
    teacher_lp,
    reference_lp=None,
    valid_mask=None,
    *,
    log_prob_floor: float = -10.0,
    advantage_clip: tuple[float, float] = (-10.0, 10.0),
) -> dict:
    """Summarize sign/magnitude distribution, conflict D, Top-20% overlap, and sandwiching."""
    student = np.asarray(student_lp, dtype=np.float32)
    teacher = np.asarray(teacher_lp, dtype=np.float32)
    reference = None if reference_lp is None else np.asarray(reference_lp, dtype=np.float32)
    if valid_mask is None:
        if student.ndim != 1 or teacher.shape != student.shape:
            raise ValueError("1D log-prob arrays must have matching shapes when valid_mask is omitted")
        if reference is not None and reference.shape != student.shape:
            raise ValueError("reference log-probs must match student shape")
        valid = np.ones_like(student, dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        arrays = (student, teacher) if reference is None else (student, teacher, reference)
        if any(arr.shape != valid.shape for arr in arrays):
            raise ValueError("log-prob arrays and valid_mask must have identical shapes")

    if not valid.any():
        raise ValueError("dual-teacher diagnostics require at least one valid token")
    s_raw = student[valid]
    t_raw = teacher[valid]
    if not (np.isfinite(s_raw).all() and np.isfinite(t_raw).all()):
        raise ValueError("dual-teacher diagnostics received nonfinite valid log probabilities")

    s_clamped = np.maximum(s_raw, log_prob_floor)
    t_gap = np.clip(np.maximum(t_raw, log_prob_floor) - s_clamped, advantage_clip[0], advantage_clip[1])
    report = {
        "valid_token_count": int(s_raw.size),
        "population": "valid sampled response tokens on student prefixes",
        "distribution_log_prob_floor": log_prob_floor,
        "distribution_advantage_clip": list(advantage_clip),
        "comparison_gaps": "raw teacher minus student log probabilities",
        "teacher": _gap_distribution(t_gap),
    }
    if reference is None:
        return report

    r_raw = reference[valid]
    if not np.isfinite(r_raw).all():
        raise ValueError("dual-teacher diagnostics received nonfinite reference log probabilities")
    r_gap = np.clip(np.maximum(r_raw, log_prob_floor) - s_clamped, advantage_clip[0], advantage_clip[1])
    report["reference"] = _gap_distribution(r_gap)

    t_sign = np.sign(t_raw - s_raw)
    r_sign = np.sign(r_raw - s_raw)
    agree = (t_sign * r_sign) > 0
    disagree = (t_sign * r_sign) < 0
    # On sampled tokens, p_S strictly between p_T and p_R is equivalent to opposite raw signs.
    sandwich = ((t_raw > s_raw) & (s_raw > r_raw)) | ((r_raw > s_raw) & (s_raw > t_raw))

    t_top = np.zeros(s_raw.size, dtype=bool)
    r_top = np.zeros(s_raw.size, dtype=bool)
    t_top[top_quintile(np.abs(t_raw - s_raw))] = True
    r_top[top_quintile(np.abs(r_raw - s_raw))] = True
    overlap = t_top & r_top
    union = t_top | r_top

    report["comparison"] = {
        "agreement_count": int(agree.sum()),
        "agreement_rate": float(agree.mean()),
        "disagreement_count": int(disagree.sum()),
        "disagreement_rate": float(disagree.mean()),
        "teacher_pos_ref_neg_rate": float(((t_sign > 0) & (r_sign < 0)).mean()),
        "teacher_neg_ref_pos_rate": float(((t_sign < 0) & (r_sign > 0)).mean()),
        "probability_sandwich_count": int(sandwich.sum()),
        "probability_sandwich_rate": float(sandwich.mean()),
        "top20_overlap_count": int(overlap.sum()),
        "top20_overlap_rate": float(overlap.sum() / r_top.sum()) if r_top.any() else None,
        "top20_jaccard": float(overlap.sum() / union.sum()) if union.any() else None,
        "disagreement_rate_in_ref_top20": float(disagree[r_top].mean()) if r_top.any() else None,
        "disagreement_rate_in_teacher_top20": float(disagree[t_top].mean()) if t_top.any() else None,
    }
    return report


def summarize_rl_shift(student, teacher, checkpoint, base, valid_mask):
    """Compare the current OPD direction with the change from the base to the RL checkpoint."""
    valid = np.asarray(valid_mask, dtype=bool)
    arrays = [np.asarray(x, dtype=np.float32) for x in (student, teacher, checkpoint, base)]
    if not valid.any() or any(x.shape != valid.shape or not np.isfinite(x[valid]).all() for x in arrays):
        raise ValueError("expected aligned, finite log probabilities on valid response tokens")
    old, probed, frozen, initial = (x[valid] for x in arrays)
    shift = frozen - initial
    opposite = np.sign(probed - old) * np.sign(shift) < 0
    top = top_quintile(np.abs(shift))
    return {
        "valid_token_count": int(shift.size),
        "disagreement_rate": float(opposite.mean()),
        "top20_token_count": int(top.size),
        "top20_disagreement_count": int(opposite[top].sum()),
        "disagreement_rate_in_top20": float(opposite[top].mean()) if top.size else None,
    }


def summarize_rollout_npz(
    path: Path,
    *,
    log_prob_floor: float = -10.0,
    advantage_clip: tuple[float, float] = (-10.0, 10.0),
) -> dict:
    """Analyze saved trainer ``coefficients/step_*.npz`` log probabilities on CPU."""
    with np.load(path, allow_pickle=False) as data:
        required = ("old_log_probs", "ref_log_prob", "response_mask")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(
                f"{path} is missing {', '.join(missing)} for zero-GPU rollout diagnostics; "
                "pass --student, --reference, and --other to rescore prefixes"
            )
        reference = data["base_ref_log_prob"] if "base_ref_log_prob" in data else None
        diagnostics = summarize_dual_teacher_advantages(
            data["old_log_probs"],
            data["ref_log_prob"],
            reference,
            data["response_mask"],
            log_prob_floor=log_prob_floor,
            advantage_clip=advantage_clip,
        )
        if reference is not None and "base_log_prob" in data:
            diagnostics["rl_shift"] = summarize_rl_shift(
                data["old_log_probs"], data["ref_log_prob"], reference, data["base_log_prob"], data["response_mask"]
            )
    return {
        "mode": "saved_logprobs",
        "rollouts": str(Path(path).resolve()),
        "has_reference_teacher": reference is not None,
        "advantage_diagnostics": diagnostics,
    }


def load_rollouts(path):
    """Yield token IDs and the start of each response in the unpadded sequence."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            for ids, attention, response in zip(
                    data["input_ids"], data["attention_mask"], data["response_mask"], strict=True):
                prompt_width = len(ids) - len(response)
                attention = attention.astype(bool)
                response = response.astype(bool)
                count = int(response.sum())
                if not np.array_equal(response, np.arange(len(response)) < count):
                    raise ValueError("expected a contiguous response starting after the prompt")
                if not attention[prompt_width:][response].all():
                    raise ValueError("valid response extends into attention padding")
                prompt = ids[:prompt_width][attention[:prompt_width]].tolist()
                yield prompt + ids[prompt_width:][response].tolist(), len(prompt)
    else:
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    ids, start = row["input_ids"], row["response_start"]
                    if (not isinstance(ids, list) or type(start) is not int or
                            any(type(token) is not int or token < 0 for token in ids)):
                        raise ValueError("rollouts require a token-ID list and integer response_start")
                    if not 0 < start <= len(ids):
                        raise ValueError("response_start must follow a nonempty prompt and lie within input_ids")
                    yield ids, start


def summarize_signs(student, reference, first_ids, second_ids, shared_logprobs, *, other_sampled=None):
    shared = first_ids == second_ids
    student_at_top, first_at_top, second_at_top = shared_logprobs
    first_sign = np.sign(first_at_top - student_at_top)
    second_sign = np.sign(second_at_top - student_at_top)
    opposing = shared & (first_sign * second_sign == -1)
    ref_pos_other_neg = shared & (first_sign > 0) & (second_sign < 0)
    ref_neg_other_pos = shared & (first_sign < 0) & (second_sign > 0)
    top = top_quintile(np.abs(reference - student))
    top_mask = np.zeros(len(student), dtype=bool)
    top_mask[top] = True
    top_shared = shared & top_mask
    top_opposing = opposing & top_mask
    ref_gap = reference - student
    summary = {
        "scored_prefixes": len(student),
        "teacher_top1_agreement_count": int(shared.sum()),
        "teacher_top1_agreement": float(shared.mean()),
        "same_top1_opposite_sign_count": int(opposing.sum()),
        "same_top1_opposite_sign_rate_all_prefixes": float(opposing.mean()),
        "opposite_sign_rate_given_same_top1": int(opposing.sum()) / int(shared.sum()) if shared.any() else None,
        "reference_positive_other_negative_count": int(ref_pos_other_neg.sum()),
        "reference_negative_other_positive_count": int(ref_neg_other_pos.sum()),
        "top20": {
            "scored_prefixes": int(top_mask.sum()),
            "teacher_top1_agreement_count": int(top_shared.sum()),
            "teacher_top1_agreement": int(top_shared.sum()) / int(top_mask.sum()) if top_mask.any() else None,
            "same_top1_opposite_sign_count": int(top_opposing.sum()),
            "same_top1_opposite_sign_rate_all_prefixes": (
                int(top_opposing.sum()) / int(top_mask.sum()) if top_mask.any() else None
            ),
            "opposite_sign_rate_given_same_top1": (
                int(top_opposing.sum()) / int(top_shared.sum()) if top_shared.any() else None
            ),
        },
        "reference_sampled_negative_rate": float((ref_gap < 0).mean()),
        "top20_reference_sampled_negative_rate": float((ref_gap[top_mask] < 0).mean()) if top_mask.any() else None,
    }
    if other_sampled is not None:
        other_gap = other_sampled - student
        summary.update(
            other_sampled_negative_rate=float((other_gap < 0).mean()),
            top20_other_sampled_negative_rate=float((other_gap[top_mask] < 0).mean()) if top_mask.any() else None,
        )
    return summary, opposing, top


def score_model(path, rows, device, targets=None, *, temperature: float = 1.0,
                top_k=16, topk_hits=None, top16_hits=None):
    import torch
    from transformers import AutoModelForCausalLM

    if top16_hits is not None:
        if top_k != 16 or topk_hits is not None:
            raise ValueError("top16_hits requires K=16 and no topk_hits")
        topk_hits = top16_hits
    if (isinstance(temperature, bool) or
            not isinstance(temperature, (int, float)) or
            not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("temperature must be a positive finite number")
    temperature = float(temperature)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, trust_remote_code=False).to(device).eval()
    sampled, top_ids, other = [], [], []
    with torch.inference_mode():
        for index, (ids, start) in enumerate(rows):
            tokens = torch.tensor(ids, dtype=torch.long, device=device)
            labels = tokens[start:]
            query = None if targets is None else torch.tensor(targets[index], dtype=torch.long, device=device)
            batch_sampled, batch_top, batch_other = [], [], []
            inputs = tokens[:-1][None, :]
            # The pinned Qwen2 and OLMo-2 heads are plain linear projections;
            # keep their vocabulary-sized temporary bounded on long rollouts.
            if model.config.model_type in ("qwen2", "olmo2"):
                hidden = model.base_model(input_ids=inputs, use_cache=False).last_hidden_state[0, start - 1:]
                chunks = (model.get_output_embeddings()(part) for part in hidden.split(128))
            else:
                # Other architectures can scale or soft-cap logits after the head.
                scores = model(input_ids=inputs, use_cache=False).logits[0, start - 1:]
                chunks = scores.split(128)
            offset = 0
            for logits in chunks:
                logits = logits.float()
                if temperature != 1.0:
                    logits = logits / temperature
                stop = offset + logits.shape[0]
                norm = torch.logsumexp(logits, dim=-1)
                batch_sampled.extend((logits.gather(1, labels[offset:stop, None])[:, 0] - norm).cpu().tolist())
                values, top = logits.max(dim=-1)
                if topk_hits is not None:
                    if not 1 <= top_k <= logits.size(-1):
                        raise ValueError("top_k must be between 1 and the teacher vocabulary size")
                    candidate_ids = logits.topk(top_k, dim=-1).indices
                    topk_hits.extend((candidate_ids == labels[offset:stop, None]).any(-1).tolist())
                batch_top.extend(top.cpu().tolist())
                values = values if query is None else logits.gather(1, query[offset:stop, None])[:, 0]
                batch_other.extend((values - norm).cpu().tolist())
                offset = stop
            sampled.append(batch_sampled)
            top_ids.append(batch_top)
            other.append(batch_other)
    return sampled, top_ids, other


def _validate_temperature(value, flag: str) -> float:
    if (isinstance(value, bool) or
            not isinstance(value, (int, float)) or
            not math.isfinite(value) or value <= 0):
        raise ValueError(f"{flag} must be a positive finite number")
    return float(value)


def run(args):
    raw_teacher_temp = getattr(args, "teacher_temperature", None)
    raw_ref_temp = getattr(args, "reference_temperature", None)
    raw_other_temp = getattr(args, "other_temperature", None)
    top_k = getattr(args, "top_k", None)
    model_args = (args.student, args.reference, args.other)
    if all(value is None for value in model_args):
        if top_k is not None:
            raise ValueError("--top-k requires model rescoring")
        if any(value is not None for value in (raw_teacher_temp, raw_ref_temp, raw_other_temp)):
            raise ValueError(
                "--teacher-temperature / --reference-temperature / --other-temperature apply only when rescoring models; "
                "saved .npz logprobs already reflect the training teacher temperature"
            )
        if Path(args.rollouts).suffix != ".npz":
            raise ValueError(
                "JSONL rollouts require --student, --reference, and --other; "
                "omit model flags only for saved trainer step_*.npz files"
            )
        return summarize_rollout_npz(Path(args.rollouts))
    if any(value is None for value in model_args):
        raise ValueError("pass all three of --student, --reference, and --other, or omit all three for .npz mode")

    teacher_temperature = _validate_temperature(
        1.0 if raw_teacher_temp is None else raw_teacher_temp,
        "--teacher-temperature",
    )
    reference_temperature = _validate_temperature(
        teacher_temperature if raw_ref_temp is None else raw_ref_temp,
        "--reference-temperature",
    )
    other_temperature = _validate_temperature(
        teacher_temperature if raw_other_temp is None else raw_other_temp,
        "--other-temperature",
    )

    import torch
    from transformers import AutoTokenizer

    model_paths = model_args
    tokenizers = [AutoTokenizer.from_pretrained(path, trust_remote_code=False) for path in model_paths]
    tokenizer = tokenizers[0]
    if any(t.get_vocab() != tokenizer.get_vocab() for t in tokenizers[1:]):
        raise ValueError("the student and teachers must share identical token IDs")
    rows = [(ids, start) for ids, start in load_rollouts(args.rollouts) if start < len(ids)]
    if not rows or any(start <= 0 for _, start in rows):
        raise ValueError("expected at least one rollout with a nonempty prompt and response")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    top_k = 16 if top_k is None else top_k
    ref_hits, other_hits = [], []
    ref, ref_top, ref_lp = score_model(args.reference, rows, device, temperature=reference_temperature,
                                       top_k=top_k, topk_hits=ref_hits)
    other_sampled, other_top, other_lp = score_model(args.other, rows, device, temperature=other_temperature,
                                                     top_k=top_k, topk_hits=other_hits)
    student, _, student_lp = score_model(args.student, rows, device, targets=ref_top, temperature=1.0)

    def flatten(values):
        return np.concatenate(values)

    flat_student, flat_ref, flat_other = flatten(student), flatten(ref), flatten(other_sampled)
    summary, opposite, top = summarize_signs(
        flat_student, flat_ref, flatten(ref_top), flatten(other_top),
        tuple(map(flatten, (student_lp, ref_lp, other_lp))),
        other_sampled=flatten(other_sampled),
    )
    shared = np.logical_and(ref_hits, other_hits)
    mismatch = (flat_ref - flat_student) * (flat_other - flat_student) < 0
    summary[f"sampled_top{top_k}"] = {
        "both_count": int(shared.sum()),
        "both_rate": float(shared.mean()),
        "mismatch_rate_given_both": float(mismatch[shared].mean()) if shared.any() else None,
        "both_rate_given_mismatch": float(shared[mismatch].mean()) if mismatch.any() else None,
    }
    advantage_diagnostics = summarize_dual_teacher_advantages(
        flat_student, flat_other, flat_ref,
    )
    offsets = np.cumsum([0] + [len(ids) - start for ids, start in rows])
    cases = []
    for pos in top[opposite[top]][::-1][:args.max_cases]:
        row = int(np.searchsorted(offsets, pos, side="right") - 1)
        offset = int(pos - offsets[row])
        ids, start = rows[row]
        token = ref_top[row][offset]
        cases.append({
            "rollout_index": row, "response_position": offset, "token_id": token,
            "token": tokenizer.decode([token], clean_up_tokenization_spaces=False),
            "prefix_excerpt": tokenizer.decode(ids[max(0, start + offset - 64):start + offset]),
            "student_probability": float(np.exp(student_lp[row][offset])),
            "reference_probability": float(np.exp(ref_lp[row][offset])),
            "other_probability": float(np.exp(other_lp[row][offset])),
        })
    return {
        "summary": summary,
        "advantage_diagnostics": advantage_diagnostics,
        "cases": cases,
        "models": list(map(str, model_paths)),
        "teacher_temperature": teacher_temperature,
        "reference_temperature": reference_temperature,
        "other_temperature": other_temperature,
        "rollouts": str(Path(args.rollouts).resolve()),
    }
