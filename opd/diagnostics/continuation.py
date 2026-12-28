"""Continue AIME responses from the first quarter of the student's output."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from statistics import fmean

from ..config import load, workspace_paths
from ..eval.math import boxed_answer_for_scoring, render_prompt, score_boxed_answer
from ..training.train import digest, runtime_identity, write_json


STEPS = (0, 40, 100, 200)
BENCHMARKS = ("aime24", "aime25")
PREFIX_DIVISOR = 4
QUESTIONS = 30


def build_plan(args, model_map):
    sources = {}
    for item in args.evaluation:
        step, sep, folder = item.partition("=")
        if not (sep and step.isdecimal() and folder) or int(step) in sources:
            raise ValueError("--evaluation requires a unique STEP=DIR for each checkpoint")
        sources[int(step)] = str(Path(folder).expanduser().resolve())
    if not sources or set(sources).difference(STEPS) or (not args.smoke and len(sources) != len(STEPS)):
        raise ValueError("the paper comparison requires evaluations at steps 0, 40, 100, and 200")
    if len(set(sources.values())) != len(sources):
        raise ValueError("each step requires its own evaluation directory")

    devices = args.gpus.split(",")
    if not re.fullmatch(r"\d+(,\d+)*", args.gpus) or len(set(devices)) != len(devices):
        raise ValueError("--gpus requires distinct comma-separated device IDs")
    specs = load("assets.json")["models"]
    root = workspace_paths()["models"]
    models = {}
    for role, key in (("student", "strong_teacher"), ("teacher", "deepcoder_teacher")):
        spec = specs[key]
        path = Path(model_map.get(key, root / spec["directory"])).expanduser().resolve()
        models[role] = {**spec, "path": str(path)}
    protocol = load("evaluation.json")["domains"]["math"]
    return {
        "evaluations": sources, "benchmarks": BENCHMARKS, "devices": devices,
        "mode": "smoke" if args.smoke else "full", "output": str(args.output.resolve()),
        "prefix_fraction": 1 / PREFIX_DIVISOR, "models": models,
        "samples_per_question": protocol["samples"],
        "temperature": protocol["temperature"], "top_p": protocol["top_p"],
        "max_response_tokens": protocol["max_response_tokens"], "max_model_len": 35840,
        "seed_policy": "student sample index reused across checkpoints",
    }


def matches_student_tokenizer(manifest, student, student_sha, student_config_sha=None):
    if manifest["tokenizer_sha256"] == student_sha:
        manifest_cfg_sha = manifest.get("tokenizer_config_sha256")
        if manifest_cfg_sha is not None and student_config_sha is not None:
            if manifest_cfg_sha == student_config_sha:
                return True
        elif not manifest.get("model"):
            return True
    if not manifest.get("model"):
        return False
    # Verify template, special tokens, and backend tokenizer even when
    # tokenizer.json matches (chat_template lives in tokenizer_config.json)
    # or was reserialized on checkpoint export.
    from transformers import AutoTokenizer

    model = Path(manifest["model"])
    if not (model / "tokenizer.json").is_file() or digest(model / "tokenizer.json") != manifest["tokenizer_sha256"]:
        return False
    exported = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    return (exported.chat_template == student.chat_template and
            exported.special_tokens_map == student.special_tokens_map and
            json.loads(exported.backend_tokenizer.to_str()) == json.loads(student.backend_tokenizer.to_str()))


def read_jobs(plan, student, teacher):
    paired_questions, jobs, receipts = None, [], {}
    student_dir = Path(plan["models"]["student"]["path"])
    student_sha = digest(student_dir / "tokenizer.json")
    student_config_path = student_dir / "tokenizer_config.json"
    student_config_sha = digest(student_config_path) if student_config_path.is_file() else None
    expected = {(bench, item, sample) for bench in BENCHMARKS
                for item in range(QUESTIONS) for sample in range(plan["samples_per_question"])}

    for step, folder in sorted(plan["evaluations"].items()):
        root = Path(folder)
        manifest = json.loads((root / "manifest.json").read_text())
        summary = json.loads((root / "summary.json").read_text())
        protocol = manifest["protocol"]
        if (summary.get("status") != "complete" or manifest["domain"] != "math" or
                manifest["mode"] != "full" or
                (protocol["samples"], protocol["temperature"], protocol["top_p"],
                 manifest["effective_max_tokens"]) !=
                (plan["samples_per_question"], plan["temperature"], plan["top_p"], plan["max_response_tokens"]) or
                not matches_student_tokenizer(manifest, student, student_sha, student_config_sha)):
            raise ValueError(f"step {step} requires a completed, matched Math Avg@16 evaluation")
        if (("step" in manifest and (manifest["step"] or 0) != step) or
                (step and "experiment" in manifest and manifest["experiment"] != "math-deepcoder-top64") or
                (not step and "model_key" in manifest and manifest["model_key"] != "strong_teacher")):
            raise ValueError(f"evaluation manifest does not match the DeepCoder study at step {step}")
        source = root / "generations.jsonl"
        seen, questions, prompts = set(), {}, {}
        prefix_sources = set()
        with source.open() as stream:
            for line in stream:
                row = json.loads(line)
                bench = row["benchmark"]
                if bench not in BENCHMARKS:
                    continue
                item, slot = row["item_index"], row["sample_index"]
                key = bench, item, slot
                if key not in expected or key in seen:
                    raise ValueError(f"unexpected or duplicate step {step} generation: {key}")
                seen.add(key)
                question = (row["question"], row["reference"])
                if questions.setdefault((bench, item), question) != question:
                    raise ValueError(f"inconsistent question or answer for {key}")
                if plan["mode"] == "smoke" and (item or slot):
                    continue
                if (bench, item) not in prompts:
                    prompt = render_prompt(student, row["question"])
                    ids = student.encode(prompt)
                    if not ids or ids != teacher.encode(prompt):
                        raise ValueError(f"tokenized prompts differ for {key}")
                    prompts[bench, item] = ids
                saved_ids = row.get("response_token_ids")
                if saved_ids is not None:
                    if (not isinstance(saved_ids, list) or
                            any(type(tok) is not int or tok < 0 for tok in saved_ids)):
                        raise ValueError(f"invalid response_token_ids for step {step}, {key}")
                    if "output_tokens" in row and len(saved_ids) != row["output_tokens"]:
                        raise ValueError(f"response_token_ids length disagrees with output_tokens for step {step}, {key}")
                    prefix_source = saved_ids
                    prefix_sources.add("exact_response_token_ids")
                else:
                    prefix_source = student.encode(row["response"], add_special_tokens=False)
                    prefix_sources.add("reencoded_response_text")
                prefix = prefix_source[:len(prefix_source) // PREFIX_DIVISOR]
                prompt_ids = prompts[bench, item]
                budget = plan["max_response_tokens"] - len(prefix)
                if (not prefix or student.eos_token_id in prefix or budget < 1 or
                        len(prompt_ids) + plan["max_response_tokens"] > plan["max_model_len"]):
                    raise ValueError(f"invalid prefix or decoding budget for step {step}, {key}")
                student_score = score_boxed_answer(boxed_answer_for_scoring(row["response"]), row["reference"])
                if student_score != row["score"]:
                    raise ValueError(f"student scoring differs from saved generation at step {step}, {key}")
                jobs.append(dict(index=len(jobs), step=step, benchmark=bench, item_index=item,
                                 sample_index=slot, reference=row["reference"], student_score=student_score,
                                 prefix=prefix, prompt_token_ids=prompt_ids + prefix, max_tokens=budget))
        if seen != expected or (paired_questions is not None and questions != paired_questions):
            raise ValueError(f"incomplete or unpaired AIME cohort at step {step}")
        if len(prefix_sources) != 1:
            raise ValueError(f"mixed exact and reencoded prefix sources in step {step}")
        paired_questions = questions
        receipts[step] = {
            "eval_manifest_sha256": digest(root / "manifest.json"),
            "generations_sha256": digest(source),
            "prefix_source": next(iter(prefix_sources)),
        }
    return jobs, receipts


def generate_on_device(device, jobs, plan, output):
    os.environ.update(CUDA_VISIBLE_DEVICES=device, VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      VLLM_USE_V1=os.environ.get("VLLM_USE_V1", "0"))
    from vllm import LLM, SamplingParams

    model = plan["models"]["teacher"]["path"]
    engine = LLM(model=model, tokenizer=model, tensor_parallel_size=1, dtype="bfloat16",
                 max_model_len=plan["max_model_len"], gpu_memory_utilization=.85,
                 max_num_seqs=16, enforce_eager=True)
    tokenizer = engine.get_tokenizer()
    target = Path(output)
    partial = target.with_suffix(".partial")
    with partial.open("w") as stream:
        for offset in range(0, len(jobs), 16):
            batch = jobs[offset:offset + 16]
            outputs = engine.generate(
                [{"prompt_token_ids": job["prompt_token_ids"]} for job in batch],
                [SamplingParams(n=1, temperature=plan["temperature"], top_p=plan["top_p"], top_k=-1,
                                max_tokens=job["max_tokens"], seed=job["sample_index"]) for job in batch],
                use_tqdm=False,
            )
            for job, result in zip(batch, outputs, strict=True):
                if list(result.prompt_token_ids) != job["prompt_token_ids"] or len(result.outputs) != 1:
                    raise RuntimeError("teacher generation did not use the frozen student prefix")
                sample = result.outputs[0]
                suffix = list(sample.token_ids)
                if not (0 < len(suffix) <= job["max_tokens"]) or sample.finish_reason not in ("stop", "length"):
                    raise RuntimeError("teacher generation returned an invalid continuation")
                response = tokenizer.decode(job["prefix"] + suffix, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
                predicted = boxed_answer_for_scoring(response)
                row = {k: v for k, v in job.items() if k not in ("prompt_token_ids", "prefix")}
                row.update(teacher_score=score_boxed_answer(predicted, job["reference"]),
                           predicted=predicted, complete_response=response, prefix_tokens=len(job["prefix"]),
                           teacher_token_ids=suffix, finish_reason=sample.finish_reason)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(target)


def summarize(rows, jobs):
    expected = {job["index"]: job for job in jobs}
    groups = {}
    for row in rows:
        job = expected.pop(row["index"], None)
        if job is None or any(row[key] != job[key] for key in
                              ("step", "benchmark", "item_index", "sample_index", "student_score")):
            raise ValueError("unexpected, duplicate or mismatched continuation")
        groups.setdefault((row["step"], row["benchmark"]), []).append(row)
    if expected:
        raise ValueError("missing continuation samples")
    return [
        {"step": step, "benchmark": bench, "samples": len(values),
         "student_accuracy_percent": 100 * fmean(row["student_score"] for row in values),
         "teacher_continuation_accuracy_percent": 100 * fmean(row["teacher_score"] for row in values),
         "mean_prefix_tokens": fmean(row["prefix_tokens"] for row in values),
         "teacher_length_finish_percent": 100 * fmean(row["finish_reason"] == "length" for row in values)}
        for (step, bench), values in sorted(groups.items())
    ]


def run(args, model_map):
    plan = build_plan(args, model_map)
    if args.dry_run:
        return plan

    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from transformers import AutoTokenizer

    student, teacher = [AutoTokenizer.from_pretrained(plan["models"][role]["path"],
                                                      local_files_only=True, trust_remote_code=False)
                        for role in ("student", "teacher")]
    if student.get_vocab() != teacher.get_vocab() or student.chat_template != teacher.chat_template:
        raise ValueError("DeepCoder and the student must share token IDs and the chat template")
    jobs, receipts = read_jobs(plan, student, teacher)
    runtime = runtime_identity()
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "manifest.json").open("x") as stream:
        json.dump({**plan, "runtime": runtime, "sources": receipts}, stream, indent=2)
        stream.write("\n")

    devices = plan["devices"][:len(jobs)]
    shards = [output / f"continuations-{i}.jsonl" for i in range(len(devices))]
    with ProcessPoolExecutor(max_workers=len(devices), mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(generate_on_device, gpu, jobs[i::len(devices)], plan, shard)
                   for i, (gpu, shard) in enumerate(zip(devices, shards, strict=True))]
        for future in futures:
            future.result()

    def read_rows():
        for shard in shards:
            with shard.open() as stream:
                yield from map(json.loads, stream)
    result = {"status": "complete", "mode": plan["mode"], "samples": len(jobs),
              "points": summarize(read_rows(), jobs)}
    write_json(output / "summary.json", result)
    return result
