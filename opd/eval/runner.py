"""Evaluate students, teachers, and exported checkpoints."""

from __future__ import annotations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from ..config import load, load_callable
from ..training.train import digest, source_identity, write_json, runtime_identity


def response_budget(protocol, smoke):
    requested = protocol['max_response_tokens']
    return min(512, requested) if smoke else requested


def generate(model, prompts, protocol, *, seed, smoke=False, context_headroom=4096):
    from vllm import LLM, SamplingParams

    cap = response_budget(protocol, smoke)
    max_model_len = protocol.get('max_model_len', cap + context_headroom)
    prompt_budget = max_model_len - cap
    if prompt_budget <= 0:
        raise ValueError('max_model_len must exceed max_response_tokens')
    llm = LLM(
        model=str(model),
        tokenizer=str(model),
        tensor_parallel_size=1,
        dtype='bfloat16',
        max_model_len=max_model_len,
        gpu_memory_utilization=0.85,
        enforce_eager=True,
        seed=seed,
    )
    tokenizer = llm.get_tokenizer()
    rendered = prompts(tokenizer)
    inputs = [{'prompt_token_ids': tokenizer.encode(p) if isinstance(p, str) else p} for p in rendered]
    for prompt in inputs:
        if len(prompt['prompt_token_ids']) > prompt_budget:
            raise ValueError('evaluation prompt exceeds fixed context headroom')
    params = SamplingParams(
        n=protocol['samples'],
        temperature=protocol['temperature'],
        top_p=protocol['top_p'],
        max_tokens=cap,
        seed=seed,
    )
    outputs = llm.generate(inputs, params)
    if len(outputs) != len(rendered) or any(len(o.outputs) != protocol['samples'] for o in outputs):
        raise RuntimeError('incomplete generation slots')
    return outputs, tokenizer


def run_math(args, protocol):
    from .math import aggregate_counts, boxed_answer_for_scoring, render_prompt, score_boxed_answer

    benches = protocol['benchmark']
    expected_math_rows = {
        name: spec['expected_rows'] for name, spec in load('assets.json')['evaluation']['math'].items()
    }
    rows = []
    for bench in benches:
        source = args.asset_root / 'eval/math' / bench / 'test.jsonl'
        items = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        if not args.smoke and len(items) != expected_math_rows[bench]:
            raise ValueError(f'unexpected benchmark row count for {bench}')
        rows.extend((bench, index, row) for index, row in enumerate(items[:1] if args.smoke else items))
    if not all(any(label == bench for label, _, _ in rows) for bench in benches):
        raise ValueError('Math evaluation requires rows for every benchmark')

    def prompts(tokenizer):
        return [render_prompt(tokenizer, row['problem']) for _, _, row in rows]

    outputs, _ = generate(args.model, prompts, protocol, seed=args.seed, smoke=args.smoke)
    counts = {bench: [] for bench in benches}
    total = length_hits = output_tokens = 0
    with (args.output / 'generations.jsonl').open('w') as stream:
        for (bench, index, row), output in zip(rows, outputs, strict=True):
            correct = 0
            for slot, answer in enumerate(output.outputs):
                predicted = boxed_answer_for_scoring(answer.text)
                score = bool(score_boxed_answer(predicted, str(row['answer'])))
                tokens = len(answer.token_ids)
                record = {
                    'benchmark': bench,
                    'item_index': index,
                    'question': row['problem'],
                    'reference': str(row['answer']),
                    'sample_index': slot,
                    'response': answer.text,
                    'response_token_ids': list(answer.token_ids),
                    'predicted': predicted,
                    'score': score,
                    'output_tokens': tokens,
                    'finish_reason': answer.finish_reason,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                correct += score
                total += 1
                output_tokens += tokens
                length_hits += answer.finish_reason == 'length'
            counts[bench].append(correct)
    return {
        **aggregate_counts(counts, protocol['samples'], protocol.get('report_pass_at_k', ())),
        'per_item_correct_counts': counts,
        'samples_per_item': protocol['samples'],
        'n_items': len(rows),
        'n_generations': total,
        'missing_slots': 0,
        'mean_output_tokens': output_tokens / total,
        'length_finish_percent': length_hits / total * 100,
    }


def run_code(args, protocol):
    from . import code
    from .eval_policy import render_lcb_prompt

    lcb_root = args.runtime / 'code_eval/coding/LiveCodeBench'
    sys.path.insert(0, str(lcb_root))
    code.install_lcb_verl_namespace(lcb_root, runtime_root=args.runtime)
    os.chdir(lcb_root)
    lcb = code._lcb_imports()
    data = args.asset_root / 'eval/code'
    problems = code.load_local_lcb_dataset(str(data), 'v6', lcb['CodeGenerationProblem'], with_private=False)
    if not args.smoke and len(problems) != protocol['expected_items']:
        raise ValueError(f"LCB v6 must contain {protocol['expected_items']} problems")
    if args.smoke:
        problems = problems[:2]

    def prompts(tokenizer):
        return [render_lcb_prompt(p) for p in problems]

    outputs, _ = generate(args.model, prompts, protocol, seed=args.seed, smoke=args.smoke)
    sample_path = args.output / 'generations.jsonl'
    records = [
        {
            'question_id': p.question_id,
            'sample_index': slot,
            'response': answer.text,
            'output_tokens': len(answer.token_ids),
            'finish_reason': answer.finish_reason,
        }
        for p, out in zip(problems, outputs)
        for slot, answer in enumerate(out.outputs)
    ]
    sample_path.write_text(''.join(json.dumps(row) + '\n' for row in records))
    # Keep private tests out of prompts. Run the scorer in isolation since it executes generated code.
    score_problems = code.load_local_lcb_dataset(
        str(data), 'v6', lcb['CodeGenerationProblem'], with_private=True
    )
    if args.smoke:
        score_problems = score_problems[:2]
    samples = protocol['samples']
    scoring = SimpleNamespace(
        model=str(args.model),
        result_dir=str(args.output),
        n_samples=samples,
        temperature=protocol['temperature'],
        num_process_evaluate=4,
        eval_timeout=6,
    )
    _, _, _, report = code.aggregate_release('v6', score_problems, sample_path, scoring, lcb)
    report.update(
        n_generations=len(records),
        mean_output_tokens=sum(r['output_tokens'] for r in records) / len(records),
        length_finish_percent=sum(r['finish_reason'] == 'length' for r in records) / len(records) * 100,
        metric=f'avg@{samples} = execution pass@1 estimated across samples',
    )
    return report


def run_if(args, protocol):
    import pandas as pd

    frame = pd.read_parquet(args.asset_root / 'eval/if/eval_3turn.parquet')
    rows, languages = protocol['expected_items'], protocol['languages']
    if not args.smoke and (len(frame) != rows or frame.language.nunique() != languages):
        raise ValueError(f'full Multi-IF must have {rows} conversations and {languages} languages')
    if args.smoke:
        frame = frame.groupby('language', sort=True).head(1)
    selected = args.output / 'selected.parquet'
    frame.to_parquet(selected, index=False)
    env = {**os.environ, 'OPENCOMPASS_ROOT': str(args.source_root / 'opencompass')}
    max_model_len = protocol.get('max_model_len', 32768)
    command = [
        sys.executable,
        str(args.source_root / 'One-Shot-OPD/eval/run_if_eval.py'),
        'multiif',
        '--model',
        str(args.model),
        '--data',
        str(selected),
        '--out',
        str(args.output / 'result'),
        '--max-out-len',
        str(response_budget(protocol, args.smoke)),
        '--max-model-len',
        str(max_model_len),
        '--temperature',
        str(protocol['temperature']),
        '--top-p',
        str(protocol['top_p']),
        '--seed',
        str(args.seed),
    ]
    subprocess.run(command, env=env, check=True)
    result = args.output / 'result'
    upstream_report = json.loads((result / 'report.json').read_text())
    if (
        upstream_report['n_conversations'] != len(frame)
        or len(upstream_report['languages']) != frame.language.nunique()
    ):
        raise RuntimeError('incomplete Multi-IF evaluation coverage')
    return {
        'n_items': len(frame),
        'languages': len(upstream_report['languages']),
        'metric': 'equal_language_mean_final_turn',
        'score': upstream_report['headline']['8lang_turn3'],
        'evaluator_summary': 'result/report.json',
    }


def run_custom(args, protocol):
    from ..data.custom import rows

    items = list(rows(args.data, args.adapter, limit=4 if args.smoke else 0))
    if not items:
        raise ValueError('empty evaluation dataset')
    scorer = load_callable(args.scorer) if args.scorer else None
    if not scorer and any(row.get('answer') is None for row in items):
        raise ValueError('exact match requires answer on every row or a custom --scorer')

    def prompts(tokenizer):
        return [tokenizer.apply_chat_template(row['prompt'], tokenize=True, add_generation_prompt=True)
                for row in items]

    outputs, _ = generate(args.model, prompts, protocol, seed=args.seed, smoke=args.smoke)
    scores = []
    with (args.output / 'generations.jsonl').open('w') as stream:
        for i, (row, result) in enumerate(zip(items, outputs, strict=True)):
            for slot, answer in enumerate(result.outputs):
                score = float(scorer(row, answer.text) if scorer else answer.text.strip() == str(row['answer']).strip())
                if not math.isfinite(score):
                    raise ValueError(f'nonfinite score for row {i}')
                scores.append(score)
                record = dict(index=i, slot=slot, text=answer.text, score=score, finish_reason=answer.finish_reason)
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    return dict(n_items=len(items), n_generations=len(scores), mean_score=sum(scores) / len(scores))


def run(args):
    if args.domain == 'custom':
        samples = args.samples if args.samples is not None else 1
        if samples < 1:
            raise ValueError('--samples must be positive')
        protocol = dict(samples=samples, temperature=0.0 if samples == 1 else 1.0, top_p=1.0,
                        max_response_tokens=2048, data=str(args.data.resolve()),
                        adapter=args.adapter, scorer=args.scorer or 'exact_match')
    else:
        protocol = dict(load('evaluation.json')['domains'][args.domain])
    if args.domain == 'math' and getattr(args, 'math_pass_k', False):
        protocol['samples'] = 16 if args.smoke else protocol['pass_k_samples']
        protocol['report_pass_at_k'] = [k for k in protocol['pass_k'] if k <= protocol['samples']]
        protocol['metric'] = 'per_problem_pass_at_k_then_equal_benchmark_mean'
    model_type = None
    model_config = Path(args.model).expanduser() / 'config.json'
    if model_config.is_file():
        model_type = json.loads(model_config.read_text()).get('model_type')
    if args.domain == 'math' and model_type in ('qwen3', 'qwen3_moe'):
        protocol['temperature'] = 0.6
    is_olmo2_if = args.domain == 'if' and (
        (getattr(args, 'experiment', None) or '').startswith('if-olmo2-')
        or (getattr(args, 'model_key', None) or '').startswith('olmo2_')
        or model_type == 'olmo2'
    )
    if is_olmo2_if:
        protocol['max_response_tokens'] = 1024
        protocol['max_model_len'] = 4096
    if getattr(args, 'max_tokens', None) is not None:
        if args.max_tokens < 1:
            raise ValueError('--max-tokens must be a positive integer')
        protocol['max_response_tokens'] = args.max_tokens
    if getattr(args, 'max_model_len', None) is not None:
        if args.max_model_len < 1:
            raise ValueError('--max-model-len must be a positive integer')
        protocol['max_model_len'] = args.max_model_len
    effective_max_tokens = response_budget(protocol, args.smoke)
    protocol.setdefault(
        'max_model_len', effective_max_tokens + 4096 if args.domain in ('math', 'code', 'custom') else 32768
    )
    if protocol['max_model_len'] <= effective_max_tokens:
        raise ValueError(
            f"--max-model-len ({protocol['max_model_len']}) must exceed effective max_tokens ({effective_max_tokens})"
        )
    for key in ('model', 'asset_root', 'runtime', 'source_root', 'output'):
        setattr(args, key, getattr(args, key).resolve())
    plan = {
        'domain': args.domain,
        'model': str(args.model),
        'protocol': protocol,
        'mode': 'smoke' if args.smoke else 'full',
        'seed': args.seed,
        'gpus': args.gpus,
        'experiment': getattr(args, 'experiment', None),
        'recipe': str(args.recipe.resolve()) if getattr(args, 'recipe', None) else None,
        'step': getattr(args, 'step', None),
        'model_key': getattr(args, 'model_key', None),
        'output': str(args.output),
        'asset_root': str(args.asset_root),
        'source_root': str(args.source_root),
        'runtime_root': str(args.runtime),
        'effective_max_tokens': effective_max_tokens,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('use a fresh evaluation output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=args.gpus,
        VLLM_WORKER_MULTIPROC_METHOD='spawn',
        VLLM_USE_V1=os.environ.get('VLLM_USE_V1', '0'),
    )
    if args.domain == 'custom':
        files = [args.data.resolve()]
    elif args.domain == 'math':
        files = [args.asset_root / 'eval/math' / name / 'test.jsonl' for name in protocol['benchmark']]
    elif args.domain == 'code':
        files = [args.asset_root / 'eval/code/test6.jsonl']
    elif args.domain == 'if':
        files = [args.asset_root / 'eval/if/eval_3turn.parquet']
    else:
        files = [args.asset_root / 'eval/tool' / name / 'test.parquet' for name in protocol['subsets']]
    tok_cfg = args.model / 'tokenizer_config.json'
    write_json(
        args.output / 'manifest.json',
        {
            **plan,
            'source': source_identity(),
            'runtime': runtime_identity(),
            'data_sha256': {str(p if args.domain == 'custom' else p.relative_to(args.asset_root)): digest(p) for p in files},
            'model_config_sha256': digest(args.model / 'config.json'),
            'tokenizer_sha256': digest(args.model / 'tokenizer.json'),
            'tokenizer_config_sha256': digest(tok_cfg) if tok_cfg.is_file() else None,
        },
    )
    if args.domain == 'custom':
        report = run_custom(args, protocol)
    elif args.domain == 'math':
        report = run_math(args, protocol)
    elif args.domain == 'code':
        report = run_code(args, protocol)
    elif args.domain == 'if':
        report = run_if(args, protocol)
    else:
        from .tool import run as run_tool

        report = run_tool(
            SimpleNamespace(
                model=str(args.model),
                upstream_root=args.source_root / 'One-Shot-OPD',
                data_dir=args.asset_root / 'eval/tool',
                out=args.output / 'result',
                samples=protocol['samples'],
                subsets=protocol['subsets'],
                expected_items=None if args.smoke else protocol['expected_items'],
                max_tokens=plan['effective_max_tokens'],
                max_model_len=protocol.get('max_model_len', 32768),
                temperature=protocol['temperature'],
                top_p=protocol['top_p'],
                seed=args.seed,
                limit_per_subset=1 if args.smoke else 0,
                batch_size=16,
            )
        )
    write_json(args.output / 'summary.json', {**plan, 'status': 'complete', 'results': report})
    print(json.dumps(report, indent=2))
