"""Score five BFCL-v3 subsets with the possible-answer matcher."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import statistics

def load_scorer(upstream: Path):
    path = upstream / 'verl/verl/utils/reward_score/fc_eval/__init__.py'
    spec = importlib.util.spec_from_file_location('opd_bfcl_matcher', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parse = module._try_json_then_pyliteral
    module.parser_stack_overflows = 0
    module.parser_literal_type_errors = 0

    def parse_candidate(text):
        try:
            return parse(text)
        except TypeError as exc:
            if not str(exc).startswith('unhashable type:'):
                raise
            module.parser_literal_type_errors += 1
            return None
        except MemoryError as exc:
            if not str(exc).startswith('Parser stack overflowed'):
                raise
            module.parser_stack_overflows += 1
            return None
    module._try_json_then_pyliteral = parse_candidate
    return module

def score_records(records: list[dict], samples: int, expected_items: dict[str, list[str]]) -> dict:
    """Require every item/sample slot before aggregating; avg@8 is not pass@8."""
    expected = {(subset, key, sample) for (subset, keys) in expected_items.items() for key in keys for sample in range(samples)}
    seen = set()
    by_subset = {subset: [] for subset in expected_items}
    for record in records:
        slot = (record['subset'], str(record['key']), record['sample_index'])
        if slot in seen or slot not in expected:
            raise ValueError(f'duplicate or unexpected generation slot: {slot}')
        seen.add(slot)
        score = float(record['score'])
        if score not in (0.0, 1.0):
            raise ValueError('BFCL possible-answer matcher must produce a binary score')
        by_subset[record['subset']].append(score)
    if seen != expected:
        raise ValueError(f'incomplete BFCL evaluation: {len(expected - seen)} sample slots missing')
    if not expected or any((not scores for scores in by_subset.values())):
        raise ValueError('BFCL evaluation requires nonempty selected subsets')
    subset_scores = {name: statistics.fmean(values) * 100 for (name, values) in by_subset.items()}
    report = {'benchmark': 'BFCL_v3_selected', 'evaluator': 'bfcl_possible_answer_matcher', 'samples_per_item': samples, 'n_items': sum(map(len, expected_items.values())), 'n_generations': len(records), 'by_subset': subset_scores, 'headline': {f'row_weighted_avg@{samples}': statistics.fmean((r['score'] for r in records)) * 100, f'subset_macro_avg@{samples}': statistics.fmean(subset_scores.values())}, 'metric_note': 'Mean correctness over all samples; neither metric is pass-at-k. The paper headline gives equal weight to each item.'}
    if all(('format_score' in row for row in records)):
        report['format_valid_percent'] = statistics.fmean((float(r['format_score']) for r in records)) * 100
    report['length_finish_percent'] = statistics.fmean(row.get('finish_reason') == 'length' for row in records) * 100
    return report

def load_items(args):
    import pandas as pd
    (rows, expected) = ([], {})
    for subset in args.subsets:
        frame = pd.read_parquet(args.data_dir / subset / 'test.parquet')
        if args.limit_per_subset:
            frame = frame.head(args.limit_per_subset)
        expected[subset] = []
        for row in frame.to_dict('records'):
            key = str(row['extra_info']['index'])
            if key in expected[subset]:
                raise ValueError(f'duplicate BFCL item: {subset}/{key}')
            expected[subset].append(key)
            messages = row['prompt'].tolist() if hasattr(row['prompt'], 'tolist') else row['prompt']
            rows.append({'subset': subset, 'key': key, 'messages': messages, 'ground_truth': row['reward_model']['ground_truth']})
    return (rows, expected)

def run(args) -> dict:
    scorer = load_scorer(args.upstream_root)
    canary = scorer.compute_score('bfcl_simple', '[{"name":"f","arguments":{"x":1}}]', '[{"f":{"x":[1]}}]')
    if canary['score'] != 1.0:
        raise RuntimeError('BFCL checker canary failed')
    (rows, expected) = load_items(args)
    expected_count = getattr(args, 'expected_items', None)
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f'BFCL v3 expected {expected_count} items, found {len(rows)}')
    args.out.mkdir(parents=True, exist_ok=True)
    generations = args.out / 'generations.jsonl'
    records = []
    pending = rows
    if pending:
        from vllm import LLM, SamplingParams
        llm = LLM(model=args.model, tensor_parallel_size=1, max_model_len=args.max_model_len, gpu_memory_utilization=0.85, enforce_eager=True, seed=args.seed)
        tokenizer = llm.get_tokenizer()
        params = SamplingParams(n=args.samples, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, seed=args.seed)
        with generations.open('w') as handle:
            for offset in range(0, len(pending), args.batch_size):
                batch = pending[offset:offset + args.batch_size]
                prompts = [tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True) for row in batch]
                inputs = [{'prompt_token_ids': tokenizer.encode(prompt)} for prompt in prompts]
                for row, prompt in zip(batch, inputs, strict=True):
                    if len(prompt['prompt_token_ids']) + args.max_tokens > args.max_model_len:
                        raise ValueError(f"BFCL item {row['key']} exceeds the declared context budget")
                outputs = llm.generate(inputs, params)
                if len(outputs) != len(batch):
                    raise RuntimeError('vLLM returned an incomplete BFCL batch')
                for (row, output) in zip(batch, outputs):
                    if len(output.outputs) != args.samples:
                        raise RuntimeError('vLLM returned fewer samples than requested')
                    item_records = []
                    for (sample, answer) in enumerate(output.outputs):
                        before = scorer.parser_stack_overflows
                        scored = scorer.compute_score('bfcl_' + row['subset'], answer.text, row['ground_truth'])
                        item_records.append({'subset': row['subset'], 'key': row['key'], 'sample_index': sample, 'response': answer.text, 'finish_reason': answer.finish_reason, 'score': float(scored['score']), 'format_score': scored['format_score'], 'parser_stack_overflows': scorer.parser_stack_overflows - before})
                    handle.write(''.join((json.dumps(r, ensure_ascii=False) + '\n' for r in item_records)))
                    handle.flush()
                    records.extend(item_records)
                print(f'BFCL_GENERATIONS={len(records)}', flush=True)
    report = score_records(records, args.samples, expected)
    report['parser_stack_overflows'] = sum((r.get('parser_stack_overflows', 0) for r in records))
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
