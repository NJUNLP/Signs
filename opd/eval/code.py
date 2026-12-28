from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path
from types import ModuleType
from importlib.machinery import ModuleSpec
from typing import Any
from .eval_policy import extract_acereason_code
from .dataset_cache import load_or_build

def make_event_logger(name):
    return lambda level, message: print(f"[{name}] {level}: {message}", flush=True)

def model_safe_name(model):
    return Path(model.rstrip('/')).name

def _lcb_imports():
    """Load only the fixed v6 problem schema and execution scorer."""
    from verl.utils.reward_score.livecodebench.lcb_runner.benchmarks.code_generation import CodeGenerationProblem
    from .lcb_metrics import codegen_metrics
    from verl.utils.reward_score.livecodebench.lcb_runner.evaluation.pass_k_utils import extract_instance_results
    return {'CodeGenerationProblem': CodeGenerationProblem, 'codegen_metrics': codegen_metrics,
            'extract_instance_results': extract_instance_results}

def _ensure_namespace_package(name: str, path: Path) -> ModuleType:
    """Create a lightweight namespace package without importing heavy parents."""
    module = sys.modules.get(name)
    if module is None:
        module = ModuleType(name)
        module.__package__ = name
        module.__path__ = [str(path)]
        module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        module.__spec__.submodule_search_locations = [str(path)]
        sys.modules[name] = module
    else:
        paths = list(getattr(module, '__path__', []))
        path_s = str(path)
        if path_s not in paths:
            paths.insert(0, path_s)
            module.__path__ = paths
            spec = getattr(module, '__spec__', None)
            if spec is not None and getattr(spec, 'submodule_search_locations', None) is not None:
                spec.submodule_search_locations = paths
    (parent_name, _, child_name) = name.rpartition('.')
    if parent_name:
        parent = sys.modules.get(parent_name)
        if parent is not None:
            setattr(parent, child_name, module)
    return module

def install_lcb_verl_namespace(lcb_root: Path, runtime_root: Path | None = None) -> None:
    """Expose vendored LiveCodeBench under the expected verl.utils.reward_score namespace."""
    runtime_env = os.environ.get('OPD_RUNTIME_ROOT')
    backend_root = Path(runtime_root).expanduser() if runtime_root is not None else (
        Path(runtime_env).expanduser() if runtime_env else lcb_root.parents[2]
    )
    verl_pkg = (backend_root / 'verl' / 'verl').resolve()
    utils_pkg = (verl_pkg / 'utils').resolve()
    reward_pkg = (utils_pkg / 'reward_score').resolve()
    _ensure_namespace_package('verl', verl_pkg if verl_pkg.is_dir() else lcb_root)
    _ensure_namespace_package('verl.utils', utils_pkg if utils_pkg.is_dir() else lcb_root)
    _ensure_namespace_package('verl.utils.reward_score', reward_pkg if reward_pkg.is_dir() else lcb_root)
    _ensure_namespace_package('verl.utils.reward_score.livecodebench', lcb_root)
    _ensure_namespace_package('verl.utils.reward_score.livecodebench.lcb_runner.prompts', lcb_root / 'lcb_runner' / 'prompts')

def _lcb_read_rows(shard_path: Path) -> list[dict]:
    with shard_path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_local_lcb_dataset(data_path: str, release_version: str, problem_cls: Any,
                           *, with_private: bool = True) -> list[Any]:
    """Load the v6 increment, withholding execution tests from prompt generation."""
    if release_version != 'v6':
        raise ValueError('the paired Code protocol uses only LiveCodeBench v6')
    shard = Path(data_path).expanduser().resolve() / 'test6.jsonl'
    if not shard.is_file():
        raise ValueError(f'Missing local LCB data file: {shard}')
    rows, _ = load_or_build('v6', ('increment', 'test6.jsonl'), [shard],
                           lambda: _lcb_read_rows(shard),
                           drop_columns=None if with_private else {'private_test_cases'})
    if not with_private:
        for row in rows:
            row['private_test_cases'] = '[]'
    return [problem_cls(**row) for row in rows]

def existing_question_samples(path: Path) -> dict[str, dict[int, str]]:
    """Read sample JSONL into question_id -> {sample_index: response}."""
    out: dict[str, dict[int, str]] = defaultdict(dict)
    if not path.is_file():
        return out
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                qid = row['question_id']
                sample_index = int(row['sample_index'])
                out[qid].setdefault(sample_index, row.get('response', ''))
            except Exception:
                continue
    return out

def _order_by_problem_index(obj: Any) -> list[Any]:
    if isinstance(obj, dict):
        return [obj[key] for key in sorted(obj, key=lambda k: int(k))]
    return list(obj)

def aggregate_release(release: str, problems: list[Any], sample_path: Path, args: argparse.Namespace, lcb: dict[str, Any]) -> tuple[Path, Path, Path, dict[str, Any]]:
    """Build the LiveCodeBench output JSON and run codegen_metrics."""
    samples_by_qid = existing_question_samples(sample_path)
    _log = make_event_logger('lcb')
    save_results: list[dict[str, Any]] = []
    generations_for_eval: list[list[str]] = []
    eval_samples: list[dict[str, Any]] = []
    missing_slot_count = 0
    short_problems: list[str] = []
    for problem in problems:
        qid = problem.question_id
        per_sample = samples_by_qid.get(qid, {})
        if len(per_sample) < args.n_samples:
            short_problems.append(f'{qid}={len(per_sample)}/{args.n_samples}')
        output_list: list[str] = []
        code_list: list[str] = []
        starter_code = getattr(problem, 'starter_code', '') or ''
        for slot in range(args.n_samples):
            response = per_sample.get(slot, '')
            if not response:
                missing_slot_count += 1
            output_list.append(response)
            code_list.append(extract_acereason_code(response, starter_code))
        save_results.append(problem.insert_output(output_list, code_list))
        generations_for_eval.append(code_list)
        eval_samples.append(problem.get_evaluation_sample())
    model_repr = f'{model_safe_name(args.model)}_{release}'
    out_root = Path(args.result_dir).expanduser().resolve() / 'lcb_outputs' / model_repr
    out_root.mkdir(parents=True, exist_ok=True)
    output_path = out_root / f'Scenario.codegeneration_{args.n_samples}_{args.temperature}.json'
    eval_file = output_path.with_name(output_path.name.replace('.json', '_eval.json'))
    eval_all_file = output_path.with_name(output_path.name.replace('.json', '_eval_all.json'))
    with output_path.open('w', encoding='utf-8') as handle:
        json.dump(save_results, handle, indent=2)
    _log('info', f'{release}: wrote {len(save_results)} problems x {args.n_samples} samples -> {output_path}')
    if short_problems:
        preview = ', '.join(short_problems[:8])
        _log('warn', f'{release}: {len(short_problems)} problem(s) had < {args.n_samples} samples; {missing_slot_count} missing slot(s) scored as failure. Examples: {preview}')
    _log('info', f'{release}: running codegen_metrics (num_process={args.num_process_evaluate}, timeout={args.eval_timeout})...')
    eval_started = time.time()
    k_list = [1]
    (metrics, results, metadatas) = lcb['codegen_metrics'](eval_samples, generations_for_eval, k_list=k_list, num_process_evaluate=args.num_process_evaluate, timeout=args.eval_timeout)
    graded = lcb['extract_instance_results'](results)
    eval_elapsed = time.time() - eval_started
    metrics_dict = {'metrics': {k: v for (k, v) in metrics.items() if k != 'detail'}, 'release': release, 'n_samples': args.n_samples, 'temperature': args.temperature, 'num_problems': len(problems), 'missing_slot_count': missing_slot_count, 'eval_elapsed_seconds': eval_elapsed}
    with eval_file.open('w', encoding='utf-8') as handle:
        json.dump(metrics, handle, indent=2)
    graded_ordered = _order_by_problem_index(graded)
    metadatas_ordered = _order_by_problem_index(metadatas)
    eval_all_records: list[dict[str, Any]] = []
    for (problem, output_list, code_list, instance_grades, instance_metadatas) in zip(problems, (rec['output_list'] for rec in save_results), (rec['code_list'] for rec in save_results), graded_ordered, metadatas_ordered, strict=True):
        record = problem.insert_output_evaluation(output_list, code_list, instance_grades, metadata=instance_metadatas)
        eval_all_records.append(record)
    with eval_all_file.open('w', encoding='utf-8') as handle:
        json.dump(eval_all_records, handle, indent=2)
    _log('info', f'{release}: ' + ' '.join((f"pass@{k}={metrics.get(f'pass@{k}')}" for k in k_list)) + f' (eval {eval_elapsed:.1f}s) -> {eval_file.name}')
    summary_path = Path(args.result_dir).expanduser().resolve() / f'lcb_{release}.log'
    summary_k_list = [1]
    summary_lines = ['==========================================', f'Done LCB {release}', f'Problems: {len(problems)}', f'Samples per problem: {args.n_samples}', f'Missing slots: {missing_slot_count}', f'Output: {output_path}']
    if metrics_dict:
        for k in summary_k_list:
            summary_lines.append(f"pass@{k}: {metrics_dict['metrics'].get(f'pass@{k}')}")
    summary_lines.append('==========================================')
    summary_path.write_text('\n'.join(summary_lines) + '\n', encoding='utf-8')
    for line in summary_lines:
        _log('info', line)
    return (output_path, eval_file, eval_all_file, metrics_dict)
