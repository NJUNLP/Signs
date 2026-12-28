"""Train, probe and evaluate models with on-policy distillation."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
from .config import OBJECTIVES, ROOT, load, run_identity, run_paths, workspace_paths
from .probe import (
    ELIGIBLE,
    GLOBAL_SIGN_OPERATIONS,
    MAGNITUDE_OPERATIONS,
    MATCH_TARGETS,
    PROBE_PRESETS,
    RANK_BY,
    SELECTIONS,
    SIGN_OPERATIONS,
)


def configure_paths(args):
    """Apply workspace defaults while preserving explicit command-line paths."""
    paths = workspace_paths()
    if args.action == 'backend':
        args.destination = args.destination or paths['runtime']
    elif args.action == 'sources':
        args.root = args.root or paths['sources']
    elif args.action == 'prepare':
        args.root = args.root or paths['models' if args.kind == 'models' else 'assets']
        args.source_root = args.source_root or paths['sources']
    elif args.action in ('train', 'probe', 'export', 'evaluate'):
        args.runtime = args.runtime or paths['runtime']
        if args.action in ('train', 'probe'):
            from .training.train import resolve_training
            args.setting = setting = resolve_training(args)
            runs = run_paths(setting['experiment'], smoke=args.smoke, seed=setting['seed'], run_name=args.run_name)
            args.models_root = args.models_root or paths['models']
            if args.data is None:
                if setting.get('recipe_data'):
                    args.data = Path(setting['recipe_data'])
                elif setting['domain'] in ('math', 'code', 'if', 'tool'):
                    args.data = paths['assets'] / 'datasets' / setting['domain'] / 'train.parquet'
                else:
                    raise ValueError('custom recipe requires --data or a "data" path in the recipe file')
            args.output = args.output or runs['evidence']
            args.checkpoints = args.checkpoints or runs['checkpoints']
        elif args.action == 'export':
            if args.experiment or getattr(args, 'recipe', None):
                setting = run_identity(args.experiment, args.recipe)
                if args.step is None or args.step < 1:
                    raise ValueError('export --experiment/--recipe requires --step with a positive trainer step')
                train_seed = setting['seed'] if args.train_seed is None else args.train_seed
                runs = run_paths(setting['experiment'], smoke=args.smoke, seed=train_seed, run_name=args.run_name)
                args.actor = runs['checkpoints'] / f'global_step_{args.step}' / 'actor'
                args.output = args.output or runs['exports'] / f'step-{args.step}'
                args.evidence = args.evidence or runs['evidence'] / f'checkpoint-readback-step-{args.step}.json'
            elif args.output is None or args.evidence is None:
                raise ValueError('export --actor requires --output and --evidence')
        else:
            args.asset_root = args.asset_root or paths['assets']
            args.source_root = args.source_root or paths['sources']
            if args.experiment or getattr(args, 'recipe', None):
                setting = run_identity(args.experiment, args.recipe)
                if 'custom' not in (setting['domain'], args.domain) and setting['domain'] != args.domain:
                    raise ValueError('evaluation domain differs from the experiment domain')
                if args.step is None or args.step < 1:
                    raise ValueError('evaluate --experiment/--recipe requires --step with a positive trainer step')
                train_seed = setting['seed'] if args.train_seed is None else args.train_seed
                runs = run_paths(setting['experiment'], smoke=args.smoke, seed=train_seed, run_name=args.run_name)
                args.model = runs['exports'] / f'step-{args.step}'
                args.output = args.output or runs['evidence'] / 'evaluation' / f'step-{args.step}' / evaluation_label(args)
            else:
                if args.model_key:
                    registry = load('assets.json')['models']
                    mapping = load_model_map(args.model_map)
                    if args.model_key in mapping:
                        args.model = Path(mapping[args.model_key]).expanduser()
                    elif args.model_key in registry:
                        args.model = paths['models'] / registry[args.model_key]['directory']
                    else:
                        raise ValueError(f'unknown model key: {args.model_key}')
                label = args.model_key or args.model.name
                name = args.run_name or evaluation_label(args)
                run_paths(label, run_name=name)
                args.output = args.output or paths['evidence'] / 'baselines' / args.domain / label / name
    return args


def evaluation_label(args):
    mode = "smoke" if args.smoke else "full"
    profile = "-passk" if getattr(args, "math_pass_k", False) else ""
    return f"{mode}{profile}-seed{args.seed}"


def load_model_map(path):
    import json
    return json.loads(path.read_text()) if path else {}


def print_preview(plan):
    """Show the resolved settings without loading models or starting a run."""
    setting = plan['setting']

    def model(role):
        key = setting[role]
        repo = setting['model_sources'][role]['repo']
        return key if repo == 'local' else f"{repo.split('/')[-1]} ({key})"

    sources = setting['coefficient_sources']
    swap = sources.get('sign_model') != sources.get('magnitude_model')
    print(f"{setting['experiment']} ({setting['mode']})  |  {setting['objective']}  |  "
          f"{setting['steps']} steps  |  seed {setting['seed']}")
    if setting['top_k']:
        print(f"Candidates   {setting['top_k']}")
    print(f"Schedule     {setting['mini_batch']} prompts per mini-batch  |  "
          f"optimizer updates/step: {setting['actor_updates_per_trainer_step']}")
    if 'resume_from' in setting:
        print(f"Resume       {setting['resume_from']}")
    if 'stop_at' in setting:
        print(f"Stop at      global step {setting['stop_at']}")
    print(f"Student      {model('student')}")
    if swap:
        print(f"Signs        {model('teacher')}")
        print(f"Magnitude    {model('second_teacher')}")
    else:
        print(f"Teacher      {model('teacher')}")
    if setting.get('base_policy'):
        print(f"Base policy  {model('base_policy')}")
    if probe := setting.get('probe'):
        print(f"Reference    {model('second_teacher')}")
        if probe['sign_operation'] not in GLOBAL_SIGN_OPERATIONS:
            ratio = f"{100 * probe['ratio']:g}%"
            rule = probe['match'] if probe['match'] in ('top_mag', 'bottom_mag') else probe['selection']
            selection = {
                'top_mag': f"top {ratio} by absolute log-probability gap",
                'bottom_mag': f"bottom {ratio} by absolute log-probability gap",
                'top_entropy': f"highest {ratio} by student entropy",
                'lowest_prob': f"lowest {ratio} by student probability",
                'random': f"random {ratio}",
            }[rule]
            if rule in ('top_mag', 'bottom_mag'):
                selection += f" ({probe['rank_by'].replace('_', ' ')})"
            if probe['match'] == 'within_selection_polarity':
                selection += ', matched counts per sign'
            elif probe['match']:
                selection = f"random, matching counts from the {selection}"
            print(f"Selection    {selection}")
        magnitude = 'original magnitudes'
        if probe['magnitude_operation'] == 'equalize':
            magnitude = f"fixed magnitude {probe['magnitude_scale']:g}"
        print(f"Probe        {probe['sign_operation']}  |  {probe['eligible']}  |  {magnitude}")
    elif setting.get('observer_teacher') and not swap:
        print(f"Observer     {model('second_teacher')}")
    if transform := setting.get('transform'):
        print(f"Transform    {transform['name']} {transform['params']}")
    print(f"Data         {plan['data']}")
    print(f"Run          {plan['output']}")
    print(f"Checkpoints  {plan['checkpoints']}")


def main():
    parser = argparse.ArgumentParser(
        prog='bash scripts/opd.sh', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Try on CPU\n  bash scripts/opd.sh probe --experiment math-7b --preset top20-mask --preview',
    )
    subs=parser.add_subparsers(dest='action',required=True)
    subs.add_parser('list',help='show available experiment names')
    subs.add_parser('doctor',help='check the pinned Python/GPU environment')
    subs.add_parser('test',help='run the tests after preparing the backend')
    backend=subs.add_parser('backend',help='prepare the veRL training backend')
    backend.add_argument('--destination',type=Path)
    backend_source = Path(os.environ['OPD_BACKEND_SOURCE']).expanduser() if os.environ.get('OPD_BACKEND_SOURCE') else None
    backend.add_argument('--source',type=Path,default=backend_source,help='clean pinned local backend source; defaults to OPD_BACKEND_SOURCE')
    model_map = Path(os.environ['OPD_MODEL_MAP']).expanduser() if os.environ.get('OPD_MODEL_MAP') else None
    common_train = argparse.ArgumentParser(add_help=False)
    recipe_group = common_train.add_mutually_exclusive_group(required=True)
    recipe_group.add_argument('--experiment', help='experiment name from bash scripts/opd.sh list')
    recipe_group.add_argument('--recipe', type=Path, help='your own JSON or YAML experiment file')
    preview = common_train.add_mutually_exclusive_group()
    preview.add_argument('--preview', action='store_true', help='print a short plan and exit without training')
    preview.add_argument('--dry-run', action='store_true', help='print the full plan as JSON and exit without training')
    common_train.add_argument('--models-root', type=Path, help='directory containing downloaded models')
    common_train.add_argument('--model-map', type=Path, default=model_map, help='JSON file mapping model keys to local paths')
    common_train.add_argument('--student', help='override student (model key in configs/assets.json or absolute path)')
    common_train.add_argument('--teacher', help='override teacher (model key in configs/assets.json or absolute path)')
    common_train.add_argument('--observer-teacher', help='score a second teacher during training (use --reference-teacher for probes)')
    common_train.add_argument('--base-policy',
                              help='optional frozen base policy (e.g. pi_0) for historical RL-shift probes')
    common_train.add_argument('--importance-threshold', type=float,
                              help='enable token-level vLLM-FSDP importance weight clipping at this threshold')
    common_train.add_argument('--no-importance-correction', action='store_true',
                              help='disable token-level vLLM-FSDP importance correction')
    common_train.add_argument('--data', type=Path, help='training prompts in Parquet format')
    common_train.add_argument('--runtime', type=Path)
    common_train.add_argument('--output', type=Path)
    common_train.add_argument('--checkpoints', type=Path)
    common_train.add_argument('--resume-from', type=Path, help='read a complete global_step_N checkpoint into a fresh run')
    common_train.add_argument('--stop-at', type=int, help='stop at this global step without changing the optimizer schedule')
    common_train.add_argument('--gpus', default=os.environ.get('OPD_GPUS', '0,1,2,3,4,5,6,7'))
    common_train.add_argument('--top-k', type=int, help='use student Top-K OPD with K candidates')
    common_train.add_argument('--run-name', help='label used by train, export and evaluate')
    common_train.add_argument('--smoke', action='store_true', help='run a short GPU test (default 2 steps)')
    common_train.add_argument('--steps', type=int, help='training steps for --smoke (1 to 5) or a custom recipe')
    common_train.add_argument('--seed', type=int, help='training and rollout seed (default 42)')
    common_train.add_argument('--teacher-temperature', type=float,
                              help='scale teacher logits by 1/tau during scoring (default 1.0)')
    common_train.add_argument('--save-frequency', type=int,
                              help='checkpoint save interval in trainer steps')
    common_train.add_argument('--observe-gradients', type=int, metavar='COORDINATES',
                              help='sample fixed gradient coordinates per rank before clipping. For full runs of sampled-token math-sign-swap this selects four updates per step instead of one')

    train = subs.add_parser('train', parents=[common_train], help='run an OPD training recipe')
    train.add_argument('--objective', choices=list(OBJECTIVES))
    train.add_argument('--sign-teacher', help='sign source model key in configs/assets.json or absolute path')
    train.add_argument('--magnitude-teacher', help='magnitude source model key in configs/assets.json or absolute path')
    train.add_argument('--transform', help='built-in advantage transform (standard, sign_swap, probe) or module.path:callable')
    train.add_argument('--transform-config', help='inline JSON object or JSON/YAML file of keyword params for --transform')

    probe = subs.add_parser('probe', parents=[common_train], help='change token advantage signs or magnitudes during training')
    probe.add_argument('--preset', choices=sorted(PROBE_PRESETS), metavar='NAME',
                       help='choose a preset from %(choices)s')
    probe.add_argument('--objective', choices=['sampled_token_k1', 'student_topk', 'student_topk16', 'student_topk64'])
    probe.add_argument('--selection', choices=list(SELECTIONS))
    probe.add_argument('--sign-operation', choices=list(SIGN_OPERATIONS))
    probe.add_argument('--magnitude-operation', choices=list(MAGNITUDE_OPERATIONS))
    probe.add_argument('--magnitude-scale', type=float,
                       help='shared constant c > 0 when --magnitude-operation equalize (default 1.0)')
    probe.add_argument('--ratio', type=float, help='fraction of positions to select, e.g. 0.2 for 20%%')
    probe.add_argument('--probed-teacher', help='teacher whose advantages are modified')
    probe.add_argument('--reference-teacher', help='model used to rank positions or compare signs')
    probe.add_argument('--rank-by', choices=list(RANK_BY),
                       help='gap source used to rank positions (reference, probed, or historical_shift)')
    probe.add_argument('--eligible', choices=list(ELIGIBLE), metavar='FILTER', help='limit changes to one group from %(choices)s')
    probe.add_argument('--match', choices=list(MATCH_TARGETS),
                       help='budget matching mode (top_mag, bottom_mag, or within_selection_polarity)')
    sources=subs.add_parser('sources',help='prepare pinned evaluation sources and Multi-IF checkers')
    sources.add_argument('--root',type=Path)
    prepare=subs.add_parser('prepare',help='prepare public training/evaluation assets')
    prepare.add_argument('kind',choices=['models','training','evaluation','snapshot'])
    prepare.add_argument('--root',type=Path)
    prepare.add_argument('--domain',choices=['math','code','if','tool','all','custom'])
    prepare.add_argument('--adapter', help='custom row converter (module:function)')
    prepare.add_argument('--roles',help='comma-separated model keys; omitted downloads all declared models')
    prepare.add_argument('--source-root',type=Path)
    prepare.add_argument('--source-file',type=Path)
    prepare.add_argument('--source-manifest',type=Path)
    prepare.add_argument('--limit',type=int,default=0,help='training prompts; 0 keeps the complete deterministic derived split')
    evaluation=subs.add_parser('evaluate',help='evaluate an initial student, teacher or exported checkpoint')
    evaluation.add_argument('--domain',required=True,choices=['math','code','if','tool','custom'])
    evaluation.add_argument('--data', type=Path, help='custom evaluation JSONL or Parquet file')
    evaluation.add_argument('--adapter', help='custom row converter (module:function)')
    evaluation.add_argument('--scorer', help='custom scorer (module:function), defaults to exact match')
    evaluation.add_argument('--samples', type=int, help='samples per custom evaluation prompt')
    model = evaluation.add_mutually_exclusive_group(required=True)
    model.add_argument('--model',type=Path)
    model.add_argument('--model-key',help='model key in configs/assets.json')
    model.add_argument('--experiment',help='evaluate the exported checkpoint of this experiment')
    model.add_argument('--recipe',type=Path,help='evaluate a checkpoint from your JSON or YAML experiment file')
    evaluation.add_argument('--model-map',type=Path,default=model_map)
    evaluation.add_argument('--step',type=int,help='exported trainer step for --experiment')
    evaluation.add_argument('--train-seed',type=int,default=None)
    evaluation.add_argument('--run-name',help='training run label, or baseline evaluation label')
    evaluation.add_argument('--asset-root',type=Path)
    evaluation.add_argument('--source-root',type=Path)
    evaluation.add_argument('--runtime',type=Path)
    evaluation.add_argument('--output',type=Path)
    evaluation.add_argument('--gpus',default=os.environ.get('OPD_EVAL_GPU','0'),help='one GPU per evaluator process')
    evaluation.add_argument('--seed',type=int,default=0)
    evaluation.add_argument('--smoke',action='store_true')
    evaluation.add_argument('--dry-run',action='store_true',help='print the evaluation plan as JSON and exit')
    evaluation.add_argument('--math-pass-k', action='store_true',
                            help='Math only: generate 256 samples per question and report Macro Pass@k')
    evaluation.add_argument('--max-tokens', type=int,
                            help='override per-turn/response max_tokens (e.g. 1024 for OLMo-2 Multi-IF)')
    evaluation.add_argument('--max-model-len', type=int,
                            help='override evaluator max_model_len (e.g. 4096 for OLMo-2 Multi-IF)')
    export=subs.add_parser('export',help='read back checkpoint shards and export Hugging Face weights')
    checkpoint = export.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument('--actor',type=Path)
    checkpoint.add_argument('--experiment')
    checkpoint.add_argument('--recipe',type=Path)
    export.add_argument('--step',type=int)
    export.add_argument('--train-seed',type=int,default=None)
    export.add_argument('--smoke',action='store_true',help='select the smoke training run')
    export.add_argument('--run-name')
    export.add_argument('--runtime',type=Path)
    export.add_argument('--output',type=Path)
    export.add_argument('--evidence',type=Path)
    diagnose = subs.add_parser('diagnose', help='analyze fixed rollouts or captured gradients')
    diagnostics = diagnose.add_subparsers(dest='diagnostic', required=True)
    alignment = diagnostics.add_parser('alignment', help='measure OPD alignment with an independent RL update')
    alignment.add_argument('--student', required=True, help='initial student')
    alignment.add_argument('--rl', required=True, help='independent RL model')
    target = alignment.add_mutually_exclusive_group(required=True)
    target.add_argument('--trained', help='exported OPD model for Transformer layer cosine')
    target.add_argument('--rollouts', type=Path, help='initial NPZ with strong teacher first and JustRL second')
    alignment.add_argument('--seed', type=int, default=42)
    alignment.add_argument('--device', default='cuda')
    alignment.add_argument('--output', type=Path)
    grads = diagnostics.add_parser('gradients', help='summarize saved micro-batch Gram matrices')
    grads.add_argument('inputs', type=Path, nargs='+')
    grads.add_argument('--output', type=Path, help='write the diagnostic JSON to this file')
    tokens = diagnostics.add_parser('tokens', help='diagnose sign conflict, Top-20%% overlap, and sandwiching on rollouts')
    tokens.add_argument('--rollouts', type=Path, required=True, help='trainer step_*.npz or tokenized JSONL')
    tokens.add_argument('--student', help='local path or Hugging Face model ID (omit all three for zero-GPU .npz mode)')
    tokens.add_argument('--reference', help='reference teacher model')
    tokens.add_argument('--other', help='other teacher model')
    tokens.add_argument('--teacher-temperature', type=float,
                        help='default temperature for both teachers when rescoring models (default 1.0)')
    tokens.add_argument('--reference-temperature', type=float,
                        help='override logit temperature for --reference when rescoring (defaults to --teacher-temperature)')
    tokens.add_argument('--other-temperature', type=float,
                        help='override logit temperature for --other when rescoring (defaults to --teacher-temperature)')
    tokens.add_argument('--top-k', type=int, help='teacher candidate count for joint hit rates (default 16)')
    tokens.add_argument('--device', help='defaults to cuda when available, otherwise cpu')
    tokens.add_argument('--max-cases', type=int, default=20)
    tokens.add_argument('--output', type=Path, help='write the diagnostic JSON to this file')
    profile = diagnostics.add_parser('probe-profile', help='profile top-20%% sign mismatches by stage, token category, or selector overlap')
    batches = profile.add_mutually_exclusive_group(required=True)
    batches.add_argument('--rollouts', type=Path, nargs='+', help='NPZ files, one complete rollout batch per file')
    batches.add_argument('--shards', type=Path, nargs='+', action='append',
                         help='all NPZ shards of a rollout batch in rank order; repeat for each batch')
    profile.add_argument('--tokenizer', type=Path, help='local tokenizer.json for the student; required for token categories')
    profile.add_argument('--overlap-only', action='store_true',
                         help='compare probed/reference top-20%% and mask-target sets without a tokenizer')
    profile.add_argument('--rank-by', choices=('reference', 'probed'), default='reference',
                         help='score with base_ref_log_prob (reference) or ref_log_prob (probed)')
    profile.add_argument('--output', type=Path, help='write the diagnostic JSON to this file')
    continuation = diagnostics.add_parser('continuation', help='score DeepCoder continuations from 25%% student prefixes')
    continuation.add_argument('--evaluation', metavar='STEP=DIR', action='append', required=True,
                              help='repeat for each completed Math evaluation directory')
    continuation.add_argument('--model-map', type=Path, default=model_map)
    continuation.add_argument('--output', type=Path, required=True)
    continuation.add_argument('--gpus', default=os.environ.get('OPD_EVAL_GPU', '0'),
                              help='comma-separated devices, one teacher replica per GPU')
    continuation.add_argument('--smoke', action='store_true', help='run one sample per AIME benchmark and source step')
    continuation.add_argument('--dry-run', action='store_true')
    args=parser.parse_args()
    if args.action == 'diagnose' and args.diagnostic == 'probe-profile':
        if not args.overlap_only and args.tokenizer is None:
            parser.error('probe-profile requires --tokenizer or --overlap-only')
        if args.overlap_only and args.rank_by != 'reference':
            parser.error('--overlap-only compares both rankings; omit --rank-by')
    if args.action == 'evaluate':
        if args.domain == 'custom' and args.data is None:
            parser.error('--domain custom requires --data')
        if args.domain != 'custom' and any(v is not None for v in (args.adapter, args.scorer, args.data, args.samples)):
            parser.error('--adapter, --scorer, --data and --samples require --domain custom')
    if args.action == 'evaluate' and args.math_pass_k and args.domain != 'math':
        parser.error('--math-pass-k requires --domain math')
    try:
        configure_paths(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.action == 'list':
        print('\n'.join(load('experiments.json')['experiments']))
    elif args.action=='doctor':
        from .training.environment import check
        check()
    elif args.action=='test':
        import subprocess, sys
        runtime = workspace_paths()['runtime']
        if not (runtime / '.opd-backend.json').is_file() or not (runtime / 'verl').is_dir():
            raise SystemExit('Prepare the backend before running tests: bash scripts/opd.sh backend')
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join(
            [str(ROOT), str(runtime / 'verl'), os.environ.get('PYTHONPATH', '')])}
        subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],cwd=ROOT,env=env,check=True)
    elif args.action=='backend':
        from .training.backend import prepare
        print(prepare(args.destination,args.source))
    elif args.action in ('train', 'probe'):
        from .training.train import build_plan, run
        try:
            if args.preview:
                return print_preview(build_plan(args))
            run(args)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.action=='sources':
        from .data.sources import materialize_sources
        print(materialize_sources(args.root))
    elif args.action=='prepare':
        import json
        from .data import prepare
        try:
            if (args.domain == 'custom' or args.adapter) and (args.kind != 'training' or args.domain != 'custom'):
                parser.error('use prepare training --domain custom with --adapter')
            if args.kind=='models':
                result = prepare.models(args)
            elif not args.domain:
                parser.error('--domain is required for data preparation')
            elif args.kind=='training':
                result = prepare.training(args)
            elif args.kind=='evaluation':
                result = prepare.evaluation(args)
            else:
                result = prepare.snapshot(args)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.action=='evaluate':
        from .eval.runner import run
        try:
            run(args)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.action == 'diagnose':
        import json
        from .config import write_json
        if args.diagnostic == 'gradients':
            from .diagnostics.gradients import summarize_file
            result = {str(path): summarize_file(path) for path in args.inputs}
        elif args.diagnostic == 'continuation':
            from .diagnostics.continuation import run
            try:
                result = run(args, load_model_map(args.model_map))
            except ValueError as exc:
                parser.error(str(exc))
        elif args.diagnostic in ('probe-profile', 'alignment'):
            if args.diagnostic == 'alignment':
                from .diagnostics.alignment import run
            else:
                from .diagnostics.profile import run
            try:
                result = run(args)
            except ValueError as exc:
                parser.error(str(exc))
        else:
            from .diagnostics.tokens import run
            if args.max_cases < 0:
                parser.error('--max-cases requires a nonnegative integer')
            try:
                result = run(args)
            except ValueError as exc:
                parser.error(str(exc))
        if args.diagnostic != 'continuation' and getattr(args, 'output', None):
            write_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    elif args.action=='export':
        from .training.checkpoint import export
        try:
            export(args)
        except ValueError as exc:
            parser.error(str(exc))


if __name__ == '__main__':
    main()
