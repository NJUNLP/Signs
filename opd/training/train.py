"""Launch an OPD run and save its configuration and exit status."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from importlib.metadata import version
from ..config import (
    ROOT,
    digest,
    load,
    load_mapping_file,
    require_model_metadata as require_model_metadata,
    resolve,
    verify_model_shards,
    write_json,
)
from ..probe import PROBE_SPEC_KEYS


def source_identity():
    files = sorted(
        p
        for d in ('opd', 'configs', 'third_party')
        for p in (ROOT / d).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts
    )
    head = subprocess.run(
        ['git', '-C', str(ROOT), 'rev-parse', '--verify', 'HEAD'], capture_output=True, text=True
    )
    return {
        'commit': head.stdout.strip() if (ROOT / '.git').exists() else None,
        'files': {str(p.relative_to(ROOT)): digest(p) for p in files},
    }


def runtime_identity():
    pinned = {
        'torch': '2.7.0',
        'vllm': '0.9.0',
        'transformers': '4.52.3',
        'ray': '2.43.0',
        'flash-attn': '2.7.4.post1',
        'numpy': '1.26.4',
        'tensordict': '0.8.3',
        'math-verify': '0.9.0',
        'latex2sympy2-extended': '1.11.0',
        'tokenizers': '0.21.1',
        'sympy': '1.14.0',
        'einops': '0.8.1',
    }
    actual = {name: version(name) for name in pinned}
    mismatches = {
        name: {'expected': expected, 'actual': actual[name]}
        for name, expected in pinned.items()
        if actual[name].split('+')[0] != expected
    }
    if mismatches and os.environ.get('OPD_ALLOW_UNPINNED_RUNTIME', '').strip().lower() not in (
        '1',
        'true',
        'yes',
    ):
        name, info = next(iter(mismatches.items()))
        raise ValueError(f'{name} version differs: expected {info["expected"]}, found {info["actual"]}')
    identity = {'python': sys.version, 'packages': actual}
    if mismatches:
        identity.update(pinned=False, mismatches=mismatches)
    return identity


def _parse_transform_args(args):
    name = getattr(args, "transform", None)
    raw_config = getattr(args, "transform_config", None)
    if name is None and raw_config is None:
        return None
    if name is None:
        raise ValueError("--transform-config requires --transform")
    params = None
    if raw_config is not None:
        stripped = raw_config.strip()
        if stripped.startswith("{"):
            params = json.loads(stripped)
            if not isinstance(params, dict):
                raise ValueError("--transform-config JSON must be an object")
        else:
            params = load_mapping_file(Path(raw_config))
    return {"name": name, "params": params or {}}


def resolve_training(args):
    probe = None
    if getattr(args, "action", None) == "probe":
        keys = ("preset", *PROBE_SPEC_KEYS, "probed_teacher", "reference_teacher")
        probe = {key: getattr(args, key) for key in keys if getattr(args, key, None) is not None}
    transform = _parse_transform_args(args)
    coordinates = getattr(args, "observe_gradients", None)
    if coordinates is not None and coordinates < 1:
        raise ValueError("--observe-gradients requires a positive coordinate count")
    return resolve(
        getattr(args, "experiment", None),
        recipe=getattr(args, "recipe", None),
        smoke=args.smoke,
        steps=args.steps,
        seed=args.seed,
        objective=getattr(args, "objective", None),
        top_k=getattr(args, "top_k", None),
        model_keys=json.loads(args.model_map.read_text()) if getattr(args, "model_map", None) else (),
        student=getattr(args, "student", None),
        teacher=getattr(args, "teacher", None),
        sign_teacher=getattr(args, "sign_teacher", None),
        magnitude_teacher=getattr(args, "magnitude_teacher", None),
        observer_teacher=getattr(args, "observer_teacher", None),
        base_policy=getattr(args, "base_policy", None),
        probe=probe,
        transform=transform,
        importance_threshold=getattr(args, "importance_threshold", None),
        disable_importance_correction=getattr(args, "no_importance_correction", False),
        observe_gradients=coordinates,
        teacher_temperature=getattr(args, "teacher_temperature", None),
        save_frequency=getattr(args, "save_frequency", None),
    )


def build_plan(args):
    setting = getattr(args, "setting", None) or resolve_training(args)
    if not re.fullmatch(r'\d+(,\d+)*', args.gpus) or len(set(args.gpus.split(','))) != len(
        args.gpus.split(',')
    ):
        raise ValueError('GPUs must be distinct comma-separated device IDs')
    ngpu = len(args.gpus.split(','))
    if setting['mini_batch'] * setting['rollout_n'] % ngpu:
        raise ValueError('response mini-batch must divide evenly across GPUs')
    models = load('assets.json')['models']
    mapping = json.loads(args.model_map.read_text()) if args.model_map else {}
    paths = {}
    model_sources = {}
    roles = ('student', 'teacher', 'second_teacher')
    if setting.get('base_policy'):
        roles = (*roles, 'base_policy')
    for role in roles:
        key = setting[role]
        if key in models:
            paths[role] = str(Path(mapping.get(key, args.models_root / models[key]['directory'])).expanduser().resolve())
            model_sources[role] = models[key]
        else:
            resolved_path = str(Path(mapping.get(key, key)).expanduser().resolve())
            paths[role] = resolved_path
            model_sources[role] = {'repo': 'local', 'revision': None, 'directory': resolved_path}
    setting['model_sources'] = model_sources
    setting['paths'] = paths
    if setting['teacher'] != setting['second_teacher'] and paths['teacher'] == paths['second_teacher']:
        raise ValueError('distinct teacher identities resolve to the same model directory')
    if (
        paths.get('base_policy')
        and setting['second_teacher'] != setting['base_policy']
        and paths['second_teacher'] == paths['base_policy']
    ):
        raise ValueError(
            'distinct reference_teacher and base_policy identities resolve to the same model directory'
        )
    output = args.output.resolve()
    checkpoints = args.checkpoints.resolve()
    runtime = args.runtime.resolve() / 'verl'
    if output == checkpoints:
        raise ValueError('keep run evidence and checkpoint storage in separate directories')
    prompt, response = setting['prompt_tokens'], setting['response_tokens']
    budget = prompt + response + 1
    actor_budget = setting['actor_token_budget'] or budget
    values = {
        'algorithm.adv_estimator': 'opd',
        'algorithm.use_kl_in_reward': False,
        'algorithm.rollout_correction.rollout_is': 'token'
        if setting['importance_threshold'] is not None
        else None,
        'algorithm.rollout_correction.rollout_is_threshold': setting['importance_threshold']
        if setting['importance_threshold'] is not None
        else 5.0,
        'algorithm.rollout_correction.rollout_rs': None,
        'algorithm.rollout_correction.bypass_mode': False,
        'data.train_files': str(args.data.resolve()),
        'data.val_files': str(args.data.resolve()),
        'data.train_batch_size': setting['batch'],
        'data.max_prompt_length': prompt,
        'data.max_response_length': response,
        'data.filter_overlong_prompts': True,
        'data.truncation': 'error',
        'data.shuffle': False,
        'data.seed': setting['seed'],
        'data.return_raw_chat': True,
        'data.apply_chat_template_kwargs.enable_thinking': False,
        'actor_rollout_ref.model.path': paths['student'],
        'actor_rollout_ref.model.override_config.attn_implementation': 'flash_attention_2',
        'actor_rollout_ref.model.use_fused_kernels': False,
        'actor_rollout_ref.model.use_remove_padding': True,
        'actor_rollout_ref.model.enable_gradient_checkpointing': True,
        'actor_rollout_ref.ref.model.path': paths['teacher'],
        'actor_rollout_ref.ref.model.base_model_path': paths['second_teacher'],
        'actor_rollout_ref.actor.optim.lr': setting['lr'],
        'actor_rollout_ref.actor.optim.optimizer': 'AdamW',
        'actor_rollout_ref.actor.optim.optimizer_impl': 'torch.optim',
        'actor_rollout_ref.actor.optim.weight_decay': 0.01,
        'actor_rollout_ref.actor.optim.lr_scheduler_type': 'constant',
        'actor_rollout_ref.actor.optim.lr_warmup_steps_ratio': 0.0,
        'actor_rollout_ref.actor.grad_clip': 1.0,
        'actor_rollout_ref.actor.use_torch_compile': setting['compile'],
        'actor_rollout_ref.actor.use_dynamic_bsz': setting['dynamic_batch'],
        'actor_rollout_ref.actor.loss_agg_mode': 'token-mean',
        'actor_rollout_ref.actor.clip_ratio': 0.2,
        'actor_rollout_ref.actor.clip_ratio_low': 0.2,
        'actor_rollout_ref.actor.clip_ratio_high': 0.2,
        'actor_rollout_ref.actor.ppo_mini_batch_size': setting['mini_batch'],
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': 1,
        'actor_rollout_ref.actor.ppo_epochs': 1,
        'actor_rollout_ref.actor.use_kl_loss': False,
        'actor_rollout_ref.actor.kl_loss_coef': 0.0,
        'actor_rollout_ref.actor.kl_loss_type': 'low_var_kl',
        'actor_rollout_ref.actor.entropy_coeff': 0.0,
        'actor_rollout_ref.actor.entropy_from_logits_with_chunking': True,
        'actor_rollout_ref.actor.ppo_max_token_len_per_gpu': actor_budget,
        'actor_rollout_ref.actor.fsdp_config.param_offload': True,
        'actor_rollout_ref.actor.fsdp_config.optimizer_offload': True,
        'actor_rollout_ref.rollout.calculate_log_probs': True,
        'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu': setting['logprob_micro_batch'],
        'actor_rollout_ref.rollout.log_prob_use_dynamic_bsz': True,
        'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu': actor_budget,
        'actor_rollout_ref.rollout.tensor_model_parallel_size': 1,
        'actor_rollout_ref.rollout.name': 'vllm',
        'actor_rollout_ref.rollout.seed': setting['seed'],
        'actor_rollout_ref.rollout.gpu_memory_utilization': setting['gpu_memory_utilization'],
        'actor_rollout_ref.rollout.enforce_eager': args.smoke,
        'actor_rollout_ref.rollout.n': setting['rollout_n'],
        'actor_rollout_ref.rollout.max_model_len': setting.get('rollout_context_tokens') or budget,
        'actor_rollout_ref.rollout.max_num_batched_tokens': setting['rollout_token_budget'] or budget,
        'actor_rollout_ref.rollout.temperature': 1.0,
        'actor_rollout_ref.rollout.top_p': 1.0,
        'actor_rollout_ref.rollout.log_prob_top_k': setting['top_k'],
        'actor_rollout_ref.rollout.teacher_temperature': setting['teacher_temperature'],
        'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu': setting['logprob_micro_batch'],
        'actor_rollout_ref.ref.log_prob_use_dynamic_bsz': True,
        'actor_rollout_ref.ref.log_prob_max_token_len_per_gpu': actor_budget,
        'actor_rollout_ref.ref.fsdp_config.param_offload': True,
        'reward_model.reward_manager': 'naive',
        'custom_reward_function.path': str(ROOT / 'opd/training/noop_reward.py'),
        'custom_reward_function.name': 'reward_func',
        'trainer.critic_warmup': 0,
        'trainer.balance_batch': True,
        'trainer.val_before_train': False,
        'trainer.logger': ['console'],
        'trainer.log_val_generations': 0,
        'trainer.project_name': 'opd',
        'trainer.experiment_name': setting['experiment'],
        'trainer.n_gpus_per_node': ngpu,
        'trainer.nnodes': 1,
        'trainer.save_freq': setting['save_frequency'],
        'trainer.max_actor_ckpt_to_keep': None,
        'trainer.max_critic_ckpt_to_keep': 0,
        'trainer.default_local_dir': str(checkpoints),
        'trainer.test_freq': -1,
        'trainer.total_epochs': setting['steps'],
        'trainer.total_training_steps': setting['steps'],
        'trainer.resume_mode': 'disable',
    }
    stop = getattr(args, 'stop_at', None)
    if stop is not None:
        if not 1 <= stop <= setting['steps']:
            raise ValueError('--stop-at must be within the configured training schedule')
        setting['stop_at'] = stop
    resume = getattr(args, 'resume_from', None)
    if resume is not None:
        resume = resume.resolve()
        match = re.fullmatch(r'global_step_(\d+)', resume.name)
        if not match or not 0 < int(match[1]) < (stop or setting['steps']):
            raise ValueError('--resume-from requires global_step_N before the stopping step')
        setting['resume_from'] = str(resume)
        values['trainer.resume_mode'] = 'resume_path'
        values['trainer.resume_from_path'] = str(resume)
        values['trainer.del_local_ckpt_after_load'] = False
    if setting.get('actor_model_dtype'):
        values['actor_rollout_ref.actor.fsdp_config.model_dtype'] = setting['actor_model_dtype']
    if paths.get('base_policy'):
        values['actor_rollout_ref.model.base_model_path'] = paths['base_policy']
    if paths['teacher'] == paths['second_teacher']:
        del values['actor_rollout_ref.ref.model.base_model_path']
    if setting.get('observe_gradients'):
        values['actor_rollout_ref.actor.use_dynamic_bsz'] = False
    python_paths = [str(ROOT), str(runtime)]
    if ':' in setting.get('transform', {}).get('name', ''):
        # Resolve caller paths before the trainer changes its working directory.
        python_paths.extend(str(Path(p).resolve()) for p in os.getenv('PYTHONPATH', '').split(os.pathsep) if p)
    env = {
        'CUDA_VISIBLE_DEVICES': args.gpus,
        'PYTHONPATH': os.pathsep.join(dict.fromkeys(python_paths)),
        'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
        'VLLM_USE_V1': os.environ.get('VLLM_USE_V1', '0'),
        'TOKENIZERS_PARALLELISM': 'false',
        'OPD_RESOLVED_CONFIG': str(output / 'resolved.json'),
        'OPD_METADATA_ROOT': str(output),
        'WANDB_MODE': 'disabled',
    }
    short = hashlib.sha256(str(output).encode()).hexdigest()[:12]
    temp = f'/tmp/opd-{short}'
    values['ray_kwargs.ray_init._temp_dir'] = temp
    for key in (
        'PYTHONPATH',
        'OPD_RESOLVED_CONFIG',
        'OPD_METADATA_ROOT',
        'TOKENIZERS_PARALLELISM',
        'VLLM_USE_V1',
    ):
        values['ray_kwargs.ray_init.runtime_env.env_vars.' + key] = env[key]
    # Hydra ++ also accepts keys missing from the upstream config.
    overrides = ['++' + key + '=' + json.dumps(value, separators=(',', ':')) for key, value in values.items()]
    command = [sys.executable, '-m', 'opd.training.runtime', *overrides]
    return {
        'setting': setting,
        'command': command,
        'environment': env,
        'hydra': values,
        'output': str(output),
        'checkpoints': str(checkpoints),
        'data': str(args.data.resolve()),
    }


def preflight(plan):
    if 'resume_from' in plan['setting']:
        root = Path(plan['setting']['resume_from'])
        size = plan['hydra']['trainer.n_gpus_per_node']
        files = [root / 'data.pt']
        files.extend(root / 'actor' / f'{part}_world_size_{size}_rank_{rank}.pt'
                     for rank in range(size) for part in ('model', 'optim', 'extra_state'))
        for path in files:
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f'incomplete resume checkpoint: {path}')
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq

    paths = plan['setting']['paths']
    tokenizers = []
    reports = {}
    for role, path in paths.items():
        directory = Path(path)
        shards = verify_model_shards(directory, role)
        config = json.loads((directory / 'config.json').read_text())
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        tokenizers.append(tokenizer)
        reports[role] = {
            'config_sha256': digest(directory / 'config.json'),
            'tokenizer_sha256': digest(directory / 'tokenizer.json'),
            'weight_shards': shards,
            'vocab_size': config['vocab_size'],
            'expected_source': plan['setting']['model_sources'][role],
            'local_revision_verified': False,
        }
        source_receipt = directory / 'opd-source.json'
        expected = plan['setting']['model_sources'][role]
        if source_receipt.is_file() and expected.get('revision') is not None:
            actual = json.loads(source_receipt.read_text())
            if any(actual.get(key) != expected[key] for key in ('repo', 'revision')):
                raise ValueError(f'{role} receipt identifies a different model version')
            reports[role]['local_revision_verified'] = True
    if any(t.get_vocab() != tokenizers[0].get_vocab() for t in tokenizers[1:]):
        raise ValueError('teacher/student token IDs differ')
    bound = min(r['vocab_size'] for r in reports.values())
    if plan['setting']['top_k'] > reports['student']['vocab_size']:
        raise ValueError('top_k exceeds student vocabulary size')
    primary_support = min(reports['student']['vocab_size'], reports['teacher']['vocab_size'])
    if plan['setting'].get('observer_teacher') and bound < primary_support:
        raise ValueError('observer vocabulary would restrict the baseline student rollout support')
    if (
        plan['setting']['objective'] == 'full_vocabulary' or plan['setting']['top_k'] > 0
    ) and bound < reports['student']['vocab_size']:
        raise ValueError(
            f"{plan['setting']['objective']} teachers must cover the entire student output vocabulary "
            f"(student={reports['student']['vocab_size']}, min_shared={bound})"
        )
    if bound < reports['student']['vocab_size']:
        plan['hydra']['actor_rollout_ref.model.external_lib'] = 'opd.training.vocabulary'
        plan['command'].append('++actor_rollout_ref.model.external_lib="opd.training.vocabulary"')
        for key, value in {'OPD_SHARED_VOCAB_SIZE': str(bound), 'OPD_ENABLE_VOCAB_GUARD': '1'}.items():
            plan['environment'][key] = value
            plan['command'].append(
                '++ray_kwargs.ray_init.runtime_env.env_vars.' + key + '=' + json.dumps(value)
            )
    data = Path(plan['data'])
    rows = pq.read_metadata(data).num_rows
    if rows < plan['setting']['batch']:
        raise ValueError('training data has fewer rows than one prompt batch')
    return {'models': reports, 'data': {'sha256': digest(data), 'rows': rows}, 'shared_vocab_size': bound}


def run(args):
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    from .backend import backend_identity

    receipt = args.runtime / '.opd-backend.json'
    if not receipt.is_file() or json.loads(receipt.read_text()) != backend_identity():
        raise ValueError(
            'prepare the current OPD backend with scripts/opd.sh backend in a fresh runtime directory'
        )
    output = Path(plan['output'])
    checkpoints = Path(plan['checkpoints'])
    if (output / 'resolved.json').exists():
        raise ValueError('use a fresh output directory for each run')
    if checkpoints.exists() and any(checkpoints.iterdir()):
        raise ValueError('use a fresh checkpoint directory for each run')
    evidence = preflight(plan)
    runtime = runtime_identity()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'resolved.json', plan['setting'])
    write_json(
        output / 'launch.json',
        {**plan, 'source': source_identity(), 'preflight': evidence, 'runtime': runtime},
    )
    environment = {**os.environ, **plan['environment']}
    result = subprocess.run(plan['command'], env=environment, cwd=ROOT)
    write_json(
        output / 'exit.json', {'returncode': result.returncode, 'training_success': result.returncode == 0}
    )
    result.check_returncode()
