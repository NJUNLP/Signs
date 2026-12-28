"""Check FSDP shards and export Hugging Face weights."""

from __future__ import annotations
import os
import re
import subprocess
import sys
from ..config import ROOT, write_json


def inspect(actor):
    import torch

    state = {}
    shards = []
    for kind in ('model', 'optim', 'extra_state'):
        files = sorted(actor.glob(kind + '_world_size_*_rank_*.pt'))
        if not files:
            raise ValueError(f'checkpoint lacks {kind} shards')
        ranks = set()
        for file in files:
            match = re.fullmatch(rf'{kind}_world_size_(\d+)_rank_(\d+)\.pt', file.name)
            if not match:
                raise ValueError(f'invalid checkpoint shard name: {file.name}')
            world, rank = map(int, match.groups())
            if world != len(files) or rank >= world or rank in ranks:
                raise ValueError(f'incomplete {kind} rank coverage')
            ranks.add(rank)
        if state and len(files) != state['model']['world_size']:
            raise ValueError(f'{kind} world size differs from model')
        shards.extend(files)
        state[kind] = {'ranks': len(files), 'world_size': len(files)}

    # Only load shards from trusted runs. Optimizer state requires pickle.
    for file in shards:
        print(f'CHECKPOINT_READBACK {file.name}', flush=True)
        if not torch.load(file, map_location='cpu', weights_only=False):
            raise ValueError(f'empty checkpoint payload {file.name}')
    if not (actor / 'huggingface/config.json').is_file():
        raise ValueError('checkpoint lacks model config')
    return state


def export(args):
    actor = args.actor.resolve()
    output = args.output.resolve()
    if output.exists():
        raise ValueError('refusing to overwrite an existing model export')
    report = inspect(actor)
    env = {**os.environ, 'PYTHONPATH': str(ROOT) + os.pathsep + str(args.runtime.resolve() / 'verl')}
    subprocess.run(
        [
            sys.executable,
            '-m',
            'verl.model_merger',
            'merge',
            '--backend',
            'fsdp',
            '--local_dir',
            str(actor),
            '--target_dir',
            str(output),
        ],
        env=env,
        check=True,
    )
    from transformers import AutoTokenizer, AutoConfig
    from safetensors import safe_open

    AutoConfig.from_pretrained(output, local_files_only=True)
    AutoTokenizer.from_pretrained(output, local_files_only=True)
    shards = sorted(output.glob('*.safetensors'))
    if not shards:
        raise ValueError('export produced no safe tensor weights')
    for shard in shards:
        with safe_open(shard, framework='pt', device='cpu') as handle:
            if not list(handle.keys()):
                raise ValueError('empty exported shard')
    write_json(
        args.evidence.resolve(),
        {
            'status': 'checkpoint_readback_and_export_complete',
            'checkpoint': str(actor),
            'checkpoint_shards': report,
            'export': str(output),
            'export_shards': [p.name for p in shards],
        },
    )
