"""Check package versions and run CUDA and FlashAttention kernels."""
from __future__ import annotations

import json
import os
from importlib.metadata import PackageNotFoundError, version
import re
import sys
from ..config import ROOT


def package_errors():
    errors = []
    packages = {}
    for filename in ('requirements.txt', 'requirements-gpu.txt'):
        for line in (ROOT / filename).read_text().splitlines():
            if not line.strip() or line.startswith('#'):
                continue
            name, expected = line.strip().split('==')
            name = re.sub(r'\[.*\]', '', name)
            try:
                actual = version(name)
            except PackageNotFoundError:
                actual = 'missing'
            packages[name] = actual
            if actual.split('+')[0] != expected:
                errors.append(f'{name}: expected {expected}, found {actual}')
    return packages, errors


def check():
    if sys.version_info[:2] != (3, 10):
        raise SystemExit(f'Use Python 3.10; this interpreter is {sys.version.split()[0]} ({sys.executable})')
    packages, errors = package_errors()
    if errors:
        raise SystemExit('Environment mismatch; run scripts/setup.sh with the intended interpreter:\n' + '\n'.join(errors))
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('OPD_GPUS', os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
    import torch
    import vllm  # noqa: F401 - verify that the installed vLLM can load
    import nltk
    from flash_attn import flash_attn_func

    for name in ('punkt', 'punkt_tab'):
        try:
            nltk.data.find('tokenizers/' + name)
        except LookupError:
            raise SystemExit(f'Missing NLTK resource {name}; run scripts/setup.sh') from None
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable; check the NVIDIA driver and GPU allocation')
    if not torch.cuda.is_bf16_supported():
        raise SystemExit('The selected GPU must support bfloat16')
    assert torch.ones(1, device='cuda').item() == 1
    query = torch.randn(1, 16, 2, 64, device='cuda', dtype=torch.bfloat16)
    result = flash_attn_func(query, query, query, causal=True)
    assert result.shape == query.shape and torch.isfinite(result).all().item()
    torch.cuda.synchronize()
    report = {'python': sys.version.split()[0], 'executable': sys.executable,
              'packages': packages, 'torch_cuda': torch.version.cuda,
              'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
              'gpus': [{'name': torch.cuda.get_device_name(i),
                        'memory_gib': round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 1)}
                       for i in range(torch.cuda.device_count())],
              'nltk_resources': ['punkt', 'punkt_tab'],
              'cuda_kernel': 'passed', 'flash_attention_bf16_kernel': 'passed'}
    print(json.dumps(report, indent=2))
    print('OPD_ENVIRONMENT_OK', flush=True)
    return report


if __name__ == '__main__':
    check()
