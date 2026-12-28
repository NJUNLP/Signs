#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ -f "$repo/.env" ]]; then
  set -a
  source "$repo/.env"
  set +a
fi
export USE_TF=0
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
install_gpu=0
case "${1:-}" in
  '') ;;
  --install-gpu) install_gpu=1 ;;
  -h|--help)
    printf 'Usage: bash scripts/setup.sh [--install-gpu]\nReuse a compatible GPU image, or install the pinned GPU packages explicitly.\n'
    exit 0 ;;
  *) printf 'Unknown setup option: %s\n' "$1" >&2; exit 2 ;;
esac
base_python="${OPD_BASE_PYTHON:-python3}"
venv="${OPD_VENV:-$repo/.venv}"
python_bin="${OPD_PYTHON:-$venv/bin/python}"
if [[ -n "${OPD_PYTHON:-}" && ! -x "$python_bin" ]]; then
  printf 'OPD_PYTHON is not executable: %s\n' "$python_bin" >&2
  exit 2
fi
check_python="$base_python"
if [[ -x "$python_bin" ]]; then check_python="$python_bin"; fi
if ! command -v "$check_python" >/dev/null 2>&1; then
  printf 'Python executable not found: %s. Set OPD_BASE_PYTHON or OPD_PYTHON in .env.\n' "$check_python" >&2
  exit 2
fi
"$check_python" - <<'PY'
import sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit(f'Set OPD_BASE_PYTHON or OPD_PYTHON to Python 3.10; found {sys.version.split()[0]}')
PY
if [[ ! -x "$python_bin" ]]; then
  "$base_python" -m venv --system-site-packages "$venv"
fi
if [[ "$install_gpu" -eq 1 ]]; then
  "$python_bin" -m pip install packaging ninja wheel setuptools
  "$python_bin" - "$repo/requirements-gpu.txt" <<'PY'
from pathlib import Path
import subprocess, sys
pins = [line for line in Path(sys.argv[1]).read_text().splitlines() if line and not line.startswith('#')]
subprocess.run([sys.executable, '-m', 'pip', 'install', *[p for p in pins if not p.startswith('flash-attn==')]], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-build-isolation', *[p for p in pins if p.startswith('flash-attn==')]], check=True)
PY
else
  "$python_bin" - <<'PY'
from importlib.metadata import PackageNotFoundError, version
from opd.config import ROOT
errors = []
for line in (ROOT / 'requirements-gpu.txt').read_text().splitlines():
    if not line or line.startswith('#'): continue
    name, expected = line.split('==')
    try: actual = version(name)
    except PackageNotFoundError: actual = 'missing'
    if actual.split('+')[0] != expected: errors.append(f'{name}: expected {expected}, found {actual}')
if errors:
    raise SystemExit('A compatible GPU stack is required:\n' + '\n'.join(errors) +
                     '\nUse a compatible image, or run scripts/setup.sh --install-gpu in a CUDA development environment.')
PY
fi
"$python_bin" -m pip install -r "$repo/requirements.txt"
"$python_bin" - <<'PY'
import nltk
for name in ('punkt','punkt_tab'):
    try:
        nltk.data.find('tokenizers/'+name)
    except LookupError:
        try:
            nltk.download(name,quiet=True,raise_on_error=True)
        except (OSError, ValueError):
            raise SystemExit(
                f'Cannot prepare NLTK resource {name}. On an offline node, set NLTK_DATA '
                'in .env to an existing cache containing tokenizers/punkt and '
                'tokenizers/punkt_tab, then rerun setup.'
            ) from None
PY
"$python_bin" -m opd.training.environment
printf 'OPD_SETUP_OK interpreter=%s\n' "$python_bin"
