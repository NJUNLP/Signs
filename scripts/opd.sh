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
python_bin="${OPD_PYTHON:-${OPD_VENV:-$repo/.venv}/bin/python}"
if [[ -n "${OPD_PYTHON:-}" && ! -x "$python_bin" ]]; then
  printf 'OPD_PYTHON is not executable: %s\n' "$python_bin" >&2
  exit 2
fi
if [[ -n "${OPD_VENV:-}" && -z "${OPD_PYTHON:-}" && ! -x "$python_bin" ]]; then
  printf 'Configured environment is missing; run bash %s/scripts/setup.sh\n' "$repo" >&2
  exit 2
fi
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
exec "$python_bin" -m opd.cli "$@"
