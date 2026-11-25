#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PIP_CACHE_DIR="$PWD/cache/pip"
export XDG_CACHE_HOME="$PWD/cache"
if [[ -z "${AK_PYTHON:-}" ]]; then
    for candidate in python3.11 python3.12 python3.10 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            if "$candidate" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)'; then
                AK_PYTHON="$candidate"; break
            fi
        fi
    done
fi
AK_PYTHON="${AK_PYTHON:-python3}"
"$AK_PYTHON" - <<'PY'
import sys
assert (3,10) <= sys.version_info[:2] <= (3,12), 'Use Python 3.10, 3.11, or 3.12; suggested: 3.11.'
PY
if [[ ! -d .venv ]]; then "$AK_PYTHON" -m venv .venv; fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
mkdir -p data/raw data/processed runs cache
.venv/bin/python -m pip freeze > environment.lock.txt
.venv/bin/python doctor.py
echo 'Activate with: source .venv/bin/activate'
