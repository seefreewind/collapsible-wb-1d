#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p results/phase84/tmp
export PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$PWD/results/phase84/tmp"
py="${PYTHON:-python3}"
"$py" -m pytest -q tests/test_unified84.py -p no:cacheprovider
"$py" scripts/local84.py
"$py" scripts/switch84.py
"$py" scripts/shocks84.py
"$py" scripts/contacts84.py
"$py" scripts/cuffs84.py
"$py" scripts/summary84.py
