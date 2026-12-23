#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p results/phase82/tmp
export PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$PWD/results/phase82/tmp" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
py="${PYTHON:-python3}"
"$py" -m pytest -q tests/test_contact82.py -p no:cacheprovider
"$py" scripts/run_phase82.py
"$py" scripts/work82.py
"$py" scripts/summary82.py
"$py" scripts/bins82.py
