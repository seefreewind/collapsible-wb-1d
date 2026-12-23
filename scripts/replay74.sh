#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
out=results/phase74
mkdir -p "$out/tmp"
export TMPDIR="$PWD/$out/tmp" MPLCONFIGDIR="$PWD/.mpl"
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
py="${PYTHON:-python3}"
"$py" scripts/run_phase74.py --legacy >"$out/run.log" 2>&1
"$py" scripts/diagnose74.py --legacy >"$out/diag.log" 2>&1
"$py" scripts/run_phase74.py >"$out/incident.log" 2>&1
"$py" scripts/diagnose74.py >"$out/incident_diag.log" 2>&1
"$py" scripts/ablate74.py >"$out/ablate2.log" 2>&1
"$py" scripts/resonance74.py
"$py" scripts/summary74.py
