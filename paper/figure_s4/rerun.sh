#!/bin/sh
# Computes everything again. The results are written into the folder rerun.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
P="${PYTHON:-python3}"
CXX="${CXX:-clang++}"
W="${WORKERS:-4}"
"$P" inputs.py
"$CXX" -O3 -march=native -ffp-contract=fast -std=c++17 -shared -fPIC balanced.cpp -o balanced.so
"$P" experiment.py base cache --workers "$W"
"$CXX" -O3 -march=native -ffast-math -std=c++17 -shared -fPIC balanced.cpp -o balanced.so
"$P" extra_blocks.py
"$CXX" -O3 -march=native -ffast-math -std=c++17 -shared -fPIC augmented.cpp -o blocks_native.so
"$P" validate.py
"$P" validate_blocks.py
"$P" experiment.py refined cache --workers "$W"
"$P" combine.py cache rerun
"$P" plot_s4.py rerun/errors.csv rerun
"$P" check_critical.py
