#!/bin/sh
# Use a clean Python 3.11 environment with the core dependencies installed.
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1 HF_HUB_OFFLINE=1
python -I -B tool/build_native.py
python -I -B - <<'PY'
import os, platform, sys, unittest
from importlib.metadata import version
print(platform.system(),platform.machine(),sys.version,flush=True)
for k in ('numpy','scipy','tifffile','imagecodecs','zarr','numcodecs'):
    print(k,version(k))
if not __debug__:raise SystemExit("test assertions must be enabled")
for folder,pattern in (('tests','test_*.py'),('demo','test_demo.py')):
    suite=unittest.TestLoader().discover(folder,pattern=pattern)
    checks=unittest.TextTestRunner(verbosity=2).run(suite)
    if not checks.testsRun or not checks.wasSuccessful() or checks.skipped:
        raise SystemExit("missing, skipped or failed tests")
PY
python -I -B docs/verify.py >/dev/null
python -I -B benchmark/compare.py --help >/dev/null
python -I -B tool/plan.py --help >/dev/null
python -I -B integration/check_reader.py --help >/dev/null
python -I -B integration/flat/test_export_validity.py -v
python -I -B integration/flat/check_example.py .
(cd integration/flat/labels && python -I -B evaluate_labels.py)
echo 'PASS native build, unit tests, CLI demo, benchmark tables, mask export and label scores'
