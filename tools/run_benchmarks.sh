#!/usr/bin/env bash
# Pull, reinstall (builds the C kernel) and run the official benchmarks; all output goes to
# bench-results.txt in the repository root so it can be read back without copy-pasting.
cd "$(dirname "$0")/.." || exit 1
OUT=bench-results.txt
PY=python
[ -x .venv/bin/python ] && PY=.venv/bin/python
{
  echo "=== $(date) ==="
  git pull 2>&1 | tail -3
  "$PY" -m pip install -e . -q 2>&1 | grep -v "notice" | tail -3
  "$PY" -c "import differometor.static_lu as S; print('C kernel:', S._kernel is not None)"
  for run in 1 2; do
    echo "--- grid run $run ---"
    "$PY" benchmark.py --repeats 3 --output official.json 2>&1 | grep -vE "^(Forward|Sensitivity|Gradient|Host transfer): [0-9]"
  done
  for run in 1 2 3; do
    echo "--- fast harness (NumPy engine, no JAX) grid run $run ---"
    "$PY" benchmark_fast.py --repeats 3 --output fast.json 2>&1 | grep -E "^(Complete|Python|Read|Build|Forward sim|Sensitivity,|Reverse|PASS)"
  done
  echo "--- fast harness aLIGO ---"
  "$PY" benchmark_fast.py --setup aligo --repeats 3 --output fast-aligo.json 2>&1 | grep -E "^(Complete|Build|Forward sim|Reverse|PASS|FAIL)"
  echo "--- fast routes vs entry-wise route (8 setups) ---"
  "$PY" tools/check_paths.py 2>&1 | grep -v Warning
  echo "--- aligo ---"
  "$PY" benchmark_aligo.py --repeats 3 --output official-aligo.json 2>&1 | grep -vE "^(Forward|Sensitivity|Gradient|Host transfer): [0-9]"
  echo "=== done ==="
} > "$OUT" 2>&1
echo "Results written to $OUT"
