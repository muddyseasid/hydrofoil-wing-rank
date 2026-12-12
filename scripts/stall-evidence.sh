#!/usr/bin/env bash
# Reproduce the test-sea stall containment / rollback reconciliation evidence.
#
# Runs the full standard-library test suite (unless SKIP_TESTS=1) and then the
# 1000-wing stall-audit adjudication, writing the machine-readable report to
# evidence/stall_audit.json. Exit code is non-zero when any adjudicated gate fails.
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

ITEMS="${STALL_AUDIT_ITEMS:-1000}"
OUTPUT="${STALL_AUDIT_OUTPUT:-evidence/stall_audit.json}"

if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
  echo "[stall-evidence] running unit suite ..."
  python3 -m unittest discover -s tests -p "test_*.py"
fi

echo "[stall-evidence] running stall reconciliation audit (items=${ITEMS}) ..."
python3 -m hydrofoil_wing_rank stall-audit \
  --items "$ITEMS" \
  --count "${STALL_AUDIT_COUNT:-36}" \
  --stalls "${STALL_AUDIT_STALLS:-3}" \
  --top-k "${STALL_AUDIT_TOP_K:-5}" \
  --output "$OUTPUT"

python3 - "$OUTPUT" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
audit = payload["audit"]
print(f"[stall-evidence] report: {path}")
print(f"[stall-evidence] all_passed={audit['all_passed']}")
for name, ok in audit["clause_verdicts"].items():
    print(f"  - {name}: {'PASS' if ok else 'FAIL'}")
perf = audit["performance"]
print(
    f"[stall-evidence] 1000-wing pipeline {perf['pipeline_elapsed_ms']} ms "
    f"(gate <= {perf['max_pipeline_ms']} ms), "
    f"peak {perf['peak_memory_kib']} KiB (gate <= {perf['max_peak_memory_kib']} KiB), "
    f"containment_equivalent={perf['containment_equivalent']}"
)
if not audit["all_passed"]:
    raise SystemExit(1)
PY
