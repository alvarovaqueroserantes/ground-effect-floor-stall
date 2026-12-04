#!/usr/bin/env bash
# Pin warp-lang in the WSL2 XLB venv (compatibility fix recorded by the M1 CFD smoke test).
#
# XLB 0.3.1 declares warp-lang>=1.10.0 but imports `ScopedTimer` from `warp.utils`. Warp kept that name only through the
# deprecated-API shim in `warp/utils.py`, which exists up to v1.12.1 and is gone in v1.13.0, so pip's default
# resolution (warp-lang 1.17.0) fails at `import xlb`. PyPI only (pypi.org, files.pythonhosted.org); no GPU use.
#
# Usage: pin_warp.sh <work_dir> <warp_version>

set -uo pipefail

WORK="${1:-$HOME/adtfs-xlb}"
VERSION="${2:-1.12.1}"
VENV="$WORK/venv"
LOG="$WORK/logs/pin_warp.log"
mkdir -p "$WORK/logs"

t0=$(date +%s.%N)
STARTED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
PIP_NO_INPUT=1 "$VENV/bin/python" -m pip install --disable-pip-version-check --progress-bar off \
  "warp-lang==$VERSION" > "$LOG" 2>&1
rc=$?
t1=$(date +%s.%N)
"$VENV/bin/python" -m pip freeze > "$WORK/logs/pip_freeze_after_pin.log" 2>&1

"$VENV/bin/python" - "$WORK/pin_warp_result.json" "$STARTED_UTC" "$rc" "$VERSION" \
  "$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }')" <<'PYEOF'
import datetime
import json
import pathlib
import sys

result = {
    "started_utc": sys.argv[2],
    "finished_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    "exit_code": int(sys.argv[3]),
    "warp_lang_requested": sys.argv[4],
    "seconds": float(sys.argv[5]),
    "reason": "xlb 0.3.1 imports ScopedTimer from warp.utils; the deprecated-API shim providing it was removed in "
    "warp-lang 1.13.0",
}
pathlib.Path(sys.argv[1]).write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
PYEOF
exit $rc
