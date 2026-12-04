#!/usr/bin/env bash
# Create an isolated Python venv inside WSL2 Ubuntu and install XLB 0.3.1 with JAX CUDA 12 wheels.
#
# Network access goes only to pypi.org and files.pythonhosted.org (docs/data_sources.md allowlist). No root access is
# used: Ubuntu's python3 ships without ensurepip, so the venv is created with --without-pip and pip is bootstrapped from
# its own wheel, verified against the SHA-256 published by the PyPI JSON API.
#
# This step touches no GPU. It writes step timings and exit codes to <work_dir>/setup_result.json.
#
# Usage: setup_xlb_venv.sh <work_dir>

set -uo pipefail

WORK="${1:-$HOME/adtfs-xlb}"
VENV="$WORK/venv"
PY=/usr/bin/python3
LOGS="$WORK/logs"
WHEELS="$WORK/wheels"
STEPS_FILE="$LOGS/setup_steps.tsv"

mkdir -p "$LOGS" "$WHEELS"
: > "$STEPS_FILE"
STARTED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)

run_step() {
  # run_step <name> <command...>: run a command, log its output and record exit code and wall time.
  local name="$1"
  shift
  local t0 t1 rc
  t0=$(date +%s.%N)
  "$@" > "$LOGS/$name.log" 2>&1
  rc=$?
  t1=$(date +%s.%N)
  printf '%s\t%s\t%s\n' "$name" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }')" >> "$STEPS_FILE"
  return $rc
}

fetch_pip_wheel() {
  "$PY" - "$WHEELS" <<'PYEOF'
import hashlib
import json
import pathlib
import sys
import urllib.request

target = pathlib.Path(sys.argv[1])
with urllib.request.urlopen("https://pypi.org/pypi/pip/json", timeout=60) as response:
    meta = json.load(response)
wheel = next(u for u in meta["urls"] if u["filename"].endswith("py3-none-any.whl"))
path = target / wheel["filename"]
with urllib.request.urlopen(wheel["url"], timeout=120) as response:
    payload = response.read()
digest = hashlib.sha256(payload).hexdigest()
if digest != wheel["digests"]["sha256"]:
    raise SystemExit(f"sha256 mismatch for {wheel['filename']}: {digest}")
path.write_bytes(payload)
(target / "pip_wheel.json").write_text(
    json.dumps({"filename": wheel["filename"], "url": wheel["url"], "sha256": digest, "size_bytes": len(payload)}),
    encoding="utf-8",
)
print(path)
PYEOF
}

bootstrap_pip() {
  local wheel
  wheel=$(ls "$WHEELS"/pip-*-py3-none-any.whl | head -n 1)
  "$VENV/bin/python" "$wheel/pip" install --no-index --disable-pip-version-check "$wheel"
}

install_xlb() {
  PIP_NO_INPUT=1 "$VENV/bin/python" -m pip install --disable-pip-version-check --progress-bar off \
    "xlb==0.3.1" "jax[cuda12]"
}

ok=1
if [ ! -x "$VENV/bin/python" ]; then
  run_step venv "$PY" -m venv --without-pip "$VENV" || ok=0
fi
if [ "$ok" = 1 ]; then run_step fetch_pip_wheel fetch_pip_wheel || ok=0; fi
if [ "$ok" = 1 ]; then run_step pip_bootstrap bootstrap_pip || ok=0; fi
if [ "$ok" = 1 ]; then run_step pip_install install_xlb || ok=0; fi
if [ "$ok" = 1 ]; then run_step pip_freeze "$VENV/bin/python" -m pip freeze || ok=0; fi
run_step venv_size du -sb "$VENV" || true

"$PY" - "$STEPS_FILE" "$WORK/setup_result.json" "$STARTED_UTC" "$ok" "$VENV" <<'PYEOF'
import datetime
import json
import pathlib
import platform
import sys

steps = []
for line in pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    name, code, seconds = line.split("\t")
    steps.append({"name": name, "exit_code": int(code), "seconds": float(seconds)})
result = {
    "started_utc": sys.argv[3],
    "finished_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    "succeeded": sys.argv[4] == "1",
    "venv": sys.argv[5],
    "system_python": platform.python_version(),
    "steps": steps,
}
pathlib.Path(sys.argv[2]).write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
PYEOF
