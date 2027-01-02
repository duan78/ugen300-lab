#!/usr/bin/env bash
# post_soak_chain.sh - E4/E5/E6/V5-server chains, run after the M4 soak releases the module.
# Sequential (one owner of the module at a time). Logs to ${TMP:-/tmp}/ugen_audit/post_soak.log
# (override the work dir with UGEN_AUDIT_TMP). 8-N06: repo root derived from ${BASH_SOURCE[0]}.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
T="${UGEN_AUDIT_TMP:-${TMP:-/tmp}/ugen_audit}"
mkdir -p "$T"
P=".venv/Scripts/python.exe"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$T/post_soak.log"; }

# 0. wait for the soak process to be gone (it holds the module lock)
log "waiting for the soak to finish"
n=0
# restrict to python.exe: the powershell match process itself contains the pattern
while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'bench_soak_power' }) { exit 0 } else { exit 1 }" 2>/dev/null; do
  n=$((n+1)); [ $n -ge 90 ] && { log "soak still running after 15 min — aborting chain"; exit 1; }
  sleep 10
done
sleep 5

srv_up() { # wait for /health on $1 (-f: a 5xx body is NOT a healthy server)
  for i in $(seq 1 60); do
    if curl -sf -o /dev/null -m 3 "http://127.0.0.1:$1/health"; then return 0; fi
    sleep 2
  done
  return 1
}
kill_srv() { # $1 = pid
  if [ "$(uname)" = "Linux" ] || [ "$(uname)" = "Darwin" ]; then
    pkill -9 -P "$1" >/dev/null 2>&1 || true
    kill -9 "$1" >/dev/null 2>&1 || true
  else
    taskkill /PID "$1" /T /F >/dev/null 2>&1 || true
  fi
  sleep 3
}

# 1. V5: /v1/vision/infer 4K through the real server — arena ON
log "V5: server arena ON (no initial LLM; vision only)"
"$P" -m ugen300.server --host 127.0.0.1 --port 8480 > "$T/v5srv_on.log" 2>&1 &
SRV=$!
srv_up 8480 || { log "server did not come up"; kill_srv $SRV; exit 1; }
"$P" bench/bench_server_ipc.py server --port 8480 --reps 5 2>&1 | tail -4
kill_srv $SRV

# 2. V5: same with the arena disabled (base64 baseline)
log "V5: server arena OFF"
UGEN_IPC_SHM=0 "$P" -m ugen300.server --host 127.0.0.1 --port 8480 > "$T/v5srv_off.log" 2>&1 &
SRV=$!
srv_up 8480 || { log "server(off) did not come up"; kill_srv $SRV; exit 1; }
"$P" bench/bench_server_ipc.py server --port 8480 --reps 5 2>&1 | tail -4
kill_srv $SRV
# combine the on/off runs, then merge micro + server runs into server_ipc.json
"$P" -I -c "
import json
from pathlib import Path
res = Path('bench/results')
on = json.loads((res/'server_ipc_run_on.json').read_text(encoding='utf-8')) if (res/'server_ipc_run_on.json').exists() else {}
off = json.loads((res/'server_ipc_run_off.json').read_text(encoding='utf-8')) if (res/'server_ipc_run_off.json').exists() else {}
out = {'server_on': on, 'server_off': off}
(res/'server_ipc_server_runs.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
print('server runs combined')
"
"$P" bench/bench_server_ipc.py merge 2>&1 | tail -1

# 3. E4: container compile of the custom YOLO (level 1 enforced by compile.sh)
log "E4: restarting container, compiling _downloads/yolov8n_640 --level 1"
docker restart ugen300_dfc >/dev/null 2>&1 && sleep 5
MSYS_NO_PATHCONV=1 bash scripts/wsl_dfc_exec.sh scripts/dfc/compile.sh _downloads/yolov8n_640 --level 1 > "$T/e4_compile.log" 2>&1
tail -5 "$T/e4_compile.log"
if [ -f custom_models/_downloads/yolov8n_640/build/yolov8n.hef ]; then
  log "E4: HEF built, module check"
  "$P" bench/bench_e4_module_check.py 2>&1 | tail -22
else
  log "E4: COMPILE FAILED (see $T/e4_compile.log)"
fi

# 4. E5: level-1 join + module A/B
log "E5: wiping stale level-0 HEFs, container join --level 1"
rm -f custom_models/_downloads/joined_mnv4x2/joined_mnv4x2.hef custom_models/_downloads/joined_mnv4x2/single_a.hef
MSYS_NO_PATHCONV=1 bash scripts/wsl_dfc_exec.sh custom_models/tools/join_two_hars.py --level 1 > "$T/e5_compile.log" 2>&1
tail -4 "$T/e5_compile.log"
if [ -f custom_models/_downloads/joined_mnv4x2/joined_mnv4x2.hef ]; then
  log "E5: module A/B (joined vs 2x single)"
  "$P" bench/bench_multinet.py 2>&1 | tail -14
  cp -f bench/results/multinet_joined_vs_separate.json bench/results/multinet_join_l1.json 2>/dev/null
  cp -f custom_models/_downloads/joined_mnv4x2/join_manifest_l1.json bench/results/ 2>/dev/null
else
  log "E5: COMPILE FAILED (see $T/e5_compile.log)"
fi

# 5. E6: /v1/rerank nDCG through the server (no LLM resident — rerank only)
log "E6: server up (no model), rerank nDCG"
"$P" -m ugen300.server --host 127.0.0.1 --port 8480 > "$T/e6srv.log" 2>&1 &
SRV=$!
srv_up 8480 || { log "server did not come up"; kill_srv $SRV; exit 1; }
"$P" bench/bench_rerank_server.py --port 8480 2>&1 | tail -8
kill_srv $SRV

# 6. E1: kokoro NPU leg (pre CPU -> encoder HEF -> post CPU). The HEF I/O shapes are
#    logged in kokoro_tts.json; reshape mismatches surface here and are fixable after.
log "E1: kokoro npu leg"
"$P" bench/bench_kokoro_tts.py npu 2>&1 | tail -14

log "CHAIN DONE"
