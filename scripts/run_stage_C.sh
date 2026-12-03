#!/usr/bin/env bash
set -euo pipefail

# Stage C (SFT v1 + GGUF Q4_K_M export) Colab launcher with:
# - Pre-flight Stage B SHA-256 verification (0 CU wasted on mismatch!)
# - Auto-GPU selection (H100 -> A100 -> L4) via explicit GCS status JSON (NOT colab exec exit code!)
# - Export-reserving graceful CU watchdog (marks STOP_SENT_MARKER ONLY after confirmed upload)
# - Mandatory GCS GGUF + SHA256SUMS integrity check BEFORE declaring success!
# PREPARED ONLY — DO NOT RUN UNTIL GATE B PASS!

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

COLAB="${COLAB_BIN:-${HOME}/.local/bin/colab}"
RUN_NAME="${CAPRI_RUN_NAME:-capri-sft-v1}"
SESSION_BASE="${CAPRI_COLAB_SESSION:-capri-stage-C-v1}"
GPU_ORDER_STR="${CAPRI_GPU_ORDER:-H100 A100 L4}"
SA_KEY="${CAPRI_SA_KEY:-${HOME}/.config/oe-colab/sa-key.json}"
JOB_DIR="${CAPRI_JOB_DIR:-${HOME}/capri_jobs}"
GCS_ROOT="${CAPRI_GCS_ROOT:-gs://your-gcs-bucket/capri-gemma4-e4b}"
STAGE_B_MANIFEST="${CAPRI_STAGE_B_MANIFEST:-${REPO_ROOT}/manifests/stage_B_manifest.json}"
if [[ ! -f "${STAGE_B_MANIFEST}" && -f "${JOB_DIR}/stage_B_manifest.json" ]]; then
  STAGE_B_MANIFEST="${JOB_DIR}/stage_B_manifest.json"
fi
RESUME_FROM_GCS="${CAPRI_RESUME_FROM_GCS:-}"
RESUME_LOCAL_DIR="${CAPRI_RESUME_LOCAL_DIR:-}"
NO_REDUCE_MAX_STEPS="${CAPRI_NO_REDUCE_MAX_STEPS:-0}"
if [[ -n "${RESUME_FROM_GCS}" ]]; then
  NO_REDUCE_MAX_STEPS="1"
  LOG_PREFIX="${CAPRI_LOG_PREFIX:-stage_C_${RUN_NAME}}"
else
  LOG_PREFIX="${CAPRI_LOG_PREFIX:-stage_C}"
fi
OUT_LOG="${JOB_DIR}/${LOG_PREFIX}.out"
BUDGET_LIMIT_CU="${CAPRI_BUDGET_LIMIT_CU:-24.0}"
PROBE_STEPS="${CAPRI_PROBE_STEPS:-5}"
WALL_TIMEOUT_SEC="${CAPRI_WALL_TIMEOUT_SEC:-25200}"
WATCHDOG_POLL_SEC="${CAPRI_WATCHDOG_POLL_SEC:-90}"
STOP_CONFIRM_RETRIES="${CAPRI_STOP_CONFIRM_RETRIES:-5}"
STOP_CONFIRM_WAIT_SEC="${CAPRI_STOP_CONFIRM_WAIT_SEC:-5}"
STOP_FLAG_REMOTE="/content/STAGE_C_STOP_FOR_EXPORT"

mkdir -p "${JOB_DIR}"

if [[ ! -f "${SA_KEY}" ]]; then
  echo "ERROR: SA key missing at ${SA_KEY}" >&2
  exit 1
fi
if [[ ! -f "${JOB_DIR}/capri_repo_C.tar.gz" ]]; then
  echo "ERROR: Missing ${JOB_DIR}/capri_repo_C.tar.gz" >&2
  exit 1
fi
if [[ ! -f "${JOB_DIR}/stage_c_driver.py" ]]; then
  echo "ERROR: Missing ${JOB_DIR}/stage_c_driver.py" >&2
  exit 1
fi
if [[ ! -f "${STAGE_B_MANIFEST}" ]]; then
  echo "ERROR: Missing Stage B finalization manifest at ${STAGE_B_MANIFEST}. Finalize Stage B first!" >&2
  exit 1
fi
if [[ "${GCS_ROOT}" == *"your-gcs-bucket"* ]]; then
  echo "ERROR: Set CAPRI_GCS_ROOT to your real gs:// bucket prefix before launching Stage C." >&2
  exit 1
fi
if [[ -n "${RESUME_FROM_GCS}" ]]; then
  if pgrep -f "watch_stage_C_epoch1.py" >/dev/null 2>&1; then
    echo "ERROR: watch_stage_C_epoch1.py is still running; stop it before launching resumed Stage C." >&2
    exit 1
  fi
  if [[ "${RESUME_FROM_GCS%/}/" == *"/runs/${RUN_NAME}/"* ]]; then
    echo "ERROR: CAPRI_RUN_NAME (${RUN_NAME}) collides with CAPRI_RESUME_FROM_GCS (${RESUME_FROM_GCS}); choose a new run name (e.g. ${RUN_NAME}-e2)." >&2
    exit 1
  fi
fi

GCS_ROOT="${GCS_ROOT%/}"
TRAIN_GCS_URI="${GCS_ROOT}/data/stage_B/final/train.jsonl"
VAL_GCS_URI="${GCS_ROOT}/data/stage_B/final/val.jsonl"
EXPORT_GCS_URI="${GCS_ROOT}/exports/${RUN_NAME}"

# 0. Pre-flight Stage B SHA-256 verification BEFORE touching Colab (0 CU spent on mismatch!)
echo "=== PRE-FLIGHT STAGE B SHA-256 VERIFICATION (${STAGE_B_MANIFEST}) ==="
python3 - "${STAGE_B_MANIFEST}" "${TRAIN_GCS_URI}" "${VAL_GCS_URI}" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path

manifest_p = Path(sys.argv[1])
train_uri, val_uri = sys.argv[2], sys.argv[3]
manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
thresholds = manifest.get("thresholds")
if not isinstance(thresholds, dict) or thresholds.get("passed") is not True:
    print("ERROR: Stage B manifest does not have thresholds.passed=True; refusing Stage C.", file=sys.stderr)
    sys.exit(1)
files = manifest.get("files") or {}
for fname, uri in (("train.jsonl", train_uri), ("val.jsonl", val_uri)):
    entry = files.get(fname)
    exp_sha = str(entry.get("sha256") or "") if isinstance(entry, dict) else ""
    if len(exp_sha) != 64:
        print(f"ERROR: Missing valid 64-hex sha256 for {fname} in {manifest_p}", file=sys.stderr)
        sys.exit(1)
    proc = subprocess.Popen(["gcloud", "storage", "cat", uri], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    h = hashlib.sha256()
    while True:
        chunk = proc.stdout.read(1024 * 1024)
        if not chunk:
            break
        h.update(chunk)
    rc = proc.wait()
    if rc != 0:
        print(f"ERROR: Failed to read {uri} from GCS (rc={rc})", file=sys.stderr)
        sys.exit(1)
    got_sha = h.hexdigest()
    if got_sha != exp_sha:
        print(
            f"ERROR: SHA-256 mismatch for {fname} ({uri}): manifest={exp_sha}, gcs={got_sha}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"[PREFLIGHT_OK] {fname} sha256={got_sha}")
PY

get_balance() {
  "${COLAB}" usage 2>&1 | awk '/Current balance:/ {print $3; exit}'
}

get_active_assignments() {
  "${COLAB}" usage 2>&1 | awk '/Active assignments:/ {print $3; exit}'
}

export_reserve_for_gpu() {
  local gpu="$1"
  case "${gpu^^}" in
    H100*) echo "2.5" ;;
    A100*) echo "2.5" ;;
    *)     echo "1.0" ;;
  esac
}

min_required_cu_for_gpu() {
  # Minimum CU needed for viable training + export reserve on this GPU tier.
  local gpu="$1"
  case "${gpu^^}" in
    H100*) echo "5.5" ;;
    A100*) echo "5.0" ;;
    *)     echo "2.5" ;;
  esac
}

confirm_session_stopped() {
  local sess="$1"
  local attempt active_n sess_out
  for attempt in $(seq 1 "${STOP_CONFIRM_RETRIES}"); do
    "${COLAB}" stop --session "${sess}" || true
    active_n="$(get_active_assignments || true)"
    sess_out="$("${COLAB}" sessions 2>&1 || true)"
    if [[ "${active_n}" == "0" ]] || echo "${sess_out}" | grep -q "No active sessions"; then
      if [[ -z "${active_n}" || "${active_n}" == "0" ]]; then
        echo "[STOP_CONFIRMED] Session ${sess} stopped (Active assignments: ${active_n:-0}, attempt ${attempt}/${STOP_CONFIRM_RETRIES})." >&2
        return 0
      fi
    fi
    echo "[STOP_RETRY] Session ${sess} still active (Active assignments: ${active_n:-unknown}, attempt ${attempt}/${STOP_CONFIRM_RETRIES}); retrying..." >&2
    sleep "${STOP_CONFIRM_WAIT_SEC}"
  done
  echo "ERROR: Failed to confirm Active assignments: 0 after stopping ${sess} (${STOP_CONFIRM_RETRIES} attempts)!" >&2
  return 1
}

verify_gcs_export_sha256() {
  local export_prefix="$1"
  python3 - "${export_prefix}" <<'PY'
import hashlib, subprocess, sys

export_prefix = sys.argv[1].rstrip("/")
sums_uri = f"{export_prefix}/SHA256SUMS"
res = subprocess.run(["gcloud", "storage", "cat", sums_uri], capture_output=True, text=True)
if res.returncode != 0 or not res.stdout.strip():
    print(f"ERROR: Missing or unreadable {sums_uri} in GCS (rc={res.returncode})", file=sys.stderr)
    sys.exit(1)

entries = []
for raw in res.stdout.splitlines():
    line = raw.strip()
    if not line:
        continue
    parts = line.split(None, 1)
    if len(parts) != 2 or len(parts[0]) != 64:
        print(f"ERROR: Malformed SHA256SUMS entry: {line!r}", file=sys.stderr)
        sys.exit(1)
    entries.append((parts[0], parts[1].strip()))

gguf_entries = [p for _, p in entries if p.endswith(".gguf")]
if not gguf_entries:
    print(f"ERROR: No .gguf file listed in {sums_uri}", file=sys.stderr)
    sys.exit(1)

for exp_sha, rel_path in entries:
    file_uri = f"{export_prefix}/{rel_path}"
    proc = subprocess.Popen(["gcloud", "storage", "cat", file_uri], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    h = hashlib.sha256()
    total_bytes = 0
    while True:
        chunk = proc.stdout.read(1024 * 1024)
        if not chunk:
            break
        total_bytes += len(chunk)
        h.update(chunk)
    rc = proc.wait()
    if rc != 0:
        print(f"ERROR: Missing or unreadable exported artifact in GCS: {file_uri}", file=sys.stderr)
        sys.exit(1)
    got_sha = h.hexdigest()
    if got_sha != exp_sha:
        print(
            f"ERROR: GCS export SHA-256 mismatch for {file_uri}: expected={exp_sha}, got={got_sha}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"[GCS_EXPORT_VERIFIED] {rel_path} ({total_bytes} bytes) sha256={got_sha}")
print(f"[GCS_EXPORT_OK] Verified {len(entries)} files including GGUF {gguf_entries}")
PY
}

read_tier_status() {
  local status_gcs_uri="$1"
  local tier_log="$2"
  python3 - "${status_gcs_uri}" "${tier_log}" <<'PY'
import json, subprocess, sys
from pathlib import Path

status_uri = sys.argv[1]
tier_log = Path(sys.argv[2])

# 1. Prefer authoritative GCS status JSON written by stage_c_driver.py
res = subprocess.run(["gcloud", "storage", "cat", status_uri], capture_output=True, text=True)
if res.returncode == 0 and res.stdout.strip():
    try:
        obj = json.loads(res.stdout)
        st = str(obj.get("status") or "FAILED")
        rc = int(obj.get("exit_code", 1))
        print(f"{st} {rc}")
        sys.exit(0)
    except Exception:
        pass

# 2. Fallback: parse explicit STAGE_C_STATUS=... STAGE_C_EXIT_CODE=... marker from tier log
if tier_log.is_file():
    last_st, last_rc = None, None
    for line in tier_log.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "STAGE_C_STATUS=" in line and "STAGE_C_EXIT_CODE=" in line:
            st, rc = None, None
            for tok in line.strip().split():
                if tok.startswith("STAGE_C_STATUS="):
                    st = tok.split("=", 1)[1].strip()
                elif tok.startswith("STAGE_C_EXIT_CODE="):
                    try:
                        rc = int(tok.split("=", 1)[1].strip())
                    except ValueError:
                        rc = None
            if st is not None and rc is not None:
                last_st, last_rc = st, rc
    if last_st is not None and last_rc is not None:
        print(f"{last_st} {last_rc}")
        sys.exit(0)

# Fail-closed if neither GCS status JSON nor log marker exists (NEVER assume success from colab exec rc=0!)
print("MISSING_STATUS 1")
PY
}

echo "=== PRE-CHECK COLAB SESSIONS & USAGE ==="
"${COLAB}" sessions || true
"${COLAB}" usage || true

ACTIVE_CHECK="$("${COLAB}" sessions 2>&1 || true)"
if ! echo "${ACTIVE_CHECK}" | grep -q "No active sessions"; then
  echo "ERROR: Active Colab session already exists. Aborting (only 1 session allowed)." >&2
  exit 1
fi

TOTAL_START_BALANCE="$(get_balance || true)"
echo "=== TOTAL_START_BALANCE=${TOTAL_START_BALANCE:-unknown} CU (Stage C cap=${BUDGET_LIMIT_CU} CU, GPU order='${GPU_ORDER_STR}') ==="

CURRENT_SESSION=""
WATCHDOG_PID=""
EXEC_PID=""
EXEC_PID_FILE=""

kill_running_exec() {
  local pid="${EXEC_PID}"
  if [[ -z "${pid}" && -n "${EXEC_PID_FILE}" && -f "${EXEC_PID_FILE}" ]]; then
    pid="$(cat "${EXEC_PID_FILE}" 2>/dev/null || true)"
  fi
  if [[ -n "${pid}" ]]; then
    kill -TERM "${pid}" 2>/dev/null || true
    sleep 1
    kill -KILL "${pid}" 2>/dev/null || true
  fi
}

stop_current_session() {
  if [[ -n "${WATCHDOG_PID}" ]]; then
    pkill -P "${WATCHDOG_PID}" 2>/dev/null || true
    kill "${WATCHDOG_PID}" 2>/dev/null || true
    wait "${WATCHDOG_PID}" 2>/dev/null || true
    WATCHDOG_PID=""
  fi
  if [[ -n "${CURRENT_SESSION}" ]]; then
    confirm_session_stopped "${CURRENT_SESSION}" || true
    CURRENT_SESSION=""
  fi
}

cleanup() {
  local rc=$?
  echo "=== CLEANUP (rc=${rc}) ==="
  stop_current_session
  echo "=== POST-CHECK COLAB SESSIONS & USAGE ==="
  "${COLAB}" sessions || true
  "${COLAB}" usage || true
  local end_bal
  end_bal="$(get_balance || true)"
  if [[ -n "${TOTAL_START_BALANCE}" && -n "${end_bal}" ]]; then
    python3 -c "print(f'=== TOTAL_STAGE_C_CU_SPENT={float(\"${TOTAL_START_BALANCE}\") - float(\"${end_bal}\"):.2f} CU (start=${TOTAL_START_BALANCE}, end=${end_bal}) ===')" || true
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

read -r -a GPU_TIERS <<< "${GPU_ORDER_STR}"
NUM_TIERS="${#GPU_TIERS[@]}"
: > "${OUT_LOG}"

RUN_ATTEMPT_ID="$(date -u +%Y%m%dT%H%M%SZ)_$$"
FINAL_RC=1
for idx in "${!GPU_TIERS[@]}"; do
  GPU_TYPE="${GPU_TIERS[$idx]}"
  IS_LAST=0
  if [[ $((idx + 1)) -eq "${NUM_TIERS}" ]]; then
    IS_LAST=1
  fi
  SESSION="${SESSION_BASE}-${GPU_TYPE,,}"
  EXPORT_RESERVE="$(export_reserve_for_gpu "${GPU_TYPE}")"
  MIN_REQUIRED_CU="$(min_required_cu_for_gpu "${GPU_TYPE}")"
  TIER_STATUS_GCS_URI="${GCS_ROOT}/runs/${RUN_NAME}/status_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}_tier$((idx+1)).json"
  TIER_LOG="${JOB_DIR}/${LOG_PREFIX}_${GPU_TYPE,,}_tier$((idx+1)).out"
  HARD_STOP_MARKER="${JOB_DIR}/.hard_stop_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}"
  EXEC_PID_FILE="${JOB_DIR}/.exec_pid_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}"
  rm -f "${HARD_STOP_MARKER}" "${EXEC_PID_FILE}"
  : > "${TIER_LOG}"

  # Hard CU budget check BEFORE EVERY GPU allocation (strict remaining CU, no artificial floor)
  REMAINING_BUDGET="${BUDGET_LIMIT_CU}"
  SPENT_SO_FAR="0.00"
  CUR_BAL="$(get_balance || true)"
  if [[ -n "${TOTAL_START_BALANCE}" ]]; then
    if [[ -z "${CUR_BAL}" ]]; then
      echo "ERROR: Cannot read current Colab CU balance before allocating ${GPU_TYPE}; failing closed." >&2
      FINAL_RC=1
      break
    fi
    BUDGET_CHECK="$(python3 -c "
spent = float('${TOTAL_START_BALANCE}') - float('${CUR_BAL}')
rem = float('${BUDGET_LIMIT_CU}') - spent
min_req = float('${MIN_REQUIRED_CU}')
ok = 'OK' if (rem >= min_req and rem > 0.0) else 'INSUFFICIENT'
print(f'{spent:.2f} {rem:.2f} {ok}')
")"
    SPENT_SO_FAR="$(echo "${BUDGET_CHECK}" | awk '{print $1}')"
    REMAINING_BUDGET="$(echo "${BUDGET_CHECK}" | awk '{print $2}')"
    BUDGET_VERDICT="$(echo "${BUDGET_CHECK}" | awk '{print $3}')"
    if [[ "${BUDGET_VERDICT}" != "OK" ]]; then
      echo "ERROR: Insufficient Stage C CU budget for ${GPU_TYPE}: spent=${SPENT_SO_FAR}/${BUDGET_LIMIT_CU} CU, remaining=${REMAINING_BUDGET} CU < min_required=${MIN_REQUIRED_CU} CU (incl. export reserve ${EXPORT_RESERVE} CU) — NOT allocating GPU!" >&2
      FINAL_RC=1
      continue
    fi
  fi
  echo "=== [TIER $((idx+1))/${NUM_TIERS}] TRYING GPU=${GPU_TYPE} (spent=${SPENT_SO_FAR} CU, remaining_budget=${REMAINING_BUDGET} CU, min_required=${MIN_REQUIRED_CU} CU, export_reserve=${EXPORT_RESERVE} CU, is_last=${IS_LAST}) ==="

  ALLOC_OK=0
  if [[ "${IS_LAST}" -eq 0 ]]; then
    for attempt in 1 2 3; do
      echo "[ALLOC:${GPU_TYPE}] Attempt ${attempt}/3..."
      if COLAB_CLI_ASSIGN_RETRIES=0 "${COLAB}" new --session "${SESSION}" --gpu "${GPU_TYPE}"; then
        CURRENT_SESSION="${SESSION}"
        ALLOC_OK=1
        break
      fi
      sleep 15
    done
  else
    START_TS=$(date +%s)
    MAX_WAIT_SEC=3600
    attempt=0
    while true; do
      attempt=$((attempt + 1))
      elapsed=$(( $(date +%s) - START_TS ))
      if [[ "${elapsed}" -ge "${MAX_WAIT_SEC}" ]]; then
        echo "ERROR: BLOCKED — Failed to allocate fallback ${GPU_TYPE} within 60 minutes (${attempt} attempts)." >&2
        exit 42
      fi
      echo "[ALLOC:${GPU_TYPE}] Fallback attempt ${attempt} (elapsed=${elapsed}s)..."
      if COLAB_CLI_ASSIGN_RETRIES=0 "${COLAB}" new --session "${SESSION}" --gpu "${GPU_TYPE}"; then
        CURRENT_SESSION="${SESSION}"
        ALLOC_OK=1
        break
      fi
      sleep 15
    done
  fi

  if [[ "${ALLOC_OK}" -ne 1 ]]; then
    echo "[ALLOC:${GPU_TYPE}] Unavailable on Colab — trying next GPU tier."
    continue
  fi

  echo "=== UPLOADING STAGE C REPO, MANIFEST, DRIVER & SA KEY TO ${SESSION} ==="
  "${COLAB}" upload --session "${SESSION}" "${JOB_DIR}/capri_repo_C.tar.gz" /content/capri_repo_C.tar.gz
  "${COLAB}" upload --session "${SESSION}" "${STAGE_B_MANIFEST}" /content/stage_B_manifest.json
  "${COLAB}" upload --session "${SESSION}" "${SA_KEY}" /content/sa-key.json
  "${COLAB}" upload --session "${SESSION}" "${JOB_DIR}/stage_c_driver.py" /content/stage_c_driver.py

  # Background CU budget watchdog:
  # Marks STOP_SENT_MARKER ONLY AFTER `colab upload` returns 0!
  STOP_SENT_MARKER="${JOB_DIR}/.stop_sent_${SESSION}"
  rm -f "${STOP_SENT_MARKER}" "${STOP_SENT_MARKER}.tmp"
  if [[ -n "${TOTAL_START_BALANCE}" ]]; then
    (
      while true; do
        sleep "${WATCHDOG_POLL_SEC}"
        bal="$(get_balance || true)"
        if [[ -n "${bal}" ]]; then
          status_line="$(python3 -c "
spent = float('${TOTAL_START_BALANCE}') - float('${bal}')
limit = float('${BUDGET_LIMIT_CU}')
res = float('${EXPORT_RESERVE}')
if spent >= (limit - 0.3):
    flag = 'HARD_STOP'
elif spent >= (limit - res):
    flag = 'GRACEFUL_EXPORT_STOP'
else:
    flag = 'OK'
print(f'{spent:.2f} {flag}')
" 2>/dev/null || echo "0.00 OK")"
          spent_val="${status_line%% *}"
          flag_val="${status_line##* }"
          echo "[CU_WATCHDOG:${GPU_TYPE}] $(date -u +%H:%M:%SZ) start=${TOTAL_START_BALANCE} cur=${bal} spent=${spent_val}/${BUDGET_LIMIT_CU} CU status=${flag_val}"
          if [[ "${flag_val}" == "GRACEFUL_EXPORT_STOP" && ! -f "${STOP_SENT_MARKER}" ]]; then
            echo "[CU_WATCHDOG:${GPU_TYPE}] Reached export reserve threshold (${spent_val} CU) — uploading graceful stop signal..." >&2
            printf "stop_at_spent_cu=%s\n" "${spent_val}" > "${STOP_SENT_MARKER}.tmp"
            if "${COLAB}" upload --session "${SESSION}" "${STOP_SENT_MARKER}.tmp" "${STOP_FLAG_REMOTE}"; then
              mv "${STOP_SENT_MARKER}.tmp" "${STOP_SENT_MARKER}"
              echo "[CU_WATCHDOG:${GPU_TYPE}] Confirmed upload of ${STOP_FLAG_REMOTE}; marked ${STOP_SENT_MARKER}." >&2
            else
              rm -f "${STOP_SENT_MARKER}.tmp"
              echo "[CU_WATCHDOG:${GPU_TYPE}] WARN: Failed to upload ${STOP_FLAG_REMOTE}; will retry on next poll!" >&2
            fi
          elif [[ "${flag_val}" == "HARD_STOP" ]]; then
            echo "[CU_WATCHDOG:${GPU_TYPE}] HARD_STOP ceiling reached (${spent_val} CU) — terminating exec and stopping session ${SESSION} with confirmation!" >&2
            printf "hard_stop_at_spent_cu=%s\n" "${spent_val}" > "${HARD_STOP_MARKER}"
            kill_running_exec
            if confirm_session_stopped "${SESSION}"; then
              printf "stop_confirmed=true\n" >> "${HARD_STOP_MARKER}"
              exit 0
            else
              printf "stop_confirmed=false\n" >> "${HARD_STOP_MARKER}"
              kill_running_exec
              exit 1
            fi
          fi
        fi
      done
    ) &
    WATCHDOG_PID=$!
  fi

  FALLBACK_PY_BOOL="True"
  if [[ "${IS_LAST}" -eq 1 ]]; then
    FALLBACK_PY_BOOL="False"
  fi
  NO_REDUCE_PY_BOOL="False"
  if [[ "${NO_REDUCE_MAX_STEPS}" == "1" || "${NO_REDUCE_MAX_STEPS,,}" == "true" ]]; then
    NO_REDUCE_PY_BOOL="True"
  fi
  COLAB_ENTRY="${JOB_DIR}/${LOG_PREFIX}_colab_entry_${GPU_TYPE,,}.py"
  cat > "${COLAB_ENTRY}" <<EOF
import os, subprocess, sys
env = os.environ.copy()
env["CAPRI_GCS_ROOT"] = ${GCS_ROOT@Q}
cmd = [
    sys.executable,
    "/content/stage_c_driver.py",
    "--gcs-root", ${GCS_ROOT@Q},
    "--run-name", ${RUN_NAME@Q},
    "--stage-b-manifest", "/content/stage_B_manifest.json",
    "--status-gcs-uri", ${TIER_STATUS_GCS_URI@Q},
    "--budget-limit-cu", "${REMAINING_BUDGET}",
    "--export-reserve-cu", "${EXPORT_RESERVE}",
    "--probe-steps", "${PROBE_STEPS}",
    "--stop-file", "${STOP_FLAG_REMOTE}",
]
if ${FALLBACK_PY_BOOL}:
    cmd.append("--has-cheaper-fallback")
if ${RESUME_FROM_GCS@Q}:
    cmd.extend(["--resume-from-gcs", ${RESUME_FROM_GCS@Q}])
if ${RESUME_LOCAL_DIR@Q}:
    cmd.extend(["--resume-local-dir", ${RESUME_LOCAL_DIR@Q}])
if ${NO_REDUCE_PY_BOOL}:
    cmd.append("--no-reduce-max-steps")
rc = subprocess.call(cmd, env=env)
print(f"STAGE_C_DRIVER_EXIT_CODE={rc}", flush=True)
sys.exit(rc)
EOF

  echo "=== EXECUTING STAGE C DRIVER ON ${GPU_TYPE} (timeout ${WALL_TIMEOUT_SEC}s, remaining_budget=${REMAINING_BUDGET} CU) ==="
  "${COLAB}" exec --session "${SESSION}" --timeout "${WALL_TIMEOUT_SEC}" --file "${COLAB_ENTRY}" >> "${TIER_LOG}" 2>&1 &
  EXEC_PID=$!
  echo "${EXEC_PID}" > "${EXEC_PID_FILE}"
  set +e
  wait "${EXEC_PID}"
  EXEC_RC=$?
  set -e
  EXEC_PID=""
  rm -f "${EXEC_PID_FILE}"
  cat "${TIER_LOG}" >> "${OUT_LOG}"

  # Fail-closed if CU HARD_STOP fired (NEVER continue exec or declare success!)
  if [[ -f "${HARD_STOP_MARKER}" ]]; then
    echo "ERROR: Stage C terminated by CU HARD_STOP on ${GPU_TYPE} ($(tr '\n' ' ' < "${HARD_STOP_MARKER}")); marking FAILED." >&2
    stop_current_session
    python3 -c "
import json, subprocess, tempfile, time
p = {'status': 'FAILED', 'exit_code': 1, 'reason': 'cu_hard_stop_watchdog', 'gpu': '${GPU_TYPE}', 'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as tf:
    json.dump(p, tf, indent=2); fn = tf.name
subprocess.run(['gcloud', 'storage', 'cp', fn, '${GCS_ROOT}/runs/${RUN_NAME}/stage_c_status.json'], check=False)
" || true
    FINAL_RC=1
    break
  fi

  # NEVER trust colab exec's return code alone (colab-cli 0.8.0 returns 0 even on SystemExit(43) or exceptions)!
  STATUS_PAIR="$(read_tier_status "${TIER_STATUS_GCS_URI}" "${TIER_LOG}")"
  DRIVER_STATUS="${STATUS_PAIR%% *}"
  DRIVER_RC="${STATUS_PAIR##* }"
  echo "=== STAGE C DRIVER ON ${GPU_TYPE} FINISHED: colab_exec_rc=${EXEC_RC} driver_status=${DRIVER_STATUS} driver_rc=${DRIVER_RC} ==="

  if [[ ( "${DRIVER_STATUS}" == "FALLBACK_CHEAPER_GPU" || "${DRIVER_RC}" == "43" ) && "${IS_LAST}" -eq 0 ]]; then
    echo "[AUTO_GPU] 5-step forecast on ${GPU_TYPE} exceeded ${REMAINING_BUDGET} CU — stopping ${GPU_TYPE} and falling back to next cheaper GPU tier!"
    stop_current_session
    continue
  elif [[ "${DRIVER_STATUS}" == "DONE" && "${DRIVER_RC}" == "0" ]]; then
    stop_current_session
    echo "=== VERIFYING GCS GGUF + SHA256SUMS AT ${EXPORT_GCS_URI} ==="
    if verify_gcs_export_sha256 "${EXPORT_GCS_URI}"; then
      FINAL_RC=0
      echo "=== STAGE C SUCCESSFULLY VERIFIED (DONE + GCS GGUF & SHA256SUMS MATCH) ==="
    else
      FINAL_RC=1
      echo "ERROR: Driver reported DONE but GCS GGUF/SHA256SUMS verification FAILED!" >&2
    fi
    break
  else
    FINAL_RC="${DRIVER_RC}"
    if [[ "${FINAL_RC}" == "0" ]]; then
      FINAL_RC=1
    fi
    echo "ERROR: Stage C failed on ${GPU_TYPE} (driver_status=${DRIVER_STATUS}, driver_rc=${DRIVER_RC}, colab_exec_rc=${EXEC_RC})." >&2
    stop_current_session
    break
  fi
done

tail -n 30 "${OUT_LOG}" || true
exit "${FINAL_RC}"
