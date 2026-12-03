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
LAUNCHER_MODE="${CAPRI_LAUNCHER_MODE:-stage_c}"
if [[ "${LAUNCHER_MODE}" != "stage_c" && "${LAUNCHER_MODE}" != "autoresearch" ]]; then
  echo "ERROR: Invalid CAPRI_LAUNCHER_MODE='${LAUNCHER_MODE}' (expected stage_c|autoresearch)" >&2
  exit 1
fi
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
AR_DRIVER_LOCAL="${CAPRI_AR_DRIVER:-${JOB_DIR}/colab_queue_driver.py}"
if [[ ! -f "${AR_DRIVER_LOCAL}" && -f "${REPO_ROOT}/ar/colab_queue_driver.py" ]]; then
  AR_DRIVER_LOCAL="${REPO_ROOT}/ar/colab_queue_driver.py"
fi
AR_TRAIN_BUDGET_SEC="${CAPRI_AR_TRAIN_BUDGET_SEC:-900}"
AR_IDLE_TIMEOUT_SEC="${CAPRI_AR_IDLE_TIMEOUT_SEC:-1200}"
AR_POLL_INTERVAL_SEC="${CAPRI_AR_POLL_INTERVAL_SEC:-30}"
AR_TRIAL_RESERVE_CU="${CAPRI_AR_TRIAL_RESERVE_CU:-1.3}"
RESUME_FROM_GCS="${CAPRI_RESUME_FROM_GCS:-}"
RESUME_LOCAL_DIR="${CAPRI_RESUME_LOCAL_DIR:-}"
NO_REDUCE_MAX_STEPS="${CAPRI_NO_REDUCE_MAX_STEPS:-0}"
if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
  LOG_PREFIX="${CAPRI_LOG_PREFIX:-autoresearch_${RUN_NAME}}"
elif [[ -n "${RESUME_FROM_GCS}" ]]; then
  NO_REDUCE_MAX_STEPS="1"
  LOG_PREFIX="${CAPRI_LOG_PREFIX:-stage_C_${RUN_NAME}}"
else
  LOG_PREFIX="${CAPRI_LOG_PREFIX:-stage_C}"
fi
OUT_LOG="${JOB_DIR}/${LOG_PREFIX}.out"
BUDGET_LIMIT_CU="${CAPRI_BUDGET_LIMIT_CU:-24.0}"
HARD_STOP_MARGIN_CU="${CAPRI_HARD_STOP_MARGIN_CU:-0.3}"
if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
  EXPORT_WRAPUP_MIN="${CAPRI_EXPORT_WRAPUP_MIN:-26.0}"
else
  EXPORT_WRAPUP_MIN="${CAPRI_EXPORT_WRAPUP_MIN:-25.0}"
fi
RATE_MIN_ELAPSED_SEC="${CAPRI_RATE_MIN_ELAPSED_SEC:-60}"
PROBE_STEPS="${CAPRI_PROBE_STEPS:-5}"
WALL_TIMEOUT_SEC="${CAPRI_WALL_TIMEOUT_SEC:-25200}"
WATCHDOG_POLL_SEC="${CAPRI_WATCHDOG_POLL_SEC:-90}"
WATCHDOG_MAX_POLL_FAILURES="${CAPRI_WATCHDOG_MAX_POLL_FAILURES:-3}"
STOP_CONFIRM_RETRIES="${CAPRI_STOP_CONFIRM_RETRIES:-5}"
STOP_CONFIRM_WAIT_SEC="${CAPRI_STOP_CONFIRM_WAIT_SEC:-5}"
STOP_FLAG_REMOTE="${CAPRI_STOP_FLAG_REMOTE:-/content/STAGE_C_STOP_FOR_EXPORT}"

mkdir -p "${JOB_DIR}"

if [[ ! -f "${SA_KEY}" ]]; then
  echo "ERROR: SA key missing at ${SA_KEY}" >&2
  exit 1
fi
if [[ ! -f "${JOB_DIR}/capri_repo_C.tar.gz" ]]; then
  echo "ERROR: Missing ${JOB_DIR}/capri_repo_C.tar.gz" >&2
  exit 1
fi
if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
  if [[ ! -f "${AR_DRIVER_LOCAL}" ]]; then
    echo "ERROR: Missing autoresearch queue driver at ${AR_DRIVER_LOCAL}" >&2
    exit 1
  fi
else
  if [[ ! -f "${JOB_DIR}/stage_c_driver.py" ]]; then
    echo "ERROR: Missing ${JOB_DIR}/stage_c_driver.py" >&2
    exit 1
  fi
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
  local out rc
  set +e
  out="$("${COLAB}" usage 2>&1)"
  rc=$?
  set -e
  if [[ "${rc}" -ne 0 ]]; then
    return 1
  fi
  python3 - "${out}" <<'PY'
import math, re, sys
text = sys.argv[1]
m = re.search(r"Current balance:\s*(\S+)", text)
if not m:
    sys.exit(1)
try:
    val = float(m.group(1))
except ValueError:
    sys.exit(1)
if not math.isfinite(val) or val < 0.0:
    sys.exit(1)
print(f"{val:.4f}")
PY
}

get_active_assignments() {
  local out rc
  set +e
  out="$("${COLAB}" usage 2>&1)"
  rc=$?
  set -e
  if [[ "${rc}" -ne 0 ]]; then
    return 1
  fi
  python3 - "${out}" <<'PY'
import re, sys
text = sys.argv[1]
m = re.search(r"Active assignments:\s*(\d+)\b", text)
if not m:
    sys.exit(1)
print(int(m.group(1)))
PY
}

export_reserve_for_gpu() {
  local gpu="$1"
  case "${gpu^^}" in
    H100*) echo "2.5" ;;
    A100*) echo "2.5" ;;
    *)     echo "1.0" ;;
  esac
}

default_cu_rate_for_gpu() {
  local gpu="$1"
  case "${gpu^^}" in
    H100*) echo "13.0" ;;
    A100*) echo "6.0" ;;
    *)     echo "2.8" ;;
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
    if active_n="$(get_active_assignments)" && [[ "${active_n}" == "0" ]]; then
      sess_out="$("${COLAB}" sessions 2>&1 || true)"
      if ! echo "${sess_out}" | grep -Fq "${sess}"; then
        echo "[STOP_CONFIRMED] Session ${sess} stopped (Active assignments: 0, attempt ${attempt}/${STOP_CONFIRM_RETRIES})." >&2
        return 0
      fi
    else
      active_n="unavailable"
    fi
    echo "[STOP_RETRY] Session ${sess} not confirmed stopped (Active assignments: ${active_n}, attempt ${attempt}/${STOP_CONFIRM_RETRIES}); retrying..." >&2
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

if ! TOTAL_START_BALANCE="$(get_balance)"; then
  echo "ERROR: Cannot read valid initial Colab CU balance (empty/invalid/command error); failing closed without allocating GPU." >&2
  exit 1
fi
echo "=== TOTAL_START_BALANCE=${TOTAL_START_BALANCE} CU (Stage C cap=${BUDGET_LIMIT_CU} CU, GPU order='${GPU_ORDER_STR}') ==="

CURRENT_SESSION=""
LAST_GPU_TYPE="unknown"
WATCHDOG_PID=""
EXEC_PID=""
EXEC_PID_FILE=""
STOP_CONFIRM_FAILED=0

publish_failed_status() {
  local reason="$1"
  local gpu="${2:-unknown}"
  local status_dest="${GCS_ROOT}/runs/${RUN_NAME}/stage_c_status.json"
  if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
    status_dest="${GCS_ROOT}/autoresearch/driver_status.json"
  fi
  python3 - "${reason}" "${gpu}" "${status_dest}" <<'PY' || true
import json, subprocess, sys, tempfile, time
reason, gpu, dest = sys.argv[1], sys.argv[2], sys.argv[3]
p = {
    "status": "FAILED",
    "exit_code": 1,
    "reason": reason,
    "gpu": gpu,
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
    json.dump(p, tf, indent=2)
    fn = tf.name
subprocess.run(["gcloud", "storage", "cp", fn, dest], check=False)
PY
}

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
  local gpu="${1:-${LAST_GPU_TYPE:-unknown}}"
  if [[ -n "${WATCHDOG_PID}" ]]; then
    pkill -P "${WATCHDOG_PID}" 2>/dev/null || true
    kill "${WATCHDOG_PID}" 2>/dev/null || true
    wait "${WATCHDOG_PID}" 2>/dev/null || true
    WATCHDOG_PID=""
  fi
  if [[ -n "${CURRENT_SESSION}" ]]; then
    local sess_to_stop="${CURRENT_SESSION}"
    if confirm_session_stopped "${sess_to_stop}"; then
      CURRENT_SESSION=""
      return 0
    else
      STOP_CONFIRM_FAILED=1
      echo "ERROR: Stop confirmation FAILED for ${sess_to_stop}; marking run FAILED!" >&2
      publish_failed_status "stop_confirmation_failed" "${gpu}"
      CURRENT_SESSION=""
      return 1
    fi
  fi
  return 0
}

run_tracked_colab_upload() {
  local sess="$1"
  local local_path="$2"
  local remote_path="$3"
  "${COLAB}" upload --session "${sess}" "${local_path}" "${remote_path}" &
  EXEC_PID=$!
  echo "${EXEC_PID}" > "${EXEC_PID_FILE}"
  local rc=0
  set +e
  wait "${EXEC_PID}"
  rc=$?
  set -e
  EXEC_PID=""
  rm -f "${EXEC_PID_FILE}"
  return "${rc}"
}

cleanup() {
  local rc=$?
  echo "=== CLEANUP (rc=${rc}) ==="
  if ! stop_current_session "${LAST_GPU_TYPE:-unknown}"; then
    rc=1
  fi
  if [[ "${STOP_CONFIRM_FAILED}" -ne 0 && "${rc}" -eq 0 ]]; then
    rc=1
  fi
  echo "=== POST-CHECK COLAB SESSIONS & USAGE ==="
  "${COLAB}" sessions || true
  "${COLAB}" usage || true
  local end_bal=""
  if end_bal="$(get_balance)"; then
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
  LAST_GPU_TYPE="${GPU_TYPE}"
  IS_LAST=0
  if [[ $((idx + 1)) -eq "${NUM_TIERS}" ]]; then
    IS_LAST=1
  fi
  SESSION="${SESSION_BASE}-${GPU_TYPE,,}"
  EXPORT_RESERVE="$(export_reserve_for_gpu "${GPU_TYPE}")"
  DEFAULT_CU_RATE="$(default_cu_rate_for_gpu "${GPU_TYPE}")"
  MIN_REQUIRED_CU="$(min_required_cu_for_gpu "${GPU_TYPE}")"
  if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
    TIER_STATUS_GCS_URI="${GCS_ROOT}/autoresearch/status_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}_tier$((idx+1)).json"
  else
    TIER_STATUS_GCS_URI="${GCS_ROOT}/runs/${RUN_NAME}/status_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}_tier$((idx+1)).json"
  fi
  TIER_LOG="${JOB_DIR}/${LOG_PREFIX}_${GPU_TYPE,,}_tier$((idx+1)).out"
  HARD_STOP_MARKER="${JOB_DIR}/.hard_stop_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}"
  EXEC_PID_FILE="${JOB_DIR}/.exec_pid_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}"
  rm -f "${HARD_STOP_MARKER}" "${EXEC_PID_FILE}"
  : > "${TIER_LOG}"

  # Hard CU budget check BEFORE EVERY GPU allocation (fail-closed on missing/invalid balance)
  if ! CUR_BAL="$(get_balance)"; then
    echo "ERROR: Cannot read valid current Colab CU balance before allocating ${GPU_TYPE}; failing closed." >&2
    FINAL_RC=1
    break
  fi
  BUDGET_CHECK="$(python3 - "${TOTAL_START_BALANCE}" "${CUR_BAL}" "${BUDGET_LIMIT_CU}" "${MIN_REQUIRED_CU}" <<'PY'
import math, sys
start, cur, lim, min_req = (float(x) for x in sys.argv[1:5])
if not all(math.isfinite(x) for x in (start, cur, lim, min_req)):
    sys.exit(1)
spent = start - cur
rem = lim - spent
ok = "OK" if (rem >= min_req and rem > 0.0) else "INSUFFICIENT"
print(f"{spent:.2f} {rem:.2f} {ok}")
PY
)"
  SPENT_SO_FAR="$(echo "${BUDGET_CHECK}" | awk '{print $1}')"
  REMAINING_BUDGET="$(echo "${BUDGET_CHECK}" | awk '{print $2}')"
  BUDGET_VERDICT="$(echo "${BUDGET_CHECK}" | awk '{print $3}')"
  if [[ "${BUDGET_VERDICT}" != "OK" ]]; then
    echo "ERROR: Insufficient Stage C CU budget for ${GPU_TYPE}: spent=${SPENT_SO_FAR}/${BUDGET_LIMIT_CU} CU, remaining=${REMAINING_BUDGET} CU < min_required=${MIN_REQUIRED_CU} CU (incl. export reserve ${EXPORT_RESERVE} CU) — NOT allocating GPU!" >&2
    FINAL_RC=1
    continue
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

  # Start background CU budget watchdog IMMEDIATELY after GPU allocation (BEFORE uploads!):
  # - Poll errors are NEVER treated as OK; consecutive failures trigger fail-closed HARD_STOP.
  # - Graceful-to-hard stop reserve scales dynamically with the measured CU burn rate.
  # - Marks STOP_SENT_MARKER ONLY AFTER `colab upload` returns 0.
  SESSION_START_BALANCE="${CUR_BAL}"
  SESSION_ALLOC_TS="$(date +%s)"
  STOP_SENT_MARKER="${JOB_DIR}/.stop_sent_${SESSION}"
  rm -f "${STOP_SENT_MARKER}" "${STOP_SENT_MARKER}.tmp"
  (
    poll_fail_count=0
    while true; do
      sleep "${WATCHDOG_POLL_SEC}"
      if ! bal="$(get_balance)"; then
        poll_fail_count=$((poll_fail_count + 1))
        echo "[CU_WATCHDOG:${GPU_TYPE}] $(date -u +%H:%M:%SZ) start=${TOTAL_START_BALANCE} cur=ERROR status=POLL_ERROR consecutive_failures=${poll_fail_count}/${WATCHDOG_MAX_POLL_FAILURES}" >&2
        if [[ "${poll_fail_count}" -ge "${WATCHDOG_MAX_POLL_FAILURES}" ]]; then
          echo "[CU_WATCHDOG:${GPU_TYPE}] Balance poll errors reached ${poll_fail_count}/${WATCHDOG_MAX_POLL_FAILURES} — failing closed with HARD_STOP!" >&2
          printf "hard_stop_reason=balance_poll_error\nconsecutive_failures=%s\n" "${poll_fail_count}" > "${HARD_STOP_MARKER}"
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
        continue
      fi

      if [[ -n "${CAPRI_RATE_ELAPSED_SIM_SEC:-}" ]]; then
        elapsed_for_rate="${CAPRI_RATE_ELAPSED_SIM_SEC}"
      else
        elapsed_for_rate=$(( $(date +%s) - SESSION_ALLOC_TS ))
      fi

      set +e
      status_line="$(python3 - \
        "${TOTAL_START_BALANCE}" \
        "${SESSION_START_BALANCE}" \
        "${bal}" \
        "${BUDGET_LIMIT_CU}" \
        "${EXPORT_RESERVE}" \
        "${HARD_STOP_MARGIN_CU}" \
        "${EXPORT_WRAPUP_MIN}" \
        "${DEFAULT_CU_RATE}" \
        "${elapsed_for_rate}" \
        "${RATE_MIN_ELAPSED_SEC}" <<'PY'
import math, sys
(
    total_start,
    sess_start,
    cur_bal,
    limit,
    base_res,
    hard_margin,
    wrapup_min,
    default_rate,
    elapsed_sec,
    min_elapsed,
) = (float(x) for x in sys.argv[1:11])
if not all(
    math.isfinite(v)
    for v in (
        total_start,
        sess_start,
        cur_bal,
        limit,
        base_res,
        hard_margin,
        wrapup_min,
        default_rate,
        elapsed_sec,
        min_elapsed,
    )
) or cur_bal < 0.0:
    sys.exit(1)

spent = total_start - cur_bal
sess_spent = max(0.0, sess_start - cur_bal)
if elapsed_sec >= min_elapsed and sess_spent > 0.0:
    measured_rate = sess_spent / (elapsed_sec / 3600.0)
    effective_rate = max(default_rate, measured_rate)
else:
    effective_rate = default_rate

required_gap = effective_rate * (wrapup_min / 60.0)
effective_reserve = max(base_res, hard_margin + required_gap)

if spent >= (limit - hard_margin):
    flag = "HARD_STOP"
elif spent >= (limit - effective_reserve):
    flag = "GRACEFUL_EXPORT_STOP"
else:
    flag = "OK"
print(f"{spent:.2f} {effective_rate:.2f} {effective_reserve:.2f} {required_gap:.2f} {flag}")
PY
)"
      calc_rc=$?
      set -e
      if [[ "${calc_rc}" -ne 0 || -z "${status_line}" ]]; then
        poll_fail_count=$((poll_fail_count + 1))
        echo "[CU_WATCHDOG:${GPU_TYPE}] $(date -u +%H:%M:%SZ) start=${TOTAL_START_BALANCE} cur=${bal} status=POLL_ERROR consecutive_failures=${poll_fail_count}/${WATCHDOG_MAX_POLL_FAILURES}" >&2
        if [[ "${poll_fail_count}" -ge "${WATCHDOG_MAX_POLL_FAILURES}" ]]; then
          printf "hard_stop_reason=balance_calc_error\nconsecutive_failures=%s\n" "${poll_fail_count}" > "${HARD_STOP_MARKER}"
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
        continue
      fi

      poll_fail_count=0
      read -r spent_val rate_val res_val gap_val flag_val <<< "${status_line}"
      echo "[CU_WATCHDOG:${GPU_TYPE}] $(date -u +%H:%M:%SZ) start=${TOTAL_START_BALANCE} cur=${bal} spent=${spent_val}/${BUDGET_LIMIT_CU} CU rate=${rate_val}CU/hr reserve=${res_val}CU gap=${gap_val}CU status=${flag_val}"
      if [[ "${flag_val}" == "GRACEFUL_EXPORT_STOP" && ! -f "${STOP_SENT_MARKER}" ]]; then
        echo "[CU_WATCHDOG:${GPU_TYPE}] Reached dynamic export reserve threshold (${spent_val}/${BUDGET_LIMIT_CU} CU, rate=${rate_val} CU/hr, reserve=${res_val} CU) — uploading graceful stop signal..." >&2
        printf "stop_at_spent_cu=%s\nrate_cu_per_hr=%s\neffective_reserve_cu=%s\n" "${spent_val}" "${rate_val}" "${res_val}" > "${STOP_SENT_MARKER}.tmp"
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
    done
  ) &
  WATCHDOG_PID=$!

  echo "=== UPLOADING ${LAUNCHER_MODE^^} REPO, MANIFEST, DRIVER & SA KEY TO ${SESSION} ==="
  DRIVER_UPLOAD_PAIR="${JOB_DIR}/stage_c_driver.py::/content/stage_c_driver.py"
  if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
    DRIVER_UPLOAD_PAIR="${AR_DRIVER_LOCAL}::/content/colab_queue_driver.py"
  fi
  UPLOAD_FAILED=0
  for pair in \
    "${JOB_DIR}/capri_repo_C.tar.gz::/content/capri_repo_C.tar.gz" \
    "${STAGE_B_MANIFEST}::/content/stage_B_manifest.json" \
    "${SA_KEY}::/content/sa-key.json" \
    "${DRIVER_UPLOAD_PAIR}"
  do
    if [[ -f "${HARD_STOP_MARKER}" ]]; then
      UPLOAD_FAILED=1
      break
    fi
    src_f="${pair%%::*}"
    dst_f="${pair##*::}"
    if ! run_tracked_colab_upload "${SESSION}" "${src_f}" "${dst_f}"; then
      UPLOAD_FAILED=1
      break
    fi
  done

  if [[ -f "${HARD_STOP_MARKER}" ]]; then
    echo "ERROR: Stage C terminated by CU HARD_STOP during upload on ${GPU_TYPE} ($(tr '\n' ' ' < "${HARD_STOP_MARKER}")); marking FAILED." >&2
    stop_current_session "${GPU_TYPE}" || true
    publish_failed_status "cu_hard_stop_watchdog" "${GPU_TYPE}"
    FINAL_RC=1
    break
  fi
  if [[ "${UPLOAD_FAILED}" -ne 0 ]]; then
    echo "ERROR: Upload to Colab session ${SESSION} failed on ${GPU_TYPE}; stopping session." >&2
    stop_current_session "${GPU_TYPE}" || true
    publish_failed_status "colab_upload_failed" "${GPU_TYPE}"
    FINAL_RC=1
    break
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
  if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
    cat > "${COLAB_ENTRY}" <<EOF
import os, subprocess, sys
env = os.environ.copy()
env["CAPRI_GCS_ROOT"] = ${GCS_ROOT@Q}
cmd = [
    sys.executable,
    "/content/colab_queue_driver.py",
    "--gcs-root", ${GCS_ROOT@Q},
    "--stage-b-manifest", "/content/stage_B_manifest.json",
    "--status-gcs-uri", ${TIER_STATUS_GCS_URI@Q},
    "--budget-limit-cu", "${REMAINING_BUDGET}",
    "--trial-reserve-cu", "${AR_TRIAL_RESERVE_CU}",
    "--train-budget-sec", "${AR_TRAIN_BUDGET_SEC}",
    "--idle-timeout-sec", "${AR_IDLE_TIMEOUT_SEC}",
    "--poll-interval-sec", "${AR_POLL_INTERVAL_SEC}",
    "--stop-file", "${STOP_FLAG_REMOTE}",
]
rc = subprocess.call(cmd, env=env)
print(f"AR_QUEUE_DRIVER_EXIT_CODE={rc}", flush=True)
sys.exit(rc)
EOF
  else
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
  fi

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
    stop_current_session "${GPU_TYPE}" || true
    publish_failed_status "cu_hard_stop_watchdog" "${GPU_TYPE}"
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
    if ! stop_current_session "${GPU_TYPE}"; then
      FINAL_RC=1
      echo "ERROR: Refusing fallback to next GPU tier because previous session stop confirmation FAILED!" >&2
      break
    fi
    continue
  elif [[ "${DRIVER_STATUS}" == "DONE" && "${DRIVER_RC}" == "0" ]]; then
    if ! stop_current_session "${GPU_TYPE}"; then
      FINAL_RC=1
      echo "ERROR: Driver reported DONE, but failed to confirm Active assignments: 0 — failing closed!" >&2
      break
    fi
    if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
      echo "=== VERIFYING GCS AUTORESEARCH STATUS AT ${GCS_ROOT}/autoresearch/driver_status.json ==="
      if gcloud storage cat "${GCS_ROOT}/autoresearch/driver_status.json" >/dev/null 2>&1; then
        FINAL_RC=0
        echo "=== AUTORESEARCH QUEUE SESSION COMPLETED CLEANLY (DONE + Active assignments: 0) ==="
      else
        FINAL_RC=1
        echo "ERROR: Autoresearch driver reported DONE, but driver_status.json missing in GCS!" >&2
      fi
    else
      echo "=== VERIFYING GCS GGUF + SHA256SUMS AT ${EXPORT_GCS_URI} ==="
      if verify_gcs_export_sha256 "${EXPORT_GCS_URI}"; then
        FINAL_RC=0
        echo "=== STAGE C SUCCESSFULLY VERIFIED (DONE + GCS GGUF & SHA256SUMS MATCH) ==="
      else
        FINAL_RC=1
        echo "ERROR: Driver reported DONE but GCS GGUF/SHA256SUMS verification FAILED!" >&2
      fi
    fi
    break
  else
    FINAL_RC="${DRIVER_RC}"
    if [[ "${FINAL_RC}" == "0" ]]; then
      FINAL_RC=1
    fi
    echo "ERROR: Stage C failed on ${GPU_TYPE} (driver_status=${DRIVER_STATUS}, driver_rc=${DRIVER_RC}, colab_exec_rc=${EXEC_RC})." >&2
    stop_current_session "${GPU_TYPE}" || true
    break
  fi
done

tail -n 30 "${OUT_LOG}" || true
exit "${FINAL_RC}"
