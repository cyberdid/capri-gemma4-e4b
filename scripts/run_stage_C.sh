#!/usr/bin/env bash
set -euo pipefail

# Stage C (SFT v1 + GGUF Q4_K_M export) Colab L4 launcher.
# PREPARED ONLY — DO NOT RUN UNTIL GATE B PASS!
#
# Expected env vars when launching on watchdog VM (in background via nohup):
#   CAPRI_GCS_ROOT="gs://<bucket>/capri-gemma4-e4b"
#   CAPRI_SA_KEY="${HOME}/.config/oe-colab/sa-key.json"
#   CAPRI_JOB_DIR="${HOME}/capri_jobs"
#   CAPRI_COLAB_GPU="L4"          # cheapest configuration <= 14 CU incl. export
#   CAPRI_BUDGET_STOP_CU="13.0"   # watchdog hard stop leaving 1.0 CU safety margin under 14.0 CU cap
#
# Example detached launch (ONLY after GATE B PASS):
#   CAPRI_GCS_ROOT="gs://<bucket>/capri-gemma4-e4b" \
#   nohup bash ~/capri_jobs/run_stage_C.sh > ~/capri_jobs/stage_C_launcher.log 2>&1 < /dev/null &

COLAB="${COLAB_BIN:-${HOME}/.local/bin/colab}"
SESSION="${CAPRI_COLAB_SESSION:-capri-stage-C-v1}"
GPU_TYPE="${CAPRI_COLAB_GPU:-L4}"
SA_KEY="${CAPRI_SA_KEY:-${HOME}/.config/oe-colab/sa-key.json}"
JOB_DIR="${CAPRI_JOB_DIR:-${HOME}/capri_jobs}"
GCS_ROOT="${CAPRI_GCS_ROOT:-gs://your-gcs-bucket/capri-gemma4-e4b}"
OUT_LOG="${JOB_DIR}/stage_C.out"
BUDGET_STOP_CU="${CAPRI_BUDGET_STOP_CU:-13.0}"
WALL_TIMEOUT_SEC="${CAPRI_WALL_TIMEOUT_SEC:-27000}"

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
if [[ "${GCS_ROOT}" == *"your-gcs-bucket"* ]]; then
  echo "ERROR: Set CAPRI_GCS_ROOT to your real gs:// bucket prefix before launching Stage C." >&2
  exit 1
fi

get_balance() {
  "${COLAB}" usage 2>&1 | awk '/Current balance:/ {print $3; exit}'
}

echo "=== PRE-CHECK COLAB SESSIONS & USAGE ==="
"${COLAB}" sessions || true
"${COLAB}" usage || true

ACTIVE_CHECK="$("${COLAB}" sessions 2>&1 || true)"
if ! echo "${ACTIVE_CHECK}" | grep -q "No active sessions"; then
  echo "ERROR: Active Colab session already exists. Aborting (only 1 session allowed)." >&2
  exit 1
fi

START_BALANCE="$(get_balance || true)"
echo "=== START_BALANCE=${START_BALANCE:-unknown} CU (watchdog hard stop at +${BUDGET_STOP_CU} CU <= 14.0 CU cap) ==="

SESSION_CREATED=0
WATCHDOG_PID=""
EXEC_PID=""

cleanup() {
  local rc=$?
  echo "=== CLEANUP (rc=${rc}) ==="
  if [[ -n "${WATCHDOG_PID}" ]]; then
    kill "${WATCHDOG_PID}" 2>/dev/null || true
  fi
  if [[ "${SESSION_CREATED}" -eq 1 ]]; then
    "${COLAB}" stop --session "${SESSION}" || true
  fi
  echo "=== POST-CHECK COLAB SESSIONS & USAGE ==="
  "${COLAB}" sessions || true
  "${COLAB}" usage || true
  local end_bal
  end_bal="$(get_balance || true)"
  if [[ -n "${START_BALANCE}" && -n "${end_bal}" ]]; then
    python3 -c "print(f'=== TOTAL_STAGE_C_CU_SPENT={float(\"${START_BALANCE}\") - float(\"${end_bal}\"):.2f} CU (start=${START_BALANCE}, end=${end_bal}) ===')" || true
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

# NIGHT_PLAN Rule 8: Colab 503 retries with backoff, max 60 min total
START_TS=$(date +%s)
MAX_WAIT_SEC=3600
attempt=0
echo "=== ALLOCATING COLAB ${GPU_TYPE} FOR STAGE C (max 60m wall-clock retry) ==="
while true; do
  attempt=$((attempt + 1))
  now=$(date +%s)
  elapsed=$((now - START_TS))
  if [[ "${elapsed}" -ge "${MAX_WAIT_SEC}" ]]; then
    echo "ERROR: BLOCKED — Failed to allocate Colab ${GPU_TYPE} within 60 minutes (${attempt} attempts)." >&2
    exit 42
  fi
  echo "[ALLOC] Attempt ${attempt} (elapsed=${elapsed}s)..."
  if COLAB_CLI_ASSIGN_RETRIES=0 "${COLAB}" new --session "${SESSION}" --gpu "${GPU_TYPE}"; then
    SESSION_CREATED=1
    echo "[ALLOC] Allocated ${GPU_TYPE} on attempt ${attempt} (elapsed=${elapsed}s)!"
    break
  fi
  sleep 15
done

echo "=== UPLOADING STAGE C REPO & SA KEY ==="
"${COLAB}" upload --session "${SESSION}" "${JOB_DIR}/capri_repo_C.tar.gz" /content/capri_repo_C.tar.gz
"${COLAB}" upload --session "${SESSION}" "${SA_KEY}" /content/sa-key.json

# Background CU budget watchdog (polls colab usage every 120s; stops cleanly before 14.0 CU)
if [[ -n "${START_BALANCE}" ]]; then
  (
    while true; do
      sleep 120
      cur_bal="$(get_balance || true)"
      if [[ -n "${cur_bal}" ]]; then
        over="$(python3 -c "spent = float('${START_BALANCE}') - float('${cur_bal}'); print(f'{spent:.2f} ' + ('STOP' if spent >= float('${BUDGET_STOP_CU}') else 'OK'))" 2>/dev/null || echo "0.00 OK")"
        spent_val="${over%% *}"
        flag_val="${over##* }"
        echo "[CU_WATCHDOG] $(date -u +%H:%M:%SZ) start=${START_BALANCE} cur=${cur_bal} spent=${spent_val} CU status=${flag_val}"
        if [[ "${flag_val}" == "STOP" ]]; then
          echo "[CU_WATCHDOG] BUDGET_HARD_STOP triggered at spent=${spent_val} CU >= ${BUDGET_STOP_CU} CU — stopping session ${SESSION}!" >&2
          "${COLAB}" stop --session "${SESSION}" || true
          if [[ -n "${EXEC_PID}" ]]; then
            kill -TERM "${EXEC_PID}" 2>/dev/null || true
          fi
          exit 0
        fi
      fi
    done
  ) &
  WATCHDOG_PID=$!
fi

# Upload driver and generate thin Colab entrypoint injecting CAPRI_GCS_ROOT
"${COLAB}" upload --session "${SESSION}" "${JOB_DIR}/stage_c_driver.py" /content/stage_c_driver.py

COLAB_ENTRY="${JOB_DIR}/stage_c_colab_entry.py"
cat > "${COLAB_ENTRY}" <<EOF
import os, subprocess, sys
env = os.environ.copy()
env["CAPRI_GCS_ROOT"] = ${GCS_ROOT@Q}
rc = subprocess.call([sys.executable, "/content/stage_c_driver.py", "--gcs-root", ${GCS_ROOT@Q}], env=env)
print(f"STAGE_C_DRIVER_EXIT_CODE={rc}", flush=True)
if rc != 0:
    raise RuntimeError(f"stage_c_driver failed with rc={rc}")
EOF

echo "=== EXECUTING STAGE C DRIVER (timeout ${WALL_TIMEOUT_SEC}s, hard budget <= 14.0 CU) ==="
: > "${OUT_LOG}"
"${COLAB}" exec --session "${SESSION}" --timeout "${WALL_TIMEOUT_SEC}" --file "${COLAB_ENTRY}" >> "${OUT_LOG}" 2>&1 &
EXEC_PID=$!
set +e
wait "${EXEC_PID}"
EXEC_RC=$?
set -e
echo "=== STAGE C DRIVER EXITED rc=${EXEC_RC} ==="
tail -n 30 "${OUT_LOG}" || true
exit "${EXEC_RC}"
