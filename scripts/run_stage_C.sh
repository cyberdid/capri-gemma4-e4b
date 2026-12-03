#!/usr/bin/env bash
set -euo pipefail

# Stage C (SFT v1 + GGUF Q4_K_M export) Colab launcher with auto-GPU selection (H100 -> A100 -> L4),
# 5-step CU/time forecast, and export-reserving graceful CU watchdog (hard cap <= 24.0 CU).
# PREPARED ONLY — DO NOT RUN UNTIL GATE B PASS!
#
# Expected env vars when launching on watchdog VM (in background via nohup):
#   CAPRI_GCS_ROOT="gs://<bucket>/capri-gemma4-e4b"
#   CAPRI_SA_KEY="${HOME}/.config/oe-colab/sa-key.json"
#   CAPRI_JOB_DIR="${HOME}/capri_jobs"
#   CAPRI_GPU_ORDER="H100 A100 L4"   # tries fastest available first; falls back on 503 or >24 CU forecast
#   CAPRI_BUDGET_LIMIT_CU="24.0"     # revised Stage C cap incl. export (NIGHT_PLAN §C)
#
# Example detached launch (ONLY after GATE B PASS):
#   CAPRI_GCS_ROOT="gs://<bucket>/capri-gemma4-e4b" \
#   nohup bash ~/capri_jobs/run_stage_C.sh > ~/capri_jobs/stage_C_launcher.log 2>&1 < /dev/null &

COLAB="${COLAB_BIN:-${HOME}/.local/bin/colab}"
SESSION_BASE="${CAPRI_COLAB_SESSION:-capri-stage-C-v1}"
GPU_ORDER_STR="${CAPRI_GPU_ORDER:-H100 A100 L4}"
SA_KEY="${CAPRI_SA_KEY:-${HOME}/.config/oe-colab/sa-key.json}"
JOB_DIR="${CAPRI_JOB_DIR:-${HOME}/capri_jobs}"
GCS_ROOT="${CAPRI_GCS_ROOT:-gs://your-gcs-bucket/capri-gemma4-e4b}"
OUT_LOG="${JOB_DIR}/stage_C.out"
BUDGET_LIMIT_CU="${CAPRI_BUDGET_LIMIT_CU:-24.0}"
PROBE_STEPS="${CAPRI_PROBE_STEPS:-5}"
WALL_TIMEOUT_SEC="${CAPRI_WALL_TIMEOUT_SEC:-25200}"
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
if [[ "${GCS_ROOT}" == *"your-gcs-bucket"* ]]; then
  echo "ERROR: Set CAPRI_GCS_ROOT to your real gs:// bucket prefix before launching Stage C." >&2
  exit 1
fi

get_balance() {
  "${COLAB}" usage 2>&1 | awk '/Current balance:/ {print $3; exit}'
}

export_reserve_for_gpu() {
  local gpu="$1"
  case "${gpu^^}" in
    H100*) echo "2.5" ;;
    A100*) echo "2.5" ;;
    *)     echo "1.0" ;;
  esac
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

stop_current_session() {
  if [[ -n "${WATCHDOG_PID}" ]]; then
    kill "${WATCHDOG_PID}" 2>/dev/null || true
    WATCHDOG_PID=""
  fi
  if [[ -n "${CURRENT_SESSION}" ]]; then
    "${COLAB}" stop --session "${CURRENT_SESSION}" || true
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

FINAL_RC=1
for idx in "${!GPU_TIERS[@]}"; do
  GPU_TYPE="${GPU_TIERS[$idx]}"
  IS_LAST=0
  if [[ $((idx + 1)) -eq "${NUM_TIERS}" ]]; then
    IS_LAST=1
  fi
  SESSION="${SESSION_BASE}-${GPU_TYPE,,}"
  EXPORT_RESERVE="$(export_reserve_for_gpu "${GPU_TYPE}")"

  # Compute remaining Stage C budget if earlier tier burned probe CU
  REMAINING_BUDGET="${BUDGET_LIMIT_CU}"
  CUR_BAL="$(get_balance || true)"
  if [[ -n "${TOTAL_START_BALANCE}" && -n "${CUR_BAL}" ]]; then
    REMAINING_BUDGET="$(python3 -c "rem = float('${BUDGET_LIMIT_CU}') - max(0.0, float('${TOTAL_START_BALANCE}') - float('${CUR_BAL}')); print(f'{max(1.0, rem):.2f}')")"
  fi
  echo "=== [TIER $((idx+1))/${NUM_TIERS}] TRYING GPU=${GPU_TYPE} (remaining_budget=${REMAINING_BUDGET} CU, export_reserve=${EXPORT_RESERVE} CU, is_last=${IS_LAST}) ==="

  # Quick allocation probe (3 tries x 15s) on premium tiers; full 60m backoff cap on final fallback tier (NIGHT_PLAN Rule 8)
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

  echo "=== UPLOADING STAGE C REPO, DRIVER & SA KEY TO ${SESSION} ==="
  "${COLAB}" upload --session "${SESSION}" "${JOB_DIR}/capri_repo_C.tar.gz" /content/capri_repo_C.tar.gz
  "${COLAB}" upload --session "${SESSION}" "${SA_KEY}" /content/sa-key.json
  "${COLAB}" upload --session "${SESSION}" "${JOB_DIR}/stage_c_driver.py" /content/stage_c_driver.py

  # Background CU budget watchdog:
  # 1) At spent >= (BUDGET_LIMIT_CU - EXPORT_RESERVE): upload STOP_FLAG_REMOTE for graceful best-ckpt stop + GGUF export!
  # 2) At spent >= (BUDGET_LIMIT_CU - 0.3): emergency hard stop to never breach 24.0 CU cap!
  STOP_SENT_MARKER="${JOB_DIR}/.stop_sent_${SESSION}"
  rm -f "${STOP_SENT_MARKER}"
  if [[ -n "${TOTAL_START_BALANCE}" ]]; then
    (
      while true; do
        sleep 90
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
            echo "[CU_WATCHDOG:${GPU_TYPE}] Reached export reserve threshold (${spent_val} CU) — signaling graceful stop for best-checkpoint GGUF export!" >&2
            printf "stop_at_spent_cu=%s\n" "${spent_val}" > "${STOP_SENT_MARKER}"
            "${COLAB}" upload --session "${SESSION}" "${STOP_SENT_MARKER}" "${STOP_FLAG_REMOTE}" || true
          elif [[ "${flag_val}" == "HARD_STOP" ]]; then
            echo "[CU_WATCHDOG:${GPU_TYPE}] HARD_STOP ceiling reached (${spent_val} CU) — stopping session ${SESSION}!" >&2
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

  FALLBACK_PY_BOOL="True"
  if [[ "${IS_LAST}" -eq 1 ]]; then
    FALLBACK_PY_BOOL="False"
  fi
  COLAB_ENTRY="${JOB_DIR}/stage_c_colab_entry_${GPU_TYPE,,}.py"
  cat > "${COLAB_ENTRY}" <<EOF
import os, subprocess, sys
env = os.environ.copy()
env["CAPRI_GCS_ROOT"] = ${GCS_ROOT@Q}
cmd = [
    sys.executable,
    "/content/stage_c_driver.py",
    "--gcs-root", ${GCS_ROOT@Q},
    "--budget-limit-cu", "${REMAINING_BUDGET}",
    "--export-reserve-cu", "${EXPORT_RESERVE}",
    "--probe-steps", "${PROBE_STEPS}",
    "--stop-file", "${STOP_FLAG_REMOTE}",
]
if ${FALLBACK_PY_BOOL}:
    cmd.append("--has-cheaper-fallback")
rc = subprocess.call(cmd, env=env)
print(f"STAGE_C_DRIVER_EXIT_CODE={rc}", flush=True)
sys.exit(rc)
EOF

  echo "=== EXECUTING STAGE C DRIVER ON ${GPU_TYPE} (timeout ${WALL_TIMEOUT_SEC}s, remaining_budget=${REMAINING_BUDGET} CU) ==="
  "${COLAB}" exec --session "${SESSION}" --timeout "${WALL_TIMEOUT_SEC}" --file "${COLAB_ENTRY}" >> "${OUT_LOG}" 2>&1 &
  EXEC_PID=$!
  set +e
  wait "${EXEC_PID}"
  EXEC_RC=$?
  set -e
  EXEC_PID=""
  echo "=== STAGE C DRIVER ON ${GPU_TYPE} EXITED rc=${EXEC_RC} ==="

  if [[ "${EXEC_RC}" -eq 0 ]]; then
    FINAL_RC=0
    stop_current_session
    break
  elif [[ "${EXEC_RC}" -eq 43 && "${IS_LAST}" -eq 0 ]]; then
    echo "[AUTO_GPU] 5-step forecast on ${GPU_TYPE} exceeded ${REMAINING_BUDGET} CU — stopping ${GPU_TYPE} and falling back to next cheaper GPU tier!"
    stop_current_session
    continue
  else
    FINAL_RC="${EXEC_RC}"
    stop_current_session
    break
  fi
done

tail -n 30 "${OUT_LOG}" || true
exit "${FINAL_RC}"
