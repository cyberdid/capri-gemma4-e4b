#!/usr/bin/env bash
set -euo pipefail

# Stage C (SFT v1 + GGUF Q4_K_M export) & Autoresearch (v2) fail-closed Colab launcher:
# - Pre-flight Stage B SHA-256 verification (0 CU wasted on mismatch!)
# - Autoresearch mode: strictly L4-only (no fallback), code bundle SHA-256 provenance check
#   BEFORE allocation, hard <= 20 CU target (graceful <= 17.0 CU, hard <= 18.5 CU), bounded
#   timeouts on every RPC, orphan `[?]` assignment detection after uncertain `colab new`
#   (writes GCS FAILED `orphan_assignment_unstoppable`, leaves detached 5-min monitor watchdog,
#   exits non-zero), watchdog kept alive on failed stop confirmation (killed ONLY after
#   confirmed `Active assignments: 0`), 3.0 CU/hr accounting from allocation timestamp,
#   3000s (50-min) trial deadline, and current-round `round_summary.json` verification for DONE.
# PREPARED ONLY — DO NOT RUN UNTIL GATE GO!

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${CAPRI_REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

COLAB="${COLAB_BIN:-${HOME}/.local/bin/colab}"
LAUNCHER_MODE="${CAPRI_LAUNCHER_MODE:-stage_c}"
if [[ "${LAUNCHER_MODE}" != "stage_c" && "${LAUNCHER_MODE}" != "autoresearch" ]]; then
  echo "ERROR: Invalid CAPRI_LAUNCHER_MODE='${LAUNCHER_MODE}' (expected stage_c|autoresearch)" >&2
  exit 1
fi
SFT_CONFIG_EXPLICIT="${CAPRI_CONFIG:-}"
SFT_CONFIG_REL="${CAPRI_CONFIG:-configs/sft_v1.json}"
SA_KEY="${CAPRI_SA_KEY:-${HOME}/.config/oe-colab/sa-key.json}"
JOB_DIR="${CAPRI_JOB_DIR:-${HOME}/capri_jobs}"
GCS_ROOT="${CAPRI_GCS_ROOT:-gs://your-gcs-bucket/capri-gemma4-e4b}"
RUN_ATTEMPT_ID="$(date -u +%Y%m%dT%H%M%SZ)_$$"

# Capture ONE immutable git commit up front in stage_c mode so config, manifest,
# driver, and repo tarball are all resolved from the exact same revision.
STAGED_GIT_COMMIT=""
ATTEMPT_STAGE_DIR=""
STAGE_C_TAR_LOCAL=""
STAGE_C_DRIVER_LOCAL=""
if [[ "${LAUNCHER_MODE}" == "stage_c" ]]; then
  if ! git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "ERROR: REPO_ROOT (${REPO_ROOT}) is not a git repository; refusing Stage C launch." >&2
    exit 1
  fi
  STAGED_GIT_COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
  if [[ ! "${STAGED_GIT_COMMIT}" =~ ^[0-9a-fA-F]{40}$ ]]; then
    echo "ERROR: Failed to resolve 40-hex git commit from ${REPO_ROOT}: ${STAGED_GIT_COMMIT}" >&2
    exit 1
  fi
fi

# Single-source config resolution BEFORE preflight (for stage_c mode):
# Reads strictly from the captured STAGED_GIT_COMMIT (never caller CWD or stale tarballs).
# Explicit CAPRI_* env overrides win; otherwise JSON config supplies run_name, data_subdir,
# stage_b_manifest, export_subdir, gpu_order, budget_limit_cu, export_reserve_cu, allow_resume,
# and measured throughput sizing. Fails closed if CAPRI_CONFIG is set but missing/invalid.
CFG_RUN_NAME=""
CFG_DATA_SUBDIR=""
CFG_STAGE_B_MANIFEST=""
CFG_STAGE_B_MANIFEST_REL=""
CFG_EXPORT_SUBDIR=""
CFG_GPU_ORDER=""
CFG_BUDGET_LIMIT_CU=""
CFG_EXPORT_RESERVE_CU=""
CFG_PROBE_STEPS=""
CFG_ALLOW_RESUME="1"
CFG_EPOCHS="2.0"
CFG_BATCH_EFF="16"
CFG_MEASURED_L4_SPS="0"
CFG_MEASURED_EXPORT_SEC="0"
CFG_WALL_MARGIN_SEC="3600"

if [[ "${LAUNCHER_MODE}" == "stage_c" && -n "${SFT_CONFIG_EXPLICIT}" ]]; then
  CFG_JSON_EXPORTS="$(python3 - "${SFT_CONFIG_REL}" "${REPO_ROOT}" "${STAGED_GIT_COMMIT}" "${SFT_CONFIG_EXPLICIT}" <<'PY'
import json, shlex, subprocess, sys
from pathlib import Path

cfg_rel, repo_root_s, git_commit, explicit = sys.argv[1:5]
repo_root = Path(repo_root_s).resolve()

p_in = Path(cfg_rel)
if p_in.is_absolute():
    try:
        norm_rel = p_in.resolve().relative_to(repo_root).as_posix()
    except ValueError:
        print(
            f"ERROR: CAPRI_CONFIG={cfg_rel!r} is outside REPO_ROOT ({repo_root}) and cannot be resolved from git commit {git_commit}",
            file=sys.stderr,
        )
        sys.exit(1)
else:
    norm_rel = cfg_rel.lstrip("./")

res = subprocess.run(
    ["git", "-C", str(repo_root), "show", f"{git_commit}:{norm_rel}"],
    capture_output=True,
    text=True,
)
if res.returncode != 0 or not res.stdout.strip():
    print(
        f"ERROR: CAPRI_CONFIG={norm_rel!r} not found in git commit {git_commit} ({repo_root}): {res.stderr.strip()}",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    data = json.loads(res.stdout)
except Exception as exc:
    print(f"ERROR: Failed to parse JSON config {norm_rel!r} from commit {git_commit}: {exc}", file=sys.stderr)
    sys.exit(1)
if not isinstance(data, dict):
    print(f"ERROR: Config {norm_rel!r} must decode to a JSON object", file=sys.stderr)
    sys.exit(1)

def emit(var: str, val: str) -> None:
    print(f"{var}={shlex.quote(val)}")

emit("SFT_CONFIG_REL", norm_rel)
if isinstance(data.get("run_name"), str) and data["run_name"].strip():
    emit("CFG_RUN_NAME", data["run_name"].strip())
if isinstance(data.get("data_subdir"), str) and data["data_subdir"].strip():
    emit("CFG_DATA_SUBDIR", data["data_subdir"].strip().strip("/"))
if isinstance(data.get("stage_b_manifest"), str) and data["stage_b_manifest"].strip():
    m_rel = data["stage_b_manifest"].strip().lstrip("./")
    emit("CFG_STAGE_B_MANIFEST_REL", m_rel)
    m_path = Path(m_rel) if Path(m_rel).is_absolute() else (repo_root / m_rel)
    emit("CFG_STAGE_B_MANIFEST", str(m_path))
if isinstance(data.get("export_subdir"), str) and data["export_subdir"].strip():
    emit("CFG_EXPORT_SUBDIR", data["export_subdir"].strip().strip("/"))
if isinstance(data.get("gpu_order"), list) and data["gpu_order"]:
    emit("CFG_GPU_ORDER", " ".join(str(g).strip() for g in data["gpu_order"] if str(g).strip()))
if data.get("budget_limit_cu") is not None:
    emit("CFG_BUDGET_LIMIT_CU", str(float(data["budget_limit_cu"])))
if data.get("export_reserve_cu") is not None:
    emit("CFG_EXPORT_RESERVE_CU", str(float(data["export_reserve_cu"])))
if data.get("probe_steps") is not None:
    emit("CFG_PROBE_STEPS", str(int(data["probe_steps"])))
if data.get("allow_resume") is False:
    emit("CFG_ALLOW_RESUME", "0")
if data.get("epochs") is not None:
    emit("CFG_EPOCHS", str(float(data["epochs"])))
bs = int(data.get("batch_size", 1) or 1)
ga = int(data.get("grad_accum", 16) or 16)
emit("CFG_BATCH_EFF", str(max(1, bs * ga)))
if data.get("measured_l4_sec_per_step") is not None:
    emit("CFG_MEASURED_L4_SPS", str(float(data["measured_l4_sec_per_step"])))
if data.get("measured_export_sec") is not None:
    emit("CFG_MEASURED_EXPORT_SEC", str(float(data["measured_export_sec"])))
if data.get("wall_timeout_margin_sec") is not None:
    emit("CFG_WALL_MARGIN_SEC", str(float(data["wall_timeout_margin_sec"])))
PY
)"
  eval "${CFG_JSON_EXPORTS}"
fi

RUN_NAME="${CAPRI_RUN_NAME:-${CFG_RUN_NAME:-capri-sft-v1}}"
DATA_SUBDIR="${CAPRI_DATA_SUBDIR:-${CFG_DATA_SUBDIR:-data/stage_B/final}}"
EXPORT_SUBDIR="${CAPRI_EXPORT_SUBDIR:-${CFG_EXPORT_SUBDIR:-exports/${RUN_NAME}}}"
SESSION_BASE="${CAPRI_COLAB_SESSION:-capri-stage-C-${RUN_NAME#capri-sft-}}"
if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
  GPU_ORDER_STR="${CAPRI_GPU_ORDER:-H100 A100 L4}"
else
  GPU_ORDER_STR="${CAPRI_GPU_ORDER:-${CFG_GPU_ORDER:-H100 A100 L4}}"
fi
STAGE_B_MANIFEST_EXPLICIT="${CAPRI_STAGE_B_MANIFEST:-}"
STAGE_B_MANIFEST_REL="${CFG_STAGE_B_MANIFEST_REL:-manifests/stage_B_manifest.json}"
STAGE_B_MANIFEST="${STAGE_B_MANIFEST_EXPLICIT:-${CFG_STAGE_B_MANIFEST:-${REPO_ROOT}/manifests/stage_B_manifest.json}}"
if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
  if [[ ! -f "${STAGE_B_MANIFEST}" && -f "${JOB_DIR}/$(basename "${STAGE_B_MANIFEST}")" ]]; then
    STAGE_B_MANIFEST="${JOB_DIR}/$(basename "${STAGE_B_MANIFEST}")"
  elif [[ ! -f "${STAGE_B_MANIFEST}" && -z "${CFG_STAGE_B_MANIFEST}" && -f "${JOB_DIR}/stage_B_manifest.json" ]]; then
    STAGE_B_MANIFEST="${JOB_DIR}/stage_B_manifest.json"
  fi
fi
AR_DRIVER_LOCAL="${CAPRI_AR_DRIVER:-${JOB_DIR}/colab_queue_driver.py}"
if [[ ! -f "${AR_DRIVER_LOCAL}" && -f "${REPO_ROOT}/ar/colab_queue_driver.py" ]]; then
  AR_DRIVER_LOCAL="${REPO_ROOT}/ar/colab_queue_driver.py"
fi
CODE_BUNDLE_MANIFEST="${CAPRI_CODE_BUNDLE_MANIFEST:-}"
if [[ -z "${CODE_BUNDLE_MANIFEST}" && -f "${JOB_DIR}/code_bundle_manifest.json" ]]; then
  CODE_BUNDLE_MANIFEST="${JOB_DIR}/code_bundle_manifest.json"
fi

AR_ROUND_ID="${CAPRI_AR_ROUND_ID:-round0}"
AR_EXPECTED_RECIPE_IDS="${CAPRI_AR_EXPECTED_RECIPE_IDS:-r0_00_baseline_v1_e2,r0_01_lr_25e5,r0_02_lora_r32_alpha64,r0_03_target_attn_mlp,r0_04_subtype_weights_hard_gates,r0_05_baseline_replica}"
AR_BASELINE_RECIPE_ID="${CAPRI_AR_BASELINE_RECIPE_ID:-r0_00_baseline_v1_e2}"
AR_BASELINE_REPLICA_RECIPE_ID="${CAPRI_AR_BASELINE_REPLICA_RECIPE_ID:-r0_05_baseline_replica}"
AR_NOISE_REPLICA_PAIRS="${CAPRI_AR_NOISE_REPLICA_PAIRS:-}"
AR_SPLITS_MANIFEST="${CAPRI_AR_SPLITS_MANIFEST:-}"
AR_FIXED_STEPS="${CAPRI_AR_FIXED_STEPS:-16}"
AR_TRIAL_DEADLINE_SEC="${CAPRI_AR_TRIAL_DEADLINE_SEC:-4200}"
AR_IDLE_TIMEOUT_SEC="${CAPRI_AR_IDLE_TIMEOUT_SEC:-600}"
AR_POLL_INTERVAL_SEC="${CAPRI_AR_POLL_INTERVAL_SEC:-30}"
AR_EST_TRIAL_CU_OVERRIDE="${CAPRI_AR_EST_TRIAL_CU:-}"
AR_EST_TRIAL_CU="${CAPRI_AR_EST_TRIAL_CU:-2.5}"
AR_STOP_RESERVE_CU="${CAPRI_AR_STOP_RESERVE_CU:-0.5}"
AR_PRIVATE_GCS_PREFIX="${CAPRI_AR_PRIVATE_GCS_PREFIX:-}"

RESUME_FROM_GCS="${CAPRI_RESUME_FROM_GCS:-}"
RESUME_LOCAL_DIR="${CAPRI_RESUME_LOCAL_DIR:-}"
NO_REDUCE_MAX_STEPS="${CAPRI_NO_REDUCE_MAX_STEPS:-0}"
if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
  LOG_PREFIX="${CAPRI_LOG_PREFIX:-autoresearch_${RUN_NAME}}"
  BUDGET_LIMIT_CU="${CAPRI_BUDGET_LIMIT_CU:-110.0}"
  if [[ -n "${CAPRI_GRACEFUL_STOP_CU:-}" ]]; then
    GRACEFUL_STOP_CU="${CAPRI_GRACEFUL_STOP_CU}"
  elif python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) <= 20.0 else 1)" "${BUDGET_LIMIT_CU}" 2>/dev/null; then
    GRACEFUL_STOP_CU="17.0"
  else
    GRACEFUL_STOP_CU="100.0"
  fi
  if [[ -n "${CAPRI_HARD_STOP_CU:-}" ]]; then
    HARD_STOP_CU="${CAPRI_HARD_STOP_CU}"
  elif python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) <= 20.0 else 1)" "${BUDGET_LIMIT_CU}" 2>/dev/null; then
    HARD_STOP_CU="18.5"
  else
    HARD_STOP_CU="105.0"
  fi
  AR_TRIAL_DEADLINE_SEC="$(python3 - "${AR_TRIAL_DEADLINE_SEC}" <<'PY'
import math, sys
try:
    v = float(sys.argv[1])
except ValueError:
    print(f"ERROR: Invalid CAPRI_AR_TRIAL_DEADLINE_SEC={sys.argv[1]!r}", file=sys.stderr)
    sys.exit(1)
if not math.isfinite(v) or v <= 0.0:
    print(f"ERROR: CAPRI_AR_TRIAL_DEADLINE_SEC must be finite and > 0, got {v}", file=sys.stderr)
    sys.exit(1)
print(max(1, int(math.ceil(v))))
PY
)"
  AR_N_TRIALS="$(python3 -c 'import sys; print(max(1, len([x.strip() for x in sys.argv[1].split(",") if x.strip()])))' "${AR_EXPECTED_RECIPE_IDS}")"
  AR_MIN_WALL_SEC=$(( AR_N_TRIALS * AR_TRIAL_DEADLINE_SEC + 1800 ))
  WALL_TIMEOUT_SEC="${CAPRI_WALL_TIMEOUT_SEC:-${AR_MIN_WALL_SEC}}"
  ALLOC_TO_STOP_DEADLINE_SEC="${CAPRI_ALLOC_TO_STOP_DEADLINE_SEC:-$(( AR_MIN_WALL_SEC + 600 ))}"
  # Autoresearch graceful stop only needs clean step abort + artifact upload + session stop (~15 min),
  # NOT a 70-min Stage C GGUF export — prevents H100 (13 CU/hr) from reserving 15+ CU and stopping early!
  EXPORT_WRAPUP_MIN="${CAPRI_EXPORT_WRAPUP_MIN:-15.0}"
elif [[ -n "${RESUME_FROM_GCS}" ]]; then
  if [[ "${CFG_ALLOW_RESUME}" == "0" ]]; then
    echo "ERROR: Resume is forbidden by config ${SFT_CONFIG_REL} (allow_resume=false); refusing CAPRI_RESUME_FROM_GCS=${RESUME_FROM_GCS}." >&2
    exit 1
  fi
  NO_REDUCE_MAX_STEPS="1"
  LOG_PREFIX="${CAPRI_LOG_PREFIX:-stage_C_${RUN_NAME}}"
  BUDGET_LIMIT_CU="${CAPRI_BUDGET_LIMIT_CU:-${CFG_BUDGET_LIMIT_CU:-24.0}}"
  GRACEFUL_STOP_CU="${CAPRI_GRACEFUL_STOP_CU:-0}"
  HARD_STOP_CU="${CAPRI_HARD_STOP_CU:-0}"
  ALLOC_TO_STOP_DEADLINE_SEC="${CAPRI_ALLOC_TO_STOP_DEADLINE_SEC:-0}"
  WALL_TIMEOUT_SEC="${CAPRI_WALL_TIMEOUT_SEC:-25200}"
  EXPORT_WRAPUP_MIN="${CAPRI_EXPORT_WRAPUP_MIN:-25.0}"
else
  if [[ "${CFG_ALLOW_RESUME}" == "0" && -n "${RESUME_LOCAL_DIR}" ]]; then
    echo "ERROR: Resume is forbidden by config ${SFT_CONFIG_REL} (allow_resume=false); refusing CAPRI_RESUME_LOCAL_DIR=${RESUME_LOCAL_DIR}." >&2
    exit 1
  fi
  LOG_PREFIX="${CAPRI_LOG_PREFIX:-stage_C}"
  BUDGET_LIMIT_CU="${CAPRI_BUDGET_LIMIT_CU:-${CFG_BUDGET_LIMIT_CU:-24.0}}"
  GRACEFUL_STOP_CU="${CAPRI_GRACEFUL_STOP_CU:-0}"
  HARD_STOP_CU="${CAPRI_HARD_STOP_CU:-0}"
  ALLOC_TO_STOP_DEADLINE_SEC="${CAPRI_ALLOC_TO_STOP_DEADLINE_SEC:-0}"
  WALL_TIMEOUT_SEC="${CAPRI_WALL_TIMEOUT_SEC:-25200}"
  EXPORT_WRAPUP_MIN="${CAPRI_EXPORT_WRAPUP_MIN:-25.0}"
fi
EXPORT_RESERVE_FLOOR_CU="${CAPRI_EXPORT_RESERVE_CU:-${CFG_EXPORT_RESERVE_CU:-0}}"
OUT_LOG="${JOB_DIR}/${LOG_PREFIX}.out"
HARD_STOP_MARGIN_CU="${CAPRI_HARD_STOP_MARGIN_CU:-0.3}"
RATE_MIN_ELAPSED_SEC="${CAPRI_RATE_MIN_ELAPSED_SEC:-60}"
PROBE_STEPS="${CAPRI_PROBE_STEPS:-${CFG_PROBE_STEPS:-5}}"
WATCHDOG_POLL_SEC="${CAPRI_WATCHDOG_POLL_SEC:-90}"
ORPHAN_WATCHDOG_POLL_SEC="${CAPRI_ORPHAN_WATCHDOG_POLL_SEC:-300}"
WATCHDOG_MAX_POLL_FAILURES="${CAPRI_WATCHDOG_MAX_POLL_FAILURES:-3}"
STOP_CONFIRM_RETRIES="${CAPRI_STOP_CONFIRM_RETRIES:-5}"
STOP_CONFIRM_WAIT_SEC="${CAPRI_STOP_CONFIRM_WAIT_SEC:-5}"
STOP_FLAG_REMOTE="${CAPRI_STOP_FLAG_REMOTE:-/content/STAGE_C_STOP_FOR_EXPORT}"
COLAB_RPC_TIMEOUT_SEC="${CAPRI_COLAB_RPC_TIMEOUT_SEC:-30}"
COLAB_NEW_TIMEOUT_SEC="${CAPRI_COLAB_NEW_TIMEOUT_SEC:-60}"
COLAB_LAUNCH_TIMEOUT_SEC="${CAPRI_COLAB_LAUNCH_TIMEOUT_SEC:-120}"
COLAB_PROBE_TIMEOUT_SEC="${CAPRI_COLAB_PROBE_TIMEOUT_SEC:-45}"
COLAB_PROBE_RETRIES="${CAPRI_COLAB_PROBE_RETRIES:-2}"
STAGE_C_MONITOR_POLL_SEC="${CAPRI_STAGE_C_MONITOR_POLL_SEC:-180}"
STAGE_C_STARTUP_STALL_SEC="${CAPRI_STAGE_C_STARTUP_STALL_SEC:-1800}"
STAGE_C_LOG_STALE_SEC="${CAPRI_STAGE_C_LOG_STALE_SEC:-1500}"
STAGE_C_STALE_CONFIRM_READS="${CAPRI_STAGE_C_STALE_CONFIRM_READS:-2}"
DRIVER_LAUNCH_VERIFY_SEC="${CAPRI_DRIVER_LAUNCH_VERIFY_SEC:-2.0}"
GCLOUD_RPC_TIMEOUT_SEC="${CAPRI_GCLOUD_RPC_TIMEOUT_SEC:-30}"
GCS_ARTIFACT_READ_TIMEOUT_SEC="${CAPRI_GCS_ARTIFACT_READ_TIMEOUT_SEC:-600}"
MAX_ALLOC_WAIT_SEC="${CAPRI_MAX_ALLOC_WAIT_SEC:-3600}"
ALLOC_RETRY_SLEEP_SEC="${CAPRI_ALLOC_RETRY_SLEEP_SEC:-15}"

# Fail-closed validation of all timeout, deadline, poll, and retry overrides BEFORE any staging/RPC!
python3 - \
  "CAPRI_COLAB_RPC_TIMEOUT_SEC=${COLAB_RPC_TIMEOUT_SEC}" \
  "CAPRI_COLAB_NEW_TIMEOUT_SEC=${COLAB_NEW_TIMEOUT_SEC}" \
  "CAPRI_COLAB_LAUNCH_TIMEOUT_SEC=${COLAB_LAUNCH_TIMEOUT_SEC}" \
  "CAPRI_COLAB_PROBE_TIMEOUT_SEC=${COLAB_PROBE_TIMEOUT_SEC}" \
  "CAPRI_GCLOUD_RPC_TIMEOUT_SEC=${GCLOUD_RPC_TIMEOUT_SEC}" \
  "CAPRI_GCS_ARTIFACT_READ_TIMEOUT_SEC=${GCS_ARTIFACT_READ_TIMEOUT_SEC}" \
  "CAPRI_WALL_TIMEOUT_SEC=${WALL_TIMEOUT_SEC}" \
  "CAPRI_STAGE_C_MONITOR_POLL_SEC=${STAGE_C_MONITOR_POLL_SEC}" \
  "CAPRI_STAGE_C_STARTUP_STALL_SEC=${STAGE_C_STARTUP_STALL_SEC}" \
  "CAPRI_STAGE_C_LOG_STALE_SEC=${STAGE_C_LOG_STALE_SEC}" \
  "CAPRI_WATCHDOG_POLL_SEC=${WATCHDOG_POLL_SEC}" \
  "CAPRI_ORPHAN_WATCHDOG_POLL_SEC=${ORPHAN_WATCHDOG_POLL_SEC}" \
  "CAPRI_MAX_ALLOC_WAIT_SEC=${MAX_ALLOC_WAIT_SEC}" \
  "CAPRI_DRIVER_LAUNCH_VERIFY_SEC=${DRIVER_LAUNCH_VERIFY_SEC}" \
  "--explicit-positive" \
  "CAPRI_ALLOC_TO_STOP_DEADLINE_SEC=${CAPRI_ALLOC_TO_STOP_DEADLINE_SEC:-}" \
  "--int-ge1" \
  "CAPRI_COLAB_PROBE_RETRIES=${COLAB_PROBE_RETRIES}" \
  "CAPRI_STAGE_C_STALE_CONFIRM_READS=${STAGE_C_STALE_CONFIRM_READS}" \
  "CAPRI_STOP_CONFIRM_RETRIES=${STOP_CONFIRM_RETRIES}" \
  "CAPRI_WATCHDOG_MAX_POLL_FAILURES=${WATCHDOG_MAX_POLL_FAILURES}" \
  "--non-neg" \
  "CAPRI_STOP_CONFIRM_WAIT_SEC=${STOP_CONFIRM_WAIT_SEC}" \
  "CAPRI_ALLOC_RETRY_SLEEP_SEC=${ALLOC_RETRY_SLEEP_SEC}" \
  "CAPRI_RATE_MIN_ELAPSED_SEC=${RATE_MIN_ELAPSED_SEC}" <<'PY'
import math, sys

mode = "pos"
for arg in sys.argv[1:]:
    if arg in ("--explicit-positive", "--int-ge1", "--non-neg"):
        mode = arg
        continue
    name, _, raw = arg.partition("=")
    if mode == "--explicit-positive" and raw == "":
        continue
    try:
        val = float(raw)
    except ValueError:
        print(f"ERROR: Invalid numeric timeout/override {name}={raw!r} (must be finite and > 0)", file=sys.stderr)
        sys.exit(1)
    if not math.isfinite(val):
        print(f"ERROR: Non-finite timeout/override {name}={raw!r}", file=sys.stderr)
        sys.exit(1)
    if mode in ("pos", "--explicit-positive"):
        if val <= 0.0:
            print(f"ERROR: Timeout/interval override {name}={raw!r} must be > 0", file=sys.stderr)
            sys.exit(1)
    elif mode == "--int-ge1":
        if val < 1.0 or int(val) != val:
            print(f"ERROR: Count override {name}={raw!r} must be an integer >= 1", file=sys.stderr)
            sys.exit(1)
    elif mode == "--non-neg":
        if val < 0.0:
            print(f"ERROR: Wait override {name}={raw!r} must be >= 0", file=sys.stderr)
            sys.exit(1)
PY

mkdir -p "${JOB_DIR}"

if [[ ! -f "${SA_KEY}" ]]; then
  echo "ERROR: SA key missing at ${SA_KEY}" >&2
  exit 1
fi
if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
  if [[ ! -f "${JOB_DIR}/capri_repo_C.tar.gz" ]]; then
    echo "ERROR: Missing ${JOB_DIR}/capri_repo_C.tar.gz" >&2
    exit 1
  fi
  # Strict GPU tier validation (H100 / A100 / L4 only; single GPU type locked once allocated!)
  # and finite positive CU budget/deadline bounds BEFORE any RPC!
  TRIMMED_GPU_ORDER="$(echo "${GPU_ORDER_STR}" | xargs)"
  if [[ -z "${TRIMMED_GPU_ORDER}" ]]; then
    echo "ERROR: autoresearch CAPRI_GPU_ORDER must be non-empty (subset of H100 A100 L4)." >&2
    exit 1
  fi
  python3 - "${TRIMMED_GPU_ORDER}" <<'PY'
import sys
allowed = {"H100", "A100", "L4"}
tokens = sys.argv[1].split()
if not tokens:
    print("ERROR: Empty CAPRI_GPU_ORDER in autoresearch mode", file=sys.stderr)
    sys.exit(1)
seen = set()
for tok in tokens:
    if tok not in allowed:
        print(f"ERROR: Unsupported GPU tier {tok!r} in autoresearch CAPRI_GPU_ORDER (allowed: H100 A100 L4)", file=sys.stderr)
        sys.exit(1)
    if tok in seen:
        print(f"ERROR: Duplicate GPU tier {tok!r} in autoresearch CAPRI_GPU_ORDER", file=sys.stderr)
        sys.exit(1)
    seen.add(tok)
PY
  GPU_ORDER_STR="${TRIMMED_GPU_ORDER}"
  python3 - "${BUDGET_LIMIT_CU}" "${GRACEFUL_STOP_CU}" "${HARD_STOP_CU}" "${ALLOC_TO_STOP_DEADLINE_SEC}" <<'PY'
import math, sys
lim, graceful, hard, deadline = (float(x) for x in sys.argv[1:5])
if not all(math.isfinite(v) for v in (lim, graceful, hard, deadline)):
    print("ERROR: Non-finite budget/deadline parameter in autoresearch mode", file=sys.stderr)
    sys.exit(1)
if lim <= 0.0 or lim > 500.0:
    print(f"ERROR: autoresearch CAPRI_BUDGET_LIMIT_CU must be in (0, 500.0], got {lim}", file=sys.stderr)
    sys.exit(1)
if graceful <= 0.0 or graceful >= lim:
    print(f"ERROR: autoresearch CAPRI_GRACEFUL_STOP_CU must be in (0, budget), got {graceful} vs {lim}", file=sys.stderr)
    sys.exit(1)
if hard <= graceful or hard >= lim:
    print(f"ERROR: autoresearch CAPRI_HARD_STOP_CU must satisfy graceful < hard < budget ({graceful}, {hard}, {lim})", file=sys.stderr)
    sys.exit(1)
if deadline <= 0.0:
    print(f"ERROR: autoresearch CAPRI_ALLOC_TO_STOP_DEADLINE_SEC must be > 0, got {deadline}", file=sys.stderr)
    sys.exit(1)
PY
  if [[ ! -f "${AR_DRIVER_LOCAL}" ]]; then
    echo "ERROR: Missing autoresearch queue driver at ${AR_DRIVER_LOCAL}" >&2
    exit 1
  fi
  # Strict P0.7 pre-allocation provenance verification of repo tarball + driver against bundle manifest!
  if [[ -z "${CODE_BUNDLE_MANIFEST}" || ! -f "${CODE_BUNDLE_MANIFEST}" ]]; then
    echo "ERROR: Missing code_bundle_manifest.json for autoresearch provenance check (set CAPRI_CODE_BUNDLE_MANIFEST or run python -m ar.build_code_manifest --package-bundle-dir ${JOB_DIR})." >&2
    exit 1
  fi
  echo "=== PRE-FLIGHT CODE BUNDLE PROVENANCE CHECK (${CODE_BUNDLE_MANIFEST}) ==="
  python3 - "${CODE_BUNDLE_MANIFEST}" "${JOB_DIR}/capri_repo_C.tar.gz" "${AR_DRIVER_LOCAL}" <<'PY'
import hashlib, json, re, sys
from pathlib import Path

manifest_p, tar_p, drv_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
m = json.loads(manifest_p.read_text(encoding="utf-8"))
commit = str(m.get("git_commit") or "")
if not re.fullmatch(r"[0-9a-fA-F]{40}", commit) or commit.lower() == "unknown":
    print(f"ERROR: code_bundle_manifest has invalid git_commit: {commit!r}", file=sys.stderr)
    sys.exit(1)

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

for label, key, p in (
    ("capri_repo_C.tar.gz", "repo_tar_sha256", tar_p),
    ("colab_queue_driver.py", "driver_sha256", drv_p),
):
    exp = str(m.get(key) or "")
    if len(exp) != 64:
        print(f"ERROR: Missing valid 64-hex {key} in {manifest_p}", file=sys.stderr)
        sys.exit(1)
    got = sha256_file(p)
    if got != exp:
        print(f"ERROR: Code provenance SHA-256 mismatch for {label}: manifest={exp}, local={got}", file=sys.stderr)
        sys.exit(1)
    print(f"[CODE_PROVENANCE_OK] {label} sha256={got} git_commit={commit[:12]}")
PY
else
  : # stage_c auto-stages capri_repo_C.tar.gz, stage_c_driver.py, and manifest from STAGED_GIT_COMMIT into ATTEMPT_STAGE_DIR below.
fi
if [[ "${LAUNCHER_MODE}" == "autoresearch" || -n "${STAGE_B_MANIFEST_EXPLICIT}" ]]; then
  if [[ ! -f "${STAGE_B_MANIFEST}" ]]; then
    echo "ERROR: Missing Stage B finalization manifest at ${STAGE_B_MANIFEST}. Finalize Stage B first!" >&2
    exit 1
  fi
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
DATA_SUBDIR="${DATA_SUBDIR#/}"
DATA_SUBDIR="${DATA_SUBDIR%/}"
EXPORT_SUBDIR="${EXPORT_SUBDIR#/}"
EXPORT_SUBDIR="${EXPORT_SUBDIR%/}"
TRAIN_GCS_URI="${GCS_ROOT}/${DATA_SUBDIR}/train.jsonl"
VAL_GCS_URI="${GCS_ROOT}/${DATA_SUBDIR}/val.jsonl"
EXPORT_GCS_URI="${GCS_ROOT}/${EXPORT_SUBDIR}"

export_reserve_for_gpu() {
  local gpu="$1"
  local tier_default
  case "${gpu^^}" in
    H100*) tier_default="2.5" ;;
    A100*) tier_default="2.5" ;;
    *)     tier_default="1.0" ;;
  esac
  python3 -c 'import sys; a, b = float(sys.argv[1]), float(sys.argv[2]); print(f"{max(a, b):.2f}")' "${tier_default}" "${EXPORT_RESERVE_FLOOR_CU}"
}

wall_timeout_for_gpu() {
  local gpu="$1"
  if [[ -n "${CAPRI_WALL_TIMEOUT_SEC:-}" || "${LAUNCHER_MODE}" == "autoresearch" ]]; then
    echo "${WALL_TIMEOUT_SEC}"
    return 0
  fi
  python3 - "${gpu}" "${WALL_TIMEOUT_SEC}" "${STAGE_B_MANIFEST}" "${CFG_EPOCHS}" "${CFG_BATCH_EFF}" "${CFG_MEASURED_L4_SPS}" "${CFG_MEASURED_EXPORT_SEC}" "${CFG_WALL_MARGIN_SEC}" "${REPO_ROOT}" "${STAGED_GIT_COMMIT}" "${STAGE_B_MANIFEST_REL}" "${STAGE_B_MANIFEST_EXPLICIT}" <<'PY'
import json, math, subprocess, sys
from pathlib import Path

(
    gpu, base_timeout_s, manifest_s, epochs_s, batch_eff_s, l4_sps_s, exp_sec_s, margin_s,
    repo_root_s, git_commit, manifest_rel, manifest_explicit,
) = sys.argv[1:13]
base_timeout = int(float(base_timeout_s))
l4_sps = float(l4_sps_s)
if l4_sps <= 0.0:
    print(base_timeout)
    sys.exit(0)

train_lines = 0
m = None
if git_commit and not manifest_explicit and manifest_rel:
    try:
        res = subprocess.run(
            ["git", "-C", repo_root_s, "show", f"{git_commit}:{manifest_rel}"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            m = json.loads(res.stdout)
    except Exception:
        m = None
if m is None:
    mp = Path(manifest_s)
    if mp.is_file():
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            m = None
if isinstance(m, dict):
    try:
        train_lines = int(((m.get("files") or {}).get("train.jsonl") or {}).get("lines") or 0)
    except Exception:
        train_lines = 0
if train_lines <= 0:
    print(base_timeout)
    sys.exit(0)

epochs = max(1.0, float(epochs_s))
batch_eff = max(1, int(float(batch_eff_s)))
planned_steps = int(round(math.ceil(train_lines / batch_eff) * epochs))
exp_sec = max(0.0, float(exp_sec_s))
margin = max(0.0, float(margin_s))
gpu_u = gpu.upper()
if "H100" in gpu_u:
    scale = 0.35
elif "A100" in gpu_u:
    scale = 0.50
else:
    scale = 1.0
needed = int(math.ceil(planned_steps * l4_sps * scale + exp_sec + margin))
print(max(base_timeout, needed))
PY
}

if [[ "${CAPRI_PRINT_RESOLVED_CONFIG:-0}" == "1" ]]; then
  python3 - "${RUN_NAME}" "${SFT_CONFIG_REL}" "${DATA_SUBDIR}" "${TRAIN_GCS_URI}" "${VAL_GCS_URI}" "${EXPORT_GCS_URI}" "${STAGE_B_MANIFEST}" "${GPU_ORDER_STR}" "${BUDGET_LIMIT_CU}" "${EXPORT_RESERVE_FLOOR_CU}" "${CFG_ALLOW_RESUME}" "$(export_reserve_for_gpu H100)" "$(export_reserve_for_gpu A100)" "$(export_reserve_for_gpu L4)" "$(wall_timeout_for_gpu H100)" "$(wall_timeout_for_gpu A100)" "$(wall_timeout_for_gpu L4)" <<'PY'
import json, sys
(
    run_name, cfg_rel, data_subdir, train_uri, val_uri, export_uri, manifest,
    gpu_order_s, budget, res_floor, allow_res, res_h100, res_a100, res_l4,
    wt_h100, wt_a100, wt_l4
) = sys.argv[1:18]
print(json.dumps({
    "run_name": run_name,
    "config": cfg_rel,
    "data_subdir": data_subdir,
    "train_gcs_uri": train_uri,
    "val_gcs_uri": val_uri,
    "export_gcs_uri": export_uri,
    "stage_b_manifest": manifest,
    "gpu_order": gpu_order_s.split(),
    "budget_limit_cu": float(budget),
    "export_reserve_floor_cu": float(res_floor),
    "allow_resume": allow_res != "0",
    "export_reserve_by_gpu": {"H100": float(res_h100), "A100": float(res_a100), "L4": float(res_l4)},
    "wall_timeout_by_gpu": {"H100": int(wt_h100), "A100": int(wt_a100), "L4": int(wt_l4)},
}, indent=2))
PY
  exit 0
fi

# 0a. Stage C attempt-local auto-staging from the single captured STAGED_GIT_COMMIT BEFORE
# preflight/allocation. Never overwrites JOB_DIR/capri_repo_C.tar.gz (used by autoresearch)!
if [[ "${LAUNCHER_MODE}" == "stage_c" ]]; then
  echo "=== AUTO-STAGING STAGE C CODE BUNDLE FROM COMMIT ${STAGED_GIT_COMMIT} (${REPO_ROOT}) ==="
  DIRTY_STATUS="$(git -C "${REPO_ROOT}" status --porcelain)"
  if [[ -n "${DIRTY_STATUS}" ]]; then
    echo "ERROR: Refusing Stage C auto-staging from dirty git working tree (${REPO_ROOT}); commit or clean changes first:" >&2
    echo "${DIRTY_STATUS}" | head -n 20 >&2
    exit 1
  fi
  ATTEMPT_STAGE_DIR="${JOB_DIR}/attempts/${RUN_ATTEMPT_ID}"
  mkdir -p "${ATTEMPT_STAGE_DIR}"
  STAGE_C_TAR_LOCAL="${ATTEMPT_STAGE_DIR}/capri_repo_C.tar.gz"
  STAGE_C_DRIVER_LOCAL="${ATTEMPT_STAGE_DIR}/stage_c_driver.py"
  TAR_TMP="${ATTEMPT_STAGE_DIR}/.capri_repo_C.tar.gz.tmp.$$"
  DRV_TMP="${ATTEMPT_STAGE_DIR}/.stage_c_driver.py.tmp.$$"
  rm -f "${TAR_TMP}" "${DRV_TMP}"
  git -C "${REPO_ROOT}" archive --format=tar.gz "${STAGED_GIT_COMMIT}" > "${TAR_TMP}"
  git -C "${REPO_ROOT}" show "${STAGED_GIT_COMMIT}:train/stage_c_driver.py" > "${DRV_TMP}"
  mv -f "${TAR_TMP}" "${STAGE_C_TAR_LOCAL}"
  mv -f "${DRV_TMP}" "${STAGE_C_DRIVER_LOCAL}"
  if [[ -z "${STAGE_B_MANIFEST_EXPLICIT}" ]]; then
    STAGED_MANIFEST_LOCAL="${ATTEMPT_STAGE_DIR}/${STAGE_B_MANIFEST_REL}"
    mkdir -p "$(dirname "${STAGED_MANIFEST_LOCAL}")"
    MAN_TMP="${STAGED_MANIFEST_LOCAL}.tmp.$$"
    rm -f "${MAN_TMP}"
    if ! git -C "${REPO_ROOT}" show "${STAGED_GIT_COMMIT}:${STAGE_B_MANIFEST_REL}" > "${MAN_TMP}"; then
      rm -f "${MAN_TMP}"
      echo "ERROR: Missing Stage B finalization manifest ${STAGE_B_MANIFEST_REL} in git commit ${STAGED_GIT_COMMIT}!" >&2
      exit 1
    fi
    mv -f "${MAN_TMP}" "${STAGED_MANIFEST_LOCAL}"
    STAGE_B_MANIFEST="${STAGED_MANIFEST_LOCAL}"
  fi
  STAGED_TAR_SHA="$(sha256sum "${STAGE_C_TAR_LOCAL}" | awk '{print $1}')"
  STAGED_DRV_SHA="$(sha256sum "${STAGE_C_DRIVER_LOCAL}" | awk '{print $1}')"
  STAGED_MAN_SHA="$(sha256sum "${STAGE_B_MANIFEST}" | awk '{print $1}')"
  echo "[AUTO_STAGE_OK] git_commit=${STAGED_GIT_COMMIT} stage_dir=${ATTEMPT_STAGE_DIR} repo_tar_sha256=${STAGED_TAR_SHA} driver_sha256=${STAGED_DRV_SHA} manifest_sha256=${STAGED_MAN_SHA}"
fi

# 0. Pre-flight Stage B SHA-256 verification BEFORE touching Colab (0 CU spent on mismatch!)
echo "=== PRE-FLIGHT STAGE B SHA-256 VERIFICATION (${STAGE_B_MANIFEST}) ==="
python3 - "${STAGE_B_MANIFEST}" "${TRAIN_GCS_URI}" "${VAL_GCS_URI}" "${GCLOUD_RPC_TIMEOUT_SEC}" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path

manifest_p = Path(sys.argv[1])
train_uri, val_uri = sys.argv[2], sys.argv[3]
rpc_timeout = max(5.0, float(sys.argv[4]))
manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
thresholds = manifest.get("thresholds")
if not isinstance(thresholds, dict) or thresholds.get("passed") is not True:
    print("ERROR: Stage B manifest does not have thresholds.passed=True; refusing launch.", file=sys.stderr)
    sys.exit(1)
files = manifest.get("files") or {}
for fname, uri in (("train.jsonl", train_uri), ("val.jsonl", val_uri)):
    entry = files.get(fname)
    exp_sha = str(entry.get("sha256") or "") if isinstance(entry, dict) else ""
    if len(exp_sha) != 64:
        print(f"ERROR: Missing valid 64-hex sha256 for {fname} in {manifest_p}", file=sys.stderr)
        sys.exit(1)
    try:
        res = subprocess.run(
            ["gcloud", "storage", "cat", uri],
            capture_output=True,
            timeout=max(rpc_timeout, 120.0),
        )
    except subprocess.TimeoutExpired:
        print(f"ERROR: Timed out reading {uri} from GCS", file=sys.stderr)
        sys.exit(1)
    if res.returncode != 0:
        print(f"ERROR: Failed to read {uri} from GCS (rc={res.returncode})", file=sys.stderr)
        sys.exit(1)
    got_sha = hashlib.sha256(res.stdout).hexdigest()
    if got_sha != exp_sha:
        print(
            f"ERROR: SHA-256 mismatch for {fname} ({uri}): manifest={exp_sha}, gcs={got_sha}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"[PREFLIGHT_OK] {fname} sha256={got_sha}")
PY

mono_now_sec() {
  if [[ -r /proc/uptime ]]; then
    local up _rest
    read -r up _rest < /proc/uptime
    echo "${up%%.*}"
  else
    python3 -c 'import time; print(int(time.monotonic()))'
  fi
}

resolve_colab_python() {
  if [[ -n "${CAPRI_COLAB_PYTHON:-}" && -x "${CAPRI_COLAB_PYTHON}" ]]; then
    echo "${CAPRI_COLAB_PYTHON}"
    return 0
  fi
  if [[ -r "${COLAB}" ]]; then
    local first_line=""
    IFS= read -r first_line < "${COLAB}" || true
    if [[ "${first_line}" == "#!"* ]]; then
      local shebang="${first_line#\#!}"
      local interp arg2 _rest
      read -r interp arg2 _rest <<< "${shebang}"
      if [[ "$(basename "${interp}")" == "env" && "${arg2}" == *python* ]]; then
        command -v "${arg2}" 2>/dev/null && return 0
      elif [[ "${interp}" == *python* && -x "${interp}" ]]; then
        echo "${interp}"
        return 0
      fi
    fi
  fi
  command -v python3 2>/dev/null || echo "python3"
}

extract_endpoint_from_sessions() {
  local sess_text="$1"
  local sess_name="$2"
  local allow_unnamed="${3:-0}"
  python3 - "${sess_text}" "${sess_name}" "${allow_unnamed}" <<'PY'
import re, sys
text, sess_name, allow_unnamed = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
if sess_name:
    pat = re.compile(r"^\s*\[" + re.escape(sess_name) + r"\]\s+(\S+)", re.MULTILINE)
    m = pat.search(text)
    if m:
        print(m.group(1).strip())
        sys.exit(0)
if allow_unnamed:
    pat_q = re.compile(r"^\s*\[\?\]\s+(\S+)", re.MULTILINE)
    hits = [m.group(1).strip() for m in pat_q.finditer(text) if m.group(1).strip()]
    if len(hits) == 1:
        print(hits[0])
        sys.exit(0)
PY
}

capture_session_endpoint() {
  local sess="$1"
  local ep_file="$2"
  local sess_out ep colab_py
  rm -f "${ep_file}"
  sess_out="$(run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" sessions 2>&1 || true)"
  ep="$(extract_endpoint_from_sessions "${sess_out}" "${sess}" "1" || true)"
  if [[ -z "${ep}" ]]; then
    colab_py="$(resolve_colab_python)"
    ep="$(timeout -k 5 "${COLAB_RPC_TIMEOUT_SEC}" "${colab_py}" - "${sess}" 2>/dev/null <<'PY' || true
import sys
sess_name = sys.argv[1]
try:
    from colab_cli.common import state
    s = state.store.get(sess_name) if hasattr(state, "store") else None
    if s is not None and getattr(s, "endpoint", None):
        print(str(s.endpoint).strip())
        sys.exit(0)
    assignments = state.client.list_assignments()
    if len(assignments) == 1 and getattr(assignments[0], "endpoint", None):
        print(str(assignments[0].endpoint).strip())
except Exception:
    pass
PY
)"
  fi
  if [[ -n "${ep}" ]]; then
    printf "%s\n" "${ep}" > "${ep_file}"
    echo "[SESSION_HANDLE] Saved independent endpoint=${ep} for ${sess} -> ${ep_file}" >&2
  else
    echo "[SESSION_HANDLE] WARN: Could not capture independent endpoint for ${sess} (will rely on colab stop / sessions fallback)." >&2
  fi
}

unassign_colab_endpoint() {
  local endpoint="$1"
  local timeout_sec="${2:-${COLAB_RPC_TIMEOUT_SEC}}"
  if [[ -z "${endpoint}" ]]; then
    return 1
  fi
  local colab_py
  colab_py="$(resolve_colab_python)"
  echo "[STOP_ENDPOINT] Unassigning Colab endpoint ${endpoint} via colab_cli state.client.unassign()..." >&2
  timeout -k 5 "${timeout_sec}" "${colab_py}" - "${endpoint}" <<'PY'
import sys
endpoint = sys.argv[1].strip()
if not endpoint:
    sys.exit(1)
from colab_cli.common import state
state.client.unassign(endpoint)
print(f"[STOP_ENDPOINT_OK] unassigned endpoint={endpoint}", flush=True)
PY
}

run_colab_rpc() {
  local timeout_sec="$1"
  shift
  timeout -k 5 "${timeout_sec}" "${COLAB}" "$@"
}

get_balance() {
  local out rc
  set +e
  out="$(run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" usage 2>&1)"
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
  out="$(run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" usage 2>&1)"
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

default_cu_rate_for_gpu() {
  local gpu="$1"
  case "${gpu^^}" in
    H100*) echo "13.0" ;;
    A100*) echo "6.0" ;;
    *)
      if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
        echo "3.0"
      else
        echo "2.8"
      fi
      ;;
  esac
}

min_required_cu_for_gpu() {
  local gpu="$1"
  local tier_min reserve
  case "${gpu^^}" in
    H100*) tier_min="5.5" ;;
    A100*) tier_min="5.0" ;;
    *)     tier_min="2.5" ;;
  esac
  reserve="$(export_reserve_for_gpu "${gpu}")"
  python3 -c 'import sys; t, r = float(sys.argv[1]), float(sys.argv[2]); print(f"{max(t, r + 1.0):.2f}")' "${tier_min}" "${reserve}"
}

est_trial_cu_for_gpu() {
  local gpu="$1"
  case "${gpu^^}" in
    H100*) echo "4.5" ;;
    A100*) echo "3.2" ;;
    *)     echo "3.0" ;;
  esac
}

confirm_session_stopped() {
  local sess="$1"
  local ep_file="${2:-${SESSION_ENDPOINT_FILE:-}}"
  local attempt active_n sess_out stop_out saved_ep ep_to_unassign
  saved_ep=""
  if [[ -n "${ep_file}" && -f "${ep_file}" ]]; then
    saved_ep="$(tr -d '[:space:]' < "${ep_file}" 2>/dev/null || true)"
  fi
  for attempt in $(seq 1 "${STOP_CONFIRM_RETRIES}"); do
    stop_out="$(run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" stop --session "${sess}" 2>&1 || true)"
    if [[ -n "${stop_out}" ]]; then
      echo "${stop_out}" >&2
    fi
    if active_n="$(get_active_assignments)" && [[ "${active_n}" == "0" ]]; then
      sess_out="$(run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" sessions 2>&1 || true)"
      if ! echo "${sess_out}" | grep -Fq "${sess}" && ! echo "${sess_out}" | grep -Eq '\[[?]\]' && { [[ -z "${saved_ep}" ]] || ! echo "${sess_out}" | grep -Fq "${saved_ep}"; }; then
        echo "[STOP_CONFIRMED] Session ${sess} stopped (Active assignments: 0, attempt ${attempt}/${STOP_CONFIRM_RETRIES})." >&2
        return 0
      fi
    else
      active_n="unavailable"
      sess_out="$(run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" sessions 2>&1 || true)"
    fi

    # Fallback: if `colab stop -s` failed to unassign (e.g., 401/404 pruned local session state),
    # directly unassign via saved independent endpoint handle using colab_cli state.client.unassign()!
    ep_to_unassign="${saved_ep}"
    if [[ -z "${ep_to_unassign}" ]]; then
      ep_to_unassign="$(extract_endpoint_from_sessions "${sess_out}" "${sess}" "1" || true)"
    fi
    if [[ -n "${ep_to_unassign}" ]]; then
      unassign_colab_endpoint "${ep_to_unassign}" "${COLAB_RPC_TIMEOUT_SEC}" || true
      if active_n="$(get_active_assignments)" && [[ "${active_n}" == "0" ]]; then
        sess_out="$(run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" sessions 2>&1 || true)"
        if ! echo "${sess_out}" | grep -Fq "${sess}" && ! echo "${sess_out}" | grep -Eq '\[[?]\]' && ! echo "${sess_out}" | grep -Fq "${ep_to_unassign}"; then
          echo "[STOP_CONFIRMED] Session ${sess} stopped via endpoint unassign (${ep_to_unassign}) (Active assignments: 0, attempt ${attempt}/${STOP_CONFIRM_RETRIES})." >&2
          return 0
        fi
      else
        active_n="unavailable"
      fi
    fi

    echo "[STOP_RETRY] Session ${sess} not confirmed stopped (Active assignments: ${active_n}, attempt ${attempt}/${STOP_CONFIRM_RETRIES}); retrying..." >&2
    sleep "${STOP_CONFIRM_WAIT_SEC}"
  done
  echo "ERROR: Failed to confirm Active assignments: 0 after stopping ${sess} (${STOP_CONFIRM_RETRIES} attempts)!" >&2
  return 1
}

spawn_orphan_monitor_watchdog() {
  local reason="$1"
  local gpu="$2"
  local sess="${3:-}"
  local wlog="${JOB_DIR}/${LOG_PREFIX}_orphan_watchdog_${RUN_ATTEMPT_ID}.log"
  local wpid_file="${JOB_DIR}/.orphan_watchdog_${RUN_ATTEMPT_ID}.pid"
  local -a detach_cmd=(nohup)
  if command -v setsid >/dev/null 2>&1; then
    detach_cmd=(setsid)
  fi
  "${detach_cmd[@]}" bash -c '
    COLAB="$1"
    TIMEOUT_S="$2"
    POLL_S="$3"
    REASON="$4"
    GPU="$5"
    SESS="$6"
    while true; do
      if [[ ! -x "${COLAB}" ]]; then
        echo "[ORPHAN_WATCHDOG] $(date -u +%Y-%m-%dT%H:%M:%SZ) COLAB binary removed; exiting."
        exit 0
      fi
      usage_out="$(timeout -k 5 "${TIMEOUT_S}" "${COLAB}" usage 2>&1 || true)"
      sess_out="$(timeout -k 5 "${TIMEOUT_S}" "${COLAB}" sessions 2>&1 || true)"
      active_line="$(echo "${usage_out}" | grep -E "Active assignments:" | head -n 1 || echo "Active assignments: unavailable")"
      bal_line="$(echo "${usage_out}" | grep -E "Current balance:" | head -n 1 || echo "Current balance: unavailable")"
      echo "[ORPHAN_WATCHDOG:${GPU}] $(date -u +%Y-%m-%dT%H:%M:%SZ) reason=${REASON} ${active_line} | ${bal_line} | sessions=$(echo "${sess_out}" | tr "\n" ";" | cut -c1-240)"
      if echo "${active_line}" | grep -Eq "Active assignments:[[:space:]]*0\b" && ! echo "${sess_out}" | grep -Eq "\[\?\]"; then
        echo "[ORPHAN_WATCHDOG:${GPU}] $(date -u +%Y-%m-%dT%H:%M:%SZ) Confirmed Active assignments: 0; exiting cleanly."
        exit 0
      fi
      if [[ -n "${SESS}" ]] && echo "${sess_out}" | grep -Fq "${SESS}"; then
        timeout -k 5 "${TIMEOUT_S}" "${COLAB}" stop --session "${SESS}" >/dev/null 2>&1 || true
      fi
      sleep "${POLL_S}"
    done
  ' _ "${COLAB}" "${COLAB_RPC_TIMEOUT_SEC}" "${ORPHAN_WATCHDOG_POLL_SEC}" "${reason}" "${gpu}" "${sess}" </dev/null >> "${wlog}" 2>&1 &
  local opid=$!
  echo "${opid}" > "${wpid_file}"
  disown "${opid}" 2>/dev/null || true
  echo "[ORPHAN_WATCHDOG] Started detached monitor pid=${opid} poll=${ORPHAN_WATCHDOG_POLL_SEC}s log=${wlog}" >&2
}

reconcile_uncertain_colab_new() {
  local sess="$1"
  local new_rc="$2"
  local gpu="$3"
  local active_n sess_out has_orphan has_named
  active_n="$(get_active_assignments 2>/dev/null || echo "unavailable")"
  sess_out="$(run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" sessions 2>&1 || true)"
  has_orphan=0
  has_named=0
  if echo "${sess_out}" | grep -Eq '\[[?]\]'; then
    has_orphan=1
  fi
  if echo "${sess_out}" | grep -Fq "${sess}"; then
    has_named=1
  fi

  if [[ "${active_n}" == "0" && "${has_orphan}" -eq 0 && "${has_named}" -eq 0 ]]; then
    return 0
  fi

  # Named local session exists and no unnamed '?' orphan -> try normal stop with confirmation
  if [[ "${has_named}" -eq 1 && "${has_orphan}" -eq 0 ]]; then
    echo "[ALLOC_RECONCILE] Uncertain colab new (rc=${new_rc}) found named session ${sess} (active=${active_n}); stopping with confirmation..." >&2
    if confirm_session_stopped "${sess}"; then
      return 0
    fi
  fi

  # Unnamed '?' assignment or Active assignments > 0 without stoppable local session:
  # google-colab-cli 0.8.0 `colab stop` (commands/session.py:350) only accepts local session names
  # and cannot unassign an orphan '?' endpoint by server ID.
  # NEVER exit silently: publish FAILED `orphan_assignment_unstoppable`, spawn 5-min monitor watchdog, exit non-zero!
  echo "ERROR: Orphan/unstoppable Colab assignment detected after uncertain colab new (rc=${new_rc}, active=${active_n}, has_orphan=${has_orphan}). google-colab-cli stop cannot unassign unnamed '?' endpoints!" >&2
  publish_failed_status "orphan_assignment_unstoppable" "${gpu}" "${TIER_STATUS_GCS_URI:-}"
  spawn_orphan_monitor_watchdog "orphan_assignment_unstoppable" "${gpu}" "${sess}"
  return 1
}

verify_gcs_export_sha256() {
  local export_prefix="$1"
  python3 - "${export_prefix}" "${GCLOUD_RPC_TIMEOUT_SEC}" "${GCS_ARTIFACT_READ_TIMEOUT_SEC}" <<'PY'
import hashlib, os, selectors, subprocess, sys, time

export_prefix = sys.argv[1].rstrip("/")
rpc_timeout = max(1.0, float(sys.argv[2]))
artifact_timeout = max(1.0, float(sys.argv[3]))
sums_uri = f"{export_prefix}/SHA256SUMS"
try:
    res = subprocess.run(
        ["gcloud", "storage", "cat", sums_uri],
        capture_output=True,
        text=True,
        timeout=rpc_timeout,
    )
except subprocess.TimeoutExpired:
    print(f"ERROR: Timed out reading {sums_uri}", file=sys.stderr)
    sys.exit(1)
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
    proc = subprocess.Popen(
        ["gcloud", "storage", "cat", file_uri],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    os.set_blocking(fd, False)
    sel = selectors.DefaultSelector()
    sel.register(fd, selectors.EVENT_READ)
    h = hashlib.sha256()
    total_bytes = 0
    now_m = time.monotonic()
    file_deadline = now_m + artifact_timeout
    idle_limit = min(artifact_timeout, max(rpc_timeout, 1.0))
    idle_deadline = now_m + idle_limit
    timed_out = False
    try:
        while True:
            now_m = time.monotonic()
            rem = min(file_deadline, idle_deadline) - now_m
            if rem <= 0.0:
                timed_out = True
                break
            events = sel.select(timeout=rem)
            if not events:
                timed_out = True
                break
            try:
                chunk = os.read(fd, 1024 * 1024)
            except BlockingIOError:
                continue
            if not chunk:
                break
            total_bytes += len(chunk)
            h.update(chunk)
            idle_deadline = min(file_deadline, time.monotonic() + idle_limit)
    finally:
        sel.close()

    if timed_out:
        proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        print(f"ERROR: Timed out reading exported artifact in GCS: {file_uri} (timeout={artifact_timeout}s)", file=sys.stderr)
        sys.exit(1)

    wait_rem = max(1.0, file_deadline - time.monotonic())
    try:
        rc = proc.wait(timeout=wait_rem)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        print(f"ERROR: Timed out waiting for gcloud exit on {file_uri}", file=sys.stderr)
        sys.exit(1)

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

verify_gcs_autoresearch_done() {
  local tier_status_uri="$1"
  local expected_round_id="$2"
  local expected_recipe_ids_csv="$3"
  local gcs_ar_prefix="$4"
  python3 - "${tier_status_uri}" "${expected_round_id}" "${expected_recipe_ids_csv}" "${gcs_ar_prefix}" "${GCLOUD_RPC_TIMEOUT_SEC}" <<'PY'
import json, subprocess, sys

tier_status_uri, expected_round_id, expected_csv, gcs_ar_prefix = sys.argv[1:5]
rpc_timeout = max(5.0, float(sys.argv[5]))
expected_ids = [tok.strip() for tok in expected_csv.split(",") if tok.strip()]

def gcs_cat_json(uri: str, label: str) -> dict:
    try:
        res = subprocess.run(
            ["gcloud", "storage", "cat", uri],
            capture_output=True,
            text=True,
            timeout=rpc_timeout,
        )
    except subprocess.TimeoutExpired:
        print(f"ERROR: Timed out reading {label} ({uri})", file=sys.stderr)
        sys.exit(1)
    if res.returncode != 0 or not res.stdout.strip():
        print(f"ERROR: Missing or unreadable {label} at {uri}", file=sys.stderr)
        sys.exit(1)
    try:
        obj = json.loads(res.stdout)
    except Exception as exc:
        print(f"ERROR: Invalid JSON in {label} ({uri}): {exc}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(obj, dict):
        print(f"ERROR: Expected JSON object in {label} ({uri})", file=sys.stderr)
        sys.exit(1)
    return obj

st = gcs_cat_json(tier_status_uri, "current-attempt status")
if st.get("status") != "DONE" or int(st.get("exit_code", 1)) != 0:
    print(f"ERROR: Current-attempt status is not DONE/0: {st}", file=sys.stderr)
    sys.exit(1)
if st.get("round_id") != expected_round_id:
    print(f"ERROR: round_id mismatch: expected {expected_round_id!r}, got {st.get('round_id')!r}", file=sys.stderr)
    sys.exit(1)
if st.get("baseline_verified") is not True or st.get("artifacts_verified") is not True:
    print(
        f"ERROR: Autoresearch DONE rejected: baseline_verified={st.get('baseline_verified')!r}, "
        f"artifacts_verified={st.get('artifacts_verified')!r}",
        file=sys.stderr,
    )
    sys.exit(1)
if st.get("all_expected_present") is not True:
    print(f"ERROR: Autoresearch DONE rejected: all_expected_present={st.get('all_expected_present')!r}", file=sys.stderr)
    sys.exit(1)

rs_uri = str(st.get("round_summary_gcs_uri") or "")
if not rs_uri.startswith(gcs_ar_prefix.rstrip("/") + "/"):
    print(f"ERROR: Missing or untrusted round_summary_gcs_uri: {rs_uri!r}", file=sys.stderr)
    sys.exit(1)

rs = gcs_cat_json(rs_uri, "current-round round_summary.json")
if rs.get("round_id") != expected_round_id:
    print(f"ERROR: round_summary round_id mismatch: {rs.get('round_id')!r} != {expected_round_id!r}", file=sys.stderr)
    sys.exit(1)
if rs.get("session_attempt_id") != st.get("session_attempt_id"):
    print(
        f"ERROR: round_summary session_attempt_id mismatch: {rs.get('session_attempt_id')!r} != {st.get('session_attempt_id')!r}",
        file=sys.stderr,
    )
    sys.exit(1)
if rs.get("all_expected_present") is not True or rs.get("missing_expected_recipe_ids"):
    print(
        f"ERROR: round_summary missing expected recipes: {rs.get('missing_expected_recipe_ids')}",
        file=sys.stderr,
    )
    sys.exit(1)
if rs.get("artifacts_verified") is not True or rs.get("baseline_ok") is not True:
    print(
        f"ERROR: round_summary not verified: artifacts_verified={rs.get('artifacts_verified')!r}, "
        f"baseline_ok={rs.get('baseline_ok')!r}",
        file=sys.stderr,
    )
    sys.exit(1)

present = set(rs.get("present_expected_recipe_ids") or [])
missing = [rid for rid in expected_ids if rid not in present]
if missing:
    print(f"ERROR: round_summary missing required recipe_ids: {missing}", file=sys.stderr)
    sys.exit(1)

outcomes = rs.get("expected_recipe_outcomes") or {}
valid_terminal = {"OK", "INCOMPLETE", "DISQUALIFIED", "FAILED"}
for rid in expected_ids:
    out_rec = outcomes.get(rid)
    if not isinstance(out_rec, dict) or out_rec.get("status") not in valid_terminal:
        print(f"ERROR: Invalid terminal outcome for {rid} in round_summary: {out_rec!r}", file=sys.stderr)
        sys.exit(1)
    ah = out_rec.get("artifact_hashes") or {}
    rec_yaml = ah.get("recipe.yaml")
    if not isinstance(rec_yaml, dict) or len(str(rec_yaml.get("sha256") or "")) != 64:
        print(f"ERROR: Missing verified recipe.yaml SHA-256 for {rid} in round_summary", file=sys.stderr)
        sys.exit(1)
    if out_rec.get("status") in ("OK", "INCOMPLETE", "DISQUALIFIED"):
        tr_json = ah.get("trial_result.json")
        if not isinstance(tr_json, dict) or len(str(tr_json.get("sha256") or "")) != 64:
            print(f"ERROR: Missing verified trial_result.json SHA-256 for {rid} in round_summary", file=sys.stderr)
            sys.exit(1)

# Winner may ONLY be non-null when BOTH baseline (00) and replica (05) are OK!
if rs.get("winner") is not None and not (rs.get("baseline_ok") is True and rs.get("replica_ok") is True):
    print(
        f"ERROR: round_summary selected winner={rs.get('winner')!r} without both baseline_ok and replica_ok!",
        file=sys.stderr,
    )
    sys.exit(1)

print(
    f"[AR_DONE_VERIFIED] round={rs.get('round_id')} expected={len(expected_ids)}/{len(expected_ids)} "
    f"baseline_ok={rs.get('baseline_ok')} replica_ok={rs.get('replica_ok')} "
    f"winner={rs.get('winner')} reason={rs.get('winner_reason')}"
)
PY
}

read_tier_status() {
  local status_gcs_uri="$1"
  local tier_log="$2"
  python3 - "${status_gcs_uri}" "${tier_log}" "${GCLOUD_RPC_TIMEOUT_SEC}" <<'PY'
import json, subprocess, sys
from pathlib import Path

status_uri = sys.argv[1]
tier_log = Path(sys.argv[2])
rpc_timeout = max(5.0, float(sys.argv[3]))

try:
    res = subprocess.run(
        ["gcloud", "storage", "cat", status_uri],
        capture_output=True,
        text=True,
        timeout=rpc_timeout,
    )
except subprocess.TimeoutExpired:
    res = None

if res is not None and res.returncode == 0 and res.stdout.strip():
    try:
        obj = json.loads(res.stdout)
        st = str(obj.get("status") or "FAILED")
        rc = int(obj.get("exit_code", 1))
        print(f"{st} {rc}")
        sys.exit(0)
    except Exception:
        pass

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

print("MISSING_STATUS 1")
PY
}

read_stage_c_gcs_status() {
  local tier_status_uri="$1"
  local tier_log="$2"
  local rpc_timeout="${3:-${GCLOUD_RPC_TIMEOUT_SEC}}"
  # Authoritative status is STRICTLY the attempt-specific tier status URI (or current-attempt tier_log).
  # Never read canonical runs/<run>/stage_c_status.json during monitoring so stale FAILED from a prior
  # attempt can never terminate a new run even if pre-launch RPCs fail.
  python3 - "${tier_status_uri}" "${tier_log}" "${rpc_timeout}" <<'PY'
import json, subprocess, sys
from pathlib import Path

tier_uri, tier_log_s, rpc_timeout_s = sys.argv[1:4]
tier_log = Path(tier_log_s)
rpc_timeout = max(1.0, float(rpc_timeout_s))

if tier_uri:
    try:
        res = subprocess.run(
            ["gcloud", "storage", "cat", tier_uri],
            capture_output=True,
            timeout=rpc_timeout,
        )
    except subprocess.TimeoutExpired:
        res = None
    if res is not None and res.returncode == 0 and res.stdout.strip():
        try:
            obj = json.loads(res.stdout.decode("utf-8", errors="replace"))
            if isinstance(obj, dict):
                st = str(obj.get("status") or "").strip()
                if st:
                    rc = int(obj.get("exit_code", 1))
                    print(f"{st} {rc} gcs_tier")
                    sys.exit(0)
        except Exception:
            pass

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
        print(f"{last_st} {last_rc} tier_log")
        sys.exit(0)

print("MISSING_STATUS 1 none")
PY
}

publish_stage_c_canonical_status() {
  local tier_status_uri="$1"
  local status_val="$2"
  local exit_code="$3"
  local reason="$4"
  local gpu="$5"
  local canonical_uri="${GCS_ROOT}/runs/${RUN_NAME}/stage_c_status.json"
  python3 - "${tier_status_uri}" "${canonical_uri}" "${status_val}" "${exit_code}" "${reason}" "${gpu}" "${RUN_ATTEMPT_ID}" "${GCLOUD_RPC_TIMEOUT_SEC}" <<'PY' || true
import json, os, subprocess, sys, tempfile, time

tier_uri, canonical_uri, status_val, exit_code_s, reason, gpu, attempt_id, rpc_timeout_s = sys.argv[1:9]
rpc_timeout = max(1.0, float(rpc_timeout_s))
payload = None

if tier_uri and not reason:
    try:
        res = subprocess.run(
            ["gcloud", "storage", "cat", tier_uri],
            capture_output=True,
            text=True,
            timeout=rpc_timeout,
        )
        if res.returncode == 0 and res.stdout.strip():
            obj = json.loads(res.stdout)
            if isinstance(obj, dict):
                payload = obj
    except Exception:
        payload = None

if payload is None:
    payload = {}

payload["status"] = status_val
payload["exit_code"] = int(exit_code_s)
if reason:
    payload["reason"] = reason
payload["gpu"] = gpu
payload["attempt_id"] = attempt_id
payload["tier_status_gcs_uri"] = tier_uri
payload["published_by"] = "run_stage_C.sh"
payload["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
    json.dump(payload, tf, indent=2)
    fn = tf.name
try:
    subprocess.run(["gcloud", "storage", "cp", fn, canonical_uri], check=False, timeout=rpc_timeout)
finally:
    try:
        os.unlink(fn)
    except OSError:
        pass
PY
}

get_gcs_log_meta() {
  local log_uri="$1"
  local rpc_timeout="${2:-${GCLOUD_RPC_TIMEOUT_SEC}}"
  python3 - "${log_uri}" "${rpc_timeout}" <<'PY'
import datetime, re, subprocess, sys
uri, rpc_timeout = sys.argv[1], max(1.0, float(sys.argv[2]))
try:
    res = subprocess.run(
        ["gcloud", "storage", "ls", "-la", uri],
        capture_output=True,
        text=True,
        timeout=rpc_timeout,
    )
except subprocess.TimeoutExpired:
    print("ERROR 0 0 none none")
    sys.exit(0)
if res.returncode != 0:
    err_l = (res.stderr or "").lower()
    if any(k in err_l for k in ("matched no objects", "not found", "no urls matched", "404")):
        print("MISSING 0 0 none none")
    elif not err_l.strip():
        print("MISSING 0 0 none none")
    else:
        print("ERROR 0 0 none none")
    sys.exit(0)
if not res.stdout.strip():
    print("MISSING 0 0 none none")
    sys.exit(0)
pat = re.compile(r"^\s*(\d+)\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)\s+(\S+)")
norm_uri = uri.rstrip("/")
for line in res.stdout.splitlines():
    m = pat.match(line)
    if not m:
        continue
    raw_obj = m.group(3).rstrip("/")
    base_obj, sep, gen = raw_obj.partition("#")
    if base_obj == norm_uri:
        size = int(m.group(1))
        iso = m.group(2)
        dt = datetime.datetime.fromisoformat(iso.replace("Z", "+00:00"))
        gen_val = gen if sep and gen else f"mtime_{int(dt.timestamp())}"
        print(f"OK {size} {int(dt.timestamp())} {gen_val} {iso}")
        sys.exit(0)
print("ERROR 0 0 none none")
PY
}

run_stage_c_liveness_probe() {
  local sess="$1"
  local probe_script="$2"
  local probe_timeout="${3:-${COLAB_PROBE_TIMEOUT_SEC}}"
  local attempt out rc
  for attempt in $(seq 1 "${COLAB_PROBE_RETRIES}"); do
    set +e
    out="$(timeout -k 5 "${probe_timeout}" "${COLAB}" exec --session "${sess}" --timeout "${probe_timeout}" --file "${probe_script}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
      if echo "${out}" | grep -q "STAGE_C_PROBE=ALIVE"; then
        echo "${out}" | grep -E "STAGE_C_PROBE=|STAGE_C_OUT_AGE=|STAGE_C_TAIL:" | tail -n 8 >&2 || true
        echo "ALIVE"
        return 0
      elif echo "${out}" | grep -q "STAGE_C_PROBE=EXITED"; then
        echo "${out}" | grep -E "STAGE_C_PROBE=|STAGE_C_OUT_AGE=|STAGE_C_TAIL:" | tail -n 8 >&2 || true
        echo "EXITED"
        return 0
      fi
    fi
    echo "[STAGE_C_PROBE] Attempt ${attempt}/${COLAB_PROBE_RETRIES} failed/inconclusive (rc=${rc}); continuing GCS monitoring." >&2
  done
  echo "PROBE_FAILED"
  return 0
}

echo "=== PRE-CHECK COLAB SESSIONS & USAGE ==="
run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" sessions || true
run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" usage || true

ACTIVE_CHECK="$(run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" sessions 2>&1 || true)"
if ! echo "${ACTIVE_CHECK}" | grep -q "No active sessions"; then
  echo "ERROR: Active Colab session already exists. Aborting (only 1 session allowed)." >&2
  exit 1
fi

if ! TOTAL_START_BALANCE="$(get_balance)"; then
  echo "ERROR: Cannot read valid initial Colab CU balance (empty/invalid/command error); failing closed without allocating GPU." >&2
  exit 1
fi
echo "=== TOTAL_START_BALANCE=${TOTAL_START_BALANCE} CU (cap=${BUDGET_LIMIT_CU} CU, graceful=${GRACEFUL_STOP_CU} CU, hard=${HARD_STOP_CU} CU, GPU order='${GPU_ORDER_STR}') ==="

CURRENT_SESSION=""
SESSION_ENDPOINT_FILE=""
LAST_GPU_TYPE="unknown"
WATCHDOG_PID=""
WATCHDOG_LOG=""
STOP_CONFIRM_FAILED_MARKER=""
EXEC_PID=""
EXEC_PID_FILE=""
ALLOC_PID=""
ALLOC_ATTEMPTED=0
ALLOC_IN_PROGRESS_SESSION=""
SIGNAL_RECEIVED=""
CLEANUP_RUNNING=0
STOP_CONFIRM_FAILED=0

publish_failed_status() {
  local reason="$1"
  local gpu="${2:-unknown}"
  local extra_dest="${3:-}"
  local status_dest="${GCS_ROOT}/runs/${RUN_NAME}/stage_c_status.json"
  if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
    status_dest="${GCS_ROOT}/autoresearch/driver_status.json"
  fi
  python3 - "${reason}" "${gpu}" "${status_dest}" "${extra_dest}" "${GCLOUD_RPC_TIMEOUT_SEC}" "${AR_ROUND_ID}" <<'PY' || true
import json, os, subprocess, sys, tempfile, time
reason, gpu, dest, extra_dest, rpc_timeout, round_id = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], max(5.0, float(sys.argv[5])), sys.argv[6]
)
p = {
    "status": "FAILED",
    "exit_code": 1,
    "reason": reason,
    "round_id": round_id,
    "gpu": gpu,
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
    json.dump(p, tf, indent=2)
    fn = tf.name
try:
    for uri in (dest, extra_dest):
        if uri:
            subprocess.run(["gcloud", "storage", "cp", fn, uri], check=False, timeout=rpc_timeout)
finally:
    try:
        os.unlink(fn)
    except OSError:
        pass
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
  # P0.2 / AR1 Blocker 2: Watchdog MUST stay alive UNTIL confirm_session_stopped confirms Active assignments: 0!
  # If stop confirmation FAILS, watchdog MUST NOT be killed!
  if [[ -n "${CURRENT_SESSION}" ]]; then
    local sess_to_stop="${CURRENT_SESSION}"
    if confirm_session_stopped "${sess_to_stop}" "${SESSION_ENDPOINT_FILE}"; then
      CURRENT_SESSION=""
      if [[ -n "${WATCHDOG_PID}" ]]; then
        pkill -P "${WATCHDOG_PID}" 2>/dev/null || true
        kill "${WATCHDOG_PID}" 2>/dev/null || true
        wait "${WATCHDOG_PID}" 2>/dev/null || true
        WATCHDOG_PID=""
      fi
      return 0
    else
      STOP_CONFIRM_FAILED=1
      echo "ERROR: Stop confirmation FAILED for ${sess_to_stop}; keeping watchdog alive and marking run FAILED!" >&2
      if [[ -n "${STOP_CONFIRM_FAILED_MARKER}" ]]; then
        date -u +%Y-%m-%dT%H:%M:%SZ > "${STOP_CONFIRM_FAILED_MARKER}" || true
      fi
      publish_failed_status "stop_confirmation_failed" "${gpu}" "${TIER_STATUS_GCS_URI:-}"
      if [[ -n "${WATCHDOG_PID}" ]] && kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
        echo "${WATCHDOG_PID}" > "${JOB_DIR}/.surviving_watchdog_${RUN_ATTEMPT_ID}.pid"
        disown "${WATCHDOG_PID}" 2>/dev/null || true
        echo "[WATCHDOG_SURVIVING] Kept watchdog pid=${WATCHDOG_PID} alive after failed stop confirmation." >&2
        WATCHDOG_PID=""
      else
        spawn_orphan_monitor_watchdog "stop_confirmation_failed" "${gpu}" "${sess_to_stop}"
        if [[ -f "${JOB_DIR}/.orphan_watchdog_${RUN_ATTEMPT_ID}.pid" ]]; then
          cp "${JOB_DIR}/.orphan_watchdog_${RUN_ATTEMPT_ID}.pid" "${JOB_DIR}/.surviving_watchdog_${RUN_ATTEMPT_ID}.pid" || true
        fi
      fi
      CURRENT_SESSION=""
      return 1
    fi
  fi
  if [[ -n "${WATCHDOG_PID}" ]]; then
    pkill -P "${WATCHDOG_PID}" 2>/dev/null || true
    kill "${WATCHDOG_PID}" 2>/dev/null || true
    wait "${WATCHDOG_PID}" 2>/dev/null || true
    WATCHDOG_PID=""
  fi
  return 0
}

run_tracked_colab_upload() {
  local sess="$1"
  local local_path="$2"
  local remote_path="$3"
  timeout -k 5 "${COLAB_RPC_TIMEOUT_SEC}" "${COLAB}" upload --session "${sess}" "${local_path}" "${remote_path}" &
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

on_signal() {
  local sig="$1"
  SIGNAL_RECEIVED="${sig}"
  echo "=== RECEIVED SIGNAL ${sig} — TERMINATING IN-FLIGHT COMMANDS AND RECONCILING ===" >&2
  if [[ -n "${ALLOC_PID}" ]]; then
    pkill -P "${ALLOC_PID}" 2>/dev/null || true
    kill -TERM "${ALLOC_PID}" 2>/dev/null || true
    sleep 0.2
    kill -KILL "${ALLOC_PID}" 2>/dev/null || true
    wait "${ALLOC_PID}" 2>/dev/null || true
    ALLOC_PID=""
  fi
  kill_running_exec
  exit 143
}

cleanup() {
  local rc=$?
  if [[ "${CLEANUP_RUNNING}" -eq 1 ]]; then
    return
  fi
  CLEANUP_RUNNING=1
  trap '' INT TERM HUP
  echo "=== CLEANUP (rc=${rc}, signal=${SIGNAL_RECEIVED:-none}) ==="
  if [[ -n "${CURRENT_SESSION}" ]]; then
    if ! stop_current_session "${LAST_GPU_TYPE:-unknown}"; then
      rc=1
    fi
  elif [[ "${ALLOC_ATTEMPTED}" -eq 1 ]]; then
    local rec_sess="${ALLOC_IN_PROGRESS_SESSION:-${SESSION:-}}"
    echo "=== RECONCILING COLAB ASSIGNMENTS AFTER ALLOCATION REQUEST (sess=${rec_sess}) ===" >&2
    if ! reconcile_uncertain_colab_new "${rec_sess}" "${rc}" "${LAST_GPU_TYPE:-unknown}"; then
      rc=1
    fi
    ALLOC_ATTEMPTED=0
    ALLOC_IN_PROGRESS_SESSION=""
  else
    if ! stop_current_session "${LAST_GPU_TYPE:-unknown}"; then
      rc=1
    fi
  fi
  if [[ -n "${SIGNAL_RECEIVED}" ]]; then
    if [[ "${rc}" -eq 0 ]]; then
      rc=143
    fi
    publish_failed_status "signal_interrupted_${SIGNAL_RECEIVED}" "${LAST_GPU_TYPE:-unknown}" "${TIER_STATUS_GCS_URI:-}"
  fi
  if [[ "${STOP_CONFIRM_FAILED}" -ne 0 && "${rc}" -eq 0 ]]; then
    rc=1
  fi
  if [[ -n "${WATCHDOG_LOG}" && -f "${WATCHDOG_LOG}" ]]; then
    cat "${WATCHDOG_LOG}" || true
  fi
  echo "=== POST-CHECK COLAB SESSIONS & USAGE ==="
  run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" sessions || true
  run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" usage || true
  local end_bal=""
  if end_bal="$(get_balance)"; then
    python3 -c "print(f'=== TOTAL_STAGE_C_CU_SPENT={float(\"${TOTAL_START_BALANCE}\") - float(\"${end_bal}\"):.2f} CU (start=${TOTAL_START_BALANCE}, end=${end_bal}) ===')" || true
  fi
  exit "${rc}"
}
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP
trap cleanup EXIT

read -r -a GPU_TIERS <<< "${GPU_ORDER_STR}"
NUM_TIERS="${#GPU_TIERS[@]}"
: > "${OUT_LOG}"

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
  TIER_WALL_TIMEOUT_SEC="$(wall_timeout_for_gpu "${GPU_TYPE}")"
  DEFAULT_CU_RATE="$(default_cu_rate_for_gpu "${GPU_TYPE}")"
  MIN_REQUIRED_CU="$(min_required_cu_for_gpu "${GPU_TYPE}")"
  if [[ -n "${AR_EST_TRIAL_CU_OVERRIDE}" ]]; then
    AR_EST_TRIAL_CU="${AR_EST_TRIAL_CU_OVERRIDE}"
  else
    AR_EST_TRIAL_CU="$(est_trial_cu_for_gpu "${GPU_TYPE}")"
  fi
  if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
    TIER_STATUS_GCS_URI="${GCS_ROOT}/autoresearch/status_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}_tier$((idx+1)).json"
  else
    TIER_STATUS_GCS_URI="${GCS_ROOT}/runs/${RUN_NAME}/status_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}_tier$((idx+1)).json"
  fi
  TIER_LOG="${JOB_DIR}/${LOG_PREFIX}_${GPU_TYPE,,}_tier$((idx+1)).out"
  WATCHDOG_LOG="${JOB_DIR}/${LOG_PREFIX}_watchdog_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}.log"
  HARD_STOP_MARKER="${JOB_DIR}/.hard_stop_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}"
  STOP_CONFIRM_FAILED_MARKER="${JOB_DIR}/.stop_confirm_failed_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}"
  EXEC_PID_FILE="${JOB_DIR}/.exec_pid_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}"
  SESSION_ENDPOINT_FILE="${ATTEMPT_STAGE_DIR:-${JOB_DIR}}/.session_endpoint_${RUN_ATTEMPT_ID}_${GPU_TYPE,,}"
  rm -f "${HARD_STOP_MARKER}" "${STOP_CONFIRM_FAILED_MARKER}" "${EXEC_PID_FILE}" "${SESSION_ENDPOINT_FILE}"
  : > "${TIER_LOG}"
  : > "${WATCHDOG_LOG}"

  # Hard CU budget check BEFORE EVERY GPU allocation (fail-closed on missing/invalid balance)
  if ! CUR_BAL="$(get_balance)"; then
    echo "ERROR: Cannot read valid current Colab CU balance before allocating ${GPU_TYPE}; failing closed." >&2
    FINAL_RC=1
    break
  fi
  BUDGET_CHECK="$(python3 - "${TOTAL_START_BALANCE}" "${CUR_BAL}" "${BUDGET_LIMIT_CU}" "${MIN_REQUIRED_CU}" "${GRACEFUL_STOP_CU}" <<'PY'
import math, sys
start, cur, lim, min_req, graceful = (float(x) for x in sys.argv[1:6])
if not all(math.isfinite(x) for x in (start, cur, lim, min_req, graceful)):
    sys.exit(1)
spent = start - cur
rem = lim - spent
rem_graceful = max(0.0, graceful - spent) if graceful > 0.0 else 0.0
ok = "OK" if (rem >= min_req and rem > 0.0) else "INSUFFICIENT"
print(f"{spent:.2f} {rem:.2f} {ok} {rem_graceful:.2f}")
PY
)"
  SPENT_SO_FAR="$(echo "${BUDGET_CHECK}" | awk '{print $1}')"
  REMAINING_BUDGET="$(echo "${BUDGET_CHECK}" | awk '{print $2}')"
  BUDGET_VERDICT="$(echo "${BUDGET_CHECK}" | awk '{print $3}')"
  REMAINING_GRACEFUL="$(echo "${BUDGET_CHECK}" | awk '{print $4}')"
  if [[ "${BUDGET_VERDICT}" != "OK" ]]; then
    echo "ERROR: Insufficient Stage C CU budget for ${GPU_TYPE}: spent=${SPENT_SO_FAR}/${BUDGET_LIMIT_CU} CU, remaining=${REMAINING_BUDGET} CU < min_required=${MIN_REQUIRED_CU} CU (incl. reserve ${EXPORT_RESERVE} CU) — NOT allocating GPU!" >&2
    FINAL_RC=1
    continue
  fi
  echo "=== [TIER $((idx+1))/${NUM_TIERS}] TRYING GPU=${GPU_TYPE} (spent=${SPENT_SO_FAR} CU, remaining_budget=${REMAINING_BUDGET} CU, min_required=${MIN_REQUIRED_CU} CU, reserve=${EXPORT_RESERVE} CU, is_last=${IS_LAST}) ==="

  SESSION_ALLOC_TS=""
  ALLOC_OK=0
  if [[ "${IS_LAST}" -eq 0 ]]; then
    for attempt in 1 2 3; do
      echo "[ALLOC:${GPU_TYPE}] Attempt ${attempt}/3..."
      ATTEMPT_ALLOC_TS="$(date +%s)"
      ALLOC_ATTEMPTED=1
      ALLOC_IN_PROGRESS_SESSION="${SESSION}"
      set +e
      COLAB_CLI_ASSIGN_RETRIES=0 timeout -k 5 "${COLAB_NEW_TIMEOUT_SEC}" "${COLAB}" new --session "${SESSION}" --gpu "${GPU_TYPE}" &
      ALLOC_PID=$!
      wait "${ALLOC_PID}"
      new_rc=$?
      ALLOC_PID=""
      set -e
      if [[ "${new_rc}" -eq 0 ]]; then
        CURRENT_SESSION="${SESSION}"
        ALLOC_IN_PROGRESS_SESSION=""
        SESSION_ALLOC_TS="${ATTEMPT_ALLOC_TS}"
        ALLOC_OK=1
        break
      fi
      if ! reconcile_uncertain_colab_new "${SESSION}" "${new_rc}" "${GPU_TYPE}"; then
        ALLOC_ATTEMPTED=0
        ALLOC_IN_PROGRESS_SESSION=""
        FINAL_RC=1
        exit 1
      fi
      ALLOC_ATTEMPTED=0
      ALLOC_IN_PROGRESS_SESSION=""
      sleep "${ALLOC_RETRY_SLEEP_SEC}"
    done
  else
    START_TS=$(date +%s)
    attempt=0
    while true; do
      attempt=$((attempt + 1))
      elapsed=$(( $(date +%s) - START_TS ))
      if [[ "${elapsed}" -ge "${MAX_ALLOC_WAIT_SEC}" ]]; then
        echo "ERROR: BLOCKED — Failed to allocate ${GPU_TYPE} within ${MAX_ALLOC_WAIT_SEC}s (${attempt} attempts)." >&2
        exit 42
      fi
      echo "[ALLOC:${GPU_TYPE}] Attempt ${attempt} (elapsed=${elapsed}s)..."
      ATTEMPT_ALLOC_TS="$(date +%s)"
      ALLOC_ATTEMPTED=1
      ALLOC_IN_PROGRESS_SESSION="${SESSION}"
      set +e
      COLAB_CLI_ASSIGN_RETRIES=0 timeout -k 5 "${COLAB_NEW_TIMEOUT_SEC}" "${COLAB}" new --session "${SESSION}" --gpu "${GPU_TYPE}" &
      ALLOC_PID=$!
      wait "${ALLOC_PID}"
      new_rc=$?
      ALLOC_PID=""
      set -e
      if [[ "${new_rc}" -eq 0 ]]; then
        CURRENT_SESSION="${SESSION}"
        ALLOC_IN_PROGRESS_SESSION=""
        SESSION_ALLOC_TS="${ATTEMPT_ALLOC_TS}"
        ALLOC_OK=1
        break
      fi
      if ! reconcile_uncertain_colab_new "${SESSION}" "${new_rc}" "${GPU_TYPE}"; then
        ALLOC_ATTEMPTED=0
        ALLOC_IN_PROGRESS_SESSION=""
        FINAL_RC=1
        exit 1
      fi
      ALLOC_ATTEMPTED=0
      ALLOC_IN_PROGRESS_SESSION=""
      sleep "${ALLOC_RETRY_SLEEP_SEC}"
    done
  fi

  if [[ "${ALLOC_OK}" -ne 1 ]]; then
    echo "[ALLOC:${GPU_TYPE}] Unavailable on Colab — trying next GPU tier."
    continue
  fi

  # Capture independent server-side endpoint handle immediately after allocation so stop/cleanup/CU-watchdog
  # can still unassign even if a later 401/404 prunes colab-cli's local session record!
  capture_session_endpoint "${SESSION}" "${SESSION_ENDPOINT_FILE}"

  # Start background CU budget + independent alloc-to-stop deadline watchdog IMMEDIATELY
  # after SUCCESSFUL GPU allocation (BEFORE uploads!). Redirected to WATCHDOG_LOG (never holds
  # parent pipes!) and stays ALIVE if stop confirmation fails until Active assignments: 0!
  SESSION_START_BALANCE="${CUR_BAL}"
  if [[ -z "${SESSION_ALLOC_TS}" ]]; then
    SESSION_ALLOC_TS="$(date +%s)"
  fi
  STOP_SENT_MARKER="${JOB_DIR}/.stop_sent_${SESSION}"
  rm -f "${STOP_SENT_MARKER}" "${STOP_SENT_MARKER}.tmp"
  (
    poll_fail_count=0
    while true; do
      if [[ ! -x "${COLAB}" ]]; then
        echo "[CU_WATCHDOG:${GPU_TYPE}] COLAB binary removed; exiting."
        exit 0
      fi
      if [[ -f "${STOP_CONFIRM_FAILED_MARKER}" ]]; then
        usage_out="$(timeout -k 5 "${COLAB_RPC_TIMEOUT_SEC}" "${COLAB}" usage 2>&1 || true)"
        sess_out="$(timeout -k 5 "${COLAB_RPC_TIMEOUT_SEC}" "${COLAB}" sessions 2>&1 || true)"
        active_line="$(echo "${usage_out}" | grep -E "Active assignments:" | head -n 1 || echo "Active assignments: unavailable")"
        bal_line="$(echo "${usage_out}" | grep -E "Current balance:" | head -n 1 || echo "Current balance: unavailable")"
        echo "[SURVIVING_WATCHDOG:${GPU_TYPE}] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${active_line} | ${bal_line}"
        if echo "${active_line}" | grep -Eq "Active assignments:[[:space:]]*0\b" && ! echo "${sess_out}" | grep -Eq '\[[?]\]'; then
          echo "[SURVIVING_WATCHDOG:${GPU_TYPE}] Confirmed Active assignments: 0; exiting cleanly."
          exit 0
        fi
        timeout -k 5 "${COLAB_RPC_TIMEOUT_SEC}" "${COLAB}" stop --session "${SESSION}" >/dev/null 2>&1 || true
        if [[ -f "${SESSION_ENDPOINT_FILE}" ]]; then
          surv_ep="$(tr -d '[:space:]' < "${SESSION_ENDPOINT_FILE}" 2>/dev/null || true)"
          if [[ -n "${surv_ep}" ]]; then
            unassign_colab_endpoint "${surv_ep}" "${COLAB_RPC_TIMEOUT_SEC}" >/dev/null 2>&1 || true
          fi
        fi
        sleep "${ORPHAN_WATCHDOG_POLL_SEC}"
        continue
      fi

      sleep "${WATCHDOG_POLL_SEC}"

      # Independent allocation-to-confirmed-stop wall-clock deadline (from SUCCESSFUL allocation)!
      if [[ "${ALLOC_TO_STOP_DEADLINE_SEC}" -gt 0 ]]; then
        alloc_elapsed=$(( $(date +%s) - SESSION_ALLOC_TS ))
        if [[ "${alloc_elapsed}" -ge "${ALLOC_TO_STOP_DEADLINE_SEC}" ]]; then
          echo "[CU_WATCHDOG:${GPU_TYPE}] Independent alloc-to-stop deadline reached (${alloc_elapsed}s >= ${ALLOC_TO_STOP_DEADLINE_SEC}s) — HARD_STOP!"
          printf "hard_stop_reason=alloc_to_stop_deadline_exceeded\nalloc_elapsed_sec=%s\n" "${alloc_elapsed}" > "${HARD_STOP_MARKER}"
          kill_running_exec
          if confirm_session_stopped "${SESSION}"; then
            printf "stop_confirmed=true\n" >> "${HARD_STOP_MARKER}"
            exit 0
          else
            printf "stop_confirmed=false\n" >> "${HARD_STOP_MARKER}"
            date -u +%Y-%m-%dT%H:%M:%SZ > "${STOP_CONFIRM_FAILED_MARKER}" || true
            kill_running_exec
            continue
          fi
        fi
      fi

      if ! bal="$(get_balance)"; then
        poll_fail_count=$((poll_fail_count + 1))
        echo "[CU_WATCHDOG:${GPU_TYPE}] $(date -u +%H:%M:%SZ) start=${TOTAL_START_BALANCE} cur=ERROR status=POLL_ERROR consecutive_failures=${poll_fail_count}/${WATCHDOG_MAX_POLL_FAILURES}"
        if [[ "${poll_fail_count}" -ge "${WATCHDOG_MAX_POLL_FAILURES}" ]]; then
          echo "[CU_WATCHDOG:${GPU_TYPE}] Balance poll errors reached ${poll_fail_count}/${WATCHDOG_MAX_POLL_FAILURES} — failing closed with HARD_STOP!"
          printf "hard_stop_reason=balance_poll_error\nconsecutive_failures=%s\n" "${poll_fail_count}" > "${HARD_STOP_MARKER}"
          kill_running_exec
          if confirm_session_stopped "${SESSION}"; then
            printf "stop_confirmed=true\n" >> "${HARD_STOP_MARKER}"
            exit 0
          else
            printf "stop_confirmed=false\n" >> "${HARD_STOP_MARKER}"
            date -u +%Y-%m-%dT%H:%M:%SZ > "${STOP_CONFIRM_FAILED_MARKER}" || true
            kill_running_exec
            continue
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
        "${RATE_MIN_ELAPSED_SEC}" \
        "${GRACEFUL_STOP_CU}" \
        "${HARD_STOP_CU}" <<'PY'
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
    graceful_cap,
    hard_cap,
) = (float(x) for x in sys.argv[1:13])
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
        graceful_cap,
        hard_cap,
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

hard_threshold = min(limit - hard_margin, hard_cap) if hard_cap > 0.0 else (limit - hard_margin)
graceful_threshold = (
    min(limit - effective_reserve, graceful_cap)
    if graceful_cap > 0.0
    else (limit - effective_reserve)
)

if spent >= hard_threshold:
    flag = "HARD_STOP"
elif spent >= graceful_threshold:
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
        echo "[CU_WATCHDOG:${GPU_TYPE}] $(date -u +%H:%M:%SZ) start=${TOTAL_START_BALANCE} cur=${bal} status=POLL_ERROR consecutive_failures=${poll_fail_count}/${WATCHDOG_MAX_POLL_FAILURES}"
        if [[ "${poll_fail_count}" -ge "${WATCHDOG_MAX_POLL_FAILURES}" ]]; then
          printf "hard_stop_reason=balance_calc_error\nconsecutive_failures=%s\n" "${poll_fail_count}" > "${HARD_STOP_MARKER}"
          kill_running_exec
          if confirm_session_stopped "${SESSION}"; then
            printf "stop_confirmed=true\n" >> "${HARD_STOP_MARKER}"
            exit 0
          else
            printf "stop_confirmed=false\n" >> "${HARD_STOP_MARKER}"
            date -u +%Y-%m-%dT%H:%M:%SZ > "${STOP_CONFIRM_FAILED_MARKER}" || true
            kill_running_exec
            continue
          fi
        fi
        continue
      fi

      poll_fail_count=0
      read -r spent_val rate_val res_val gap_val flag_val <<< "${status_line}"
      echo "[CU_WATCHDOG:${GPU_TYPE}] $(date -u +%H:%M:%SZ) start=${TOTAL_START_BALANCE} cur=${bal} spent=${spent_val}/${BUDGET_LIMIT_CU} CU rate=${rate_val}CU/hr reserve=${res_val}CU gap=${gap_val}CU status=${flag_val}"
      if [[ "${flag_val}" == "GRACEFUL_EXPORT_STOP" && ! -f "${STOP_SENT_MARKER}" ]]; then
        echo "[CU_WATCHDOG:${GPU_TYPE}] Reached graceful stop threshold (${spent_val}/${BUDGET_LIMIT_CU} CU, graceful_cap=${GRACEFUL_STOP_CU} CU, rate=${rate_val} CU/hr) — uploading stop signal with RPC timeout..."
        printf "stop_at_spent_cu=%s\nrate_cu_per_hr=%s\neffective_reserve_cu=%s\n" "${spent_val}" "${rate_val}" "${res_val}" > "${STOP_SENT_MARKER}.tmp"
        if run_colab_rpc "${COLAB_RPC_TIMEOUT_SEC}" upload --session "${SESSION}" "${STOP_SENT_MARKER}.tmp" "${STOP_FLAG_REMOTE}"; then
          mv "${STOP_SENT_MARKER}.tmp" "${STOP_SENT_MARKER}"
          echo "[CU_WATCHDOG:${GPU_TYPE}] Confirmed upload of ${STOP_FLAG_REMOTE}; marked ${STOP_SENT_MARKER}."
        else
          rm -f "${STOP_SENT_MARKER}.tmp"
          echo "[CU_WATCHDOG:${GPU_TYPE}] WARN: Failed/timed-out uploading ${STOP_FLAG_REMOTE}; will retry on next poll!"
        fi
      elif [[ "${flag_val}" == "HARD_STOP" ]]; then
        echo "[CU_WATCHDOG:${GPU_TYPE}] HARD_STOP ceiling reached (${spent_val} CU, hard_cap=${HARD_STOP_CU} CU) — terminating exec and stopping session ${SESSION} with confirmation!"
        printf "hard_stop_at_spent_cu=%s\n" "${spent_val}" > "${HARD_STOP_MARKER}"
        kill_running_exec
        if confirm_session_stopped "${SESSION}"; then
          printf "stop_confirmed=true\n" >> "${HARD_STOP_MARKER}"
          exit 0
        else
          printf "stop_confirmed=false\n" >> "${HARD_STOP_MARKER}"
          date -u +%Y-%m-%dT%H:%M:%SZ > "${STOP_CONFIRM_FAILED_MARKER}" || true
          kill_running_exec
          continue
        fi
      fi
    done
  ) </dev/null >> "${WATCHDOG_LOG}" 2>&1 &
  WATCHDOG_PID=$!

  echo "=== UPLOADING ${LAUNCHER_MODE^^} REPO, MANIFEST, DRIVER & SA KEY TO ${SESSION} ==="
  REPO_TAR_UPLOAD_LOCAL="${STAGE_C_TAR_LOCAL}"
  DRIVER_UPLOAD_PAIR="${STAGE_C_DRIVER_LOCAL}::/content/stage_c_driver.py"
  if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
    REPO_TAR_UPLOAD_LOCAL="${JOB_DIR}/capri_repo_C.tar.gz"
    DRIVER_UPLOAD_PAIR="${AR_DRIVER_LOCAL}::/content/colab_queue_driver.py"
  fi
  UPLOAD_FAILED=0
  for pair in \
    "${REPO_TAR_UPLOAD_LOCAL}::/content/capri_repo_C.tar.gz" \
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
    echo "ERROR: ${LAUNCHER_MODE} terminated by CU HARD_STOP during upload on ${GPU_TYPE} ($(tr '\n' ' ' < "${HARD_STOP_MARKER}")); marking FAILED." >&2
    stop_current_session "${GPU_TYPE}" || true
    publish_failed_status "cu_hard_stop_watchdog" "${GPU_TYPE}" "${TIER_STATUS_GCS_URI}"
    FINAL_RC=1
    break
  fi
  if [[ "${UPLOAD_FAILED}" -ne 0 ]]; then
    echo "ERROR: Upload to Colab session ${SESSION} failed on ${GPU_TYPE}; stopping session." >&2
    stop_current_session "${GPU_TYPE}" || true
    publish_failed_status "colab_upload_failed" "${GPU_TYPE}" "${TIER_STATUS_GCS_URI}"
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
  if [[ "${LAUNCHER_MODE}" == "stage_c" ]]; then
    COLAB_ENTRY="${ATTEMPT_STAGE_DIR}/${LOG_PREFIX}_colab_entry_${GPU_TYPE,,}.py"
  else
    COLAB_ENTRY="${JOB_DIR}/${LOG_PREFIX}_colab_entry_${GPU_TYPE,,}.py"
  fi
  if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
    cat > "${COLAB_ENTRY}" <<EOF
import os, subprocess, sys
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["CAPRI_GCS_ROOT"] = ${GCS_ROOT@Q}
cmd = [
    sys.executable,
    "/content/colab_queue_driver.py",
    "--gcs-root", ${GCS_ROOT@Q},
    "--stage-b-manifest", "/content/stage_B_manifest.json",
    "--status-gcs-uri", ${TIER_STATUS_GCS_URI@Q},
    "--round-id", ${AR_ROUND_ID@Q},
    "--expected-recipe-ids", ${AR_EXPECTED_RECIPE_IDS@Q},
    "--baseline-recipe-id", ${AR_BASELINE_RECIPE_ID@Q},
    "--baseline-replica-recipe-id", ${AR_BASELINE_REPLICA_RECIPE_ID@Q},
    "--expected-gpu-type", ${GPU_TYPE@Q},
    "--budget-limit-cu", "${REMAINING_BUDGET}",
    "--graceful-stop-cu", "${REMAINING_GRACEFUL}",
    "--est-trial-cu", "${AR_EST_TRIAL_CU}",
    "--stop-reserve-cu", "${AR_STOP_RESERVE_CU}",
    "--alloc-epoch-sec", "${SESSION_ALLOC_TS}",
    "--fixed-steps", "${AR_FIXED_STEPS}",
    "--trial-deadline-sec", "${AR_TRIAL_DEADLINE_SEC}",
    "--idle-timeout-sec", "${AR_IDLE_TIMEOUT_SEC}",
    "--poll-interval-sec", "${AR_POLL_INTERVAL_SEC}",
    "--stop-file", "${STOP_FLAG_REMOTE}",
]
if ${AR_NOISE_REPLICA_PAIRS@Q}:
    cmd.extend(["--noise-replica-pairs", ${AR_NOISE_REPLICA_PAIRS@Q}])
if ${AR_SPLITS_MANIFEST@Q}:
    cmd.extend(["--splits-manifest", ${AR_SPLITS_MANIFEST@Q}])
if ${AR_PRIVATE_GCS_PREFIX@Q}:
    cmd.extend(["--private-gcs-prefix", ${AR_PRIVATE_GCS_PREFIX@Q}])
proc = subprocess.Popen(
    cmd,
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
print(f"AR_QUEUE_DRIVER_EXIT_CODE={rc}", flush=True)
sys.exit(rc)
EOF
  else
    cat > "${COLAB_ENTRY}" <<EOF
import os, subprocess, sys, time
from pathlib import Path
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["CAPRI_GCS_ROOT"] = ${GCS_ROOT@Q}
cmd = [
    sys.executable,
    "/content/stage_c_driver.py",
    "--gcs-root", ${GCS_ROOT@Q},
    "--run-name", ${RUN_NAME@Q},
    "--config", ${SFT_CONFIG_REL@Q},
    "--train-uri", ${TRAIN_GCS_URI@Q},
    "--val-uri", ${VAL_GCS_URI@Q},
    "--export-subdir", ${EXPORT_SUBDIR@Q},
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
driver_out_path = Path("/content/stage_c_driver.out")
driver_pid_path = Path("/content/stage_c_driver.pid")
with driver_out_path.open("wb") as log_fh:
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
driver_pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
time.sleep(float("${DRIVER_LAUNCH_VERIFY_SEC}"))
rc_poll = proc.poll()
if rc_poll is not None:
    print(f"STAGE_C_DRIVER_EARLY_EXIT rc={rc_poll}", flush=True)
    tail = driver_out_path.read_text(encoding="utf-8", errors="ignore")[-4000:]
    if tail:
        print(tail, flush=True)
    sys.exit(rc_poll if rc_poll != 0 else 1)
print(f"STAGE_C_DRIVER_LAUNCHED pid={proc.pid}", flush=True)
sys.exit(0)
EOF
  fi

  if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then
    echo "=== EXECUTING ${LAUNCHER_MODE^^} DRIVER ON ${GPU_TYPE} (wall_timeout=${TIER_WALL_TIMEOUT_SEC}s, remaining_budget=${REMAINING_BUDGET} CU) ==="
    timeout -k 15 "${TIER_WALL_TIMEOUT_SEC}" "${COLAB}" exec --session "${SESSION}" --timeout "${TIER_WALL_TIMEOUT_SEC}" --file "${COLAB_ENTRY}" >> "${TIER_LOG}" 2>&1 &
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
      echo "ERROR: ${LAUNCHER_MODE} terminated by CU HARD_STOP on ${GPU_TYPE} ($(tr '\n' ' ' < "${HARD_STOP_MARKER}")); marking FAILED." >&2
      stop_current_session "${GPU_TYPE}" || true
      publish_failed_status "cu_hard_stop_watchdog" "${GPU_TYPE}" "${TIER_STATUS_GCS_URI}"
      FINAL_RC=1
      break
    fi

    # NEVER trust colab exec's return code alone!
    STATUS_PAIR="$(read_tier_status "${TIER_STATUS_GCS_URI}" "${TIER_LOG}")"
    DRIVER_STATUS="${STATUS_PAIR%% *}"
    DRIVER_RC="${STATUS_PAIR##* }"
  else
    # Stage C detached launch + GCS-driven monitoring (immune to Colab websocket drops!)
    # Authoritative status is STRICTLY TIER_STATUS_GCS_URI (attempt-specific); canonical
    # runs/<run>/stage_c_status.json is written ONLY by the launcher AFTER teardown & verification.
    GCS_LOG_URI="${GCS_ROOT}/logs/${RUN_NAME}.log"
    TIER_MONO_START="$(mono_now_sec)"
    TIER_MONO_DEADLINE=$(( TIER_MONO_START + TIER_WALL_TIMEOUT_SEC ))
    LAUNCH_EPOCH_TS="$(date +%s)"

    PRE_LOG_TO="${GCLOUD_RPC_TIMEOUT_SEC}"
    PRE_REM=$(( TIER_MONO_DEADLINE - $(mono_now_sec) ))
    if [[ "${PRE_REM}" -lt 1 ]]; then
      PRE_REM=1
    fi
    if [[ "${PRE_LOG_TO}" -gt "${PRE_REM}" ]]; then
      PRE_LOG_TO="${PRE_REM}"
    fi
    PRE_LOG_META="$(get_gcs_log_meta "${GCS_LOG_URI}" "${PRE_LOG_TO}")"
    read -r PRE_LOG_STATE PRE_LOG_SIZE PRE_LOG_MTIME PRE_LOG_GEN PRE_LOG_ISO <<< "${PRE_LOG_META}"
    PRE_LOG_SIG=""
    if [[ "${PRE_LOG_STATE}" == "OK" ]]; then
      PRE_LOG_SIG="${PRE_LOG_SIZE}:${PRE_LOG_MTIME}:${PRE_LOG_GEN}"
    fi

    PROBE_SCRIPT="${ATTEMPT_STAGE_DIR}/${LOG_PREFIX}_colab_probe_${GPU_TYPE,,}.py"
    cat > "${PROBE_SCRIPT}" <<'PYEOF'
import os, subprocess, time
from pathlib import Path

pid_p = Path("/content/stage_c_driver.pid")
out_p = Path("/content/stage_c_driver.out")
alive = False
reason = "missing"
pid_val = ""
if pid_p.is_file():
    pid_val = pid_p.read_text(encoding="utf-8", errors="ignore").strip()
    if pid_val.isdigit():
        pid_int = int(pid_val)
        proc_stat = Path(f"/proc/{pid_int}/stat")
        if proc_stat.is_file():
            try:
                raw_stat = proc_stat.read_text(encoding="utf-8", errors="ignore")
                rparen = raw_stat.rfind(")")
                state_char = raw_stat[rparen + 2 : rparen + 3] if rparen != -1 else ""
            except OSError:
                state_char = ""
            if state_char in ("Z", "X", "x"):
                alive = False
                reason = f"zombie_or_dead({state_char})"
            elif state_char:
                cmdline_p = Path(f"/proc/{pid_int}/cmdline")
                cmdline = ""
                try:
                    cmdline = cmdline_p.read_bytes().decode("utf-8", errors="ignore")
                except OSError:
                    cmdline = ""
                if not cmdline:
                    alive = False
                    reason = "empty_cmdline"
                else:
                    alive = True
                    reason = f"state({state_char})"
            else:
                alive = False
                reason = "unreadable_stat"
        else:
            # Fallback if /proc is unavailable: inspect ps stat and check for zombie ('Z')
            try:
                ps_res = subprocess.run(
                    ["ps", "-o", "stat=", "-p", str(pid_int)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                st_tok = ps_res.stdout.strip()
                if ps_res.returncode == 0 and st_tok and not st_tok.startswith(("Z", "X", "x")):
                    alive = True
                    reason = f"ps({st_tok})"
                elif st_tok.startswith(("Z", "X", "x")):
                    alive = False
                    reason = f"zombie_ps({st_tok})"
                else:
                    alive = False
                    reason = "not_running"
            except Exception:
                alive = False
                reason = "probe_check_error"
print(f"STAGE_C_PROBE={'ALIVE' if alive else 'EXITED'} reason={reason} pid={pid_val or 'missing'}", flush=True)
if out_p.is_file():
    try:
        out_age = max(0, int(time.time() - out_p.stat().st_mtime))
        print(f"STAGE_C_OUT_AGE={out_age}", flush=True)
    except OSError:
        pass
    lines = out_p.read_text(encoding="utf-8", errors="ignore").splitlines()[-5:]
    for ln in lines:
        print(f"STAGE_C_TAIL: {ln[:300]}", flush=True)
PYEOF

    LAUNCH_EFF_TIMEOUT="${COLAB_LAUNCH_TIMEOUT_SEC}"
    LAUNCH_REM=$(( TIER_MONO_DEADLINE - $(mono_now_sec) ))
    if [[ "${LAUNCH_REM}" -lt 1 ]]; then
      LAUNCH_REM=1
    fi
    if [[ "${LAUNCH_EFF_TIMEOUT}" -gt "${LAUNCH_REM}" ]]; then
      LAUNCH_EFF_TIMEOUT="${LAUNCH_REM}"
    fi
    echo "=== LAUNCHING STAGE_C DRIVER DETACHED ON ${GPU_TYPE} (launch_timeout=${LAUNCH_EFF_TIMEOUT}s, wall_timeout=${TIER_WALL_TIMEOUT_SEC}s, remaining_budget=${REMAINING_BUDGET} CU) ==="
    timeout -k 10 "${LAUNCH_EFF_TIMEOUT}" "${COLAB}" exec --session "${SESSION}" --timeout "${LAUNCH_EFF_TIMEOUT}" --file "${COLAB_ENTRY}" >> "${TIER_LOG}" 2>&1 &
    EXEC_PID=$!
    echo "${EXEC_PID}" > "${EXEC_PID_FILE}"
    set +e
    wait "${EXEC_PID}"
    EXEC_RC=$?
    set -e
    EXEC_PID=""
    rm -f "${EXEC_PID_FILE}"
    cat "${TIER_LOG}" >> "${OUT_LOG}"

    # Fail-closed immediately if CU HARD_STOP fired during launch!
    if [[ -f "${HARD_STOP_MARKER}" ]]; then
      echo "ERROR: ${LAUNCHER_MODE} terminated by CU HARD_STOP on ${GPU_TYPE} ($(tr '\n' ' ' < "${HARD_STOP_MARKER}")); stopping session then marking FAILED." >&2
      stop_current_session "${GPU_TYPE}" || true
      if [[ "${STOP_CONFIRM_FAILED}" -eq 0 ]]; then
        publish_failed_status "cu_hard_stop_watchdog" "${GPU_TYPE}" "${TIER_STATUS_GCS_URI}"
      fi
      FINAL_RC=1
      break
    fi

    echo "=== STAGE_C DETACHED LAUNCH RETURNED rc=${EXEC_RC}; MONITORING VIA GCS (poll=${STAGE_C_MONITOR_POLL_SEC}s, startup_stall=${STAGE_C_STARTUP_STALL_SEC}s, log_stale=${STAGE_C_LOG_STALE_SEC}s, confirm_reads=${STAGE_C_STALE_CONFIRM_READS}) ==="
    STALL_REASON=""
    DRIVER_STATUS="MISSING_STATUS"
    DRIVER_RC="1"
    LOG_SEEN=0
    LAST_LOG_SIG=""
    LAST_GOOD_LOG_SIZE="0"
    LAST_GOOD_LOG_MTIME="0"
    LAST_GOOD_LOG_GEN="none"
    LAST_GOOD_LOG_ISO="none"
    LAST_LOG_CHANGE_MONO="${TIER_MONO_START}"
    CONSEC_STALE_OK_READS=0
    CONSEC_MISSING_READS=0
    CONSEC_EXITED_NO_STATUS=0
    MONITOR_ITER=0
    LAUNCH_CONFIRMED=0
    if grep -q "STAGE_C_DRIVER_LAUNCHED" "${TIER_LOG}" 2>/dev/null; then
      LAUNCH_CONFIRMED=1
    fi
    LAUNCH_EARLY_EXIT=0
    if grep -q "STAGE_C_DRIVER_EARLY_EXIT" "${TIER_LOG}" 2>/dev/null; then
      LAUNCH_EARLY_EXIT=1
    fi
    LAUNCH_CONN_LOST=0
    if grep -Eqi "Connection was lost|Timed out|Timeout" "${TIER_LOG}" 2>/dev/null; then
      LAUNCH_CONN_LOST=1
    fi

    while true; do
      if [[ -f "${HARD_STOP_MARKER}" ]]; then
        break
      fi

      NOW_MONO="$(mono_now_sec)"
      REM_SEC=$(( TIER_MONO_DEADLINE - NOW_MONO ))
      if [[ "${REM_SEC}" -le 0 ]]; then
        echo "ERROR: Stage C monotonic wall deadline reached ($(( NOW_MONO - TIER_MONO_START ))s >= ${TIER_WALL_TIMEOUT_SEC}s)!" >&2
        STALL_REASON="wall_timeout_exceeded"
        break
      fi

      EFF_GCLOUD_TO="${GCLOUD_RPC_TIMEOUT_SEC}"
      if [[ "${EFF_GCLOUD_TO}" -gt "${REM_SEC}" ]]; then
        EFF_GCLOUD_TO="${REM_SEC}"
      fi
      STATUS_TRIPLE="$(read_stage_c_gcs_status "${TIER_STATUS_GCS_URI}" "${TIER_LOG}" "${EFF_GCLOUD_TO}")"
      read -r DRIVER_STATUS DRIVER_RC STATUS_SRC <<< "${STATUS_TRIPLE}"

      # Re-check monotonic deadline BEFORE accepting terminal status!
      NOW_MONO="$(mono_now_sec)"
      REM_SEC=$(( TIER_MONO_DEADLINE - NOW_MONO ))
      if [[ "${REM_SEC}" -le 0 ]]; then
        echo "ERROR: Stage C monotonic wall deadline elapsed during status poll ($(( NOW_MONO - TIER_MONO_START ))s >= ${TIER_WALL_TIMEOUT_SEC}s)!" >&2
        STALL_REASON="wall_timeout_exceeded"
        break
      fi

      case "${DRIVER_STATUS}" in
        DONE|FAILED|INCOMPLETE|FALLBACK_CHEAPER_GPU)
          echo "[GCS_MONITOR:${GPU_TYPE}] Authoritative tier status=${DRIVER_STATUS} rc=${DRIVER_RC} (source=${STATUS_SRC})."
          break
          ;;
      esac

      if [[ "${LAUNCH_EARLY_EXIT}" -eq 1 ]]; then
        echo "ERROR: Stage C driver exited immediately during launch; failing closed." >&2
        DRIVER_STATUS="FAILED"
        DRIVER_RC="1"
        break
      fi

      EFF_GCLOUD_TO="${GCLOUD_RPC_TIMEOUT_SEC}"
      if [[ "${EFF_GCLOUD_TO}" -gt "${REM_SEC}" ]]; then
        EFF_GCLOUD_TO="${REM_SEC}"
      fi
      LOG_META="$(get_gcs_log_meta "${GCS_LOG_URI}" "${EFF_GCLOUD_TO}")"
      read -r LOG_STATE LOG_SIZE LOG_MTIME LOG_GEN LOG_ISO <<< "${LOG_META}"
      NOW_MONO="$(mono_now_sec)"
      NOW_EPOCH="$(date +%s)"
      ELAPSED_MONO=$(( NOW_MONO - TIER_MONO_START ))
      REM_SEC=$(( TIER_MONO_DEADLINE - NOW_MONO ))
      if [[ "${REM_SEC}" -le 0 ]]; then
        echo "ERROR: Stage C monotonic wall deadline reached (${ELAPSED_MONO}s >= ${TIER_WALL_TIMEOUT_SEC}s)!" >&2
        STALL_REASON="wall_timeout_exceeded"
        break
      fi

      LOG_SIG=""
      if [[ "${LOG_STATE}" == "OK" ]]; then
        LOG_SIG="${LOG_SIZE}:${LOG_MTIME}:${LOG_GEN}"
      fi

      # Legacy silent-crash detection: colab exec exited 0 without launching detached driver,
      # without connection error, and with no GCS tier status or fresh log.
      if [[ "${MONITOR_ITER}" -eq 0 && "${EXEC_RC}" -eq 0 && "${LAUNCH_CONFIRMED}" -eq 0 && "${LAUNCH_CONN_LOST}" -eq 0 && "${DRIVER_STATUS}" == "MISSING_STATUS" && ( "${LOG_STATE}" != "OK" || ( -n "${PRE_LOG_SIG}" && "${LOG_SIG}" == "${PRE_LOG_SIG}" ) ) ]]; then
        echo "[GCS_MONITOR:${GPU_TYPE}] Launch exited rc=0 without STAGE_C_DRIVER_LAUNCHED or GCS status/log -> MISSING_STATUS."
        break
      fi

      # Resilient GCS log tracking:
      # - Before first log seen (LOG_SEEN=0): wait up to STAGE_C_STARTUP_STALL_SEC (30m) for first fresh log;
      #   ignore transient GCS errors; require STAGE_C_STALE_CONFIRM_READS non-error observations.
      # - After first log seen (LOG_SEEN=1): NEVER re-enter startup stall! Retain last good mtime/generation
      #   across transient GCS read errors; declare driver_stalled ONLY after STAGE_C_STALE_CONFIRM_READS
      #   consecutive successful reads confirm log has not updated for STAGE_C_LOG_STALE_SEC (25m).
      if [[ "${LOG_SEEN}" -eq 0 ]]; then
        IS_FRESH_LOG=0
        if [[ "${LOG_STATE}" == "OK" ]]; then
          if [[ -n "${PRE_LOG_SIG}" ]]; then
            if [[ "${LOG_SIG}" != "${PRE_LOG_SIG}" ]]; then
              IS_FRESH_LOG=1
            fi
          elif [[ "${PRE_LOG_STATE}" == "ERROR" && "${LOG_MTIME}" -lt $(( LAUNCH_EPOCH_TS - 30 )) ]]; then
            # Pre-launch read errored and existing object predates launch -> capture as baseline, wait for update
            PRE_LOG_SIG="${LOG_SIG}"
            IS_FRESH_LOG=0
          else
            IS_FRESH_LOG=1
          fi
        fi

        if [[ "${IS_FRESH_LOG}" -eq 1 ]]; then
          LOG_SEEN=1
          CONSEC_MISSING_READS=0
          LAST_LOG_SIG="${LOG_SIG}"
          LAST_GOOD_LOG_SIZE="${LOG_SIZE}"
          LAST_GOOD_LOG_MTIME="${LOG_MTIME}"
          LAST_GOOD_LOG_GEN="${LOG_GEN}"
          LAST_GOOD_LOG_ISO="${LOG_ISO}"
          LAST_LOG_CHANGE_MONO="${NOW_MONO}"
          LOG_AGE=$(( NOW_EPOCH - LAST_GOOD_LOG_MTIME ))
          if [[ "${LOG_AGE}" -ge "${STAGE_C_LOG_STALE_SEC}" ]]; then
            CONSEC_STALE_OK_READS=1
          else
            CONSEC_STALE_OK_READS=0
          fi
          echo "[GCS_MONITOR:${GPU_TYPE}] $(date -u +%H:%M:%SZ) status=${DRIVER_STATUS} log_seen=1 log_bytes=${LAST_GOOD_LOG_SIZE} gen=${LAST_GOOD_LOG_GEN} log_mtime=${LAST_GOOD_LOG_ISO} log_age=${LOG_AGE}s stale_reads=${CONSEC_STALE_OK_READS}/${STAGE_C_STALE_CONFIRM_READS} elapsed=${ELAPSED_MONO}s"
          if [[ "${CONSEC_STALE_OK_READS}" -ge "${STAGE_C_STALE_CONFIRM_READS}" ]]; then
            echo "ERROR: Stage C GCS log stale (log_age=${LOG_AGE}s >= ${STAGE_C_LOG_STALE_SEC}s, confirmed=${CONSEC_STALE_OK_READS}) -> driver_stalled!" >&2
            STALL_REASON="driver_stalled"
            break
          fi
        elif [[ "${LOG_STATE}" == "ERROR" ]]; then
          echo "[GCS_MONITOR:${GPU_TYPE}] $(date -u +%H:%M:%SZ) WARN: transient GCS log read error before first log seen; continuing (elapsed=${ELAPSED_MONO}s)."
        else
          CONSEC_MISSING_READS=$(( CONSEC_MISSING_READS + 1 ))
          echo "[GCS_MONITOR:${GPU_TYPE}] $(date -u +%H:%M:%SZ) status=${DRIVER_STATUS} log=pending missing_reads=${CONSEC_MISSING_READS}/${STAGE_C_STALE_CONFIRM_READS} elapsed=${ELAPSED_MONO}s/${STAGE_C_STARTUP_STALL_SEC}s"
          if [[ "${ELAPSED_MONO}" -ge "${STAGE_C_STARTUP_STALL_SEC}" && "${CONSEC_MISSING_READS}" -ge "${STAGE_C_STALE_CONFIRM_READS}" ]]; then
            echo "ERROR: Stage C GCS log ${GCS_LOG_URI} did not appear within ${STAGE_C_STARTUP_STALL_SEC}s (missing_reads=${CONSEC_MISSING_READS}) -> driver_stalled!" >&2
            STALL_REASON="driver_stalled"
            break
          fi
        fi
      else
        if [[ "${LOG_STATE}" == "OK" ]]; then
          if [[ "${LOG_SIG}" != "${LAST_LOG_SIG}" ]]; then
            LAST_LOG_SIG="${LOG_SIG}"
            LAST_GOOD_LOG_SIZE="${LOG_SIZE}"
            LAST_GOOD_LOG_MTIME="${LOG_MTIME}"
            LAST_GOOD_LOG_GEN="${LOG_GEN}"
            LAST_GOOD_LOG_ISO="${LOG_ISO}"
            LAST_LOG_CHANGE_MONO="${NOW_MONO}"
            CONSEC_STALE_OK_READS=0
          fi
          LOG_AGE=$(( NOW_EPOCH - LAST_GOOD_LOG_MTIME ))
          WALL_STALE=$(( NOW_MONO - LAST_LOG_CHANGE_MONO ))
          if [[ "${LOG_AGE}" -ge "${STAGE_C_LOG_STALE_SEC}" || "${WALL_STALE}" -ge "${STAGE_C_LOG_STALE_SEC}" ]]; then
            CONSEC_STALE_OK_READS=$(( CONSEC_STALE_OK_READS + 1 ))
          else
            CONSEC_STALE_OK_READS=0
          fi
          echo "[GCS_MONITOR:${GPU_TYPE}] $(date -u +%H:%M:%SZ) status=${DRIVER_STATUS} log_bytes=${LAST_GOOD_LOG_SIZE} gen=${LAST_GOOD_LOG_GEN} log_mtime=${LAST_GOOD_LOG_ISO} log_age=${LOG_AGE}s wall_stale=${WALL_STALE}s stale_reads=${CONSEC_STALE_OK_READS}/${STAGE_C_STALE_CONFIRM_READS} elapsed=${ELAPSED_MONO}s"
          if [[ "${CONSEC_STALE_OK_READS}" -ge "${STAGE_C_STALE_CONFIRM_READS}" ]]; then
            echo "ERROR: Stage C GCS log stale (log_age=${LOG_AGE}s, wall_stale=${WALL_STALE}s >= ${STAGE_C_LOG_STALE_SEC}s, confirmed=${CONSEC_STALE_OK_READS}) -> driver_stalled!" >&2
            STALL_REASON="driver_stalled"
            break
          fi
        else
          # Transient GCS read failure after log was already seen: retain last good mtime/generation and keep monitoring!
          echo "[GCS_MONITOR:${GPU_TYPE}] $(date -u +%H:%M:%SZ) WARN: transient GCS log read failure (state=${LOG_STATE}); retaining last_good gen=${LAST_GOOD_LOG_GEN} mtime=${LAST_GOOD_LOG_ISO} elapsed=${ELAPSED_MONO}s"
        fi
      fi

      # Optional short bounded diagnostic probe (single/repeated probe failure NEVER fails the run!)
      if [[ "${MONITOR_ITER}" -ge 1 ]]; then
        NOW_MONO="$(mono_now_sec)"
        REM_SEC=$(( TIER_MONO_DEADLINE - NOW_MONO ))
        if [[ "${REM_SEC}" -le 0 ]]; then
          echo "ERROR: Stage C monotonic wall deadline reached before probe!" >&2
          STALL_REASON="wall_timeout_exceeded"
          break
        fi
        EFF_PROBE_TO="${COLAB_PROBE_TIMEOUT_SEC}"
        if [[ "${EFF_PROBE_TO}" -gt "${REM_SEC}" ]]; then
          EFF_PROBE_TO="${REM_SEC}"
        fi
        PROBE_STATE="$(run_stage_c_liveness_probe "${SESSION}" "${PROBE_SCRIPT}" "${EFF_PROBE_TO}")"
        if [[ "${PROBE_STATE}" == "EXITED" ]]; then
          NOW_MONO="$(mono_now_sec)"
          REM_SEC=$(( TIER_MONO_DEADLINE - NOW_MONO ))
          if [[ "${REM_SEC}" -le 0 ]]; then
            STALL_REASON="wall_timeout_exceeded"
            break
          fi
          EFF_GCLOUD_TO="${GCLOUD_RPC_TIMEOUT_SEC}"
          if [[ "${EFF_GCLOUD_TO}" -gt "${REM_SEC}" ]]; then
            EFF_GCLOUD_TO="${REM_SEC}"
          fi
          STATUS_TRIPLE="$(read_stage_c_gcs_status "${TIER_STATUS_GCS_URI}" "${TIER_LOG}" "${EFF_GCLOUD_TO}")"
          read -r DRIVER_STATUS DRIVER_RC STATUS_SRC <<< "${STATUS_TRIPLE}"
          NOW_MONO="$(mono_now_sec)"
          REM_SEC=$(( TIER_MONO_DEADLINE - NOW_MONO ))
          if [[ "${REM_SEC}" -le 0 ]]; then
            echo "ERROR: Stage C monotonic wall deadline elapsed during post-exit status poll!" >&2
            STALL_REASON="wall_timeout_exceeded"
            break
          fi
          case "${DRIVER_STATUS}" in
            DONE|FAILED|INCOMPLETE|FALLBACK_CHEAPER_GPU)
              echo "[GCS_MONITOR:${GPU_TYPE}] Authoritative tier status=${DRIVER_STATUS} rc=${DRIVER_RC} observed after driver exit."
              break
              ;;
          esac
          CONSEC_EXITED_NO_STATUS=$(( CONSEC_EXITED_NO_STATUS + 1 ))
          if [[ "${CONSEC_EXITED_NO_STATUS}" -ge 2 ]]; then
            echo "ERROR: Stage C driver process exited/zombie (${CONSEC_EXITED_NO_STATUS} probes) with no terminal tier status -> driver_stalled!" >&2
            STALL_REASON="driver_stalled"
            break
          fi
        elif [[ "${PROBE_STATE}" == "ALIVE" ]]; then
          CONSEC_EXITED_NO_STATUS=0
        fi
      fi

      MONITOR_ITER=$(( MONITOR_ITER + 1 ))
      # Monotonic-deadline-bounded interruptible sleep (never overruns TIER_MONO_DEADLINE!)
      SLEEP_TARGET=$(( $(mono_now_sec) + STAGE_C_MONITOR_POLL_SEC ))
      if [[ "${SLEEP_TARGET}" -gt "${TIER_MONO_DEADLINE}" ]]; then
        SLEEP_TARGET="${TIER_MONO_DEADLINE}"
      fi
      while true; do
        if [[ -f "${HARD_STOP_MARKER}" ]]; then
          break
        fi
        NOW_MONO="$(mono_now_sec)"
        SLEEP_REM=$(( SLEEP_TARGET - NOW_MONO ))
        if [[ "${SLEEP_REM}" -le 0 ]]; then
          break
        fi
        STEP_S=2
        if [[ "${SLEEP_REM}" -lt "${STEP_S}" ]]; then
          STEP_S="${SLEEP_REM}"
        fi
        sleep "${STEP_S}"
      done
    done

    if [[ -f "${HARD_STOP_MARKER}" ]]; then
      echo "ERROR: ${LAUNCHER_MODE} terminated by CU HARD_STOP on ${GPU_TYPE} ($(tr '\n' ' ' < "${HARD_STOP_MARKER}")); stopping session then marking FAILED." >&2
      stop_current_session "${GPU_TYPE}" || true
      if [[ "${STOP_CONFIRM_FAILED}" -eq 0 ]]; then
        publish_failed_status "cu_hard_stop_watchdog" "${GPU_TYPE}" "${TIER_STATUS_GCS_URI}"
      fi
      FINAL_RC=1
      break
    fi

    if [[ -n "${STALL_REASON}" ]]; then
      echo "ERROR: Stage C terminated due to ${STALL_REASON} on ${GPU_TYPE}; stopping session FIRST, then publishing FAILED." >&2
      stop_current_session "${GPU_TYPE}" || true
      if [[ "${STOP_CONFIRM_FAILED}" -eq 0 ]]; then
        publish_failed_status "${STALL_REASON}" "${GPU_TYPE}" "${TIER_STATUS_GCS_URI}"
      fi
      FINAL_RC=1
      break
    fi
  fi

  echo "=== ${LAUNCHER_MODE^^} DRIVER ON ${GPU_TYPE} FINISHED: colab_exec_rc=${EXEC_RC} driver_status=${DRIVER_STATUS} driver_rc=${DRIVER_RC} ==="

  if [[ "${LAUNCHER_MODE}" != "autoresearch" && ( "${DRIVER_STATUS}" == "FALLBACK_CHEAPER_GPU" || "${DRIVER_RC}" == "43" ) && "${IS_LAST}" -eq 0 ]]; then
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
      echo "=== VERIFYING CURRENT-ROUND AUTORESEARCH round_summary.json (round=${AR_ROUND_ID}) ==="
      if verify_gcs_autoresearch_done "${TIER_STATUS_GCS_URI}" "${AR_ROUND_ID}" "${AR_EXPECTED_RECIPE_IDS}" "${GCS_ROOT}/autoresearch"; then
        FINAL_RC=0
        echo "=== AUTORESEARCH ROUND COMPLETED CLEANLY (DONE + verified round_summary.json + Active assignments: 0) ==="
      else
        FINAL_RC=1
        echo "ERROR: Autoresearch driver reported DONE, but current-round round_summary.json verification FAILED!" >&2
      fi
    else
      echo "=== VERIFYING GCS GGUF + SHA256SUMS AT ${EXPORT_GCS_URI} ==="
      if verify_gcs_export_sha256 "${EXPORT_GCS_URI}"; then
        publish_stage_c_canonical_status "${TIER_STATUS_GCS_URI}" "DONE" "0" "" "${GPU_TYPE}"
        FINAL_RC=0
        echo "=== STAGE C SUCCESSFULLY VERIFIED (DONE + GCS GGUF & SHA256SUMS MATCH) ==="
      else
        publish_stage_c_canonical_status "${TIER_STATUS_GCS_URI}" "FAILED" "1" "export_verification_failed" "${GPU_TYPE}"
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
    echo "ERROR: ${LAUNCHER_MODE} failed on ${GPU_TYPE} (driver_status=${DRIVER_STATUS}, driver_rc=${DRIVER_RC}, colab_exec_rc=${EXEC_RC})." >&2
    stop_current_session "${GPU_TYPE}" || true
    if [[ "${LAUNCHER_MODE}" == "stage_c" && "${STOP_CONFIRM_FAILED}" -eq 0 ]]; then
      if [[ "${DRIVER_STATUS}" == "INCOMPLETE" ]]; then
        publish_stage_c_canonical_status "${TIER_STATUS_GCS_URI}" "INCOMPLETE" "${FINAL_RC}" "" "${GPU_TYPE}"
      elif [[ "${DRIVER_STATUS}" == "FAILED" ]]; then
        publish_stage_c_canonical_status "${TIER_STATUS_GCS_URI}" "FAILED" "${FINAL_RC}" "" "${GPU_TYPE}"
      else
        publish_stage_c_canonical_status "${TIER_STATUS_GCS_URI}" "FAILED" "${FINAL_RC}" "${DRIVER_STATUS,,}" "${GPU_TYPE}"
      fi
    fi
    break
  fi
done

tail -n 30 "${OUT_LOG}" || true
exit "${FINAL_RC}"
