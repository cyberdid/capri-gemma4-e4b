#!/usr/bin/env bash
# Launch Capri Gemma 4 E4B training or GGUF export on Google Colab via `colab run`.
#
# Examples:
#   ./scripts/launch_colab.sh --stage smoke --run-name smoke-01
#   ./scripts/launch_colab.sh --stage sft --gpu A100 --run-name sft-v1 -- --epochs 3
#   ./scripts/launch_colab.sh --stage dpo --gpu A100 --run-name dpo-v1 -- --sft-adapter gs://.../adapter
#   ./scripts/launch_colab.sh --stage grpo --gpu A100 --run-name grpo-v1 -- --adapter-path gs://.../dpo_adapter
#   ./scripts/launch_colab.sh --stage export --gpu L4 --run-name v1 -- --adapter-path gs://.../grpo_adapter
#   ./scripts/launch_colab.sh --dry-run --stage smoke

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

STAGE="smoke"
GPU=""
RUN_NAME="capri-gemma4-e4b-$(date +%Y%m%d-%H%M%S)"
GCS_BUCKET="${CAPRI_GCS_BUCKET:-your-gcs-bucket}"
GCS_PREFIX="capri-gemma4-e4b"
BASE_MODEL="google/gemma-4-E4B-it"
TIMEOUT_SEC="14400"
HIGH_MEM=0
SKIP_GCS_UPLOAD=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: launch_colab.sh [OPTIONS] [-- EXTRA_TRAIN_ARGS...]

Options:
  --stage <smoke|sft|dpo|grpo|export>  Pipeline stage (default: smoke)
  --gpu <L4|A100|H100|T4>              Override Colab GPU (default: L4 for smoke/export, A100 for sft/dpo/grpo)
  --run-name <name>                    Run identifier (default: capri-gemma4-e4b-<timestamp>)
  --gcs-bucket <bucket>                GCS bucket name (default: $CAPRI_GCS_BUCKET or your-gcs-bucket)
  --base-model <hf_id>                 Base HF model ID (default: google/gemma-4-E4B-it)
  --timeout <seconds>                  Colab execution timeout in seconds (default: 14400)
  --high-mem                           Request Colab high-RAM shape (A100/T4)
  --skip-gcs-upload                    Disable GCS upload/sync (local/Drive-only runs; skips GCP_SA_KEY_B64 check)
  --dry-run                            Print resolved colab command & estimated CU without launching a VM
  -h, --help                           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE="${2:?Missing value for --stage}"
      shift 2
      ;;
    --gpu)
      GPU="${2:?Missing value for --gpu}"
      shift 2
      ;;
    --run-name)
      RUN_NAME="${2:?Missing value for --run-name}"
      shift 2
      ;;
    --gcs-bucket)
      GCS_BUCKET="${2:?Missing value for --gcs-bucket}"
      shift 2
      ;;
    --base-model)
      BASE_MODEL="${2:?Missing value for --base-model}"
      shift 2
      ;;
    --timeout)
      TIMEOUT_SEC="${2:?Missing value for --timeout}"
      shift 2
      ;;
    --high-mem)
      HIGH_MEM=1
      shift
      ;;
    --skip-gcs-upload)
      SKIP_GCS_UPLOAD=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${STAGE}" in
  smoke)
    TARGET_SCRIPT="${PROJECT_DIR}/train/train_sft_qlora.py"
    DEFAULT_GPU="L4"
    STAGE_DEFAULT_ARGS=(--max-steps 20 --logging-steps 2 --save-steps 20)
    ;;
  sft)
    TARGET_SCRIPT="${PROJECT_DIR}/train/train_sft_qlora.py"
    DEFAULT_GPU="A100"
    STAGE_DEFAULT_ARGS=()
    ;;
  dpo)
    TARGET_SCRIPT="${PROJECT_DIR}/train/train_dpo.py"
    DEFAULT_GPU="A100"
    STAGE_DEFAULT_ARGS=()
    ;;
  grpo)
    TARGET_SCRIPT="${PROJECT_DIR}/train/train_grpo_sandbox.py"
    DEFAULT_GPU="A100"
    STAGE_DEFAULT_ARGS=()
    ;;
  export)
    TARGET_SCRIPT="${PROJECT_DIR}/train/export_gguf.py"
    DEFAULT_GPU="L4"
    STAGE_DEFAULT_ARGS=()
    ;;
  *)
    echo "ERROR: Unsupported --stage '${STAGE}'. Expected smoke|sft|dpo|grpo|export." >&2
    exit 2
    ;;
esac

if [[ -z "${GPU}" ]]; then
  GPU="${DEFAULT_GPU}"
fi

case "${GPU}" in
  T4)
    EST_CU_PER_HR="1.96"
    ;;
  L4)
    EST_CU_PER_HR="4.82"
    ;;
  A100)
    EST_CU_PER_HR="13.08"
    ;;
  H100)
    EST_CU_PER_HR="25.00"
    ;;
  *)
    echo "ERROR: Unsupported --gpu '${GPU}'. Expected L4|A100|H100|T4." >&2
    exit 2
    ;;
esac

EST_MAX_CU="$(awk -v rate="${EST_CU_PER_HR}" -v sec="${TIMEOUT_SEC}" 'BEGIN { printf "%.2f", rate * (sec / 3600.0) }')"

if [[ ! -f "${TARGET_SCRIPT}" ]]; then
  echo "ERROR: Target script not found: ${TARGET_SCRIPT}" >&2
  exit 1
fi

GCS_URI="gs://${GCS_BUCKET}/${GCS_PREFIX}/${RUN_NAME}"
if [[ "${STAGE}" == "export" ]]; then
  GCS_URI="gs://${GCS_BUCKET}/${GCS_PREFIX}/exports/${RUN_NAME}"
fi

SESSION_NAME="capri-${STAGE}-${RUN_NAME//[^a-zA-Z0-9_-]/-}"
SESSION_NAME="${SESSION_NAME:0:48}"

COLAB_CMD=(
  colab run
  --session "${SESSION_NAME}"
  --gpu "${GPU}"
  --timeout "${TIMEOUT_SEC}"
)

if [[ "${HIGH_MEM}" -eq 1 ]]; then
  COLAB_CMD+=(--high-mem)
fi

if [[ -n "${HF_TOKEN:-}" ]]; then
  COLAB_CMD+=(--env "HF_TOKEN=${HF_TOKEN}")
fi

if [[ "${SKIP_GCS_UPLOAD}" -eq 0 && -n "${GCP_SA_KEY_B64:-}" ]]; then
  COLAB_CMD+=(--env "GCP_SA_KEY_B64=${GCP_SA_KEY_B64}")
fi

SCRIPT_ARGS=(
  --base-model "${BASE_MODEL}"
  --run-name "${RUN_NAME}"
)
if [[ "${SKIP_GCS_UPLOAD}" -eq 1 ]]; then
  if [[ "${STAGE}" == "export" ]]; then
    SCRIPT_ARGS+=(--skip-gcs-upload)
  fi
else
  SCRIPT_ARGS+=(--gcs-uri "${GCS_URI}")
fi
if [[ ${#STAGE_DEFAULT_ARGS[@]} -gt 0 ]]; then
  SCRIPT_ARGS+=("${STAGE_DEFAULT_ARGS[@]}")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  SCRIPT_ARGS+=("${EXTRA_ARGS[@]}")
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[DRY-RUN] stage=${STAGE} gpu=${GPU} (default_gpu=${DEFAULT_GPU}) session=${SESSION_NAME}"
  echo "[DRY-RUN] estimated_cu_rate=${EST_CU_PER_HR} CU/hr (max_timeout=${TIMEOUT_SEC}s -> up to ~${EST_MAX_CU} CU)"
  echo "[DRY-RUN] target_script=${TARGET_SCRIPT}"
  if [[ "${SKIP_GCS_UPLOAD}" -eq 1 ]]; then
    echo "[DRY-RUN] gcs_sync=disabled (--skip-gcs-upload)"
  else
    echo "[DRY-RUN] gcs_uri=${GCS_URI}"
  fi
  echo "[DRY-RUN] command: colab run --session ${SESSION_NAME} --gpu ${GPU} --timeout ${TIMEOUT_SEC} <bootstrap.py> ${SCRIPT_ARGS[*]}"
  exit 0
fi

if [[ "${SKIP_GCS_UPLOAD}" -eq 0 && -z "${GCP_SA_KEY_B64:-}" ]]; then
  echo "ERROR: GCP_SA_KEY_B64 is unset while GCS sync is enabled." >&2
  echo "Set GCP_SA_KEY_B64 (base64-encoded service account JSON) or pass --skip-gcs-upload for local/Drive-only runs." >&2
  exit 1
fi

if ! command -v colab >/dev/null 2>&1; then
  echo "ERROR: 'colab' CLI not found on PATH." >&2
  exit 1
fi

TMP_BOOTSTRAP="$(mktemp -t capri_colab_runner_XXXXXX.py)"

cleanup() {
  local exit_code=$?
  rm -f "${TMP_BOOTSTRAP}"
  # Explicit best-effort teardown so zero Compute Units are ever leaked idle
  if command -v colab >/dev/null 2>&1; then
    colab stop --session "${SESSION_NAME}" >/dev/null 2>&1 || true
  fi
  exit "${exit_code}"
}
trap cleanup EXIT INT TERM

TARGET_B64="$(base64 -w 0 "${TARGET_SCRIPT}")"
CONTRACTS_B64=""
if [[ -f "${PROJECT_DIR}/contracts/b12_tools.json" ]]; then
  CONTRACTS_B64="$(base64 -w 0 "${PROJECT_DIR}/contracts/b12_tools.json")"
fi
TARGET_BASENAME="$(basename "${TARGET_SCRIPT}")"

cat > "${TMP_BOOTSTRAP}" <<PYEOF
#!/usr/bin/env python3
"""Ephemeral Colab VM bootstrap generated by launch_colab.sh."""
import base64
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORK_DIR = Path("/content/capri_work")
TRAIN_DIR = WORK_DIR / "train"
CONTRACTS_DIR = WORK_DIR / "contracts"
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
CONTRACTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_B64 = "${TARGET_B64}"
CONTRACTS_B64 = "${CONTRACTS_B64}"
TARGET_SCRIPT = TRAIN_DIR / "${TARGET_BASENAME}"
TARGET_SCRIPT.write_bytes(base64.b64decode(TARGET_B64))
if CONTRACTS_B64:
    (CONTRACTS_DIR / "b12_tools.json").write_bytes(base64.b64decode(CONTRACTS_B64))

print("[COLAB] Checking GPU allocation...")
subprocess.run(["nvidia-smi"], check=False)

PKGS = [
    "transformers>=5.5.0",
    "huggingface-hub>=1.0.0",
    "peft>=0.19.0",
    "trl>=0.20.0",
    "bitsandbytes>=0.45.0",
    "accelerate>=1.4.0",
    "datasets>=3.0.0",
    "pydantic>=2.9.0",
    "jinja2>=3.1.0",
    "sentencepiece",
    "protobuf",
    "packaging",
]
print("[COLAB] Installing ML packages (transformers>=5.5.0, huggingface-hub>=1.0.0, peft>=0.19.0, trl>=0.20.0)...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *PKGS], check=True)

# Configure HuggingFace token via huggingface_hub>=1.0 Python API
hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    from huggingface_hub import login
    login(token=hf_token, add_to_git_credential=False)

# Configure GCS authentication (service account env or Colab user ADC)
sa_b64 = os.environ.get("GCP_SA_KEY_B64")
if sa_b64:
    sa_path = WORK_DIR / "gcp_sa.json"
    sa_path.write_bytes(base64.b64decode(sa_b64))
    os.chmod(sa_path, 0o600)
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(sa_path)
    if shutil.which("gcloud"):
        subprocess.run(["gcloud", "auth", "activate-service-account", "--key-file", str(sa_path)], check=True)
else:
    try:
        from google.colab import auth as colab_auth  # type: ignore[import-not-found]
        colab_auth.authenticate_user()
    except Exception as exc:
        print(f"[COLAB] Skipping interactive google.colab.auth ({exc}); relying on existing gcloud/ADC.")

cmd = [sys.executable, str(TARGET_SCRIPT), *sys.argv[1:]]
print(f"[COLAB] Executing: {' '.join(cmd)}")
env = os.environ.copy()
env["PYTHONPATH"] = f"{WORK_DIR}:{env.get('PYTHONPATH', '')}"
proc = subprocess.run(cmd, cwd=str(WORK_DIR), env=env, check=False)
sys.exit(proc.returncode)
PYEOF

echo "[LAUNCH] Starting stage=${STAGE} on Colab GPU=${GPU} (session=${SESSION_NAME})..."
"${COLAB_CMD[@]}" "${TMP_BOOTSTRAP}" "${SCRIPT_ARGS[@]}"
echo "[LAUNCH] Completed stage=${STAGE}; releasing Colab session ${SESSION_NAME}."
