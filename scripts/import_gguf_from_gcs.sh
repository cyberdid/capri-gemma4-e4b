#!/usr/bin/env bash
set -euo pipefail

# Download an exported Capri Gemma 4 E4B GGUF bundle from GCS, verify SHA256SUMS
# byte-for-byte, and import it into local Ollama via scripts/import_to_ollama.py.
#
# NOTE: Runs local Ollama + GPU inference (during smoke tests unless --skip-smoke
# or --dry-run is passed). Execute manually only when you want to use local GPU.
#
# Example:
#   CAPRI_GCS_ROOT="gs://<your-bucket>/capri-gemma4-e4b" \
#   CAPRI_RUN_NAME="capri-sft-v1" \
#   CAPRI_OLLAMA_TAG="sft-v1-q4km" \
#     ./scripts/import_gguf_from_gcs.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GCS_ROOT="${CAPRI_GCS_ROOT:-gs://your-gcs-bucket/capri-gemma4-e4b}"
RUN_NAME="${CAPRI_RUN_NAME:-capri-sft-v1}"
OLLAMA_TAG="${CAPRI_OLLAMA_TAG:-sft-v1-q4km}"
ASSET_ROOT="${CAPRI_ASSET_ROOT:-${HOME}/.local/share/b12}"
DOWNLOAD_DIR="${CAPRI_DOWNLOAD_DIR:-${ASSET_ROOT}/downloads/${RUN_NAME}}"
PROFILE_OUT="${CAPRI_PROFILE_OUT:-${REPO_ROOT}/deploy/capri-gemma4-e4b-${OLLAMA_TAG}.json}"

if [[ "${GCS_ROOT}" == *"your-gcs-bucket"* ]]; then
  echo "ERROR: Set CAPRI_GCS_ROOT to your real gs:// bucket prefix (e.g. gs://<bucket>/capri-gemma4-e4b)." >&2
  exit 1
fi

if ! command -v gcloud >/dev/null 2>&1; then
  echo "ERROR: gcloud CLI not found on PATH." >&2
  exit 1
fi

if ! command -v sha256sum >/dev/null 2>&1; then
  echo "ERROR: sha256sum not found on PATH." >&2
  exit 1
fi

GCS_EXPORT_URI="${GCS_ROOT%/}/exports/${RUN_NAME}"
mkdir -p "${DOWNLOAD_DIR}/tokenizer"

echo "=== 1. Downloading export bundle from ${GCS_EXPORT_URI} -> ${DOWNLOAD_DIR} ==="
gcloud storage cp "${GCS_EXPORT_URI}/SHA256SUMS" "${DOWNLOAD_DIR}/SHA256SUMS"

# Download every artifact listed in SHA256SUMS (plus export_manifest.json if present)
while read -r expected_sha rel_path; do
  [[ -z "${expected_sha}" || -z "${rel_path}" ]] && continue
  dest_path="${DOWNLOAD_DIR}/${rel_path}"
  mkdir -p "$(dirname "${dest_path}")"
  if [[ -f "${dest_path}" ]]; then
    actual_sha="$(sha256sum "${dest_path}" | awk '{print $1}')"
    if [[ "${actual_sha}" == "${expected_sha}" ]]; then
      echo "[SKIP_VERIFIED] ${rel_path} already present with matching SHA-256"
      continue
    fi
  fi
  echo "[DOWNLOAD] ${rel_path}"
  gcloud storage cp "${GCS_EXPORT_URI}/${rel_path}" "${dest_path}"
done < "${DOWNLOAD_DIR}/SHA256SUMS"

gcloud storage cp "${GCS_EXPORT_URI}/export_manifest.json" "${DOWNLOAD_DIR}/export_manifest.json" 2>/dev/null || true

echo "=== 2. Verifying SHA256SUMS byte-for-byte ==="
(
  cd "${DOWNLOAD_DIR}"
  sha256sum -c SHA256SUMS
)

GGUF_REL="$(awk '$2 ~ /\.gguf$/ {print $2; exit}' "${DOWNLOAD_DIR}/SHA256SUMS")"
if [[ -z "${GGUF_REL}" || ! -f "${DOWNLOAD_DIR}/${GGUF_REL}" ]]; then
  echo "ERROR: Could not locate verified .gguf file from SHA256SUMS in ${DOWNLOAD_DIR}" >&2
  exit 1
fi

echo "=== 3. Importing verified GGUF into Ollama & writing B-12 profile ==="
echo "  GGUF:          ${DOWNLOAD_DIR}/${GGUF_REL}"
echo "  Tokenizer dir: ${DOWNLOAD_DIR}/tokenizer"
echo "  Tag:           ${OLLAMA_TAG}"
echo "  Profile out:   ${PROFILE_OUT}"

cd "${REPO_ROOT}"
exec uv run python scripts/import_to_ollama.py \
  --gguf "${DOWNLOAD_DIR}/${GGUF_REL}" \
  --tokenizer-dir "${DOWNLOAD_DIR}/tokenizer" \
  --tag "${OLLAMA_TAG}" \
  --asset-root "${ASSET_ROOT}" \
  --profile-out "${PROFILE_OUT}" \
  "$@"
