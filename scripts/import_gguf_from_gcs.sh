#!/usr/bin/env bash
set -euo pipefail

# Download an exported Capri Gemma 4 E4B GGUF bundle from GCS into a fresh private
# staging directory, enforce the strict 5-file allowlist, verify `sha256sum --strict -c`,
# and import it into local Ollama via scripts/import_to_ollama.py.
#
# NOTE: Runs local Ollama + GPU inference (during smoke tests unless --skip-smoke
# or --dry-run is passed). Execute manually only when you want to use local GPU.
#
# Example:
#   CAPRI_GCS_ROOT="gs://<your-bucket>/capri-gemma4-e4b" \
#   CAPRI_RUN_NAME="capri-sft-v1-e2" \
#   CAPRI_OLLAMA_TAG="sft-v1-e2-q4km" \
#   CAPRI_ASSET_ROOT="/data/b12" \
#     ./scripts/import_gguf_from_gcs.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GCS_ROOT="${CAPRI_GCS_ROOT:-gs://your-gcs-bucket/capri-gemma4-e4b}"
RUN_NAME="${CAPRI_RUN_NAME:-capri-sft-v1}"
OLLAMA_TAG="${CAPRI_OLLAMA_TAG:-sft-v1-q4km}"
ASSET_ROOT="${CAPRI_ASSET_ROOT:-${HOME}/.local/share/b12}"
DOWNLOAD_DIR="${CAPRI_DOWNLOAD_DIR:-${ASSET_ROOT}/downloads/${RUN_NAME}}"
PROFILE_OUT="${CAPRI_PROFILE_OUT:-${REPO_ROOT}/deploy/capri-gemma4-e4b-${OLLAMA_TAG}.json}"
EXPECTED_SHA256SUMS="${CAPRI_EXPECTED_SHA256SUMS:-}"

if [[ "${GCS_ROOT}" == *"your-gcs-bucket"* ]]; then
  echo "ERROR: Set CAPRI_GCS_ROOT to your real gs:// bucket prefix (e.g. gs://<bucket>/capri-gemma4-e4b)." >&2
  exit 1
fi

# Inspect extra args BEFORE any GCS call:
# - Refuse overriding verified --gguf / --tokenizer-dir / --asset-root / --profile-out / --tag
# - Handle --dry-run offline without touching GCS or writing any profile!
DRY_RUN=0
PASS_ARGS=()
for arg in "$@"; do
  case "${arg}" in
    --gguf|--gguf=*|--tokenizer-dir|--tokenizer-dir=*|--asset-root|--asset-root=*|--profile-out|--profile-out=*|--tag|--tag=*)
      echo "ERROR: Refusing override of verified wrapper flag '${arg}' via extra args; set CAPRI_* env vars instead." >&2
      exit 2
      ;;
    --dry-run)
      DRY_RUN=1
      ;;
    *)
      PASS_ARGS+=("${arg}")
      ;;
  esac
done

GCS_EXPORT_URI="${GCS_ROOT%/}/exports/${RUN_NAME}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "=== DRY RUN: GCS-to-Ollama Verified Import Plan (no GCS download, no profile write) ==="
  echo "  GCS export URI: ${GCS_EXPORT_URI}"
  echo "  Download dir:   ${DOWNLOAD_DIR}"
  echo "  Asset root:     ${ASSET_ROOT}"
  echo "  Ollama tag:     ${OLLAMA_TAG}"
  echo "  Profile out:    ${PROFILE_OUT}"
  echo "  Allowlist (5):  <run>.gguf, Modelfile, tokenizer/chat_template.jinja, tokenizer/tokenizer.json, tokenizer/tokenizer_config.json"
  echo "  Verification:   private staging dir (0700) + sha256sum --strict -c SHA256SUMS"
  exit 0
fi

if ! command -v gcloud >/dev/null 2>&1; then
  echo "ERROR: gcloud CLI not found on PATH." >&2
  exit 1
fi
if ! command -v sha256sum >/dev/null 2>&1; then
  echo "ERROR: sha256sum not found on PATH." >&2
  exit 1
fi

DOWNLOAD_PARENT="$(dirname "${DOWNLOAD_DIR}")"
mkdir -p "${DOWNLOAD_PARENT}"
STAGING_DIR="$(mktemp -d "${DOWNLOAD_PARENT}/.$(basename "${DOWNLOAD_DIR}").staging.XXXXXX")"
chmod 0700 "${STAGING_DIR}"

cleanup_staging() {
  if [[ -n "${STAGING_DIR:-}" && -d "${STAGING_DIR}" ]]; then
    rm -rf "${STAGING_DIR}"
  fi
}
trap cleanup_staging EXIT INT TERM

echo "=== 1. Fetching SHA256SUMS into fresh private staging dir ${STAGING_DIR} ==="
gcloud storage cp "${GCS_EXPORT_URI}/SHA256SUMS" "${STAGING_DIR}/SHA256SUMS"

# Validate strict 5-file allowlist BEFORE downloading a single artifact!
VALIDATED_MANIFEST="$(python3 - "${STAGING_DIR}/SHA256SUMS" "${EXPECTED_SHA256SUMS}" <<'PY'
import re, sys
from pathlib import Path

sums_path = Path(sys.argv[1])
trusted_path = Path(sys.argv[2]) if sys.argv[2] else None

REQUIRED_FIXED = {
    "Modelfile",
    "tokenizer/chat_template.jinja",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
}
GGUF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.gguf$")
SHA_RE = re.compile(r"^[a-f0-9]{64}$")

def parse_sums(p: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"{p}:{line_no}: malformed SHA256SUMS line: {raw!r}")
        digest, rel = parts[0].strip(), parts[1].strip()
        if not SHA_RE.fullmatch(digest):
            raise ValueError(f"{p}:{line_no}: invalid SHA-256 digest: {digest!r}")
        if rel.startswith("/") or "\\" in rel or ".." in rel.split("/"):
            raise ValueError(f"{p}:{line_no}: unsafe relative path rejected: {rel!r}")
        if rel in entries:
            raise ValueError(f"{p}:{line_no}: duplicate entry rejected: {rel!r}")
        entries[rel] = digest
    return entries

entries = parse_sums(sums_path)
if len(entries) != 5:
    raise SystemExit(f"ERROR: SHA256SUMS must contain EXACTLY 5 allowlisted files, got {len(entries)}: {sorted(entries)}")

missing_fixed = REQUIRED_FIXED - set(entries.keys())
if missing_fixed:
    raise SystemExit(f"ERROR: SHA256SUMS missing required bundle files: {sorted(missing_fixed)}")

remaining = sorted(set(entries.keys()) - REQUIRED_FIXED)
if len(remaining) != 1 or not GGUF_RE.fullmatch(remaining[0]):
    raise SystemExit(f"ERROR: SHA256SUMS must contain exactly 1 safe root-level .gguf file, got: {remaining}")
gguf_name = remaining[0]

if trusted_path is not None:
    if not trusted_path.is_file():
        raise SystemExit(f"ERROR: CAPRI_EXPECTED_SHA256SUMS file not found: {trusted_path}")
    trusted = parse_sums(trusted_path)
    if trusted != entries:
        raise SystemExit("ERROR: GCS SHA256SUMS does not match trusted CAPRI_EXPECTED_SHA256SUMS!")

# Emit normalized lines: `<sha256> <rel_path>` with GGUF first
ordered = [gguf_name, "Modelfile", "tokenizer/chat_template.jinja", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]
for rel in ordered:
    print(f"{entries[rel]} {rel}")
PY
)"

mkdir -p "${STAGING_DIR}/tokenizer"
GGUF_REL=""
while read -r expected_sha rel_path; do
  [[ -z "${expected_sha}" || -z "${rel_path}" ]] && continue
  if [[ "${rel_path}" == *.gguf ]]; then
    GGUF_REL="${rel_path}"
  fi
  dest_path="${STAGING_DIR}/${rel_path}"
  if [[ -L "${dest_path}" || -L "$(dirname "${dest_path}")" ]]; then
    echo "ERROR: Unexpected symlink in staging path: ${dest_path}" >&2
    exit 1
  fi
  echo "[DOWNLOAD] ${rel_path}"
  gcloud storage cp "${GCS_EXPORT_URI}/${rel_path}" "${dest_path}"
done <<< "${VALIDATED_MANIFEST}"

echo "=== 2. Verifying all 5 allowlisted files with sha256sum --strict -c ==="
(
  cd "${STAGING_DIR}"
  sha256sum --strict -c SHA256SUMS
)

if [[ -z "${GGUF_REL}" || ! -f "${STAGING_DIR}/${GGUF_REL}" ]]; then
  echo "ERROR: Could not locate verified .gguf file in staging dir ${STAGING_DIR}" >&2
  exit 1
fi

echo "=== 3. Promoting verified staging bundle -> ${DOWNLOAD_DIR} ==="
BACKUP_DIR=""
if [[ -e "${DOWNLOAD_DIR}" ]]; then
  BACKUP_DIR="${DOWNLOAD_DIR%/}.old.$$"
  mv "${DOWNLOAD_DIR}" "${BACKUP_DIR}"
fi
mv "${STAGING_DIR}" "${DOWNLOAD_DIR}"
STAGING_DIR=""
if [[ -n "${BACKUP_DIR}" && -e "${BACKUP_DIR}" ]]; then
  rm -rf "${BACKUP_DIR}"
fi

echo "=== 4. Importing verified GGUF into local Ollama & publishing B-12 profile after smoke ==="
echo "  GGUF:          ${DOWNLOAD_DIR}/${GGUF_REL}"
echo "  Tokenizer dir: ${DOWNLOAD_DIR}/tokenizer"
echo "  Tag:           ${OLLAMA_TAG}"
echo "  Profile out:   ${PROFILE_OUT}"

cd "${REPO_ROOT}"
EXTRA_IMPORT_ARGS=(--modelfile "${DOWNLOAD_DIR}/Modelfile")
if [[ -n "${CAPRI_CONFIG:-}" ]]; then
  EXTRA_IMPORT_ARGS+=(--config "${CAPRI_CONFIG}")
fi
exec uv run python scripts/import_to_ollama.py \
  --gguf "${DOWNLOAD_DIR}/${GGUF_REL}" \
  --tokenizer-dir "${DOWNLOAD_DIR}/tokenizer" \
  --tag "${OLLAMA_TAG}" \
  --asset-root "${ASSET_ROOT}" \
  --profile-out "${PROFILE_OUT}" \
  "${EXTRA_IMPORT_ARGS[@]}" \
  "${PASS_ARGS[@]}"
