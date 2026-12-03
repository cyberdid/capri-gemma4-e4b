#!/usr/bin/env bash
set -euo pipefail

# Stage B CPU finalization wrapper (DO NOT run until Stage B completes on Colab!)
# Usage:
#   CAPRI_GCS_ROOT="gs://<bucket>/capri-gemma4-e4b" \
#   CAPRI_QUOTAS_JSON="../overseer/pilot/stage_B_quotas.json" \
#   bash scripts/finalize_stage_B.sh [--open-jsonl path/to/open_anchor.jsonl] [extra args...]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

GCS_ROOT="${CAPRI_GCS_ROOT:-gs://your-gcs-bucket/capri-gemma4-e4b}"
QUOTAS_JSON="${CAPRI_QUOTAS_JSON:-${REPO_ROOT}/../overseer/pilot/stage_B_quotas.json}"
RUN_MANIFEST="${CAPRI_RUN_MANIFEST:-${REPO_ROOT}/configs/stage_b_manifest.json}"
OVERSEER_OUT="${CAPRI_OVERSEER_DATA_B:-${REPO_ROOT}/../overseer/data_B}"
WORK_DIR="${CAPRI_FINALIZE_WORK_DIR:-${REPO_ROOT}/work/stage_B_final}"
MANIFEST_OUT="${CAPRI_STAGE_B_MANIFEST:-${REPO_ROOT}/manifests/stage_B_manifest.json}"

EXTRA_EXCLUDES=()
if [[ -f "${REPO_ROOT}/data/smoke_v01/train.jsonl" ]]; then
  EXTRA_EXCLUDES+=(--exclude-jsonl "${REPO_ROOT}/data/smoke_v01/train.jsonl")
fi
if [[ -f "${REPO_ROOT}/data/smoke_v01/val.jsonl" ]]; then
  EXTRA_EXCLUDES+=(--exclude-jsonl "${REPO_ROOT}/data/smoke_v01/val.jsonl")
fi

# Open anchor policy for v1: DO NOT auto-inject data/open_smoke.jsonl (100/100 rows overlap smoke_v01).
# Default open anchor = 0 unless CAPRI_OPEN_ANCHOR_JSONL is explicitly set to a clean non-smoke source.
OPEN_ARGS=()
if [[ -n "${CAPRI_OPEN_ANCHOR_JSONL:-}" && -f "${CAPRI_OPEN_ANCHOR_JSONL}" ]]; then
  OPEN_ARGS+=(--open-jsonl "${CAPRI_OPEN_ANCHOR_JSONL}")
fi

MANIFEST_ARGS=()
if [[ -f "${RUN_MANIFEST}" ]]; then
  MANIFEST_ARGS+=(--run-manifest "${RUN_MANIFEST}")
fi

PYTHONPATH="${REPO_ROOT}/src" exec "${PYTHON_BIN}" "${SCRIPT_DIR}/finalize_stage_B.py" \
  --gcs-stage-b "${GCS_ROOT%/}/data/stage_B" \
  --quotas-json "${QUOTAS_JSON}" \
  "${MANIFEST_ARGS[@]}" \
  --work-dir "${WORK_DIR}" \
  --overseer-out-dir "${OVERSEER_OUT}" \
  --manifest-out "${MANIFEST_OUT}" \
  "${EXTRA_EXCLUDES[@]}" \
  "${OPEN_ARGS[@]}" \
  "$@"
