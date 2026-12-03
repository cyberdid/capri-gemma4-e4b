#!/usr/bin/env bash
set -euo pipefail

# Launch the persistent overnight Capri Autoresearch (v2) Colab queue session
# via the exact audited fail-closed launcher `scripts/run_stage_C.sh`.
#
# PREPARED ONLY — DO NOT RUN UNTIL GATE GO FROM CLAUDE!
#
# Prerequisites on watchdog VM (`~/capri_jobs/`):
#   - `capri_repo_C.tar.gz` (git archive of the audited `autoresearch` commit)
#   - `colab_queue_driver.py` (or uses `ar/colab_queue_driver.py` in repo)
#   - `stage_B_manifest.json`
#   - `~/.config/oe-colab/sa-key.json`
#
# Usage:
#   CAPRI_GCS_ROOT="gs://<bucket>/capri-gemma4-e4b" \
#     ./ar/run_autoresearch.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export CAPRI_LAUNCHER_MODE="autoresearch"
export CAPRI_RUN_NAME="${CAPRI_RUN_NAME:-capri-ar-v2}"
export CAPRI_COLAB_SESSION="${CAPRI_COLAB_SESSION:-capri-ar-v2}"
export CAPRI_GPU_ORDER="${CAPRI_GPU_ORDER:-L4}"
export CAPRI_BUDGET_LIMIT_CU="${CAPRI_BUDGET_LIMIT_CU:-20.0}"
export CAPRI_EXPORT_WRAPUP_MIN="${CAPRI_EXPORT_WRAPUP_MIN:-26.0}"
export CAPRI_WALL_TIMEOUT_SEC="${CAPRI_WALL_TIMEOUT_SEC:-28800}"
export CAPRI_AR_TRAIN_BUDGET_SEC="${CAPRI_AR_TRAIN_BUDGET_SEC:-900}"
export CAPRI_AR_IDLE_TIMEOUT_SEC="${CAPRI_AR_IDLE_TIMEOUT_SEC:-1200}"
export CAPRI_AR_POLL_INTERVAL_SEC="${CAPRI_AR_POLL_INTERVAL_SEC:-30}"
export CAPRI_AR_TRIAL_RESERVE_CU="${CAPRI_AR_TRIAL_RESERVE_CU:-1.3}"
export CAPRI_AR_DRIVER="${CAPRI_AR_DRIVER:-${REPO_ROOT}/ar/colab_queue_driver.py}"

exec "${REPO_ROOT}/scripts/run_stage_C.sh" "$@"
