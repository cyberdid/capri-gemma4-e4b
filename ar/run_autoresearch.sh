#!/usr/bin/env bash
set -euo pipefail

# Launch the persistent overnight Capri Autoresearch (v2) Colab L4 queue session
# via the audited fail-closed launcher `scripts/run_stage_C.sh`.
#
# PREPARED ONLY — DO NOT RUN UNTIL GATE GO FROM CLAUDE!
#
# Prerequisites on watchdog VM (`~/capri_jobs/`):
#   python -m ar.build_code_manifest --package-bundle-dir ~/capri_jobs
#   Produces:
#     - `capri_repo_C.tar.gz` (git archive of the audited `autoresearch` commit)
#     - `colab_queue_driver.py`
#     - `code_bundle_manifest.json` (SHA-256 verified BEFORE GPU allocation!)
#     - `stage_B_manifest.json`
#   Plus `~/.config/oe-colab/sa-key.json`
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
export CAPRI_GRACEFUL_STOP_CU="${CAPRI_GRACEFUL_STOP_CU:-17.0}"
export CAPRI_HARD_STOP_CU="${CAPRI_HARD_STOP_CU:-18.5}"
export CAPRI_ALLOC_TO_STOP_DEADLINE_SEC="${CAPRI_ALLOC_TO_STOP_DEADLINE_SEC:-21000}"
export CAPRI_WALL_TIMEOUT_SEC="${CAPRI_WALL_TIMEOUT_SEC:-20400}"
export CAPRI_ORPHAN_WATCHDOG_POLL_SEC="${CAPRI_ORPHAN_WATCHDOG_POLL_SEC:-300}"
export CAPRI_AR_ROUND_ID="${CAPRI_AR_ROUND_ID:-round0}"
export CAPRI_AR_EXPECTED_RECIPE_IDS="${CAPRI_AR_EXPECTED_RECIPE_IDS:-r0_00_baseline_v1_e2,r0_01_lr_25e5,r0_02_lora_r32_alpha64,r0_03_target_attn_mlp,r0_04_subtype_weights_hard_gates,r0_05_baseline_replica}"
export CAPRI_AR_BASELINE_RECIPE_ID="${CAPRI_AR_BASELINE_RECIPE_ID:-r0_00_baseline_v1_e2}"
export CAPRI_AR_BASELINE_REPLICA_RECIPE_ID="${CAPRI_AR_BASELINE_REPLICA_RECIPE_ID:-r0_05_baseline_replica}"
export CAPRI_AR_FIXED_STEPS="${CAPRI_AR_FIXED_STEPS:-16}"
export CAPRI_AR_TRIAL_DEADLINE_SEC="${CAPRI_AR_TRIAL_DEADLINE_SEC:-3000}"
export CAPRI_AR_IDLE_TIMEOUT_SEC="${CAPRI_AR_IDLE_TIMEOUT_SEC:-600}"
export CAPRI_AR_POLL_INTERVAL_SEC="${CAPRI_AR_POLL_INTERVAL_SEC:-30}"
export CAPRI_AR_EST_TRIAL_CU="${CAPRI_AR_EST_TRIAL_CU:-2.5}"
export CAPRI_AR_STOP_RESERVE_CU="${CAPRI_AR_STOP_RESERVE_CU:-0.5}"
if [[ -n "${CAPRI_AR_DRIVER:-}" ]]; then
  export CAPRI_AR_DRIVER
fi

exec "${REPO_ROOT}/scripts/run_stage_C.sh" "$@"
