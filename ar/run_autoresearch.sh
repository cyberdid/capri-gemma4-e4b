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
export CAPRI_RUN_NAME="${CAPRI_RUN_NAME:-capri-ar-r1}"
export CAPRI_COLAB_SESSION="${CAPRI_COLAB_SESSION:-capri-ar-r1}"
export CAPRI_GPU_ORDER="${CAPRI_GPU_ORDER:-H100 A100 L4}"
export CAPRI_BUDGET_LIMIT_CU="${CAPRI_BUDGET_LIMIT_CU:-110.0}"
export CAPRI_GRACEFUL_STOP_CU="${CAPRI_GRACEFUL_STOP_CU:-100.0}"
export CAPRI_HARD_STOP_CU="${CAPRI_HARD_STOP_CU:-105.0}"
export CAPRI_WALL_TIMEOUT_SEC="${CAPRI_WALL_TIMEOUT_SEC:-39600}"
export CAPRI_ALLOC_TO_STOP_DEADLINE_SEC="${CAPRI_ALLOC_TO_STOP_DEADLINE_SEC:-40200}"
export CAPRI_ORPHAN_WATCHDOG_POLL_SEC="${CAPRI_ORPHAN_WATCHDOG_POLL_SEC:-300}"
export CAPRI_AR_ROUND_ID="${CAPRI_AR_ROUND_ID:-round1}"
export CAPRI_AR_EXPECTED_RECIPE_IDS="${CAPRI_AR_EXPECTED_RECIPE_IDS:-r1_00_baseline_v1_e2,r1_06_baseline_seed2,r1_01_lr25e5,r1_02_lr25e5_r32a64,r1_03_lr25e5_r32a64_subtypes,r1_07_replica_best_seed2,r1_04_lr35e5,r1_05_lr35e5_r32a64_subtypes,r1_08_official_lr2e4_r32a64}"
export CAPRI_AR_BASELINE_RECIPE_ID="${CAPRI_AR_BASELINE_RECIPE_ID:-r1_00_baseline_v1_e2}"
export CAPRI_AR_BASELINE_REPLICA_RECIPE_ID="${CAPRI_AR_BASELINE_REPLICA_RECIPE_ID:-r1_06_baseline_seed2}"
export CAPRI_AR_NOISE_REPLICA_PAIRS="${CAPRI_AR_NOISE_REPLICA_PAIRS:-r1_00_baseline_v1_e2:r1_06_baseline_seed2,r1_03_lr25e5_r32a64_subtypes:r1_07_replica_best_seed2}"
export CAPRI_AR_SPLITS_MANIFEST="${CAPRI_AR_SPLITS_MANIFEST:-/content/capri-gemma4-e4b/ar/splits_manifest_v2.json}"
export CAPRI_AR_FIXED_STEPS="${CAPRI_AR_FIXED_STEPS:-16}"
export CAPRI_AR_TRIAL_DEADLINE_SEC="${CAPRI_AR_TRIAL_DEADLINE_SEC:-4200}"
export CAPRI_AR_IDLE_TIMEOUT_SEC="${CAPRI_AR_IDLE_TIMEOUT_SEC:-600}"
export CAPRI_AR_POLL_INTERVAL_SEC="${CAPRI_AR_POLL_INTERVAL_SEC:-30}"
if [[ -n "${CAPRI_AR_EST_TRIAL_CU:-}" ]]; then
  export CAPRI_AR_EST_TRIAL_CU
fi
export CAPRI_AR_STOP_RESERVE_CU="${CAPRI_AR_STOP_RESERVE_CU:-0.5}"
if [[ -n "${CAPRI_AR_DRIVER:-}" ]]; then
  export CAPRI_AR_DRIVER
fi

exec "${REPO_ROOT}/scripts/run_stage_C.sh" "$@"
