#!/usr/bin/env bash
set -euo pipefail

# Capri Gemma 4 E4B — Vertex AI Custom Jobs (Spot A100 40GB) launcher wrapper.
# PREPARED ONLY — NEVER creates jobs when invoked with `--dry-run`.
# Strictly isolates Capri resources: prefix `capri-`, label `project=capri`, SPOT only.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PY_BIN="${CAPRI_PYTHON_BIN:-}"
if [[ -z "${PY_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PY_BIN="${REPO_ROOT}/.venv/bin/python"
  else
    PY_BIN="$(command -v python3)"
  fi
fi

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PY_BIN}" -m vertex.launcher "$@"
