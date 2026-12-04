#!/usr/bin/env python3
"""Persistent single-session Colab queue driver for Capri Autoresearch (v2).

Runs inside a single Colab L4 session launched by ``scripts/run_stage_C.sh``
(via ``ar/run_autoresearch.sh``):
1. Activates GCP SA key (``/content/sa-key.json``, chmod 0600, removed in ``finally``),
   extracts ``/content/capri_repo_C.tar.gz``, verifies ``ar/code_manifest.json`` integrity,
   installs pinned ML stack, and runs CUDA preflight (``stage_c_driver.py --run-preflight-only
   --require-4bit``) in a FRESH Python subprocess so a stale pre-pip ``torch`` import can
   never poison preflight.
2. Downloads Stage B ``train.jsonl`` + ``val.jsonl`` ONCE, verifies SHA-256 against
   ``ar/splits_manifest.json`` and Stage B manifest, caches the PINNED HF snapshot
   (``4ecc2ba63bcac23ba4a767fc87025b1450f84c9c``) ONCE on local SSD, and verifies in a
   FRESH Python subprocess BEFORE Trial 1 that ``AutoProcessor`` (including
   ``preprocessor_config.json`` and 3 pinned tokenizer SHA-256 hashes) AND
   ``AutoModelForMultimodalLM`` both load cleanly from the exact same local snapshot path.
3. Polls ``gs://.../capri-gemma4-e4b/autoresearch/queue/*.yaml`` in lexicographical order:
   - Distinguishes GCS NotFound from RPC errors (``GCSRPCError``); enforces timeouts & retries.
   - Re-checks remaining CU budget BEFORE starting EVERY trial using conservative ``3.0 CU/hr``
     measured from GPU allocation timestamp (``--alloc-epoch-sec``, including bootstrap & idle).
   - Runs each recipe in a clean isolated subprocess (``python -m ar.run_trial``) with
     fixed optimizer-step horizon (``--fixed-steps 16``) and whole-trial deadline
     (``--trial-deadline-sec 3000`` = 50 min).
   - Finalizes trial status (``OK`` vs ``INCOMPLETE``) BEFORE computing SHA-256 and uploading
     ``trial_result.json`` so ``trial_result.json`` and ``ledger.jsonl`` NEVER contradict.
4. Uploads immutable write-once artifacts (``--if-generation-match=0``) BEFORE updating
   ``ledger.jsonl`` with ``--if-generation-match=<gen>``:
   - Shared prefix (``.../autoresearch/results/<attempt_id>/``): sanitized ``trial_result.json``
     + ``recipe.yaml``.
   - Private prefix (``.../autoresearch_private/attempts/<attempt_id>/``): raw
     ``dev_predictions.json`` + ``trial.log``.
5. Scopes ``DONE``, ``artifacts_verified`` (starting from ``False``), and ``keep``/winner
   strictly to the current ``round_id`` & session:
   - ``DONE`` ONLY when ALL expected ``recipe_id``s of the current round have terminal records
     from THIS session, ``baseline_ok == True``, and ``artifacts_verified == True``.
   - Winner & ``keep`` ONLY when BOTH ``00`` baseline and ``05`` baseline replica are ``OK``
     and non-disqualified; otherwise ``round_summary.json`` records ``winner: null`` and reason.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Sequence

# When uploaded directly to /content/colab_queue_driver.py on Colab, ensure extracted repo is importable.
_COLAB_REPO_DIR = Path("/content/capri-gemma4-e4b")
if _COLAB_REPO_DIR.is_dir() and str(_COLAB_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_COLAB_REPO_DIR))

DEFAULT_GCS_ROOT = os.environ.get(
    "CAPRI_GCS_ROOT", "gs://your-gcs-bucket/capri-gemma4-e4b"
).rstrip("/")
DEFAULT_SA_KEY = Path("/content/sa-key.json")
DEFAULT_REPO_TAR = Path("/content/capri_repo_C.tar.gz")
DEFAULT_STOP_FILE = Path("/content/STAGE_C_STOP_FOR_EXPORT")

PINNED_HF_MODEL_ID = "google/gemma-4-E4B-it"
PINNED_HF_MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"

DEFAULT_ROUND_ID = "round0"
DEFAULT_BASELINE_RECIPE_ID = "r0_00_baseline_v1_e2"
DEFAULT_BASELINE_REPLICA_RECIPE_ID = "r0_05_baseline_replica"
DEFAULT_EXPECTED_RECIPE_IDS: tuple[str, ...] = (
    "r0_00_baseline_v1_e2",
    "r0_01_lr_25e5",
    "r0_02_lora_r32_alpha64",
    "r0_03_target_attn_mlp",
    "r0_04_subtype_weights_hard_gates",
    "r0_05_baseline_replica",
)

DEFAULT_FIXED_STEPS = 16
DEFAULT_TRIAL_DEADLINE_SEC = 4200.0  # 70 min covering train + eval + dev gen + upload
DEFAULT_IDLE_TIMEOUT_SEC = 600.0  # 10 minutes
DEFAULT_POLL_INTERVAL_SEC = 30.0
DEFAULT_BUDGET_LIMIT_CU = 20.0
DEFAULT_GRACEFUL_STOP_CU = 17.0
DEFAULT_EST_TRIAL_CU = 2.5  # Conservative 50-min trial at 3.0 CU/hr = 2.50 CU
DEFAULT_STOP_RESERVE_CU = 0.5  # 10-min reserve at 3.0 CU/hr = 0.50 CU

DEFAULT_GCLOUD_TIMEOUT_SEC = 30.0
DEFAULT_GCLOUD_CP_TIMEOUT_SEC = 60.0
DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC = 90.0  # Fixed independent timeout for final trial_result.json & ledger uploads
MAX_GCLOUD_RETRIES = 3
GCLOUD_RETRY_BACKOFF_SEC = 0.25
MAX_DOWNLOAD_FAILS_PER_FILE = 3
MAX_CONSECUTIVE_CRASHES = 3

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_NOT_FOUND_PATTERNS = (
    "matched no objects",
    "no urls matched",
    "notfound",
    "not found",
    "404",
    "does not exist",
)
_TERMINAL_TRIAL_STATUSES = frozenset({"OK", "INCOMPLETE", "DISQUALIFIED", "FAILED"})


class GCSRPCError(RuntimeError):
    """Raised when a GCS RPC fails due to network/auth/5xx/timeout/precondition (NOT 404)."""


class ArtifactConflictError(RuntimeError):
    """Raised when a write-once artifact gets 412 Precondition Failed and remote SHA-256 differs."""


ALLOWED_GPU_TYPES: frozenset[str] = frozenset({"H100", "A100", "L4"})


def normalize_gpu_type(gpu_name: str) -> str:
    """Normalize raw CUDA device name into canonical GPU tier label (H100/A100/L4/CPU_DRY_RUN)."""
    raw = str(gpu_name or "").strip()
    up = raw.upper()
    if "H100" in up:
        return "H100"
    if "A100" in up:
        return "A100"
    if "L4" in up:
        return "L4"
    if "CPU_DRY_RUN" in up or up == "CPU":
        return "CPU_DRY_RUN"
    return raw or "UNKNOWN"


def assert_single_gpu_type_for_round(
    entries: Sequence[dict[str, Any]],
    *,
    round_id: str,
    current_gpu_type: str,
) -> None:
    """Fail-closed guard ensuring all trials within a single ``round_id`` run on ONE GPU type."""
    cur = normalize_gpu_type(current_gpu_type)
    prior_gpus = sorted(
        {
            normalize_gpu_type(str(e.get("gpu_type") or e.get("gpu_name") or ""))
            for e in entries
            if str(e.get("round_id") or "") == round_id
            and (e.get("gpu_type") or e.get("gpu_name"))
        }
    )
    mismatched = [g for g in prior_gpus if g != cur]
    if mismatched:
        raise RuntimeError(
            f"cross_gpu_round_mixing: round {round_id!r} already recorded GPU type(s) {mismatched}, "
            f"refusing to mix with {cur!r}"
        )


def parse_noise_replica_pairs(raw: Sequence[tuple[str, str]] | str | None) -> tuple[tuple[str, str], ...]:
    """Parse noise calibration pairs (``'ref:rep,ref2:rep2'`` or list of ``(ref, rep)`` tuples)."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        pairs: list[tuple[str, str]] = []
        for item in raw.split(","):
            tok = item.strip()
            if not tok:
                continue
            if ":" not in tok:
                raise ValueError(f"Invalid noise replica pair {tok!r}; expected 'ref_id:replica_id'")
            ref_id, rep_id = (p.strip() for p in tok.split(":", 1))
            if not ref_id or not rep_id:
                raise ValueError(f"Invalid empty ID in noise replica pair {tok!r}")
            pair = (ref_id, rep_id)
            if pair not in pairs:
                pairs.append(pair)
        return tuple(pairs)
    out: list[tuple[str, str]] = []
    for a, b in raw:
        pair = (str(a).strip(), str(b).strip())
        if pair[0] and pair[1] and pair not in out:
            out.append(pair)
    return tuple(out)


def estimate_cu_rate_for_gpu(gpu_name: str) -> float:
    up = (gpu_name or "").upper()
    if "H100" in up:
        return 13.0
    if "A100" in up:
        return 6.0
    if "L4" in up:
        return 3.0
    return 3.0


def parse_expected_recipe_ids(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_EXPECTED_RECIPE_IDS
    if isinstance(raw, str):
        parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    else:
        parts = [str(tok).strip() for tok in raw if str(tok).strip()]
    out: list[str] = []
    for p in parts:
        if p not in out:
            out.append(p)
    return tuple(out)


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _log(msg: str, log_fh: Any | None = None) -> None:
    line = f"[AR_DRIVER {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    print(line, flush=True)
    if log_fh is not None:
        log_fh.write(line + "\n")
        log_fh.flush()


def _build_repo_python_env(repo_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    py_parts = [str(repo_dir)]
    if (repo_dir / "src").is_dir():
        py_parts.append(str(repo_dir / "src"))
    if env.get("PYTHONPATH"):
        py_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    return env


def _is_gcs_not_found(stderr: str) -> bool:
    low = (stderr or "").lower()
    return any(pat in low for pat in _NOT_FOUND_PATTERNS)


def _is_gcs_precondition_failed(msg: str) -> bool:
    low = (msg or "").lower()
    return "412" in low or "precondition" in low


def _run_gcloud(
    args: Sequence[str],
    *,
    timeout: float = DEFAULT_GCLOUD_TIMEOUT_SEC,
    retries: int = MAX_GCLOUD_RETRIES,
    allow_not_found: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute ``gcloud`` with strict timeout and bounded retries, raising ``GCSRPCError`` on failure."""
    cmd = ["gcloud", *args]
    last_err = ""
    attempts = max(1, int(retries))
    for attempt in range(1, attempts + 1):
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            last_err = f"timeout after {timeout:.1f}s: {exc}"
            if attempt < attempts:
                time.sleep(GCLOUD_RETRY_BACKOFF_SEC * attempt)
                continue
            raise GCSRPCError(f"GCS RPC timed out ({' '.join(cmd)}): {last_err}") from exc

        if res.returncode == 0:
            return res
        if allow_not_found and _is_gcs_not_found(res.stderr):
            return res
        last_err = f"rc={res.returncode} stderr={(res.stderr or '').strip()[:300]}"
        if "412" in (res.stderr or "") or "precondition" in (res.stderr or "").lower():
            break
        if attempt < attempts:
            time.sleep(GCLOUD_RETRY_BACKOFF_SEC * attempt)
    raise GCSRPCError(f"GCS RPC failed ({' '.join(cmd)}): {last_err}")


def _gcloud_cp(
    src: str,
    dst: str,
    *,
    if_generation_match: str | None = None,
    timeout: float = DEFAULT_GCLOUD_CP_TIMEOUT_SEC,
) -> int:
    args = ["storage", "cp"]
    if if_generation_match is not None:
        args.append(f"--if-generation-match={if_generation_match}")
    args.extend([src, dst])
    _run_gcloud(args, timeout=timeout)
    return 0


def _gcloud_cat(uri: str, *, timeout: float = DEFAULT_GCLOUD_TIMEOUT_SEC) -> str | None:
    res = _run_gcloud(["storage", "cat", uri], timeout=timeout, allow_not_found=True)
    if res.returncode == 0:
        return res.stdout
    return None


def _gcloud_cat_bytes(uri: str, *, timeout: float = DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC) -> bytes | None:
    """Read raw object bytes from GCS for exact SHA-256 verification on 412 reconciliation."""
    cmd = ["gcloud", "storage", "cat", uri]
    last_err = ""
    for attempt in range(1, MAX_GCLOUD_RETRIES + 1):
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            last_err = f"timeout after {timeout:.1f}s: {exc}"
            if attempt < MAX_GCLOUD_RETRIES:
                time.sleep(GCLOUD_RETRY_BACKOFF_SEC * attempt)
                continue
            raise GCSRPCError(f"GCS RPC timed out ({' '.join(cmd)}): {last_err}") from exc

        stderr_str = (
            res.stderr.decode("utf-8", errors="replace")
            if isinstance(res.stderr, bytes)
            else str(res.stderr or "")
        )
        if res.returncode == 0:
            if isinstance(res.stdout, bytes):
                return res.stdout
            return str(res.stdout).encode("utf-8")
        if _is_gcs_not_found(stderr_str):
            return None
        last_err = f"rc={res.returncode} stderr={stderr_str.strip()[:300]}"
        if attempt < MAX_GCLOUD_RETRIES:
            time.sleep(GCLOUD_RETRY_BACKOFF_SEC * attempt)
    raise GCSRPCError(f"GCS RPC failed ({' '.join(cmd)}): {last_err}")


def get_gcs_object_generation(uri: str, *, timeout: float = DEFAULT_GCLOUD_TIMEOUT_SEC) -> str:
    """Return GCS object generation string, or ``'0'`` if the object does not exist.

    Raises ``GCSRPCError`` on any RPC/network/auth failure.
    """
    res = _run_gcloud(
        ["storage", "objects", "describe", uri, "--format=json"],
        timeout=timeout,
        allow_not_found=True,
    )
    if res.returncode != 0:
        return "0"
    try:
        obj = json.loads(res.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise GCSRPCError(f"Invalid JSON from gcloud objects describe {uri}: {exc}") from exc
    gen = str(obj.get("generation") or "").strip()
    if not gen or not gen.isdigit():
        raise GCSRPCError(f"Missing numeric generation in describe output for {uri}: {obj!r}")
    return gen


def list_gcs_queue_yaml_uris(queue_gcs_prefix: str) -> list[str]:
    """List sorted ``*.yaml`` / ``*.yml`` URIs under ``queue_gcs_prefix``.

    Returns ``[]`` ONLY when GCS confirms NotFound; raises ``GCSRPCError`` on RPC errors.
    """
    prefix = queue_gcs_prefix.rstrip("/") + "/"
    res = _run_gcloud(["storage", "ls", prefix], allow_not_found=True)
    if res.returncode != 0:
        return []
    uris: list[str] = []
    for raw in res.stdout.splitlines():
        u = raw.strip()
        if not u or u.endswith("/"):
            continue
        low = u.lower()
        if low.endswith(".yaml") or low.endswith(".yml"):
            uris.append(u)
    uris.sort(key=lambda u: u.rsplit("/", 1)[-1])
    return uris


def load_existing_ledger(ledger_gcs_uri: str, local_ledger: Path) -> list[dict[str, Any]]:
    """Fetch existing ``ledger.jsonl`` from GCS and strictly parse every entry.

    Returns ``[]`` ONLY when GCS confirms NotFound; raises ``GCSRPCError`` on RPC errors
    or corrupted JSONL lines.
    """
    raw = _gcloud_cat(ledger_gcs_uri)
    entries: list[dict[str, Any]] = []
    if raw is None:
        return entries
    if raw.strip():
        local_ledger.parent.mkdir(parents=True, exist_ok=True)
        local_ledger.write_text(raw, encoding="utf-8")
        for lineno, line in enumerate(raw.splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise GCSRPCError(
                    f"Corrupted ledger JSON at {ledger_gcs_uri}:{lineno}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise GCSRPCError(
                    f"Ledger line {lineno} at {ledger_gcs_uri} must be a JSON object"
                )
            entries.append(obj)
    return entries


def append_and_sync_ledger(
    entry: dict[str, Any],
    local_ledger: Path,
    ledger_gcs_uri: str,
    *,
    expected_generation: str | None = None,
) -> str:
    """Append ``entry`` to ``local_ledger`` and upload to GCS with ``--if-generation-match``."""
    gen = (
        str(expected_generation)
        if expected_generation is not None
        else get_gcs_object_generation(ledger_gcs_uri)
    )
    local_ledger.parent.mkdir(parents=True, exist_ok=True)
    existing_text = local_ledger.read_text(encoding="utf-8") if local_ledger.is_file() else ""
    if existing_text and not existing_text.endswith("\n"):
        existing_text += "\n"
    next_text = existing_text + json.dumps(entry, ensure_ascii=False) + "\n"
    tmp_ledger = local_ledger.with_suffix(".jsonl.tmp")
    tmp_ledger.write_text(next_text, encoding="utf-8")
    expected_sha = _sha256_file(tmp_ledger)
    try:
        try:
            _gcloud_cp(
                str(tmp_ledger),
                ledger_gcs_uri,
                if_generation_match=gen,
                timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC,
            )
        except GCSRPCError as exc:
            if not _is_gcs_precondition_failed(str(exc)):
                raise
            # Reconcile 412 after a client timeout on a write that actually committed on GCS
            remote_bytes = _gcloud_cat_bytes(ledger_gcs_uri, timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC)
            if remote_bytes is None or hashlib.sha256(remote_bytes).hexdigest() != expected_sha:
                raise
        tmp_ledger.replace(local_ledger)
    finally:
        if tmp_ledger.exists():
            try:
                tmp_ledger.unlink()
            except OSError:
                pass
    return get_gcs_object_generation(ledger_gcs_uri)


def _upload_immutable_artifact(
    local_path: Path,
    remote_uri: str,
    *,
    timeout: float = DEFAULT_GCLOUD_CP_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Upload an immutable write-once artifact (``--if-generation-match=0``) and record SHA-256.

    On ``412 Precondition Failed``, reads the existing GCS object and compares SHA-256:
    - exact SHA-256 match (prior timed-out attempt succeeded on server) -> treat as success;
    - SHA-256 mismatch or unreadable -> raise ``ArtifactConflictError``.
    """
    if not local_path.is_file():
        raise FileNotFoundError(f"Expected local artifact missing before upload: {local_path}")
    sha = _sha256_file(local_path)
    size_bytes = local_path.stat().st_size
    try:
        _gcloud_cp(str(local_path), remote_uri, if_generation_match="0", timeout=timeout)
    except GCSRPCError as exc:
        if not _is_gcs_precondition_failed(str(exc)):
            raise
        remote_bytes = _gcloud_cat_bytes(remote_uri, timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC)
        if remote_bytes is None:
            raise ArtifactConflictError(
                f"artifact_conflict: 412 on {remote_uri} but existing object is unreadable"
            ) from exc
        remote_sha = hashlib.sha256(remote_bytes).hexdigest()
        if remote_sha != sha:
            raise ArtifactConflictError(
                f"artifact_conflict: {remote_uri} sha256 mismatch (local={sha[:12]}, remote={remote_sha[:12]})"
            ) from exc
    return {
        "uri": remote_uri,
        "sha256": sha,
        "bytes": size_bytes,
    }


def _has_valid_sha256_artifact(entry: dict[str, Any], key: str) -> bool:
    ah = entry.get("artifact_hashes")
    if not isinstance(ah, dict):
        return False
    rec = ah.get(key)
    if not isinstance(rec, dict):
        return False
    sha = rec.get("sha256")
    return isinstance(sha, str) and len(sha) == 64


def publish_driver_status(
    payload: dict[str, Any],
    *,
    local_status_path: Path,
    status_gcs_uris: Sequence[str],
) -> None:
    local_status_path.parent.mkdir(parents=True, exist_ok=True)
    local_status_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for uri in status_gcs_uris:
        if uri:
            _gcloud_cp(str(local_status_path), uri)


def evaluate_round_keep_decision(
    *,
    candidate_score: float,
    baseline_score: float,
    replica_score: float | None = None,
    replica_scores: Sequence[float | None] | None = None,
    noise_pair_diffs: Sequence[float] | None = None,
    disqualified: bool = False,
    baseline_disqualified: bool = False,
    replica_disqualified: bool = False,
) -> dict[str, Any]:
    """Noise-band keep rule: candidate improves over baseline ONLY if:
    - baseline ``00`` is valid & not disqualified;
    - all required baseline replica(s) (e.g. ``05`` and/or ``06``) are present, valid & not disqualified
      (missing replica NEVER defaults to 0 noise!);
    - ``noise_floor = max(|baseline - replica_i|, ...[, |pair_a - pair_b|])``;
    - candidate is not disqualified AND ``candidate_score - baseline_score > noise_floor``.
    """
    delta = round(float(candidate_score) - float(baseline_score), 6)
    if baseline_disqualified:
        return {
            "keep": False,
            "delta": delta,
            "noise_floor": None,
            "disqualified": bool(disqualified),
            "reason": "baseline_disqualified",
            "baseline_score": float(baseline_score),
            "replica_score": float(replica_score) if replica_score is not None else None,
        }

    diffs: list[float] = []
    first_rep: float | None = None
    if replica_scores is not None:
        if len(replica_scores) == 0 or any(r is None for r in replica_scores):
            replica_disqualified = True
        else:
            for r in replica_scores:
                assert r is not None
                rf = float(r)
                if first_rep is None:
                    first_rep = rf
                diffs.append(abs(float(baseline_score) - rf))
    elif replica_score is not None:
        first_rep = float(replica_score)
        diffs.append(abs(float(baseline_score) - first_rep))

    if noise_pair_diffs is not None:
        for d in noise_pair_diffs:
            diffs.append(abs(float(d)))

    if replica_disqualified or not diffs:
        return {
            "keep": False,
            "delta": delta,
            "noise_floor": None,
            "disqualified": bool(disqualified),
            "reason": "missing_or_disqualified_baseline_replica",
            "baseline_score": float(baseline_score),
            "replica_score": first_rep,
        }

    noise_floor = max(diffs)
    keep = (not bool(disqualified)) and ((float(candidate_score) - float(baseline_score)) > noise_floor)
    reason = (
        "improved_above_noise_floor"
        if keep
        else ("candidate_disqualified" if disqualified else "not_above_noise_floor")
    )
    return {
        "keep": keep,
        "delta": delta,
        "noise_floor": round(noise_floor, 6),
        "disqualified": bool(disqualified),
        "reason": reason,
        "baseline_score": float(baseline_score),
        "replica_score": first_rep,
    }


def check_pre_trial_budget(
    *,
    est_cu_spent: float,
    est_next_trial_cu: float,
    stop_reserve_cu: float,
    budget_limit_cu: float,
    graceful_stop_cu: float,
) -> tuple[bool, float, float]:
    """Return ``(allowed, effective_ceiling, projected_total_cu)`` before starting a trial."""
    effective_ceiling = (
        min(float(budget_limit_cu), float(graceful_stop_cu))
        if graceful_stop_cu > 0
        else float(budget_limit_cu)
    )
    projected_total = float(est_cu_spent) + float(est_next_trial_cu) + float(stop_reserve_cu)
    allowed = projected_total <= effective_ceiling + 1e-9
    return allowed, effective_ceiling, projected_total


def verify_full_pinned_snapshot_local(
    snapshot_dir: Path,
    *,
    load_model_weights: bool = True,
) -> dict[str, Any]:
    """Fail-closed verifier run in a FRESH Python subprocess BEFORE Trial 1.

    Proves the pinned local HF snapshot contains:
    1. All 3 exact Stage B tokenizer/template SHA-256 hashes;
    2. ``config.json`` AND at least one of ``processor_config.json`` / ``preprocessor_config.json``;
    3. Complete safetensors weights (``model.safetensors`` or every shard in
       ``model.safetensors.index.json``);
    4. Real ``AutoProcessor.from_pretrained(snapshot_dir, local_files_only=True)`` load;
    5. Real ``AutoConfig`` and (when ``load_model_weights=True``)
       ``AutoModelForMultimodalLM.from_pretrained(snapshot_dir, local_files_only=True, ...)`` load.
    """
    from ar.build_code_manifest import verify_pinned_snapshot_tokenizer

    snap = Path(snapshot_dir)
    if not snap.is_dir():
        raise RuntimeError(f"Pinned HF snapshot directory does not exist: {snap}")

    tok_hashes = verify_pinned_snapshot_tokenizer(snap)

    cfg_file = snap / "config.json"
    if not cfg_file.is_file() or cfg_file.stat().st_size == 0:
        raise RuntimeError(f"Pinned HF snapshot missing required config.json: {cfg_file}")

    proc_cfg_file = next(
        (
            name
            for name in ("processor_config.json", "preprocessor_config.json")
            if (snap / name).is_file() and (snap / name).stat().st_size > 0
        ),
        None,
    )
    if proc_cfg_file is None:
        raise RuntimeError(
            f"Pinned HF snapshot missing required processor_config.json / preprocessor_config.json: {snap}"
        )

    # Verify weight files completeness on disk
    idx_file = snap / "model.safetensors.index.json"
    single_file = snap / "model.safetensors"
    shard_count = 0
    if idx_file.is_file():
        idx_obj = json.loads(idx_file.read_text(encoding="utf-8"))
        weight_map = idx_obj.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"Pinned HF snapshot has empty/invalid weight_map in {idx_file}")
        shards = sorted(set(str(v) for v in weight_map.values()))
        missing_shards = [s for s in shards if not (snap / s).is_file() or (snap / s).stat().st_size == 0]
        if missing_shards:
            raise RuntimeError(
                f"Pinned HF snapshot missing safetensors shard(s): {missing_shards[:5]}"
            )
        shard_count = len(shards)
    elif single_file.is_file() and single_file.stat().st_size > 0:
        shard_count = 1
    else:
        raise RuntimeError(
            f"Pinned HF snapshot missing safetensors model weights ({idx_file.name} or {single_file.name})"
        )

    from transformers import AutoConfig, AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Pinned HF snapshot AutoProcessor.from_pretrained failed ({snap}): {exc}"
        ) from exc

    try:
        cfg = AutoConfig.from_pretrained(str(snap), local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Pinned HF snapshot AutoConfig.from_pretrained failed ({snap}): {exc}"
        ) from exc

    model_loaded = False
    if load_model_weights:
        import torch
        from transformers import AutoModelForMultimodalLM, BitsAndBytesConfig

        load_kw: dict[str, Any] = {
            "local_files_only": True,
            "dtype": torch.bfloat16,
        }
        if torch.cuda.is_available():
            load_kw["device_map"] = "auto"
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_storage=torch.bfloat16,
            )
        else:
            load_kw["low_cpu_mem_usage"] = True
        try:
            model = AutoModelForMultimodalLM.from_pretrained(str(snap), **load_kw)
            model_loaded = True
        except Exception as exc:
            raise RuntimeError(
                f"Pinned HF snapshot AutoModelForMultimodalLM.from_pretrained failed ({snap}): {exc}"
            ) from exc
        finally:
            if "model" in locals():
                del model
            del processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        del processor

    return {
        "verified": True,
        "snapshot_dir": str(snap),
        "model_type": getattr(cfg, "model_type", None),
        "safetensors_shards": shard_count,
        "processor_config_file": proc_cfg_file,
        "tokenizer_sha256": tok_hashes,
        "processor_loaded": True,
        "model_loaded": model_loaded,
    }


def _extract_round_state_from_ledger(
    entries: Sequence[dict[str, Any]],
    *,
    round_id: str,
    baseline_recipe_id: str,
    baseline_replica_recipe_id: str = DEFAULT_BASELINE_REPLICA_RECIPE_ID,
) -> dict[str, Any]:
    """Extract deduplication state strictly scoped to ``round_id`` (NEVER cross-round!)."""
    round_entries = [e for e in entries if str(e.get("round_id") or "") == round_id]

    completed_queue_files: set[str] = set()
    completed_recipe_ids: set[str] = set()
    completed_id_to_hash: dict[str, str] = {}
    completed_id_to_base_hash: dict[str, str] = {}
    completed_hash_to_ids: dict[str, list[str]] = {}
    best_score: float | None = None
    best_recipe_id: str | None = None

    for e in round_entries:
        qf = e.get("queue_file")
        if isinstance(qf, str) and qf:
            completed_queue_files.add(qf)
        status = str(e.get("status") or "")
        rid = str(e.get("recipe_id") or "")
        rhash = e.get("recipe_hash")
        bhash = e.get("recipe_base_hash") or rhash
        disq = bool(e.get("disqualified", False))
        if status == "OK" and rid:
            completed_recipe_ids.add(rid)
            if isinstance(rhash, str) and len(rhash) == 64:
                completed_id_to_hash[rid] = rhash
                completed_hash_to_ids.setdefault(rhash, [])
                if rid not in completed_hash_to_ids[rhash]:
                    completed_hash_to_ids[rhash].append(rid)
            if isinstance(bhash, str) and len(bhash) == 64:
                completed_id_to_base_hash[rid] = bhash
            sc = e.get("effective_score")
            if sc is None:
                sc = e.get("score")
            if not disq and isinstance(sc, (int, float)) and not isinstance(sc, bool):
                sc_f = float(sc)
                if best_score is None or sc_f > best_score:
                    best_score = sc_f
                    best_recipe_id = rid

    return {
        "round_entries": round_entries,
        "completed_queue_files": completed_queue_files,
        "completed_recipe_ids": completed_recipe_ids,
        "completed_id_to_hash": completed_id_to_hash,
        "completed_id_to_base_hash": completed_id_to_base_hash,
        "completed_hash_to_ids": completed_hash_to_ids,
        "best_score": best_score,
        "best_recipe_id": best_recipe_id,
    }


def _build_round_summary(
    *,
    session_attempt_id: str,
    baseline_recipe_id: str,
    baseline_verified: bool,
    baseline_score: float | None,
    baseline_attempt_id: str | None,
    replica_score: float | None,
    replica_attempt_id: str | None,
    entries: Sequence[dict[str, Any]],
    round_id: str = DEFAULT_ROUND_ID,
    expected_recipe_ids: Sequence[str] = DEFAULT_EXPECTED_RECIPE_IDS,
    baseline_replica_recipe_id: str = DEFAULT_BASELINE_REPLICA_RECIPE_ID,
    noise_replica_pairs: Sequence[tuple[str, str]] | str | None = None,
    session_entries: Sequence[dict[str, Any]] | None = None,
    gpu_type: str | None = None,
    gpu_name: str | None = None,
) -> dict[str, Any]:
    """Build authoritative round_summary.json strictly for ``round_id``.

    - Selection of ``winner`` and ``keep`` is allowed ONLY when BOTH ``baseline_recipe_id`` (00)
      and ``baseline_replica_recipe_id`` (05) are ``OK`` and non-disqualified.
    - Otherwise ``winner = None``, ``round_winner_recipe_id = None``, and every candidate gets
      ``keep = False`` (missing replica NEVER defaults to 0 noise threshold!).
    - ``artifacts_verified`` starts at ``False`` and becomes ``True`` ONLY when EVERY expected
      recipe has a terminal record with verified 64-hex SHA-256 ``artifact_hashes``.
    """
    scoped = (
        list(session_entries)
        if session_entries is not None
        else [e for e in entries if str(e.get("round_id") or "") == round_id]
    )
    expected_tuple = parse_expected_recipe_ids(expected_recipe_ids)

    # Map each expected recipe_id to its terminal record from THIS session/round
    expected_outcomes: dict[str, dict[str, Any] | None] = {}
    for rid in expected_tuple:
        matched = [
            e
            for e in scoped
            if str(e.get("recipe_id") or "") == rid
            and str(e.get("status") or "") in _TERMINAL_TRIAL_STATUSES
        ]
        if matched:
            last_e = matched[-1]
            expected_outcomes[rid] = {
                "attempt_id": last_e.get("attempt_id"),
                "status": last_e.get("status"),
                "decision": last_e.get("decision"),
                "disqualified": bool(last_e.get("disqualified", False)),
                "score": last_e.get("score"),
                "effective_score": last_e.get("effective_score"),
                "artifact_hashes": last_e.get("artifact_hashes") or {},
            }
        else:
            expected_outcomes[rid] = None

    present_expected = [rid for rid in expected_tuple if expected_outcomes[rid] is not None]
    missing_expected = [rid for rid in expected_tuple if expected_outcomes[rid] is None]
    all_expected_present = len(expected_tuple) > 0 and len(missing_expected) == 0

    # artifacts_verified starts at False; becomes True ONLY if all expected recipes have verified hashes!
    artifacts_verified = False
    if all_expected_present and len(scoped) > 0:
        all_hashed = True
        for rid in expected_tuple:
            out_rec = expected_outcomes[rid]
            assert out_rec is not None
            st = str(out_rec.get("status") or "")
            if st in ("OK", "INCOMPLETE", "DISQUALIFIED"):
                if not (
                    _has_valid_sha256_artifact(out_rec, "trial_result.json")
                    and _has_valid_sha256_artifact(out_rec, "recipe.yaml")
                ):
                    all_hashed = False
                    break
            elif st == "FAILED":
                if not _has_valid_sha256_artifact(out_rec, "recipe.yaml"):
                    all_hashed = False
                    break
            else:
                all_hashed = False
                break
        artifacts_verified = all_hashed

    # Determine valid baseline & noise calibration replica pair(s) strictly inside scoped records.
    # Supports both single baseline replica (00 vs 05) and multi-pair noise_floor = max(|a_i - b_i|)
    # (e.g. max(|00-05|, |00-06|) or Round 1 max(|00-06|, |03-07|)).
    def _find_valid_rec(rid: str) -> dict[str, Any] | None:
        return next(
            (
                e
                for e in reversed(scoped)
                if str(e.get("recipe_id") or "") == rid
                and str(e.get("status") or "") == "OK"
                and not bool(e.get("disqualified", False))
            ),
            None,
        )

    base_rec = _find_valid_rec(baseline_recipe_id)
    rep_rec = _find_valid_rec(baseline_replica_recipe_id)

    eff_base_score = (
        float(base_rec["score"])
        if (base_rec is not None and isinstance(base_rec.get("score"), (int, float)))
        else (baseline_score if baseline_verified else None)
    )
    eff_rep_score = (
        float(rep_rec["score"])
        if (rep_rec is not None and isinstance(rep_rec.get("score"), (int, float)))
        else replica_score
    )
    baseline_ok = (base_rec is not None) or (baseline_verified and eff_base_score is not None and len(scoped) > 0)

    parsed_pairs = parse_noise_replica_pairs(noise_replica_pairs)
    if not parsed_pairs and baseline_replica_recipe_id:
        parsed_pairs = ((baseline_recipe_id, baseline_replica_recipe_id),)

    noise_pair_details: list[dict[str, Any]] = []
    valid_noise_diffs: list[float] = []
    all_baseline_pairs_ok = True
    baseline_pairs_count = 0
    replica_recipe_ids_set: set[str] = {baseline_replica_recipe_id} if baseline_replica_recipe_id else set()

    for ref_id, r_id in parsed_pairs:
        replica_recipe_ids_set.add(r_id)
        ref_e = _find_valid_rec(ref_id)
        rep_e = _find_valid_rec(r_id)
        ref_s = (
            float(ref_e["score"])
            if (ref_e is not None and isinstance(ref_e.get("score"), (int, float)))
            else None
        )
        rep_s = (
            float(rep_e["score"])
            if (rep_e is not None and isinstance(rep_e.get("score"), (int, float)))
            else None
        )
        pair_ok = (ref_s is not None) and (rep_s is not None)
        diff_val = round(abs(ref_s - rep_s), 6) if pair_ok else None
        if ref_id == baseline_recipe_id:
            baseline_pairs_count += 1
            if not pair_ok:
                all_baseline_pairs_ok = False
        if pair_ok and diff_val is not None:
            valid_noise_diffs.append(diff_val)
        noise_pair_details.append(
            {
                "ref_recipe_id": ref_id,
                "replica_recipe_id": r_id,
                "ref_score": ref_s,
                "replica_score": rep_s,
                "abs_delta": diff_val,
                "valid": pair_ok,
            }
        )

    if baseline_pairs_count > 0:
        replica_ok = all_baseline_pairs_ok and len(valid_noise_diffs) > 0
    else:
        replica_ok = (rep_rec is not None) and (eff_rep_score is not None)
        if replica_ok and eff_base_score is not None and eff_rep_score is not None:
            valid_noise_diffs.append(round(abs(eff_base_score - eff_rep_score), 6))

    noise_floor: float | None = (
        round(max(valid_noise_diffs), 6)
        if (baseline_ok and replica_ok and valid_noise_diffs)
        else None
    )

    candidate_verdicts: list[dict[str, Any]] = []
    winner: str | None = None
    winner_score: float | None = None
    winner_reason: str

    if not baseline_ok:
        winner_reason = f"missing_or_invalid_baseline:{baseline_recipe_id}"
    elif not replica_ok:
        winner_reason = f"missing_or_invalid_baseline_replica:{baseline_replica_recipe_id}"
    else:
        winner = baseline_recipe_id
        winner_score = eff_base_score
        winner_reason = "no_candidate_exceeded_baseline_plus_noise_floor"

    expected_set = set(expected_tuple)
    for e in scoped:
        rid = str(e.get("recipe_id") or "")
        if (
            not rid
            or (expected_set and rid not in expected_set)
            or rid == baseline_recipe_id
            or rid in replica_recipe_ids_set
            or e.get("replica_of") is not None
        ):
            continue
        if e.get("status") != "OK":
            continue
        sc = e.get("score")
        disq = bool(e.get("disqualified", False))
        if eff_base_score is None or not isinstance(sc, (int, float)) or isinstance(sc, bool):
            continue
        verdict = evaluate_round_keep_decision(
            candidate_score=float(sc),
            baseline_score=eff_base_score,
            replica_score=eff_rep_score if replica_ok else None,
            noise_pair_diffs=valid_noise_diffs if replica_ok else None,
            disqualified=disq,
            baseline_disqualified=not baseline_ok,
            replica_disqualified=not replica_ok,
        )
        candidate_verdicts.append(
            {
                "recipe_id": rid,
                "attempt_id": e.get("attempt_id"),
                "score": float(sc),
                "effective_score": float(e.get("effective_score", 0.0 if disq else sc)),
                **verdict,
            }
        )
        if baseline_ok and replica_ok and verdict["keep"]:
            if winner_score is None or float(sc) > winner_score:
                winner_score = float(sc)
                winner = rid
                winner_reason = (
                    f"candidate_exceeded_baseline_plus_noise_floor(delta={verdict['delta']:+.6f},"
                    f"noise_floor={verdict['noise_floor']:.6f})"
                )

    eff_gpu_type = gpu_type or (
        normalize_gpu_type(str(scoped[-1].get("gpu_type") or scoped[-1].get("gpu_name") or ""))
        if scoped and (scoped[-1].get("gpu_type") or scoped[-1].get("gpu_name"))
        else None
    )

    return {
        "schema_version": 4,
        "round_id": round_id,
        "session_attempt_id": session_attempt_id,
        "gpu_type": eff_gpu_type,
        "gpu_name": gpu_name,
        "expected_recipe_ids": list(expected_tuple),
        "present_expected_recipe_ids": present_expected,
        "missing_expected_recipe_ids": missing_expected,
        "all_expected_present": all_expected_present,
        "expected_recipe_outcomes": expected_outcomes,
        "artifacts_verified": artifacts_verified,
        "baseline_recipe_id": baseline_recipe_id,
        "baseline_replica_recipe_id": baseline_replica_recipe_id,
        "noise_replica_pairs": [list(p) for p in parsed_pairs],
        "noise_pair_details": noise_pair_details,
        "baseline_verified": baseline_ok,
        "baseline_ok": baseline_ok,
        "replica_ok": replica_ok,
        "baseline_attempt_id": (base_rec.get("attempt_id") if base_rec else baseline_attempt_id),
        "baseline_score": eff_base_score,
        "replica_attempt_id": (rep_rec.get("attempt_id") if rep_rec else replica_attempt_id),
        "replica_score": eff_rep_score if replica_ok else None,
        "noise_floor": noise_floor,
        "candidate_verdicts": candidate_verdicts,
        "winner": winner,
        "winner_reason": winner_reason,
        "round_winner_recipe_id": winner,
        "round_winner_score": winner_score,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _verify_pinned_snapshot_if_present(snapshot_dir: Path, repo_dir: Path) -> dict[str, Any]:
    """Run full pinned HF snapshot verification in a FRESH Python subprocess."""
    snap_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--repo-dir",
        str(repo_dir),
        "--verify-snapshot-only",
        str(snapshot_dir),
    ]
    proc = subprocess.run(
        snap_cmd,
        cwd=str(repo_dir),
        env=_build_repo_python_env(repo_dir),
        capture_output=True,
        text=True,
        timeout=600.0,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "unknown snapshot verification failure").strip()
        tail = detail.splitlines()[-1] if detail else "unknown"
        raise RuntimeError(
            f"Fresh-subprocess pinned HF snapshot verification FAILED (rc={proc.returncode}): {tail}"
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid JSON from fresh-subprocess snapshot verification: {proc.stdout[:200]}"
        ) from exc


def _run_preflight_in_fresh_subprocess(
    repo_dir: Path,
    *,
    timeout_sec: float = 300.0,
) -> dict[str, Any]:
    """Run ``stage_c_driver.py --run-preflight-only --require-4bit`` in a FRESH Python subprocess
    so a stale pre-pip ``torch`` module in the parent process is NEVER seen by CUDA preflight!
    """
    stage_c_driver_path = repo_dir / "train" / "stage_c_driver.py"
    preflight_cmd = [
        sys.executable,
        str(stage_c_driver_path),
        "--run-preflight-only",
        "--require-4bit",
    ]
    proc = subprocess.run(
        preflight_cmd,
        cwd=str(repo_dir),
        env=_build_repo_python_env(repo_dir),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "unknown preflight failure").strip()
        tail = detail.splitlines()[-1] if detail else "unknown"
        raise RuntimeError(
            f"Fresh-subprocess CUDA preflight FAILED (rc={proc.returncode}): {tail}"
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid JSON from fresh-subprocess CUDA preflight: {proc.stdout[:200]}"
        ) from exc


def _bootstrap_colab_env(
    *,
    repo_dir: Path,
    repo_tar: Path,
    sa_key: Path,
    stage_b_manifest: Path,
    gcs_root: str,
    data_dir: Path,
    base_model: str,
    log_fh: Any,
    hf_revision: str = PINNED_HF_MODEL_REVISION,
    expected_gpu_type: str | None = None,
    require_l4: bool = False,
    verify_manifest: bool = True,
    verify_snapshot_tokenizer: bool = True,
) -> tuple[Path, Path, str, str]:
    """Colab-only setup: activate SA, extract repo, verify code manifest, install pinned stack,
    run fail-closed CUDA preflight in a FRESH subprocess (``--run-preflight-only --require-4bit``),
    download & SHA-256 verify Stage B data, cache the PINNED HF snapshot locally, and verify
    in a FRESH subprocess that BOTH ``AutoProcessor`` (incl. ``preprocessor_config.json``) AND
    ``AutoModelForMultimodalLM`` load cleanly from the exact same local snapshot BEFORE Trial 1.
    Returns ``(train_local, val_local, gpu_name, local_snapshot_dir)``.
    """
    if sa_key.is_file():
        os.chmod(sa_key, 0o600)
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(sa_key)
        rc = subprocess.run(
            ["gcloud", "auth", "activate-service-account", f"--key-file={sa_key}"],
            check=False,
            timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
        ).returncode
        if rc != 0:
            raise RuntimeError(f"gcloud auth activate-service-account failed (rc={rc})")
        _log("Activated GCP service account.", log_fh)

    if repo_tar.is_file():
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        repo_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(repo_tar, "r:gz") as tf:
            try:
                tf.extractall(repo_dir, filter="data")
            except TypeError:
                tf.extractall(repo_dir)
        _log(f"Extracted repo tarball {repo_tar} -> {repo_dir}", log_fh)

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    src_dir = repo_dir / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    if verify_manifest:
        from ar.build_code_manifest import verify_code_manifest

        cm_info = verify_code_manifest(repo_dir, manifest_path=repo_dir / "ar" / "code_manifest.json")
        _log(
            f"Code provenance manifest PASSED: git_commit={cm_info['git_commit'][:12]} "
            f"files={cm_info['verified_files_count']} hf_rev={cm_info['hf_model_revision'][:12]}",
            log_fh,
        )

    from train import stage_c_driver

    # Check torch + install pinned Colab packages (NEVER unpinned --upgrade!)
    need_torch = True
    try:
        import torch

        need_torch = stage_c_driver.should_install_torch(
            installed_version=str(torch.__version__),
            cuda_available=bool(torch.cuda.is_available()),
            cuda_version=getattr(torch.version, "cuda", None),
        )
    except Exception:
        need_torch = True

    pip_cmd = stage_c_driver.build_pip_install_cmd(sys.executable, include_torch=need_torch)
    _log(f"Installing pinned ML packages (include_torch={need_torch})...", log_fh)
    rc = subprocess.run(pip_cmd, check=False, timeout=600).returncode
    if rc != 0:
        raise RuntimeError(f"Pinned pip install failed (rc={rc})")

    # Fail-closed CUDA + BF16 + SDPA + NF4 bitsandbytes preflight in a FRESH Python subprocess!
    preflight = _run_preflight_in_fresh_subprocess(repo_dir)
    gpu_name = str(preflight.get("gpu_name") or "")
    detected_gpu_type = normalize_gpu_type(gpu_name)
    req_gpu = (expected_gpu_type or ("L4" if require_l4 else "")).strip().upper()
    if req_gpu:
        if req_gpu not in gpu_name.upper() and detected_gpu_type != req_gpu:
            raise RuntimeError(
                f"Autoresearch session expected GPU={req_gpu!r}, but preflight detected {gpu_name!r}"
            )
    elif detected_gpu_type not in ALLOWED_GPU_TYPES:
        raise RuntimeError(
            f"Autoresearch mode requires GPU in {sorted(ALLOWED_GPU_TYPES)}, but preflight detected {gpu_name!r}"
        )
    _log(
        f"Fresh-subprocess CUDA preflight PASSED: gpu={gpu_name} (tier={detected_gpu_type}) "
        f"vram_gib={preflight.get('vram_gib')}",
        log_fh,
    )

    # Download Stage B train/val ONCE and verify SHA-256
    data_dir.mkdir(parents=True, exist_ok=True)
    train_local = data_dir / "train.jsonl"
    val_local = data_dir / "val.jsonl"
    for fname, dst in (("train.jsonl", train_local), ("val.jsonl", val_local)):
        uri = f"{gcs_root.rstrip('/')}/data/stage_B/final/{fname}"
        _log(f"Downloading {uri} -> {dst}", log_fh)
        if _gcloud_cp(uri, str(dst)) != 0:
            raise RuntimeError(f"Failed to download {uri}")

    stage_c_driver.verify_stage_b_dataset_hashes(stage_b_manifest, train_local, val_local)
    _log("Stage B SHA-256 verification PASSED.", log_fh)

    # Pre-cache PINNED base model snapshot once on local SSD and verify COMPLETE local load
    # (tokenizer SHA-256 + preprocessor_config.json + AutoProcessor + AutoModelForMultimodalLM)
    # in a FRESH Python subprocess BEFORE Trial 1!
    _log(f"Pre-caching pinned HF snapshot {base_model}@{hf_revision}...", log_fh)
    from huggingface_hub import snapshot_download

    local_snapshot_dir = str(
        snapshot_download(
            repo_id=base_model,
            revision=hf_revision,
            ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
        )
    )
    if verify_snapshot_tokenizer:
        snap_info = _verify_pinned_snapshot_if_present(Path(local_snapshot_dir), repo_dir)
        _log(
            f"Pinned HF snapshot full load verification PASSED: "
            f"processor_loaded={snap_info.get('processor_loaded')} "
            f"model_loaded={snap_info.get('model_loaded')}",
            log_fh,
        )
    _log(f"Pinned base model cached locally: {local_snapshot_dir}", log_fh)
    return train_local, val_local, gpu_name, local_snapshot_dir


def _run_trial_subprocess_with_deadline(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str],
    trial_log_path: Path,
    timeout_sec: float,
) -> tuple[int, bool]:
    """Run isolated trial subprocess in its own process group, killing cleanly on deadline."""
    with trial_log_path.open("w", encoding="utf-8") as tfh:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=env,
            stdout=tfh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=max(0.5, float(timeout_sec)))
            return int(rc), False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
            tfh.write(
                f"\n[AR_DRIVER] Killed trial subprocess after whole-trial deadline ({timeout_sec:.1f}s)\n"
            )
            tfh.flush()
            return -9, True


def run_queue_loop(
    *,
    gcs_root: str,
    repo_dir: Path,
    train_jsonl: Path,
    val_jsonl: Path,
    work_dir: Path,
    splits_manifest: Path,
    status_gcs_uris: Sequence[str],
    stop_file: Path,
    base_model: str,
    round_id: str = DEFAULT_ROUND_ID,
    expected_recipe_ids: Sequence[str] | str = DEFAULT_EXPECTED_RECIPE_IDS,
    baseline_recipe_id: str = DEFAULT_BASELINE_RECIPE_ID,
    baseline_replica_recipe_id: str = DEFAULT_BASELINE_REPLICA_RECIPE_ID,
    noise_replica_pairs: Sequence[tuple[str, str]] | str | None = None,
    fixed_steps: int = DEFAULT_FIXED_STEPS,
    trial_deadline_sec: float = DEFAULT_TRIAL_DEADLINE_SEC,
    idle_timeout_sec: float = DEFAULT_IDLE_TIMEOUT_SEC,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
    budget_limit_cu: float = DEFAULT_BUDGET_LIMIT_CU,
    graceful_stop_cu: float = DEFAULT_GRACEFUL_STOP_CU,
    est_trial_cu: float = DEFAULT_EST_TRIAL_CU,
    stop_reserve_cu: float = DEFAULT_STOP_RESERVE_CU,
    alloc_epoch_sec: float = 0.0,
    private_gcs_prefix: str = "",
    hf_revision: str = PINNED_HF_MODEL_REVISION,
    gpu_name: str = "L4",
    dry_run: bool = False,
    dry_run_pred_mode: str = "reference",
    max_trials: int = 0,
    skip_code_manifest: bool = False,
    log_fh: Any | None = None,
) -> dict[str, Any]:
    """Run the persistent queue polling loop until completion, stop-file, budget ceiling, or idle timeout."""
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    src_dir = repo_dir / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from ar.recipe_schema import RecipeValidationError, load_and_validate_recipe
    from ar.splits import materialize_and_verify_splits

    gcs_root_clean = gcs_root.rstrip("/")
    ar_gcs = f"{gcs_root_clean}/autoresearch"
    queue_gcs = f"{ar_gcs}/queue"
    results_gcs = f"{ar_gcs}/results"
    ledger_gcs = f"{ar_gcs}/ledger.jsonl"
    private_gcs = (
        private_gcs_prefix.rstrip("/")
        if private_gcs_prefix
        else f"{gcs_root_clean}/autoresearch_private"
    )
    private_attempts_gcs = f"{private_gcs}/attempts"

    expected_tuple = parse_expected_recipe_ids(expected_recipe_ids)
    session_attempt_id = f"ar_{round_id}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)
    local_ledger = work_dir / "ledger.jsonl"
    local_status = work_dir / "driver_status.json"

    if not skip_code_manifest:
        from ar.build_code_manifest import verify_code_manifest

        verify_code_manifest(repo_dir, manifest_path=repo_dir / "ar" / "code_manifest.json")

    split_check = materialize_and_verify_splits(
        train_jsonl, val_jsonl, work_dir / "_verified_splits", manifest_path=splits_manifest
    )
    _log(
        f"Verified splits manifest: train_subset={split_check['counts']['train_subset']} "
        f"dev_subset={split_check['counts']['dev_subset']} round_id={round_id} "
        f"session_attempt_id={session_attempt_id}",
        log_fh,
    )

    gpu_type = normalize_gpu_type(gpu_name)
    ledger_generation = get_gcs_object_generation(ledger_gcs)
    entries = load_existing_ledger(ledger_gcs, local_ledger)
    assert_single_gpu_type_for_round(entries, round_id=round_id, current_gpu_type=gpu_type)
    state = _extract_round_state_from_ledger(
        entries,
        round_id=round_id,
        baseline_recipe_id=baseline_recipe_id,
        baseline_replica_recipe_id=baseline_replica_recipe_id,
    )

    completed_queue_files: set[str] = state["completed_queue_files"]
    completed_recipe_ids: set[str] = state["completed_recipe_ids"]
    completed_id_to_hash: dict[str, str] = state["completed_id_to_hash"]
    completed_id_to_base_hash: dict[str, str] = state["completed_id_to_base_hash"]
    completed_hash_to_ids: dict[str, list[str]] = state["completed_hash_to_ids"]
    best_score: float | None = state["best_score"]
    best_recipe_id: str | None = state["best_recipe_id"]

    # Current-session authoritative tracking (starts False/None — NEVER inherited from stale rounds!)
    session_entries: list[dict[str, Any]] = []
    baseline_verified = False
    baseline_score: float | None = None
    baseline_attempt_id: str | None = None
    replica_score: float | None = None
    replica_attempt_id: str | None = None
    artifacts_verified = False

    cu_rate = estimate_cu_rate_for_gpu(gpu_name)
    alloc_start_epoch = float(alloc_epoch_sec) if float(alloc_epoch_sec) > 0.0 else time.time()

    trials_completed = 0
    trials_incomplete = 0
    trials_disqualified = 0
    trials_failed = 0
    trials_invalid = 0
    consecutive_crashes = 0
    attempt_seq = len(entries)
    max_observed_trial_cu = 0.0
    download_fail_counts: dict[str, int] = {}
    empty_since: float | None = None
    stop_reason = "completed"
    final_status = "DONE"
    final_rc = 0

    publish_driver_status(
        {
            "status": "RUNNING",
            "exit_code": 0,
            "round_id": round_id,
            "session_attempt_id": session_attempt_id,
            "gpu": gpu_name,
            "cu_rate_per_hr": cu_rate,
            "alloc_epoch_sec": alloc_start_epoch,
            "fixed_steps": fixed_steps,
            "trial_deadline_sec": trial_deadline_sec,
            "expected_recipe_ids": list(expected_tuple),
            "baseline_recipe_id": baseline_recipe_id,
            "baseline_verified": baseline_verified,
            "artifacts_verified": artifacts_verified,
            "trials_completed": trials_completed,
            "best_recipe_id": best_recipe_id,
            "best_score": best_score,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        local_status_path=local_status,
        status_gcs_uris=status_gcs_uris,
    )

    while True:
        elapsed_since_alloc_sec = max(0.0, time.time() - alloc_start_epoch)
        est_cu_spent = (elapsed_since_alloc_sec / 3600.0) * cu_rate

        # 1. External stop file check
        if stop_file.exists():
            stop_reason = "stop_file"
            _log(f"Stop file detected at {stop_file}; exiting cleanly.", log_fh)
            break

        # 2. Pre-poll budget check (accounting from allocation timestamp at 3.0 CU/hr!)
        effective_ceiling = (
            min(budget_limit_cu, graceful_stop_cu) if graceful_stop_cu > 0 else budget_limit_cu
        )
        if est_cu_spent + stop_reserve_cu > effective_ceiling + 1e-9:
            stop_reason = "cu_budget_limit"
            _log(
                f"Estimated CU since allocation ({est_cu_spent:.2f}) + stop_reserve ({stop_reserve_cu:.2f}) "
                f"exceeded ceiling ({effective_ceiling:.2f}); exiting cleanly.",
                log_fh,
            )
            break

        # 3. Optional trial cap
        if (
            max_trials > 0
            and (trials_completed + trials_incomplete + trials_failed + trials_invalid) >= max_trials
        ):
            stop_reason = "max_trials_reached"
            _log(f"Reached max_trials={max_trials}; exiting cleanly.", log_fh)
            break

        queued_uris = list_gcs_queue_yaml_uris(queue_gcs)
        pending_uris = [
            u for u in queued_uris if u.rsplit("/", 1)[-1] not in completed_queue_files
        ]

        if not pending_uris:
            now = time.monotonic()
            if empty_since is None:
                empty_since = now
                _log(
                    f"Queue empty ({len(completed_queue_files)} processed in {round_id}); "
                    f"will wait up to {idle_timeout_sec:.0f}s for new recipes.",
                    log_fh,
                )
            idle_elapsed = now - empty_since
            if idle_elapsed >= idle_timeout_sec:
                stop_reason = "idle_queue_timeout"
                _log(
                    f"Queue empty for {idle_elapsed:.1f}s >= {idle_timeout_sec:.0f}s; exiting cleanly.",
                    log_fh,
                )
                break
            sleep_for = min(poll_interval_sec, max(0.05, idle_timeout_sec - idle_elapsed))
            time.sleep(sleep_for)
            continue

        # 4. Pre-trial budget gate BEFORE starting EACH queued trial (from allocation epoch at 3.0 CU/hr!)
        next_trial_est_cu = max(float(est_trial_cu), float(max_observed_trial_cu))
        budget_ok, eff_ceil, proj_cu = check_pre_trial_budget(
            est_cu_spent=est_cu_spent,
            est_next_trial_cu=next_trial_est_cu,
            stop_reserve_cu=stop_reserve_cu,
            budget_limit_cu=budget_limit_cu,
            graceful_stop_cu=graceful_stop_cu,
        )
        if not budget_ok:
            stop_reason = "insufficient_budget_for_next_trial"
            _log(
                f"Pre-trial budget gate STOPPED cleanly before next trial: "
                f"spent_since_alloc={est_cu_spent:.2f} + est_trial={next_trial_est_cu:.2f} + "
                f"stop_reserve={stop_reserve_cu:.2f} = {proj_cu:.2f} CU > ceiling={eff_ceil:.2f} CU.",
                log_fh,
            )
            break

        next_uri = pending_uris[0]
        queue_file = next_uri.rsplit("/", 1)[-1]
        safe_stem = _SAFE_STEM_RE.sub("_", Path(queue_file).stem) or "recipe"
        q_local_dir = work_dir / "queue"
        q_local_dir.mkdir(parents=True, exist_ok=True)
        local_recipe = q_local_dir / queue_file

        _log(f"Pulling queued recipe: {next_uri}", log_fh)
        try:
            _gcloud_cp(next_uri, str(local_recipe))
            download_fail_counts.pop(queue_file, None)
            empty_since = None
        except GCSRPCError as exc:
            fails = download_fail_counts.get(queue_file, 0) + 1
            download_fail_counts[queue_file] = fails
            _log(
                f"WARN: Failed to download {next_uri} ({fails}/{MAX_DOWNLOAD_FAILS_PER_FILE}): {exc}",
                log_fh,
            )
            if fails >= MAX_DOWNLOAD_FAILS_PER_FILE:
                final_status = "FAILED"
                final_rc = 1
                stop_reason = f"queue_download_failed:{queue_file}"
                break
            time.sleep(min(poll_interval_sec, 2.0))
            continue

        attempt_seq += 1
        attempt_ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

        # Strictly validate recipe BEFORE launching trial
        try:
            recipe = load_and_validate_recipe(local_recipe)
        except (RecipeValidationError, FileNotFoundError) as exc:
            trials_invalid += 1
            completed_queue_files.add(queue_file)
            err_msg = str(exc)
            attempt_id = f"{safe_stem}__{attempt_ts}_a{attempt_seq:03d}"
            _log(f"REJECTED invalid recipe {queue_file} (attempt={attempt_id}): {err_msg}", log_fh)
            rej_dir = work_dir / "results" / attempt_id
            rej_dir.mkdir(parents=True, exist_ok=True)
            rej_json = rej_dir / "trial_result.json"
            rej_payload = {
                "schema_version": 2,
                "round_id": round_id,
                "attempt_id": attempt_id,
                "session_attempt_id": session_attempt_id,
                "status": "INVALID_RECIPE",
                "queue_file": queue_file,
                "error": err_msg,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            rej_json.write_text(json.dumps(rej_payload, indent=2) + "\n", encoding="utf-8")
            art_hashes = {
                "trial_result.json": _upload_immutable_artifact(
                    rej_json, f"{results_gcs}/{attempt_id}/trial_result.json"
                ),
                "recipe.yaml": _upload_immutable_artifact(
                    local_recipe, f"{results_gcs}/{attempt_id}/recipe.yaml"
                ),
            }
            inv_entry = {
                "trial_index": len(entries) + 1,
                "round_id": round_id,
                "attempt_id": attempt_id,
                "session_attempt_id": session_attempt_id,
                "queue_file": queue_file,
                "recipe_id": safe_stem,
                "recipe_hash": None,
                "replica_of": None,
                "gpu_type": gpu_type,
                "gpu_name": gpu_name,
                "status": "INVALID_RECIPE",
                "decision": "invalid_recipe",
                "disqualified": True,
                "score": None,
                "effective_score": None,
                "best_score_so_far": best_score,
                "reason": err_msg,
                "artifact_hashes": art_hashes,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            ledger_generation = append_and_sync_ledger(
                inv_entry, local_ledger, ledger_gcs, expected_generation=ledger_generation
            )
            entries.append(inv_entry)
            session_entries.append(inv_entry)
            continue

        attempt_id = f"{recipe.recipe_id}__{attempt_ts}_a{attempt_seq:03d}"

        # Item 2 (AR2): Round is strictly limited to expected_recipe_ids — reject any 7th/unexpected recipe!
        if expected_tuple and recipe.recipe_id not in expected_tuple:
            trials_invalid += 1
            completed_queue_files.add(queue_file)
            unexp_err = (
                f"rejected_unexpected_recipe: {recipe.recipe_id!r} not in expected_recipe_ids "
                f"for round {round_id}"
            )
            _log(f"REJECTED unexpected recipe {queue_file} (attempt={attempt_id}): {unexp_err}", log_fh)
            unexp_entry = {
                "trial_index": len(entries) + 1,
                "round_id": round_id,
                "attempt_id": attempt_id,
                "session_attempt_id": session_attempt_id,
                "queue_file": queue_file,
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "replica_of": recipe.replica_of,
                "gpu_type": gpu_type,
                "gpu_name": gpu_name,
                "status": "REJECTED_UNEXPECTED_RECIPE",
                "decision": "rejected_unexpected_recipe",
                "disqualified": True,
                "score": None,
                "effective_score": None,
                "best_score_so_far": best_score,
                "reason": unexp_err,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            ledger_generation = append_and_sync_ledger(
                unexp_entry, local_ledger, ledger_gcs, expected_generation=ledger_generation
            )
            entries.append(unexp_entry)
            session_entries.append(unexp_entry)
            continue

        # Reject duplicate recipe_id OR duplicate recipe_hash without valid explicit replica_of.
        # For explicit replica_of (same-seed OR cross-seed noise replica), all non-seed hyperparams
        # must match the target recipe_id while allowing a different optimization.seed.
        recipe_base_hash = recipe.hyperparams_hash_ignoring_seed()
        dup_err: str | None = None
        if recipe.recipe_id in completed_recipe_ids:
            dup_err = f"duplicate_recipe_id: {recipe.recipe_id!r} already completed in round {round_id}"
        elif recipe.replica_of is not None:
            ref_base_hash = completed_id_to_base_hash.get(recipe.replica_of)
            if ref_base_hash is None:
                dup_err = (
                    f"invalid_replica_of: target {recipe.replica_of!r} has not completed in round {round_id} yet"
                )
            elif ref_base_hash != recipe_base_hash:
                dup_err = (
                    f"invalid_replica_of: non-seed hyperparams hash {recipe_base_hash[:12]} does not match "
                    f"target {recipe.replica_of!r} ({ref_base_hash[:12]})"
                )
        elif recipe.recipe_hash in completed_hash_to_ids:
            dup_err = (
                f"duplicate_recipe_hash_without_replica_of: {recipe.recipe_hash[:12]} already "
                f"completed as {completed_hash_to_ids[recipe.recipe_hash]}; set explicit replica_of"
            )

        if dup_err is not None:
            trials_invalid += 1
            completed_queue_files.add(queue_file)
            _log(f"REJECTED {queue_file} (attempt={attempt_id}): {dup_err}", log_fh)
            dup_entry = {
                "trial_index": len(entries) + 1,
                "round_id": round_id,
                "attempt_id": attempt_id,
                "session_attempt_id": session_attempt_id,
                "queue_file": queue_file,
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "replica_of": recipe.replica_of,
                "gpu_type": gpu_type,
                "gpu_name": gpu_name,
                "status": "INVALID_RECIPE",
                "decision": "invalid_recipe",
                "disqualified": True,
                "score": None,
                "effective_score": None,
                "best_score_so_far": best_score,
                "reason": dup_err,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            ledger_generation = append_and_sync_ledger(
                dup_entry, local_ledger, ledger_gcs, expected_generation=ledger_generation
            )
            entries.append(dup_entry)
            session_entries.append(dup_entry)
            continue

        trial_out_dir = work_dir / "results" / attempt_id
        trial_private_dir = work_dir / "private" / attempt_id
        for d in (trial_out_dir, trial_private_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        trial_log_path = trial_private_dir / "trial.log"

        # Reserve upload window inside trial_deadline_sec so status is finalized BEFORE upload!
        upload_reserve_sec = min(60.0, max(0.2, float(trial_deadline_sec) * 0.1))
        compute_deadline_sec = max(0.1, float(trial_deadline_sec) - upload_reserve_sec)

        cmd = [
            sys.executable,
            "-m",
            "ar.run_trial",
            "--recipe",
            str(local_recipe),
            "--train-jsonl",
            str(train_jsonl),
            "--val-jsonl",
            str(val_jsonl),
            "--out-dir",
            str(trial_out_dir),
            "--private-out-dir",
            str(trial_private_dir),
            "--splits-manifest",
            str(splits_manifest),
            "--code-manifest",
            str(repo_dir / "ar" / "code_manifest.json"),
            "--base-model",
            base_model,
            "--hf-revision",
            hf_revision,
            "--fixed-steps",
            str(fixed_steps),
            "--trial-deadline-sec",
            str(compute_deadline_sec),
        ]
        if skip_code_manifest:
            cmd.append("--skip-code-manifest")
        if dry_run:
            cmd.extend(["--dry-run", "--dry-run-pred-mode", dry_run_pred_mode])

        env = _build_repo_python_env(repo_dir)

        _log(
            f"Starting isolated trial round={round_id} attempt_id={attempt_id} "
            f"recipe_id={recipe.recipe_id} hash={recipe.recipe_hash[:12]} "
            f"fixed_steps={fixed_steps} deadline={trial_deadline_sec:.0f}s "
            f"(compute={compute_deadline_sec:.1f}s) dry_run={dry_run}",
            log_fh,
        )
        t_trial_0 = time.monotonic()
        proc_rc, killed_on_deadline = _run_trial_subprocess_with_deadline(
            cmd,
            cwd=repo_dir,
            env=env,
            trial_log_path=trial_log_path,
            timeout_sec=trial_deadline_sec,
        )
        elapsed_after_subproc = time.monotonic() - t_trial_0
        result_json_path = trial_out_dir / "trial_result.json"
        dev_preds_path = trial_private_dir / "dev_predictions.json"

        completed_queue_files.add(queue_file)
        shared_dest = f"{results_gcs}/{attempt_id}"
        private_dest = f"{private_attempts_gcs}/{attempt_id}"

        if proc_rc == 0 and not killed_on_deadline and result_json_path.is_file():
            res = json.loads(result_json_path.read_text(encoding="utf-8"))
            tr_info = res["training"]
            metrics = res.get("metrics")

            # Item 3 (AR2): ONE shared whole-trial deadline (t_trial_0 + trial_deadline_sec)
            # covering subprocess + ALL sequential uploads; remaining timeout strictly shrinks
            # before each upload, and trial_result.json is finalized & uploaded LAST so
            # trial_result.json and ledger.jsonl NEVER contradict and >3000s is NEVER OK!
            t_deadline = t_trial_0 + float(trial_deadline_sec)
            trial_status = str(res.get("status") or "INCOMPLETE")
            incomplete_reason = res.get("incomplete_reason")
            if trial_status == "OK" and (
                metrics is None
                or not tr_info.get("scheduler_horizon_matched")
                or elapsed_after_subproc >= trial_deadline_sec
            ):
                trial_status = "INCOMPLETE"
                if incomplete_reason is None:
                    if not tr_info.get("scheduler_horizon_matched"):
                        incomplete_reason = "scheduler_horizon_not_matched"
                    elif metrics is None:
                        incomplete_reason = "missing_metrics"
                    else:
                        incomplete_reason = (
                            f"whole_trial_deadline_exceeded_before_upload("
                            f"{elapsed_after_subproc:.1f}s>={trial_deadline_sec:.1f}s)"
                        )

            def _upload_with_shared_budget(
                local_p: Path,
                remote_uri: str,
                *,
                label: str,
            ) -> dict[str, Any]:
                nonlocal trial_status, incomplete_reason, metrics
                now_t = time.monotonic()
                rem_t = t_deadline - now_t
                if trial_status == "OK" and rem_t <= 0.0:
                    trial_status = "INCOMPLETE"
                    incomplete_reason = (
                        f"whole_trial_deadline_exceeded_before_{label}_upload("
                        f"{now_t - t_trial_0:.1f}s>={trial_deadline_sec:.1f}s)"
                    )
                    metrics = None
                eff_timeout = (
                    max(0.5, min(DEFAULT_GCLOUD_CP_TIMEOUT_SEC, rem_t))
                    if trial_status == "OK"
                    else DEFAULT_GCLOUD_CP_TIMEOUT_SEC
                )
                try:
                    info = _upload_immutable_artifact(local_p, remote_uri, timeout=eff_timeout)
                except GCSRPCError:
                    if trial_status == "OK" and time.monotonic() >= t_deadline:
                        trial_status = "INCOMPLETE"
                        incomplete_reason = (
                            f"whole_trial_deadline_exceeded_on_{label}_upload_timeout("
                            f"{time.monotonic() - t_trial_0:.1f}s>={trial_deadline_sec:.1f}s)"
                        )
                        metrics = None
                        info = _upload_immutable_artifact(
                            local_p, remote_uri, timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC
                        )
                    else:
                        raise
                after_t = time.monotonic()
                if trial_status == "OK" and after_t > t_deadline:
                    trial_status = "INCOMPLETE"
                    incomplete_reason = (
                        f"whole_trial_deadline_exceeded_during_{label}_upload("
                        f"{after_t - t_trial_0:.1f}s>{trial_deadline_sec:.1f}s)"
                    )
                    metrics = None
                return info

            # 1. Upload supporting artifacts FIRST under the shared 3000s deadline;
            # 2. Finalize status ONCE BEFORE uploading trial_result.json (status is NEVER mutated afterwards);
            # 3. Upload trial_result.json with its own fixed independent timeout (90s, <=3 retries);
            # 4. On ArtifactConflictError (412 with different SHA-256), record FAILED `artifact_conflict`
            #    in ledger and continue to the next queued trial without crashing the driver!
            try:
                artifact_hashes: dict[str, dict[str, Any]] = {
                    "recipe.yaml": _upload_with_shared_budget(
                        local_recipe,
                        f"{shared_dest}/recipe.yaml",
                        label="recipe",
                    ),
                }
                private_artifact_hashes: dict[str, dict[str, Any]] = {}
                if dev_preds_path.is_file():
                    private_artifact_hashes["dev_predictions.json"] = _upload_with_shared_budget(
                        dev_preds_path,
                        f"{private_dest}/dev_predictions.json",
                        label="dev_predictions",
                    )
                if trial_log_path.is_file():
                    private_artifact_hashes["trial.log"] = _upload_with_shared_budget(
                        trial_log_path,
                        f"{private_dest}/trial.log",
                        label="trial_log",
                    )

                # Single final deadline check BEFORE writing & uploading trial_result.json.
                # Once finalized here, status NEVER changes (even if final upload is slow)!
                if trial_status == "OK" and time.monotonic() >= t_deadline:
                    trial_status = "INCOMPLETE"
                    incomplete_reason = (
                        f"whole_trial_deadline_exceeded_before_result_upload("
                        f"{time.monotonic() - t_trial_0:.1f}s>={trial_deadline_sec:.1f}s)"
                    )
                    metrics = None

                res["round_id"] = round_id
                res["attempt_id"] = attempt_id
                res["session_attempt_id"] = session_attempt_id
                res["status"] = trial_status
                res["incomplete_reason"] = incomplete_reason
                if trial_status != "OK":
                    res["metrics"] = None
                result_json_path.write_text(
                    json.dumps(res, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                result_gcs_uri = f"{shared_dest}/trial_result.json"
                artifact_hashes["trial_result.json"] = _upload_immutable_artifact(
                    result_json_path,
                    result_gcs_uri,
                    timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC,
                )
            except ArtifactConflictError as conflict_exc:
                trials_failed += 1
                trial_wall = time.monotonic() - t_trial_0
                trial_est_cu = (trial_wall / 3600.0) * cu_rate
                conflict_reason = str(conflict_exc)
                if not conflict_reason.startswith("artifact_conflict"):
                    conflict_reason = f"artifact_conflict:{conflict_reason}"
                _log(f"FAILED attempt_id={attempt_id} reason={conflict_reason}", log_fh)
                conflict_entry = {
                    "trial_index": len(entries) + 1,
                    "round_id": round_id,
                    "attempt_id": attempt_id,
                    "session_attempt_id": session_attempt_id,
                    "queue_file": queue_file,
                    "recipe_id": recipe.recipe_id,
                    "recipe_hash": recipe.recipe_hash,
                    "replica_of": recipe.replica_of,
                    "gpu_type": gpu_type,
                    "gpu_name": gpu_name,
                    "status": "FAILED",
                    "decision": "failed",
                    "disqualified": True,
                    "reason": conflict_reason,
                    "score": None,
                    "effective_score": None,
                    "duration_sec": round(trial_wall, 2),
                    "est_cu": round(trial_est_cu, 4),
                    "best_score_so_far": best_score,
                    "best_recipe_id": best_recipe_id,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                ledger_generation = append_and_sync_ledger(
                    conflict_entry, local_ledger, ledger_gcs, expected_generation=ledger_generation
                )
                entries.append(conflict_entry)
                session_entries.append(conflict_entry)
                continue

            trial_wall = time.monotonic() - t_trial_0
            trial_est_cu = (trial_wall / 3600.0) * cu_rate
            if trial_est_cu > max_observed_trial_cu:
                max_observed_trial_cu = trial_est_cu

            if trial_status != "OK" or metrics is None:
                consecutive_crashes = 0
                trials_incomplete += 1
                ledger_entry = {
                    "trial_index": len(entries) + 1,
                    "round_id": round_id,
                    "attempt_id": attempt_id,
                    "session_attempt_id": session_attempt_id,
                    "queue_file": queue_file,
                    "recipe_id": recipe.recipe_id,
                    "recipe_hash": recipe.recipe_hash,
                    "recipe_base_hash": recipe_base_hash,
                    "replica_of": recipe.replica_of,
                    "train_seed": recipe.optimization.seed,
                    "gpu_type": gpu_type,
                    "gpu_name": gpu_name,
                    "git_commit": res.get("git_commit"),
                    "hf_model_revision": tr_info.get("hf_model_revision"),
                    "code_manifest_sha256": (res.get("code_manifest") or {}).get("code_manifest_sha256"),
                    "score_formula_version": res.get("formula_version"),
                    "status": "INCOMPLETE",
                    "decision": "incomplete",
                    "disqualified": True,
                    "reason": incomplete_reason or "incomplete_before_fixed_steps",
                    "score": None,
                    "effective_score": None,
                    "steps": tr_info.get("steps"),
                    "fixed_steps": tr_info.get("fixed_steps"),
                    "scheduler_horizon_matched": tr_info.get("scheduler_horizon_matched"),
                    "sec_per_step": tr_info.get("sec_per_step"),
                    "vram_telemetry": tr_info.get("vram_telemetry"),
                    "duration_sec": round(trial_wall, 2),
                    "est_cu": round(trial_est_cu, 4),
                    "best_score_so_far": best_score,
                    "best_recipe_id": best_recipe_id,
                    "result_gcs_uri": result_gcs_uri,
                    "artifact_hashes": artifact_hashes,
                    "private_artifact_hashes": private_artifact_hashes,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                ledger_generation = append_and_sync_ledger(
                    ledger_entry, local_ledger, ledger_gcs, expected_generation=ledger_generation
                )
                entries.append(ledger_entry)
                session_entries.append(ledger_entry)
                _log(
                    f"INCOMPLETE attempt_id={attempt_id} steps={tr_info.get('steps')}/{fixed_steps} "
                    f"wall={trial_wall:.1f}s reason={ledger_entry['reason']}",
                    log_fh,
                )
                continue

            consecutive_crashes = 0
            trials_completed += 1
            score_val = float(metrics["score"])
            disqualified = bool(metrics.get("disqualified", False))
            disq_reasons = list(metrics.get("disqualification_reasons") or [])
            effective_score = 0.0 if disqualified else float(metrics.get("effective_score", score_val))

            if disqualified:
                trials_disqualified += 1
                decision = "disqualified"
                reason = "disqualified:" + ",".join(disq_reasons)
            elif recipe.recipe_id == baseline_recipe_id:
                decision = "baseline"
                reason = "verified_round_baseline"
                baseline_verified = True
                baseline_score = score_val
                baseline_attempt_id = attempt_id
                if best_score is None or score_val > best_score:
                    best_score = score_val
                    best_recipe_id = recipe.recipe_id
            elif recipe.recipe_id == baseline_replica_recipe_id:
                decision = "baseline_replica"
                replica_score = score_val
                replica_attempt_id = attempt_id
                nf = abs(baseline_score - score_val) if baseline_score is not None else None
                reason = (
                    f"baseline_noise_replica(noise_floor={nf:.6f})"
                    if nf is not None
                    else "baseline_noise_replica(missing_baseline)"
                )
            elif baseline_score is None:
                decision = "pending_baseline"
                reason = "completed_before_verified_baseline"
            elif replica_score is None:
                # Never mark keep before replica 05 calibrates noise floor!
                decision = "pending_replica_calibration"
                reason = f"awaiting_baseline_replica:{baseline_replica_recipe_id}"
            else:
                verdict = evaluate_round_keep_decision(
                    candidate_score=score_val,
                    baseline_score=baseline_score,
                    replica_score=replica_score,
                    disqualified=False,
                )
                if verdict["keep"]:
                    decision = "keep"
                    reason = (
                        f"improved_over_baseline_by_{verdict['delta']:+.6f}"
                        f"(noise_floor={verdict['noise_floor']:.6f})"
                    )
                    if best_score is None or score_val > best_score:
                        best_score = score_val
                        best_recipe_id = recipe.recipe_id
                else:
                    decision = "discard"
                    reason = (
                        f"not_above_noise_band(delta={verdict['delta']:+.6f},"
                        f"noise_floor={verdict['noise_floor']:.6f})"
                    )

            completed_recipe_ids.add(recipe.recipe_id)
            completed_id_to_hash[recipe.recipe_id] = recipe.recipe_hash
            completed_id_to_base_hash[recipe.recipe_id] = recipe_base_hash
            completed_hash_to_ids.setdefault(recipe.recipe_hash, [])
            if recipe.recipe_id not in completed_hash_to_ids[recipe.recipe_hash]:
                completed_hash_to_ids[recipe.recipe_hash].append(recipe.recipe_id)

            ledger_entry = {
                "trial_index": len(entries) + 1,
                "round_id": round_id,
                "attempt_id": attempt_id,
                "session_attempt_id": session_attempt_id,
                "queue_file": queue_file,
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "recipe_base_hash": recipe_base_hash,
                "replica_of": recipe.replica_of,
                "train_seed": recipe.optimization.seed,
                "gpu_type": gpu_type,
                "gpu_name": gpu_name,
                "git_commit": res.get("git_commit"),
                "hf_model_revision": tr_info.get("hf_model_revision"),
                "code_manifest_sha256": (res.get("code_manifest") or {}).get("code_manifest_sha256"),
                "score_formula_version": res.get("formula_version"),
                "status": "OK",
                "decision": decision,
                "disqualified": disqualified,
                "disqualification_reasons": disq_reasons,
                "reason": reason,
                "score": score_val,
                "effective_score": effective_score,
                "eval_loss": metrics["eval_loss"],
                "eval_loss_norm": metrics["eval_loss_norm"],
                "behavior_score": metrics["behavior_score"],
                "tool_call_rate": metrics["tool_call_rate"],
                "reply_language_rate": metrics["reply_language_rate"],
                "consent_off_rate": metrics["consent_off_rate"],
                "guest_isolation_rate": metrics["guest_isolation_rate"],
                "channel_leak_rate": metrics["channel_leak_rate"],
                "steps": tr_info["steps"],
                "fixed_steps": tr_info["fixed_steps"],
                "scheduler_horizon_matched": tr_info["scheduler_horizon_matched"],
                "sec_per_step": tr_info["sec_per_step"],
                "peak_vram_mib": tr_info["peak_vram_mib"],
                "vram_telemetry": tr_info.get("vram_telemetry"),
                "duration_sec": round(trial_wall, 2),
                "est_cu": round(trial_est_cu, 4),
                "best_score_so_far": best_score,
                "best_recipe_id": best_recipe_id,
                "result_gcs_uri": f"{shared_dest}/trial_result.json",
                "artifact_hashes": artifact_hashes,
                "private_artifact_hashes": private_artifact_hashes,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            ledger_generation = append_and_sync_ledger(
                ledger_entry, local_ledger, ledger_gcs, expected_generation=ledger_generation
            )
            entries.append(ledger_entry)
            session_entries.append(ledger_entry)
            _log(
                f"COMPLETED attempt_id={attempt_id} score={score_val:.6f} "
                f"effective={effective_score:.6f} disq={disqualified} "
                f"eval_loss={metrics['eval_loss']:.4f} beh={metrics['behavior_score']:.4f} "
                f"decision={decision} best={best_score}",
                log_fh,
            )
        else:
            trial_wall = time.monotonic() - t_trial_0
            trial_est_cu = (trial_wall / 3600.0) * cu_rate
            if trial_est_cu > max_observed_trial_cu:
                max_observed_trial_cu = trial_est_cu

            status_label = "INCOMPLETE" if killed_on_deadline else "FAILED"
            decision_label = "incomplete" if killed_on_deadline else "failed"
            if killed_on_deadline:
                trials_incomplete += 1
                err_reason = f"killed_on_whole_trial_deadline({trial_wall:.1f}s)"
            else:
                trials_failed += 1
                consecutive_crashes += 1
                err_reason = f"trial_subprocess_failed_rc_{proc_rc}"

            # Finalize trial_result.json BEFORE uploading so result & ledger always agree!
            fail_result_payload = {
                "schema_version": 2,
                "round_id": round_id,
                "attempt_id": attempt_id,
                "session_attempt_id": session_attempt_id,
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "recipe_base_hash": recipe_base_hash,
                "replica_of": recipe.replica_of,
                "train_seed": recipe.optimization.seed,
                "gpu_type": gpu_type,
                "gpu_name": gpu_name,
                "status": status_label,
                "incomplete_reason": err_reason if status_label == "INCOMPLETE" else None,
                "error": err_reason,
                "metrics": None,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            result_json_path.write_text(
                json.dumps(fail_result_payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            try:
                artifact_hashes = {
                    "trial_result.json": _upload_immutable_artifact(
                        result_json_path,
                        f"{shared_dest}/trial_result.json",
                        timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC,
                    ),
                    "recipe.yaml": _upload_immutable_artifact(
                        local_recipe,
                        f"{shared_dest}/recipe.yaml",
                        timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC,
                    ),
                }
                private_artifact_hashes = {}
                if trial_log_path.is_file():
                    private_artifact_hashes["trial.log"] = _upload_immutable_artifact(
                        trial_log_path,
                        f"{private_dest}/trial.log",
                        timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC,
                    )
            except ArtifactConflictError as conflict_exc:
                status_label = "FAILED"
                decision_label = "failed"
                err_reason = str(conflict_exc)
                if not err_reason.startswith("artifact_conflict"):
                    err_reason = f"artifact_conflict:{err_reason}"
                artifact_hashes = {}
                private_artifact_hashes = {}

            fail_entry = {
                "trial_index": len(entries) + 1,
                "round_id": round_id,
                "attempt_id": attempt_id,
                "session_attempt_id": session_attempt_id,
                "queue_file": queue_file,
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "recipe_base_hash": recipe_base_hash,
                "replica_of": recipe.replica_of,
                "train_seed": recipe.optimization.seed,
                "gpu_type": gpu_type,
                "gpu_name": gpu_name,
                "status": status_label,
                "decision": decision_label,
                "disqualified": True,
                "reason": err_reason,
                "score": None,
                "effective_score": None,
                "duration_sec": round(trial_wall, 2),
                "est_cu": round(trial_est_cu, 4),
                "best_score_so_far": best_score,
                "best_recipe_id": best_recipe_id,
                "result_gcs_uri": f"{shared_dest}/trial_result.json",
                "artifact_hashes": artifact_hashes,
                "private_artifact_hashes": private_artifact_hashes,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            ledger_generation = append_and_sync_ledger(
                fail_entry, local_ledger, ledger_gcs, expected_generation=ledger_generation
            )
            entries.append(fail_entry)
            session_entries.append(fail_entry)
            _log(
                f"{status_label} attempt_id={attempt_id} rc={proc_rc} "
                f"(consecutive_crashes={consecutive_crashes}/{MAX_CONSECUTIVE_CRASHES})",
                log_fh,
            )
            if consecutive_crashes >= MAX_CONSECUTIVE_CRASHES:
                final_status = "FAILED"
                final_rc = 1
                stop_reason = "max_consecutive_trial_crashes"
                break

    # Build authoritative round_summary.json strictly for THIS round & THIS session!
    round_summary = _build_round_summary(
        session_attempt_id=session_attempt_id,
        baseline_recipe_id=baseline_recipe_id,
        baseline_verified=baseline_verified,
        baseline_score=baseline_score,
        baseline_attempt_id=baseline_attempt_id,
        replica_score=replica_score,
        replica_attempt_id=replica_attempt_id,
        entries=entries,
        round_id=round_id,
        expected_recipe_ids=expected_tuple,
        baseline_replica_recipe_id=baseline_replica_recipe_id,
        noise_replica_pairs=noise_replica_pairs,
        session_entries=session_entries,
        gpu_type=gpu_type,
        gpu_name=gpu_name,
    )
    artifacts_verified = bool(round_summary["artifacts_verified"])
    all_expected_present = bool(round_summary["all_expected_present"])
    baseline_ok = bool(round_summary["baseline_ok"])
    replica_ok = bool(round_summary["replica_ok"])

    round_summary_local = work_dir / "round_summary.json"
    round_summary_local.write_text(
        json.dumps(round_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    round_summary_gcs_uri = f"{ar_gcs}/round_summary_{round_id}_{session_attempt_id}.json"
    _gcloud_cp(str(round_summary_local), round_summary_gcs_uri)
    _gcloud_cp(str(round_summary_local), f"{ar_gcs}/latest_round_summary_{round_id}.json")

    # Blocker 3: DONE ONLY when ALL expected recipes of current round have terminal records
    # from THIS session, baseline_ok == True, AND artifacts_verified == True!
    round_valid_trials = sum(
        1 for e in session_entries if e.get("status") == "OK" and not e.get("disqualified", False)
    )
    if final_status == "DONE":
        if not all_expected_present:
            final_status = "FAILED"
            final_rc = 1
            stop_reason = (
                f"incomplete_round_missing_recipes:"
                f"{','.join(round_summary['missing_expected_recipe_ids'])}"
            )
        elif not baseline_ok:
            final_status = "FAILED"
            final_rc = 1
            stop_reason = f"missing_valid_baseline:{baseline_recipe_id}"
        elif not artifacts_verified:
            final_status = "FAILED"
            final_rc = 1
            stop_reason = "artifact_verification_failed"

    total_elapsed_since_alloc = max(0.0, time.time() - alloc_start_epoch)
    summary = {
        "status": final_status,
        "exit_code": final_rc,
        "stop_reason": stop_reason,
        "round_id": round_id,
        "session_attempt_id": session_attempt_id,
        "gpu": gpu_name,
        "gpu_type": gpu_type,
        "cu_rate_per_hr": cu_rate,
        "alloc_epoch_sec": alloc_start_epoch,
        "fixed_steps": fixed_steps,
        "trial_deadline_sec": trial_deadline_sec,
        "expected_recipe_ids": list(expected_tuple),
        "present_expected_recipe_ids": round_summary["present_expected_recipe_ids"],
        "missing_expected_recipe_ids": round_summary["missing_expected_recipe_ids"],
        "all_expected_present": all_expected_present,
        "baseline_recipe_id": baseline_recipe_id,
        "baseline_replica_recipe_id": baseline_replica_recipe_id,
        "baseline_verified": baseline_ok,
        "baseline_ok": baseline_ok,
        "replica_ok": replica_ok,
        "baseline_attempt_id": round_summary["baseline_attempt_id"],
        "baseline_score": round_summary["baseline_score"],
        "replica_attempt_id": round_summary["replica_attempt_id"],
        "replica_score": round_summary["replica_score"],
        "noise_floor": round_summary["noise_floor"],
        "winner": round_summary["winner"],
        "winner_reason": round_summary["winner_reason"],
        "round_winner_recipe_id": round_summary["round_winner_recipe_id"],
        "round_winner_score": round_summary["round_winner_score"],
        "artifacts_verified": artifacts_verified,
        "ledger_generation": ledger_generation,
        "trials_completed": trials_completed,
        "trials_incomplete": trials_incomplete,
        "trials_disqualified": trials_disqualified,
        "trials_failed": trials_failed,
        "trials_invalid": trials_invalid,
        "round_valid_trials": round_valid_trials,
        "best_recipe_id": best_recipe_id,
        "best_score": best_score,
        "session_duration_sec": round(total_elapsed_since_alloc, 2),
        "est_cu_spent": round((total_elapsed_since_alloc / 3600.0) * cu_rate, 3),
        "ledger_gcs_uri": ledger_gcs,
        "private_gcs_prefix": private_gcs,
        "round_summary_gcs_uri": round_summary_gcs_uri,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    publish_driver_status(
        summary,
        local_status_path=local_status,
        status_gcs_uris=status_gcs_uris,
    )
    print(f"STAGE_C_STATUS={final_status} STAGE_C_EXIT_CODE={final_rc}", flush=True)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Persistent Colab queue driver for Capri Autoresearch (v2)."
    )
    parser.add_argument("--gcs-root", default=DEFAULT_GCS_ROOT)
    parser.add_argument("--private-gcs-prefix", default="")
    parser.add_argument("--status-gcs-uri", default="")
    parser.add_argument("--stage-b-manifest", type=Path, default=Path("/content/stage_B_manifest.json"))
    parser.add_argument("--repo-dir", type=Path, default=_COLAB_REPO_DIR)
    parser.add_argument("--repo-tar", type=Path, default=DEFAULT_REPO_TAR)
    parser.add_argument("--sa-key", type=Path, default=DEFAULT_SA_KEY)
    parser.add_argument("--work-dir", type=Path, default=Path("/content/ar_work"))
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--splits-manifest", type=Path, default=None)
    parser.add_argument("--base-model", default=PINNED_HF_MODEL_ID)
    parser.add_argument("--hf-revision", default=PINNED_HF_MODEL_REVISION)
    parser.add_argument("--round-id", default=DEFAULT_ROUND_ID)
    parser.add_argument(
        "--expected-recipe-ids",
        default=",".join(DEFAULT_EXPECTED_RECIPE_IDS),
        help="Comma-separated recipe_ids required to have terminal records in this session for DONE.",
    )
    parser.add_argument("--baseline-recipe-id", default=DEFAULT_BASELINE_RECIPE_ID)
    parser.add_argument("--baseline-replica-recipe-id", default=DEFAULT_BASELINE_REPLICA_RECIPE_ID)
    parser.add_argument(
        "--noise-replica-pairs",
        default="",
        help="Optional comma-separated 'ref_id:replica_id' noise calibration pairs (e.g. 'r1_00:r1_06,r1_03:r1_07').",
    )
    parser.add_argument(
        "--expected-gpu-type",
        default="",
        help="Optional expected GPU tier label (H100|A100|L4) enforced during CUDA preflight.",
    )
    parser.add_argument("--fixed-steps", type=int, default=DEFAULT_FIXED_STEPS)
    parser.add_argument("--trial-deadline-sec", type=float, default=DEFAULT_TRIAL_DEADLINE_SEC)
    parser.add_argument("--idle-timeout-sec", type=float, default=DEFAULT_IDLE_TIMEOUT_SEC)
    parser.add_argument("--poll-interval-sec", type=float, default=DEFAULT_POLL_INTERVAL_SEC)
    parser.add_argument("--budget-limit-cu", type=float, default=DEFAULT_BUDGET_LIMIT_CU)
    parser.add_argument("--graceful-stop-cu", type=float, default=DEFAULT_GRACEFUL_STOP_CU)
    parser.add_argument("--est-trial-cu", type=float, default=DEFAULT_EST_TRIAL_CU)
    parser.add_argument("--stop-reserve-cu", type=float, default=DEFAULT_STOP_RESERVE_CU)
    parser.add_argument(
        "--alloc-epoch-sec",
        type=float,
        default=0.0,
        help="Unix epoch seconds when GPU allocation was requested (used for CU accounting incl. bootstrap).",
    )
    parser.add_argument("--stop-file", type=Path, default=DEFAULT_STOP_FILE)
    parser.add_argument("--max-trials", type=int, default=0)
    parser.add_argument("--skip-code-manifest", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-pred-mode", choices=("reference", "empty"), default="reference")
    parser.add_argument(
        "--verify-snapshot-only",
        type=Path,
        default=None,
        help="Internal fresh-subprocess mode: verify full pinned HF snapshot (processor+model) and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    driver_start_epoch = time.time()
    args = parse_args(argv)

    if args.verify_snapshot_only is not None:
        repo_dir = (
            args.repo_dir
            if args.repo_dir.is_dir()
            else Path(__file__).resolve().parent.parent
        )
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        if (repo_dir / "src").is_dir() and str(repo_dir / "src") not in sys.path:
            sys.path.insert(0, str(repo_dir / "src"))
        info = verify_full_pinned_snapshot_local(args.verify_snapshot_only, load_model_weights=True)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    gcs_root = args.gcs_root.rstrip("/")
    private_gcs = (
        args.private_gcs_prefix.rstrip("/")
        if args.private_gcs_prefix
        else f"{gcs_root}/autoresearch_private"
    )
    canonical_status_uri = f"{gcs_root}/autoresearch/driver_status.json"
    status_uris = [canonical_status_uri]
    if args.status_gcs_uri and args.status_gcs_uri != canonical_status_uri:
        status_uris.append(args.status_gcs_uri)

    eff_alloc_epoch = float(args.alloc_epoch_sec) if float(args.alloc_epoch_sec) > 0.0 else driver_start_epoch

    args.work_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.work_dir / "driver.log"
    exit_code = 1
    driver_log_session_id = f"driver_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    try:
        with log_path.open("a", encoding="utf-8") as log_fh:
            if args.dry_run:
                repo_dir = (
                    args.repo_dir
                    if args.repo_dir.is_dir()
                    else Path(__file__).resolve().parent.parent
                )
                if args.train_jsonl is None or args.val_jsonl is None:
                    raise ValueError("--dry-run requires --train-jsonl and --val-jsonl")
                train_local = args.train_jsonl
                val_local = args.val_jsonl
                gpu_name = "CPU_DRY_RUN"
                resolved_model = args.base_model
            else:
                repo_dir = args.repo_dir
                train_local, val_local, gpu_name, resolved_model = _bootstrap_colab_env(
                    repo_dir=repo_dir,
                    repo_tar=args.repo_tar,
                    sa_key=args.sa_key,
                    stage_b_manifest=args.stage_b_manifest,
                    gcs_root=gcs_root,
                    data_dir=args.work_dir / "stage_b_data",
                    base_model=args.base_model,
                    hf_revision=args.hf_revision,
                    expected_gpu_type=(args.expected_gpu_type or None),
                    log_fh=log_fh,
                )

            splits_manifest = args.splits_manifest or (repo_dir / "ar" / "splits_manifest_v2.json")
            if not splits_manifest.is_file():
                splits_manifest = repo_dir / "ar" / "splits_manifest.json"
            summary = run_queue_loop(
                gcs_root=gcs_root,
                repo_dir=repo_dir,
                train_jsonl=train_local,
                val_jsonl=val_local,
                work_dir=args.work_dir,
                splits_manifest=splits_manifest,
                status_gcs_uris=status_uris,
                stop_file=args.stop_file,
                base_model=resolved_model,
                round_id=args.round_id,
                expected_recipe_ids=args.expected_recipe_ids,
                baseline_recipe_id=args.baseline_recipe_id,
                baseline_replica_recipe_id=args.baseline_replica_recipe_id,
                noise_replica_pairs=args.noise_replica_pairs,
                fixed_steps=args.fixed_steps,
                trial_deadline_sec=args.trial_deadline_sec,
                idle_timeout_sec=args.idle_timeout_sec,
                poll_interval_sec=args.poll_interval_sec,
                budget_limit_cu=args.budget_limit_cu,
                graceful_stop_cu=args.graceful_stop_cu,
                est_trial_cu=args.est_trial_cu,
                stop_reserve_cu=args.stop_reserve_cu,
                alloc_epoch_sec=eff_alloc_epoch,
                private_gcs_prefix=private_gcs,
                hf_revision=args.hf_revision,
                gpu_name=gpu_name,
                dry_run=args.dry_run,
                dry_run_pred_mode=args.dry_run_pred_mode,
                max_trials=args.max_trials,
                skip_code_manifest=args.skip_code_manifest,
                log_fh=log_fh,
            )
            exit_code = int(summary.get("exit_code", 1))
            driver_log_session_id = str(summary.get("session_attempt_id") or driver_log_session_id)
    except Exception as exc:
        err_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            with log_path.open("a", encoding="utf-8") as err_fh:
                err_fh.write(f"[{err_ts}] ERROR: {exc}\n")
        except OSError:
            pass
        err_payload = {
            "status": "FAILED",
            "exit_code": 1,
            "round_id": args.round_id,
            "error": str(exc),
            "timestamp_utc": err_ts,
        }
        try:
            publish_driver_status(
                err_payload,
                local_status_path=args.work_dir / "driver_status.json",
                status_gcs_uris=status_uris,
            )
        except Exception as pub_exc:
            print(f"WARN: Failed to publish FAILED status to GCS: {pub_exc}", file=sys.stderr, flush=True)
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        print("STAGE_C_STATUS=FAILED STAGE_C_EXIT_CODE=1", flush=True)
        exit_code = 1
    finally:
        if log_path.is_file() and log_path.stat().st_size > 0:
            try:
                _gcloud_cp(
                    str(log_path),
                    f"{private_gcs}/logs/{driver_log_session_id}.log",
                    timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC,
                )
            except Exception as log_exc:
                print(
                    f"WARN: Failed to upload driver.log to GCS: {log_exc}",
                    file=sys.stderr,
                    flush=True,
                )
        if not args.dry_run and args.sa_key.is_file():
            try:
                args.sa_key.unlink()
            except OSError:
                pass
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
