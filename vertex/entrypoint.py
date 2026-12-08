#!/usr/bin/env python3
"""Vertex AI Custom Job container entrypoint for Capri Gemma 4 E4B (Spot A100 40GB).

Supports two modes:
  (a) ``--mode ar-trial``: Runs one isolated Autoresearch trial via ``ar.run_trial`` on a
      single recipe YAML pulled from GCS, using the EXACT same QLoRA profile as L4
      (4-bit NF4, BF16, SDPA, ``bs=2, ga=8, batch_eff=16``, ``paged_adamw_8bit``,
      fixed 16 steps, dev v2, score v3), uploads immutable write-once artifacts, and
      appends a ledger row with ``gpu_type="A100"`` and ``platform="vertex"`` via CAS
      optimistic locking (safe for parallel Spot A100 workers).
  (b) ``--mode sft``: Runs Stage C SFT via ``train/train_sft_qlora.py`` + GGUF export
      from a JSON config, strictly enforcing Spot-safe resume requirements:
      ``allow_resume=True``, ``save_steps <= 25`` synced to GCS, pinned QLoRA profile,
      pinned HF revision ``4ecc2ba63bcac23ba4a767fc87025b1450f84c9c``, and verified
      deterministic epoch sampler state (``capri_sampler_state.json``) on every resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, IO, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / "src").is_dir() and str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ar.build_code_manifest import (
    DEFAULT_CODE_MANIFEST,
    PINNED_HF_MODEL_ID,
    PINNED_HF_MODEL_REVISION,
    verify_code_manifest,
)
from ar.colab_queue_driver import (
    DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC,
    DEFAULT_FIXED_STEPS,
    DEFAULT_GCLOUD_CP_TIMEOUT_SEC,
    DEFAULT_GCLOUD_TIMEOUT_SEC,
    GCSRPCError,
    _gcloud_cp,
    _run_gcloud,
    _run_trial_subprocess_with_deadline,
    _upload_immutable_artifact,
    assert_single_gpu_type_for_round,
    get_gcs_object_generation,
    load_existing_ledger,
    normalize_gpu_type,
    parse_noise_replica_pairs,
    verify_full_pinned_snapshot_local,
)
from ar.recipe_schema import load_and_validate_recipe
from ar.splits import DEFAULT_SPLITS_MANIFEST_V2
from train import stage_c_driver
from train.train_sft_qlora import (
    CHECKPOINT_COMPLETE_FILENAME,
    SAMPLER_STATE_FILENAME,
    build_lora_config_dict,
    compute_effective_save_steps,
    gcs_upload_dir_contents,
    validate_lm_only_lora_module_paths,
)

DEFAULT_VERTEX_GPU_TYPE = "A100"
ALLOWED_VERTEX_AR_FIXED_STEPS: frozenset[int] = frozenset({16, 100})
DEFAULT_AR_TRIAL_DEADLINE_SEC = 3600.0
MAX_LEDGER_CAS_RETRIES = 12
ALLOWED_CAPRI_GCS_BUCKETS: frozenset[str] = frozenset({"capri-vertex-0673870453"})
VERTEX_LEDGER_REL = "autoresearch/vertex_ledger.jsonl"
PINNED_DEV_V2_MANIFEST_REL = "ar/splits_manifest_v2.json"
PINNED_DEV_V2_MANIFEST_SHA256 = "928684cfa0b3761b04dc1fb94671d921d5642a1ac0f0e3947f22888b586aab14"
_FORBIDDEN_STORAGE_TOKENS: tuple[str, ...] = ("trellis2", "stranding")
_CKPT_STEP_RE = re.compile(r"checkpoint-(\d+)/?$")
_GCS_URI_RE = re.compile(r"^gs://([a-z0-9][a-z0-9._-]{1,220})/(.+)$")
_VX_ROUND_RE = re.compile(r"^vx_[a-zA-Z0-9][a-zA-Z0-9_-]{0,44}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_vertex_round_id(round_id: str) -> str:
    """Enforce disjoint Vertex round naming (``vx_*``) so Colab & Vertex rounds never collide."""
    cleaned = str(round_id or "").strip()
    if not _VX_ROUND_RE.match(cleaned):
        raise ValueError(
            f"Vertex round_id must start with 'vx_' (disjoint from Colab rounds), got {round_id!r}"
        )
    return cleaned


def _log(msg: str) -> None:
    print(f"[VERTEX_WORKER {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


_ACTIVE_WORKER_LOG_FH: IO[str] | None = None


class _TeeStream:
    """Mirror stdout/stderr writes to both the original stream and a local worker.log file."""

    def __init__(self, primary: IO[str], mirror_fh: IO[str], lock: threading.Lock) -> None:
        self._primary = primary
        self._mirror = mirror_fh
        self._lock = lock
        self.encoding = getattr(primary, "encoding", "utf-8")
        self.errors = getattr(primary, "errors", "replace")

    def write(self, data: str) -> int:
        if not data:
            return 0
        with self._lock:
            n = self._primary.write(data)
            self._primary.flush()
            self._mirror.write(data)
            self._mirror.flush()
            return n

    def flush(self) -> None:
        with self._lock:
            self._primary.flush()
            self._mirror.flush()

    def isatty(self) -> bool:
        return False


def resolve_worker_log_gcs_uri(args: argparse.Namespace) -> str:
    """Resolve allowlisted GCS destination ``<gcs_root>/vertex_logs/<job>/worker.log``."""
    gcs_root = str(args.gcs_root).rstrip("/")
    raw_job = str(getattr(args, "vertex_job_id", "") or os.environ.get("CLOUD_ML_JOB_ID") or "").strip()
    if not raw_job or raw_job.lower() == "unknown":
        raw_job = f"{args.mode}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}"
    job_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_job).strip("._-") or f"{args.mode}_{os.getpid()}"
    uri = f"{gcs_root}/vertex_logs/{job_slug}/worker.log"
    validate_capri_gcs_uri(uri)
    return uri


def _upload_worker_log_gcs(local_log_path: Path, log_gcs_uri: str) -> None:
    validate_capri_gcs_uri(log_gcs_uri)
    _gcloud_cp(str(local_log_path), log_gcs_uri, timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)


def _run_worker_subprocess(cmd: Sequence[str]) -> subprocess.CompletedProcess[Any]:
    """Run SFT/export child process, forwarding output into active worker.log when wrapped."""
    if _ACTIVE_WORKER_LOG_FH is not None:
        _ACTIVE_WORKER_LOG_FH.flush()
        res = subprocess.run(
            list(cmd),
            cwd=str(REPO_ROOT),
            stdout=_ACTIVE_WORKER_LOG_FH,
            stderr=subprocess.STDOUT,
            check=False,
        )
        _ACTIVE_WORKER_LOG_FH.flush()
        return res
    return subprocess.run(list(cmd), cwd=str(REPO_ROOT), check=False)


def build_vertex_smoke_lora_config_dict() -> dict[str, Any]:
    """Build smoke LoRA kwargs using the exact trainer builder from train/train_sft_qlora.py."""
    default_trainer_cfg = SimpleNamespace(
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
    )
    return build_lora_config_dict(default_trainer_cfg)  # type: ignore[arg-type]


def build_attempt_id(round_id: str, recipe_id: str, *, ts: str | None = None) -> str:
    """Return a globally unique attempt identifier combining timestamp, PID, and random UUID4 hex."""
    attempt_ts = ts or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{round_id}_{recipe_id}_{attempt_ts}_{os.getpid()}_{uuid.uuid4().hex[:12]}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Fail-closed Spot SFT config validation
# ---------------------------------------------------------------------------


def validate_capri_gcs_uri(uri: str, *, allow_bucket_root: bool = False) -> tuple[str, str]:
    """Enforce Variant A worker storage allowlist: ONLY dedicated Capri bucket + clean prefix."""
    cleaned = str(uri or "").strip()
    if any(ch.isspace() for ch in cleaned) or ".." in cleaned.split("/"):
        raise ValueError(f"Invalid GCS URI {uri!r}")
    if cleaned.startswith("gs://") and allow_bucket_root and "/" not in cleaned[5:].rstrip("/"):
        bucket = cleaned[5:].rstrip("/")
        obj_path = ""
    else:
        m = _GCS_URI_RE.match(cleaned)
        if not m:
            raise ValueError(f"GCS URI must be gs://<bucket>/<path>, got {uri!r}")
        bucket, obj_path = m.group(1), m.group(2)
    low = cleaned.lower()
    for bad in _FORBIDDEN_STORAGE_TOKENS:
        if bad in low:
            raise ValueError(f"Refusing forbidden GCS URI containing {bad!r}: {uri!r}")
    if bucket not in ALLOWED_CAPRI_GCS_BUCKETS:
        raise ValueError(
            f"Refusing non-allowlisted GCS bucket {bucket!r} in {uri!r}; "
            f"Variant A allows ONLY {sorted(ALLOWED_CAPRI_GCS_BUCKETS)}"
        )
    if obj_path and not obj_path.lstrip("/").startswith("capri-"):
        raise ValueError(
            f"Refusing arbitrary prefix outside capri-* inside {bucket!r}: {uri!r}"
        )
    return bucket, obj_path


def assert_keyless_adc_env() -> None:
    """Variant A invariant: worker runs with keyless ADC only (no SA key JSON/secret env)."""
    for env_key in ("CAPRI_SA_KEY_JSON", "CAPRI_SA_KEY_SECRET_REF", "GOOGLE_APPLICATION_CREDENTIALS"):
        if str(os.environ.get(env_key) or "").strip():
            raise RuntimeError(
                f"Variant A requires keyless ADC only; unexpected credential env var {env_key} is set."
            )


def validate_vertex_sft_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed gate ensuring an SFT JSON config is safe for Vertex Spot A100 preemption."""
    if not isinstance(cfg, dict):
        raise ValueError("Vertex SFT config must be a JSON object")

    if cfg.get("allow_resume") is not True:
        raise ValueError(
            "Vertex Spot SFT requires allow_resume=true with deterministic epoch sampler resume; "
            f"refusing config with allow_resume={cfg.get('allow_resume')!r} (e.g. sft_v2.json is Colab-only)."
        )
    if "require_deterministic_resume" in cfg and cfg.get("require_deterministic_resume") is not True:
        raise ValueError("Vertex Spot SFT forbids require_deterministic_resume=false")

    save_steps = cfg.get("save_steps")
    if not isinstance(save_steps, int) or isinstance(save_steps, bool) or save_steps < 1 or save_steps > 25:
        raise ValueError(
            f"Vertex Spot SFT requires save_steps in [1, 25] for frequent GCS checkpoint sync, got {save_steps!r}"
        )
    eval_steps_raw = cfg.get("eval_steps")
    eval_steps_int = int(eval_steps_raw) if isinstance(eval_steps_raw, int) and not isinstance(eval_steps_raw, bool) else None
    has_eval = bool(cfg.get("val_file", "val.jsonl"))
    eff_save_steps = compute_effective_save_steps(
        save_steps,
        eval_steps_int,
        load_best_model_at_end=bool(cfg.get("load_best_model_at_end", True)),
        has_eval_dataset=has_eval,
    )
    if eff_save_steps < 1 or eff_save_steps > 25:
        raise ValueError(
            f"Vertex Spot SFT effective save_steps={eff_save_steps} exceeds 25 "
            f"(save_steps={save_steps}, eval_steps={eval_steps_raw!r} with load_best_model_at_end={cfg.get('load_best_model_at_end', True)})."
        )

    if cfg.get("pin_qlora_profile") is not True:
        raise ValueError(
            f"Vertex Spot SFT requires pin_qlora_profile=true for A100/L4 parity, got {cfg.get('pin_qlora_profile')!r}"
        )
    if cfg.get("load_in_4bit") is not True:
        raise ValueError(f"Vertex Spot SFT requires load_in_4bit=true, got {cfg.get('load_in_4bit')!r}")
    if str(cfg.get("optim") or "") != "paged_adamw_8bit":
        raise ValueError(
            f"Vertex Spot SFT requires optim='paged_adamw_8bit', got {cfg.get('optim')!r}"
        )
    if str(cfg.get("model_revision") or "") != PINNED_HF_MODEL_REVISION:
        raise ValueError(
            f"Vertex Spot SFT requires pinned model_revision={PINNED_HF_MODEL_REVISION!r}, "
            f"got {cfg.get('model_revision')!r}"
        )
    run_name = str(cfg.get("run_name") or "").strip()
    if not run_name:
        raise ValueError("Vertex SFT config must declare a non-empty run_name")
    return cfg


def _publish_json_gcs(payload: dict[str, Any], gcs_uri: str, *, work_dir: Path, name: str) -> None:
    validate_capri_gcs_uri(gcs_uri)
    local_p = work_dir / name
    local_p.parent.mkdir(parents=True, exist_ok=True)
    local_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _gcloud_cp(str(local_p), gcs_uri, timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)


def _find_committed_trial_row(
    entries: Sequence[dict[str, Any]],
    *,
    round_id: str,
    recipe_id: str,
    trial_key: str | None = None,
    match_fn: Any | None = None,
) -> dict[str, Any] | None:
    for row in entries:
        if trial_key and str(row.get("trial_key") or "") == trial_key:
            if match_fn is None or match_fn(row):
                return dict(row)
    for row in entries:
        if (
            str(row.get("round_id") or "") == round_id
            and str(row.get("recipe_id") or "") == recipe_id
            and str(row.get("status") or "") in ("OK", "DISQUALIFIED")
        ):
            if match_fn is None or match_fn(row):
                return dict(row)
    return None


def _pgid_has_live_processes(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def _run_cancellable_trial_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str],
    trial_log_path: Path,
    timeout_sec: float,
    abort_event: threading.Event | None = None,
    grace_sec: float = 2.0,
) -> tuple[int, bool]:
    """Run trial subprocess in its own process group; kill whole group (incl. survivors) on abort/deadline."""
    trial_log_path.parent.mkdir(parents=True, exist_ok=True)
    with trial_log_path.open("w", encoding="utf-8") as tfh:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=env,
            stdout=tfh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        pgid = proc.pid
        t_start = time.monotonic()

        def _kill_group(reason: str) -> None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline_grace = time.monotonic() + max(0.2, float(grace_sec))
            # Wait for ALL members of pgid (not just leader proc, which may exit immediately!)
            while time.monotonic() < deadline_grace:
                proc.poll()
                if not _pgid_has_live_processes(pgid):
                    break
                time.sleep(0.05)
            if _pgid_has_live_processes(pgid):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                reap_deadline = time.monotonic() + 2.0
                while time.monotonic() < reap_deadline:
                    proc.poll()
                    if not _pgid_has_live_processes(pgid):
                        break
                    time.sleep(0.05)
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
            tfh.write(f"\n[VERTEX_WORKER] Killed child process group ({reason})\n")
            tfh.flush()

        while True:
            if abort_event is not None and abort_event.is_set():
                _kill_group("abort_signal")
                return -15, True
            rc = proc.poll()
            if rc is not None:
                # Reap any orphaned grandchildren even on normal leader exit
                if _pgid_has_live_processes(pgid):
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                return int(rc), False
            if (time.monotonic() - t_start) >= max(0.5, float(timeout_sec)):
                _kill_group(f"deadline {timeout_sec:.1f}s")
                return -9, True
            time.sleep(0.1)


# ---------------------------------------------------------------------------
# CAS Ledger Append (safe for parallel Spot A100 workers, idempotent on trial_key)
# ---------------------------------------------------------------------------


_LEDGER_BINDING_KEYS: tuple[str, ...] = (
    "recipe_file_sha256",
    "recipe_hash",
    "image_digest",
    "fixed_steps",
    "steps",
    "scheduler_horizon_matched",
    "val_sha256",
    "dev_subset_sha256",
    "score_formula_version",
)


def _entry_binding_match(candidate: dict[str, Any], entry: dict[str, Any]) -> bool:
    """Default input-binding predicate for CAS ledger idempotency when no explicit match_fn is passed."""
    entry_tk = str(entry.get("trial_key") or "").strip()
    entry_aid = str(entry.get("attempt_id") or "").strip()
    if entry_tk and entry_aid and str(candidate.get("trial_key") or "") == entry_tk and str(candidate.get("attempt_id") or "") == entry_aid:
        return True
    has_full_binding = (
        bool(str(entry.get("recipe_file_sha256") or "").strip())
        and bool(str(entry.get("recipe_hash") or "").strip())
        and bool(str(entry.get("image_digest") or "").strip())
        and _is_exact_int(entry.get("fixed_steps"))
        and bool(str(entry.get("val_sha256") or "").strip())
        and bool(str(entry.get("dev_subset_sha256") or "").strip())
    )
    if has_full_binding:
        return _ledger_row_matches_current_inputs(
            candidate,
            expected_recipe_file_sha256=str(entry["recipe_file_sha256"]),
            expected_recipe_hash=str(entry["recipe_hash"]),
            expected_image_digest=str(entry["image_digest"]),
            expected_fixed_steps=int(entry["fixed_steps"]),
            expected_val_sha256=str(entry["val_sha256"]),
            expected_dev_sha256=str(entry["dev_subset_sha256"]),
            expected_score_formula=str(entry.get("score_formula_version") or "v3"),
        )
    for key in _LEDGER_BINDING_KEYS:
        if key in entry and entry[key] is not None:
            cand_v = candidate.get(key)
            ent_v = entry[key]
            if type(cand_v) is not type(ent_v) or cand_v != ent_v:
                return False
    return True


def append_ledger_entry_cas(
    entry: dict[str, Any],
    *,
    local_ledger: Path,
    ledger_gcs: str,
    round_id: str,
    gpu_type: str,
    max_retries: int = MAX_LEDGER_CAS_RETRIES,
    match_fn: Any | None = None,
) -> dict[str, Any]:
    """Append ``entry`` to GCS ``ledger.jsonl`` idempotently via ``trial_key`` + input binding + CAS retries."""
    validate_capri_gcs_uri(ledger_gcs)
    trial_key = str(entry.get("trial_key") or "").strip()
    attempt_id = str(entry.get("attempt_id") or "").strip()
    recipe_id = str(entry.get("recipe_id") or "").strip()
    eff_match = match_fn if match_fn is not None else (lambda r: _entry_binding_match(r, entry))

    def _same_attempt_or_bound_match(r: dict[str, Any]) -> bool:
        if trial_key and attempt_id and str(r.get("trial_key") or "") == trial_key and str(r.get("attempt_id") or "") == attempt_id:
            return True
        return bool(eff_match(r))

    for attempt in range(1, max_retries + 1):
        gen = get_gcs_object_generation(ledger_gcs)
        existing = load_existing_ledger(ledger_gcs, local_ledger)
        assert_single_gpu_type_for_round(existing, round_id=round_id, current_gpu_type=gpu_type)

        # Idempotent reconciliation: ONLY match a committed row that satisfies current input binding (or exact lost-ACK attempt_id)!
        already = _find_committed_trial_row(
            existing,
            round_id=round_id,
            recipe_id=recipe_id,
            trial_key=trial_key or None,
            match_fn=_same_attempt_or_bound_match,
        )
        if already is not None and (
            (trial_key and str(already.get("trial_key") or "") == trial_key)
            or (str(already.get("status") or "") in ("OK", "DISQUALIFIED"))
        ):
            _log(
                f"Idempotent ledger match for trial_key={trial_key or recipe_id} "
                f"(trial_index={already.get('trial_index')}); skipping duplicate append."
            )
            return already

        row = dict(entry)
        row["trial_index"] = len(existing) + 1
        lines = [json.dumps(e, ensure_ascii=False) for e in existing]
        lines.append(json.dumps(row, ensure_ascii=False))
        local_ledger.parent.mkdir(parents=True, exist_ok=True)
        local_ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")

        try:
            _gcloud_cp(
                str(local_ledger),
                ledger_gcs,
                if_generation_match=str(gen),
                timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC,
            )
            return row
        except GCSRPCError as exc:
            if attempt < max_retries:
                backoff = min(3.0, 0.2 * attempt)
                _log(
                    f"Ledger CAS/RPC retry {attempt}/{max_retries} (gen={gen}): {exc}; "
                    f"re-reading ledger after {backoff:.2f}s..."
                )
                time.sleep(backoff)
                continue
            raise
    raise GCSRPCError(f"Failed to append ledger row to {ledger_gcs} after {max_retries} CAS attempts")


# ---------------------------------------------------------------------------
# Mode (a): Single Autoresearch Trial on Vertex Spot A100
# ---------------------------------------------------------------------------


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _load_expected_eval_hashes(splits_manifest_path: Path) -> tuple[str, str]:
    """Return ``(val_sha256, dev_subset_sha256)`` from the pinned splits manifest (or empty strings if absent)."""
    if not splits_manifest_path.is_file():
        return "", ""
    try:
        mf = json.loads(splits_manifest_path.read_text(encoding="utf-8"))
        val_sha = str(((mf.get("source") or {}).get("val.jsonl") or {}).get("sha256") or "")
        dev_key = "dev_subset_v2" if "dev_subset_v2" in mf else "dev_subset"
        dev_sha = str((mf.get(dev_key) or {}).get("sha256") or "")
        return val_sha, dev_sha
    except Exception:
        return "", ""


def _ledger_row_matches_current_inputs(
    row: dict[str, Any],
    *,
    expected_recipe_file_sha256: str,
    expected_recipe_hash: str,
    expected_image_digest: str,
    expected_fixed_steps: int,
    expected_val_sha256: str,
    expected_dev_sha256: str,
    expected_score_formula: str = "v3",
) -> bool:
    """Require exact provenance binding and finite evaluated metrics before reusing a ledger row."""
    st = str(row.get("status") or "")
    if st not in ("OK", "DISQUALIFIED"):
        return False
    if not (
        _is_finite_number(row.get("score"))
        and _is_finite_number(row.get("eval_loss"))
        and _is_finite_number(row.get("behavior_score"))
    ):
        return False
    raw_fixed_steps = row.get("fixed_steps")
    if not _is_exact_int(raw_fixed_steps) or raw_fixed_steps != int(expected_fixed_steps):
        return False
    raw_steps = row.get("steps")
    if not _is_exact_int(raw_steps) or raw_steps != int(expected_fixed_steps):
        return False
    if row.get("scheduler_horizon_matched") is not True:
        return False
    if str(row.get("score_formula_version") or "") != expected_score_formula:
        return False
    if not expected_recipe_file_sha256 or str(row.get("recipe_file_sha256") or "") != expected_recipe_file_sha256:
        return False
    if not expected_recipe_hash or str(row.get("recipe_hash") or "") != expected_recipe_hash:
        return False
    if not expected_image_digest or str(row.get("image_digest") or "") != expected_image_digest:
        return False
    if not expected_val_sha256 or str(row.get("val_sha256") or "") != expected_val_sha256:
        return False
    if not expected_dev_sha256 or str(row.get("dev_subset_sha256") or "") != expected_dev_sha256:
        return False
    return True


def run_vertex_ar_trial(args: argparse.Namespace) -> int:
    assert_keyless_adc_env()
    validate_vertex_round_id(args.round_id)
    validate_capri_gcs_uri(args.gcs_root)
    if args.data_gcs_root:
        validate_capri_gcs_uri(args.data_gcs_root)
    if args.private_gcs_prefix:
        validate_capri_gcs_uri(args.private_gcs_prefix)
    validate_capri_gcs_uri(args.recipe_gcs_uri)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    gcs_root = args.gcs_root.rstrip("/")
    data_gcs_root = (args.data_gcs_root or gcs_root).rstrip("/")
    ar_gcs = f"{gcs_root}/autoresearch"
    results_gcs = f"{ar_gcs}/results"
    ledger_gcs = f"{gcs_root}/{VERTEX_LEDGER_REL}"
    private_gcs = (args.private_gcs_prefix or f"{gcs_root}/autoresearch_private").rstrip("/")
    private_attempts_gcs = f"{private_gcs}/attempts"

    if not args.skip_code_manifest:
        cm = verify_code_manifest(REPO_ROOT, manifest_path=REPO_ROOT / "ar" / "code_manifest.json")
        _log(f"Code manifest verified: commit={cm['git_commit'][:12]} files={cm['verified_files_count']}")

    # GPU & locked AR profile verification (fail-closed in live GPU mode)
    expected_gpu = normalize_gpu_type(args.expected_gpu_type)
    if not args.dry_run:
        if int(args.fixed_steps) not in ALLOWED_VERTEX_AR_FIXED_STEPS:
            raise ValueError(
                f"Vertex live AR profile locked to fixed_steps=16 (subset_512) or fixed_steps=100 (full_mix), "
                f"got {args.fixed_steps}"
            )
        expected_splits = (REPO_ROOT / PINNED_DEV_V2_MANIFEST_REL).resolve()
        passed_splits = Path(str(args.splits_manifest))
        if not passed_splits.is_absolute():
            passed_splits = (REPO_ROOT / passed_splits).resolve()
        else:
            passed_splits = passed_splits.resolve()
        if passed_splits != expected_splits:
            raise ValueError(
                f"Vertex live AR profile locked to {expected_splits}, got {passed_splits}"
            )
        if not expected_splits.is_file() or _sha256_file(expected_splits) != PINNED_DEV_V2_MANIFEST_SHA256:
            raise ValueError(
                f"dev-v2 splits_manifest_v2.json missing or SHA-256 mismatch at {expected_splits}"
            )
        if expected_gpu != DEFAULT_VERTEX_GPU_TYPE:
            raise ValueError(
                f"Vertex live AR profile locked to GPU={DEFAULT_VERTEX_GPU_TYPE!r}, got {expected_gpu!r}"
            )
        if str(args.hf_revision) != PINNED_HF_MODEL_REVISION:
            raise ValueError(
                f"Vertex live AR profile locked to hf_revision={PINNED_HF_MODEL_REVISION!r}, got {args.hf_revision!r}"
            )

    if args.dry_run:
        gpu_name = f"NVIDIA {expected_gpu} (DRY_RUN)"
        gpu_type = expected_gpu
    else:
        preflight = stage_c_driver.run_cuda_preflight(require_4bit_override=True)
        gpu_name = str(preflight.get("gpu_name") or "")
        gpu_type = normalize_gpu_type(gpu_name)
        if expected_gpu and gpu_type != expected_gpu:
            raise RuntimeError(
                f"Vertex AR worker expected GPU={expected_gpu!r}, but preflight detected {gpu_name!r} ({gpu_type!r})"
            )
        _log(f"CUDA preflight PASSED: gpu={gpu_name} tier={gpu_type} vram_gib={preflight.get('vram_gib')}")

    # Check round GPU lock (if present) and single GPU type per round BEFORE spending GPU time!
    round_lock_res = _run_gcloud(
        ["storage", "cat", f"{ar_gcs}/round_locks/{args.round_id}.json"],
        timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
        retries=1,
        allow_not_found=True,
    )
    if round_lock_res.returncode == 0 and round_lock_res.stdout.strip():
        lock_obj = json.loads(round_lock_res.stdout)
        locked_gpu = normalize_gpu_type(str(lock_obj.get("gpu_type") or ""))
        if locked_gpu and locked_gpu != gpu_type:
            raise RuntimeError(
                f"cross_gpu_round_mixing: round {args.round_id!r} reserved for {locked_gpu!r}, worker detected {gpu_type!r}"
            )
        locked_steps = lock_obj.get("fixed_steps")
        if locked_steps is not None and int(locked_steps) != int(args.fixed_steps):
            raise RuntimeError(
                f"round_fixed_steps_mismatch: round {args.round_id!r} locked to fixed_steps={locked_steps}, "
                f"worker passed {args.fixed_steps}"
            )

    local_ledger = work_dir / "vertex_ledger.jsonl"
    pre_entries = load_existing_ledger(ledger_gcs, local_ledger)
    assert_single_gpu_type_for_round(pre_entries, round_id=args.round_id, current_gpu_type=gpu_type)

    # Download exact pinned generation (#<generation>) & verify SHA-256 of remote recipe YAML!
    pinned_recipe_gen = str(args.recipe_generation or "").strip()
    pinned_recipe_sha = str(args.recipe_sha256 or "").strip()
    if not args.dry_run:
        if not pinned_recipe_gen:
            raise ValueError("Live Vertex AR worker requires pinned --recipe-generation")
        if not pinned_recipe_sha:
            raise ValueError("Live Vertex AR worker requires pinned --recipe-sha256")

    queue_file = args.recipe_gcs_uri.rstrip("/").rsplit("/", 1)[-1]
    local_recipe = work_dir / "recipe" / queue_file
    local_recipe.parent.mkdir(parents=True, exist_ok=True)
    recipe_fetch_uri = f"{args.recipe_gcs_uri}#{pinned_recipe_gen}" if pinned_recipe_gen else args.recipe_gcs_uri
    _gcloud_cp(recipe_fetch_uri, str(local_recipe), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
    actual_recipe_sha = _sha256_file(local_recipe)
    if pinned_recipe_sha and actual_recipe_sha != pinned_recipe_sha:
        raise ValueError(
            f"Remote recipe recipe_sha256 mismatch for {recipe_fetch_uri}: "
            f"expected {pinned_recipe_sha}, got {actual_recipe_sha}"
        )
    recipe = load_and_validate_recipe(local_recipe)
    recipe_base_hash = recipe.hyperparams_hash_ignoring_seed()

    trial_key = f"{args.round_id}:{recipe.recipe_id}:a{int(args.attempt_num)}"
    trial_status_gcs = f"{ar_gcs}/vertex_trials/{args.round_id}/{recipe.recipe_id}/status.json"
    current_image_digest = str(os.environ.get("CAPRI_IMAGE_DIGEST") or "").strip()
    splits_path_resolved = Path(str(args.splits_manifest))
    if not splits_path_resolved.is_absolute():
        splits_path_resolved = REPO_ROOT / splits_path_resolved
    expected_val_sha, expected_dev_sha = _load_expected_eval_hashes(splits_path_resolved)

    def _row_matches_current(row: dict[str, Any]) -> bool:
        return _ledger_row_matches_current_inputs(
            row,
            expected_recipe_file_sha256=actual_recipe_sha,
            expected_recipe_hash=str(getattr(recipe, "recipe_hash", "") or ""),
            expected_image_digest=current_image_digest,
            expected_fixed_steps=int(args.fixed_steps),
            expected_val_sha256=expected_val_sha,
            expected_dev_sha256=expected_dev_sha,
        )

    # Reconcile crash/retry ONLY if ledger row matches current recipe sha256, image digest, horizon, eval hashes, and score v3!
    committed = _find_committed_trial_row(
        pre_entries,
        round_id=args.round_id,
        recipe_id=recipe.recipe_id,
        trial_key=trial_key,
        match_fn=_row_matches_current,
    )
    if committed is not None:
        _log(
            f"Reconciling already-committed ledger row for round={args.round_id} recipe={recipe.recipe_id} "
            f"trial_key={committed.get('trial_key')!r} without re-running GPU trial."
        )
        _publish_json_gcs(
            {
                "status": committed.get("status", "OK"),
                "decision": committed.get("decision", "provisional"),
                "round_id": args.round_id,
                "recipe_id": recipe.recipe_id,
                "recipe_file_sha256": committed.get("recipe_file_sha256"),
                "recipe_hash": committed.get("recipe_hash"),
                "image_digest": committed.get("image_digest"),
                "fixed_steps": committed.get("fixed_steps"),
                "steps": committed.get("steps"),
                "scheduler_horizon_matched": committed.get("scheduler_horizon_matched"),
                "val_sha256": committed.get("val_sha256"),
                "dev_subset_sha256": committed.get("dev_subset_sha256"),
                "score_formula_version": committed.get("score_formula_version"),
                "attempt_id": committed.get("attempt_id"),
                "trial_key": committed.get("trial_key", trial_key),
                "trial_index": committed.get("trial_index"),
                "gpu_type": committed.get("gpu_type", gpu_type),
                "platform": committed.get("platform", "vertex"),
                "vertex_region": committed.get("vertex_region", args.vertex_region),
                "vertex_job_id": committed.get("vertex_job_id", args.vertex_job_id),
                "score": committed.get("score"),
                "eval_loss": committed.get("eval_loss"),
                "behavior_score": committed.get("behavior_score"),
                "consumed_examples_total": committed.get("consumed_examples_total"),
                "consumed_by_source": committed.get("consumed_by_source"),
                "result_gcs_uri": committed.get("result_gcs_uri"),
                "reconciled": True,
                "timestamp_utc": committed.get("timestamp_utc") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            trial_status_gcs,
            work_dir=work_dir,
            name="trial_status.json",
        )
        return 0
    stale_prior = _find_committed_trial_row(
        pre_entries,
        round_id=args.round_id,
        recipe_id=recipe.recipe_id,
        trial_key=trial_key,
    )
    if stale_prior is not None:
        _log(
            f"Ignoring prior ledger row for round={args.round_id} recipe={recipe.recipe_id} "
            f"(trial_key={stale_prior.get('trial_key')!r}): provenance/horizon/eval/score mismatch with current run."
        )

    attempt_id = build_attempt_id(args.round_id, recipe.recipe_id)

    # Download Stage B data (v1 or v2 per recipe) and verify exact SHA-256 against committed manifest!
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_local = data_dir / "train.jsonl"
    val_local = data_dir / "val.jsonl"
    rec_data = getattr(recipe, "data", None)
    base_ds = str(getattr(rec_data, "base_dataset", "stage_b_v1") or "stage_b_v1")
    train_mode = str(getattr(rec_data, "train_mode", "subset_512") or "subset_512")
    if not args.dry_run:
        expected_steps = 100 if train_mode == "full_mix" else int(DEFAULT_FIXED_STEPS)
        if int(args.fixed_steps) != expected_steps:
            raise ValueError(
                f"Vertex live AR profile locked to fixed_steps={expected_steps} for train_mode={train_mode!r}, "
                f"got {args.fixed_steps}"
            )
    if base_ds == "stage_b_v2":
        _gcloud_cp(f"{data_gcs_root}/data/stage_B_v2/final/train.jsonl", str(train_local), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
        _gcloud_cp(f"{data_gcs_root}/data/stage_B/final/val.jsonl", str(val_local), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
        stage_c_driver.verify_stage_b_dataset_hashes(
            REPO_ROOT / "manifests" / "stage_B_v2_manifest.json", train_local, val_local
        )
    else:
        for fname, dst in (("train.jsonl", train_local), ("val.jsonl", val_local)):
            uri = f"{data_gcs_root}/data/stage_B/final/{fname}"
            _gcloud_cp(uri, str(dst), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
        stage_c_driver.verify_stage_b_dataset_hashes(Path(args.stage_b_manifest), train_local, val_local)
    _log(f"Stage B ({base_ds}) SHA-256 verified for {recipe.recipe_id}.")

    # Download & SHA-256-verify recipe-requested open pools (fail-closed against committed manifest!)
    open_pools_local_dir: Path | None = None
    extra_pools = dict(getattr(rec_data, "extra_pools", {}) or {})
    if extra_pools:
        open_pools_mf_path = REPO_ROOT / "manifests" / "open_pools_r2_manifest.json"
        if not open_pools_mf_path.is_file():
            raise FileNotFoundError(f"Missing committed open pools manifest: {open_pools_mf_path}")
        open_pools_mf = json.loads(open_pools_mf_path.read_text(encoding="utf-8"))
        pools_meta = open_pools_mf.get("pools") or {}
        open_pools_local_dir = work_dir / "open_pools"
        open_pools_local_dir.mkdir(parents=True, exist_ok=True)
        for pool_name in sorted(extra_pools):
            pmeta = pools_meta.get(pool_name)
            if not isinstance(pmeta, dict) or len(str(pmeta.get("sha256") or "")) != 64:
                raise ValueError(f"Open pool {pool_name!r} missing verified SHA-256 in {open_pools_mf_path}")
            pool_uri = f"{data_gcs_root}/data/open_pools/{pool_name}.jsonl"
            pool_dst = open_pools_local_dir / f"{pool_name}.jsonl"
            _gcloud_cp(pool_uri, str(pool_dst), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
            got_pool_sha = _sha256_file(pool_dst)
            if got_pool_sha != str(pmeta["sha256"]):
                raise ValueError(
                    f"Open pool {pool_name!r} SHA-256 mismatch: expected {pmeta['sha256']}, got {got_pool_sha}"
                )
        _log(f"Open pools SHA-256 verified for {recipe.recipe_id}: {sorted(extra_pools)}")

    # Download & SHA-256-verify recipe-requested Stage B3 Capri pool (fail-closed against manifests/stage_B3_manifest.json!)
    stage_b3_pools_local_dir: Path | None = None
    stage_b3_pool = getattr(rec_data, "stage_b3_pool", None)
    if stage_b3_pool:
        b3_mf_path = REPO_ROOT / "manifests" / "stage_B3_manifest.json"
        if not b3_mf_path.is_file():
            raise FileNotFoundError(f"Missing committed Stage B3 manifest: {b3_mf_path}")
        b3_mf = json.loads(b3_mf_path.read_text(encoding="utf-8"))
        b3_meta = (b3_mf.get("pools") or {}).get(str(stage_b3_pool))
        if not isinstance(b3_meta, dict) or len(str(b3_meta.get("sha256") or "")) != 64:
            raise ValueError(f"Stage B3 pool {stage_b3_pool!r} missing verified SHA-256 in {b3_mf_path}")
        stage_b3_pools_local_dir = work_dir / "stage_b3_pools"
        stage_b3_pools_local_dir.mkdir(parents=True, exist_ok=True)
        b3_fname = f"stage_b3_{stage_b3_pool}.jsonl"
        b3_uri = f"{data_gcs_root}/data/stage_B3/pools/{b3_fname}"
        b3_dst = stage_b3_pools_local_dir / b3_fname
        _gcloud_cp(b3_uri, str(b3_dst), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
        got_b3_sha = _sha256_file(b3_dst)
        if got_b3_sha != str(b3_meta["sha256"]):
            raise ValueError(
                f"Stage B3 pool {stage_b3_pool!r} SHA-256 mismatch: expected {b3_meta['sha256']}, got {got_b3_sha}"
            )
        _log(f"Stage B3 pool SHA-256 verified for {recipe.recipe_id}: {stage_b3_pool}")

    # Resolve & verify pinned HF snapshot in real GPU mode
    base_model_arg = args.base_model
    if not args.dry_run:
        if not Path(base_model_arg).is_dir():
            from huggingface_hub import snapshot_download

            base_model_arg = str(
                snapshot_download(
                    repo_id=base_model_arg,
                    revision=args.hf_revision,
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
                )
            )
        verify_full_pinned_snapshot_local(Path(base_model_arg))
        _log(f"Pinned HF snapshot verified: {base_model_arg}")

    # Install SIGTERM handler that prompts immediate process-group termination!
    preempted_flag = {"hit": False}
    abort_event = threading.Event()

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        preempted_flag["hit"] = True
        abort_event.set()
        _log("SIGTERM received (likely Spot preemption); terminating child process group promptly.")

    prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    trial_out_dir = work_dir / "out" / attempt_id
    trial_private_dir = work_dir / "private" / attempt_id
    trial_out_dir.mkdir(parents=True, exist_ok=True)
    trial_private_dir.mkdir(parents=True, exist_ok=True)
    trial_log_path = trial_private_dir / "trial.log"

    compute_deadline_sec = max(10.0, float(args.trial_deadline_sec) - 90.0)
    cmd = [
        sys.executable,
        "-m",
        "ar.run_trial",
        "--recipe",
        str(local_recipe),
        "--train-jsonl",
        str(train_local),
        "--val-jsonl",
        str(val_local),
        "--out-dir",
        str(trial_out_dir),
        "--private-out-dir",
        str(trial_private_dir),
        "--splits-manifest",
        str(args.splits_manifest),
        "--code-manifest",
        str(REPO_ROOT / "ar" / "code_manifest.json"),
        "--base-model",
        base_model_arg,
        "--hf-revision",
        args.hf_revision,
        "--fixed-steps",
        str(args.fixed_steps),
        "--trial-deadline-sec",
        str(compute_deadline_sec),
        "--batch-size",
        "2",
        "--grad-accum",
        "8",
        "--eval-batch-size",
        "2",
    ]
    if open_pools_local_dir is not None:
        cmd.extend(["--open-pools-dir", str(open_pools_local_dir)])
    if stage_b3_pools_local_dir is not None:
        cmd.extend(["--stage-b3-pools-dir", str(stage_b3_pools_local_dir)])
    if args.skip_code_manifest:
        cmd.append("--skip-code-manifest")
    if args.dry_run:
        cmd.extend(["--dry-run", "--dry-run-pred-mode", "reference"])

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )

    t0 = time.monotonic()
    try:
        proc_rc, killed = _run_cancellable_trial_subprocess(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            trial_log_path=trial_log_path,
            timeout_sec=float(args.trial_deadline_sec),
            abort_event=abort_event,
        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)

    if preempted_flag["hit"]:
        _log("Trial aborted due to Spot preemption SIGTERM; exiting 143 so launcher restarts from scratch.")
        return 143

    elapsed_wall = time.monotonic() - t0
    result_json_path = trial_out_dir / "trial_result.json"
    dev_preds_path = trial_private_dir / "dev_predictions.json"
    shared_dest = f"{results_gcs}/{attempt_id}"
    private_dest = f"{private_attempts_gcs}/{attempt_id}"

    if proc_rc != 0 or killed or not result_json_path.is_file():
        fail_reason = (
            f"trial_deadline_killed({args.trial_deadline_sec}s)" if killed else f"trial_subprocess_failed(rc={proc_rc})"
        )
        _log(f"Trial FAILED: {fail_reason}")
        if trial_log_path.is_file():
            try:
                _upload_immutable_artifact(
                    trial_log_path, f"{private_dest}/trial.log", timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC
                )
            except Exception:
                pass
        _publish_json_gcs(
            {
                "status": "FAILED",
                "reason": fail_reason,
                "round_id": args.round_id,
                "recipe_id": recipe.recipe_id,
                "trial_key": trial_key,
                "attempt_id": attempt_id,
                "gpu_type": gpu_type,
                "platform": "vertex",
                "vertex_region": args.vertex_region,
                "vertex_job_id": args.vertex_job_id,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            f"{shared_dest}/attempt_status.json",
            work_dir=work_dir,
            name="attempt_status.json",
        )
        return 1

    res = json.loads(result_json_path.read_text(encoding="utf-8"))
    tr_info = res["training"]
    metrics = res.get("metrics")
    trial_status = str(res.get("status") or "INCOMPLETE")
    incomplete_reason = res.get("incomplete_reason")
    if trial_status == "OK" and (metrics is None or not tr_info.get("scheduler_horizon_matched")):
        trial_status = "INCOMPLETE"
        incomplete_reason = incomplete_reason or "scheduler_horizon_not_matched_or_missing_metrics"
        metrics = None

    artifact_hashes: dict[str, dict[str, Any]] = {
        "recipe.yaml": _upload_immutable_artifact(
            local_recipe, f"{shared_dest}/recipe.yaml", timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC
        ),
    }
    private_artifact_hashes: dict[str, dict[str, Any]] = {}
    if dev_preds_path.is_file():
        private_artifact_hashes["dev_predictions.json"] = _upload_immutable_artifact(
            dev_preds_path, f"{private_dest}/dev_predictions.json", timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC
        )
    if trial_log_path.is_file():
        private_artifact_hashes["trial.log"] = _upload_immutable_artifact(
            trial_log_path, f"{private_dest}/trial.log", timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC
        )

    res["round_id"] = args.round_id
    res["attempt_id"] = attempt_id
    res["gpu_type"] = gpu_type
    res["platform"] = "vertex"
    res["vertex_region"] = args.vertex_region
    res["vertex_job_id"] = args.vertex_job_id
    res["status"] = trial_status
    res["incomplete_reason"] = incomplete_reason
    if trial_status != "OK":
        res["metrics"] = None
    result_json_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    result_gcs_uri = f"{shared_dest}/trial_result.json"
    artifact_hashes["trial_result.json"] = _upload_immutable_artifact(
        result_json_path, result_gcs_uri, timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC
    )

    configured_replica_ids = {r_id for _, r_id in parse_noise_replica_pairs(args.noise_replica_pairs)}
    disq_reasons: list[str] = []
    if trial_status != "OK" or metrics is None:
        final_status = "INCOMPLETE"
        decision = "incomplete"
        disqualified = True
        reason = incomplete_reason or "incomplete_before_fixed_steps"
        score_val = None
        eff_score = None
    else:
        final_status = "OK"
        score_val = float(metrics["score"])
        disqualified = bool(metrics.get("disqualified", False))
        disq_reasons = list(metrics.get("disqualification_reasons") or [])
        eff_score = 0.0 if disqualified else float(metrics.get("effective_score", score_val))
        if disqualified:
            decision = "disqualified"
            reason = "disqualified:" + ",".join(disq_reasons)
        elif recipe.recipe_id == args.baseline_recipe_id:
            decision = "baseline"
            reason = "verified_round_baseline"
        elif recipe.recipe_id == args.baseline_replica_recipe_id:
            decision = "baseline_replica"
            reason = "baseline_noise_replica"
        elif recipe.recipe_id in configured_replica_ids or recipe.replica_of is not None:
            decision = "noise_replica"
            reason = f"noise_replica_of:{recipe.replica_of or 'configured_pair'}"
        else:
            decision = "provisional"
            reason = "provisional_awaiting_round_summary"

    splits_verified = res.get("splits_verified") or {}
    ledger_entry: dict[str, Any] = {
        "round_id": args.round_id,
        "trial_key": trial_key,
        "attempt_num": int(args.attempt_num),
        "attempt_id": attempt_id,
        "queue_file": queue_file,
        "recipe_id": recipe.recipe_id,
        "recipe_file_sha256": actual_recipe_sha,
        "recipe_hash": recipe.recipe_hash,
        "recipe_base_hash": recipe_base_hash,
        "replica_of": recipe.replica_of,
        "train_seed": recipe.optimization.seed,
        "image_digest": current_image_digest,
        "gpu_type": gpu_type,
        "gpu_name": gpu_name,
        "platform": "vertex",
        "vertex_region": args.vertex_region,
        "vertex_job_id": args.vertex_job_id,
        "git_commit": res.get("git_commit"),
        "hf_model_revision": tr_info.get("hf_model_revision"),
        "code_manifest_sha256": (res.get("code_manifest") or {}).get("code_manifest_sha256"),
        "val_sha256": splits_verified.get("source_val_sha256") or expected_val_sha,
        "dev_subset_sha256": splits_verified.get("dev_subset_sha256") or expected_dev_sha,
        "score_formula_version": res.get("formula_version"),
        "status": final_status,
        "decision": decision,
        "disqualified": disqualified,
        "disqualification_reasons": disq_reasons,
        "reason": reason,
        "score": score_val,
        "effective_score": eff_score,
        "eval_loss": metrics.get("eval_loss") if metrics else None,
        "eval_loss_norm": metrics.get("eval_loss_norm") if metrics else None,
        "behavior_score": metrics.get("behavior_score") if metrics else None,
        "tool_call_rate": metrics.get("tool_call_rate") if metrics else None,
        "reply_language_rate": metrics.get("reply_language_rate") if metrics else None,
        "consent_off_rate": metrics.get("consent_off_rate") if metrics else None,
        "guest_isolation_rate": metrics.get("guest_isolation_rate") if metrics else None,
        "channel_leak_rate": metrics.get("channel_leak_rate") if metrics else None,
        "steps": tr_info.get("steps"),
        "fixed_steps": tr_info.get("fixed_steps"),
        "scheduler_horizon_matched": tr_info.get("scheduler_horizon_matched"),
        "loaded_by_source": tr_info.get("loaded_by_source"),
        "consumed_examples_total": tr_info.get("consumed_examples_total"),
        "consumed_by_source": tr_info.get("consumed_by_source"),
        "consumed_shares_by_source": tr_info.get("consumed_shares_by_source"),
        "sec_per_step": tr_info.get("sec_per_step"),
        "peak_vram_mib": tr_info.get("peak_vram_mib"),
        "vram_telemetry": tr_info.get("vram_telemetry"),
        "duration_sec": round(elapsed_wall, 2),
        "result_gcs_uri": result_gcs_uri,
        "artifact_hashes": artifact_hashes,
        "private_artifact_hashes": private_artifact_hashes,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    written_row = append_ledger_entry_cas(
        ledger_entry,
        local_ledger=local_ledger,
        ledger_gcs=ledger_gcs,
        round_id=args.round_id,
        gpu_type=gpu_type,
        match_fn=_row_matches_current,
    )
    if str(written_row.get("attempt_id") or "") == attempt_id or _row_matches_current(written_row):
        _publish_json_gcs(
            {
                "status": written_row["status"],
                "decision": written_row["decision"],
                "round_id": written_row["round_id"],
                "recipe_id": written_row["recipe_id"],
                "recipe_file_sha256": written_row.get("recipe_file_sha256"),
                "recipe_hash": written_row.get("recipe_hash"),
                "image_digest": written_row.get("image_digest"),
                "fixed_steps": written_row.get("fixed_steps"),
                "steps": written_row.get("steps"),
                "scheduler_horizon_matched": written_row.get("scheduler_horizon_matched"),
                "val_sha256": written_row.get("val_sha256"),
                "dev_subset_sha256": written_row.get("dev_subset_sha256"),
                "score_formula_version": written_row.get("score_formula_version"),
                "trial_key": written_row.get("trial_key", trial_key),
                "attempt_id": written_row["attempt_id"],
                "trial_index": written_row["trial_index"],
                "gpu_type": written_row["gpu_type"],
                "platform": written_row.get("platform", "vertex"),
                "vertex_region": written_row.get("vertex_region", args.vertex_region),
                "vertex_job_id": written_row.get("vertex_job_id", args.vertex_job_id),
                "score": written_row.get("score"),
                "eval_loss": written_row.get("eval_loss"),
                "behavior_score": written_row.get("behavior_score"),
                "consumed_examples_total": written_row.get("consumed_examples_total"),
                "consumed_by_source": written_row.get("consumed_by_source"),
                "result_gcs_uri": written_row.get("result_gcs_uri"),
                "timestamp_utc": written_row["timestamp_utc"],
            },
            trial_status_gcs,
            work_dir=work_dir,
            name="trial_status.json",
        )
    else:
        _log(
            f"Committed ledger row belongs to winning attempt {written_row.get('attempt_id')!r}; "
            "skipping status.json overwrite from non-winning attempt."
        )
    _log(
        f"COMPLETED recipe={recipe.recipe_id} status={written_row['status']} gpu_type={gpu_type} "
        f"platform=vertex score={written_row.get('score')} wall={elapsed_wall:.1f}s"
    )
    return 0


# ---------------------------------------------------------------------------
# Mode (b): Stage C SFT + Export on Vertex Spot A100 (verified deterministic resume ONLY)
# ---------------------------------------------------------------------------


def _validate_complete_marker_dict(marker: Any, *, ckpt_label: str) -> dict[str, str]:
    if not isinstance(marker, dict):
        raise ValueError(f"Invalid completion marker in {ckpt_label}")
    files_sha = marker.get("files_sha256")
    if not isinstance(files_sha, dict) or not files_sha:
        raise ValueError(
            f"Checkpoint {ckpt_label} completion marker missing non-empty files_sha256 hash manifest"
        )
    required = list(stage_c_driver.REQUIRED_RESUME_CHECKPOINT_FILES) + [SAMPLER_STATE_FILENAME]
    missing_hashes = [fn for fn in required if fn not in files_sha]
    if missing_hashes:
        raise ValueError(
            f"Checkpoint {ckpt_label} completion marker missing hashes for required files: {', '.join(missing_hashes)}"
        )
    validated: dict[str, str] = {}
    for rel, exp_hash in files_sha.items():
        rel_s = str(rel).strip().lstrip("/")
        sha_s = str(exp_hash or "").strip().lower()
        if not rel_s or not _SHA256_HEX_RE.match(sha_s):
            raise ValueError(f"Checkpoint {ckpt_label} has invalid hash entry {rel!r}={exp_hash!r}")
        validated[rel_s] = sha_s
    return validated


def _download_and_verify_complete_checkpoint(
    *,
    ckpt_gcs_uri: str,
    target_dir: Path,
) -> Path:
    """Download one GCS checkpoint prefix into ``target_dir`` ONLY if complete hash manifest validates."""
    marker_res = _run_gcloud(
        ["storage", "cat", f"{ckpt_gcs_uri.rstrip('/')}/{CHECKPOINT_COMPLETE_FILENAME}"],
        timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
        retries=2,
        allow_not_found=True,
    )
    if marker_res.returncode != 0 or not marker_res.stdout.strip():
        raise FileNotFoundError(f"GCS checkpoint {ckpt_gcs_uri} lacks {CHECKPOINT_COMPLETE_FILENAME}")
    files_sha = _validate_complete_marker_dict(json.loads(marker_res.stdout), ckpt_label=ckpt_gcs_uri)

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    cp_res = _run_gcloud(
        ["storage", "cp", "-r", f"{ckpt_gcs_uri.rstrip('/')}/*", str(target_dir)],
        timeout=300.0,
        retries=2,
    )
    if cp_res.returncode != 0:
        raise RuntimeError(f"Failed downloading GCS checkpoint {ckpt_gcs_uri}: {cp_res.stderr}")

    stage_c_driver.verify_local_resume_checkpoint(target_dir)
    if not (target_dir / SAMPLER_STATE_FILENAME).is_file():
        raise RuntimeError(
            f"GCS checkpoint {ckpt_gcs_uri} is missing {SAMPLER_STATE_FILENAME}; "
            "refusing unsafe Spot resume without verified deterministic epoch sampler state!"
        )
    actual_relpaths = {
        p.relative_to(target_dir).as_posix()
        for p in target_dir.rglob("*")
        if p.is_file() and p.name != CHECKPOINT_COMPLETE_FILENAME
    }
    if actual_relpaths != set(files_sha.keys()):
        raise ValueError(
            f"Checkpoint {ckpt_gcs_uri} file set mismatch vs hash manifest: "
            f"extra={sorted(actual_relpaths - set(files_sha.keys()))}, "
            f"missing={sorted(set(files_sha.keys()) - actual_relpaths)}"
        )
    for rel, exp_hash in files_sha.items():
        fp = target_dir / rel
        got = _sha256_file(fp)
        if got != exp_hash:
            raise ValueError(f"SHA-256 mismatch on {fp}: expected {exp_hash}, got {got}")
    return target_dir


def restore_latest_complete_sft_checkpoint(
    *,
    run_gcs_uri: str,
    out_dir: Path,
) -> tuple[Path | None, Path | None]:
    """Discover newest COMPLETE GCS checkpoint (verified hash manifest) + referenced best_model_checkpoint."""
    checkpoints_gcs_uri = f"{run_gcs_uri.rstrip('/')}/checkpoints"
    res = _run_gcloud(
        ["storage", "ls", f"{checkpoints_gcs_uri}/"],
        timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
        retries=2,
        allow_not_found=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return None, None

    candidates: list[tuple[int, str]] = []
    for raw in res.stdout.splitlines():
        uri = raw.strip().rstrip("/")
        m = _CKPT_STEP_RE.search(uri)
        if m:
            candidates.append((int(m.group(1)), uri))
    candidates.sort(key=lambda t: t[0], reverse=True)

    selected_uri: str | None = None
    for _step, uri in candidates:
        marker_res = _run_gcloud(
            ["storage", "cat", f"{uri}/{CHECKPOINT_COMPLETE_FILENAME}"],
            timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
            retries=1,
            allow_not_found=True,
        )
        if marker_res.returncode == 0 and marker_res.stdout.strip():
            try:
                _validate_complete_marker_dict(json.loads(marker_res.stdout), ckpt_label=uri)
                selected_uri = uri
                break
            except Exception as exc:
                _log(f"Skipping checkpoint prefix with invalid completion/hash manifest ({exc}): {uri}")
                continue
        _log(f"Skipping incomplete Spot checkpoint prefix (missing {CHECKPOINT_COMPLETE_FILENAME}): {uri}")

    if selected_uri is None:
        return None, None

    ckpt_name = selected_uri.rsplit("/", 1)[-1]
    resume_local_dir = _download_and_verify_complete_checkpoint(
        ckpt_gcs_uri=selected_uri,
        target_dir=out_dir / ckpt_name,
    )
    _log(f"Verified complete Spot resume checkpoint: {selected_uri} -> {resume_local_dir}")

    restored_best_dir: Path | None = None
    tr_state = json.loads((resume_local_dir / "trainer_state.json").read_text(encoding="utf-8"))
    best_raw = str(tr_state.get("best_model_checkpoint") or "").strip().rstrip("/")
    if best_raw:
        best_path = Path(best_raw)
        best_name = best_path.name
        if not _CKPT_STEP_RE.match(best_name + "/"):
            raise ValueError(f"Invalid best_model_checkpoint in trainer_state.json: {best_raw!r}")
        expected_best_dir = out_dir / best_name
        if best_path != expected_best_dir:
            raise ValueError(
                f"Spot resume best_model_checkpoint path mismatch: trainer_state expects {best_path}, "
                f"resolved out_dir target is {expected_best_dir}"
            )
        if best_name == ckpt_name:
            restored_best_dir = resume_local_dir
        else:
            restored_best_dir = _download_and_verify_complete_checkpoint(
                ckpt_gcs_uri=f"{checkpoints_gcs_uri}/{best_name}",
                target_dir=expected_best_dir,
            )
            _log(f"Restored referenced best_model_checkpoint: {checkpoints_gcs_uri}/{best_name} -> {restored_best_dir}")
    return resume_local_dir, restored_best_dir


def _export_and_publish_sft_done(
    *,
    run_name: str,
    cfg: dict[str, Any],
    base_model_arg: str,
    adapter_dir: Path,
    tr_manifest: dict[str, Any],
    export_dir: Path,
    export_gcs_uri: str,
    status_gcs_uri: str,
    expected_gpu: str,
    work_dir: Path,
) -> int:
    export_cmd = [
        sys.executable,
        str(REPO_ROOT / "train" / "export_gguf.py"),
        "--base-model",
        str(base_model_arg),
        "--model-revision",
        PINNED_HF_MODEL_REVISION,
        "--adapter-path",
        str(adapter_dir),
        "--run-name",
        run_name,
        "--output-dir",
        str(export_dir),
        "--outtype",
        str(cfg.get("export_outtype", "bf16")),
        "--quant",
        str(cfg.get("export_quant", "Q4_K_M")),
        "--gcs-uri",
        export_gcs_uri,
    ]
    for tok in cfg.get("modelfile_stops") or ["<turn|>", "<eos>"]:
        export_cmd.extend(["--modelfile-stop", str(tok)])
    if _run_worker_subprocess(export_cmd).returncode != 0:
        raise RuntimeError("export_gguf.py failed")
    export_info = stage_c_driver.verify_export_bundle_checksums(export_dir / "bundle")

    _publish_json_gcs(
        {
            "status": "DONE",
            "exit_code": 0,
            "run_name": run_name,
            "platform": "vertex",
            "gpu_type": expected_gpu,
            "export_gcs_uri": export_gcs_uri,
            "export_bundle": export_info,
            "best_eval_loss": tr_manifest.get("best_eval_loss"),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        status_gcs_uri,
        work_dir=work_dir,
        name="stage_c_status.json",
    )
    return 0


def run_vertex_sft(args: argparse.Namespace) -> int:
    assert_keyless_adc_env()
    validate_capri_gcs_uri(args.gcs_root)
    if args.data_gcs_root:
        validate_capri_gcs_uri(args.data_gcs_root)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = REPO_ROOT / args.config
    if not cfg_path.is_file():
        raise FileNotFoundError(f"SFT config not found: {args.config}")

    cfg = validate_vertex_sft_config(json.loads(cfg_path.read_text(encoding="utf-8")))
    run_name = str(cfg["run_name"]).strip()
    data_subdir = str(cfg.get("data_subdir") or "data/stage_B/final").strip("/")
    export_subdir = str(cfg.get("export_subdir") or f"exports/{run_name}").strip("/")
    manifest_rel = str(cfg.get("stage_b_manifest") or "manifests/stage_B_manifest.json")
    manifest_path = Path(args.stage_b_manifest) if args.stage_b_manifest else (REPO_ROOT / manifest_rel)

    if not args.skip_code_manifest:
        verify_code_manifest(REPO_ROOT, manifest_path=REPO_ROOT / "ar" / "code_manifest.json")

    gcs_root = args.gcs_root.rstrip("/")
    data_gcs_root = (args.data_gcs_root or gcs_root).rstrip("/")
    run_gcs_uri = f"{gcs_root}/runs/{run_name}"
    export_gcs_uri = f"{gcs_root}/{export_subdir}"
    status_gcs_uri = f"{run_gcs_uri}/stage_c_status.json"

    expected_gpu = normalize_gpu_type(args.expected_gpu_type)
    base_model_arg = str(args.base_model or cfg.get("base_model") or PINNED_HF_MODEL_ID)
    if not args.dry_run:
        if expected_gpu != DEFAULT_VERTEX_GPU_TYPE:
            raise ValueError(f"Vertex Spot SFT expected GPU={DEFAULT_VERTEX_GPU_TYPE!r}, got {expected_gpu!r}")
        preflight = stage_c_driver.run_cuda_preflight(require_4bit_override=True)
        gpu_name = str(preflight.get("gpu_name") or "")
        gpu_type = normalize_gpu_type(gpu_name)
        if expected_gpu and gpu_type != expected_gpu:
            raise RuntimeError(f"Vertex SFT expected GPU={expected_gpu!r}, detected {gpu_name!r}")

        # Verify pinned HF snapshot & all 3 tokenizer/chat_template SHA-256 hashes identically to AR!
        if not Path(base_model_arg).is_dir():
            from huggingface_hub import snapshot_download

            base_model_arg = str(
                snapshot_download(
                    repo_id=base_model_arg,
                    revision=PINNED_HF_MODEL_REVISION,
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
                )
            )
        verify_full_pinned_snapshot_local(Path(base_model_arg))
        _log(f"Pinned HF snapshot & tokenizer hashes verified for SFT: {base_model_arg}")

    # Short-circuit if already DONE on GCS
    st_res = _run_gcloud(
        ["storage", "cat", status_gcs_uri],
        timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
        retries=1,
        allow_not_found=True,
    )
    if st_res.returncode == 0 and st_res.stdout.strip():
        try:
            st_obj = json.loads(st_res.stdout)
            if isinstance(st_obj, dict) and st_obj.get("status") == "DONE" and int(st_obj.get("exit_code", 1)) == 0:
                _log(f"Stage C SFT {run_name!r} already DONE in GCS; skipping redundant work.")
                return 0
        except Exception:
            pass

    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_local = data_dir / "train.jsonl"
    val_local = data_dir / "val.jsonl"
    for fname, dst in (("train.jsonl", train_local), ("val.jsonl", val_local)):
        _gcloud_cp(f"{data_gcs_root}/{data_subdir}/{fname}", str(dst), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
    stage_c_driver.verify_stage_b_dataset_hashes(manifest_path, train_local, val_local)

    out_dir = work_dir / "outputs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    final_adapter_dir = out_dir / "final_adapter"
    export_dir = work_dir / f"export_{run_name}"

    # Export-only recovery (1): Check if final adapter + completed training_manifest.json already exist in GCS!
    gcs_adapter_manifest_res = _run_gcloud(
        ["storage", "cat", f"{run_gcs_uri}/adapter/training_manifest.json"],
        timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
        retries=1,
        allow_not_found=True,
    )
    if not args.dry_run and gcs_adapter_manifest_res.returncode == 0 and gcs_adapter_manifest_res.stdout.strip():
        try:
            gcs_tr_manifest = json.loads(gcs_adapter_manifest_res.stdout)
        except Exception:
            gcs_tr_manifest = None
        if isinstance(gcs_tr_manifest, dict):
            ok_full, _ep_msg = stage_c_driver.check_full_epochs_completed(
                gcs_tr_manifest, required_epochs=float(cfg.get("epochs", 2.0))
            )
            if ok_full:
                if final_adapter_dir.exists():
                    shutil.rmtree(final_adapter_dir)
                final_adapter_dir.mkdir(parents=True, exist_ok=True)
                cp_ad = _run_gcloud(
                    ["storage", "cp", "-r", f"{run_gcs_uri}/adapter/*", str(final_adapter_dir)],
                    timeout=300.0,
                    retries=2,
                )
                if cp_ad.returncode != 0:
                    raise RuntimeError(f"Failed pulling completed GCS adapter: {cp_ad.stderr}")
                best_ckpt_raw = str(gcs_tr_manifest.get("best_model_checkpoint") or "").strip().rstrip("/")
                best_ckpt_name = Path(best_ckpt_raw).name if best_ckpt_raw else ""
                if not best_ckpt_name or not _CKPT_STEP_RE.match(best_ckpt_name + "/"):
                    raise ValueError(
                        f"Export-only recovery requires valid best_model_checkpoint in training_manifest.json (got {best_ckpt_raw!r})"
                    )
                expected_best_dir = out_dir / best_ckpt_name
                _download_and_verify_complete_checkpoint(
                    ckpt_gcs_uri=f"{run_gcs_uri}/checkpoints/{best_ckpt_name}",
                    target_dir=expected_best_dir,
                )
                gcs_tr_manifest = {
                    **gcs_tr_manifest,
                    "best_model_checkpoint": str(expected_best_dir),
                }
                (final_adapter_dir / "training_manifest.json").write_text(
                    json.dumps(gcs_tr_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                stage_c_driver.verify_best_checkpoint_for_export(gcs_tr_manifest, require_path_exists=True)
                _log("Export-only recovery: restored & verified best checkpoint; running export_gguf only.")
                return _export_and_publish_sft_done(
                    run_name=run_name,
                    cfg=cfg,
                    base_model_arg=base_model_arg,
                    adapter_dir=final_adapter_dir,
                    tr_manifest=gcs_tr_manifest,
                    export_dir=export_dir,
                    export_gcs_uri=export_gcs_uri,
                    status_gcs_uri=status_gcs_uri,
                    expected_gpu=expected_gpu,
                    work_dir=work_dir,
                )

    # Spot resume discovery: restore newest COMPLETE checkpoint + referenced best checkpoint directly into out_dir!
    resume_local_dir, restored_best = restore_latest_complete_sft_checkpoint(
        run_gcs_uri=run_gcs_uri,
        out_dir=out_dir,
    )

    # Export-only recovery (2): If preemption happened AFTER the final step checkpoint was saved,
    # Trainer refuses resume (global_step >= max_steps). Recover adapter from best checkpoint & export!
    if not args.dry_run and resume_local_dir is not None:
        tr_state = json.loads((resume_local_dir / "trainer_state.json").read_text(encoding="utf-8"))
        ck_step = int(tr_state.get("global_step") or 0)
        ck_max = int(tr_state.get("max_steps") or 0)
        ck_ep = float(tr_state.get("epoch") or 0.0)
        req_ep = float(cfg.get("epochs", 2.0))
        if ck_max > 0 and ck_step >= ck_max and (ck_ep + 1e-3 >= req_ep):
            best_src = restored_best or resume_local_dir
            if final_adapter_dir.exists():
                shutil.rmtree(final_adapter_dir)
            shutil.copytree(best_src, final_adapter_dir)
            rec_manifest = {
                "stage": "sft_qlora",
                "run_name": run_name,
                "base_model": base_model_arg,
                "model_revision": PINNED_HF_MODEL_REVISION,
                "completed_epochs": round(ck_ep, 6),
                "completed_full_epochs": True,
                "global_steps": ck_step,
                "planned_total_steps": ck_max,
                "best_model_checkpoint": str(best_src),
                "best_eval_loss": tr_state.get("best_metric"),
                "best_checkpoint_verified": True,
                "lm_only_lora_verified": True,
                "recovered_from_final_checkpoint": True,
            }
            (final_adapter_dir / "training_manifest.json").write_text(
                json.dumps(rec_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            stage_c_driver.verify_best_checkpoint_for_export(rec_manifest, require_path_exists=True)
            gcs_upload_dir_contents(final_adapter_dir, f"{run_gcs_uri}/adapter")
            _log(
                f"Export-only recovery from final checkpoint {resume_local_dir.name} "
                f"(global_step={ck_step} >= max_steps={ck_max}); skipping trainer."
            )
            return _export_and_publish_sft_done(
                run_name=run_name,
                cfg=cfg,
                base_model_arg=base_model_arg,
                adapter_dir=final_adapter_dir,
                tr_manifest=rec_manifest,
                export_dir=export_dir,
                export_gcs_uri=export_gcs_uri,
                status_gcs_uri=status_gcs_uri,
                expected_gpu=expected_gpu,
                work_dir=work_dir,
            )

    train_cmd = [
        sys.executable,
        str(REPO_ROOT / "train" / "train_sft_qlora.py"),
        "--config",
        str(cfg_path),
        "--base-model",
        base_model_arg,
        "--train-file",
        str(train_local),
        "--val-file",
        str(val_local),
        "--output-dir",
        str(out_dir),
        "--gcs-uri",
        run_gcs_uri,
        "--save-steps",
        str(cfg["save_steps"]),
        "--no-reduce-max-steps",
        "--require-deterministic-resume",
    ]
    if resume_local_dir is not None:
        train_cmd.extend(["--resume-from-checkpoint", str(resume_local_dir)])
    if args.dry_run:
        train_cmd.append("--dry-run")

    rc = _run_worker_subprocess(train_cmd).returncode
    if rc != 0:
        raise RuntimeError(f"train_sft_qlora.py exited with rc={rc}")
    if args.dry_run:
        return 0

    manifest_out = final_adapter_dir / "training_manifest.json"
    if not manifest_out.is_file():
        raise RuntimeError(f"Missing final_adapter/training_manifest.json after SFT: {manifest_out}")
    tr_manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
    ok_epochs, ep_reason = stage_c_driver.check_full_epochs_completed(
        tr_manifest, required_epochs=float(cfg.get("epochs", 2.0))
    )
    if not ok_epochs:
        _publish_json_gcs(
            {
                "status": "INCOMPLETE",
                "exit_code": 2,
                "reason": ep_reason,
                "run_name": run_name,
                "platform": "vertex",
                "gpu_type": expected_gpu,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            status_gcs_uri,
            work_dir=work_dir,
            name="stage_c_status.json",
        )
        return 2

    stage_c_driver.verify_best_checkpoint_for_export(tr_manifest, require_path_exists=True)
    return _export_and_publish_sft_done(
        run_name=run_name,
        cfg=cfg,
        base_model_arg=base_model_arg,
        adapter_dir=final_adapter_dir,
        tr_manifest=tr_manifest,
        export_dir=export_dir,
        export_gcs_uri=export_gcs_uri,
        status_gcs_uri=status_gcs_uri,
        expected_gpu=expected_gpu,
        work_dir=work_dir,
    )


# ---------------------------------------------------------------------------
# Mode (c): A100 NF4 + PagedAdamW8bit 2-step smoke check (container/host verify)
# ---------------------------------------------------------------------------


def _validate_smoke_metrics(losses: Sequence[float], delta: float) -> None:
    if not losses:
        raise RuntimeError("Smoke check recorded zero training losses")
    for idx, val in enumerate(losses):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            raise RuntimeError(f"Smoke check non-finite loss at step {idx}: {val!r}")
    if (
        not isinstance(delta, (int, float))
        or isinstance(delta, bool)
        or not math.isfinite(float(delta))
        or float(delta) <= 0.0
    ):
        raise RuntimeError(f"Smoke check requires finite positive LoRA weight delta (got {delta!r})")


def run_vertex_smoke(args: argparse.Namespace) -> int:
    assert_keyless_adc_env()
    validate_capri_gcs_uri(args.gcs_root)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    gcs_root = args.gcs_root.rstrip("/")
    smoke_status_gcs = f"{gcs_root}/smoke/{args.vertex_job_id}/smoke_result.json"

    if not args.skip_code_manifest:
        verify_code_manifest(REPO_ROOT, manifest_path=REPO_ROOT / "ar" / "code_manifest.json")

    expected_gpu = normalize_gpu_type(args.expected_gpu_type)
    if expected_gpu != DEFAULT_VERTEX_GPU_TYPE:
        raise ValueError(f"Smoke test locked to {DEFAULT_VERTEX_GPU_TYPE}, got {expected_gpu!r}")

    if args.dry_run:
        summary = {
            "status": "OK",
            "mode": "smoke",
            "dry_run": True,
            "gpu_type": expected_gpu,
            "quant": "nf4",
            "optimizer": "paged_adamw_8bit",
            "steps": 2,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        print(json.dumps(summary, indent=2))
        return 0

    preflight = stage_c_driver.run_cuda_preflight(require_4bit_override=True)
    gpu_name = str(preflight.get("gpu_name") or "")
    gpu_type = normalize_gpu_type(gpu_name)
    if gpu_type != DEFAULT_VERTEX_GPU_TYPE:
        raise RuntimeError(f"Smoke test expected A100, got {gpu_name!r} ({gpu_type!r})")

    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    base_model_arg = args.base_model
    if not Path(base_model_arg).is_dir():
        from huggingface_hub import snapshot_download

        base_model_arg = str(
            snapshot_download(
                repo_id=base_model_arg,
                revision=args.hf_revision,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
            )
        )
    verify_full_pinned_snapshot_local(Path(base_model_arg))

    hf_kwargs = {} if Path(base_model_arg).is_dir() else {"revision": args.hf_revision}
    processor = AutoProcessor.from_pretrained(base_model_arg, **hf_kwargs)
    tokenizer = getattr(processor, "tokenizer", processor)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
    )
    model = AutoModelForMultimodalLM.from_pretrained(
        base_model_arg,
        device_map="auto",
        dtype=torch.bfloat16,
        quantization_config=bnb_cfg,
        attn_implementation="sdpa",
        **hf_kwargs,
    )
    model.config.use_cache = False
    lora_cfg = LoraConfig(**build_vertex_smoke_lora_config_dict())
    model = get_peft_model(model, lora_cfg)
    attached_lora_paths = sorted(
        {
            name.rsplit(".lora_A", 1)[0]
            for name, _ in model.named_modules()
            if name.endswith(".lora_A")
        }
    )
    validate_lm_only_lora_module_paths(attached_lora_paths)
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters attached in smoke test")
    before_vecs = [p.detach().float().cpu().clone() for p in trainable]

    opt = bnb.optim.PagedAdamW8bit(trainable, lr=1e-4)
    sample = tokenizer("Capri Vertex A100 NF4 PagedAdamW8bit smoke verification.", return_tensors="pt")
    input_ids = sample["input_ids"].to("cuda")
    attention_mask = sample["attention_mask"].to("cuda")

    torch.cuda.reset_peak_memory_stats()
    losses: list[float] = []
    for _step in range(2):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        loss = out.loss
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    torch.cuda.synchronize()
    delta = max(
        float((p.detach().float().cpu() - before_p).abs().max().item())
        for p, before_p in zip(trainable, before_vecs)
    )
    _validate_smoke_metrics(losses, delta)

    image_uri = str(os.environ.get("CAPRI_IMAGE_URI") or "").strip()
    image_digest = str(os.environ.get("CAPRI_IMAGE_DIGEST") or "").strip()
    result = {
        "status": "OK",
        "mode": "smoke",
        "gpu_name": gpu_name,
        "gpu_type": gpu_type,
        "image_uri": image_uri,
        "image_digest": image_digest,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "quant": "nf4",
        "optimizer": "paged_adamw_8bit",
        "steps": 2,
        "losses": losses,
        "weights_updated": True,
        "max_weight_delta": delta,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "vertex_region": args.vertex_region,
        "vertex_job_id": args.vertex_job_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _publish_json_gcs(result, smoke_status_gcs, work_dir=work_dir, name="smoke_result.json")
    if image_digest.startswith("sha256:") and _SHA256_HEX_RE.match(image_digest[7:]):
        digest_hex = image_digest[7:]
        _publish_json_gcs(
            result,
            f"{gcs_root}/smoke/verified/{digest_hex}.json",
            work_dir=work_dir,
            name="smoke_verified.json",
        )
    _log(f"SMOKE PASSED: gpu={gpu_name} digest={image_digest} losses={losses} peak_vram_mib={result['peak_vram_mib']}")
    return 0


# ---------------------------------------------------------------------------
# Mode (d): Stage B3 Targeted Capri Synthesis on Vertex Spot A100 (Ollama v0.33.3 + gemma4:26b)
# ---------------------------------------------------------------------------


def _safe_extract_tar_gz(archive_path: Path, dst_dir: Path) -> None:
    """Safely extract a .tar.gz archive into dst_dir without path traversal."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    resolved_dst = dst_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            target = (resolved_dst / member.name).resolve()
            if resolved_dst not in target.parents and target != resolved_dst:
                raise RuntimeError(f"Unsafe archive member path: {member.name!r}")
        if sys.version_info >= (3, 12):
            tf.extractall(resolved_dst, filter="data")
        else:
            tf.extractall(resolved_dst)


def _merge_jsonl_by_scenario_id(src_paths: Sequence[Path], dst_path: Path) -> int:
    """Merge JSONL files deduplicating by scenario id (latest non-empty valid JSON row wins)."""
    ordered_ids: list[str] = []
    by_id: dict[str, str] = {}
    anonymous: list[str] = []
    for p in src_paths:
        if not p.is_file():
            continue
        for raw_ln in p.read_text(encoding="utf-8").splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            sid = str(obj.get("id") or obj.get("scenario_id") or "").strip()
            canonical = json.dumps(obj, ensure_ascii=False)
            if sid:
                if sid not in by_id:
                    ordered_ids.append(sid)
                by_id[sid] = canonical
            else:
                anonymous.append(canonical)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    lines = [by_id[sid] for sid in ordered_ids] + anonymous
    tmp_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    os.replace(tmp_path, dst_path)
    return len(lines)


def _merge_rejected_jsonl_by_id_attempt(src_paths: Sequence[Path], dst_path: Path) -> int:
    """Merge rejected attempt JSONL files preserving distinct (scenario_id, attempt) pairs for Spot resume."""
    ordered_keys: list[tuple[str, int]] = []
    by_key: dict[tuple[str, int], str] = {}
    anonymous: list[str] = []
    for p in src_paths:
        if not p.is_file():
            continue
        for raw_ln in p.read_text(encoding="utf-8").splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            sid = str(obj.get("id") or obj.get("scenario_id") or "").strip()
            try:
                att = int(obj.get("attempt") or 0)
            except (TypeError, ValueError):
                att = 0
            canonical = json.dumps(obj, ensure_ascii=False)
            if sid and att > 0:
                key = (sid, att)
                if key not in by_key:
                    ordered_keys.append(key)
                by_key[key] = canonical
            else:
                anonymous.append(canonical)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    lines = [by_key[k] for k in ordered_keys] + anonymous
    tmp_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    os.replace(tmp_path, dst_path)
    return len(lines)


def _normalize_digest(digest: str) -> str:
    d = str(digest or "").strip().lower()
    if not d:
        return ""
    return d if d.startswith("sha256:") else f"sha256:{d}"


def provision_and_verify_synth_assets(
    *,
    work_dir: Path,
    data_gcs_root: str,
    stage_b3_gcs: str,
    stage_b_manifest: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download & SHA-256-verify B-12 evals, smoke exclusions, v1 train/val, and E4B tokenizer BEFORE Ollama starts."""
    from capri_ft.leakage import LeakageGuard, resolve_default_evals_root
    from capri_ft.stage_b3 import (
        B12_EVALS_ARCHIVE_NAME,
        B12_EVALS_ARCHIVE_SHA256,
        B12_EVALS_EXPECTED_SNIPPETS,
        STAGE_B3_SMOKE_EXCLUDE_SHA256,
        STAGE_B3_TOKENIZER_SHA256,
        STAGE_B3_TOKENIZER_SUBDIR,
    )
    from capri_ft.validate import resolve_default_tokenizer_dir

    assets_gcs = f"{stage_b3_gcs.rstrip('/')}/assets"
    assets_dir = work_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage B v1 train + val
    v1_dir = work_dir / "v1_exclude"
    v1_dir.mkdir(parents=True, exist_ok=True)
    v1_train = v1_dir / "train.jsonl"
    v1_val = v1_dir / "val.jsonl"
    _gcloud_cp(f"{data_gcs_root}/data/stage_B/final/train.jsonl", str(v1_train), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
    _gcloud_cp(f"{data_gcs_root}/data/stage_B/final/val.jsonl", str(v1_val), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
    _verify_v1_exclude_hashes_if_live(Path(stage_b_manifest), v1_train, v1_val, dry_run=dry_run)
    exclude_paths: list[Path] = [v1_train, v1_val]

    if dry_run:
        evals_dir = resolve_default_evals_root()
        tok_dir = resolve_default_tokenizer_dir()
        smoke_local = REPO_ROOT / "data" / "open_smoke.jsonl"
        if smoke_local.is_file():
            exclude_paths.append(smoke_local)
        os.environ["CAPRI_EVALS_ROOT"] = str(evals_dir)
        os.environ["CAPRI_TOKENIZER_DIR"] = str(tok_dir)
        os.environ["CAPRI_REQUIRE_TOKENIZER"] = "1"
        return {
            "evals_dir": evals_dir,
            "tokenizer_dir": tok_dir,
            "exclude_paths": exclude_paths,
            "eval_snippets": B12_EVALS_EXPECTED_SNIPPETS,
        }

    # 2. Pinned B-12 evals index (commit 36d557d, exact SHA-256 & 472 snippets)
    evals_archive = assets_dir / B12_EVALS_ARCHIVE_NAME
    _gcloud_cp(f"{assets_gcs}/{B12_EVALS_ARCHIVE_NAME}", str(evals_archive), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
    got_evals_sha = _sha256_file(evals_archive)
    if got_evals_sha != B12_EVALS_ARCHIVE_SHA256:
        raise RuntimeError(
            f"B-12 evals archive SHA-256 mismatch: expected {B12_EVALS_ARCHIVE_SHA256}, got {got_evals_sha}"
        )
    evals_dir = assets_dir / "b12_evals"
    if evals_dir.exists():
        shutil.rmtree(evals_dir)
    _safe_extract_tar_gz(evals_archive, evals_dir)
    guard = LeakageGuard.from_b12_evals(evals_dir)
    n_snippets = int(guard.stats()["indexed_snippets"])
    if n_snippets != B12_EVALS_EXPECTED_SNIPPETS:
        raise RuntimeError(
            f"B-12 evals LeakageGuard snippet count mismatch: expected {B12_EVALS_EXPECTED_SNIPPETS}, got {n_snippets}"
        )

    # 3. Smoke exclusion files (open_smoke.jsonl + smoke_v01 train/val, exact SHA-256s)
    smoke_dir = assets_dir / "smoke_exclude"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in STAGE_B3_SMOKE_EXCLUDE_SHA256.items():
        dst = smoke_dir / fname
        _gcloud_cp(f"{assets_gcs}/{fname}", str(dst), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
        got_sha = _sha256_file(dst)
        if got_sha != exp_sha:
            raise RuntimeError(
                f"Smoke exclusion {fname!r} SHA-256 mismatch: expected {exp_sha}, got {got_sha}"
            )
        exclude_paths.append(dst)

    # 4. Pinned Gemma 4 E4B tokenizer (revision 4ecc2ba, exact AR tokenizer SHA-256s)
    tok_dir = assets_dir / STAGE_B3_TOKENIZER_SUBDIR
    tok_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in STAGE_B3_TOKENIZER_SHA256.items():
        dst = tok_dir / fname
        _gcloud_cp(f"{assets_gcs}/{STAGE_B3_TOKENIZER_SUBDIR}/{fname}", str(dst), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
        got_sha = _sha256_file(dst)
        if got_sha != exp_sha:
            raise RuntimeError(
                f"Tokenizer asset {fname!r} SHA-256 mismatch: expected {exp_sha}, got {got_sha}"
            )

    os.environ["CAPRI_EVALS_ROOT"] = str(evals_dir)
    os.environ["CAPRI_TOKENIZER_DIR"] = str(tok_dir)
    os.environ["CAPRI_REQUIRE_TOKENIZER"] = "1"
    _log(
        f"Verified Stage B3 assets: evals_snippets={n_snippets}, "
        f"exclude_files={len(exclude_paths)}, tokenizer={tok_dir}"
    )
    return {
        "evals_dir": evals_dir,
        "tokenizer_dir": tok_dir,
        "exclude_paths": exclude_paths,
        "eval_snippets": n_snippets,
    }


# gemma4:26b cold load on A100 takes ~105 s (llama-server start) before the first token; 180 s probe timed out live.
OLLAMA_PROBE_TIMEOUT_SEC = 900


def ensure_ollama_server(
    work_dir: Path,
    *,
    teacher_model: str = "gemma4:26b",
    expected_digest: str | None = None,
    ollama_port: int = 11434,
    num_parallel: int = 4,
    num_ctx: int | None = None,
    kv_cache_type: str | None = None,
    startup_timeout_sec: float = 120.0,
) -> tuple[dict[str, Any], subprocess.Popen[str]]:
    """Ensure pinned Ollama v0.33.3 is running with num_ctx=8192, kv_cache=q8_0, and exact teacher digest."""
    from capri_ft.stage_b3 import (
        OLLAMA_LINUX_AMD64_URL,
        OLLAMA_V0333_SHA256,
        OLLAMA_VERSION,
        STAGE_B3_OLLAMA_KV_CACHE_TYPE,
        STAGE_B3_OLLAMA_NUM_CTX,
        STAGE_B3_TEACHER_DIGEST,
    )

    eff_expected_digest = _normalize_digest(
        STAGE_B3_TEACHER_DIGEST if expected_digest is None else expected_digest
    )
    eff_num_ctx = int(STAGE_B3_OLLAMA_NUM_CTX if num_ctx is None else num_ctx)
    eff_kv_cache = str(STAGE_B3_OLLAMA_KV_CACHE_TYPE if kv_cache_type is None else kv_cache_type)

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ollama_bin = shutil.which("ollama") or "/usr/local/bin/ollama"
    if not Path(ollama_bin).is_file():
        archive = work_dir / "ollama-linux-amd64.tar.zst"
        archive.parent.mkdir(parents=True, exist_ok=True)
        _log(f"Installing pinned Ollama v{OLLAMA_VERSION} from {OLLAMA_LINUX_AMD64_URL}...")
        subprocess.run(["curl", "-fsSL", OLLAMA_LINUX_AMD64_URL, "-o", str(archive)], check=True, timeout=300)
        got_sha = _sha256_file(archive)
        if got_sha != OLLAMA_V0333_SHA256:
            raise RuntimeError(
                f"Ollama archive SHA-256 mismatch: expected {OLLAMA_V0333_SHA256}, got {got_sha}"
            )
        subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", "/usr/local"], check=True, timeout=180)
        archive.unlink(missing_ok=True)
        ollama_bin = "/usr/local/bin/ollama"

    ver_res = subprocess.run([ollama_bin, "--version"], capture_output=True, text=True, timeout=30)
    ver_out = (ver_res.stdout + " " + ver_res.stderr).strip()
    if OLLAMA_VERSION not in ver_out:
        raise RuntimeError(f"Expected Ollama v{OLLAMA_VERSION}, got {ver_out!r}")

    ollama_env = os.environ.copy()
    ollama_env["OLLAMA_HOST"] = f"127.0.0.1:{int(ollama_port)}"
    ollama_env["OLLAMA_NUM_PARALLEL"] = str(max(1, int(num_parallel)))
    ollama_env["OLLAMA_CONTEXT_LENGTH"] = str(eff_num_ctx)
    ollama_env["OLLAMA_KV_CACHE_TYPE"] = eff_kv_cache
    ollama_env["OLLAMA_FLASH_ATTENTION"] = "1"
    ollama_env["OLLAMA_MODELS"] = str(work_dir / "ollama_models")
    (work_dir / "ollama_models").mkdir(parents=True, exist_ok=True)

    ollama_log = (work_dir / "ollama_serve.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [ollama_bin, "serve"],
        env=ollama_env,
        stdout=ollama_log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    def _stop_proc() -> None:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            ollama_log.close()
        except Exception:
            pass

    base_http = f"http://127.0.0.1:{int(ollama_port)}"
    deadline = time.monotonic() + float(startup_timeout_sec)
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            _stop_proc()
            raise RuntimeError(f"ollama serve exited prematurely with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_http}/api/tags", timeout=3) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(1.0)
    if not ready:
        _stop_proc()
        raise RuntimeError(f"ollama serve did not become ready on port {ollama_port} within {startup_timeout_sec}s")

    _log(f"Ollama ready ({ver_out}); pulling teacher model {teacher_model!r}...")
    pull_res = subprocess.run(
        [ollama_bin, "pull", teacher_model],
        env=ollama_env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if pull_res.returncode != 0:
        _stop_proc()
        raise RuntimeError(f"ollama pull {teacher_model!r} failed (rc={pull_res.returncode}): {pull_res.stderr[-500:]}")

    # Verify exact teacher model digest via /api/tags
    try:
        with urllib.request.urlopen(f"{base_http}/api/tags", timeout=15) as resp:
            tags_payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        _stop_proc()
        raise RuntimeError(f"Failed querying Ollama /api/tags after pull: {exc}") from exc

    matched_model: dict[str, Any] | None = None
    for m in tags_payload.get("models") or []:
        if not isinstance(m, dict):
            continue
        m_name = str(m.get("name") or "")
        if m_name == teacher_model or m_name == f"{teacher_model}:latest":
            matched_model = m
            break
    if matched_model is None:
        _stop_proc()
        raise RuntimeError(f"Pulled model {teacher_model!r} not found in Ollama /api/tags")

    actual_digest = _normalize_digest(str(matched_model.get("digest") or ""))
    if eff_expected_digest and actual_digest != eff_expected_digest:
        _stop_proc()
        raise RuntimeError(
            f"Teacher model {teacher_model!r} digest mismatch: "
            f"expected {eff_expected_digest}, got {actual_digest}"
        )

    # Probe load at num_ctx=8192 and verify effective runtime context_length via /api/ps
    probe_body = json.dumps(
        {
            "model": teacher_model,
            "prompt": "ok",
            "stream": False,
            "options": {"num_predict": 1, "num_ctx": eff_num_ctx},
        }
    ).encode("utf-8")
    probe_req = urllib.request.Request(
        f"{base_http}/api/generate",
        data=probe_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(probe_req, timeout=OLLAMA_PROBE_TIMEOUT_SEC) as resp:
            _ = resp.read()
        with urllib.request.urlopen(f"{base_http}/api/ps", timeout=15) as resp:
            ps_payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        _stop_proc()
        raise RuntimeError(f"Failed verifying Ollama runtime context via /api/generate + /api/ps: {exc}") from exc

    loaded_ctx = 0
    for m in ps_payload.get("models") or []:
        if not isinstance(m, dict):
            continue
        m_name = str(m.get("name") or "")
        if m_name == teacher_model or m_name == f"{teacher_model}:latest":
            loaded_ctx = int(m.get("context_length") or 0)
            break
    if loaded_ctx != eff_num_ctx:
        _stop_proc()
        raise RuntimeError(
            f"Ollama runtime context_length mismatch for {teacher_model!r}: "
            f"expected {eff_num_ctx}, got {loaded_ctx} (env OLLAMA_CONTEXT_LENGTH={eff_num_ctx})"
        )

    info = {
        "ollama_version": ver_out,
        "teacher_model": teacher_model,
        "teacher_digest": actual_digest,
        "num_ctx": loaded_ctx,
        "kv_cache_type": eff_kv_cache,
        "num_parallel": max(1, int(num_parallel)),
    }
    _log(
        f"Teacher model {teacher_model!r} verified: digest={actual_digest} "
        f"num_ctx={loaded_ctx} kv_cache={eff_kv_cache}"
    )
    return info, proc


def _verify_v1_exclude_hashes_if_live(manifest_path: Path, train_local: Path, val_local: Path, *, dry_run: bool) -> None:
    if not dry_run:
        stage_c_driver.verify_stage_b_dataset_hashes(manifest_path, train_local, val_local)


def _run_shard_regate(
    *,
    input_path: Path,
    out_kept: Path,
    out_dropped: Path,
    report_out: Path,
    manifest_path: Path,
    exclude_jsonl: Sequence[Path],
    evals_root: Path | None = None,
    pool_profile: str,
) -> dict[str, Any]:
    import importlib.util

    reg_path = REPO_ROOT / "scripts" / "regate.py"
    spec = importlib.util.spec_from_file_location("capri_regate_worker", reg_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed loading {reg_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.regate_jsonl(
        input_path,
        out_kept=out_kept,
        out_dropped=out_dropped,
        report_out=report_out,
        manifest_path=manifest_path,
        exclude_jsonl=exclude_jsonl,
        evals_root=evals_root,
        use_leakage_guard=True,
        pool_profile=pool_profile,
    )


def run_vertex_synth(args: argparse.Namespace) -> int:
    """Run one Stage B3 open-teacher synthesis shard on Vertex Spot A100 using Ollama v0.33.3 + gemma4:26b."""
    import importlib.util
    from capri_ft.stage_b3 import (
        STAGE_B3_AUTO_STOP_MIN_ATTEMPTS,
        STAGE_B3_AUTO_STOP_MIN_YIELD,
        STAGE_B3_OLLAMA_KV_CACHE_TYPE,
        STAGE_B3_OLLAMA_NUM_CTX,
        STAGE_B3_SHARDS,
        STAGE_B3_SUBTYPE_ZERO_STOP_ATTEMPTS,
        STAGE_B3_TEACHER_DIGEST,
        get_stage_b3_shard_seed,
    )

    assert_keyless_adc_env()
    validate_capri_gcs_uri(args.gcs_root)
    data_gcs_root = (args.data_gcs_root or args.gcs_root).rstrip("/")
    validate_capri_gcs_uri(data_gcs_root)
    stage_b3_gcs = (args.stage_b3_gcs or f"{args.gcs_root.rstrip('/')}/data/stage_B3").rstrip("/")
    validate_capri_gcs_uri(stage_b3_gcs)

    shard_id = str(args.synth_shard or "").strip()
    if shard_id not in STAGE_B3_SHARDS:
        raise ValueError(f"Unknown --synth-shard {shard_id!r}; expected one of {sorted(STAGE_B3_SHARDS)}")
    shard_counts = dict(STAGE_B3_SHARDS[shard_id])
    shard_seed = int(args.synth_seed) if int(args.synth_seed) > 0 else get_stage_b3_shard_seed(shard_id)
    pool_profile = str(args.pool_profile or "stage_b3")

    if not args.skip_code_manifest:
        cm = verify_code_manifest(REPO_ROOT, manifest_path=REPO_ROOT / "ar" / "code_manifest.json")
        _log(f"Code manifest verified: commit={cm['git_commit'][:12]} files={cm['verified_files_count']}")

    if not args.dry_run:
        pf = stage_c_driver.run_cuda_preflight(require_4bit_override=False)
        gpu_name = str(pf.get("gpu_name") or "A100")
        gpu_type = normalize_gpu_type(gpu_name)
        _log(f"Stage B3 synth GPU preflight OK: {gpu_name} ({gpu_type})")
    else:
        gpu_name = "NVIDIA A100 (DRY_RUN)"
        gpu_type = "A100"

    work_dir = Path(args.work_dir)
    shard_work = work_dir / "shards" / shard_id
    shard_work.mkdir(parents=True, exist_ok=True)
    shard_gcs = f"{stage_b3_gcs}/shards/{shard_id}"
    attempt_id = build_attempt_id("stage_b3", shard_id)
    run_id = str(getattr(args, "synth_run_id", "") or os.environ.get("CAPRI_SYNTH_RUN_ID") or f"run_{attempt_id}").strip()
    request_id = str(getattr(args, "vertex_request_id", "") or os.environ.get("CAPRI_VERTEX_REQUEST_ID") or "").strip()
    image_digest = str(os.environ.get("CAPRI_IMAGE_DIGEST") or "").strip()

    attempt_gcs = f"{shard_gcs}/attempts/{attempt_id}"
    attempt_logs_gcs = f"{attempt_gcs}/logs"
    checkpoint_gcs = f"{shard_gcs}/runs/{run_id}/checkpoint"
    setattr(args, "_synth_attempt_log_gcs_uri", f"{attempt_logs_gcs}/worker.log")

    # 1. Provision & SHA-256-verify B-12 evals, smoke exclusions, v1 train/val, and E4B tokenizer BEFORE Ollama starts!
    assets = provision_and_verify_synth_assets(
        work_dir=work_dir,
        data_gcs_root=data_gcs_root,
        stage_b3_gcs=stage_b3_gcs,
        stage_b_manifest=Path(args.stage_b_manifest),
        dry_run=bool(args.dry_run),
    )
    evals_dir = Path(assets["evals_dir"])
    tokenizer_dir = Path(assets["tokenizer_dir"])
    exclude_paths: list[Path] = [Path(p) for p in assets["exclude_paths"]]

    # 2. Write shard quotas + deterministic run_manifest.json (for fail-closed regate replay!)
    quotas_path = shard_work / "quotas.json"
    quotas_path.write_text(json.dumps({"subtype_counts": shard_counts}, indent=2) + "\n", encoding="utf-8")

    reg_spec = importlib.util.spec_from_file_location("capri_regate_mf", REPO_ROOT / "scripts" / "regate.py")
    assert reg_spec is not None and reg_spec.loader is not None
    reg_mod = importlib.util.module_from_spec(reg_spec)
    reg_spec.loader.exec_module(reg_mod)
    run_manifest = reg_mod.build_run_manifest(
        seed=shard_seed,
        subtype_counts=shard_counts,
        exclude_jsonl=exclude_paths,
        evals_root=evals_dir,
        compact_ratio=0.0,
        max_per_last_user_prompt=2,
        pool_profile=pool_profile,
    )
    run_manifest_path = shard_work / "run_manifest.json"
    run_manifest_path.write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    raw_path = shard_work / "raw.jsonl"
    rejected_path = shard_work / "rejected.jsonl"
    stats_path = shard_work / "stats.json"
    regated_path = shard_work / "regated.jsonl"
    regate_dropped_path = shard_work / "regate_dropped.jsonl"
    regate_report_path = shard_work / "regate_report.json"
    synth_log_path = shard_work / "synth_subproc.log"
    ollama_log_path = shard_work / "ollama_serve.log"

    # Best-effort Spot resume: pull prior checkpoint (accepted raw + rejected attempts + stats gate state) for THIS run_id
    if not args.dry_run:
        for fname, dst, merge_fn in (
            ("raw.jsonl", raw_path, _merge_jsonl_by_scenario_id),
            ("rejected.jsonl", rejected_path, _merge_rejected_jsonl_by_id_attempt),
        ):
            ckpt_tmp = shard_work / f"ckpt_pull_{fname}"
            try:
                _gcloud_cp(f"{checkpoint_gcs}/{fname}", str(ckpt_tmp), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
                if ckpt_tmp.is_file():
                    n_resumed = merge_fn([ckpt_tmp, dst], dst)
                    ckpt_tmp.unlink(missing_ok=True)
                    _log(f"Resumed {n_resumed} rows from checkpoint {checkpoint_gcs}/{fname}")
            except Exception:
                ckpt_tmp.unlink(missing_ok=True)
        # Restore checkpointed stats.json (stopped_subtypes / auto_stop_reason) alongside raw & rejected!
        if not stats_path.is_file():
            ckpt_stats = shard_work / "ckpt_pull_stats.json"
            try:
                _gcloud_cp(f"{checkpoint_gcs}/stats.json", str(ckpt_stats), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
                if ckpt_stats.is_file() and ckpt_stats.stat().st_size > 0:
                    os.replace(ckpt_stats, stats_path)
                    _log(f"Resumed checkpoint gate state from {checkpoint_gcs}/stats.json")
            except Exception:
                ckpt_stats.unlink(missing_ok=True)

    abort_event = threading.Event()
    stop_ckpt_event = threading.Event()
    preempted_flag = {"hit": False}
    ollama_proc: subprocess.Popen[str] | None = None
    ollama_info: dict[str, Any] = {
        "ollama_version": "",
        "teacher_model": str(args.teacher_model),
        "teacher_digest": "",
        "num_ctx": 0,
        "kv_cache_type": STAGE_B3_OLLAMA_KV_CACHE_TYPE,
    }
    ckpt_thread: threading.Thread | None = None

    def _sync_checkpoint_snapshot() -> None:
        for src_p in (raw_path, rejected_path, stats_path):
            if not src_p.is_file() or src_p.stat().st_size == 0:
                continue
            snap = shard_work / f".snap_{src_p.name}"
            try:
                shutil.copy2(src_p, snap)
                _gcloud_cp(str(snap), f"{checkpoint_gcs}/{src_p.name}", timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
            except Exception:
                pass
            finally:
                snap.unlink(missing_ok=True)

    def _ckpt_loop() -> None:
        while not stop_ckpt_event.wait(timeout=60.0):
            _sync_checkpoint_snapshot()

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        preempted_flag["hit"] = True
        abort_event.set()
        _log("SIGTERM received during Stage B3 synth; flushing checkpoint cleanly.")

    prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    t0 = time.monotonic()
    rc = 1
    killed = False
    try:
        # 3. Start Ollama v0.33.3 + gemma4:26b INSIDE try/finally so pull/digest/probe failures still upload ollama_serve.log!
        ollama_res, ollama_proc = ensure_ollama_server(
            work_dir=shard_work,
            teacher_model=str(args.teacher_model),
            expected_digest=STAGE_B3_TEACHER_DIGEST,
            num_parallel=int(args.concurrency),
            num_ctx=STAGE_B3_OLLAMA_NUM_CTX,
            kv_cache_type=STAGE_B3_OLLAMA_KV_CACHE_TYPE,
        )
        if isinstance(ollama_res, dict):
            ollama_info = ollama_res
        else:
            # Backward-compat with test stubs returning (version_str, proc)
            ollama_info = {
                "ollama_version": str(ollama_res),
                "teacher_model": str(args.teacher_model),
                "teacher_digest": STAGE_B3_TEACHER_DIGEST,
                "num_ctx": STAGE_B3_OLLAMA_NUM_CTX,
                "kv_cache_type": STAGE_B3_OLLAMA_KV_CACHE_TYPE,
            }

        if not args.dry_run:
            ckpt_thread = threading.Thread(target=_ckpt_loop, name="b3-ckpt-sync", daemon=True)
            ckpt_thread.start()

        cmd = [
            sys.executable,
            "-m",
            "capri_ft.capri_synth",
            "--mode",
            "open-teacher",
            "--teacher-url",
            "http://127.0.0.1:11434/v1",
            "--teacher-model",
            str(args.teacher_model),
            "--temperature",
            str(args.temperature),
            "--reasoning-effort",
            str(args.reasoning_effort),
            "--compact-ratio",
            "0.0",
            "--concurrency",
            str(args.concurrency),
            "--max-scenario-attempts",
            str(args.max_scenario_attempts),
            "--subtype-counts-json",
            str(quotas_path),
            "--seed",
            str(shard_seed),
            "--pool-profile",
            pool_profile,
            "--evals-root",
            str(evals_dir),
            "--out",
            str(raw_path),
            "--rejected-out",
            str(rejected_path),
            "--stats-out",
            str(stats_path),
            "--auto-stop-min-attempts",
            str(STAGE_B3_AUTO_STOP_MIN_ATTEMPTS),
            "--auto-stop-min-yield",
            str(STAGE_B3_AUTO_STOP_MIN_YIELD),
            "--subtype-zero-stop-attempts",
            str(STAGE_B3_SUBTYPE_ZERO_STOP_ATTEMPTS),
        ]
        for ep in exclude_paths:
            cmd.extend(["--exclude-jsonl", str(ep)])

        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        env["CAPRI_EVALS_ROOT"] = str(evals_dir)
        env["CAPRI_TOKENIZER_DIR"] = str(tokenizer_dir)
        env["CAPRI_REQUIRE_TOKENIZER"] = "1"
        compute_deadline = max(60.0, float(args.shard_deadline_sec) - 180.0)
        rc, killed = _run_cancellable_trial_subprocess(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            trial_log_path=synth_log_path,
            timeout_sec=compute_deadline,
            abort_event=abort_event,
        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        stop_ckpt_event.set()
        if ckpt_thread is not None:
            ckpt_thread.join(timeout=5.0)
        if ollama_proc is not None:
            try:
                ollama_proc.terminate()
                ollama_proc.wait(timeout=10)
            except Exception:
                try:
                    ollama_proc.kill()
                except Exception:
                    pass
        # Always push final checkpoint snapshot on exit/preemption
        if not args.dry_run:
            _sync_checkpoint_snapshot()
        # Finding 7: ALWAYS upload synth_subproc.log & ollama_serve.log per attempt (even on error/preemption)
        for log_p in (synth_log_path, ollama_log_path):
            if log_p.is_file():
                try:
                    _gcloud_cp(str(log_p), f"{attempt_logs_gcs}/{log_p.name}", timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
                except Exception as log_exc:
                    _log(f"[WARN] Failed uploading {log_p.name} to {attempt_logs_gcs}: {log_exc}")

    # 4. Run offline CPU regate on shard raw output (CapriSandbox replay + LeakageGuard + E4B tokenizer)
    regate_report: dict[str, Any] = {}
    if raw_path.is_file():
        regate_report = _run_shard_regate(
            input_path=raw_path,
            out_kept=regated_path,
            out_dropped=regate_dropped_path,
            report_out=regate_report_path,
            manifest_path=run_manifest_path,
            exclude_jsonl=exclude_paths,
            evals_root=evals_dir,
            pool_profile=pool_profile,
        )

    # 5. Upload attempt-scoped outputs + latest shard outputs + hash-bound shard_status.json
    elapsed = round(time.monotonic() - t0, 2)
    status_str = "PREEMPTED" if (preempted_flag["hit"] or killed) else ("OK" if rc == 0 else "FAILED")
    artifact_paths = (
        raw_path,
        rejected_path,
        stats_path,
        run_manifest_path,
        regated_path,
        regate_dropped_path,
        regate_report_path,
    )
    for p in artifact_paths:
        if p.is_file():
            _gcloud_cp(str(p), f"{attempt_gcs}/{p.name}", timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC)
            if status_str == "OK" or p in (raw_path, rejected_path, stats_path):
                _gcloud_cp(str(p), f"{shard_gcs}/{p.name}", timeout=DEFAULT_FINAL_UPLOAD_TIMEOUT_SEC)

    shard_status = {
        "status": status_str,
        "shard_id": shard_id,
        "run_id": run_id,
        "request_id": request_id,
        "attempt_id": attempt_id,
        "image_digest": image_digest,
        "seed": shard_seed,
        "pool_profile": pool_profile,
        "teacher_model": str(args.teacher_model),
        "teacher_digest": str(ollama_info.get("teacher_digest") or ""),
        "num_ctx": int(ollama_info.get("num_ctx") or 0),
        "kv_cache_type": str(ollama_info.get("kv_cache_type") or ""),
        "temperature": float(args.temperature),
        "ollama_version": str(ollama_info.get("ollama_version") or ""),
        "gpu_name": gpu_name,
        "gpu_type": gpu_type,
        "blueprints_total": sum(shard_counts.values()),
        "regate_kept": int(regate_report.get("kept") or 0),
        "regate_dropped": int(regate_report.get("dropped") or 0),
        "raw_sha256": _sha256_file(raw_path) if raw_path.is_file() else "",
        "regated_sha256": _sha256_file(regated_path) if regated_path.is_file() else "",
        "regate_report_sha256": _sha256_file(regate_report_path) if regate_report_path.is_file() else "",
        "run_manifest_sha256": _sha256_file(run_manifest_path) if run_manifest_path.is_file() else "",
        "elapsed_sec": elapsed,
        "gcs_prefix": shard_gcs,
        "attempt_gcs_prefix": attempt_gcs,
        "checkpoint_gcs_prefix": checkpoint_gcs,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _publish_json_gcs(shard_status, f"{attempt_gcs}/shard_status.json", work_dir=shard_work, name="attempt_shard_status.json")
    _publish_json_gcs(shard_status, f"{shard_gcs}/shard_status.json", work_dir=shard_work, name="shard_status.json")
    _log(
        f"Stage B3 shard {shard_id!r} finished: status={status_str} run_id={run_id} "
        f"regate_kept={shard_status['regate_kept']} elapsed={elapsed}s"
    )
    return 0 if status_str == "OK" else 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capri Vertex AI Custom Job worker entrypoint.")
    p.add_argument("--mode", required=True, choices=("ar-trial", "sft", "smoke", "synth"))
    p.add_argument("--gcs-root", required=True, help="GCS root prefix inside dedicated Capri bucket.")
    p.add_argument("--data-gcs-root", default="", help="Optional separate GCS prefix inside Capri bucket.")
    p.add_argument("--private-gcs-prefix", default="", help="Optional private GCS prefix inside Capri bucket.")
    p.add_argument("--work-dir", default="/tmp/capri_vertex_work")
    p.add_argument("--expected-gpu-type", default=DEFAULT_VERTEX_GPU_TYPE)
    p.add_argument("--vertex-region", default=os.environ.get("CLOUD_ML_REGION", "unknown"))
    p.add_argument("--vertex-job-id", default=os.environ.get("CLOUD_ML_JOB_ID", "unknown"))
    p.add_argument("--base-model", default=PINNED_HF_MODEL_ID)
    p.add_argument("--hf-revision", default=PINNED_HF_MODEL_REVISION)
    p.add_argument("--stage-b-manifest", default=str(REPO_ROOT / "manifests" / "stage_B_manifest.json"))
    p.add_argument("--skip-code-manifest", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    # AR trial args
    p.add_argument("--round-id", default="vx_round2")
    p.add_argument("--attempt-num", type=int, default=1)
    p.add_argument("--recipe-gcs-uri", default="")
    p.add_argument("--recipe-sha256", default="")
    p.add_argument("--recipe-generation", default="")
    p.add_argument("--splits-manifest", default=str(DEFAULT_SPLITS_MANIFEST_V2))
    p.add_argument("--fixed-steps", type=int, default=DEFAULT_FIXED_STEPS)
    p.add_argument("--trial-deadline-sec", type=float, default=DEFAULT_AR_TRIAL_DEADLINE_SEC)
    p.add_argument("--baseline-recipe-id", default="")
    p.add_argument("--baseline-replica-recipe-id", default="")
    p.add_argument("--noise-replica-pairs", default="")
    # SFT args
    p.add_argument("--config", default="")
    # Stage B3 Synth args
    p.add_argument("--stage-b3-gcs", default="")
    p.add_argument("--synth-shard", default="")
    p.add_argument("--synth-seed", type=int, default=0)
    p.add_argument("--synth-run-id", default="")
    p.add_argument("--vertex-request-id", default="")
    p.add_argument("--teacher-model", default="gemma4:26b")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--reasoning-effort", default="none")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-scenario-attempts", type=int, default=3)
    p.add_argument("--pool-profile", choices=("default", "stage_b3"), default="stage_b3")
    p.add_argument("--shard-deadline-sec", type=float, default=5400.0)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    global _ACTIVE_WORKER_LOG_FH
    args = parse_args(argv)
    log_gcs_uri = resolve_worker_log_gcs_uri(args)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    local_log_path = work_dir / "worker.log"

    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    log_lock = threading.Lock()
    log_fh = local_log_path.open("a", encoding="utf-8")
    _ACTIVE_WORKER_LOG_FH = log_fh
    sys.stdout = _TeeStream(orig_stdout, log_fh, log_lock)  # type: ignore[assignment]
    sys.stderr = _TeeStream(orig_stderr, log_fh, log_lock)  # type: ignore[assignment]
    try:
        _log(f"Worker started: mode={args.mode} job={args.vertex_job_id} worker_log_gcs={log_gcs_uri}")
        assert_keyless_adc_env()
        if args.mode == "ar-trial":
            if not args.recipe_gcs_uri:
                raise ValueError("--recipe-gcs-uri is required for --mode ar-trial")
            return run_vertex_ar_trial(args)
        if args.mode == "smoke":
            return run_vertex_smoke(args)
        if args.mode == "synth":
            return run_vertex_synth(args)
        if not args.config:
            raise ValueError("--config is required for --mode sft")
        return run_vertex_sft(args)
    except BaseException:
        sys.stderr.write(traceback.format_exc())
        sys.stderr.flush()
        raise
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr
            _ACTIVE_WORKER_LOG_FH = None
            log_fh.close()
        attempt_log_uri = str(getattr(args, "_synth_attempt_log_gcs_uri", "") or "")
        if not args.dry_run:
            log_destinations: list[str] = [log_gcs_uri]
            if args.mode == "synth" and getattr(args, "synth_shard", ""):
                b3_root = (getattr(args, "stage_b3_gcs", "") or f"{args.gcs_root.rstrip('/')}/data/stage_B3").rstrip("/")
                log_destinations.append(f"{b3_root}/shards/{args.synth_shard}/worker.log")
                if attempt_log_uri:
                    log_destinations.append(attempt_log_uri)
            for dst_uri in log_destinations:
                try:
                    _upload_worker_log_gcs(local_log_path, dst_uri)
                except Exception as upload_exc:
                    orig_stderr.write(f"[WARN] Failed uploading worker.log to {dst_uri}: {upload_exc}\n")
                    orig_stderr.flush()
        elif attempt_log_uri:
            # In dry-run/unit-test mode, still exercise attempt-scoped worker.log upload when mocked
            try:
                _upload_worker_log_gcs(local_log_path, attempt_log_uri)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
