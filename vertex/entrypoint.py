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
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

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
    _is_gcs_precondition_failed,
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
from train.train_sft_qlora import SAMPLER_STATE_FILENAME

DEFAULT_VERTEX_GPU_TYPE = "A100"
DEFAULT_AR_TRIAL_DEADLINE_SEC = 3600.0
MAX_LEDGER_CAS_RETRIES = 12
_CKPT_STEP_RE = re.compile(r"checkpoint-(\d+)/?$")


def _log(msg: str) -> None:
    print(f"[VERTEX_WORKER {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Fail-closed Spot SFT config validation
# ---------------------------------------------------------------------------


def validate_vertex_sft_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed gate ensuring an SFT JSON config is safe for Vertex Spot A100 preemption."""
    if not isinstance(cfg, dict):
        raise ValueError("Vertex SFT config must be a JSON object")

    if cfg.get("allow_resume") is not True:
        raise ValueError(
            "Vertex Spot SFT requires allow_resume=true with deterministic epoch sampler resume; "
            f"refusing config with allow_resume={cfg.get('allow_resume')!r} (e.g. sft_v2.json is Colab-only)."
        )

    save_steps = cfg.get("save_steps")
    if not isinstance(save_steps, int) or isinstance(save_steps, bool) or save_steps < 1 or save_steps > 25:
        raise ValueError(
            f"Vertex Spot SFT requires save_steps in [1, 25] for frequent GCS checkpoint sync, got {save_steps!r}"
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


# ---------------------------------------------------------------------------
# Optional cross-project SA key activation (ephemeral, never logged)
# ---------------------------------------------------------------------------


def _activate_optional_sa_key(sa_key_file: Path | None) -> Path | None:
    """Activate optional cross-project SA key file or CAPRI_SA_KEY_JSON env var cleanly."""
    temp_key: Path | None = None
    key_to_use = sa_key_file
    raw_json = os.environ.get("CAPRI_SA_KEY_JSON", "").strip()
    if key_to_use is None and raw_json:
        fd, tmp_name = tempfile.mkstemp(prefix="capri_sa_", suffix=".json")
        os.chmod(tmp_name, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw_json)
        temp_key = Path(tmp_name)
        key_to_use = temp_key
    if key_to_use is not None:
        if not key_to_use.is_file():
            raise FileNotFoundError(f"SA key file missing: {key_to_use}")
        os.chmod(key_to_use, 0o600)
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(key_to_use)
        res = _run_gcloud(
            ["auth", "activate-service-account", "--key-file", str(key_to_use)],
            timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
            retries=2,
        )
        if res.returncode != 0:
            raise RuntimeError("gcloud auth activate-service-account failed")
        _log("Activated cross-project GCP service account credentials.")
    return temp_key


def _publish_json_gcs(payload: dict[str, Any], gcs_uri: str, *, work_dir: Path, name: str) -> None:
    local_p = work_dir / name
    local_p.parent.mkdir(parents=True, exist_ok=True)
    local_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _gcloud_cp(str(local_p), gcs_uri, timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)


# ---------------------------------------------------------------------------
# CAS Ledger Append (safe for parallel Spot A100 workers!)
# ---------------------------------------------------------------------------


def append_ledger_entry_cas(
    entry: dict[str, Any],
    *,
    local_ledger: Path,
    ledger_gcs: str,
    round_id: str,
    gpu_type: str,
    max_retries: int = MAX_LEDGER_CAS_RETRIES,
) -> dict[str, Any]:
    """Append ``entry`` to GCS ``ledger.jsonl`` with optimistic CAS retries across parallel workers."""
    for attempt in range(1, max_retries + 1):
        gen = get_gcs_object_generation(ledger_gcs)
        existing = load_existing_ledger(ledger_gcs, local_ledger)
        assert_single_gpu_type_for_round(existing, round_id=round_id, current_gpu_type=gpu_type)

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
            if _is_gcs_precondition_failed(str(exc)) and attempt < max_retries:
                backoff = min(3.0, 0.2 * attempt)
                _log(
                    f"Ledger CAS 412 conflict on attempt {attempt}/{max_retries} (gen={gen}); "
                    f"re-reading ledger after {backoff:.2f}s..."
                )
                time.sleep(backoff)
                continue
            raise
    raise GCSRPCError(f"Failed to append ledger row to {ledger_gcs} after {max_retries} CAS attempts")


# ---------------------------------------------------------------------------
# Mode (a): Single Autoresearch Trial on Vertex Spot A100
# ---------------------------------------------------------------------------


def run_vertex_ar_trial(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    gcs_root = args.gcs_root.rstrip("/")
    data_gcs_root = (args.data_gcs_root or gcs_root).rstrip("/")
    ar_gcs = f"{gcs_root}/autoresearch"
    results_gcs = f"{ar_gcs}/results"
    ledger_gcs = f"{ar_gcs}/ledger.jsonl"
    private_gcs = (args.private_gcs_prefix or f"{gcs_root}/autoresearch_private").rstrip("/")
    private_attempts_gcs = f"{private_gcs}/attempts"

    if not args.skip_code_manifest:
        cm = verify_code_manifest(REPO_ROOT, manifest_path=REPO_ROOT / "ar" / "code_manifest.json")
        _log(f"Code manifest verified: commit={cm['git_commit'][:12]} files={cm['verified_files_count']}")

    # GPU verification (fail-closed on non-A100 in real GPU mode)
    expected_gpu = normalize_gpu_type(args.expected_gpu_type)
    if args.dry_run:
        gpu_name = f"NVIDIA {expected_gpu} (DRY_RUN)"
        gpu_type = expected_gpu
    else:
        preflight = stage_c_driver.run_cuda_preflight(require_4bit=True)
        gpu_name = str(preflight.get("gpu_name") or "")
        gpu_type = normalize_gpu_type(gpu_name)
        if expected_gpu and gpu_type != expected_gpu:
            raise RuntimeError(
                f"Vertex AR worker expected GPU={expected_gpu!r}, but preflight detected {gpu_name!r} ({gpu_type!r})"
            )
        _log(f"CUDA preflight PASSED: gpu={gpu_name} tier={gpu_type} vram_gib={preflight.get('vram_gib')}")

    # Check single GPU type per round BEFORE spending GPU time!
    local_ledger = work_dir / "ledger.jsonl"
    pre_entries = load_existing_ledger(ledger_gcs, local_ledger)
    assert_single_gpu_type_for_round(pre_entries, round_id=args.round_id, current_gpu_type=gpu_type)

    # Download & validate recipe YAML from GCS
    queue_file = args.recipe_gcs_uri.rstrip("/").rsplit("/", 1)[-1]
    local_recipe = work_dir / "recipe" / queue_file
    local_recipe.parent.mkdir(parents=True, exist_ok=True)
    _gcloud_cp(args.recipe_gcs_uri, str(local_recipe), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
    recipe = load_and_validate_recipe(local_recipe)
    recipe_base_hash = recipe.hyperparams_hash_ignoring_seed()

    trial_status_gcs = f"{ar_gcs}/vertex_trials/{args.round_id}/{recipe.recipe_id}/status.json"
    attempt_ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    attempt_id = f"{args.round_id}_{recipe.recipe_id}_{attempt_ts}_{os.getpid()}"

    # Download Stage B data and verify exact SHA-256 against Stage B manifest
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_local = data_dir / "train.jsonl"
    val_local = data_dir / "val.jsonl"
    for fname, dst in (("train.jsonl", train_local), ("val.jsonl", val_local)):
        uri = f"{data_gcs_root}/data/stage_B/final/{fname}"
        _gcloud_cp(uri, str(dst), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
    stage_c_driver.verify_stage_b_dataset_hashes(Path(args.stage_b_manifest), train_local, val_local)
    _log(f"Stage B SHA-256 verified for {recipe.recipe_id}.")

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

    # Install SIGTERM handler for Spot preemption (do NOT write OK status on preemption!)
    preempted_flag = {"hit": False}

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        preempted_flag["hit"] = True
        _log("SIGTERM received (likely Spot preemption); aborting trial cleanly for full restart.")

    prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    trial_out_dir = work_dir / "out" / attempt_id
    trial_private_dir = work_dir / "private" / attempt_id
    trial_out_dir.mkdir(parents=True, exist_ok=True)
    trial_private_dir.mkdir(parents=True, exist_ok=True)
    trial_log_path = trial_private_dir / "trial.log"

    # Build isolated ar.run_trial subprocess command preserving EXACT L4/A100 QLoRA metrics profile:
    # 4-bit NF4 + BF16 + SDPA + paged_adamw_8bit + bs=2, ga=8 (batch_eff=16) + fixed_steps + dev v2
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
        proc_rc, killed = _run_trial_subprocess_with_deadline(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            trial_log_path=trial_log_path,
            timeout_sec=float(args.trial_deadline_sec),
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
                "attempt_id": attempt_id,
                "gpu_type": gpu_type,
                "platform": "vertex",
                "vertex_region": args.vertex_region,
                "vertex_job_id": args.vertex_job_id,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            trial_status_gcs,
            work_dir=work_dir,
            name="trial_status.json",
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

    ledger_entry: dict[str, Any] = {
        "round_id": args.round_id,
        "attempt_id": attempt_id,
        "queue_file": queue_file,
        "recipe_id": recipe.recipe_id,
        "recipe_hash": recipe.recipe_hash,
        "recipe_base_hash": recipe_base_hash,
        "replica_of": recipe.replica_of,
        "train_seed": recipe.optimization.seed,
        "gpu_type": gpu_type,
        "gpu_name": gpu_name,
        "platform": "vertex",
        "vertex_region": args.vertex_region,
        "vertex_job_id": args.vertex_job_id,
        "git_commit": res.get("git_commit"),
        "hf_model_revision": tr_info.get("hf_model_revision"),
        "code_manifest_sha256": (res.get("code_manifest") or {}).get("code_manifest_sha256"),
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
    )
    _publish_json_gcs(
        {
            "status": final_status,
            "decision": decision,
            "round_id": args.round_id,
            "recipe_id": recipe.recipe_id,
            "attempt_id": attempt_id,
            "trial_index": written_row["trial_index"],
            "gpu_type": gpu_type,
            "platform": "vertex",
            "vertex_region": args.vertex_region,
            "vertex_job_id": args.vertex_job_id,
            "score": score_val,
            "result_gcs_uri": result_gcs_uri,
            "timestamp_utc": written_row["timestamp_utc"],
        },
        trial_status_gcs,
        work_dir=work_dir,
        name="trial_status.json",
    )
    _log(
        f"COMPLETED recipe={recipe.recipe_id} status={final_status} gpu_type={gpu_type} "
        f"platform=vertex score={score_val} wall={elapsed_wall:.1f}s"
    )
    return 0


# ---------------------------------------------------------------------------
# Mode (b): Stage C SFT + Export on Vertex Spot A100 (verified deterministic resume ONLY)
# ---------------------------------------------------------------------------


def _discover_latest_gcs_checkpoint(checkpoints_gcs_uri: str) -> str | None:
    """Return latest ``checkpoint-<N>`` GCS prefix under ``checkpoints_gcs_uri``, or None."""
    res = _run_gcloud(
        ["storage", "ls", f"{checkpoints_gcs_uri.rstrip('/')}/"],
        timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
        retries=2,
        allow_not_found=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return None
    best_step = -1
    best_uri: str | None = None
    for raw in res.stdout.splitlines():
        uri = raw.strip().rstrip("/")
        m = _CKPT_STEP_RE.search(uri)
        if m:
            step = int(m.group(1))
            if step > best_step:
                best_step = step
                best_uri = uri
    return best_uri


def run_vertex_sft(args: argparse.Namespace) -> int:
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
    if not args.dry_run:
        preflight = stage_c_driver.run_cuda_preflight(require_4bit=True)
        gpu_name = str(preflight.get("gpu_name") or "")
        gpu_type = normalize_gpu_type(gpu_name)
        if expected_gpu and gpu_type != expected_gpu:
            raise RuntimeError(f"Vertex SFT expected GPU={expected_gpu!r}, detected {gpu_name!r}")

    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_local = data_dir / "train.jsonl"
    val_local = data_dir / "val.jsonl"
    for fname, dst in (("train.jsonl", train_local), ("val.jsonl", val_local)):
        _gcloud_cp(f"{data_gcs_root}/{data_subdir}/{fname}", str(dst), timeout=DEFAULT_GCLOUD_CP_TIMEOUT_SEC)
    stage_c_driver.verify_stage_b_dataset_hashes(manifest_path, train_local, val_local)

    # Spot resume discovery: require ALL 7 checkpoint files + capri_sampler_state.json!
    resume_local_dir: Path | None = None
    latest_ckpt_uri = _discover_latest_gcs_checkpoint(f"{run_gcs_uri}/checkpoints")
    if latest_ckpt_uri:
        ckpt_name = latest_ckpt_uri.rsplit("/", 1)[-1]
        resume_local_dir = work_dir / "resume" / ckpt_name
        if resume_local_dir.exists():
            shutil.rmtree(resume_local_dir)
        resume_local_dir.mkdir(parents=True, exist_ok=True)
        _run_gcloud(
            ["storage", "cp", "-r", f"{latest_ckpt_uri}/*", str(resume_local_dir)],
            timeout=300.0,
            retries=2,
        )
        stage_c_driver.verify_local_resume_checkpoint(resume_local_dir)
        if not (resume_local_dir / SAMPLER_STATE_FILENAME).is_file():
            raise RuntimeError(
                f"GCS checkpoint {latest_ckpt_uri} is missing {SAMPLER_STATE_FILENAME}; "
                "refusing unsafe Spot resume without verified deterministic epoch sampler state!"
            )
        _log(f"Verified deterministic Spot resume checkpoint: {latest_ckpt_uri} -> {resume_local_dir}")

    out_dir = work_dir / "outputs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_cmd = [
        sys.executable,
        str(REPO_ROOT / "train" / "train_sft_qlora.py"),
        "--config",
        str(cfg_path),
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

    rc = subprocess.run(train_cmd, cwd=str(REPO_ROOT), check=False).returncode
    if rc != 0:
        raise RuntimeError(f"train_sft_qlora.py exited with rc={rc}")
    if args.dry_run:
        return 0

    manifest_out = out_dir / "training_manifest.json"
    if not manifest_out.is_file():
        raise RuntimeError(f"Missing training_manifest.json after SFT: {manifest_out}")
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

    adapter_dir = Path(tr_manifest["best_model_checkpoint"])
    export_dir = work_dir / f"export_{run_name}"
    export_cmd = [
        sys.executable,
        str(REPO_ROOT / "train" / "export_gguf.py"),
        "--base-model",
        str(tr_manifest["base_model"]),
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
    if subprocess.run(export_cmd, cwd=str(REPO_ROOT), check=False).returncode != 0:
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capri Vertex AI Custom Job worker entrypoint.")
    p.add_argument("--mode", required=True, choices=("ar-trial", "sft"))
    p.add_argument("--gcs-root", required=True, help="GCS root prefix for artifacts/ledger/runs.")
    p.add_argument("--data-gcs-root", default="", help="Optional separate GCS root for Stage B train/val data.")
    p.add_argument("--private-gcs-prefix", default="", help="Optional private GCS prefix for dev predictions/logs.")
    p.add_argument("--work-dir", default="/tmp/capri_vertex_work")
    p.add_argument("--sa-key-file", type=Path, default=None, help="Optional cross-project SA key JSON path.")
    p.add_argument("--expected-gpu-type", default=DEFAULT_VERTEX_GPU_TYPE)
    p.add_argument("--vertex-region", default=os.environ.get("CLOUD_ML_REGION", "unknown"))
    p.add_argument("--vertex-job-id", default=os.environ.get("CLOUD_ML_JOB_ID", "unknown"))
    p.add_argument("--base-model", default=PINNED_HF_MODEL_ID)
    p.add_argument("--hf-revision", default=PINNED_HF_MODEL_REVISION)
    p.add_argument("--stage-b-manifest", default=str(REPO_ROOT / "manifests" / "stage_B_manifest.json"))
    p.add_argument("--skip-code-manifest", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    # AR trial args
    p.add_argument("--round-id", default="round2")
    p.add_argument("--recipe-gcs-uri", default="")
    p.add_argument("--splits-manifest", default=str(DEFAULT_SPLITS_MANIFEST_V2))
    p.add_argument("--fixed-steps", type=int, default=DEFAULT_FIXED_STEPS)
    p.add_argument("--trial-deadline-sec", type=float, default=DEFAULT_AR_TRIAL_DEADLINE_SEC)
    p.add_argument("--baseline-recipe-id", default="")
    p.add_argument("--baseline-replica-recipe-id", default="")
    p.add_argument("--noise-replica-pairs", default="")
    # SFT args
    p.add_argument("--config", default="")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    temp_key: Path | None = None
    try:
        temp_key = _activate_optional_sa_key(args.sa_key_file)
        if args.mode == "ar-trial":
            if not args.recipe_gcs_uri:
                raise ValueError("--recipe-gcs-uri is required for --mode ar-trial")
            return run_vertex_ar_trial(args)
        if not args.config:
            raise ValueError("--config is required for --mode sft")
        return run_vertex_sft(args)
    finally:
        if temp_key is not None:
            try:
                temp_key.unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
