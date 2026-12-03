#!/usr/bin/env python3
"""Persistent single-session Colab queue driver for Capri Autoresearch (v2).

Runs inside a single Colab GPU session launched by ``scripts/run_stage_C.sh``
(via ``ar/run_autoresearch.sh``):
1. Activates GCP SA key (``/content/sa-key.json``, cleaned up in ``finally``),
   extracts ``/content/capri_repo_C.tar.gz``, installs pinned ML stack, runs
   fail-closed ``stage_c_driver.run_cuda_preflight(require_4bit=True)``.
2. Downloads Stage B ``train.jsonl`` + ``val.jsonl`` ONCE, verifies SHA-256 against
   ``ar/splits_manifest.json`` and Stage B manifest, and caches base Gemma 4 E4B
   weights on local SSD ONCE.
3. Polls ``gs://.../capri-gemma4-e4b/autoresearch/queue/*.yaml`` in lexicographical
   order, running each unprocessed recipe in a clean isolated subprocess
   (``python -m ar.run_trial``) so zero weights/RNG/VRAM leak across trials.
4. Uploads per-trial artifacts to ``.../autoresearch/results/<recipe_id>/`` and
   appends every trial to ``.../autoresearch/ledger.jsonl`` immediately after each run.
5. Exits cleanly (``DONE``, ``rc=0``) when ANY of these 3 conditions fires:
   - Queue remains empty for ``> idle_timeout_sec`` (default ``1200 s`` = 20 min);
   - Estimated session CU reaches ``budget_limit_cu - reserve_cu``;
   - External stop file exists (``--stop-file``, uploaded by ``run_stage_C.sh``
     dynamic-rate CU watchdog or manually by Claude/owner).

Supports ``--dry-run`` on CPU for offline queue/ledger/stop-condition testing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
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
DEFAULT_TRAIN_BUDGET_SEC = 900.0
DEFAULT_IDLE_TIMEOUT_SEC = 1200.0  # 20 minutes
DEFAULT_POLL_INTERVAL_SEC = 30.0
DEFAULT_BUDGET_LIMIT_CU = 20.0
DEFAULT_TRIAL_RESERVE_CU = 1.3  # ~28 min on L4 (covers 1 full trial before hitting CU ceiling)
MAX_CONSECUTIVE_CRASHES = 3

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def estimate_cu_rate_for_gpu(gpu_name: str) -> float:
    up = (gpu_name or "").upper()
    if "H100" in up:
        return 13.0
    if "A100" in up:
        return 6.0
    if "L4" in up:
        return 2.8
    return 2.8


def _log(msg: str, log_fh: Any | None = None) -> None:
    line = f"[AR_DRIVER {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    print(line, flush=True)
    if log_fh is not None:
        log_fh.write(line + "\n")
        log_fh.flush()


def _gcloud_cp(src: str, dst: str) -> int:
    res = subprocess.run(
        ["gcloud", "storage", "cp", src, dst],
        capture_output=True,
        text=True,
    )
    return int(res.returncode)


def _gcloud_cat(uri: str) -> str | None:
    res = subprocess.run(
        ["gcloud", "storage", "cat", uri],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return None
    return res.stdout


def list_gcs_queue_yaml_uris(queue_gcs_prefix: str) -> list[str]:
    """List sorted ``*.yaml`` / ``*.yml`` URIs under ``queue_gcs_prefix``."""
    prefix = queue_gcs_prefix.rstrip("/") + "/"
    res = subprocess.run(
        ["gcloud", "storage", "ls", prefix],
        capture_output=True,
        text=True,
    )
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
    """Fetch existing ``ledger.jsonl`` from GCS if present and parse valid JSON lines."""
    raw = _gcloud_cat(ledger_gcs_uri)
    entries: list[dict[str, Any]] = []
    if raw is not None and raw.strip():
        local_ledger.parent.mkdir(parents=True, exist_ok=True)
        local_ledger.write_text(raw, encoding="utf-8")
        for line in raw.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                entries.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return entries


def append_and_sync_ledger(
    entry: dict[str, Any],
    local_ledger: Path,
    ledger_gcs_uri: str,
) -> None:
    local_ledger.parent.mkdir(parents=True, exist_ok=True)
    with local_ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    rc = _gcloud_cp(str(local_ledger), ledger_gcs_uri)
    if rc != 0:
        raise RuntimeError(f"Failed to upload ledger to {ledger_gcs_uri} (rc={rc})")


def publish_driver_status(
    payload: dict[str, Any],
    *,
    local_status_path: Path,
    status_gcs_uris: Sequence[str],
) -> None:
    local_status_path.parent.mkdir(parents=True, exist_ok=True)
    local_status_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for uri in status_gcs_uris:
        if uri:
            _gcloud_cp(str(local_status_path), uri)


def _compute_best_from_ledger(entries: Sequence[dict[str, Any]]) -> tuple[float | None, str | None]:
    best_score: float | None = None
    best_id: str | None = None
    for e in entries:
        if e.get("status") != "OK":
            continue
        sc = e.get("score")
        if isinstance(sc, (int, float)) and not isinstance(sc, bool):
            if best_score is None or float(sc) > best_score:
                best_score = float(sc)
                best_id = str(e.get("recipe_id") or "")
    return best_score, best_id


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
) -> tuple[Path, Path, str]:
    """Colab-only setup: activate SA, extract repo, install pinned stack, preflight CUDA,
    download & SHA-256 verify Stage B data, and pre-cache base Gemma 4 E4B weights.
    """
    if sa_key.is_file():
        os.chmod(sa_key, 0o600)
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(sa_key)
        rc = subprocess.run(
            ["gcloud", "auth", "activate-service-account", f"--key-file={sa_key}"],
            check=False,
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
    rc = subprocess.run(pip_cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"Pinned pip install failed (rc={rc})")

    # Fail-closed CUDA + BF16 + SDPA + NF4 bitsandbytes preflight
    preflight = stage_c_driver.run_cuda_preflight(require_4bit=True)
    gpu_name = str(preflight.get("gpu_name") or "L4")
    _log(f"CUDA preflight PASSED: gpu={gpu_name} vram_gib={preflight.get('vram_gib')}", log_fh)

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

    # Pre-cache base model weights once on local SSD so each isolated trial loads fast
    _log(f"Pre-caching HF weights for {base_model}...", log_fh)
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=base_model, ignore_patterns=["*.msgpack", "*.h5", "*.ot"])
    _log(f"Base model cached locally: {base_model}", log_fh)
    return train_local, val_local, gpu_name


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
    train_budget_sec: float,
    idle_timeout_sec: float,
    poll_interval_sec: float,
    budget_limit_cu: float,
    trial_reserve_cu: float,
    gpu_name: str,
    dry_run: bool = False,
    dry_run_pred_mode: str = "reference",
    max_trials: int = 0,
    log_fh: Any | None = None,
) -> dict[str, Any]:
    """Run the persistent queue polling loop until stop-file, CU limit, or idle timeout."""
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    src_dir = repo_dir / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from ar.recipe_schema import RecipeValidationError, load_and_validate_recipe
    from ar.splits import materialize_and_verify_splits

    ar_gcs = f"{gcs_root.rstrip('/')}/autoresearch"
    queue_gcs = f"{ar_gcs}/queue"
    results_gcs = f"{ar_gcs}/results"
    ledger_gcs = f"{ar_gcs}/ledger.jsonl"

    work_dir.mkdir(parents=True, exist_ok=True)
    local_ledger = work_dir / "ledger.jsonl"
    local_status = work_dir / "driver_status.json"

    # Pre-verify splits once before entering loop (fail-closed)
    split_check = materialize_and_verify_splits(
        train_jsonl, val_jsonl, work_dir / "_verified_splits", manifest_path=splits_manifest
    )
    _log(
        f"Verified splits manifest: train_subset={split_check['counts']['train_subset']} "
        f"dev_subset={split_check['counts']['dev_subset']}",
        log_fh,
    )

    entries = load_existing_ledger(ledger_gcs, local_ledger)
    completed_queue_files: set[str] = {
        str(e["queue_file"]) for e in entries if isinstance(e.get("queue_file"), str)
    }
    completed_recipe_ids: set[str] = {
        str(e["recipe_id"])
        for e in entries
        if isinstance(e.get("recipe_id"), str) and e.get("status") == "OK"
    }
    best_score, best_recipe_id = _compute_best_from_ledger(entries)
    cu_rate = estimate_cu_rate_for_gpu(gpu_name)
    t_session_start = time.monotonic()

    trials_completed = 0
    trials_failed = 0
    trials_invalid = 0
    consecutive_crashes = 0
    empty_since: float | None = None
    stop_reason = "completed"
    final_status = "DONE"
    final_rc = 0

    publish_driver_status(
        {
            "status": "RUNNING",
            "exit_code": 0,
            "gpu": gpu_name,
            "trials_completed": trials_completed,
            "best_recipe_id": best_recipe_id,
            "best_score": best_score,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        local_status_path=local_status,
        status_gcs_uris=status_gcs_uris,
    )

    while True:
        elapsed_sec = time.monotonic() - t_session_start
        est_cu_spent = (elapsed_sec / 3600.0) * cu_rate

        # 1. Stop file check
        if stop_file.exists():
            stop_reason = "stop_file"
            _log(f"Stop file detected at {stop_file}; exiting cleanly.", log_fh)
            break

        # 2. Internal CU ceiling check (defense-in-depth behind run_stage_C.sh watchdog)
        if est_cu_spent >= max(0.0, budget_limit_cu - trial_reserve_cu):
            stop_reason = "cu_budget_limit"
            _log(
                f"Estimated session CU ({est_cu_spent:.2f}) reached ceiling "
                f"({budget_limit_cu:.2f} - {trial_reserve_cu:.2f}); exiting cleanly.",
                log_fh,
            )
            break

        # 3. Optional trial cap (useful for bounded tests)
        if max_trials > 0 and (trials_completed + trials_failed + trials_invalid) >= max_trials:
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
                    f"Queue empty ({len(completed_queue_files)} processed); "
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
            sleep_for = min(poll_interval_sec, max(0.1, idle_timeout_sec - idle_elapsed))
            time.sleep(sleep_for)
            continue

        empty_since = None
        next_uri = pending_uris[0]
        queue_file = next_uri.rsplit("/", 1)[-1]
        safe_stem = _SAFE_STEM_RE.sub("_", Path(queue_file).stem) or "recipe"
        q_local_dir = work_dir / "queue"
        q_local_dir.mkdir(parents=True, exist_ok=True)
        local_recipe = q_local_dir / queue_file

        _log(f"Pulling queued recipe: {next_uri}", log_fh)
        if _gcloud_cp(next_uri, str(local_recipe)) != 0:
            _log(f"WARN: Failed to download {next_uri}; will retry next poll.", log_fh)
            time.sleep(min(poll_interval_sec, 5.0))
            continue

        # Strictly validate recipe BEFORE launching trial
        try:
            recipe = load_and_validate_recipe(local_recipe)
        except (RecipeValidationError, FileNotFoundError) as exc:
            trials_invalid += 1
            completed_queue_files.add(queue_file)
            err_msg = str(exc)
            _log(f"REJECTED invalid recipe {queue_file}: {err_msg}", log_fh)
            rej_dir = work_dir / "results" / safe_stem
            rej_dir.mkdir(parents=True, exist_ok=True)
            rej_json = rej_dir / "trial_result.json"
            rej_payload = {
                "schema_version": 1,
                "status": "INVALID_RECIPE",
                "queue_file": queue_file,
                "error": err_msg,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            rej_json.write_text(json.dumps(rej_payload, indent=2) + "\n", encoding="utf-8")
            _gcloud_cp(str(rej_json), f"{results_gcs}/{safe_stem}/trial_result.json")
            _gcloud_cp(str(local_recipe), f"{results_gcs}/{safe_stem}/recipe.yaml")
            append_and_sync_ledger(
                {
                    "trial_index": len(entries) + 1,
                    "queue_file": queue_file,
                    "recipe_id": safe_stem,
                    "recipe_hash": None,
                    "status": "INVALID_RECIPE",
                    "decision": "invalid_recipe",
                    "score": None,
                    "best_score_so_far": best_score,
                    "reason": err_msg,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                local_ledger,
                ledger_gcs,
            )
            entries.append({"status": "INVALID_RECIPE", "queue_file": queue_file})
            continue

        # Reject duplicate recipe_id across distinct queue files so existing results are never clobbered
        if recipe.recipe_id in completed_recipe_ids:
            trials_invalid += 1
            completed_queue_files.add(queue_file)
            err_msg = f"duplicate_recipe_id: {recipe.recipe_id!r} already completed in ledger"
            _log(f"REJECTED duplicate recipe_id {queue_file}: {err_msg}", log_fh)
            append_and_sync_ledger(
                {
                    "trial_index": len(entries) + 1,
                    "queue_file": queue_file,
                    "recipe_id": recipe.recipe_id,
                    "recipe_hash": recipe.recipe_hash,
                    "status": "INVALID_RECIPE",
                    "decision": "invalid_recipe",
                    "score": None,
                    "best_score_so_far": best_score,
                    "reason": err_msg,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                local_ledger,
                ledger_gcs,
            )
            entries.append({"status": "INVALID_RECIPE", "queue_file": queue_file, "recipe_id": recipe.recipe_id})
            continue

        trial_out_dir = work_dir / "results" / recipe.recipe_id
        if trial_out_dir.exists():
            shutil.rmtree(trial_out_dir)
        trial_out_dir.mkdir(parents=True, exist_ok=True)
        trial_log_path = trial_out_dir / "trial.log"

        # Note: Do NOT pass --stop-file into run_trial so an in-flight trial always receives
        # its exact full wall-clock budget inside run_stage_C.sh's 26-min wrapup reserve;
        # stop_file is checked cleanly BETWEEN trials in this driver loop.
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
            "--splits-manifest",
            str(splits_manifest),
            "--base-model",
            base_model,
            "--train-budget-sec",
            str(train_budget_sec),
        ]
        if dry_run:
            cmd.extend(["--dry-run", "--dry-run-pred-mode", dry_run_pred_mode])

        env = os.environ.copy()
        py_parts = [str(repo_dir)]
        if (repo_dir / "src").is_dir():
            py_parts.append(str(repo_dir / "src"))
        if env.get("PYTHONPATH"):
            py_parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_parts)

        _log(
            f"Starting isolated trial recipe_id={recipe.recipe_id} hash={recipe.recipe_hash[:12]} "
            f"budget={train_budget_sec:.0f}s dry_run={dry_run}",
            log_fh,
        )
        t_trial_0 = time.monotonic()
        with trial_log_path.open("w", encoding="utf-8") as tfh:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_dir),
                env=env,
                stdout=tfh,
                stderr=subprocess.STDOUT,
                check=False,
            )
        trial_wall = time.monotonic() - t_trial_0
        trial_est_cu = (trial_wall / 3600.0) * cu_rate
        result_json_path = trial_out_dir / "trial_result.json"

        completed_queue_files.add(queue_file)
        if proc.returncode == 0 and result_json_path.is_file():
            consecutive_crashes = 0
            trials_completed += 1
            res = json.loads(result_json_path.read_text(encoding="utf-8"))
            metrics = res["metrics"]
            tr_info = res["training"]
            score_val = float(metrics["score"])

            if tr_info.get("aborted_early"):
                decision = "aborted_incomplete"
                reason = "aborted_before_full_wall_clock_budget"
            elif best_score is None:
                decision = "baseline"
                reason = "first_valid_trial_baseline"
                best_score = score_val
                best_recipe_id = recipe.recipe_id
            elif score_val > best_score:
                delta = score_val - best_score
                decision = "keep"
                reason = f"improved_score_by_+{delta:.6f}"
                best_score = score_val
                best_recipe_id = recipe.recipe_id
            else:
                delta = score_val - best_score
                decision = "discard"
                reason = f"no_improvement_delta_{delta:+.6f}"
            completed_recipe_ids.add(recipe.recipe_id)

            # Upload all trial artifacts to GCS results/<recipe_id>/
            dest_prefix = f"{results_gcs}/{recipe.recipe_id}"
            for local_f, remote_name in (
                (result_json_path, "trial_result.json"),
                (trial_out_dir / "dev_predictions.json", "dev_predictions.json"),
                (local_recipe, "recipe.yaml"),
                (trial_log_path, "trial.log"),
            ):
                if local_f.is_file():
                    _gcloud_cp(str(local_f), f"{dest_prefix}/{remote_name}")

            ledger_entry = {
                "trial_index": len(entries) + 1,
                "queue_file": queue_file,
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "git_commit": res.get("git_commit"),
                "status": "OK",
                "decision": decision,
                "reason": reason,
                "score": score_val,
                "eval_loss": metrics["eval_loss"],
                "eval_loss_norm": metrics["eval_loss_norm"],
                "behavior_score": metrics["behavior_score"],
                "tool_call_rate": metrics["tool_call_rate"],
                "reply_language_rate": metrics["reply_language_rate"],
                "consent_off_rate": metrics["consent_off_rate"],
                "guest_isolation_rate": metrics["guest_isolation_rate"],
                "channel_leak_rate": metrics["channel_leak_rate"],
                "steps": tr_info["steps"],
                "scheduler_horizon_matched": tr_info["scheduler_horizon_matched"],
                "sec_per_step": tr_info["sec_per_step"],
                "peak_vram_mib": tr_info["peak_vram_mib"],
                "duration_sec": round(trial_wall, 2),
                "est_cu": round(trial_est_cu, 4),
                "best_score_so_far": best_score,
                "best_recipe_id": best_recipe_id,
                "result_gcs_uri": f"{dest_prefix}/trial_result.json",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            append_and_sync_ledger(ledger_entry, local_ledger, ledger_gcs)
            entries.append(ledger_entry)
            _log(
                f"COMPLETED recipe_id={recipe.recipe_id} score={score_val:.6f} "
                f"eval_loss={metrics['eval_loss']:.4f} beh={metrics['behavior_score']:.4f} "
                f"decision={decision} best={best_score:.6f} ({best_recipe_id})",
                log_fh,
            )
        else:
            trials_failed += 1
            consecutive_crashes += 1
            dest_prefix = f"{results_gcs}/{recipe.recipe_id}"
            if trial_log_path.is_file():
                _gcloud_cp(str(trial_log_path), f"{dest_prefix}/trial.log")
            _gcloud_cp(str(local_recipe), f"{dest_prefix}/recipe.yaml")
            err_reason = f"trial_subprocess_failed_rc_{proc.returncode}"
            ledger_entry = {
                "trial_index": len(entries) + 1,
                "queue_file": queue_file,
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "status": "FAILED",
                "decision": "failed",
                "reason": err_reason,
                "score": None,
                "duration_sec": round(trial_wall, 2),
                "est_cu": round(trial_est_cu, 4),
                "best_score_so_far": best_score,
                "best_recipe_id": best_recipe_id,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            append_and_sync_ledger(ledger_entry, local_ledger, ledger_gcs)
            entries.append(ledger_entry)
            _log(
                f"FAILED recipe_id={recipe.recipe_id} rc={proc.returncode} "
                f"(consecutive_crashes={consecutive_crashes}/{MAX_CONSECUTIVE_CRASHES})",
                log_fh,
            )
            if consecutive_crashes >= MAX_CONSECUTIVE_CRASHES:
                final_status = "FAILED"
                final_rc = 1
                stop_reason = "max_consecutive_trial_crashes"
                break

    total_elapsed = time.monotonic() - t_session_start
    summary = {
        "status": final_status,
        "exit_code": final_rc,
        "stop_reason": stop_reason,
        "gpu": gpu_name,
        "trials_completed": trials_completed,
        "trials_failed": trials_failed,
        "trials_invalid": trials_invalid,
        "best_recipe_id": best_recipe_id,
        "best_score": best_score,
        "session_duration_sec": round(total_elapsed, 2),
        "est_cu_spent": round((total_elapsed / 3600.0) * cu_rate, 3),
        "ledger_gcs_uri": ledger_gcs,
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
    parser = argparse.ArgumentParser(description="Persistent Colab queue driver for Capri Autoresearch (v2).")
    parser.add_argument("--gcs-root", default=DEFAULT_GCS_ROOT)
    parser.add_argument("--status-gcs-uri", default="")
    parser.add_argument("--stage-b-manifest", type=Path, default=Path("/content/stage_B_manifest.json"))
    parser.add_argument("--repo-dir", type=Path, default=_COLAB_REPO_DIR)
    parser.add_argument("--repo-tar", type=Path, default=DEFAULT_REPO_TAR)
    parser.add_argument("--sa-key", type=Path, default=DEFAULT_SA_KEY)
    parser.add_argument("--work-dir", type=Path, default=Path("/content/ar_work"))
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--splits-manifest", type=Path, default=None)
    parser.add_argument("--base-model", default="google/gemma-4-E4B-it")
    parser.add_argument("--train-budget-sec", type=float, default=DEFAULT_TRAIN_BUDGET_SEC)
    parser.add_argument("--idle-timeout-sec", type=float, default=DEFAULT_IDLE_TIMEOUT_SEC)
    parser.add_argument("--poll-interval-sec", type=float, default=DEFAULT_POLL_INTERVAL_SEC)
    parser.add_argument("--budget-limit-cu", type=float, default=DEFAULT_BUDGET_LIMIT_CU)
    parser.add_argument("--trial-reserve-cu", type=float, default=DEFAULT_TRIAL_RESERVE_CU)
    parser.add_argument("--stop-file", type=Path, default=DEFAULT_STOP_FILE)
    parser.add_argument("--max-trials", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-pred-mode", choices=("reference", "empty"), default="reference")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    gcs_root = args.gcs_root.rstrip("/")
    canonical_status_uri = f"{gcs_root}/autoresearch/driver_status.json"
    status_uris = [canonical_status_uri]
    if args.status_gcs_uri and args.status_gcs_uri != canonical_status_uri:
        status_uris.append(args.status_gcs_uri)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.work_dir / "driver.log"
    exit_code = 1
    try:
        with log_path.open("a", encoding="utf-8") as log_fh:
            if args.dry_run:
                repo_dir = args.repo_dir if args.repo_dir.is_dir() else Path(__file__).resolve().parent.parent
                if args.train_jsonl is None or args.val_jsonl is None:
                    raise ValueError("--dry-run requires --train-jsonl and --val-jsonl")
                train_local = args.train_jsonl
                val_local = args.val_jsonl
                gpu_name = "CPU_DRY_RUN"
            else:
                repo_dir = args.repo_dir
                train_local, val_local, gpu_name = _bootstrap_colab_env(
                    repo_dir=repo_dir,
                    repo_tar=args.repo_tar,
                    sa_key=args.sa_key,
                    stage_b_manifest=args.stage_b_manifest,
                    gcs_root=gcs_root,
                    data_dir=args.work_dir / "stage_b_data",
                    base_model=args.base_model,
                    log_fh=log_fh,
                )

            splits_manifest = args.splits_manifest or (repo_dir / "ar" / "splits_manifest.json")
            summary = run_queue_loop(
                gcs_root=gcs_root,
                repo_dir=repo_dir,
                train_jsonl=train_local,
                val_jsonl=val_local,
                work_dir=args.work_dir,
                splits_manifest=splits_manifest,
                status_gcs_uris=status_uris,
                stop_file=args.stop_file,
                base_model=args.base_model,
                train_budget_sec=args.train_budget_sec,
                idle_timeout_sec=args.idle_timeout_sec,
                poll_interval_sec=args.poll_interval_sec,
                budget_limit_cu=args.budget_limit_cu,
                trial_reserve_cu=args.trial_reserve_cu,
                gpu_name=gpu_name,
                dry_run=args.dry_run,
                dry_run_pred_mode=args.dry_run_pred_mode,
                max_trials=args.max_trials,
                log_fh=log_fh,
            )
            exit_code = int(summary.get("exit_code", 1))
            _gcloud_cp(str(log_path), f"{gcs_root}/autoresearch/logs/driver.log")
    except Exception as exc:
        err_payload = {
            "status": "FAILED",
            "exit_code": 1,
            "error": str(exc),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        publish_driver_status(
            err_payload,
            local_status_path=args.work_dir / "driver_status.json",
            status_gcs_uris=status_uris,
        )
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        print("STAGE_C_STATUS=FAILED STAGE_C_EXIT_CODE=1", flush=True)
        exit_code = 1
    finally:
        if not args.dry_run and args.sa_key.is_file():
            try:
                args.sa_key.unlink()
            except OSError:
                pass
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
