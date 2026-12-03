#!/usr/bin/env python3
"""Colab Stage C driver: Stage B SHA-256 verification + pinned ML stack + SFT v1 + Plan B GCS
adapter upload + confirmed best-checkpoint gate + GGUF Q4_K_M export + GCS status file.

Prepared offline during Stage B — DO NOT execute until GATE B PASS.
Reads GCS prefix from ``CAPRI_GCS_ROOT`` (or ``--gcs-root``) and expects ``/content/sa-key.json``
plus ``/content/capri_repo_C.tar.gz`` uploaded by ``scripts/run_stage_C.sh``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Sequence

LOG_PATH = Path("/content/stage_C.log")
STATUS_PATH = Path("/content/stage_c_status.json")
SA_KEY = Path("/content/sa-key.json")
REPO_TAR = Path("/content/capri_repo_C.tar.gz")
REPO_DIR = Path("/content/capri-gemma4-e4b")
DEFAULT_GCS_ROOT = os.environ.get(
    "CAPRI_GCS_ROOT", "gs://your-gcs-bucket/capri-gemma4-e4b"
).rstrip("/")

# Exact tested pins matching the local capri-gemma4-e4b .venv verified by pytest.
PINNED_TORCH_VERSION = "2.14.1"
PINNED_COLAB_PACKAGES: tuple[str, ...] = (
    "transformers==5.19.0",
    "huggingface-hub==2.5.0",
    "peft==0.22.0",
    "trl==1.19.0",
    "accelerate==1.16.0",
    "datasets==5.2.0",
    "tokenizers==0.23.3",
    "safetensors==0.8.0",
    "sentencepiece==0.2.3",
    "bitsandbytes==0.50.2",
    "pyyaml==6.0.4",
    "packaging==26.4",
)


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_pip_install_cmd(
    python_exe: str,
    *,
    include_torch: bool = False,
) -> list[str]:
    """Return deterministic pinned pip install command (NO unpinned --upgrade!)."""
    pkgs = list(PINNED_COLAB_PACKAGES)
    if include_torch:
        pkgs.insert(0, f"torch=={PINNED_TORCH_VERSION}")
    return [python_exe, "-m", "pip", "install", "-q", *pkgs]


def verify_stage_b_dataset_hashes(
    manifest_path: Path,
    train_path: Path,
    val_path: Path,
) -> dict[str, Any]:
    """Fail-closed check binding Stage C train/val inputs to a passed Stage B finalization manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stage B finalization manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    thresholds = manifest.get("thresholds")
    if not isinstance(thresholds, dict) or thresholds.get("passed") is not True:
        raise ValueError(
            "Stage B finalization manifest does not have thresholds.passed=True; refusing Stage C start."
        )
    files = manifest.get("files") or {}
    verified: dict[str, str] = {}
    for fname, local_p in (("train.jsonl", train_path), ("val.jsonl", val_path)):
        entry = files.get(fname)
        exp_sha = str(entry.get("sha256") or "") if isinstance(entry, dict) else ""
        if len(exp_sha) != 64:
            raise ValueError(f"Stage B manifest missing valid 64-hex sha256 for {fname}")
        if not local_p.is_file():
            raise FileNotFoundError(f"Dataset file missing for hash verification: {local_p}")
        got_sha = compute_sha256(local_p)
        if got_sha != exp_sha:
            raise ValueError(
                f"Stage B SHA-256 mismatch for {fname}: manifest={exp_sha}, actual={got_sha}"
            )
        verified[fname] = got_sha
    return {"manifest": str(manifest_path), "verified_sha256": verified}


def verify_best_checkpoint_for_export(
    manifest: dict[str, Any],
    *,
    require_path_exists: bool = True,
) -> None:
    """Fail-closed check ensuring a confirmed best checkpoint + finite eval_loss before GGUF export."""
    errors: list[str] = []
    if not manifest.get("lm_only_lora_verified"):
        errors.append("missing_lm_only_lora_verified")
    best_ckpt = manifest.get("best_model_checkpoint")
    if not isinstance(best_ckpt, str) or not best_ckpt.strip():
        errors.append("missing_best_model_checkpoint")
    elif require_path_exists and not Path(best_ckpt).exists():
        errors.append(f"best_model_checkpoint_path_missing:{best_ckpt}")
    best_eval = manifest.get("best_eval_loss")
    if best_eval is None or isinstance(best_eval, bool):
        errors.append("missing_best_eval_loss")
    else:
        try:
            if not math.isfinite(float(best_eval)):
                errors.append("non_finite_best_eval_loss")
        except (TypeError, ValueError):
            errors.append("invalid_best_eval_loss")
    if errors:
        raise RuntimeError(
            "Refusing to run GGUF export without a confirmed best checkpoint: "
            + ", ".join(errors)
        )


def verify_export_bundle_checksums(bundle_dir: Path) -> dict[str, Any]:
    """Verify SHA256SUMS + presence and SHA-256 integrity of every exported artifact incl. GGUF."""
    sums_path = bundle_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing SHA256SUMS in export bundle: {sums_path}")
    entries: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line: {line!r}")
        digest, rel_path = parts[0].strip(), parts[1].strip()
        if len(digest) != 64:
            raise ValueError(f"Invalid SHA-256 digest in SHA256SUMS for {rel_path}: {digest!r}")
        target = bundle_dir / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"Missing exported file listed in SHA256SUMS: {target}")
        got = compute_sha256(target)
        if got != digest:
            raise ValueError(f"Export SHA-256 mismatch for {rel_path}: expected={digest}, got={got}")
        entries[rel_path] = got
    gguf_files = [k for k in entries if k.endswith(".gguf")]
    if not gguf_files:
        raise ValueError("Export SHA256SUMS contains no .gguf file")
    return {"gguf_files": gguf_files, "verified_files": entries}


def write_stage_c_status(
    status_path: Path,
    *,
    status: str,
    exit_code: int,
    gcs_status_uri: str | None = None,
    details: dict[str, Any] | None = None,
    log_fh: Any = None,
) -> dict[str, Any]:
    """Persist machine-readable Stage C status JSON locally + GCS and print a parseable log marker."""
    payload: dict[str, Any] = {
        "status": str(status),
        "exit_code": int(exit_code),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(details or {}),
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    marker = f"STAGE_C_STATUS={payload['status']} STAGE_C_EXIT_CODE={payload['exit_code']}\n"
    sys.stdout.write(marker)
    sys.stdout.flush()
    if log_fh is not None:
        log_fh.write(marker)
        log_fh.flush()
    if gcs_status_uri:
        subprocess.run(["gcloud", "storage", "cp", str(status_path), gcs_status_uri], check=False)
    return payload


def parse_stage_c_status_from_log(log_text: str) -> tuple[str | None, int | None]:
    """Extract the LAST ``STAGE_C_STATUS=<S> STAGE_C_EXIT_CODE=<RC>`` marker from a launcher log."""
    last_status: str | None = None
    last_rc: int | None = None
    for line in log_text.splitlines():
        if "STAGE_C_STATUS=" in line and "STAGE_C_EXIT_CODE=" in line:
            parts = line.strip().split()
            st = None
            rc = None
            for tok in parts:
                if tok.startswith("STAGE_C_STATUS="):
                    st = tok.split("=", 1)[1].strip()
                elif tok.startswith("STAGE_C_EXIT_CODE="):
                    try:
                        rc = int(tok.split("=", 1)[1].strip())
                    except ValueError:
                        rc = None
            if st is not None and rc is not None:
                last_status, last_rc = st, rc
    return last_status, last_rc


def _stream_cmd(
    cmd: list[str],
    label: str,
    log_fh: Any,
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> int:
    def _log(msg: str) -> None:
        line = msg if msg.endswith("\n") else msg + "\n"
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fh.write(line)
        log_fh.flush()

    _log(f"\n===== [{label}] START: {' '.join(cmd)} =====")
    t0 = time.monotonic()
    run_env = (env or os.environ).copy()
    run_env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=run_env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        _log(line)
    rc = proc.wait()
    _log(f"===== [{label}] END rc={rc} elapsed={time.monotonic() - t0:.1f}s =====\n")
    return rc


def _start_log_sync(stop_evt: threading.Event, gcs_log_uri: str, interval_s: int = 120) -> threading.Thread:
    def _worker() -> None:
        while not stop_evt.wait(interval_s):
            if LOG_PATH.exists() and LOG_PATH.stat().st_size > 0:
                subprocess.run(
                    ["gcloud", "storage", "cp", str(LOG_PATH), gcs_log_uri],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t


def _ensure_adapter_uploaded_to_gcs(adapter_dir: Path, gcs_adapter_uri: str, log_fh: Any) -> None:
    """Plan B safety guarantee: upload final_adapter to GCS and verify key files BEFORE export."""
    base = gcs_adapter_uri.rstrip("/")
    for entry in sorted(adapter_dir.rglob("*")):
        if entry.is_file():
            rel = entry.relative_to(adapter_dir).as_posix()
            rc = _stream_cmd(
                ["gcloud", "storage", "cp", str(entry), f"{base}/{rel}"],
                f"PLAN_B_UPLOAD:{rel}",
                log_fh,
            )
            if rc != 0:
                raise RuntimeError(f"Failed to upload Plan B adapter file {rel} to {base}/{rel}")
    for required in ("adapter_model.safetensors", "adapter_config.json", "training_manifest.json"):
        rc_ls = _stream_cmd(
            ["gcloud", "storage", "ls", f"{base}/{required}"],
            f"PLAN_B_VERIFY:{required}",
            log_fh,
        )
        if rc_ls != 0:
            raise RuntimeError(f"Plan B GCS verification failed for {base}/{required}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab Stage C SFT v1 + GGUF export driver.")
    p.add_argument("--gcs-root", default=DEFAULT_GCS_ROOT)
    p.add_argument("--run-name", default="capri-sft-v1")
    p.add_argument("--config", default="configs/sft_v1.json")
    p.add_argument("--stage-b-manifest", default="/content/stage_B_manifest.json")
    p.add_argument("--train-uri", default=None)
    p.add_argument("--val-uri", default=None)
    p.add_argument("--export-quant", default="Q4_K_M")
    p.add_argument("--budget-limit-cu", type=float, default=24.0)
    p.add_argument("--export-reserve-cu", type=float, default=2.5)
    p.add_argument("--probe-steps", type=int, default=5)
    p.add_argument("--has-cheaper-fallback", action="store_true")
    p.add_argument("--stop-file", default="/content/STAGE_C_STOP_FOR_EXPORT")
    p.add_argument("--status-gcs-uri", default=None)
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    gcs_root = args.gcs_root.rstrip("/")
    train_uri = args.train_uri or f"{gcs_root}/data/stage_B/final/train.jsonl"
    val_uri = args.val_uri or f"{gcs_root}/data/stage_B/final/val.jsonl"
    sft_gcs_uri = f"{gcs_root}/runs/{args.run_name}"
    export_gcs_uri = f"{gcs_root}/exports/{args.run_name}"
    gcs_log_uri = f"{gcs_root}/logs/{args.run_name}.log"
    gcs_status_uri = args.status_gcs_uri or f"{sft_gcs_uri}/stage_c_status.json"

    plan = {
        "stage": "stage_C",
        "run_name": args.run_name,
        "config": args.config,
        "stage_b_manifest": args.stage_b_manifest,
        "train_uri": train_uri,
        "val_uri": val_uri,
        "sft_gcs_uri": sft_gcs_uri,
        "export_gcs_uri": export_gcs_uri,
        "gcs_log_uri": gcs_log_uri,
        "gcs_status_uri": gcs_status_uri,
        "export_quant": args.export_quant,
        "budget_limit_cu": args.budget_limit_cu,
        "export_reserve_cu": args.export_reserve_cu,
        "probe_steps": args.probe_steps,
        "has_cheaper_fallback": args.has_cheaper_fallback,
        "stop_file": args.stop_file,
        "skip_export": args.skip_export,
        "pinned_torch_version": PINNED_TORCH_VERSION,
        "pinned_packages": list(PINNED_COLAB_PACKAGES),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    stop_sync = threading.Event()
    rc_final = 1
    status_written = False
    status_error: str | None = None
    with LOG_PATH.open("w", encoding="utf-8", buffering=1) as log_fh:
        sync_thread = _start_log_sync(stop_sync, gcs_log_uri, interval_s=120)
        try:
            if not SA_KEY.exists():
                raise FileNotFoundError(f"Missing SA key at {SA_KEY}")
            os.chmod(SA_KEY, 0o600)
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(SA_KEY)
            if _stream_cmd(["gcloud", "auth", "activate-service-account", "--key-file", str(SA_KEY)], "GCLOUD_AUTH", log_fh) != 0:
                raise RuntimeError("gcloud auth failed")

            _stream_cmd(["nvidia-smi"], "NVIDIA_SMI", log_fh)
            _stream_cmd(["df", "-h", "/content"], "DISK_START", log_fh)

            if REPO_DIR.exists():
                subprocess.run(["rm", "-rf", str(REPO_DIR)], check=True)
            REPO_DIR.mkdir(parents=True, exist_ok=True)
            with tarfile.open(REPO_TAR, "r:gz") as tf:
                tf.extractall(path=REPO_DIR, filter="data")

            # 1. Download Stage B train/val locally and VERIFY exact SHA-256 against Stage B manifest
            data_dir = Path("/content/stage_c_data")
            data_dir.mkdir(parents=True, exist_ok=True)
            local_train = data_dir / "train.jsonl"
            local_val = data_dir / "val.jsonl"
            if _stream_cmd(["gcloud", "storage", "cp", train_uri, str(local_train)], "FETCH_TRAIN", log_fh) != 0:
                raise RuntimeError(f"Failed to download {train_uri}")
            if _stream_cmd(["gcloud", "storage", "cp", val_uri, str(local_val)], "FETCH_VAL", log_fh) != 0:
                raise RuntimeError(f"Failed to download {val_uri}")

            manifest_p_stage_b = Path(args.stage_b_manifest)
            if not manifest_p_stage_b.is_file():
                repo_fallback = REPO_DIR / "manifests" / "stage_B_manifest.json"
                if repo_fallback.is_file():
                    manifest_p_stage_b = repo_fallback
            hash_check = verify_stage_b_dataset_hashes(manifest_p_stage_b, local_train, local_val)
            log_fh.write(f"[STAGE_B_SHA256_OK] {json.dumps(hash_check, ensure_ascii=False)}\n")
            log_fh.flush()

            # 2. Install exact tested package pins matching local .venv (NEVER unpinned --upgrade!)
            need_torch = True
            try:
                import torch as _t

                if str(getattr(_t, "__version__", "")).split("+")[0] == PINNED_TORCH_VERSION:
                    need_torch = False
            except ImportError:
                need_torch = True
            deps_cmd = build_pip_install_cmd(sys.executable, include_torch=need_torch)
            if _stream_cmd(deps_cmd, "PIP_INSTALL_PINNED", log_fh) != 0:
                raise RuntimeError("Pinned pip install failed")

            # 3. Run Stage C SFT training
            sft_out_dir = Path("/content/outputs") / args.run_name
            train_cmd = [
                sys.executable,
                str(REPO_DIR / "train" / "train_sft_qlora.py"),
                "--config",
                str(REPO_DIR / args.config),
                "--train-file",
                str(local_train),
                "--val-file",
                str(local_val),
                "--output-dir",
                str(sft_out_dir),
                "--gcs-uri",
                sft_gcs_uri,
                "--run-name",
                args.run_name,
                "--budget-limit-cu",
                str(args.budget_limit_cu),
                "--export-reserve-cu",
                str(args.export_reserve_cu),
                "--probe-steps",
                str(args.probe_steps),
                "--stop-file",
                str(args.stop_file),
            ]
            if args.has_cheaper_fallback:
                train_cmd.append("--has-cheaper-fallback")
            rc_train = _stream_cmd(train_cmd, "STAGE_C_SFT_V1", log_fh, cwd=str(REPO_DIR))
            if rc_train == 43:
                rc_final = 43
                write_stage_c_status(
                    STATUS_PATH,
                    status="FALLBACK_CHEAPER_GPU",
                    exit_code=43,
                    gcs_status_uri=gcs_status_uri,
                    details={"run_name": args.run_name, "reason": "5_step_forecast_exceeded_budget"},
                    log_fh=log_fh,
                )
                status_written = True
                return rc_final

            if rc_train != 0:
                log_tail = LOG_PATH.read_text(encoding="utf-8", errors="ignore")[-8000:]
                if "OutOfMemoryError" in log_tail or "CUDA out of memory" in log_tail:
                    cfg_obj = json.loads((REPO_DIR / args.config).read_text(encoding="utf-8"))
                    cfg_obj["auto_gpu_profile"] = False
                    cfg_obj["load_in_4bit"] = True
                    cfg_obj["gradient_checkpointing"] = True
                    cfg_obj["batch_size"] = 1
                    cfg_obj["grad_accum"] = 16
                    cfg_obj["group_by_length"] = False
                    safe_cfg_path = Path("/content/sft_v1_oom_safe.json")
                    safe_cfg_path.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")
                    safe_cmd = [
                        sys.executable,
                        str(REPO_DIR / "train" / "train_sft_qlora.py"),
                        "--config",
                        str(safe_cfg_path),
                        "--train-file",
                        str(local_train),
                        "--val-file",
                        str(local_val),
                        "--output-dir",
                        str(sft_out_dir),
                        "--gcs-uri",
                        sft_gcs_uri,
                        "--run-name",
                        args.run_name,
                        "--batch-size",
                        "1",
                        "--grad-accum",
                        "16",
                        "--budget-limit-cu",
                        str(args.budget_limit_cu),
                        "--export-reserve-cu",
                        str(args.export_reserve_cu),
                        "--probe-steps",
                        str(args.probe_steps),
                        "--stop-file",
                        str(args.stop_file),
                    ]
                    if args.has_cheaper_fallback:
                        safe_cmd.append("--has-cheaper-fallback")
                    rc_train = _stream_cmd(safe_cmd, "STAGE_C_SFT_V1_OOM_SAFE", log_fh, cwd=str(REPO_DIR))
                    if rc_train == 43:
                        rc_final = 43
                        write_stage_c_status(
                            STATUS_PATH,
                            status="FALLBACK_CHEAPER_GPU",
                            exit_code=43,
                            gcs_status_uri=gcs_status_uri,
                            details={"run_name": args.run_name, "reason": "5_step_forecast_exceeded_budget_oom_safe"},
                            log_fh=log_fh,
                        )
                        status_written = True
                        return rc_final

            if rc_train != 0:
                raise RuntimeError(f"SFT training failed with rc={rc_train}")

            adapter_dir = sft_out_dir / "final_adapter"
            manifest_p = adapter_dir / "training_manifest.json"
            if not manifest_p.exists():
                raise RuntimeError(f"Missing training_manifest.json at {manifest_p}")
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

            # 4. Plan B ALWAYS FIRST: upload & verify final_adapter in GCS BEFORE starting export!
            adapter_gcs_uri = f"{sft_gcs_uri}/adapter"
            _ensure_adapter_uploaded_to_gcs(adapter_dir, adapter_gcs_uri, log_fh)

            # 5. Confirmed best-checkpoint gate BEFORE GGUF export (path exists + finite eval_loss)
            verify_best_checkpoint_for_export(manifest, require_path_exists=True)

            export_info: dict[str, Any] = {}
            if not args.skip_export:
                export_out_dir = Path(f"/content/export_{args.run_name}")
                export_cmd = [
                    sys.executable,
                    str(REPO_DIR / "train" / "export_gguf.py"),
                    "--base-model",
                    str(manifest["base_model"]),
                    "--adapter-path",
                    str(adapter_dir),
                    "--run-name",
                    args.run_name,
                    "--output-dir",
                    str(export_out_dir),
                    "--llama-cpp-dir",
                    "/content/llama.cpp",
                    "--outtype",
                    "bf16",
                    "--quant",
                    args.export_quant,
                    "--gcs-uri",
                    export_gcs_uri,
                ]
                rc_exp = _stream_cmd(export_cmd, "STAGE_C_EXPORT_GGUF", log_fh, cwd=str(REPO_DIR))
                if rc_exp != 0:
                    raise RuntimeError(f"GGUF export failed with rc={rc_exp}")
                export_info = verify_export_bundle_checksums(export_out_dir / "bundle")

            rc_final = 0
            write_stage_c_status(
                STATUS_PATH,
                status="DONE",
                exit_code=0,
                gcs_status_uri=gcs_status_uri,
                details={
                    "run_name": args.run_name,
                    "adapter_gcs_uri": adapter_gcs_uri,
                    "export_gcs_uri": export_gcs_uri,
                    "best_model_checkpoint": manifest.get("best_model_checkpoint"),
                    "best_eval_loss": manifest.get("best_eval_loss"),
                    "stage_b_verified_sha256": hash_check["verified_sha256"],
                    "export_bundle": export_info,
                },
                log_fh=log_fh,
            )
            status_written = True
        except Exception as exc:
            status_error = f"{type(exc).__name__}: {exc}"
            log_fh.write(f"[STAGE_C_ERROR] {status_error}\n")
            log_fh.flush()
            raise
        finally:
            if not status_written:
                write_stage_c_status(
                    STATUS_PATH,
                    status="FAILED",
                    exit_code=rc_final if rc_final != 0 else 1,
                    gcs_status_uri=gcs_status_uri,
                    details={"run_name": args.run_name, "error": status_error or "aborted"},
                    log_fh=log_fh,
                )
            stop_sync.set()
            sync_thread.join(timeout=15)
            log_fh.flush()
            subprocess.run(["gcloud", "storage", "cp", str(LOG_PATH), gcs_log_uri], check=False)
            if SA_KEY.exists():
                SA_KEY.unlink()
    return rc_final


if __name__ == "__main__":
    raise SystemExit(main())
