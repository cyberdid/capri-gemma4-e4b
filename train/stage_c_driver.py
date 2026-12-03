#!/usr/bin/env python3
"""Colab L4 Stage C driver: SFT v1 QLoRA training + LM-only verification + GGUF Q4_K_M export.

Prepared offline during Stage B — DO NOT execute until GATE B PASS.
Reads GCS prefix from ``CAPRI_GCS_ROOT`` (or ``--gcs-root``) and expects ``/content/sa-key.json``
plus ``/content/capri_repo_C.tar.gz`` uploaded by ``scripts/run_stage_C.sh``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Sequence

LOG_PATH = Path("/content/stage_C.log")
SA_KEY = Path("/content/sa-key.json")
REPO_TAR = Path("/content/capri_repo_C.tar.gz")
REPO_DIR = Path("/content/capri-gemma4-e4b")
DEFAULT_GCS_ROOT = os.environ.get(
    "CAPRI_GCS_ROOT", "gs://your-gcs-bucket/capri-gemma4-e4b"
).rstrip("/")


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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab Stage C SFT v1 + GGUF export driver.")
    p.add_argument("--gcs-root", default=DEFAULT_GCS_ROOT)
    p.add_argument("--run-name", default="capri-sft-v1")
    p.add_argument("--config", default="configs/sft_v1.json")
    p.add_argument("--train-uri", default=None)
    p.add_argument("--val-uri", default=None)
    p.add_argument("--export-quant", default="Q4_K_M")
    p.add_argument("--budget-limit-cu", type=float, default=24.0)
    p.add_argument("--export-reserve-cu", type=float, default=2.5)
    p.add_argument("--probe-steps", type=int, default=5)
    p.add_argument("--has-cheaper-fallback", action="store_true")
    p.add_argument("--stop-file", default="/content/STAGE_C_STOP_FOR_EXPORT")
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

    plan = {
        "stage": "stage_C",
        "run_name": args.run_name,
        "config": args.config,
        "train_uri": train_uri,
        "val_uri": val_uri,
        "sft_gcs_uri": sft_gcs_uri,
        "export_gcs_uri": export_gcs_uri,
        "gcs_log_uri": gcs_log_uri,
        "export_quant": args.export_quant,
        "budget_limit_cu": args.budget_limit_cu,
        "export_reserve_cu": args.export_reserve_cu,
        "probe_steps": args.probe_steps,
        "has_cheaper_fallback": args.has_cheaper_fallback,
        "stop_file": args.stop_file,
        "skip_export": args.skip_export,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    stop_sync = threading.Event()
    rc_final = 1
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

            deps_cmd = [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--upgrade",
                "transformers>=5.5.0",
                "huggingface-hub>=1.0.0",
                "peft>=0.19.0",
                "trl>=0.20.0",
                "bitsandbytes>=0.45.0",
                "accelerate>=1.4.0",
                "datasets>=3.0.0",
                "sentencepiece",
                "protobuf",
                "safetensors",
                "pyyaml",
                "packaging",
            ]
            if _stream_cmd(deps_cmd, "PIP_INSTALL", log_fh) != 0:
                raise RuntimeError("pip install failed")

            sft_out_dir = Path("/content/outputs") / args.run_name
            train_cmd = [
                sys.executable,
                str(REPO_DIR / "train" / "train_sft_qlora.py"),
                "--config",
                str(REPO_DIR / args.config),
                "--train-file",
                train_uri,
                "--val-file",
                val_uri,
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
                # 5-step CU forecast exceeded budget and a cheaper GPU tier is available
                rc_final = 43
                return rc_final
            if rc_train != 0:
                # If auto GPU profile hit CUDA OOM with bs=2/ga=8 (e.g. L4 24GB), retry once with safe bs=1/ga=16 + 4bit + GC
                log_tail = LOG_PATH.read_text(encoding="utf-8", errors="ignore")[-8000:]
                if "OutOfMemoryError" in log_tail or "CUDA out of memory" in log_tail:
                    safe_cmd = [
                        sys.executable,
                        str(REPO_DIR / "train" / "train_sft_qlora.py"),
                        "--config",
                        str(REPO_DIR / args.config),
                        "--train-file",
                        train_uri,
                        "--val-file",
                        val_uri,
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
                    # Override auto_gpu_profile by patching a temporary config without auto_gpu_profile
                    cfg_obj = json.loads((REPO_DIR / args.config).read_text(encoding="utf-8"))
                    cfg_obj["auto_gpu_profile"] = False
                    cfg_obj["load_in_4bit"] = True
                    cfg_obj["gradient_checkpointing"] = True
                    cfg_obj["batch_size"] = 1
                    cfg_obj["grad_accum"] = 16
                    cfg_obj["group_by_length"] = False
                    safe_cfg_path = Path("/content/sft_v1_oom_safe.json")
                    safe_cfg_path.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")
                    safe_cmd[safe_cmd.index("--config") + 1] = str(safe_cfg_path)
                    rc_train = _stream_cmd(safe_cmd, "STAGE_C_SFT_V1_OOM_SAFE", log_fh, cwd=str(REPO_DIR))
                    if rc_train == 43:
                        rc_final = 43
                        return rc_final
            if rc_train != 0:
                raise RuntimeError(f"SFT training failed with rc={rc_train}")

            manifest_p = sft_out_dir / "final_adapter" / "training_manifest.json"
            if not manifest_p.exists():
                raise RuntimeError(f"Missing training_manifest.json at {manifest_p}")
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            if not manifest.get("lm_only_lora_verified"):
                raise RuntimeError("training_manifest.json missing lm_only_lora_verified=True")

            if not args.skip_export:
                export_cmd = [
                    sys.executable,
                    str(REPO_DIR / "train" / "export_gguf.py"),
                    "--base-model",
                    str(manifest["base_model"]),
                    "--adapter-path",
                    str(sft_out_dir / "final_adapter"),
                    "--run-name",
                    args.run_name,
                    "--output-dir",
                    f"/content/export_{args.run_name}",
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

            rc_final = 0
        finally:
            stop_sync.set()
            sync_thread.join(timeout=15)
            log_fh.flush()
            subprocess.run(["gcloud", "storage", "cp", str(LOG_PATH), gcs_log_uri], check=False)
            if SA_KEY.exists():
                SA_KEY.unlink()
    return rc_final


if __name__ == "__main__":
    raise SystemExit(main())
