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
import shutil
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
REQUIRED_RESUME_CHECKPOINT_FILES: tuple[str, ...] = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "training_args.bin",
)


def extract_source_run_from_resume_gcs_uri(resume_gcs_uri: str) -> tuple[str | None, str]:
    """Extract ``(source_run_name, checkpoint_name)`` from a GCS checkpoint URI.

    Example: ``gs://bucket/capri-gemma4-e4b/runs/capri-sft-v1/checkpoints/checkpoint-110``
    -> ``('capri-sft-v1', 'checkpoint-110')``.
    """
    cleaned = str(resume_gcs_uri).strip().rstrip("/")
    if not cleaned.startswith("gs://"):
        raise ValueError(f"--resume-from-gcs must start with gs://, got {resume_gcs_uri!r}")
    rest = cleaned[len("gs://") :]
    segs = [s for s in rest.split("/") if s]
    if len(segs) < 2:
        raise ValueError(f"Invalid --resume-from-gcs URI (missing checkpoint path): {resume_gcs_uri!r}")
    ckpt_name = segs[-1]
    source_run: str | None = None
    for idx, seg in enumerate(segs[:-1]):
        if seg == "runs" and idx + 1 < len(segs):
            source_run = segs[idx + 1]
            break
    return source_run, ckpt_name


def resolve_resume_config(
    resume_from_gcs: str | None,
    resume_local_dir: str | None,
    *,
    run_name: str,
    gcs_root: str,
) -> dict[str, Any]:
    """Resolve and validate Stage C2 resume settings with fail-closed source-run collision guard."""
    raw_gcs = str(resume_from_gcs).strip().rstrip("/") if resume_from_gcs else ""
    raw_local_early = str(resume_local_dir).strip().rstrip("/") if resume_local_dir else ""
    if not raw_gcs:
        if raw_local_early:
            raise ValueError(
                f"--resume-local-dir ({raw_local_early}) requires --resume-from-gcs; "
                "refusing to start a fresh run silently."
            )
        return {
            "enabled": False,
            "resume_from_gcs": None,
            "resume_local_dir": None,
            "source_run_name": None,
            "checkpoint_name": None,
        }

    source_run, ckpt_name = extract_source_run_from_resume_gcs_uri(raw_gcs)
    root = gcs_root.rstrip("/")
    target_sft_uri = f"{root}/runs/{run_name}"
    target_export_uri = f"{root}/exports/{run_name}"

    if source_run is not None and run_name == source_run:
        raise ValueError(
            f"Resume collision guard: --run-name {run_name!r} matches source run {source_run!r} "
            f"from --resume-from-gcs ({raw_gcs}). Use a distinct --run-name (e.g. {run_name}-e2) "
            f"so runs/{source_run} and exports/{source_run} are never overwritten."
        )
    if raw_gcs == target_sft_uri or raw_gcs.startswith(target_sft_uri + "/"):
        raise ValueError(
            f"Resume collision guard: target sft_gcs_uri ({target_sft_uri}) overlaps "
            f"--resume-from-gcs ({raw_gcs})."
        )
    if source_run is not None:
        src_sft_uri = f"{root}/runs/{source_run}"
        src_export_uri = f"{root}/exports/{source_run}"
        if target_sft_uri == src_sft_uri or target_export_uri == src_export_uri:
            raise ValueError(
                f"Resume collision guard: target URIs ({target_sft_uri}, {target_export_uri}) "
                f"collide with source run {source_run!r}."
            )

    raw_local = str(resume_local_dir).strip().rstrip("/") if resume_local_dir else ""
    if raw_local:
        resolved_local = raw_local
    elif source_run:
        resolved_local = f"/content/outputs/{source_run}/{ckpt_name}"
    else:
        raise ValueError(
            "--resume-local-dir is required when source run cannot be derived from --resume-from-gcs"
        )

    target_out_prefix = f"/content/outputs/{run_name}"
    if resolved_local == target_out_prefix or resolved_local.startswith(target_out_prefix + "/"):
        raise ValueError(
            f"Resume collision guard: --resume-local-dir ({resolved_local}) must not reside inside "
            f"target output_dir ({target_out_prefix}) so rotate_checkpoints cannot delete it."
        )

    return {
        "enabled": True,
        "resume_from_gcs": raw_gcs,
        "resume_local_dir": resolved_local,
        "source_run_name": source_run,
        "checkpoint_name": ckpt_name,
    }


def verify_local_resume_checkpoint(ckpt_dir: Path) -> None:
    """Fail-closed check verifying all 7 required checkpoint files exist directly in ``ckpt_dir``."""
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Local resume checkpoint directory missing: {ckpt_dir}")
    missing = [f for f in REQUIRED_RESUME_CHECKPOINT_FILES if not (ckpt_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Downloaded resume checkpoint {ckpt_dir} missing required files: {', '.join(missing)}"
        )


def download_resume_checkpoint_from_gcs(
    resume_gcs_uri: str,
    resume_local_dir: Path,
    log_fh: Any,
) -> Path:
    """Download all checkpoint files from GCS directly into ``resume_local_dir`` without double-nesting."""
    if resume_local_dir.exists():
        shutil.rmtree(resume_local_dir)
    resume_local_dir.mkdir(parents=True, exist_ok=True)
    src_glob = f"{resume_gcs_uri.rstrip('/')}/*"
    rc = _stream_cmd(
        ["gcloud", "storage", "cp", "--recursive", src_glob, str(resume_local_dir)],
        "FETCH_RESUME_CHECKPOINT",
        log_fh,
    )
    if rc != 0:
        raise RuntimeError(f"Failed to download resume checkpoint from {resume_gcs_uri} (rc={rc})")
    verify_local_resume_checkpoint(resume_local_dir)
    return resume_local_dir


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


def should_install_torch(
    *,
    installed_version: str | None,
    cuda_available: bool,
    cuda_version: str | None,
) -> bool:
    """Return True unless the runtime ALREADY has the pinned CUDA-enabled torch build
    (NEVER accepts a ``+cpu`` wheel or a CUDA-less build!).
    """
    if not installed_version:
        return True
    ver_s = str(installed_version)
    if "+cpu" in ver_s.lower():
        return True
    if not cuda_available or not cuda_version:
        return True
    return ver_s.split("+", 1)[0] != PINNED_TORCH_VERSION


def run_cuda_preflight(
    *,
    expected_pins: Sequence[str] = PINNED_COLAB_PACKAGES,
    expected_torch_version: str = PINNED_TORCH_VERSION,
    require_4bit_override: bool | None = None,
) -> dict[str, Any]:
    """Fail-closed CUDA + BF16 + SDPA + pinned-imports + conditional bitsandbytes preflight.

    Must pass on the target Colab GPU runtime BEFORE SFT training starts.
    Rejects ``torch ...+cpu``, verifies real CUDA BF16 matmul and Gemma-4-shaped SDPA forward,
    verifies exact pinned library versions, and tests a real CUDA ``bitsandbytes`` NF4 op
    whenever the GPU tier uses 4-bit QLoRA (e.g. L4 / <36 GiB VRAM).
    """
    import importlib
    import importlib.metadata as importlib_metadata
    import torch
    import torch.nn.functional as F

    torch_ver = str(getattr(torch, "__version__", ""))
    cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    if "+cpu" in torch_ver.lower():
        raise RuntimeError(f"CUDA_PREFLIGHT_FAILED: CPU-only torch wheel rejected ({torch_ver})")
    if not cuda_ver:
        raise RuntimeError(f"CUDA_PREFLIGHT_FAILED: torch has no CUDA build (version={torch_ver}, cuda={cuda_ver!r})")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            f"CUDA_PREFLIGHT_FAILED: torch.cuda.is_available() is False (version={torch_ver}, cuda={cuda_ver})"
        )
    if torch_ver.split("+", 1)[0] != expected_torch_version:
        raise RuntimeError(
            f"CUDA_PREFLIGHT_FAILED: torch version mismatch: expected {expected_torch_version}, got {torch_ver}"
        )

    gpu_name = str(torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    vram_gib = round(float(props.total_memory) / (1024.0**3), 2)

    # 1. Real BF16 matmul on GPU
    a = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16)
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    if c.dtype != torch.bfloat16 or not bool(torch.isfinite(c).all().item()):
        raise RuntimeError("CUDA_PREFLIGHT_FAILED: GPU BF16 matmul produced invalid/non-finite output")

    # 2. Real SDPA forward on GPU (Gemma 4 sliding head_dim=256 GQA + causal)
    q = torch.randn((1, 4, 64, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 1, 64, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, 1, 64, 256), device="cuda", dtype=torch.bfloat16)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    torch.cuda.synchronize()
    if tuple(out.shape) != tuple(q.shape) or not bool(torch.isfinite(out).all().item()):
        raise RuntimeError("CUDA_PREFLIGHT_FAILED: GPU SDPA forward produced invalid/non-finite output")

    # 3. Verify pinned ML library imports & exact versions
    pin_map: dict[str, str] = {}
    for spec in expected_pins:
        if "==" in spec:
            pkg, ver = spec.split("==", 1)
            pin_map[pkg.lower()] = ver

    checked_versions: dict[str, str] = {"torch": torch_ver}
    for mod_name, dist_name in (
        ("transformers", "transformers"),
        ("peft", "peft"),
        ("trl", "trl"),
        ("accelerate", "accelerate"),
        ("datasets", "datasets"),
    ):
        importlib.import_module(mod_name)
        inst_ver = importlib_metadata.version(dist_name)
        checked_versions[dist_name] = inst_ver
        exp_ver = pin_map.get(dist_name)
        if exp_ver and inst_ver != exp_ver:
            raise RuntimeError(
                f"CUDA_PREFLIGHT_FAILED: {dist_name} version mismatch: expected {exp_ver}, got {inst_ver}"
            )
    # Verify core training classes import cleanly
    from peft import LoraConfig, get_peft_model  # noqa: F401
    from transformers import AutoModelForMultimodalLM, AutoProcessor  # noqa: F401
    from trl import SFTConfig, SFTTrainer  # noqa: F401

    # 4. Conditional bitsandbytes CUDA op check (required ONLY for L4 / 4-bit tiers, vram < 36 GiB)
    needs_4bit = (vram_gib < 36.0) if require_4bit_override is None else bool(require_4bit_override)
    bnb_info: dict[str, Any] = {"required": needs_4bit, "checked": False}
    if needs_4bit:
        import bitsandbytes as bnb

        bnb_ver = importlib_metadata.version("bitsandbytes")
        checked_versions["bitsandbytes"] = bnb_ver
        exp_bnb = pin_map.get("bitsandbytes")
        if exp_bnb and bnb_ver != exp_bnb:
            raise RuntimeError(
                f"CUDA_PREFLIGHT_FAILED: bitsandbytes version mismatch: expected {exp_bnb}, got {bnb_ver}"
            )
        lin4 = bnb.nn.Linear4bit(
            64,
            64,
            bias=False,
            compute_dtype=torch.bfloat16,
            quant_type="nf4",
            compress_statistics=True,
        ).to("cuda")
        x4 = torch.randn((2, 64), device="cuda", dtype=torch.bfloat16)
        y4 = lin4(x4)
        torch.cuda.synchronize()
        if not bool(torch.isfinite(y4).all().item()):
            raise RuntimeError("CUDA_PREFLIGHT_FAILED: bitsandbytes Linear4bit CUDA op produced non-finite output")
        bnb_info["checked"] = True
        bnb_info["version"] = bnb_ver
    else:
        bnb_info["skipped_reason"] = "bf16_tier_no_4bit"

    return {
        "passed": True,
        "gpu_name": gpu_name,
        "vram_gib": vram_gib,
        "cuda_version": str(cuda_ver),
        "bf16_matmul_ok": True,
        "sdpa_forward_ok": True,
        "bitsandbytes": bnb_info,
        "versions": checked_versions,
    }


def write_stage_c_status(
    status_path: Path,
    *,
    status: str,
    exit_code: int,
    gcs_status_uri: str | None = None,
    canonical_gcs_status_uri: str | None = None,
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
    uploaded: set[str] = set()
    for uri in (gcs_status_uri, canonical_gcs_status_uri):
        if uri and uri not in uploaded:
            subprocess.run(["gcloud", "storage", "cp", str(status_path), uri], check=False)
            uploaded.add(uri)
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
    p = argparse.ArgumentParser(description="Colab Stage C SFT + GGUF export driver.")
    p.add_argument("--gcs-root", default=DEFAULT_GCS_ROOT)
    p.add_argument("--run-name", default=None)
    p.add_argument("--config", default="configs/sft_v1.json")
    p.add_argument("--repo-tar", default=str(REPO_TAR), help="Path to uploaded repo tarball on Colab.")
    p.add_argument("--stage-b-manifest", default="/content/stage_B_manifest.json")
    p.add_argument("--train-uri", default=None)
    p.add_argument("--val-uri", default=None)
    p.add_argument("--export-subdir", default=None)
    p.add_argument("--export-outtype", default=None, choices=["bf16", "f16"])
    p.add_argument("--export-quant", default=None)
    p.add_argument("--budget-limit-cu", type=float, default=None)
    p.add_argument("--export-reserve-cu", type=float, default=None)
    p.add_argument("--probe-steps", type=int, default=None)
    p.add_argument("--has-cheaper-fallback", action="store_true")
    p.add_argument("--stop-file", default="/content/STAGE_C_STOP_FOR_EXPORT")
    p.add_argument("--status-gcs-uri", default=None)
    p.add_argument(
        "--resume-from-gcs",
        default=None,
        help="Optional GCS URI of checkpoint directory to resume from "
        "(e.g. gs://your-gcs-bucket/capri-gemma4-e4b/runs/capri-sft-v1/checkpoints/checkpoint-110).",
    )
    p.add_argument(
        "--resume-local-dir",
        default=None,
        help="Exact local directory to download the resume checkpoint into "
        "(e.g. /content/outputs/capri-sft-v1/checkpoint-110) so best_model_checkpoint path matches.",
    )
    p.add_argument(
        "--no-reduce-max-steps",
        action="store_true",
        help="Never shrink max_steps below planned total steps (automatically enabled when --resume-from-gcs is set).",
    )
    p.add_argument(
        "--require-4bit",
        action="store_true",
        help="Force bitsandbytes 4-bit CUDA op verification during --run-preflight-only (even on A100/H100).",
    )
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--run-preflight-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def load_stage_c_config(
    config_arg: str,
    *,
    repo_tar: Path = REPO_TAR,
    repo_dir: Path = REPO_DIR,
) -> tuple[dict[str, Any], str]:
    """Fail-closed loader for Stage C JSON config (disk, extracted repo, or uploaded bundle tar).

    Never silently returns ``{}`` and falls back to v1 defaults on a fresh Colab VM where the
    config exists only inside ``capri_repo_C.tar.gz``.
    """
    cfg_p = Path(config_arg)
    candidates: list[Path] = []
    if cfg_p.is_absolute():
        candidates.append(cfg_p)
    else:
        candidates.extend([cfg_p, repo_dir / config_arg, Path(__file__).resolve().parents[1] / config_arg])

    for cand in candidates:
        if cand.is_file():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"Stage C config must be a JSON object: {cand}")
            return raw, str(cand)

    if repo_tar.is_file():
        norm_rel = config_arg.lstrip("./")
        with tarfile.open(repo_tar, "r:*") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.lstrip("./") == norm_rel:
                    fh = tf.extractfile(member)
                    if fh is not None:
                        raw = json.loads(fh.read().decode("utf-8"))
                        if not isinstance(raw, dict):
                            raise ValueError(f"Stage C config in {repo_tar}:{member.name} must be a JSON object")
                        return raw, f"{repo_tar}!{member.name}"

    raise FileNotFoundError(
        f"Stage C config {config_arg!r} not found on disk, in {repo_dir}, or inside {repo_tar}; "
        "refusing silent fallback to v1 defaults."
    )


def check_full_epochs_completed(
    manifest: dict[str, Any],
    *,
    required_epochs: float,
) -> tuple[bool, str]:
    """Verify training completed the required full epochs without early budget stop."""
    if manifest.get("graceful_budget_stop_triggered"):
        return False, "graceful_budget_stop_triggered_before_full_epochs"
    if manifest.get("completed_full_epochs") is False:
        comp = manifest.get("completed_epochs")
        gstep = manifest.get("global_steps")
        planned = manifest.get("planned_total_steps")
        return False, f"incomplete_epochs(completed_epochs={comp},steps={gstep}/{planned},required={required_epochs})"
    planned = manifest.get("planned_total_steps")
    gstep = manifest.get("global_steps")
    if isinstance(planned, int) and planned > 0 and isinstance(gstep, int) and gstep < planned:
        return False, f"incomplete_steps({gstep}/{planned})"
    comp_ep = manifest.get("completed_epochs")
    if comp_ep is not None and not isinstance(comp_ep, bool):
        if float(comp_ep) + 1e-3 < float(required_epochs):
            return False, f"incomplete_epochs({comp_ep}<{required_epochs})"
    return True, "ok"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.run_preflight_only:
        res = run_cuda_preflight(
            require_4bit_override=True if args.require_4bit else None,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    repo_tar_path = Path(args.repo_tar)
    if not args.dry_run:
        # Extract uploaded bundle BEFORE resolving ANY paths, URIs, or config settings so a
        # fresh Colab VM always reads the exact single-source config from the bundle.
        if not repo_tar_path.is_file():
            raise FileNotFoundError(f"Missing repo bundle tarball at {repo_tar_path}")
        if REPO_DIR.exists():
            subprocess.run(["rm", "-rf", str(REPO_DIR)], check=True)
        REPO_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(repo_tar_path, "r:gz") as tf:
            tf.extractall(path=REPO_DIR, filter="data")

    cfg_json, cfg_source_resolved = load_stage_c_config(
        args.config,
        repo_tar=repo_tar_path,
        repo_dir=REPO_DIR,
    )
    eff_run_name = args.run_name or str(cfg_json.get("run_name") or "capri-sft-v1")
    eff_data_subdir = str(cfg_json.get("data_subdir") or "data/stage_B/final").strip("/")
    eff_manifest_rel = str(cfg_json.get("stage_b_manifest") or "manifests/stage_B_manifest.json")
    eff_export_subdir = (
        args.export_subdir.strip("/")
        if args.export_subdir
        else str(cfg_json.get("export_subdir") or f"exports/{eff_run_name}").strip("/")
    )
    eff_export_outtype = args.export_outtype or str(cfg_json.get("export_outtype") or "bf16")
    eff_export_quant = args.export_quant or str(cfg_json.get("export_quant") or "Q4_K_M")
    eff_budget_limit_cu = (
        float(args.budget_limit_cu)
        if args.budget_limit_cu is not None
        else float(cfg_json.get("budget_limit_cu", 24.0))
    )
    eff_export_reserve_cu = (
        float(args.export_reserve_cu)
        if args.export_reserve_cu is not None
        else float(cfg_json.get("export_reserve_cu", 2.5))
    )
    eff_probe_steps = (
        int(args.probe_steps)
        if args.probe_steps is not None
        else int(cfg_json.get("probe_steps", 5))
    )
    raw_stops = cfg_json.get("modelfile_stops")
    eff_modelfile_stops: list[str] = (
        [str(s) for s in raw_stops if str(s)]
        if isinstance(raw_stops, list)
        else []
    )
    eff_model_revision = (
        str(cfg_json["model_revision"]).strip()
        if isinstance(cfg_json.get("model_revision"), str) and cfg_json["model_revision"].strip()
        else None
    )
    eff_allow_resume = bool(cfg_json.get("allow_resume", True))
    eff_require_full_epochs = bool(cfg_json.get("require_full_epochs_for_export", False))
    eff_target_epochs = float(cfg_json.get("epochs", 2.0))
    eff_pin_qlora_profile = bool(cfg_json.get("pin_qlora_profile", False))

    if not eff_allow_resume and (args.resume_from_gcs or args.resume_local_dir):
        raise ValueError(
            f"Config {args.config!r} forbids resume (allow_resume=false); "
            f"refusing --resume-from-gcs={args.resume_from_gcs!r} / --resume-local-dir={args.resume_local_dir!r}."
        )

    gcs_root = args.gcs_root.rstrip("/")
    resume_cfg = resolve_resume_config(
        args.resume_from_gcs,
        args.resume_local_dir,
        run_name=eff_run_name,
        gcs_root=gcs_root,
    )
    eff_no_reduce_max_steps = (
        bool(args.no_reduce_max_steps)
        or bool(resume_cfg["enabled"])
        or bool(cfg_json.get("no_reduce_max_steps", False))
        or eff_require_full_epochs
    )
    eff_require_4bit = (
        bool(args.require_4bit)
        or bool(resume_cfg["enabled"])
        or eff_pin_qlora_profile
    )
    train_uri = args.train_uri or f"{gcs_root}/{eff_data_subdir}/train.jsonl"
    val_uri = args.val_uri or f"{gcs_root}/{eff_data_subdir}/val.jsonl"
    sft_gcs_uri = f"{gcs_root}/runs/{eff_run_name}"
    export_gcs_uri = f"{gcs_root}/{eff_export_subdir}"
    gcs_log_uri = f"{gcs_root}/logs/{eff_run_name}.log"
    canonical_status_uri = f"{sft_gcs_uri}/stage_c_status.json"
    gcs_status_uri = args.status_gcs_uri or canonical_status_uri

    plan = {
        "stage": "stage_C",
        "run_name": eff_run_name,
        "config": args.config,
        "config_resolved_from": cfg_source_resolved,
        "stage_b_manifest": args.stage_b_manifest,
        "stage_b_manifest_repo_fallback": eff_manifest_rel,
        "train_uri": train_uri,
        "val_uri": val_uri,
        "sft_gcs_uri": sft_gcs_uri,
        "export_gcs_uri": export_gcs_uri,
        "gcs_log_uri": gcs_log_uri,
        "gcs_status_uri": gcs_status_uri,
        "export_outtype": eff_export_outtype,
        "export_quant": eff_export_quant,
        "modelfile_stops": eff_modelfile_stops,
        "model_revision": eff_model_revision,
        "pin_qlora_profile": eff_pin_qlora_profile,
        "allow_resume": eff_allow_resume,
        "require_full_epochs_for_export": eff_require_full_epochs,
        "target_epochs": eff_target_epochs,
        "budget_limit_cu": eff_budget_limit_cu,
        "export_reserve_cu": eff_export_reserve_cu,
        "probe_steps": eff_probe_steps,
        "has_cheaper_fallback": args.has_cheaper_fallback,
        "stop_file": args.stop_file,
        "resume_from_gcs": resume_cfg["resume_from_gcs"],
        "resume_local_dir": resume_cfg["resume_local_dir"],
        "resume_source_run": resume_cfg["source_run_name"],
        "no_reduce_max_steps": eff_no_reduce_max_steps,
        "require_4bit": eff_require_4bit,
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
            # Clear any stale stop-file immediately at driver start (before setup/preflight)
            # so we never race a live CU-watchdog stop signal later during setup.
            if args.stop_file:
                Path(args.stop_file).unlink(missing_ok=True)
            if not SA_KEY.exists():
                raise FileNotFoundError(f"Missing SA key at {SA_KEY}")
            os.chmod(SA_KEY, 0o600)
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(SA_KEY)
            if _stream_cmd(["gcloud", "auth", "activate-service-account", "--key-file", str(SA_KEY)], "GCLOUD_AUTH", log_fh) != 0:
                raise RuntimeError("gcloud auth failed")

            _stream_cmd(["nvidia-smi"], "NVIDIA_SMI", log_fh)
            _stream_cmd(["df", "-h", "/content"], "DISK_START", log_fh)
            log_fh.write(f"[STAGE_C_CONFIG_OK] source={cfg_source_resolved} run_name={eff_run_name}\n")
            log_fh.flush()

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
                repo_fallback = REPO_DIR / eff_manifest_rel
                if repo_fallback.is_file():
                    manifest_p_stage_b = repo_fallback
            hash_check = verify_stage_b_dataset_hashes(manifest_p_stage_b, local_train, local_val)
            log_fh.write(f"[STAGE_B_SHA256_OK] {json.dumps(hash_check, ensure_ascii=False)}\n")
            log_fh.flush()

            # 2. Install exact tested package pins matching local .venv (NEVER unpinned --upgrade, NEVER accept +cpu!)
            inst_torch_ver: str | None = None
            inst_cuda_ok = False
            inst_cuda_ver: str | None = None
            try:
                import torch as _t

                inst_torch_ver = str(getattr(_t, "__version__", ""))
                inst_cuda_ok = bool(_t.cuda.is_available())
                inst_cuda_ver = getattr(getattr(_t, "version", None), "cuda", None)
            except ImportError:
                pass
            need_torch = should_install_torch(
                installed_version=inst_torch_ver,
                cuda_available=inst_cuda_ok,
                cuda_version=inst_cuda_ver,
            )
            deps_cmd = build_pip_install_cmd(sys.executable, include_torch=need_torch)
            if _stream_cmd(deps_cmd, "PIP_INSTALL_PINNED", log_fh) != 0:
                raise RuntimeError("Pinned pip install failed")

            # 2b. Mandatory CUDA preflight BEFORE SFT (rejects +cpu torch, verifies GPU BF16 matmul,
            # SDPA forward, exact pinned imports, and bitsandbytes CUDA op on 4-bit/L4 tiers)
            preflight_out_path = Path("/content/cuda_preflight.json")
            preflight_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--run-preflight-only",
            ]
            if eff_require_4bit:
                preflight_cmd.append("--require-4bit")
            pf_proc = subprocess.run(preflight_cmd, capture_output=True, text=True)
            log_fh.write(f"\n===== [CUDA_PREFLIGHT] rc={pf_proc.returncode} =====\n")
            if pf_proc.stdout:
                log_fh.write(pf_proc.stdout)
            if pf_proc.stderr:
                log_fh.write(pf_proc.stderr)
            log_fh.flush()
            if pf_proc.returncode != 0:
                reason = (pf_proc.stderr or pf_proc.stdout or "unknown preflight failure").strip().splitlines()[-1]
                raise RuntimeError(f"CUDA preflight failed: {reason}")
            preflight_info = json.loads(pf_proc.stdout)
            preflight_out_path.write_text(
                json.dumps(preflight_info, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                ["gcloud", "storage", "cp", str(preflight_out_path), f"{sft_gcs_uri}/cuda_preflight.json"],
                check=False,
            )
            # Publish live RUNNING status right after preflight succeeds (for external monitoring)
            write_stage_c_status(
                STATUS_PATH,
                status="RUNNING",
                exit_code=0,
                gcs_status_uri=None,
                canonical_gcs_status_uri=canonical_status_uri,
                details={
                    "run_name": eff_run_name,
                    "phase": "training",
                    "preflight": preflight_info,
                    "stage_b_verified_sha256": hash_check["verified_sha256"],
                },
                log_fh=log_fh,
            )

            # 3. Run Stage C SFT training
            resume_local_path: Path | None = None
            if resume_cfg["enabled"]:
                resume_local_path = download_resume_checkpoint_from_gcs(
                    str(resume_cfg["resume_from_gcs"]),
                    Path(str(resume_cfg["resume_local_dir"])),
                    log_fh,
                )
                log_fh.write(
                    f"[RESUME_CHECKPOINT_READY] gcs={resume_cfg['resume_from_gcs']} local={resume_local_path}\n"
                )
                log_fh.flush()

            sft_out_dir = Path("/content/outputs") / eff_run_name
            cfg_path_in_repo = Path(args.config) if Path(args.config).is_absolute() else (REPO_DIR / args.config)
            train_cmd = [
                sys.executable,
                str(REPO_DIR / "train" / "train_sft_qlora.py"),
                "--config",
                str(cfg_path_in_repo),
                "--train-file",
                str(local_train),
                "--val-file",
                str(local_val),
                "--output-dir",
                str(sft_out_dir),
                "--gcs-uri",
                sft_gcs_uri,
                "--run-name",
                eff_run_name,
                "--budget-limit-cu",
                str(eff_budget_limit_cu),
                "--export-reserve-cu",
                str(eff_export_reserve_cu),
                "--probe-steps",
                str(eff_probe_steps),
                "--stop-file",
                str(args.stop_file),
            ]
            if args.has_cheaper_fallback:
                train_cmd.append("--has-cheaper-fallback")
            if resume_local_path is not None:
                train_cmd.extend(["--resume-from-checkpoint", str(resume_local_path)])
            if eff_no_reduce_max_steps:
                train_cmd.append("--no-reduce-max-steps")
            rc_train = _stream_cmd(train_cmd, "STAGE_C_SFT", log_fh, cwd=str(REPO_DIR))
            if rc_train == 43:
                rc_final = 43
                write_stage_c_status(
                    STATUS_PATH,
                    status="FALLBACK_CHEAPER_GPU",
                    exit_code=43,
                    gcs_status_uri=gcs_status_uri,
                    canonical_gcs_status_uri=canonical_status_uri,
                    details={"run_name": eff_run_name, "reason": "5_step_forecast_exceeded_budget"},
                    log_fh=log_fh,
                )
                status_written = True
                return rc_final

            if rc_train != 0:
                log_tail = LOG_PATH.read_text(encoding="utf-8", errors="ignore")[-8000:]
                if "OutOfMemoryError" in log_tail or "CUDA out of memory" in log_tail:
                    if resume_cfg["enabled"]:
                        raise RuntimeError(
                            f"Resumed SFT training hit OOM (rc={rc_train}); refusing OOM fallback "
                            "to bs=1/ga=16/group_by_length=False because changing batch/sampler "
                            "profile breaks checkpoint resume integrity."
                        )
                    cfg_obj = json.loads(cfg_path_in_repo.read_text(encoding="utf-8"))
                    cfg_obj["auto_gpu_profile"] = False
                    cfg_obj["load_in_4bit"] = True
                    cfg_obj["gradient_checkpointing"] = True
                    cfg_obj["batch_size"] = 1
                    cfg_obj["grad_accum"] = 16
                    cfg_obj["group_by_length"] = False
                    safe_cfg_path = Path("/content/sft_oom_safe.json")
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
                        eff_run_name,
                        "--batch-size",
                        "1",
                        "--grad-accum",
                        "16",
                        "--budget-limit-cu",
                        str(eff_budget_limit_cu),
                        "--export-reserve-cu",
                        str(eff_export_reserve_cu),
                        "--probe-steps",
                        str(eff_probe_steps),
                        "--stop-file",
                        str(args.stop_file),
                    ]
                    if args.has_cheaper_fallback:
                        safe_cmd.append("--has-cheaper-fallback")
                    if eff_no_reduce_max_steps:
                        safe_cmd.append("--no-reduce-max-steps")
                    rc_train = _stream_cmd(safe_cmd, "STAGE_C_SFT_OOM_SAFE", log_fh, cwd=str(REPO_DIR))
                    if rc_train == 43:
                        rc_final = 43
                        write_stage_c_status(
                            STATUS_PATH,
                            status="FALLBACK_CHEAPER_GPU",
                            exit_code=43,
                            gcs_status_uri=gcs_status_uri,
                            canonical_gcs_status_uri=canonical_status_uri,
                            details={"run_name": eff_run_name, "reason": "5_step_forecast_exceeded_budget_oom_safe"},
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

            # 5b. For v2 (require_full_epochs_for_export=True), budget stop / <2 full epochs MUST
            # report INCOMPLETE (non-zero) and skip declaring export DONE.
            if eff_require_full_epochs:
                full_ok, full_reason = check_full_epochs_completed(
                    manifest, required_epochs=eff_target_epochs
                )
                if not full_ok:
                    rc_final = 2
                    write_stage_c_status(
                        STATUS_PATH,
                        status="INCOMPLETE",
                        exit_code=2,
                        gcs_status_uri=gcs_status_uri,
                        canonical_gcs_status_uri=canonical_status_uri,
                        details={
                            "run_name": eff_run_name,
                            "reason": full_reason,
                            "adapter_gcs_uri": adapter_gcs_uri,
                            "best_model_checkpoint": manifest.get("best_model_checkpoint"),
                            "best_eval_loss": manifest.get("best_eval_loss"),
                            "global_steps": manifest.get("global_steps"),
                            "planned_total_steps": manifest.get("planned_total_steps"),
                            "completed_epochs": manifest.get("completed_epochs"),
                            "target_epochs": eff_target_epochs,
                            "graceful_budget_stop_triggered": manifest.get("graceful_budget_stop_triggered"),
                        },
                        log_fh=log_fh,
                    )
                    status_written = True
                    return rc_final

            export_info: dict[str, Any] = {}
            if not args.skip_export:
                export_out_dir = Path(f"/content/export_{eff_run_name}")
                export_cmd = [
                    sys.executable,
                    str(REPO_DIR / "train" / "export_gguf.py"),
                    "--base-model",
                    str(manifest["base_model"]),
                    "--adapter-path",
                    str(adapter_dir),
                    "--run-name",
                    eff_run_name,
                    "--output-dir",
                    str(export_out_dir),
                    "--llama-cpp-dir",
                    "/content/llama.cpp",
                    "--outtype",
                    eff_export_outtype,
                    "--quant",
                    eff_export_quant,
                    "--gcs-uri",
                    export_gcs_uri,
                ]
                if eff_model_revision:
                    export_cmd.extend(["--model-revision", eff_model_revision])
                for stop_tok in eff_modelfile_stops:
                    export_cmd.extend(["--modelfile-stop", stop_tok])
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
                canonical_gcs_status_uri=canonical_status_uri,
                details={
                    "run_name": eff_run_name,
                    "adapter_gcs_uri": adapter_gcs_uri,
                    "export_gcs_uri": export_gcs_uri,
                    "best_model_checkpoint": manifest.get("best_model_checkpoint"),
                    "best_eval_loss": manifest.get("best_eval_loss"),
                    "stage_b_verified_sha256": hash_check["verified_sha256"],
                    "preflight": preflight_info,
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
                    canonical_gcs_status_uri=canonical_status_uri,
                    details={"run_name": eff_run_name, "error": status_error or "aborted"},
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
