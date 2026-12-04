#!/usr/bin/env python3
"""Merge LoRA adapter into BF16 base, convert & quantize to GGUF, and publish to GCS.

Pipeline steps:
1. Pull LoRA adapter from GCS if ``--adapter-path`` is a ``gs://`` URI.
2. Load BF16 base via ``AutoModelForMultimodalLM`` + ``PeftModel.from_pretrained``
   and merge weights with ``merge_and_unload()``.
3. Save merged BF16 HF checkpoint + canonical tokenizer snapshot bundle
   (``tokenizer.json``, ``tokenizer_config.json``, ``chat_template.jinja``).
4. Clone & build ``llama.cpp`` (``llama-quantize``) if missing on Colab/VM.
5. Run ``convert_hf_to_gguf.py`` -> ``llama-quantize`` (default ``Q4_K_M``).
6. Compute SHA-256 checksums, emit ``export_manifest.json``, ``SHA256SUMS.txt``, and an
   Ollama ``Modelfile`` aligned with B-12 native Gemma 4 GGUF detection (no ``RENDERER``/``PARSER``
   overrides, ``PARAMETER num_ctx 8192``, ``PARAMETER num_predict 1024``,
   ``PARAMETER draft_num_predict 0``, ``PARAMETER temperature 0.0``, ``PARAMETER top_p 1.0``).
7. Upload all export artifacts to
   ``gs://your-gcs-bucket/capri-gemma4-e4b/exports/<run_name>/``.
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
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_BASE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_GCS_EXPORT_PREFIX = "gs://your-gcs-bucket/capri-gemma4-e4b/exports"
DEFAULT_LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp.git"
TOKENIZER_SNAPSHOT_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
VALID_QUANTS = (
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q5_K_S",
    "Q6_K",
    "Q8_0",
    "IQ4_XS",
    "BF16",
    "F16",
)


@dataclass(frozen=True)
class ExportGGUFConfig:
    base_model: str
    adapter_path: str | None
    run_name: str
    output_dir: str
    llama_cpp_dir: str
    outtype: str
    quant: str
    gcs_uri: str
    keep_intermediate_gguf: bool
    skip_gcs_upload: bool
    dry_run: bool
    require_best_checkpoint: bool = True
    device_map: str = "auto"
    modelfile_stops: tuple[str, ...] = ()
    model_revision: str | None = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge LoRA into BF16 Gemma 4 E4B, convert to GGUF, quantize, and upload to GCS."
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Optional pinned Hugging Face revision SHA for base model & tokenizer during BF16 merge.",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Optional local path or gs:// URI to trained LoRA adapter directory. "
        "Omit to export the untuned base model directly (apples-to-apples baseline).",
    )
    parser.add_argument(
        "--run-name",
        default="capri-gemma4-e4b-v1",
        help="Run identifier used for GGUF filenames and GCS export subdirectory.",
    )
    parser.add_argument(
        "--output-dir",
        default="./outputs/export_gguf",
        help="Local working directory for merged HF model, GGUF, and bundle.",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        default="/content/llama.cpp",
        help="Path to llama.cpp checkout (cloned & built automatically if missing).",
    )
    parser.add_argument(
        "--outtype",
        default="bf16",
        choices=["bf16", "f16"],
        help="Intermediate unquantized GGUF precision (default: bf16).",
    )
    parser.add_argument(
        "--quant",
        default="Q4_K_M",
        choices=list(VALID_QUANTS),
        help="Target llama-quantize format (default: Q4_K_M).",
    )
    parser.add_argument(
        "--gcs-uri",
        default=None,
        help="Override destination GCS export URI "
        f"(default: {DEFAULT_GCS_EXPORT_PREFIX}/<run_name>).",
    )
    parser.add_argument(
        "--keep-intermediate-gguf",
        action="store_true",
        help="Keep the large BF16/F16 intermediate GGUF file after quantization.",
    )
    parser.add_argument(
        "--skip-gcs-upload",
        action="store_true",
        help="Do not upload artifacts to GCS (local export only).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print planned export steps without GPU or llama.cpp.",
    )
    parser.add_argument(
        "--allow-unverified-checkpoint",
        action="store_true",
        help="Allow exporting an adapter without a confirmed best checkpoint & eval_loss in training_manifest.json.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Transformers device_map for base model load (default: auto; use 'cpu' for CPU tests).",
    )
    parser.add_argument(
        "--modelfile-stop",
        dest="modelfile_stops",
        action="append",
        default=None,
        help="Optional Ollama Modelfile stop token (repeatable, e.g. --modelfile-stop '<turn|>' --modelfile-stop '<eos>').",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> ExportGGUFConfig:
    args = build_parser().parse_args(argv)
    if not args.run_name.strip():
        raise ValueError("--run-name must not be empty")
    gcs_uri = (
        args.gcs_uri.rstrip("/")
        if args.gcs_uri
        else f"{DEFAULT_GCS_EXPORT_PREFIX}/{args.run_name}"
    )
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"--gcs-uri must start with gs://, got {gcs_uri}")

    return ExportGGUFConfig(
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        run_name=args.run_name,
        output_dir=args.output_dir,
        llama_cpp_dir=args.llama_cpp_dir,
        outtype=args.outtype,
        quant=args.quant,
        gcs_uri=gcs_uri,
        keep_intermediate_gguf=args.keep_intermediate_gguf,
        skip_gcs_upload=args.skip_gcs_upload,
        dry_run=args.dry_run,
        require_best_checkpoint=not args.allow_unverified_checkpoint,
        device_map=args.device_map,
        modelfile_stops=tuple(s for s in (args.modelfile_stops or []) if str(s)),
        model_revision=(str(args.model_revision).strip() or None) if args.model_revision else None,
    )


def validate_adapter_for_export(
    adapter_dir: Path,
    *,
    require_best_checkpoint: bool = True,
    require_checkpoint_path_exists: bool = True,
) -> dict[str, Any]:
    """Fail-closed gate verifying adapter directory + confirmed best checkpoint & eval_loss."""
    manifest_path = adapter_dir / "training_manifest.json"
    if not manifest_path.is_file():
        if require_best_checkpoint:
            raise ValueError(
                f"Refusing to export adapter without training_manifest.json at {manifest_path}"
            )
        return {}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if require_best_checkpoint:
        if not manifest.get("lm_only_lora_verified"):
            errors.append("missing_lm_only_lora_verified")
        best_ckpt = manifest.get("best_model_checkpoint")
        if not isinstance(best_ckpt, str) or not best_ckpt.strip():
            errors.append("missing_best_model_checkpoint")
        elif require_checkpoint_path_exists and not Path(best_ckpt).exists():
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
        raise ValueError(
            "Refusing to export unverified adapter checkpoint (fail-closed): "
            + ", ".join(errors)
        )
    return manifest


def gcs_cp(src: str, dst: str, recursive: bool = False) -> None:
    if shutil.which("gcloud"):
        cmd = ["gcloud", "storage", "cp"]
        if recursive:
            cmd.append("--recursive")
        cmd.extend([src, dst])
    elif shutil.which("gsutil"):
        cmd = ["gsutil", "-m", "cp"]
        if recursive:
            cmd.append("-r")
        cmd.extend([src, dst])
    else:
        raise RuntimeError("Neither `gcloud` nor `gsutil` is available on PATH.")
    subprocess.run(cmd, check=True)


def gcs_upload_dir_contents(local_dir: Path, gcs_dest_uri: str) -> None:
    """Upload all entries inside ``local_dir`` to ``gcs_dest_uri/`` without nesting on re-runs."""
    base_dest = gcs_dest_uri.rstrip("/")
    for entry in sorted(local_dir.iterdir()):
        if entry.is_dir():
            gcs_upload_dir_contents(entry, f"{base_dest}/{entry.name}")
        else:
            gcs_cp(str(entry), f"{base_dest}/{entry.name}", recursive=False)


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def render_ollama_modelfile(
    gguf_filename: str,
    *,
    num_ctx: int = 8192,
    num_predict: int = 1024,
    draft_num_predict: int = 0,
    temperature: float = 0.0,
    top_p: float = 1.0,
    stops: Sequence[str] | None = None,
) -> str:
    """Generate a B-12-compatible Ollama Modelfile for Gemma 4 E4B.

    Preserves Ollama's native Gemma 4 GGUF detection by omitting RENDERER, PARSER,
    and TEMPLATE overrides (aligned with ``scripts/import_to_ollama.py``).
    """
    lines = [
        f"FROM ./{gguf_filename}",
        f"PARAMETER num_ctx {num_ctx}",
        f"PARAMETER num_predict {num_predict}",
        f"PARAMETER draft_num_predict {draft_num_predict}",
        f"PARAMETER temperature {temperature}",
        f"PARAMETER top_p {top_p}",
    ]
    for tok in stops or ():
        if "\n" in tok or "\r" in tok:
            raise ValueError(f"Modelfile stop token must not contain newlines: {tok!r}")
        lines.append(f'PARAMETER stop "{tok}"')
    return "\n".join(lines) + "\n"


def build_tokenizer_bundle(merged_dir: Path, bundle_dir: Path) -> dict[str, str]:
    """Copy pinned tokenizer snapshot files and return ``{filename: sha256}``."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}

    # Extract chat_template.jinja from tokenizer_config.json if processor didn't write a standalone file
    jinja_src = merged_dir / "chat_template.jinja"
    tok_cfg_src = merged_dir / "tokenizer_config.json"
    if not jinja_src.exists() and tok_cfg_src.exists():
        cfg_data = json.loads(tok_cfg_src.read_text(encoding="utf-8"))
        tpl = cfg_data.get("chat_template")
        if isinstance(tpl, str) and tpl.strip():
            jinja_src.write_text(tpl, encoding="utf-8")

    for fname in TOKENIZER_SNAPSHOT_FILES:
        src = merged_dir / fname
        if src.exists():
            dst = bundle_dir / fname
            shutil.copy2(src, dst)
            checksums[f"tokenizer/{fname}"] = compute_sha256(dst)
    return checksums


def ensure_llama_cpp(llama_cpp_dir: Path) -> tuple[Path, Path]:
    """Clone llama.cpp and compile ``llama-quantize`` if not already present."""
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        llama_cpp_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", DEFAULT_LLAMA_CPP_REPO, str(llama_cpp_dir)],
            check=True,
        )

    quantize_candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "llama-quantize",
        llama_cpp_dir / "llama-quantize",
    ]
    quantize_bin = next((p for p in quantize_candidates if p.exists()), None)
    if quantize_bin is None:
        build_dir = llama_cpp_dir / "build"
        subprocess.run(
            ["cmake", "-B", str(build_dir), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"],
            cwd=str(llama_cpp_dir),
            check=True,
        )
        jobs = str(max(1, os.cpu_count() or 4))
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "llama-quantize", "-j", jobs],
            cwd=str(llama_cpp_dir),
            check=True,
        )
        quantize_bin = next((p for p in quantize_candidates if p.exists()), None)
        if quantize_bin is None:
            raise RuntimeError(f"Failed to locate built llama-quantize in {llama_cpp_dir}")

    return convert_script, quantize_bin


def build_export_plan(cfg: ExportGGUFConfig) -> dict[str, Any]:
    out_dir = Path(cfg.output_dir)
    merged_dir = out_dir / "merged_bf16"
    bundle_dir = out_dir / "bundle"
    quant_slug = cfg.quant.lower()
    raw_gguf = out_dir / f"{cfg.run_name}-{cfg.outtype}.gguf"
    final_gguf = bundle_dir / f"{cfg.run_name}-{quant_slug}.gguf"
    return {
        "mode": "dry_run" if cfg.dry_run else "export",
        "stage": "export_gguf",
        "config": asdict(cfg),
        "paths": {
            "merged_bf16_dir": str(merged_dir),
            "intermediate_gguf": str(raw_gguf),
            "final_gguf": str(final_gguf),
            "tokenizer_bundle_dir": str(bundle_dir / "tokenizer"),
            "manifest": str(bundle_dir / "export_manifest.json"),
            "sha256sums": str(bundle_dir / "SHA256SUMS.txt"),
            "modelfile": str(bundle_dir / "Modelfile"),
            "gcs_destination": cfg.gcs_uri,
        },
        "tokenizer_snapshot_files": list(TOKENIZER_SNAPSHOT_FILES),
    }


def run_dry_run(cfg: ExportGGUFConfig) -> dict[str, Any]:
    plan = build_export_plan(cfg)
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return plan


def run_export(cfg: ExportGGUFConfig) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer

    t0 = time.monotonic()
    out_dir = Path(cfg.output_dir)
    merged_dir = out_dir / "merged_bf16"
    bundle_dir = out_dir / "bundle"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve adapter locally (pull from GCS if needed) and enforce confirmed best checkpoint
    adapter_local: Path | None = None
    adapter_pulled_from_gcs = False
    if cfg.adapter_path:
        if cfg.adapter_path.startswith("gs://"):
            adapter_pulled_from_gcs = True
            adapter_local = out_dir / "_adapter_download"
            adapter_local.mkdir(parents=True, exist_ok=True)
            gcs_cp(cfg.adapter_path.rstrip("/") + "/*", str(adapter_local), recursive=True)
        else:
            adapter_local = Path(cfg.adapter_path)
            if not adapter_local.exists():
                raise FileNotFoundError(f"Adapter path not found: {cfg.adapter_path}")
        validate_adapter_for_export(
            adapter_local,
            require_best_checkpoint=cfg.require_best_checkpoint,
            require_checkpoint_path_exists=not adapter_pulled_from_gcs,
        )

    # 2. Load BF16 base (+ merge LoRA when adapter_path is provided)
    hf_rev_kwargs: dict[str, Any] = {}
    if cfg.model_revision and not Path(cfg.base_model).exists():
        hf_rev_kwargs["revision"] = cfg.model_revision
    print(
        f"[EXPORT] Loading BF16 base model: {cfg.base_model} "
        f"(revision={cfg.model_revision}, device_map={cfg.device_map})"
    )
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, **hf_rev_kwargs}
    if cfg.device_map and cfg.device_map != "cpu":
        load_kwargs["device_map"] = cfg.device_map
    base_model = AutoModelForMultimodalLM.from_pretrained(
        cfg.base_model,
        **load_kwargs,
    )
    peft_model = None
    if adapter_local is not None:
        print(f"[EXPORT] Merging LoRA adapter from: {adapter_local}")
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_local))
        merged_model = peft_model.merge_and_unload()
    else:
        print("[EXPORT] Exporting untuned base model (no LoRA adapter)")
        merged_model = base_model

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)

    proc_src = (
        str(adapter_local)
        if adapter_local is not None and (adapter_local / "tokenizer.json").exists()
        else cfg.base_model
    )
    try:
        proc_rev = hf_rev_kwargs if proc_src == cfg.base_model else {}
        processor = AutoProcessor.from_pretrained(proc_src, **proc_rev)
    except OSError:
        try:
            processor = AutoProcessor.from_pretrained(cfg.base_model, **hf_rev_kwargs)
        except OSError:
            processor = AutoTokenizer.from_pretrained(proc_src, **(hf_rev_kwargs if proc_src == cfg.base_model else {}))
    processor.save_pretrained(str(merged_dir))
    # Preserve canonical chat_template.jinja if tokenizer.save_pretrained omits standalone file
    for src_dir in (adapter_local, Path(cfg.base_model)):
        if src_dir is not None and (src_dir / "chat_template.jinja").is_file() and not (merged_dir / "chat_template.jinja").is_file():
            shutil.copy2(src_dir / "chat_template.jinja", merged_dir / "chat_template.jinja")
            break

    # Free GPU RAM before running llama.cpp conversion/quantization
    del merged_model, peft_model, base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Ensure llama.cpp and convert -> quantize
    convert_script, quantize_bin = ensure_llama_cpp(Path(cfg.llama_cpp_dir))
    raw_gguf = out_dir / f"{cfg.run_name}-{cfg.outtype}.gguf"
    final_gguf = bundle_dir / f"{cfg.run_name}-{cfg.quant.lower()}.gguf"

    print(f"[EXPORT] Running convert_hf_to_gguf.py ({cfg.outtype}) -> {raw_gguf}")
    subprocess.run(
        [
            sys.executable,
            str(convert_script),
            str(merged_dir),
            "--outfile",
            str(raw_gguf),
            "--outtype",
            cfg.outtype,
        ],
        check=True,
    )

    if cfg.quant.upper() in {"BF16", "F16"} and cfg.quant.lower() == cfg.outtype:
        shutil.move(str(raw_gguf), str(final_gguf))
    else:
        print(f"[EXPORT] Running llama-quantize ({cfg.quant}) -> {final_gguf}")
        subprocess.run(
            [str(quantize_bin), str(raw_gguf), str(final_gguf), cfg.quant],
            check=True,
        )
        if not cfg.keep_intermediate_gguf and raw_gguf.exists():
            raw_gguf.unlink()

    # 4. Build tokenizer snapshot bundle + SHA-256 + Modelfile + manifest
    checksums: dict[str, str] = {}
    checksums[final_gguf.name] = compute_sha256(final_gguf)
    checksums.update(build_tokenizer_bundle(merged_dir, bundle_dir / "tokenizer"))

    modelfile_path = bundle_dir / "Modelfile"
    modelfile_path.write_text(
        render_ollama_modelfile(final_gguf.name, stops=cfg.modelfile_stops or None),
        encoding="utf-8",
    )
    checksums[modelfile_path.name] = compute_sha256(modelfile_path)

    sha_lines = [f"{digest}  {rel_path}" for rel_path, digest in sorted(checksums.items())]
    sha_text = "\n".join(sha_lines) + "\n"
    (bundle_dir / "SHA256SUMS.txt").write_text(sha_text, encoding="utf-8")
    (bundle_dir / "SHA256SUMS").write_text(sha_text, encoding="utf-8")

    elapsed = round(time.monotonic() - t0, 2)
    manifest = {
        "stage": "export_gguf",
        "run_name": cfg.run_name,
        "base_model": cfg.base_model,
        "model_revision": cfg.model_revision,
        "adapter_path": cfg.adapter_path,
        "quant": cfg.quant,
        "modelfile_stops": list(cfg.modelfile_stops),
        "gguf_file": final_gguf.name,
        "gguf_size_bytes": final_gguf.stat().st_size,
        "sha256": checksums,
        "gcs_uri": cfg.gcs_uri,
        "elapsed_seconds": elapsed,
    }
    (bundle_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Upload export bundle to GCS (explicit file targets prevent nested dirs on re-runs)
    if not cfg.skip_gcs_upload:
        print(f"[GCS] Uploading export bundle {bundle_dir} -> {cfg.gcs_uri}/")
        gcs_upload_dir_contents(bundle_dir, cfg.gcs_uri)

    return bundle_dir


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_args(argv)
    if cfg.dry_run:
        run_dry_run(cfg)
        return 0
    run_export(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
