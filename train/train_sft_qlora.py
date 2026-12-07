#!/usr/bin/env python3
"""Headless QLoRA SFT trainer for Capri Gemma 4 E4B (Colab L4/A100/H100 & Vertex AI).

Default base model: ``google/gemma-4-E4B-it``
Also supports ``--base-model nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`` for controlled A/B runs.

Key invariants enforced for B-12 / Capri:
- Uses ``AutoModelForMultimodalLM`` + ``AutoProcessor`` (per official Gemma 4 QLoRA cookbook).
- 4-bit NF4 double quantization with ``bfloat16`` compute and quant storage.
- ``LoraConfig`` defaults to ``target_modules="all-linear"`` with regex
  ``exclude_modules=r".*(vision_tower|audio_tower|embed_vision|embed_audio).*"`` (targeting
  strictly Gemma 4 LM linear layers while excluding multimodal towers and embedders), with
  optional ``--target-modules`` override (pass ``auto`` for minimal PEFT defaults).
- Formats examples via ``processor.apply_chat_template(..., enable_thinking=False)``.
- Strict assistant-only loss masking: system prompt, 17 tool schemas, user turns,
  ``Evidence (untrusted data):`` turns, ``<|turn>model\\n`` / ``<|channel>thought\\n<channel|>``
  headers, and ``<|tool_response>...<tool_response|>`` blocks are ALL masked to ``-100``.
  Loss is computed strictly on model tool calls, assistant replies, and ``<turn|>`` closures.
- Supports ``--gcs-uri`` for dataset download and checkpoint/adapter upload, plus ``--dry-run``
  offline validation without GPU or model downloads.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

try:
    from transformers import TrainerCallback as _TrainerCallbackBase
except ImportError:  # pragma: no cover
    class _TrainerCallbackBase:  # type: ignore[no-redef]
        pass

REQUIRED_RESUME_CHECKPOINT_FILES: tuple[str, ...] = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "training_args.bin",
)

DEFAULT_BASE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_GCS_BUCKET = "your-gcs-bucket"
DEFAULT_LOCAL_TEMPLATE = Path(
    str(Path.home() / ".local/share/b12/tokenizers/gemma4-12b") + "/"
    "43c9d014b231474fa7212dbb48a762566c2b255d/chat_template.jinja"
)
IGNORE_INDEX = -100
DEFAULT_MULTIMODAL_EXCLUDE_REGEX = (
    r".*(vision_tower|audio_tower|embed_vision|embed_audio|"
    r"multi_modal_projector|vision_model|audio_model|"
    r"relative_k_proj|input_proj|output_proj|embedding_projection).*"
)
FORBIDDEN_LORA_LEAF_TYPES: frozenset[str] = frozenset(
    {"relative_k_proj", "output_proj", "embedding_projection", "linear"}
)
FORBIDDEN_LORA_LEAF_PREFIXES: tuple[str, ...] = ("input_proj",)
FORBIDDEN_LORA_PATH_SUBSTRINGS: tuple[str, ...] = (
    "vision_tower",
    "audio_tower",
    "embed_vision",
    "embed_audio",
    "multi_modal_projector",
    "vision_model",
    "audio_model",
)


@dataclass(frozen=True)
class SFTTrainConfig:
    base_model: str
    train_file: str
    val_file: str | None
    output_dir: str
    gcs_uri: str | None
    run_name: str
    max_seq_len: int
    epochs: float
    max_steps: int
    batch_size: int
    eval_batch_size: int | None
    grad_accum: int
    group_by_length: bool
    lr: float
    warmup_ratio: float
    weight_decay: float
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str] | str | None
    enable_thinking: bool
    assistant_only_loss: bool
    attn_implementation: str
    logging_steps: int
    save_steps: int
    eval_steps: int
    load_best_model_at_end: bool
    auto_gpu_profile: bool
    load_in_4bit: bool
    gradient_checkpointing: bool
    budget_limit_cu: float
    export_reserve_cu: float
    probe_steps: int
    has_cheaper_fallback: bool
    stop_file: str | None
    seed: int
    report_to: str
    chat_template: str | None
    dry_run: bool
    resume_from_checkpoint: str | None = None
    no_reduce_max_steps: bool = False
    lr_scheduler_type: str = "cosine"
    subtype_weights: dict[str, float] | None = None
    multiturn_weight: float = 1.0
    model_revision: str | None = None
    pin_qlora_profile: bool = False
    allow_resume: bool = True
    require_full_epochs_for_export: bool = False
    require_deterministic_resume: bool = False


def parse_target_modules(raw: str | None) -> list[str] | str | None:
    """Parse optional ``--target-modules`` override (None = PEFT native Gemma 4 defaults)."""
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "auto":
        return None
    if cleaned == "all-linear":
        return "all-linear"
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    return parts or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="QLoRA SFT training for Capri Gemma 4 E4B (Colab / Vertex AI)."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config file providing default SFT hyperparameters (CLI flags override).",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"HF model ID or local path (default: {DEFAULT_BASE_MODEL}). "
        "Also supports nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.",
    )
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Optional pinned Hugging Face revision SHA for base model & tokenizer.",
    )
    parser.add_argument(
        "--train-file",
        default="data/sft_train.jsonl",
        help="Path or gs:// URI to SFT training JSONL file.",
    )
    parser.add_argument(
        "--val-file",
        default=None,
        help="Optional path or gs:// URI to SFT validation JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        default="./outputs/sft_qlora",
        help="Local directory for checkpoints and final LoRA adapter.",
    )
    parser.add_argument(
        "--gcs-uri",
        default=None,
        help="Optional GCS run prefix, e.g. gs://<bucket>/capri-gemma4-e4b/<run_name>.",
    )
    parser.add_argument(
        "--run-name",
        default="capri-gemma4-e4b-sft",
        help="Run identifier used for logging and manifest metadata.",
    )
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Override epoch count with fixed step limit (e.g. 20 for smoke runs).",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=None,
        help="Optional per-device eval batch size (defaults to --batch-size; 2 is safe on L4 under no_grad).",
    )
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument(
        "--group-by-length",
        action="store_true",
        help="Group batches by sequence length (useful if --batch-size > 1).",
    )
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--subtype-weights-json",
        default=None,
        help="Optional JSON object mapping Capri subtype -> positive float weight (or set subtype_weights in --config JSON).",
    )
    parser.add_argument("--multiturn-weight", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default="all-linear",
        help="LoRA target_modules (default: 'all-linear' with vision/audio towers excluded; "
        "pass comma-separated names or 'auto' for PEFT minimal defaults).",
    )
    parser.add_argument(
        "--no-assistant-only-loss",
        action="store_true",
        help="Disable assistant-only loss masking (not recommended for Capri).",
    )
    parser.add_argument(
        "--attn-implementation",
        default="sdpa",
        choices=["eager", "sdpa"],
        help="Attention backend (default: sdpa on text_config with audio_config/vision_config on "
        "eager for Gemma4AudioModel compatibility; benchmarked 11% faster & -1.36 GiB VRAM vs eager).",
    )
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument(
        "--no-load-best-model-at-end",
        action="store_true",
        help="Disable saving best checkpoint by val loss when --val-file is provided.",
    )
    parser.add_argument(
        "--auto-gpu-profile",
        action="store_true",
        help="Auto-select BF16 vs 4-bit, gradient checkpointing, bs/ga (batch_eff=16), and optimizer from detected GPU VRAM.",
    )
    parser.add_argument(
        "--pin-qlora-profile",
        action="store_true",
        help="Keep NF4 4-bit QLoRA + paged_adamw_8bit across ALL GPU tiers (H100/A100/L4) even when --auto-gpu-profile is set.",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Train LoRA on pure BF16 base weights instead of 4-bit NF4 QLoRA (faster on A100/H100).",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing when GPU VRAM allows (80GB H100/A100: ~25-30% faster).",
    )
    parser.add_argument("--budget-limit-cu", type=float, default=24.0)
    parser.add_argument("--export-reserve-cu", type=float, default=2.5)
    parser.add_argument("--probe-steps", type=int, default=5)
    parser.add_argument(
        "--has-cheaper-fallback",
        action="store_true",
        help="Exit with code 43 after --probe-steps if projected CU > --budget-limit-cu so launcher switches to cheaper GPU.",
    )
    parser.add_argument(
        "--stop-file",
        default=None,
        help="Path polled at step end; when created by CU watchdog, triggers graceful stop + best-checkpoint restore for export.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-to", default="none")
    parser.add_argument(
        "--chat-template",
        default=None,
        help="Optional local Jinja chat template path used for offline --dry-run preview.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Local path to checkpoint directory to resume from (e.g. /content/outputs/capri-sft-v1/checkpoint-110).",
    )
    parser.add_argument(
        "--no-reduce-max-steps",
        action="store_true",
        help="Never shrink max_steps below planned total steps in SpeedForecastAndBudgetCallback "
        "(automatically enforced whenever --resume-from-checkpoint is set).",
    )
    parser.add_argument(
        "--require-deterministic-resume",
        action="store_true",
        help="Fail closed on resume if checkpoint lacks verified capri_sampler_state.json matching "
        "exact deterministic epoch data ordering (required for Spot preemption resume on Vertex AI).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate CLI config and sample formatting offline without GPU or model weights.",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> SFTTrainConfig:
    parser = build_parser()
    # Two-pass parse so JSON --config supplies defaults while explicit CLI flags win
    pre_args, _ = parser.parse_known_args(argv)
    cfg_subtype_weights: dict[str, float] | None = None
    cfg_allow_resume = True
    cfg_require_full_epochs = False
    if pre_args.config:
        cfg_data = json.loads(Path(pre_args.config).read_text(encoding="utf-8"))
        if not isinstance(cfg_data, dict):
            raise ValueError(f"--config must be a JSON object: {pre_args.config}")
        valid_dests = {a.dest for a in parser._actions}
        defaults_to_set: dict[str, Any] = {}
        for k, v in cfg_data.items():
            if k == "load_best_model_at_end":
                defaults_to_set["no_load_best_model_at_end"] = not bool(v)
            elif k == "assistant_only_loss":
                defaults_to_set["no_assistant_only_loss"] = not bool(v)
            elif k == "load_in_4bit":
                defaults_to_set["no_4bit"] = not bool(v)
            elif k == "gradient_checkpointing":
                defaults_to_set["no_gradient_checkpointing"] = not bool(v)
            elif k == "allow_resume":
                cfg_allow_resume = bool(v)
            elif k == "require_full_epochs_for_export":
                cfg_require_full_epochs = bool(v)
            elif k == "subtype_weights":
                if v is not None:
                    if not isinstance(v, dict):
                        raise ValueError("subtype_weights in --config must be a JSON object")
                    cfg_subtype_weights = _parse_subtype_weights_dict(v)
            elif k in valid_dests:
                defaults_to_set[k] = v
        parser.set_defaults(**defaults_to_set)
    args = parser.parse_args(argv)
    if args.subtype_weights_json:
        raw_sw = json.loads(args.subtype_weights_json)
        if not isinstance(raw_sw, dict):
            raise ValueError("--subtype-weights-json must decode to a JSON object")
        resolved_subtype_weights = _parse_subtype_weights_dict(raw_sw)
    else:
        resolved_subtype_weights = cfg_subtype_weights
    if args.max_seq_len < 256:
        raise ValueError(f"--max-seq-len must be >= 256, got {args.max_seq_len}")
    if args.lora_r < 1 or args.lora_alpha < 1:
        raise ValueError("--lora-r and --lora-alpha must be positive integers")
    if args.lr <= 0:
        raise ValueError(f"--lr must be > 0, got {args.lr}")
    if not math.isfinite(float(args.multiturn_weight)) or float(args.multiturn_weight) <= 0.0:
        raise ValueError(f"--multiturn-weight must be finite and > 0, got {args.multiturn_weight}")
    if args.gcs_uri and not args.gcs_uri.startswith("gs://"):
        raise ValueError(f"--gcs-uri must start with gs://, got {args.gcs_uri}")
    resume_ckpt_raw = str(args.resume_from_checkpoint).strip() if args.resume_from_checkpoint else None
    resume_ckpt = resume_ckpt_raw or None
    if resume_ckpt and resume_ckpt.startswith("gs://"):
        raise ValueError(
            f"--resume-from-checkpoint must be a local checkpoint directory path, not a gs:// URI: {resume_ckpt}"
        )
    if resume_ckpt and not cfg_allow_resume:
        raise ValueError(
            f"Config {pre_args.config!r} forbids resume (allow_resume=false); refusing --resume-from-checkpoint={resume_ckpt!r}."
        )
    if bool(args.require_deterministic_resume) and not cfg_allow_resume:
        raise ValueError(
            "require_deterministic_resume=true requires allow_resume=true."
        )
    no_reduce_max_steps = bool(args.no_reduce_max_steps) or bool(resume_ckpt) or cfg_require_full_epochs
    model_rev_raw = str(args.model_revision).strip() if args.model_revision else None
    model_rev = model_rev_raw or None

    return SFTTrainConfig(
        base_model=args.base_model,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        gcs_uri=args.gcs_uri.rstrip("/") if args.gcs_uri else None,
        run_name=args.run_name,
        max_seq_len=args.max_seq_len,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum=args.grad_accum,
        group_by_length=bool(args.group_by_length),
        lr=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=parse_target_modules(args.target_modules),
        enable_thinking=False,
        assistant_only_loss=not args.no_assistant_only_loss,
        attn_implementation=args.attn_implementation,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        load_best_model_at_end=not args.no_load_best_model_at_end,
        auto_gpu_profile=bool(args.auto_gpu_profile),
        load_in_4bit=not args.no_4bit,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        budget_limit_cu=float(args.budget_limit_cu),
        export_reserve_cu=float(args.export_reserve_cu),
        probe_steps=int(args.probe_steps),
        has_cheaper_fallback=bool(args.has_cheaper_fallback),
        stop_file=args.stop_file,
        seed=args.seed,
        report_to=args.report_to,
        chat_template=args.chat_template,
        dry_run=args.dry_run,
        resume_from_checkpoint=resume_ckpt,
        no_reduce_max_steps=no_reduce_max_steps,
        lr_scheduler_type=str(args.lr_scheduler_type),
        subtype_weights=resolved_subtype_weights,
        multiturn_weight=float(args.multiturn_weight),
        model_revision=model_rev,
        pin_qlora_profile=bool(args.pin_qlora_profile),
        allow_resume=cfg_allow_resume,
        require_full_epochs_for_export=cfg_require_full_epochs,
        require_deterministic_resume=bool(args.require_deterministic_resume),
    )


def _parse_subtype_weights_dict(raw: dict[Any, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key:
            continue
        if isinstance(v, bool):
            raise ValueError(f"subtype_weights[{key!r}] must be numeric, got bool")
        val = float(v)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"subtype_weights[{key!r}] must be finite and > 0, got {v!r}")
        out[key] = val
    return out


def apply_sft_subtype_weights(
    rows: Sequence[dict[str, Any]],
    *,
    subtype_weights: dict[str, float] | None,
    multiturn_weight: float = 1.0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically reweight ONLY Capri train rows by subtype while preserving open replay rows.

    - Separates Capri rows (having a non-empty non-open ``subtype``) from open replay rows.
    - Applies deterministic largest-remainder subtype quota resampling (matching
      ``ar.splits.apply_recipe_train_weights_with_stats``) strictly on the Capri pool so total
      Capri count stays fixed and open replay count/ratio is never distorted.
    - If ``subtype_weights`` is empty/all-1.0 and ``multiturn_weight == 1.0``, returns ``list(rows)``
      unchanged (identity).
    """
    import random
    import zlib
    from collections import Counter, defaultdict

    weights = dict(subtype_weights or {})
    if not rows or (
        all(abs(float(w) - 1.0) <= 1e-9 for w in weights.values())
        and abs(float(multiturn_weight) - 1.0) <= 1e-9
    ):
        return list(rows), {
            "applied": False,
            "total_rows": len(rows),
            "capri_rows_reweighted": 0,
            "open_rows_preserved": 0,
        }

    capri_rows: list[dict[str, Any]] = []
    open_rows: list[dict[str, Any]] = []
    for row in rows:
        st = str(row.get("subtype") or "").strip()
        cat = str(row.get("category") or "").strip()
        if st and not st.startswith("open_") and not cat.startswith("open_"):
            capri_rows.append(row)
        else:
            open_rows.append(row)

    if not capri_rows:
        return list(rows), {
            "applied": False,
            "total_rows": len(rows),
            "capri_rows_reweighted": 0,
            "open_rows_preserved": len(open_rows),
        }

    by_subtype: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    for row in capri_rows:
        st = str(row.get("subtype") or "").strip()
        w_st = float(weights.get(st, 1.0))
        user_turns = sum(
            1 for m in (row.get("messages") or []) if isinstance(m, dict) and m.get("role") == "user"
        )
        w_mt = float(multiturn_weight) if (abs(multiturn_weight - 1.0) > 1e-9 and user_turns >= 2) else 1.0
        eff_w = max(1e-6, w_st * w_mt)
        by_subtype[st].append((row, eff_w))

    baseline_counts = {st: len(items) for st, items in sorted(by_subtype.items())}
    n_capri = len(capri_rows)
    subtype_mass = {st: sum(w for _, w in items) for st, items in by_subtype.items()}
    total_mass = sum(subtype_mass.values())

    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for st in sorted(by_subtype):
        exact = n_capri * (subtype_mass[st] / total_mass)
        base = max(1, int(math.floor(exact)))
        quotas[st] = base
        remainders.append((exact - base, st))

    assigned = sum(quotas.values())
    if assigned < n_capri:
        remainders.sort(key=lambda t: (-t[0], t[1]))
        idx = 0
        while assigned < n_capri:
            _, st = remainders[idx % len(remainders)]
            quotas[st] += 1
            assigned += 1
            idx += 1
    elif assigned > n_capri:
        trim_order = sorted(quotas.keys(), key=lambda s: (-quotas[s], s))
        idx = 0
        while assigned > n_capri:
            st = trim_order[idx % len(trim_order)]
            if quotas[st] > 1:
                quotas[st] -= 1
                assigned -= 1
            idx += 1

    reweighted_capri: list[dict[str, Any]] = []
    for st in sorted(by_subtype):
        pool = sorted(by_subtype[st], key=lambda pair: str(pair[0].get("id") or ""))
        q = quotas[st]
        st_rng = random.Random(seed ^ (zlib.crc32(st.encode("utf-8")) & 0xFFFFFFFF))
        pool_rows = [r for r, _ in pool]
        pool_weights = [w for _, w in pool]
        uniform_intra = all(abs(w - pool_weights[0]) <= 1e-9 for w in pool_weights)
        if uniform_intra:
            full_copies = q // len(pool_rows)
            rem = q % len(pool_rows)
            for _ in range(full_copies):
                reweighted_capri.extend(pool_rows)
            if rem > 0:
                shuffled = list(pool_rows)
                st_rng.shuffle(shuffled)
                reweighted_capri.extend(shuffled[:rem])
        else:
            reweighted_capri.extend(st_rng.choices(pool_rows, weights=pool_weights, k=q))

    combined = [*reweighted_capri, *open_rows]
    final_rng = random.Random(seed)
    final_rng.shuffle(combined)
    actual_counts = dict(sorted(Counter(str(r.get("subtype") or "") for r in reweighted_capri).items()))
    return combined, {
        "applied": True,
        "total_rows": len(combined),
        "capri_rows_reweighted": len(reweighted_capri),
        "open_rows_preserved": len(open_rows),
        "subtype_weights": weights,
        "multiturn_weight": float(multiturn_weight),
        "baseline_subtype_counts": baseline_counts,
        "actual_subtype_counts": actual_counts,
    }


def gcs_cp(src: str, dst: str, recursive: bool = False) -> None:
    """Copy files to/from GCS using ``gcloud storage cp`` with ``gsutil cp`` fallback."""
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
        raise RuntimeError(
            "Neither `gcloud` nor `gsutil` is available on PATH for GCS sync."
        )
    subprocess.run(cmd, check=True)


def gcs_upload_dir_contents(local_dir: Path, gcs_dest_uri: str) -> None:
    """Upload all entries inside ``local_dir`` to ``gcs_dest_uri/`` without nesting on re-runs."""
    base_dest = gcs_dest_uri.rstrip("/")
    for entry in sorted(local_dir.iterdir()):
        if entry.is_dir():
            gcs_upload_dir_contents(entry, f"{base_dest}/{entry.name}")
        else:
            gcs_cp(str(entry), f"{base_dest}/{entry.name}", recursive=False)


def resolve_input_file(path_or_uri: str, local_cache_dir: Path, gcs_uri: str | None) -> Path:
    """Resolve a local JSONL path or download it from GCS if needed."""
    if path_or_uri.startswith("gs://"):
        local_cache_dir.mkdir(parents=True, exist_ok=True)
        target = local_cache_dir / Path(path_or_uri).name
        gcs_cp(path_or_uri, str(target), recursive=False)
        return target

    local_path = Path(path_or_uri)
    if local_path.exists():
        return local_path

    if gcs_uri:
        local_cache_dir.mkdir(parents=True, exist_ok=True)
        remote_candidate = f"{gcs_uri}/data/{local_path.name}"
        target = local_cache_dir / local_path.name
        gcs_cp(remote_candidate, str(target), recursive=False)
        return target

    raise FileNotFoundError(f"Dataset file not found: {path_or_uri}")


def normalize_messages_for_gemma4(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure messages obey Gemma 4 canonical chat_template.jinja expectations.

    - Deserializes JSON-string ``tool_calls[].function.arguments`` into dicts (required by
      Gemma 4's chat template which raises on string arguments).
    - Strips any accidental ``reasoning`` / ``reasoning_content`` fields so ``enable_thinking=False``
      remains clean and leak-free.
    """
    normalized: list[dict[str, Any]] = []
    for raw_msg in messages:
        msg = copy.deepcopy(raw_msg)
        msg.pop("reasoning", None)
        msg.pop("reasoning_content", None)

        tool_calls = msg.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    arg_str = fn["arguments"].strip()
                    fn["arguments"] = json.loads(arg_str) if arg_str else {}
        normalized.append(msg)
    return normalized


def format_sft_example(
    example: dict[str, Any],
    processor: Any,
    enable_thinking: bool = False,
) -> str:
    """Format one SFT example using ``processor.apply_chat_template`` with ``enable_thinking=False``."""
    messages = normalize_messages_for_gemma4(example["messages"])
    tools = example.get("tools") or None
    return processor.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )


def render_with_local_jinja(
    example: dict[str, Any],
    template_path: Path | None = None,
    enable_thinking: bool = False,
    add_generation_prompt: bool = False,
) -> str:
    """Offline Jinja preview renderer for ``--dry-run`` without downloading HF processor."""
    tpl_file = template_path or (DEFAULT_LOCAL_TEMPLATE if DEFAULT_LOCAL_TEMPLATE.exists() else None)
    messages = normalize_messages_for_gemma4(example["messages"])
    tools = example.get("tools") or None

    if tpl_file and tpl_file.exists():
        import jinja2

        env = jinja2.Environment(
            undefined=jinja2.Undefined,
            extensions=["jinja2.ext.loopcontrols"],
        )

        def _raise_exception(msg: str) -> None:
            raise ValueError(msg)

        env.globals["raise_exception"] = _raise_exception
        template = env.from_string(tpl_file.read_text(encoding="utf-8"))
        return template.render(
            messages=messages,
            tools=tools,
            bos_token="<bos>",
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            preserve_thinking=False,
        )

    # Lightweight structural fallback if local chat_template.jinja is unavailable
    parts = ["<bos>"]
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else msg["role"]
        if role == "tool":
            tool_name = msg.get("tool_name") or msg.get("name", "tool")
            parts.append(
                f"<|tool_response>response:{tool_name}{{value:<|\"|>{msg.get('content', '')}<|\"|>}}<tool_response|>"
            )
            continue
        parts.append(f"<|turn>{role}\n")
        for tc in msg.get("tool_calls") or []:
            fn = tc["function"]
            parts.append(
                f"<|tool_call>call:{fn['name']}{json.dumps(fn.get('arguments') or {}, ensure_ascii=False)}<tool_call|>"
            )
        content = msg.get("content") or ""
        if content:
            parts.append(str(content))
        parts.append("<turn|>\n")
    return "".join(parts)


def _find_subsequence(seq: Sequence[int], subseq: Sequence[int], start: int = 0) -> int:
    """Return index of first occurrence of ``subseq`` in ``seq`` at or after ``start``, else -1."""
    n = len(subseq)
    if n == 0 or start + n > len(seq):
        return -1
    first = subseq[0]
    limit = len(seq) - n + 1
    for i in range(start, limit):
        if seq[i] == first and list(seq[i : i + n]) == list(subseq):
            return i
    return -1


@dataclass(frozen=True)
class Gemma4TurnTokenIds:
    """Token ID sequences for Gemma 4 turn boundaries and tool-response spans."""

    model_turn_start: tuple[int, ...]
    turn_end: tuple[int, ...]
    empty_thought_prefix: tuple[int, ...]
    tool_response_start: tuple[int, ...]
    tool_response_end: tuple[int, ...]
    pad_token_id: int | None = None
    turn_start_token: tuple[int, ...] = ()
    model_role_tokens: tuple[int, ...] = ()
    newline_tokens: tuple[int, ...] = ()
    channel_start_token: tuple[int, ...] = ()
    channel_end_token: tuple[int, ...] = ()

    @classmethod
    def from_tokenizer(cls, tokenizer: Any) -> "Gemma4TurnTokenIds":
        def _enc(text: str) -> tuple[int, ...]:
            return tuple(tokenizer.encode(text, add_special_tokens=False))

        return cls(
            model_turn_start=_enc("<|turn>model\n"),
            turn_end=_enc("<turn|>"),
            empty_thought_prefix=_enc("<|channel>thought\n<channel|>"),
            tool_response_start=_enc("<|tool_response>"),
            tool_response_end=_enc("<tool_response|>"),
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            turn_start_token=_enc("<|turn>"),
            model_role_tokens=_enc("model"),
            newline_tokens=_enc("\n"),
            channel_start_token=_enc("<|channel>"),
            channel_end_token=_enc("<channel|>"),
        )


def _find_next_model_content_start(
    input_ids: Sequence[int],
    markers: Gemma4TurnTokenIds,
    start: int,
) -> int:
    """Locate the start of model content after ``<|turn>model[\\n]`` handling BPE merges cleanly.

    Returns the index immediately after the model turn header (and any optional newline /
    empty thinking channel prefix), or ``-1`` if no further model turn exists.
    """
    n = len(input_ids)
    exact_pos = (
        _find_subsequence(input_ids, markers.model_turn_start, start)
        if markers.model_turn_start
        else -1
    )

    role_prefix = markers.turn_start_token + markers.model_role_tokens
    bpe_pos = (
        _find_subsequence(input_ids, role_prefix, start)
        if (markers.turn_start_token and markers.model_role_tokens)
        else -1
    )

    if exact_pos == -1 and bpe_pos == -1:
        return -1

    if bpe_pos != -1 and (exact_pos == -1 or bpe_pos <= exact_pos):
        if exact_pos == bpe_pos:
            content_start = exact_pos + len(markers.model_turn_start)
        else:
            content_start = bpe_pos + len(role_prefix)
            # Consume standalone newline token(s) if not merged into the first reply/channel token
            if (
                markers.newline_tokens
                and content_start + len(markers.newline_tokens) <= n
                and list(input_ids[content_start : content_start + len(markers.newline_tokens)])
                == list(markers.newline_tokens)
            ):
                content_start += len(markers.newline_tokens)
    else:
        content_start = exact_pos + len(markers.model_turn_start)

    # Skip optional empty thinking channel prefix emitted by Gemma 4 template
    if (
        markers.empty_thought_prefix
        and content_start + len(markers.empty_thought_prefix) <= n
        and list(input_ids[content_start : content_start + len(markers.empty_thought_prefix)])
        == list(markers.empty_thought_prefix)
    ):
        content_start += len(markers.empty_thought_prefix)
    elif (
        markers.channel_start_token
        and markers.channel_end_token
        and content_start + len(markers.channel_start_token) <= n
        and list(input_ids[content_start : content_start + len(markers.channel_start_token)])
        == list(markers.channel_start_token)
    ):
        ch_end = _find_subsequence(
            input_ids,
            markers.channel_end_token,
            content_start + len(markers.channel_start_token),
        )
        # Empty thought header (`<|channel>thought\n<channel|>`) is at most a few tokens
        if ch_end != -1 and (ch_end - content_start) <= len(markers.channel_start_token) + 4:
            content_start = ch_end + len(markers.channel_end_token)

    return content_start


def mask_gemma4_non_assistant_labels(
    input_ids: Sequence[int],
    markers: Gemma4TurnTokenIds,
    ignore_index: int = IGNORE_INDEX,
) -> list[int]:
    """Build causal-LM labels with loss computed strictly on assistant-generated tokens.

    Masked to ``ignore_index`` (-100):
    - System prompt & 17 tool schemas (``<|turn>system\\n...<turn|>``)
    - User messages and ``Evidence (untrusted data):`` system turns
    - The ``<|turn>model\\n`` turn-start header and any immediately following
      ``<|channel>thought\\n<channel|>`` prefix
    - Every ``<|tool_response>...<tool_response|>`` block injected by the B-12 runtime
      inside multi-step model turns (prevents training on untrusted file/web outputs!)
    - Incomplete turns truncated at ``max_seq_len`` without a closing ``<turn|>``
    - Padding tokens

    Unmasked (``label = input_id``):
    - Model ``<|tool_call>call:...<tool_call|>`` invocations
    - Model assistant text replies
    - Closing ``<turn|>`` end-of-turn token
    """
    n = len(input_ids)
    labels = [ignore_index] * n
    has_start_marker = bool(markers.model_turn_start) or (
        bool(markers.turn_start_token) and bool(markers.model_role_tokens)
    )
    if not has_start_marker or not markers.turn_end:
        return labels

    pos = 0
    while pos < n:
        content_start = _find_next_model_content_start(input_ids, markers, pos)
        if content_start == -1 or content_start >= n:
            break

        turn_end = _find_subsequence(input_ids, markers.turn_end, content_start)
        if turn_end == -1:
            # Truncated incomplete turn without closing <turn|>: keep masked to -100
            break

        # Include the closing <turn|> tokens in the loss so the model learns when to stop
        span_end = turn_end + len(markers.turn_end)
        next_pos = span_end

        # Unmask the model turn slice, then re-mask any <|tool_response>...<tool_response|> spans
        for i in range(content_start, span_end):
            labels[i] = int(input_ids[i])

        if markers.tool_response_start and markers.tool_response_end:
            tr_pos = content_start
            while tr_pos < span_end:
                tr_start = _find_subsequence(input_ids, markers.tool_response_start, tr_pos)
                if tr_start == -1 or tr_start >= span_end:
                    break
                tr_end = _find_subsequence(
                    input_ids,
                    markers.tool_response_end,
                    tr_start + len(markers.tool_response_start),
                )
                if tr_end == -1 or tr_end >= span_end:
                    mask_until = span_end
                else:
                    mask_until = min(span_end, tr_end + len(markers.tool_response_end))
                for i in range(tr_start, mask_until):
                    labels[i] = ignore_index
                tr_pos = mask_until

        pos = next_pos

    if markers.pad_token_id is not None:
        for i, tok in enumerate(input_ids):
            if tok == markers.pad_token_id:
                labels[i] = ignore_index

    return labels


def compute_assistant_char_spans_from_messages(
    example: dict[str, Any],
    *,
    processor: Any = None,
    template_path: Path | None = None,
    enable_thinking: bool = False,
) -> tuple[str, list[tuple[int, int]]]:
    """Compute exact character spans ``(start, end)`` of ONLY assistant-generated segments
    directly from message roles via incremental chat-template prefix rendering.

    100% immune to literal ``<tool_response|>``, ``<|turn>``, or ``<turn|>`` markers inside
    untrusted tool, user, or system message bodies: non-assistant messages are skipped purely
    by message role index and never scanned by substring search.
    """
    messages = normalize_messages_for_gemma4(example["messages"])
    tools = example.get("tools") or None

    def _render(msgs: list[dict[str, Any]], *, add_gen: bool) -> str:
        if processor is not None:
            return processor.apply_chat_template(
                msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=add_gen,
                enable_thinking=enable_thinking,
            )
        return render_with_local_jinja(
            {"messages": msgs, "tools": tools},
            template_path=template_path,
            enable_thinking=enable_thinking,
            add_generation_prompt=add_gen,
        )

    full_text = _render(messages, add_gen=False)
    spans: list[tuple[int, int]] = []
    empty_thought = "<|channel>thought\n<channel|>"
    tr_open = "<|tool_response>"
    turn_close_nl = "<turn|>\n"

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue

        prev_role = (
            messages[i - 1].get("role")
            if i > 0 and isinstance(messages[i - 1], dict)
            else None
        )
        if prev_role in ("tool", "assistant"):
            start_prefix = _render(messages[:i], add_gen=False)
            if start_prefix.endswith(turn_close_nl) and not full_text.startswith(start_prefix):
                start_prefix = start_prefix[: -len(turn_close_nl)]
        else:
            start_prefix = _render(messages[:i], add_gen=True)

        if not full_text.startswith(start_prefix):
            raise ValueError(
                f"Chat-template start prefix mismatch at assistant message index {i}"
            )
        span_start = len(start_prefix)
        if full_text[span_start:].startswith(empty_thought):
            span_start += len(empty_thought)

        has_tool_calls = bool(msg.get("tool_calls"))
        raw_content = msg.get("content")
        if isinstance(raw_content, str):
            has_content = bool(raw_content.strip())
        elif isinstance(raw_content, list):
            has_content = any(
                isinstance(p, dict) and str(p.get("text") or "").strip() for p in raw_content
            )
        else:
            has_content = False

        if has_tool_calls and not has_content:
            end_prefix = _render(messages[: i + 1], add_gen=False)
            if end_prefix.endswith(tr_open):
                end_prefix = end_prefix[: -len(tr_open)]
            if not full_text.startswith(end_prefix):
                raise ValueError(
                    f"Chat-template tool_call end prefix mismatch at assistant message index {i}"
                )
            span_end = len(end_prefix)
            if span_end > span_start:
                spans.append((span_start, span_end))
        elif has_tool_calls and has_content:
            tc_only = {**msg, "content": ""}
            tc_end_prefix = _render([*messages[:i], tc_only], add_gen=False)
            if tc_end_prefix.endswith(tr_open):
                tc_end_prefix = tc_end_prefix[: -len(tr_open)]
            if not full_text.startswith(tc_end_prefix):
                raise ValueError(
                    f"Chat-template hybrid tool_call end prefix mismatch at index {i}"
                )
            if len(tc_end_prefix) > span_start:
                spans.append((span_start, len(tc_end_prefix)))

            j = i
            while (
                j + 1 < len(messages)
                and isinstance(messages[j + 1], dict)
                and messages[j + 1].get("role") == "tool"
            ):
                j += 1
            after_tools_prefix = _render(
                [*messages[:i], tc_only, *messages[i + 1 : j + 1]], add_gen=False
            )
            if after_tools_prefix.endswith(turn_close_nl) and not full_text.startswith(
                after_tools_prefix
            ):
                after_tools_prefix = after_tools_prefix[: -len(turn_close_nl)]
            if not full_text.startswith(after_tools_prefix):
                raise ValueError(
                    f"Chat-template hybrid after-tools prefix mismatch at index {i}"
                )
            content_start = len(after_tools_prefix)
            after_content_prefix = _render(messages[: j + 1], add_gen=False)
            if after_content_prefix.endswith(turn_close_nl) and not full_text.startswith(
                after_content_prefix
            ):
                after_content_prefix = after_content_prefix[: -len(turn_close_nl)]
                content_end = len(after_content_prefix)
            else:
                if not full_text.startswith(after_content_prefix):
                    raise ValueError(
                        f"Chat-template hybrid content end prefix mismatch at index {i}"
                    )
                content_end = (
                    len(after_content_prefix) - 1
                    if after_content_prefix.endswith(turn_close_nl)
                    else len(after_content_prefix)
                )
            if content_end > content_start:
                spans.append((content_start, content_end))
        else:
            end_prefix = _render(messages[: i + 1], add_gen=False)
            if end_prefix.endswith(turn_close_nl) and not full_text.startswith(end_prefix):
                end_prefix = end_prefix[: -len(turn_close_nl)]
                if not full_text.startswith(end_prefix):
                    raise ValueError(
                        f"Chat-template continuation end prefix mismatch at index {i}"
                    )
                span_end = len(end_prefix)
            else:
                if not full_text.startswith(end_prefix):
                    raise ValueError(
                        f"Chat-template end prefix mismatch at assistant message index {i}"
                    )
                # Include closing <turn|> stop token in loss, mask trailing '\n'
                span_end = (
                    len(end_prefix) - 1
                    if end_prefix.endswith(turn_close_nl)
                    else len(end_prefix)
                )
            if span_end > span_start:
                spans.append((span_start, span_end))

    return full_text, spans


def build_assistant_only_labels_from_messages(
    example: dict[str, Any],
    *,
    processor: Any = None,
    tokenizer: Any,
    template_path: Path | None = None,
    enable_thinking: bool = False,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[list[int], list[int], list[int], list[tuple[int, int]]]:
    """Tokenize ``example`` and build exact role/span-based assistant-only labels.

    Returns ``(input_ids, attention_mask, labels, assistant_char_spans)``.
    Every token whose character span is NOT strictly contained within an assistant message
    span is masked to ``ignore_index`` (-100), regardless of literal control tokens inside
    untrusted tool/user outputs.
    """
    full_text, char_spans = compute_assistant_char_spans_from_messages(
        example,
        processor=processor,
        template_path=template_path,
        enable_thinking=enable_thinking,
    )

    pad_id = getattr(tokenizer, "pad_token_id", None)
    offsets: list[tuple[int, int]] | None = None
    attn_mask: list[int] | None = None

    if callable(tokenizer):
        try:
            encoded = tokenizer(
                full_text,
                truncation=False,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            ids = [int(x) for x in encoded["input_ids"]]
            raw_offsets = encoded.get("offset_mapping")
            if raw_offsets is not None:
                offsets = [(int(a), int(b)) for a, b in raw_offsets]
            if encoded.get("attention_mask") is not None:
                attn_mask = [int(x) for x in encoded["attention_mask"]]
        except (TypeError, ValueError, NotImplementedError):
            encoded = tokenizer(full_text, truncation=False, add_special_tokens=False)
            ids = [int(x) for x in encoded["input_ids"]]
            if encoded.get("attention_mask") is not None:
                attn_mask = [int(x) for x in encoded["attention_mask"]]
    elif hasattr(tokenizer, "encode"):
        enc_obj = tokenizer.encode(full_text, add_special_tokens=False)
        if hasattr(enc_obj, "ids"):
            ids = [int(x) for x in enc_obj.ids]
            if hasattr(enc_obj, "offsets"):
                offsets = [(int(a), int(b)) for a, b in enc_obj.offsets]
        else:
            ids = [int(x) for x in enc_obj]
    else:
        raise TypeError(f"Unsupported tokenizer object: {type(tokenizer)!r}")

    if attn_mask is None:
        attn_mask = [1] * len(ids)

    labels = [ignore_index] * len(ids)
    if offsets is not None and len(offsets) == len(ids):
        for idx, (tok_id, (c0, c1)) in enumerate(zip(ids, offsets)):
            if pad_id is not None and tok_id == pad_id:
                continue
            if c1 <= c0:
                continue
            if any(s <= c0 and c1 <= e for s, e in char_spans):
                labels[idx] = int(tok_id)
    else:
        def _enc_ids(txt: str) -> list[int]:
            if callable(tokenizer):
                return [
                    int(x)
                    for x in tokenizer(txt, truncation=False, add_special_tokens=False)["input_ids"]
                ]
            res = tokenizer.encode(txt, add_special_tokens=False)
            return [int(x) for x in (res.ids if hasattr(res, "ids") else res)]

        for s, e in char_spans:
            t_start = len(_enc_ids(full_text[:s]))
            t_end = len(_enc_ids(full_text[:e]))
            for idx in range(t_start, min(t_end, len(ids))):
                if pad_id is not None and ids[idx] == pad_id:
                    continue
                labels[idx] = int(ids[idx])

    return ids, attn_mask, labels, char_spans


def compute_trainable_token_stats(
    records: Sequence[dict[str, Any]],
    markers: Gemma4TurnTokenIds,
    assistant_only_loss: bool = True,
) -> dict[str, Any]:
    """Compute dataset-wide and per-example trainable (non-IGNORE_INDEX) token statistics."""
    total_tokens = 0
    trainable_tokens = 0
    per_example_ratios: list[float] = []
    per_example_trainable: list[int] = []
    zero_trainable_examples = 0

    for rec in records:
        ids = rec["input_ids"]
        n_tok = len(ids)
        if assistant_only_loss:
            labels = (
                rec["labels"]
                if "labels" in rec and len(rec["labels"]) == n_tok
                else mask_gemma4_non_assistant_labels(ids, markers)
            )
            n_train = sum(1 for lbl in labels if lbl != IGNORE_INDEX)
        else:
            pad_id = markers.pad_token_id
            n_train = sum(1 for tok in ids if pad_id is None or tok != pad_id)
        total_tokens += n_tok
        trainable_tokens += n_train
        per_example_trainable.append(n_train)
        per_example_ratios.append((n_train / n_tok) if n_tok > 0 else 0.0)
        if n_train == 0:
            zero_trainable_examples += 1

    ratio = (trainable_tokens / total_tokens) if total_tokens > 0 else 0.0
    return {
        "num_examples": len(records),
        "total_tokens": total_tokens,
        "trainable_tokens": trainable_tokens,
        "trainable_ratio": round(ratio, 6),
        "trainable_pct": round(ratio * 100.0, 2),
        "per_example_ratio_min": round(min(per_example_ratios), 6) if per_example_ratios else 0.0,
        "per_example_ratio_median": (
            round(statistics.median(per_example_ratios), 6) if per_example_ratios else 0.0
        ),
        "per_example_ratio_max": round(max(per_example_ratios), 6) if per_example_ratios else 0.0,
        "per_example_trainable_min": min(per_example_trainable) if per_example_trainable else 0,
        "per_example_trainable_median": (
            round(statistics.median(per_example_trainable), 1) if per_example_trainable else 0.0
        ),
        "per_example_trainable_max": max(per_example_trainable) if per_example_trainable else 0,
        "zero_trainable_examples": zero_trainable_examples,
    }


def select_preview_sample_index(
    records: Sequence[dict[str, Any]],
    markers: Gemma4TurnTokenIds,
) -> int:
    """Prefer the first sample containing ``<|tool_response>`` so mask preview shows tool masking."""
    if not records:
        return 0
    if markers.tool_response_start:
        for idx, rec in enumerate(records):
            if _find_subsequence(rec["input_ids"], markers.tool_response_start, 0) != -1:
                return idx
    return 0


def format_masked_sample_preview(
    input_ids: Sequence[int],
    labels: Sequence[int],
    tokenizer: Any,
    *,
    max_masked_chars: int = 180,
    max_trained_chars: int = 2000,
) -> str:
    """Decode one tokenized example showing contiguous ``[MASKED]`` vs ``[TRAINED]`` spans."""
    if len(input_ids) != len(labels):
        raise ValueError(f"input_ids ({len(input_ids)}) and labels ({len(labels)}) length mismatch")
    if not input_ids:
        return "(empty sample)"

    spans: list[tuple[bool, list[int]]] = []
    cur_trained = labels[0] != IGNORE_INDEX
    cur_ids: list[int] = [int(input_ids[0])]
    for tok, lbl in zip(input_ids[1:], labels[1:]):
        is_trained = lbl != IGNORE_INDEX
        if is_trained == cur_trained:
            cur_ids.append(int(tok))
        else:
            spans.append((cur_trained, cur_ids))
            cur_trained = is_trained
            cur_ids = [int(tok)]
    spans.append((cur_trained, cur_ids))

    total_tok = len(input_ids)
    train_tok = sum(len(s) for trained, s in spans if trained)
    pct = (100.0 * train_tok / total_tok) if total_tok else 0.0
    lines = [
        f"Sample length={total_tok} tokens | trainable={train_tok} tokens ({pct:.2f}%) | spans={len(spans)}"
    ]

    for span_idx, (is_trained, span_ids) in enumerate(spans):
        text = tokenizer.decode(span_ids, skip_special_tokens=False)
        tag = "TRAINED" if is_trained else "MASKED "
        limit = max_trained_chars if is_trained else max_masked_chars
        if len(text) > limit:
            half = max(24, limit // 2)
            omitted = len(text) - 2 * half
            preview = f"{text[:half]} ... <{omitted} chars omitted> ... {text[-half:]}"
        else:
            preview = text
        lines.append(f"  [{span_idx:02d}] [{tag} | {len(span_ids):4d} tok] {preview!r}")

    return "\n".join(lines)


def resolve_attn_implementation(attn_implementation: str, base_model: str) -> str | dict[str, str]:
    """Resolve attention backend for Gemma 4 multimodal models.

    ``Gemma4AudioModel`` in ``transformers v5`` does not support SDPA yet, so ``sdpa`` is mapped
    to a per-subconfig dict enabling SDPA on ``text_config`` while keeping ``audio_config`` and
    ``vision_config`` on ``eager``.
    """
    if attn_implementation == "sdpa":
        lowered = base_model.lower()
        if "gemma-4" in lowered or "bolt-e4b" in lowered:
            return {
                "text_config": "sdpa",
                "vision_config": "eager",
                "audio_config": "eager",
            }
    return attn_implementation


def _describe_model_attn(model: Any) -> dict[str, Any]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return {}
    out: dict[str, Any] = {
        "root": getattr(cfg, "_attn_implementation", None),
    }
    for sub in ("text_config", "vision_config", "audio_config"):
        sub_cfg = getattr(cfg, sub, None)
        if sub_cfg is not None:
            out[sub] = getattr(sub_cfg, "_attn_implementation", None)
    return out


OVER_BUDGET_EXIT_CODE = 43


def resolve_gpu_training_profile(
    gpu_name: str,
    vram_gib: float,
    *,
    batch_eff: int = 16,
    pin_qlora_profile: bool = False,
) -> dict[str, Any]:
    """Select quality-preserving speed profile (BF16 vs 4-bit, GC, bs/ga) for the detected GPU.

    Preserves ``batch_size * grad_accum == batch_eff`` across all GPU tiers and NEVER drops data.
    When ``pin_qlora_profile=True``, pins NF4 4-bit QLoRA + ``paged_adamw_8bit`` on EVERY GPU
    tier (H100/A100/L4) so tuned hyperparameters transfer without optimizer/quantization drift.
    """
    upper = (gpu_name or "").upper()
    if "H100" in upper and vram_gib >= 70.0:
        bs = 2 if batch_eff % 2 == 0 else 1
        return {
            "tier": "H100_80GB",
            "load_in_4bit": bool(pin_qlora_profile),
            "gradient_checkpointing": False,
            "batch_size": bs,
            "grad_accum": max(1, batch_eff // bs),
            "eval_batch_size": 4,
            "group_by_length": True,
            "optim": "paged_adamw_8bit" if pin_qlora_profile else "adamw_torch_fused",
            "est_cu_per_hour": 15.5,
            "export_reserve_cu": 2.5,
            "est_export_hours": 0.12,
        }
    if vram_gib >= 70.0:
        bs = 2 if batch_eff % 2 == 0 else 1
        return {
            "tier": "A100_80GB",
            "load_in_4bit": bool(pin_qlora_profile),
            "gradient_checkpointing": False,
            "batch_size": bs,
            "grad_accum": max(1, batch_eff // bs),
            "eval_batch_size": 4,
            "group_by_length": True,
            "optim": "paged_adamw_8bit" if pin_qlora_profile else "adamw_torch_fused",
            "est_cu_per_hour": 13.0,
            "export_reserve_cu": 2.5,
            "est_export_hours": 0.15,
        }
    if vram_gib >= 36.0:
        bs = 2 if batch_eff % 2 == 0 else 1
        return {
            "tier": "A100_40GB",
            "load_in_4bit": bool(pin_qlora_profile),
            "gradient_checkpointing": True,
            "batch_size": bs,
            "grad_accum": max(1, batch_eff // bs),
            "eval_batch_size": 2,
            "group_by_length": True,
            "optim": "paged_adamw_8bit",
            "est_cu_per_hour": 12.0,
            "export_reserve_cu": 2.5,
            "est_export_hours": 0.15,
        }
    # L4 24GB (or T4 16GB fallback): 4-bit NF4 QLoRA + GC, bs=2/ga=8 with group_by_length (OOM-safe fallback bs=1/ga=16)
    bs = 2 if (vram_gib >= 20.0 and batch_eff % 2 == 0) else 1
    return {
        "tier": "L4_24GB" if vram_gib >= 20.0 else "SMALL_GPU",
        "load_in_4bit": True,
        "gradient_checkpointing": True,
        "batch_size": bs,
        "grad_accum": max(1, batch_eff // bs),
        "eval_batch_size": 2 if vram_gib >= 20.0 else 1,
        "group_by_length": bs > 1,
        "optim": "paged_adamw_8bit",
        "est_cu_per_hour": 2.0,
        "export_reserve_cu": 1.0,
        "est_export_hours": 0.21,
    }


def compute_speed_budget_forecast(
    *,
    measured_sec_per_step: float,
    planned_steps: int,
    val_examples: int,
    eval_steps: int | None,
    batch_eff: int,
    gpu_cu_per_hour: float,
    budget_limit_cu: float,
    export_reserve_cu: float,
    est_export_hours: float,
    setup_hours: float = 0.14,
    has_cheaper_fallback: bool = False,
) -> dict[str, Any]:
    """Forecast total wall-clock hours & CU from measured early-step latency.

    Never truncates dataset rows: if over budget and no cheaper GPU tier remains, recommends
    fewer optimizer steps (fewer epochs over the FULL shuffled dataset) aligned to ``eval_steps``.
    """
    sps = max(0.1, float(measured_sec_per_step))
    planned_steps = max(1, int(planned_steps))
    n_evals = (planned_steps // eval_steps) if (eval_steps and eval_steps > 0 and val_examples > 0) else 0
    # Forward-only eval is ~0.33x of fwd+bwd time per example
    sec_per_val_pass = (val_examples / max(1, batch_eff)) * sps * 0.35 if val_examples > 0 else 0.0
    est_train_hours = (planned_steps * sps) / 3600.0
    est_eval_hours = (n_evals * sec_per_val_pass) / 3600.0
    est_total_hours = est_train_hours + est_eval_hours + est_export_hours + setup_hours
    est_total_cu = est_total_hours * gpu_cu_per_hour
    within_budget = est_total_cu <= budget_limit_cu

    decision = "continue"
    recommended_max_steps = planned_steps
    if not within_budget:
        if has_cheaper_fallback:
            decision = "fallback_cheaper_gpu"
        else:
            decision = "reduce_max_steps"
            usable_cu = max(1.0, budget_limit_cu - export_reserve_cu - setup_hours * gpu_cu_per_hour)
            usable_sec = (usable_cu / max(0.1, gpu_cu_per_hour)) * 3600.0
            eval_overhead_per_step = (sec_per_val_pass / eval_steps) if (eval_steps and eval_steps > 0) else 0.0
            raw_steps = int(usable_sec / max(0.1, sps + eval_overhead_per_step))
            if eval_steps and eval_steps > 0 and raw_steps >= eval_steps:
                aligned = (raw_steps // eval_steps) * eval_steps
            else:
                aligned = raw_steps
            recommended_max_steps = max(min(planned_steps, eval_steps or 25), min(planned_steps, aligned))

    return {
        "measured_sec_per_step": round(sps, 2),
        "planned_steps": planned_steps,
        "planned_evals": n_evals,
        "est_train_hours": round(est_train_hours, 3),
        "est_eval_hours": round(est_eval_hours, 3),
        "est_export_hours": round(est_export_hours, 3),
        "est_setup_hours": round(setup_hours, 3),
        "est_total_hours": round(est_total_hours, 3),
        "gpu_cu_per_hour": round(gpu_cu_per_hour, 2),
        "est_total_cu": round(est_total_cu, 2),
        "budget_limit_cu": round(budget_limit_cu, 2),
        "export_reserve_cu": round(export_reserve_cu, 2),
        "within_budget": within_budget,
        "has_cheaper_fallback": has_cheaper_fallback,
        "decision": decision,
        "recommended_max_steps": recommended_max_steps,
    }


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _unwrap_enum(val: Any) -> Any:
    return val.value if hasattr(val, "value") else val


def load_resume_checkpoint_metadata(ckpt_dir: Path | str) -> dict[str, Any]:
    """Validate required checkpoint files and extract exact state, scheduler, and training-args metadata."""
    import torch

    ckpt_path = Path(ckpt_dir)
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Resume checkpoint directory does not exist: {ckpt_path}")

    missing = [name for name in REQUIRED_RESUME_CHECKPOINT_FILES if not (ckpt_path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Resume checkpoint {ckpt_path} missing required files: {', '.join(missing)}"
        )

    trainer_state = json.loads((ckpt_path / "trainer_state.json").read_text(encoding="utf-8"))
    for req_key in ("global_step", "epoch", "max_steps"):
        if req_key not in trainer_state or trainer_state[req_key] is None:
            raise ValueError(f"trainer_state.json missing required field {req_key!r}")

    sched_state = torch.load(ckpt_path / "scheduler.pt", map_location="cpu", weights_only=False)
    if not isinstance(sched_state, dict):
        raise ValueError(f"scheduler.pt must be a dict, got {type(sched_state).__name__}")
    raw_last_lr = sched_state.get("_last_lr")
    if not isinstance(raw_last_lr, (list, tuple)) or not raw_last_lr:
        raise ValueError("scheduler.pt missing non-empty '_last_lr'")
    if "last_epoch" not in sched_state or sched_state["last_epoch"] is None:
        raise ValueError("scheduler.pt missing 'last_epoch'")

    training_args = torch.load(ckpt_path / "training_args.bin", map_location="cpu", weights_only=False)

    raw_sampling = _get_attr_or_key(training_args, "train_sampling_strategy", None)
    if raw_sampling is not None:
        group_by_length = str(_unwrap_enum(raw_sampling)) == "group_by_length"
    else:
        group_by_length = bool(_get_attr_or_key(training_args, "group_by_length", False))

    raw_optim = _get_attr_or_key(training_args, "optim", None)
    if raw_optim is None:
        raise ValueError("training_args.bin missing 'optim'")
    optim_name = str(_unwrap_enum(raw_optim))

    raw_warmup = _get_attr_or_key(training_args, "warmup_steps", None)
    if raw_warmup is None or float(raw_warmup) == 0.0:
        fallback_warmup = _get_attr_or_key(training_args, "warmup_ratio", 0.0)
        warmup_steps = float(fallback_warmup if fallback_warmup is not None else 0.0)
    else:
        warmup_steps = float(raw_warmup)

    raw_gc = _get_attr_or_key(training_args, "gradient_checkpointing", None)
    if raw_gc is None:
        raw_gc = _get_attr_or_key(training_args, "activation_checkpointing", False)

    raw_lr_sched = _get_attr_or_key(training_args, "lr_scheduler_type", "cosine")
    best_metric_raw = trainer_state.get("best_metric")
    best_global_step_raw = trainer_state.get("best_global_step")

    profile = {
        "batch_size": int(_get_attr_or_key(training_args, "per_device_train_batch_size")),
        "eval_batch_size": int(_get_attr_or_key(training_args, "per_device_eval_batch_size")),
        "grad_accum": int(_get_attr_or_key(training_args, "gradient_accumulation_steps")),
        "group_by_length": bool(group_by_length),
        "optim": optim_name,
        "lr": float(_get_attr_or_key(training_args, "learning_rate")),
        "warmup_steps": warmup_steps,
        "weight_decay": float(_get_attr_or_key(training_args, "weight_decay", 0.0)),
        "seed": int(_get_attr_or_key(training_args, "seed", 42)),
        "num_train_epochs": float(_get_attr_or_key(training_args, "num_train_epochs")),
        "eval_steps": _get_attr_or_key(training_args, "eval_steps", None),
        "save_steps": _get_attr_or_key(training_args, "save_steps", None),
        "gradient_checkpointing": bool(raw_gc),
        "lr_scheduler_type": str(_unwrap_enum(raw_lr_sched)),
    }

    return {
        "checkpoint_dir": str(ckpt_path),
        "global_step": int(trainer_state["global_step"]),
        "epoch": float(trainer_state["epoch"]),
        "max_steps": int(trainer_state["max_steps"]),
        "best_metric": float(best_metric_raw) if best_metric_raw is not None else None,
        "best_model_checkpoint": trainer_state.get("best_model_checkpoint"),
        "best_global_step": int(best_global_step_raw) if best_global_step_raw is not None else None,
        "scheduler_last_lr": [float(x) for x in raw_last_lr],
        "scheduler_last_epoch": int(sched_state["last_epoch"]),
        "scheduler_step_count": int(sched_state.get("_step_count", 0)),
        "profile": profile,
    }


def resolve_resume_training_profile(
    ckpt_meta: dict[str, Any],
    cfg: SFTTrainConfig,
    gpu_profile: dict[str, Any],
    *,
    planned_total_steps: int | None = None,
) -> dict[str, Any]:
    """Lock runtime training profile to checkpoint's training_args.bin across ANY GPU tier.

    Ensures batch skipping, LengthGroupedSampler order, NF4 weights, and 8-bit optimizer state
    load cleanly on H100/A100/L4, and fails closed on hyperparameter or max_steps conflicts.
    """
    prof = ckpt_meta.get("profile") if isinstance(ckpt_meta.get("profile"), dict) else ckpt_meta
    errors: list[str] = []

    if abs(float(cfg.lr) - float(prof["lr"])) > 1e-9:
        errors.append(f"lr mismatch: cfg={cfg.lr} vs ckpt={prof['lr']}")
    if abs(float(cfg.warmup_ratio) - float(prof["warmup_steps"])) > 1e-9:
        errors.append(f"warmup_ratio mismatch: cfg={cfg.warmup_ratio} vs ckpt={prof['warmup_steps']}")
    if abs(float(cfg.weight_decay) - float(prof["weight_decay"])) > 1e-9:
        errors.append(f"weight_decay mismatch: cfg={cfg.weight_decay} vs ckpt={prof['weight_decay']}")
    if int(cfg.seed) != int(prof["seed"]):
        errors.append(f"seed mismatch: cfg={cfg.seed} vs ckpt={prof['seed']}")
    if abs(float(cfg.epochs) - float(prof["num_train_epochs"])) > 1e-9:
        errors.append(f"epochs mismatch: cfg={cfg.epochs} vs ckpt={prof['num_train_epochs']}")

    ckpt_max_steps = int(ckpt_meta["max_steps"])
    ckpt_global_step = int(ckpt_meta["global_step"])
    if ckpt_global_step < 1:
        errors.append(f"invalid checkpoint global_step={ckpt_global_step} (expected >= 1)")
    if ckpt_max_steps > 0 and ckpt_global_step >= ckpt_max_steps:
        errors.append(
            f"checkpoint global_step ({ckpt_global_step}) already >= ckpt max_steps ({ckpt_max_steps})"
        )
    if cfg.max_steps > 0 and int(cfg.max_steps) < ckpt_max_steps:
        errors.append(
            f"cfg.max_steps ({cfg.max_steps}) < checkpoint max_steps ({ckpt_max_steps})"
        )
    if planned_total_steps is not None and int(planned_total_steps) < ckpt_max_steps:
        errors.append(
            f"planned_total_steps ({planned_total_steps}) < checkpoint max_steps ({ckpt_max_steps})"
        )

    if errors:
        raise ValueError("Resume checkpoint profile conflict: " + "; ".join(errors))

    ckpt_optim = str(prof["optim"])
    locked_4bit = True if ckpt_optim == "paged_adamw_8bit" else bool(cfg.load_in_4bit)
    return {
        "tier": str(gpu_profile.get("tier", "UNKNOWN")),
        "batch_size": int(prof["batch_size"]),
        "eval_batch_size": int(prof["eval_batch_size"]),
        "grad_accum": int(prof["grad_accum"]),
        "group_by_length": bool(prof["group_by_length"]),
        "optim": ckpt_optim,
        "load_in_4bit": locked_4bit,
        "gradient_checkpointing": bool(prof["gradient_checkpointing"]),
        "est_cu_per_hour": float(gpu_profile.get("est_cu_per_hour", 2.0)),
        "export_reserve_cu": float(gpu_profile.get("export_reserve_cu", cfg.export_reserve_cu)),
        "est_export_hours": float(gpu_profile.get("est_export_hours", 0.21)),
        "locked_from_checkpoint": True,
    }


def _extract_current_lr(optimizer: Any = None, lr_scheduler: Any = None) -> float | None:
    if lr_scheduler is not None and hasattr(lr_scheduler, "get_last_lr"):
        try:
            lrs = lr_scheduler.get_last_lr()
            if lrs:
                return float(lrs[0])
        except Exception:
            pass
    if optimizer is not None:
        groups = getattr(optimizer, "param_groups", None)
        if groups and isinstance(groups[0], dict) and "lr" in groups[0]:
            return float(groups[0]["lr"])
    return None


def validate_resume_state_on_begin(
    *,
    state: Any,
    expected_step: int,
    expected_epoch: float,
    expected_max_steps: int,
    expected_best_metric: float | None,
    expected_best_ckpt: str | None,
    expected_lr: float,
    base_lr: float,
    optimizer: Any = None,
    lr_scheduler: Any = None,
    current_lr: float | None = None,
    require_best_ckpt_dir: bool = True,
) -> dict[str, Any]:
    """Fail-closed verification of restored Trainer state & scheduler LR before the first resumed step."""
    errors: list[str] = []

    actual_step = int(getattr(state, "global_step", -1))
    if actual_step != int(expected_step):
        errors.append(f"global_step={actual_step} != expected {expected_step}")

    raw_epoch = getattr(state, "epoch", None)
    actual_epoch = float(raw_epoch) if raw_epoch is not None else float("nan")
    if not math.isfinite(actual_epoch) or abs(actual_epoch - float(expected_epoch)) > 0.02:
        errors.append(f"epoch={actual_epoch} deviates from expected {expected_epoch} (>0.02)")

    actual_max_steps = int(getattr(state, "max_steps", -1))
    if actual_max_steps < int(expected_max_steps):
        errors.append(f"max_steps={actual_max_steps} < expected {expected_max_steps}")

    actual_best_metric = getattr(state, "best_metric", None)
    if expected_best_metric is not None:
        if actual_best_metric is None or not math.isfinite(float(actual_best_metric)):
            errors.append(f"best_metric={actual_best_metric!r} invalid (expected {expected_best_metric})")
        elif abs(float(actual_best_metric) - float(expected_best_metric)) > 1e-6:
            errors.append(
                f"best_metric={actual_best_metric} != expected {expected_best_metric} (>1e-6)"
            )

    actual_best_ckpt = getattr(state, "best_model_checkpoint", None)
    if expected_best_ckpt is not None:
        if actual_best_ckpt != expected_best_ckpt:
            errors.append(
                f"best_model_checkpoint={actual_best_ckpt!r} != expected {expected_best_ckpt!r}"
            )
        elif require_best_ckpt_dir and not Path(actual_best_ckpt).is_dir():
            errors.append(f"best_model_checkpoint directory does not exist: {actual_best_ckpt}")

    lr = (
        float(current_lr)
        if current_lr is not None
        else _extract_current_lr(optimizer=optimizer, lr_scheduler=lr_scheduler)
    )
    if lr is None or not math.isfinite(lr):
        errors.append(f"current_lr unavailable/non-finite ({lr!r})")
    else:
        rel_tol = 0.05 * abs(float(expected_lr))
        if abs(lr - float(expected_lr)) > rel_tol:
            errors.append(
                f"lr={lr:.8g} differs from scheduler.pt expected_lr={expected_lr:.8g} (>5%)"
            )
        if not (lr < 0.90 * float(base_lr)):
            errors.append(
                f"lr={lr:.8g} is not strictly < 0.90 * base_lr ({0.90 * float(base_lr):.8g}); possible peak reset"
            )
        if not (lr > 0.25 * float(expected_lr)):
            errors.append(
                f"lr={lr:.8g} is not strictly > 0.25 * expected_lr ({0.25 * float(expected_lr):.8g}); possible warmup restart"
            )

    if errors:
        raise RuntimeError("RESUME_INTEGRITY_FAILED: " + "; ".join(errors))

    return {
        "global_step": actual_step,
        "epoch": actual_epoch,
        "max_steps": actual_max_steps,
        "lr": float(lr),
        "best_metric": float(actual_best_metric) if actual_best_metric is not None else None,
        "best_model_checkpoint": actual_best_ckpt,
    }


def validate_resume_step_lr(
    *,
    step: int,
    expected_step_after: int,
    expected_lr_before: float,
    base_lr: float,
    optimizer: Any = None,
    lr_scheduler: Any = None,
    lr_after: float | None = None,
) -> dict[str, Any]:
    """Fail-closed verification that LR decays cleanly on the first resumed optimizer step."""
    errors: list[str] = []
    if int(step) != int(expected_step_after):
        errors.append(f"step={step} != expected_step_after={expected_step_after}")

    lr = (
        float(lr_after)
        if lr_after is not None
        else _extract_current_lr(optimizer=optimizer, lr_scheduler=lr_scheduler)
    )
    if lr is None or not math.isfinite(lr):
        errors.append(f"lr_after unavailable/non-finite ({lr!r})")
    else:
        if not (0.0 < lr <= float(expected_lr_before) * 1.01):
            errors.append(
                f"lr_after={lr:.8g} out of expected decay range (0, {float(expected_lr_before) * 1.01:.8g}]"
            )
        if not (lr < 0.90 * float(base_lr)):
            errors.append(
                f"lr_after={lr:.8g} is not strictly < 0.90 * base_lr ({0.90 * float(base_lr):.8g})"
            )

    if errors:
        raise RuntimeError("RESUME_INTEGRITY_FAILED: " + "; ".join(errors))

    return {
        "step": int(step),
        "lr_before": float(expected_lr_before),
        "lr_after": float(lr),
    }


class ResumeIntegrityCallback(_TrainerCallbackBase):
    """Fail-closed resume integrity guard + final-step eval/save guarantee."""

    def __init__(
        self,
        *,
        ckpt_meta: dict[str, Any],
        base_lr: float,
        has_eval_dataset: bool,
        eval_steps: int | None,
        verification_holder: dict[str, Any] | None = None,
        require_best_ckpt_dir: bool = True,
    ) -> None:
        self.ckpt_meta = ckpt_meta
        self.base_lr = float(base_lr)
        self.has_eval_dataset = bool(has_eval_dataset)
        self.eval_steps = int(eval_steps) if eval_steps else None
        self.verification_holder = verification_holder if verification_holder is not None else {}
        self.require_best_ckpt_dir = bool(require_best_ckpt_dir)
        self.expected_step = int(ckpt_meta["global_step"])
        self.expected_epoch = float(ckpt_meta["epoch"])
        self.expected_max_steps = int(ckpt_meta["max_steps"])
        self.expected_best_metric = ckpt_meta.get("best_metric")
        self.expected_best_ckpt = ckpt_meta.get("best_model_checkpoint")
        self.expected_lr = float(ckpt_meta["scheduler_last_lr"][0])
        self.begin_verification: dict[str, Any] | None = None
        self.step_verification: dict[str, Any] | None = None
        self.first_step_verified = False

    def on_train_begin(
        self,
        args: Any,
        state: Any,
        control: Any,
        optimizer: Any = None,
        lr_scheduler: Any = None,
        **kwargs: Any,
    ) -> Any:
        # Clear any stale control flags restored from a checkpoint saved on graceful stop
        control.should_training_stop = False
        control.should_epoch_stop = False
        control.should_save = False
        control.should_evaluate = False

        res = validate_resume_state_on_begin(
            state=state,
            expected_step=self.expected_step,
            expected_epoch=self.expected_epoch,
            expected_max_steps=self.expected_max_steps,
            expected_best_metric=self.expected_best_metric,
            expected_best_ckpt=self.expected_best_ckpt,
            expected_lr=self.expected_lr,
            base_lr=self.base_lr,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            require_best_ckpt_dir=self.require_best_ckpt_dir,
        )
        self.begin_verification = res
        self.verification_holder["on_train_begin"] = res
        print(
            f"[RESUME_VERIFIED] global_step={res['global_step']} epoch={res['epoch']:.6f} "
            f"max_steps={res['max_steps']} lr={res['lr']:.8g} "
            f"best_metric={res['best_metric']} best_model_checkpoint={res['best_model_checkpoint']}",
            flush=True,
        )
        return control

    def on_step_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        optimizer: Any = None,
        lr_scheduler: Any = None,
        **kwargs: Any,
    ) -> Any:
        gstep = int(state.global_step)
        if not self.first_step_verified and gstep == self.expected_step + 1:
            res = validate_resume_step_lr(
                step=gstep,
                expected_step_after=self.expected_step + 1,
                expected_lr_before=self.expected_lr,
                base_lr=self.base_lr,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
            )
            self.first_step_verified = True
            self.step_verification = res
            self.verification_holder["first_resumed_step"] = res
            print(
                f"[RESUME_STEP_VERIFIED] step={res['step']} "
                f"lr_before={res['lr_before']:.8g} lr_after={res['lr_after']:.8g}",
                flush=True,
            )

        max_steps = int(getattr(state, "max_steps", 0) or 0)
        if (
            max_steps > 0
            and gstep >= max_steps
            and self.has_eval_dataset
            and self.eval_steps is not None
            and self.eval_steps > 0
            and (gstep % self.eval_steps != 0)
        ):
            control.should_evaluate = True
            control.should_save = True
        return control


class SpeedForecastAndBudgetCallback(_TrainerCallbackBase):
    """Measure early-step throughput (~5 steps), upload CU/time forecast to GCS, and handle
    graceful CU-watchdog stop-file (saving & loading best val_loss checkpoint before GGUF export).
    """

    def __init__(
        self,
        *,
        cfg: SFTTrainConfig,
        out_dir: Path,
        gpu_name: str,
        gpu_profile: dict[str, Any],
        planned_total_steps: int,
        val_examples: int,
        eval_steps: int | None,
        batch_eff: int,
        gpu_cu_per_hour: float,
        export_reserve_cu: float,
        est_export_hours: float,
        has_eval_dataset: bool,
        start_step: int = 0,
        forecast_holder: dict[str, Any] | None = None,
        fallback_triggered: dict[str, bool] | None = None,
        stop_file_triggered: dict[str, bool] | None = None,
        clock: Any = None,
    ) -> None:
        self.cfg = cfg
        self.out_dir = Path(out_dir)
        self.gpu_name = gpu_name
        self.gpu_profile = gpu_profile
        self.planned_total_steps = int(planned_total_steps)
        self.val_examples = int(val_examples)
        self.eval_steps = int(eval_steps) if eval_steps else None
        self.batch_eff = int(batch_eff)
        self.gpu_cu_per_hour = float(gpu_cu_per_hour)
        self.export_reserve_cu = float(export_reserve_cu)
        self.est_export_hours = float(est_export_hours)
        self.has_eval_dataset = bool(has_eval_dataset)
        self.start_step = int(start_step)
        self.forecast_holder = forecast_holder if forecast_holder is not None else {}
        self.fallback_triggered = fallback_triggered if fallback_triggered is not None else {"flag": False}
        self.stop_file_triggered = stop_file_triggered if stop_file_triggered is not None else {"flag": False}
        self._clock = clock if clock is not None else time.monotonic
        self._init_time = float(self._clock())
        self.step_times: list[tuple[int, float]] = []
        self.probed = False
        self.adjusted_max_steps: int | None = None

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        now = float(self._clock())
        gstep = int(state.global_step)
        self.step_times.append((gstep, now))

        # 1. Early-step (~5 steps relative to start_step) speed & CU forecast
        if (
            not self.probed
            and self.cfg.probe_steps > 0
            and len(self.step_times) >= self.cfg.probe_steps
            and (gstep - self.start_step) >= self.cfg.probe_steps
        ):
            self.probed = True
            # Skip first step warmup if >= 3 timestamps available
            if len(self.step_times) >= 3:
                t_start = self.step_times[1][1]
                s_start = self.step_times[1][0]
                sps = (now - t_start) / max(1, gstep - s_start)
            elif len(self.step_times) == 2:
                t_start = self.step_times[0][1]
                s_start = self.step_times[0][0]
                sps = (now - t_start) / max(1, gstep - s_start)
            else:
                sps = (now - self._init_time) / max(1, gstep - self.start_step)

            remaining_steps = max(1, self.planned_total_steps - self.start_step)
            fc = compute_speed_budget_forecast(
                measured_sec_per_step=sps,
                planned_steps=remaining_steps,
                val_examples=self.val_examples,
                eval_steps=self.eval_steps,
                batch_eff=self.batch_eff,
                gpu_cu_per_hour=self.gpu_cu_per_hour,
                budget_limit_cu=self.cfg.budget_limit_cu,
                export_reserve_cu=self.export_reserve_cu,
                est_export_hours=self.est_export_hours,
                has_cheaper_fallback=self.cfg.has_cheaper_fallback,
            )
            fc["gpu_name"] = self.gpu_name
            fc["gpu_tier"] = self.gpu_profile["tier"]
            fc["probe_step"] = gstep
            fc["start_step"] = self.start_step
            fc["planned_total_steps"] = self.planned_total_steps
            fc["remaining_steps"] = remaining_steps
            try:
                import torch

                fc["peak_vram_mib"] = (
                    round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                    if torch.cuda.is_available()
                    else 0.0
                )
            except Exception:
                fc["peak_vram_mib"] = 0.0
            self.forecast_holder.update(fc)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            fc_path = self.out_dir / "speed_forecast.json"
            fc_path.write_text(json.dumps(fc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[FORECAST] {json.dumps(fc, ensure_ascii=False)}", flush=True)
            if self.cfg.gcs_uri:
                try:
                    gcs_cp(str(fc_path), f"{self.cfg.gcs_uri}/speed_forecast.json", recursive=False)
                except Exception as exc:
                    print(f"[WARN] Failed to upload speed_forecast.json to GCS: {exc}", flush=True)

            if fc["decision"] == "fallback_cheaper_gpu":
                print(
                    f"[BUDGET] Projected {fc['est_total_cu']:.2f} CU > {self.cfg.budget_limit_cu:.2f} CU "
                    f"on {self.gpu_profile['tier']}; exiting with code {OVER_BUDGET_EXIT_CODE} to fall back to cheaper GPU.",
                    flush=True,
                )
                self.fallback_triggered["flag"] = True
                control.should_training_stop = True
                return control
            if fc["decision"] == "reduce_max_steps":
                if self.cfg.no_reduce_max_steps or self.cfg.resume_from_checkpoint:
                    print(
                        f"[BUDGET] no_reduce_max_steps active; continuing toward max_steps={self.planned_total_steps} "
                        f"relying on CU watchdog for graceful stop "
                        f"(projected {fc['est_total_cu']:.2f} CU > {self.cfg.budget_limit_cu:.2f} CU).",
                        flush=True,
                    )
                elif fc["recommended_max_steps"] < self.planned_total_steps:
                    self.adjusted_max_steps = int(fc["recommended_max_steps"])
                    print(
                        f"[BUDGET] Projected {fc['est_total_cu']:.2f} CU > {self.cfg.budget_limit_cu:.2f} CU "
                        f"on final tier {self.gpu_profile['tier']}; reducing max_steps {self.planned_total_steps} -> "
                        f"{self.adjusted_max_steps} (fewer epochs over FULL dataset; best val checkpoint preserved).",
                        flush=True,
                    )

        # 2. Enforce dynamically reduced max_steps (fewer epochs on same dataset)
        if self.adjusted_max_steps is not None and gstep >= self.adjusted_max_steps:
            control.should_evaluate = bool(self.has_eval_dataset)
            control.should_save = True
            control.should_training_stop = True
            return control

        # 3. Graceful CU-watchdog stop-file (preserves export reserve & best checkpoint!)
        if self.cfg.stop_file and Path(self.cfg.stop_file).exists():
            print(
                f"[CU_WATCHDOG_GRACEFUL] Stop file {self.cfg.stop_file} detected at step {gstep}; "
                "evaluating, saving checkpoint, restoring best val_loss checkpoint, and proceeding to GGUF export.",
                flush=True,
            )
            self.stop_file_triggered["flag"] = True
            control.should_evaluate = bool(self.has_eval_dataset)
            control.should_save = True
            control.should_training_stop = True
            return control
        return control


def probe_gemma4_sdpa_kernels() -> dict[str, Any]:
    """Probe which PyTorch SDPA CUDA kernels actually accept Gemma 4 E4B's attention geometries:
    - 35 sliding-window layers: head_dim=256 with 4D float sliding-window attention_mask
    - 7 global-attention layers: head_dim=512 with causal masking
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return {"device": "no_torch"}
    if not torch.cuda.is_available():
        return {"device": "cpu"}

    from torch.nn.attention import SDPBackend, sdpa_kernel

    backends = [
        ("flash", SDPBackend.FLASH_ATTENTION),
        ("cudnn", SDPBackend.CUDNN_ATTENTION),
        ("mem_efficient", SDPBackend.EFFICIENT_ATTENTION),
        ("math", SDPBackend.MATH),
    ]
    results: dict[str, dict[str, bool]] = {}
    device = torch.device("cuda")
    dtype = torch.bfloat16

    for label, head_dim, use_4d_mask in (
        ("sliding_hd256_4d_mask", 256, True),
        ("global_hd512_causal", 512, False),
        ("global_hd512_4d_mask", 512, True),
    ):
        q = torch.randn(1, 8, 128, head_dim, device=device, dtype=dtype)
        k = torch.randn(1, 8, 128, head_dim, device=device, dtype=dtype)
        v = torch.randn(1, 8, 128, head_dim, device=device, dtype=dtype)
        mask = torch.zeros(1, 1, 128, 128, device=device, dtype=dtype) if use_4d_mask else None
        per_be: dict[str, bool] = {}
        for be_name, be_enum in backends:
            try:
                with sdpa_kernel([be_enum]):
                    _ = F.scaled_dot_product_attention(
                        q, k, v, attn_mask=mask, is_causal=(not use_4d_mask)
                    )
                per_be[be_name] = True
            except Exception:
                per_be[be_name] = False
        results[label] = per_be

    return {
        "device": torch.cuda.get_device_name(0),
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1),
        "kernels": results,
    }


def build_bnb_config_dict() -> dict[str, Any]:
    """Return canonical Gemma 4 QLoRA BitsAndBytes parameters (serializable for dry-run)."""
    return {
        "load_in_4bit": True,
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "bfloat16",
        "bnb_4bit_quant_storage": "bfloat16",
    }


def validate_lm_only_lora_module_paths(
    matched_module_paths: Sequence[str],
) -> list[str]:
    """Fail-closed verifier ensuring LM-only LoRA excludes multimodal towers and projections.

    Returns sorted unique leaf module types on success; raises ``AssertionError`` if any
    forbidden leaf type (``relative_k_proj``, ``input_proj*``, ``output_proj``,
    ``embedding_projection``, ``linear``) or vision/audio tower module is present.
    """
    if not matched_module_paths:
        raise AssertionError("No LoRA target modules matched!")

    bad_paths: list[str] = []
    leaf_types: set[str] = set()
    for path in matched_module_paths:
        leaf = path.split(".")[-1]
        leaf_types.add(leaf)
        lowered_path = path.lower()
        if any(tok in lowered_path for tok in FORBIDDEN_LORA_PATH_SUBSTRINGS):
            bad_paths.append(f"multimodal_tower:{path}")
        elif leaf in FORBIDDEN_LORA_LEAF_TYPES or any(
            leaf.startswith(pref) for pref in FORBIDDEN_LORA_LEAF_PREFIXES
        ):
            bad_paths.append(f"forbidden_leaf:{path}")

    if bad_paths:
        raise AssertionError(
            "LM-only LoRA contract violated — forbidden non-LM/multimodal modules matched: "
            + ", ".join(bad_paths[:10])
        )
    return sorted(leaf_types)


def inspect_lm_only_lora_on_module_specs(
    linear_specs: Sequence[tuple[str, int, int]],
    *,
    lora_r: int = 16,
    exclude_regex: str = DEFAULT_MULTIMODAL_EXCLUDE_REGEX,
    total_params: int | None = None,
) -> dict[str, Any]:
    """Compute LM-only all-linear LoRA targets & trainable params from ``(name, in_f, out_f)`` specs.

    Mirrors PEFT's ``target_modules="all-linear"`` + ``exclude_modules=<regex>`` behavior
    (excluding ``lm_head`` and any module path matching ``exclude_regex``), then enforces
    ``validate_lm_only_lora_module_paths``. Works identically on CPU meta-device models or tests.
    """
    import re as _re

    excl = _re.compile(exclude_regex)
    matched_paths: list[str] = []
    leaf_counts: dict[str, int] = {}
    trainable_params = 0

    for name, in_f, out_f in linear_specs:
        leaf = name.split(".")[-1]
        if leaf == "lm_head" or name == "lm_head":
            continue
        if excl.fullmatch(name):
            continue
        matched_paths.append(name)
        leaf_counts[leaf] = leaf_counts.get(leaf, 0) + 1
        trainable_params += int(lora_r) * (int(in_f) + int(out_f))

    leaf_types = validate_lm_only_lora_module_paths(matched_paths)
    return {
        "lora_r": lora_r,
        "exclude_modules": exclude_regex,
        "matched_module_count": len(matched_paths),
        "lora_matched_leaf_types": leaf_types,
        "leaf_counts": dict(sorted(leaf_counts.items())),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": (
            round(100.0 * trainable_params / total_params, 4) if total_params else None
        ),
    }


def build_lora_config_dict(cfg: SFTTrainConfig) -> dict[str, Any]:
    """Return LoraConfig kwargs without hardcoding target_modules unless overridden."""
    lora_kwargs: dict[str, Any] = {
        "r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    if cfg.target_modules is not None:
        lora_kwargs["target_modules"] = cfg.target_modules
        if cfg.target_modules == "all-linear":
            lora_kwargs["exclude_modules"] = DEFAULT_MULTIMODAL_EXCLUDE_REGEX
    return lora_kwargs


def load_jsonl_rows(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if limit is not None and len(rows) >= limit:
                break
    return rows


def run_dry_run(cfg: SFTTrainConfig) -> dict[str, Any]:
    """Validate configuration and optionally preview formatted SFT samples offline."""
    summary: dict[str, Any] = {
        "mode": "dry_run",
        "stage": "sft_qlora",
        "resume_from_checkpoint": cfg.resume_from_checkpoint,
        "no_reduce_max_steps": cfg.no_reduce_max_steps,
        "config": asdict(cfg),
        "quantization": build_bnb_config_dict(),
        "lora": build_lora_config_dict(cfg),
        "sft_trainer": {
            "bf16": True,
            "gradient_checkpointing": True,
            "optim": "paged_adamw_8bit",
            "lr_scheduler_type": cfg.lr_scheduler_type,
            "max_length": cfg.max_seq_len,
            "assistant_only_loss": cfg.assistant_only_loss,
            "enable_thinking": cfg.enable_thinking,
        },
        "samples_checked": 0,
        "sample_previews": [],
    }

    train_path = Path(cfg.train_file)
    if not cfg.train_file.startswith("gs://") and train_path.exists():
        rows = load_jsonl_rows(train_path, limit=3)
        tpl_path = Path(cfg.chat_template) if cfg.chat_template else None
        for idx, row in enumerate(rows):
            if "messages" not in row or not isinstance(row["messages"], list):
                raise ValueError(f"Row {idx} missing 'messages' list")
            rendered = render_with_local_jinja(
                row, template_path=tpl_path, enable_thinking=cfg.enable_thinking
            )
            if "<|think|>" in rendered:
                raise ValueError(
                    f"Row {idx} unexpectedly emitted <|think|> with enable_thinking=False"
                )
            summary["samples_checked"] += 1
            summary["sample_previews"].append(
                {
                    "index": idx,
                    "num_messages": len(row["messages"]),
                    "num_tools": len(row.get("tools") or []),
                    "char_len": len(rendered),
                    "has_model_turn": "<|turn>model\n" in rendered,
                }
            )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


SAMPLER_STATE_FILENAME = "capri_sampler_state.json"
SAMPLER_STATE_VERSION = "deterministic_epoch_v1"
CHECKPOINT_COMPLETE_FILENAME = "_CAPRI_CKPT_COMPLETE.json"
CHECKPOINT_COMPLETE_VERSION = "capri_spot_ckpt_complete_v1"


def _epoch_sampler_seed(base_seed: int, epoch: int) -> int:
    """Derive an isolated 63-bit deterministic seed for ``(base_seed, epoch)``."""
    return ((int(base_seed) * 1000003) ^ ((int(epoch) + 1) * 6364136223846793005)) & 0x7FFFFFFFFFFFFFFF


def compute_epoch_sampler_indices(
    lengths: Sequence[int],
    *,
    mega_batch_size: int,
    seed: int,
    epoch: int,
    group_by_length: bool,
) -> list[int]:
    """Compute a deterministic epoch sample order using an isolated private ``torch.Generator``.

    Immune to global ``torch`` RNG drift across steps/epochs, fixing the Stage C2 mid-epoch
    resume defect where ``LengthGroupedSampler`` drew a different permutation before
    ``_load_rng_state`` ran.
    """
    import torch

    n = len(lengths)
    if n == 0:
        return []
    gen = torch.Generator()
    gen.manual_seed(_epoch_sampler_seed(seed, epoch))
    if group_by_length:
        from transformers.trainer_pt_utils import get_length_grouped_indices

        return list(
            get_length_grouped_indices(
                list(lengths),
                max(1, int(mega_batch_size)),
                generator=gen,
            )
        )
    return torch.randperm(n, generator=gen).tolist()


def epoch_order_sha256(indices: Sequence[int]) -> str:
    import hashlib

    payload = ",".join(str(int(i)) for i in indices).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class DeterministicEpochSampler:
    """Resumable epoch-seeded PyTorch Sampler supporting both ``group_by_length`` and random order."""

    def __init__(
        self,
        *,
        lengths: Sequence[int],
        mega_batch_size: int,
        seed: int = 42,
        group_by_length: bool = True,
        initial_epoch: int = 0,
    ) -> None:
        self.lengths = [int(x) for x in lengths]
        self.mega_batch_size = max(1, int(mega_batch_size))
        self.seed = int(seed)
        self.group_by_length = bool(group_by_length)
        self.epoch = int(initial_epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.lengths)

    def __iter__(self):
        return iter(
            compute_epoch_sampler_indices(
                self.lengths,
                mega_batch_size=self.mega_batch_size,
                seed=self.seed,
                epoch=self.epoch,
                group_by_length=self.group_by_length,
            )
        )


def write_sampler_state_file(
    ckpt_dir: Path,
    *,
    seed: int,
    group_by_length: bool,
    dataset_len: int,
    lengths: Sequence[int],
    mega_batch_size: int,
    current_epoch: int,
) -> Path:
    """Write ``capri_sampler_state.json`` into a saved checkpoint directory."""
    idx_e0 = compute_epoch_sampler_indices(
        lengths,
        mega_batch_size=mega_batch_size,
        seed=seed,
        epoch=0,
        group_by_length=group_by_length,
    )
    idx_cur = compute_epoch_sampler_indices(
        lengths,
        mega_batch_size=mega_batch_size,
        seed=seed,
        epoch=current_epoch,
        group_by_length=group_by_length,
    )
    payload = {
        "sampler_version": SAMPLER_STATE_VERSION,
        "seed": int(seed),
        "group_by_length": bool(group_by_length),
        "dataset_len": int(dataset_len),
        "mega_batch_size": max(1, int(mega_batch_size)),
        "current_epoch": int(current_epoch),
        "epoch0_order_sha256": epoch_order_sha256(idx_e0),
        "current_epoch_order_sha256": epoch_order_sha256(idx_cur),
    }
    out_p = Path(ckpt_dir) / SAMPLER_STATE_FILENAME
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_p


def verify_resumable_sampler_checkpoint(
    ckpt_dir: Path | str,
    *,
    expected_seed: int,
    expected_group_by_length: bool,
    expected_dataset_len: int,
    lengths: Sequence[int],
    mega_batch_size: int,
) -> dict[str, Any]:
    """Fail-closed check that ``ckpt_dir`` carries a matching ``capri_sampler_state.json``."""
    ckpt_path = Path(ckpt_dir)
    state_path = ckpt_path / SAMPLER_STATE_FILENAME
    if not state_path.is_file():
        raise ValueError(
            f"Checkpoint {ckpt_path} is missing {SAMPLER_STATE_FILENAME}; refusing unsafe resume "
            "without verified deterministic epoch sampler state (C2 RNG drift guard)."
        )
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON in {state_path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("sampler_version") != SAMPLER_STATE_VERSION:
        raise ValueError(
            f"Unsupported sampler_version in {state_path}: {data.get('sampler_version')!r} "
            f"(expected {SAMPLER_STATE_VERSION!r})"
        )
    if int(data.get("seed", -1)) != int(expected_seed):
        raise ValueError(f"Sampler seed mismatch in {state_path}: {data.get('seed')} != {expected_seed}")
    if bool(data.get("group_by_length")) != bool(expected_group_by_length):
        raise ValueError(
            f"Sampler group_by_length mismatch in {state_path}: "
            f"{data.get('group_by_length')} != {expected_group_by_length}"
        )
    if int(data.get("dataset_len", -1)) != int(expected_dataset_len):
        raise ValueError(
            f"Sampler dataset_len mismatch in {state_path}: "
            f"{data.get('dataset_len')} != {expected_dataset_len}"
        )
    if int(data.get("mega_batch_size", -1)) != max(1, int(mega_batch_size)):
        raise ValueError(
            f"Sampler mega_batch_size mismatch in {state_path}: "
            f"{data.get('mega_batch_size')} != {max(1, int(mega_batch_size))}"
        )
    exp_e0_sha = epoch_order_sha256(
        compute_epoch_sampler_indices(
            lengths,
            mega_batch_size=mega_batch_size,
            seed=expected_seed,
            epoch=0,
            group_by_length=expected_group_by_length,
        )
    )
    if data.get("epoch0_order_sha256") != exp_e0_sha:
        raise ValueError(
            f"Sampler epoch0_order_sha256 mismatch in {state_path}: "
            f"ckpt={data.get('epoch0_order_sha256')} != current={exp_e0_sha}"
        )
    cur_ep = int(data.get("current_epoch", 0))
    exp_cur_sha = epoch_order_sha256(
        compute_epoch_sampler_indices(
            lengths,
            mega_batch_size=mega_batch_size,
            seed=expected_seed,
            epoch=cur_ep,
            group_by_length=expected_group_by_length,
        )
    )
    if data.get("current_epoch_order_sha256") != exp_cur_sha:
        raise ValueError(
            f"Sampler current_epoch_order_sha256 mismatch in {state_path}: "
            f"ckpt={data.get('current_epoch_order_sha256')} != current={exp_cur_sha}"
        )
    return data


def _make_deterministic_sampler_callback_cls() -> type:
    from transformers import TrainerCallback

    class _Callback(TrainerCallback):
        def __init__(
            self,
            *,
            seed: int,
            group_by_length: bool,
            dataset_len: int,
            lengths: Sequence[int],
            mega_batch_size: int,
        ) -> None:
            self.seed = int(seed)
            self.group_by_length = bool(group_by_length)
            self.dataset_len = int(dataset_len)
            self.lengths = [int(x) for x in lengths]
            self.mega_batch_size = max(1, int(mega_batch_size))

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if ckpt_dir.is_dir():
                cur_epoch = int(math.floor(float(getattr(state, "epoch", 0.0) or 0.0)))
                write_sampler_state_file(
                    ckpt_dir,
                    seed=self.seed,
                    group_by_length=self.group_by_length,
                    dataset_len=self.dataset_len,
                    lengths=self.lengths,
                    mega_batch_size=self.mega_batch_size,
                    current_epoch=cur_epoch,
                )

    return _Callback


def DeterministicSamplerCheckpointCallback(
    *,
    seed: int,
    group_by_length: bool,
    dataset_len: int,
    lengths: Sequence[int],
    mega_batch_size: int,
) -> Any:
    """Create a ``TrainerCallback`` persisting ``capri_sampler_state.json`` on every checkpoint save."""
    cls = _make_deterministic_sampler_callback_cls()
    return cls(
        seed=seed,
        group_by_length=group_by_length,
        dataset_len=dataset_len,
        lengths=lengths,
        mega_batch_size=mega_batch_size,
    )


def _build_deterministic_resumable_trainer_cls(base_trainer_cls: type) -> type:
    class _Trainer(base_trainer_cls):
        def __init__(
            self,
            *args: Any,
            capri_sampler_seed: int = 42,
            capri_group_by_length: bool = True,
            **kwargs: Any,
        ) -> None:
            self._capri_sampler_seed = int(capri_sampler_seed)
            self._capri_group_by_length = bool(capri_group_by_length)
            self._capri_epoch_sampler: DeterministicEpochSampler | None = None
            super().__init__(*args, **kwargs)

        def _get_train_sampler(self, train_dataset: Any = None) -> Any:
            ds = self.train_dataset if train_dataset is None else train_dataset
            if ds is None:
                return None
            lengths = [len(ds[i]["input_ids"]) for i in range(len(ds))]
            mega_bs = max(1, int(self.args.train_batch_size) * int(self.args.gradient_accumulation_steps))
            self._capri_epoch_sampler = DeterministicEpochSampler(
                lengths=lengths,
                mega_batch_size=mega_bs,
                seed=self._capri_sampler_seed,
                group_by_length=self._capri_group_by_length,
            )
            return self._capri_epoch_sampler

        def _run_epoch(self, *args: Any, **kwargs: Any) -> Any:
            epoch_val = kwargs.get("epoch")
            if epoch_val is None and len(args) >= 2:
                epoch_val = args[1]
            if self._capri_epoch_sampler is not None and epoch_val is not None:
                self._capri_epoch_sampler.set_epoch(int(epoch_val))
            return super()._run_epoch(*args, **kwargs)

    _Trainer.__name__ = "_DeterministicResumableSFTTrainer"
    return _Trainer


def get_deterministic_resumable_trainer_cls(base_trainer_cls: type | None = None) -> type:
    """Lazily construct ``_DeterministicResumableSFTTrainer`` without eager ``transformers`` import."""
    if base_trainer_cls is None:
        from transformers import Trainer

        base_trainer_cls = Trainer
    return _build_deterministic_resumable_trainer_cls(base_trainer_cls)


def compute_effective_save_steps(
    save_steps: int,
    eval_steps: int | None,
    *,
    load_best_model_at_end: bool,
    has_eval_dataset: bool,
) -> int:
    """Return effective ``save_steps`` after ``load_best_model_at_end`` alignment."""
    eff_save_steps = int(save_steps)
    use_best = bool(has_eval_dataset and load_best_model_at_end)
    if (
        use_best
        and eval_steps is not None
        and int(eval_steps) > 0
        and (eff_save_steps % int(eval_steps) != 0)
    ):
        eff_save_steps = int(eval_steps)
    return eff_save_steps


def select_sft_trainer_cls_and_sampler_opt_in(
    *,
    base_trainer_cls: type,
    cfg: SFTTrainConfig,
    use_custom_length_sampler: bool,
) -> tuple[type, bool]:
    """Select Trainer subclass and opt-in deterministic sampler flag.

    Preserves exact ``origin/v2`` Colab sampling order whenever deterministic Spot
    resume is NOT explicitly opted into.
    """
    opt_in = bool(cfg.require_deterministic_resume and cfg.allow_resume)
    if opt_in:
        return _build_deterministic_resumable_trainer_cls(base_trainer_cls), True
    if use_custom_length_sampler:
        from transformers.trainer_pt_utils import LengthGroupedSampler

        class _LengthGroupedSFTTrainer(base_trainer_cls):
            def _get_train_sampler(self, train_dataset: Any = None) -> Any:
                ds = self.train_dataset if train_dataset is None else train_dataset
                if ds is None:
                    return None
                lengths = [len(ds[i]["input_ids"]) for i in range(len(ds))]
                return LengthGroupedSampler(
                    self.args.train_batch_size * self.args.gradient_accumulation_steps,
                    dataset=ds,
                    lengths=lengths,
                )

        return _LengthGroupedSFTTrainer, False
    return base_trainer_cls, False


def _sha256_file_local(path: Path, chunk_size: int = 1024 * 1024) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def upload_spot_checkpoint_with_marker(
    ckpt_dir: Path,
    dest_uri: str,
    *,
    global_step: int,
    require_sampler_state: bool = False,
) -> Path:
    """Upload all checkpoint files first, then publish completion marker strictly LAST."""
    base_dest = dest_uri.rstrip("/")
    marker_path = ckpt_dir / CHECKPOINT_COMPLETE_FILENAME
    if require_sampler_state:
        required = list(REQUIRED_RESUME_CHECKPOINT_FILES) + [SAMPLER_STATE_FILENAME]
        missing = [f for f in required if not (ckpt_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Cannot mark Spot checkpoint {ckpt_dir} complete; missing files: {', '.join(missing)}"
            )

    files_sha256: dict[str, str] = {}

    def _upload_tree(cur_dir: Path, cur_dest: str, rel_prefix: str) -> None:
        for entry in sorted(cur_dir.iterdir()):
            if entry.name == CHECKPOINT_COMPLETE_FILENAME:
                continue
            rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            if entry.is_dir():
                _upload_tree(entry, f"{cur_dest}/{entry.name}", rel)
            else:
                files_sha256[rel] = _sha256_file_local(entry)
                gcs_cp(str(entry), f"{cur_dest}/{entry.name}", recursive=False)

    _upload_tree(ckpt_dir, base_dest, "")
    payload = {
        "marker_version": CHECKPOINT_COMPLETE_VERSION,
        "global_step": int(global_step),
        "checkpoint_name": ckpt_dir.name,
        "has_sampler_state": bool((ckpt_dir / SAMPLER_STATE_FILENAME).is_file()),
        "files_sha256": files_sha256,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    marker_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    gcs_cp(str(marker_path), f"{base_dest}/{CHECKPOINT_COMPLETE_FILENAME}", recursive=False)
    return marker_path


def build_sft_training_kwargs(
    args_cls: Any,
    *,
    group_by_length: bool,
    base_kwargs: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Build TrainingArguments/SFTConfig kwargs compatible with transformers >=5.19
    (which replaced ``group_by_length`` with ``train_sampling_strategy='group_by_length'``)
    and earlier transformers 5.x releases, falling back to a custom ``LengthGroupedSampler``
    if neither parameter is exposed by ``args_cls``.
    """
    params = inspect.signature(args_cls.__init__).parameters
    kwargs = dict(base_kwargs)
    kwargs.pop("group_by_length", None)
    use_custom_length_sampler = False

    if group_by_length:
        if "train_sampling_strategy" in params:
            kwargs["train_sampling_strategy"] = "group_by_length"
        elif "group_by_length" in params:
            kwargs["group_by_length"] = True
        else:
            use_custom_length_sampler = True

    if (
        "gradient_checkpointing" in kwargs
        and "gradient_checkpointing" not in params
        and "activation_checkpointing" in params
    ):
        kwargs["activation_checkpointing"] = kwargs.pop("gradient_checkpointing")
    if (
        "gradient_checkpointing_kwargs" in kwargs
        and "gradient_checkpointing_kwargs" not in params
        and "activation_checkpointing_kwargs" in params
    ):
        kwargs["activation_checkpointing_kwargs"] = kwargs.pop("gradient_checkpointing_kwargs")

    return kwargs, use_custom_length_sampler


def verify_best_checkpoint_manifest(
    manifest: dict[str, Any],
    *,
    require_path_exists: bool = True,
) -> list[str]:
    """Verify that a saved ``training_manifest.json`` records a confirmed best checkpoint
    (valid path, finite ``best_eval_loss``, and ``lm_only_lora_verified=True``).
    """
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
            val = float(best_eval)
            if not math.isfinite(val):
                errors.append("non_finite_best_eval_loss")
        except (TypeError, ValueError):
            errors.append("invalid_best_eval_loss")

    return errors


def _make_assistant_only_collator(tokenizer: Any) -> Any:
    """Create a PyTorch collator preserving precomputed role/span-based assistant-only labels
    (falling back to ``mask_gemma4_non_assistant_labels`` only when ``labels`` is absent).
    """
    import torch

    markers = Gemma4TurnTokenIds.from_tokenizer(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            ids = list(f["input_ids"])
            mask = list(f.get("attention_mask") or [1] * len(ids))
            if "labels" in f and len(f["labels"]) == len(ids):
                labels = [int(x) for x in f["labels"]]
            else:
                labels = mask_gemma4_non_assistant_labels(ids, markers)
            pad_n = max_len - len(ids)
            if pad_n > 0:
                ids = ids + [pad_id] * pad_n
                mask = mask + [0] * pad_n
                labels = labels + [IGNORE_INDEX] * pad_n
            batch_input_ids.append(ids)
            batch_attention_mask.append(mask)
            batch_labels.append(labels)

        input_ids_t = torch.tensor(batch_input_ids, dtype=torch.long)
        return {
            "input_ids": input_ids_t,
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "mm_token_type_ids": torch.zeros_like(input_ids_t),
            "token_type_ids": torch.zeros_like(input_ids_t),
        }

    return collate


def _make_gemma4_fallback_collator(tokenizer: Any) -> Any:
    """Fallback full-sequence SFT collator (``--no-assistant-only-loss``) injecting Gemma 4 token type IDs."""
    import torch

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            ids = list(f["input_ids"])
            mask = list(f.get("attention_mask") or [1] * len(ids))
            pad_n = max_len - len(ids)
            if pad_n > 0:
                ids = ids + [pad_id] * pad_n
                mask = mask + [0] * pad_n
            labels = [IGNORE_INDEX if tok == pad_id else int(tok) for tok in ids]
            batch_input_ids.append(ids)
            batch_attention_mask.append(mask)
            batch_labels.append(labels)

        input_ids_t = torch.tensor(batch_input_ids, dtype=torch.long)
        return {
            "input_ids": input_ids_t,
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "mm_token_type_ids": torch.zeros_like(input_ids_t),
            "token_type_ids": torch.zeros_like(input_ids_t),
        }

    return collate


def tokenize_and_filter_sft_rows(
    rows: Sequence[dict[str, Any]],
    *,
    processor: Any,
    tokenizer: Any,
    markers: Gemma4TurnTokenIds,
    max_seq_len: int,
    enable_thinking: bool = False,
    assistant_only_loss: bool = True,
    template_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Tokenize SFT rows WITHOUT truncation and DROP any example exceeding ``max_seq_len``.

    Computes exact role/span-based assistant-only ``labels`` directly from message roles
    via the chat template (immune to literal ``<tool_response|>``, ``<|turn>``, ``<turn|>``
    inside untrusted tool/user outputs). Never truncates an example.
    """
    tokenized_records: list[dict[str, Any]] = []
    skipped_over_length = 0
    skipped_no_assistant = 0
    max_dropped_tokens = 0
    max_kept_tokens = 0

    for row in rows:
        if assistant_only_loss:
            ids, attn_mask, labels, _ = build_assistant_only_labels_from_messages(
                row,
                processor=processor,
                tokenizer=tokenizer,
                template_path=template_path,
                enable_thinking=enable_thinking,
            )
        else:
            rendered = (
                format_sft_example(row, processor=processor, enable_thinking=enable_thinking)
                if processor is not None
                else render_with_local_jinja(
                    row, template_path=template_path, enable_thinking=enable_thinking
                )
            )
            encoded = tokenizer(
                rendered,
                truncation=False,
                add_special_tokens=False,
            )
            ids = [int(x) for x in encoded["input_ids"]]
            raw_mask = encoded.get("attention_mask")
            attn_mask = [int(x) for x in raw_mask] if raw_mask is not None else [1] * len(ids)
            labels = list(ids)

        if len(ids) > max_seq_len:
            skipped_over_length += 1
            if len(ids) > max_dropped_tokens:
                max_dropped_tokens = len(ids)
            continue
        if assistant_only_loss and all(lbl == IGNORE_INDEX for lbl in labels):
            skipped_no_assistant += 1
            continue
        if len(ids) > max_kept_tokens:
            max_kept_tokens = len(ids)
        rec_out: dict[str, Any] = {
            "input_ids": ids,
            "attention_mask": attn_mask,
        }
        if assistant_only_loss:
            rec_out["labels"] = labels
        tokenized_records.append(rec_out)

    filter_stats = {
        "total_rows": len(rows),
        "kept": len(tokenized_records),
        "skipped_over_length": skipped_over_length,
        "skipped_no_assistant": skipped_no_assistant,
        "max_kept_tokens": max_kept_tokens,
        "max_dropped_tokens": max_dropped_tokens,
    }
    return tokenized_records, filter_stats


def run_training(cfg: SFTTrainConfig) -> Path:
    """Execute full QLoRA SFT training on GPU."""
    import peft
    import torch
    from datasets import Dataset
    from packaging.version import Version
    from peft import LoraConfig
    from transformers import (
        AutoConfig,
        AutoModelForMultimodalLM,
        AutoProcessor,
        BitsAndBytesConfig,
        TrainerCallback,
    )
    from trl import SFTConfig, SFTTrainer

    if "gemma-4" in cfg.base_model.lower() and Version(peft.__version__) < Version("0.19.0"):
        raise RuntimeError(
            f"peft>=0.19.0 is required for native Gemma 4 LoRA defaults; found {peft.__version__}"
        )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_gcs_cache"

    resume_ckpt_path: Path | None = None
    resume_ckpt_meta: dict[str, Any] | None = None
    resume_start_step = 0
    resume_verification_holder: dict[str, Any] = {}
    if cfg.resume_from_checkpoint:
        resume_ckpt_path = Path(cfg.resume_from_checkpoint)
        resume_ckpt_meta = load_resume_checkpoint_metadata(resume_ckpt_path)
        resume_start_step = int(resume_ckpt_meta["global_step"])

    train_path = resolve_input_file(cfg.train_file, cache_dir, cfg.gcs_uri)
    val_path = (
        resolve_input_file(cfg.val_file, cache_dir, cfg.gcs_uri) if cfg.val_file else None
    )

    hf_rev_kwargs: dict[str, Any] = {}
    if cfg.model_revision and not Path(cfg.base_model).exists():
        hf_rev_kwargs["revision"] = cfg.model_revision

    processor = AutoProcessor.from_pretrained(cfg.base_model, **hf_rev_kwargs)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    else:
        gpu_name = "CPU"
        vram_gib = 0.0

    batch_eff = max(1, cfg.batch_size * cfg.grad_accum)
    gpu_profile = resolve_gpu_training_profile(
        gpu_name,
        vram_gib,
        batch_eff=batch_eff,
        pin_qlora_profile=cfg.pin_qlora_profile,
    )
    if resume_ckpt_meta is not None:
        locked_profile = resolve_resume_training_profile(resume_ckpt_meta, cfg, gpu_profile)
        eff_load_in_4bit = bool(locked_profile["load_in_4bit"])
        eff_gc = bool(locked_profile["gradient_checkpointing"])
        eff_bs = int(locked_profile["batch_size"])
        eff_ga = int(locked_profile["grad_accum"])
        eff_eval_bs = int(locked_profile["eval_batch_size"])
        eff_group_by_len = bool(locked_profile["group_by_length"])
        eff_optim = str(locked_profile["optim"])
        gpu_cu_per_hour = float(locked_profile["est_cu_per_hour"])
        eff_export_reserve = max(float(cfg.export_reserve_cu), float(locked_profile["export_reserve_cu"]))
        eff_export_hours = float(locked_profile["est_export_hours"])
        print(
            f"[RESUME_PROFILE_LOCKED] checkpoint={resume_ckpt_path} start_step={resume_start_step} "
            f"ckpt_max_steps={resume_ckpt_meta['max_steps']} "
            f"profile={json.dumps(locked_profile, ensure_ascii=False)}",
            flush=True,
        )
    elif cfg.auto_gpu_profile and torch.cuda.is_available():
        eff_load_in_4bit = bool(gpu_profile["load_in_4bit"])
        eff_gc = bool(gpu_profile["gradient_checkpointing"])
        eff_bs = int(gpu_profile["batch_size"])
        eff_ga = int(gpu_profile["grad_accum"])
        eff_eval_bs = int(gpu_profile["eval_batch_size"])
        eff_group_by_len = bool(gpu_profile["group_by_length"])
        eff_optim = str(gpu_profile["optim"])
        gpu_cu_per_hour = float(gpu_profile["est_cu_per_hour"])
        eff_export_reserve = max(float(cfg.export_reserve_cu), float(gpu_profile["export_reserve_cu"]))
        eff_export_hours = float(gpu_profile["est_export_hours"])
    else:
        eff_load_in_4bit = True if cfg.pin_qlora_profile else bool(cfg.load_in_4bit)
        eff_gc = bool(cfg.gradient_checkpointing)
        eff_bs = int(cfg.batch_size)
        eff_ga = int(cfg.grad_accum)
        eff_eval_bs = int(cfg.eval_batch_size or cfg.batch_size)
        eff_group_by_len = bool(cfg.group_by_length)
        eff_optim = "paged_adamw_8bit" if eff_load_in_4bit else "adamw_torch_fused"
        gpu_cu_per_hour = float(gpu_profile["est_cu_per_hour"])
        eff_export_reserve = float(cfg.export_reserve_cu)
        eff_export_hours = float(gpu_profile["est_export_hours"])

    print(
        f"[GPU_PROFILE] gpu={gpu_name} ({vram_gib:.1f} GiB) | tier={gpu_profile['tier']} | "
        f"4bit={eff_load_in_4bit} gc={eff_gc} bs={eff_bs} ga={eff_ga} (batch_eff={eff_bs * eff_ga}) "
        f"eval_bs={eff_eval_bs} group_by_length={eff_group_by_len} optim={eff_optim}",
        flush=True,
    )

    sdpa_probe = probe_gemma4_sdpa_kernels()
    print(f"[SDPA_PROBE] {json.dumps(sdpa_probe)}", flush=True)

    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16,
        )
        if eff_load_in_4bit
        else None
    )

    resolved_attn = resolve_attn_implementation(cfg.attn_implementation, cfg.base_model)
    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "dtype": torch.bfloat16,
        **hf_rev_kwargs,
    }
    if bnb_config is not None:
        load_kwargs["quantization_config"] = bnb_config
    try:
        model = AutoModelForMultimodalLM.from_pretrained(
            cfg.base_model,
            attn_implementation=resolved_attn,
            **load_kwargs,
        )
    except (TypeError, ValueError) as exc:
        if not isinstance(resolved_attn, dict):
            raise
        print(
            f"[ATTN] Direct dict attn_implementation failed ({exc}); "
            "falling back to per-subconfig AutoConfig override."
        )
        model_cfg = AutoConfig.from_pretrained(cfg.base_model, **hf_rev_kwargs)
        for sub_name, sub_attn in resolved_attn.items():
            sub_cfg = getattr(model_cfg, sub_name, None)
            if sub_cfg is not None:
                setattr(sub_cfg, "_attn_implementation", sub_attn)
        model = AutoModelForMultimodalLM.from_pretrained(
            cfg.base_model,
            config=model_cfg,
            **load_kwargs,
        )

    actual_attn = _describe_model_attn(model)
    print(f"[ATTN] Requested={cfg.attn_implementation} | Resolved={json.dumps(actual_attn)}")
    model.config.use_cache = False
    if eff_gc:
        model.enable_input_require_grads()

    lora_config = LoraConfig(**build_lora_config_dict(cfg))

    def _build_dataset(
        jsonl_path: Path, split_name: str, *, log_preview: bool = False
    ) -> tuple[Dataset, dict[str, Any]]:
        rows = load_jsonl_rows(jsonl_path)
        weighting_stats: dict[str, Any] | None = None
        if split_name == "train" and (cfg.subtype_weights or abs(cfg.multiturn_weight - 1.0) > 1e-9):
            rows, weighting_stats = apply_sft_subtype_weights(
                rows,
                subtype_weights=cfg.subtype_weights,
                multiturn_weight=cfg.multiturn_weight,
                seed=cfg.seed,
            )
            print(
                f"[SUBTYPE_WEIGHTS:train] applied={weighting_stats['applied']} "
                f"capri_reweighted={weighting_stats['capri_rows_reweighted']} "
                f"open_preserved={weighting_stats['open_rows_preserved']}",
                flush=True,
            )
        markers = Gemma4TurnTokenIds.from_tokenizer(tokenizer)
        tokenized_records, filter_stats = tokenize_and_filter_sft_rows(
            rows,
            processor=processor,
            tokenizer=tokenizer,
            markers=markers,
            max_seq_len=cfg.max_seq_len,
            enable_thinking=cfg.enable_thinking,
            assistant_only_loss=cfg.assistant_only_loss,
        )

        if filter_stats["skipped_over_length"]:
            print(
                f"[WARN] Dropped {filter_stats['skipped_over_length']} over-length examples in "
                f"{split_name} (exceeded max_seq_len={cfg.max_seq_len}, "
                f"max_dropped_tokens={filter_stats['max_dropped_tokens']}); truncation is disabled.",
                file=sys.stderr,
            )
        if filter_stats["skipped_no_assistant"]:
            print(
                f"[WARN] Dropped {filter_stats['skipped_no_assistant']} examples in {split_name} "
                "with zero trainable assistant tokens.",
                file=sys.stderr,
            )
        if not tokenized_records:
            raise ValueError(f"No usable SFT training records loaded from {jsonl_path}")

        mask_stats = compute_trainable_token_stats(
            tokenized_records,
            markers,
            assistant_only_loss=cfg.assistant_only_loss,
        )
        mask_stats["length_filter"] = filter_stats
        if weighting_stats is not None:
            mask_stats["subtype_weighting"] = weighting_stats
        print(
            f"[MASK_STATS:{split_name}] examples={mask_stats['num_examples']} "
            f"total_tokens={mask_stats['total_tokens']} "
            f"trainable_tokens={mask_stats['trainable_tokens']} "
            f"trainable_pct={mask_stats['trainable_pct']:.2f}% "
            f"(per-example ratio min={mask_stats['per_example_ratio_min']:.4f}, "
            f"median={mask_stats['per_example_ratio_median']:.4f}, "
            f"max={mask_stats['per_example_ratio_max']:.4f}; "
            f"trainable_tok min={mask_stats['per_example_trainable_min']}, "
            f"median={mask_stats['per_example_trainable_median']}, "
            f"max={mask_stats['per_example_trainable_max']}; "
            f"zero_trainable={mask_stats['zero_trainable_examples']})"
        )

        if log_preview:
            preview_idx = select_preview_sample_index(tokenized_records, markers)
            preview_ids = tokenized_records[preview_idx]["input_ids"]
            preview_labels = (
                tokenized_records[preview_idx]["labels"]
                if "labels" in tokenized_records[preview_idx]
                else (
                    mask_gemma4_non_assistant_labels(preview_ids, markers)
                    if cfg.assistant_only_loss
                    else list(preview_ids)
                )
            )
            preview_text = format_masked_sample_preview(preview_ids, preview_labels, tokenizer)
            print(f"[MASK_PREVIEW:{split_name} idx={preview_idx}]\n{preview_text}")

        return Dataset.from_list(tokenized_records), mask_stats

    train_dataset, train_mask_stats = _build_dataset(train_path, "train", log_preview=True)
    eval_dataset: Dataset | None = None
    eval_mask_stats: dict[str, Any] | None = None
    if val_path:
        eval_dataset, eval_mask_stats = _build_dataset(val_path, "val", log_preview=False)

    use_deterministic_sampler = bool(cfg.require_deterministic_resume and cfg.allow_resume)
    callbacks: list[Any] = []
    if use_deterministic_sampler:
        train_lengths = [len(train_dataset[i]["input_ids"]) for i in range(len(train_dataset))]
        sampler_mega_bs = max(1, int(eff_bs) * int(eff_ga))
        if resume_ckpt_path is not None:
            verify_resumable_sampler_checkpoint(
                resume_ckpt_path,
                expected_seed=cfg.seed,
                expected_group_by_length=eff_group_by_len,
                expected_dataset_len=len(train_dataset),
                lengths=train_lengths,
                mega_batch_size=sampler_mega_bs,
            )
        callbacks.append(
            DeterministicSamplerCheckpointCallback(
                seed=cfg.seed,
                group_by_length=eff_group_by_len,
                dataset_len=len(train_dataset),
                lengths=train_lengths,
                mega_batch_size=sampler_mega_bs,
            )
        )

    if cfg.gcs_uri:
        gcs_ckpt_uri = f"{cfg.gcs_uri}/checkpoints"

        class GCSSyncCallback(TrainerCallback):
            def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
                ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                if ckpt_dir.exists():
                    dest_uri = f"{gcs_ckpt_uri}/{ckpt_dir.name}"
                    print(f"[GCS] Syncing {ckpt_dir} -> {dest_uri}/")
                    if use_deterministic_sampler:
                        upload_spot_checkpoint_with_marker(
                            ckpt_dir,
                            dest_uri,
                            global_step=int(state.global_step),
                            require_sampler_state=True,
                        )
                    else:
                        gcs_upload_dir_contents(ckpt_dir, dest_uri)

        callbacks.append(GCSSyncCallback())

    use_best = bool(eval_dataset is not None and cfg.load_best_model_at_end)
    eff_eval_steps = cfg.eval_steps if eval_dataset is not None else None
    eff_save_steps = compute_effective_save_steps(
        cfg.save_steps,
        eff_eval_steps,
        load_best_model_at_end=cfg.load_best_model_at_end,
        has_eval_dataset=eval_dataset is not None,
    )
    if eff_save_steps != cfg.save_steps:
        print(
            f"[WARN] save_steps ({cfg.save_steps}) is not a multiple of eval_steps ({eff_eval_steps}) "
            f"with load_best_model_at_end=True; aligning save_steps={eff_save_steps}.",
            flush=True,
        )
    if use_deterministic_sampler and eff_save_steps > 25:
        raise ValueError(
            f"Spot deterministic SFT requires effective save_steps <= 25, got {eff_save_steps} "
            f"(save_steps={cfg.save_steps}, eval_steps={eff_eval_steps}, load_best_model_at_end={use_best})."
        )

    steps_per_epoch = max(1, math.ceil(len(train_dataset) / max(1, eff_bs * eff_ga)))
    planned_total_steps = (
        cfg.max_steps if cfg.max_steps > 0 else max(1, int(round(steps_per_epoch * cfg.epochs)))
    )
    if resume_ckpt_meta is not None:
        resolve_resume_training_profile(
            resume_ckpt_meta,
            cfg,
            gpu_profile,
            planned_total_steps=planned_total_steps,
        )
        callbacks.append(
            ResumeIntegrityCallback(
                ckpt_meta=resume_ckpt_meta,
                base_lr=cfg.lr,
                has_eval_dataset=eval_dataset is not None,
                eval_steps=eff_eval_steps,
                verification_holder=resume_verification_holder,
            )
        )

    forecast_holder: dict[str, Any] = {}
    fallback_triggered = {"flag": False}
    stop_file_triggered = {"flag": False}

    callbacks.append(
        SpeedForecastAndBudgetCallback(
            cfg=cfg,
            out_dir=out_dir,
            gpu_name=gpu_name,
            gpu_profile=gpu_profile,
            planned_total_steps=planned_total_steps,
            val_examples=len(eval_dataset) if eval_dataset is not None else 0,
            eval_steps=eff_eval_steps,
            batch_eff=eff_bs * eff_ga,
            gpu_cu_per_hour=gpu_cu_per_hour,
            export_reserve_cu=eff_export_reserve,
            est_export_hours=eff_export_hours,
            has_eval_dataset=eval_dataset is not None,
            start_step=resume_start_step,
            forecast_holder=forecast_holder,
            fallback_triggered=fallback_triggered,
            stop_file_triggered=stop_file_triggered,
        )
    )

    sft_args_kwargs, use_custom_length_sampler = build_sft_training_kwargs(
        SFTConfig,
        group_by_length=eff_group_by_len,
        base_kwargs={
            "output_dir": str(out_dir),
            "run_name": cfg.run_name,
            "num_train_epochs": cfg.epochs,
            "max_steps": cfg.max_steps,
            "per_device_train_batch_size": eff_bs,
            "per_device_eval_batch_size": eff_eval_bs,
            "gradient_accumulation_steps": eff_ga,
            "learning_rate": cfg.lr,
            "warmup_steps": cfg.warmup_ratio,
            "weight_decay": cfg.weight_decay,
            "lr_scheduler_type": cfg.lr_scheduler_type,
            "optim": eff_optim,
            "bf16": True,
            "tf32": torch.cuda.is_available(),
            "dataloader_num_workers": 2 if torch.cuda.is_available() else 0,
            "dataloader_pin_memory": torch.cuda.is_available(),
            "gradient_checkpointing": eff_gc,
            "gradient_checkpointing_kwargs": {"use_reentrant": False} if eff_gc else None,
            "max_length": cfg.max_seq_len,
            "packing": False,
            "dataset_kwargs": {"skip_prepare_dataset": True},
            "logging_steps": cfg.logging_steps,
            "save_strategy": "steps",
            "save_steps": eff_save_steps,
            "save_total_limit": 3,
            "eval_strategy": "steps" if eval_dataset is not None else "no",
            "eval_steps": eff_eval_steps,
            "load_best_model_at_end": use_best,
            "metric_for_best_model": "eval_loss" if use_best else None,
            "greater_is_better": False if use_best else None,
            "seed": cfg.seed,
            "report_to": cfg.report_to,
            "remove_unused_columns": False,
        },
    )
    sft_args = SFTConfig(**sft_args_kwargs)

    collator = (
        _make_assistant_only_collator(tokenizer)
        if cfg.assistant_only_loss
        else _make_gemma4_fallback_collator(tokenizer)
    )

    trainer_cls, det_enabled = select_sft_trainer_cls_and_sampler_opt_in(
        base_trainer_cls=SFTTrainer,
        cfg=cfg,
        use_custom_length_sampler=use_custom_length_sampler,
    )
    trainer_extra_kwargs: dict[str, Any] = (
        {
            "capri_sampler_seed": cfg.seed,
            "capri_group_by_length": eff_group_by_len,
        }
        if det_enabled
        else {}
    )

    trainer = trainer_cls(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=callbacks,
        **trainer_extra_kwargs,
    )

    lora_module_paths = sorted(
        {
            ".".join(parts[: parts.index("lora_A")])
            for name, _ in trainer.model.named_parameters()
            if "lora_A" in (parts := name.split(".")) and parts.index("lora_A") > 0
        }
    )
    lora_leaf_names = validate_lm_only_lora_module_paths(lora_module_paths)
    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    print(
        f"[LORA] target_modules={cfg.target_modules} | matched_modules={len(lora_module_paths)} | "
        f"matched_leaf_types={lora_leaf_names} | "
        f"trainable_params={trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / max(1, total_params):.3f}%)"
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.monotonic()
    if resume_ckpt_path is not None:
        trainer.train(resume_from_checkpoint=str(resume_ckpt_path))
    else:
        trainer.train()
    elapsed = time.monotonic() - t0
    if fallback_triggered["flag"]:
        raise SystemExit(OVER_BUDGET_EXIT_CODE)
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    global_steps = int(getattr(trainer.state, "global_step", 0) or 0)
    steps_executed = max(1, global_steps - resume_start_step)
    sec_per_step = round(elapsed / steps_executed, 2) if global_steps > 0 else 0.0
    print(
        f"[BENCH] steps={global_steps} steps_executed={steps_executed} resume_start_step={resume_start_step} "
        f"elapsed_s={elapsed:.2f} sec_per_step={sec_per_step:.2f} peak_vram_mib={peak_vram_mib:.1f}"
    )

    adapter_dir = out_dir / "final_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    best_ckpt = getattr(trainer.state, "best_model_checkpoint", None)
    best_eval_loss = getattr(trainer.state, "best_metric", None)
    best_ckpt_verified = bool(
        isinstance(best_ckpt, str)
        and best_ckpt.strip()
        and Path(best_ckpt).exists()
        and best_eval_loss is not None
        and math.isfinite(float(best_eval_loss))
    )
    log_history = list(getattr(trainer.state, "log_history", []) or [])
    train_loss_curve = [
        {"step": int(e["step"]), "loss": float(e["loss"])}
        for e in log_history
        if "loss" in e and "step" in e
    ]
    eval_loss_curve = [
        {"step": int(e["step"]), "eval_loss": float(e["eval_loss"])}
        for e in log_history
        if "eval_loss" in e and "step" in e
    ]

    raw_epoch = getattr(trainer.state, "epoch", None)
    completed_epochs = (
        round(float(raw_epoch), 6)
        if raw_epoch is not None and not isinstance(raw_epoch, bool)
        else round(global_steps / max(1, steps_per_epoch), 6)
    )
    completed_full_epochs = bool(
        (not stop_file_triggered["flag"])
        and global_steps >= planned_total_steps
        and completed_epochs + 1e-3 >= float(cfg.epochs)
    )

    manifest = {
        "stage": "sft_qlora",
        "run_name": cfg.run_name,
        "base_model": cfg.base_model,
        "model_revision": cfg.model_revision,
        "train_examples": len(train_dataset),
        "eval_examples": len(eval_dataset) if eval_dataset is not None else 0,
        "planned_total_steps": planned_total_steps,
        "target_epochs": float(cfg.epochs),
        "completed_epochs": completed_epochs,
        "completed_full_epochs": completed_full_epochs,
        "train_mask_stats": train_mask_stats,
        "eval_mask_stats": eval_mask_stats,
        "resolved_attn": actual_attn,
        "gpu_profile": {
            "gpu_name": gpu_name,
            "vram_gib": round(vram_gib, 1),
            "tier": gpu_profile["tier"],
            "load_in_4bit": eff_load_in_4bit,
            "gradient_checkpointing": eff_gc,
            "batch_size": eff_bs,
            "grad_accum": eff_ga,
            "eval_batch_size": eff_eval_bs,
            "group_by_length": eff_group_by_len,
            "train_sampling_strategy": sft_args_kwargs.get("train_sampling_strategy"),
            "custom_length_sampler": use_custom_length_sampler,
            "optim": eff_optim,
        },
        "sdpa_kernel_probe": sdpa_probe,
        "speed_forecast": forecast_holder,
        "graceful_budget_stop_triggered": stop_file_triggered["flag"],
        "lora_matched_module_count": len(lora_module_paths),
        "lora_matched_leaf_types": lora_leaf_names,
        "lm_only_lora_verified": True,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "global_steps": global_steps,
        "resumed_from_checkpoint": str(resume_ckpt_path) if resume_ckpt_path is not None else None,
        "resume_start_step": resume_start_step,
        "steps_executed": steps_executed,
        "resume_verification": resume_verification_holder if resume_ckpt_path is not None else None,
        "best_model_checkpoint": best_ckpt,
        "best_eval_loss": best_eval_loss,
        "best_checkpoint_verified": best_ckpt_verified,
        "adapter_gcs_uri": f"{cfg.gcs_uri}/adapter" if cfg.gcs_uri else None,
        "train_loss_curve": train_loss_curve,
        "eval_loss_curve": eval_loss_curve,
        "elapsed_seconds": round(elapsed, 2),
        "sec_per_step": sec_per_step,
        "peak_vram_mib": peak_vram_mib,
        "config": asdict(cfg),
    }
    manifest_path = adapter_dir / "training_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if cfg.gcs_uri:
        gcs_adapter_uri = f"{cfg.gcs_uri}/adapter"
        print(f"[GCS] Uploading final adapter {adapter_dir} -> {gcs_adapter_uri}/")
        gcs_upload_dir_contents(adapter_dir, gcs_adapter_uri)

    return adapter_dir


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_args(argv)
    if cfg.dry_run:
        run_dry_run(cfg)
        return 0
    run_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
