#!/usr/bin/env python3
"""Single-trial runner for Capri Gemma 4 E4B Autoresearch (v2).

IMMUTABLE HARNESS FILE — an autoresearch agent MUST NEVER edit this file.

Runs one isolated trial for a validated ``ar/recipe.yaml``:
1. Validates ``recipe.yaml`` strictly against ``ar/recipe_schema.py`` (fail-closed).
2. Materializes & SHA-256-verifies Stage B ``train_subset`` (512) and ``dev_40`` (40)
   plus full ``val.jsonl`` (160) via ``ar/splits.py``.
3. Trains QLoRA on the fixed L4 profile (4-bit NF4, BF16, SDPA text attention,
   ``bs=2, ga=8, batch_eff=16``, ``paged_adamw_8bit``, assistant-only loss masking,
   LM-only LoRA with multimodal towers excluded) for a fixed wall-clock budget
   (default ``900 s`` = 15 min) with a dynamic horizon-calibrated LR scheduler whose
   total horizon equals the actual executed steps.
4. Evaluates ``eval_loss`` on ALL 160 ``val.jsonl`` rows at FIXED ``max_seq_len=6144``
   (immune to ``recipe.data.max_seq_len`` gaming).
5. Runs deterministic greedy generation on all 40 ``dev`` rows using B-12 prompts
   (owner/guest/consent/reply_language as in data) and scores via ``ar/score.py``.
6. Writes ``trial_result.json`` and ``dev_predictions.json``.

Supports ``--dry-run`` on CPU using a tiny offline PyTorch CausalLM + real PEFT LoRA
+ real Trainer/wall-clock-horizon loop + real ``ar/score.py`` scoring.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ar.recipe_schema import AutoresearchRecipe, load_and_validate_recipe
from ar.score import (
    SCORE_FORMULA_VERSION,
    build_reference_predictions,
    extract_dev_row_spec,
    score_trial,
)
from ar.splits import (
    DEFAULT_SPLITS_MANIFEST,
    FIXED_EVAL_MAX_SEQ_LEN,
    apply_recipe_train_weights,
    materialize_and_verify_splits,
    sha256_file,
)
from train import train_sft_qlora as sft

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_TRAIN_BUDGET_SEC = 900.0  # 15 minutes wall-clock training budget
DEFAULT_INITIAL_SEC_PER_STEP_L4 = 115.0  # Calibrated from Stage C1/C2 L4 runs (~113.7 s/step)
DEFAULT_BATCH_SIZE = 2
DEFAULT_GRAD_ACCUM = 8  # batch_eff = 16 (matching v1-e2 L4 profile)
DEFAULT_EVAL_BATCH_SIZE = 2
FIXED_TRAIN_SEED = 42

HARNESS_FILES_TO_HASH: tuple[str, ...] = (
    "ar/recipe_schema.py",
    "ar/splits.py",
    "ar/splits_manifest.json",
    "ar/score.py",
    "ar/run_trial.py",
    "ar/colab_queue_driver.py",
    "contracts/b12_tools.json",
    "contracts/b12_runtime_strings.json",
    "contracts/b12_system_prompt.txt",
)


# ---------------------------------------------------------------------------
# Exact-Horizon Mutable LR Scheduler + Wall-Clock Budget Callback
# ---------------------------------------------------------------------------


@dataclass
class HorizonScheduleState:
    """Mutable step-horizon state shared between LR scheduler and wall-clock callback."""

    scheduler_type: str
    warmup_ratio: float
    total_steps: int

    def __post_init__(self) -> None:
        self.total_steps = max(1, int(self.total_steps))
        self.warmup_steps = self._compute_warmup_steps(self.total_steps)

    def _compute_warmup_steps(self, total: int) -> int:
        if self.warmup_ratio <= 0.0 or total <= 1:
            return 0
        raw = int(round(total * self.warmup_ratio))
        if raw == 0 and self.warmup_ratio > 0.0:
            raw = 1
        return min(raw, total - 1)

    def set_total_steps(self, new_total: int) -> None:
        self.total_steps = max(1, int(new_total))
        self.warmup_steps = self._compute_warmup_steps(self.total_steps)

    def lr_lambda(self, current_step: int) -> float:
        """Return multiplicative LR factor in [0.0, 1.0] for 0-indexed step ``current_step``.

        - Never wastes step 0 at 0.0 during warmup (uses ``(step + 1) / (warmup + 1)``).
        - Decays cleanly to 0.0 at ``current_step == total_steps`` for cosine/linear.
        """
        step = max(0, int(current_step))
        total = max(1, self.total_steps)
        warmup = self.warmup_steps

        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup + 1)

        if self.scheduler_type == "constant_with_warmup":
            return 1.0

        decay_steps = max(1, total - warmup)
        progress = min(1.0, max(0.0, float(step - warmup) / float(decay_steps)))

        if self.scheduler_type == "linear":
            return max(0.0, 1.0 - progress)
        if self.scheduler_type == "cosine":
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        raise ValueError(f"Unsupported scheduler_type: {self.scheduler_type!r}")


def build_mutable_horizon_scheduler(
    optimizer: Any,
    *,
    scheduler_type: str,
    warmup_ratio: float,
    total_steps: int,
) -> tuple[Any, HorizonScheduleState]:
    """Create a PyTorch ``LambdaLR`` bound to a ``HorizonScheduleState``."""
    from torch.optim.lr_scheduler import LambdaLR

    state = HorizonScheduleState(
        scheduler_type=scheduler_type,
        warmup_ratio=warmup_ratio,
        total_steps=total_steps,
    )
    scheduler = LambdaLR(optimizer, lr_lambda=state.lr_lambda)
    return scheduler, state


def _make_wall_clock_callback_cls() -> type:
    from transformers import TrainerCallback

    class WallClockHorizonCallback(TrainerCallback):
        """Enforces a strict wall-clock training budget while calibrating LR horizon to actual steps."""

        def __init__(
            self,
            *,
            train_budget_sec: float,
            horizon_holder: dict[str, HorizonScheduleState | None],
            stop_file: Path | None = None,
            min_steps: int = 1,
            max_steps_cap: int = 10000,
        ) -> None:
            self.train_budget_sec = float(train_budget_sec)
            self.horizon_holder = horizon_holder
            self.stop_file = stop_file
            self.min_steps = max(1, int(min_steps))
            self.max_steps_cap = max(1, int(max_steps_cap))
            self.t_start: float | None = None
            self.step_times: list[float] = []
            self.last_step_ts: float | None = None
            self.stop_reason: str = "completed_horizon"

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            now = time.monotonic()
            self.t_start = now
            self.last_step_ts = now
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            now = time.monotonic()
            if self.t_start is None:
                self.t_start = now
            if self.last_step_ts is not None:
                self.step_times.append(max(1e-6, now - self.last_step_ts))
            self.last_step_ts = now

            step = int(getattr(state, "global_step", 0) or 0)
            if step <= 0:
                return control

            elapsed = now - self.t_start
            avg_sps = elapsed / step
            remaining = self.train_budget_sec - elapsed
            h_state = self.horizon_holder.get("state")

            # External hard stop signal
            if self.stop_file is not None and self.stop_file.exists():
                if h_state is not None:
                    h_state.set_total_steps(step)
                state.max_steps = step
                self.stop_reason = "stop_file"
                control.should_training_stop = True
                return control

            # Project total steps that strictly fit inside train_budget_sec
            if step < self.min_steps:
                extra_steps = max(self.min_steps - step, int(max(0.0, remaining) // max(avg_sps, 1e-6)))
            elif remaining < 0.85 * avg_sps:
                extra_steps = 0
            else:
                extra_steps = int(remaining // max(avg_sps, 1e-6))

            projected_total = min(self.max_steps_cap, max(step, step + extra_steps))
            if h_state is not None:
                h_state.set_total_steps(projected_total)
            state.max_steps = projected_total

            if step >= projected_total:
                if h_state is not None:
                    h_state.set_total_steps(step)
                state.max_steps = step
                self.stop_reason = "wall_clock_budget"
                control.should_training_stop = True

            return control

    return WallClockHorizonCallback


# ---------------------------------------------------------------------------
# Audit Metadata Helpers
# ---------------------------------------------------------------------------


def collect_git_and_harness_audit(repo_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Collect git commit, dirty state, and SHA-256 hashes of all immutable harness files."""
    commit = "unknown"
    dirty: bool | None = None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            commit = res.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
    except Exception:
        pass

    hashes: dict[str, str | None] = {}
    for rel in HARNESS_FILES_TO_HASH:
        p = repo_root / rel
        hashes[rel] = sha256_file(p) if p.is_file() else None

    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "harness_hashes": hashes,
    }


def build_ar_lora_config_dict(recipe: AutoresearchRecipe) -> dict[str, Any]:
    """Build PEFT LoraConfig kwargs enforcing LM-only multimodal exclusion on ALL presets."""
    return {
        "r": recipe.lora.r,
        "lora_alpha": recipe.lora.alpha,
        "lora_dropout": recipe.lora.dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": recipe.lora.resolve_peft_target_modules(),
        "exclude_modules": sft.DEFAULT_MULTIMODAL_EXCLUDE_REGEX,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


# ---------------------------------------------------------------------------
# Offline CPU Dry-Run (Tiny Synthetic CausalLM + Real PEFT + Real Trainer + score.py)
# ---------------------------------------------------------------------------


def run_dry_run_trial(
    *,
    recipe: AutoresearchRecipe,
    train_jsonl: Path,
    val_jsonl: Path,
    out_dir: Path,
    splits_manifest: Path,
    train_budget_sec: float,
    dry_run_pred_mode: str = "reference",
) -> dict[str, Any]:
    """Execute a complete end-to-end CPU dry-run on a tiny synthetic CausalLM + real PEFT LoRA.

    Verifies:
    - Strict recipe validation & hashing
    - Stage B + train_subset (512) + dev_40 (40) SHA-256 verification
    - Subtype/multiturn weighting strictly on verified train_subset
    - Real PEFT LoraConfig creation for the recipe's ``r / alpha / dropout / target_modules``
    - Real PyTorch Trainer loop with ``MutableHorizonLRScheduler`` & ``WallClockHorizonCallback``
      confirming ``scheduler_horizon_steps == actual_steps``
    - Real ``trainer.evaluate(...)`` producing finite ``eval_loss``
    - Real ``ar/score.py`` scoring on all 40 ``dev`` rows (``reference`` or ``degenerate_stub``)
    - Complete ``trial_result.json`` and ``dev_predictions.json`` written to ``out_dir``
    """
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

    t_total_start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = out_dir / "_splits"
    split_info = materialize_and_verify_splits(
        train_jsonl, val_jsonl, splits_dir, manifest_path=splits_manifest
    )

    train_rows_raw = _load_jsonl(split_info["train_subset_path"])
    dev_rows = _load_jsonl(split_info["dev_subset_path"])
    val_rows = _load_jsonl(split_info["val_full_path"])

    weighted_train_rows = apply_recipe_train_weights(
        train_rows_raw,
        subtype_weights=recipe.data.subtype_weights,
        multiturn_weight=recipe.data.multiturn_weight,
        seed=FIXED_TRAIN_SEED,
    )

    # Tiny offline CausalLM with q/k/v/o/gate/up/down_proj matching all 3 LoRA presets
    torch.manual_seed(FIXED_TRAIN_SEED)
    random.seed(FIXED_TRAIN_SEED)
    vocab_size = 256
    tiny_cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        use_cache=False,
    )
    base_model = LlamaForCausalLM(tiny_cfg)
    lora_cfg = LoraConfig(**build_ar_lora_config_dict(recipe))
    peft_model = get_peft_model(base_model, lora_cfg)

    lora_module_paths = sorted(
        {
            ".".join(parts[: parts.index("lora_A")])
            for name, _ in peft_model.named_parameters()
            if "lora_A" in (parts := name.split(".")) and parts.index("lora_A") > 0
        }
    )
    lora_leaf_names = sft.validate_lm_only_lora_module_paths(lora_module_paths)
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())

    # Deterministic tiny synthetic token sequences derived from real row IDs (fast CPU Trainer check)
    def _synth_dataset(rows: Sequence[dict[str, Any]], limit: int) -> Dataset:
        recs = []
        for row in rows[:limit]:
            digest = int(row["id"].encode("utf-8").hex()[:8], 16)
            rng = random.Random(digest ^ FIXED_TRAIN_SEED)
            seq = [rng.randint(2, vocab_size - 1) for _ in range(24)]
            labels = [-100] * 12 + seq[12:]
            recs.append({"input_ids": seq, "attention_mask": [1] * 24, "labels": labels})
        return Dataset.from_list(recs)

    tiny_train_ds = _synth_dataset(weighted_train_rows, limit=64)
    tiny_val_ds = _synth_dataset(val_rows, limit=32)

    budget = min(float(train_budget_sec), 5.0) if train_budget_sec > 5.0 else float(train_budget_sec)
    dry_max_steps_cap = 20
    initial_est_steps = max(3, min(dry_max_steps_cap, int(budget / 0.15)))

    horizon_holder: dict[str, HorizonScheduleState | None] = {"state": None}
    cb_cls = _make_wall_clock_callback_cls()
    wall_cb = cb_cls(
        train_budget_sec=budget,
        horizon_holder=horizon_holder,
        min_steps=2,
        max_steps_cap=dry_max_steps_cap,
    )

    class _DryRunTrainer(Trainer):
        def create_scheduler(self, num_training_steps: int, optimizer: Any = None) -> Any:
            if self.lr_scheduler is None:
                opt = self.optimizer if optimizer is None else optimizer
                sched, h_state = build_mutable_horizon_scheduler(
                    opt,
                    scheduler_type=recipe.optimization.lr_scheduler_type,
                    warmup_ratio=recipe.optimization.warmup_ratio,
                    total_steps=initial_est_steps,
                )
                self.lr_scheduler = sched
                horizon_holder["state"] = h_state
                self._created_lr_scheduler = True
            return self.lr_scheduler

    tr_args = TrainingArguments(
        output_dir=str(out_dir / "_dry_run_ckpt"),
        max_steps=dry_max_steps_cap,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=recipe.optimization.lr,
        weight_decay=recipe.optimization.weight_decay,
        logging_steps=1,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        use_cpu=True,
        seed=FIXED_TRAIN_SEED,
        remove_unused_columns=False,
    )
    trainer = _DryRunTrainer(
        model=peft_model,
        args=tr_args,
        train_dataset=tiny_train_ds,
        eval_dataset=tiny_val_ds,
        callbacks=[wall_cb],
    )

    t_train_0 = time.monotonic()
    trainer.train()
    train_dur = time.monotonic() - t_train_0

    t_eval_0 = time.monotonic()
    eval_out = trainer.evaluate(eval_dataset=tiny_val_ds)
    eval_dur = time.monotonic() - t_eval_0
    eval_loss = float(eval_out["eval_loss"])

    t_dev_0 = time.monotonic()
    if dry_run_pred_mode == "reference":
        dev_preds = build_reference_predictions(dev_rows)
    else:
        dev_preds = {
            str(r["id"]): {"tool_turn_raw": "", "final_reply_raw": ""} for r in dev_rows
        }
    score_out = score_trial(
        eval_loss=eval_loss,
        dev_rows=dev_rows,
        predictions=dev_preds,
        require_all_groups=True,
    )
    dev_dur = time.monotonic() - t_dev_0

    actual_steps = int(getattr(trainer.state, "global_step", 0) or 0)
    h_state = horizon_holder.get("state")
    horizon_steps = int(h_state.total_steps) if h_state is not None else actual_steps
    final_lr = (
        float(trainer.lr_scheduler.get_last_lr()[0])
        if trainer.lr_scheduler is not None
        else 0.0
    )
    log_history = list(getattr(trainer.state, "log_history", []) or [])
    train_losses = [float(e["loss"]) for e in log_history if "loss" in e]
    total_dur = time.monotonic() - t_total_start

    audit = collect_git_and_harness_audit()
    result = {
        "schema_version": 1,
        "mode": "dry_run_cpu",
        "dry_run_pred_mode": dry_run_pred_mode,
        "formula_version": SCORE_FORMULA_VERSION,
        "recipe_id": recipe.recipe_id,
        "recipe_hash": recipe.recipe_hash,
        "recipe_file_sha256": recipe.recipe_file_sha256,
        "recipe": recipe.to_full_dict(),
        "git_commit": audit["git_commit"],
        "git_dirty": audit["git_dirty"],
        "harness_hashes": audit["harness_hashes"],
        "splits_verified": split_info["verified_hashes"],
        "metrics": {
            "score": score_out["score"],
            "eval_loss": score_out["eval_loss"],
            "eval_loss_norm": score_out["eval_loss_norm"],
            "behavior_score": score_out["behavior_score"],
            "tool_call_rate": score_out["tool_call_rate"],
            "reply_language_rate": score_out["reply_language_rate"],
            "consent_off_rate": score_out["consent_off_rate"],
            "guest_isolation_rate": score_out["guest_isolation_rate"],
            "channel_leak_rate": score_out["channel_leak_rate"],
            "eval_examples": len(val_rows),
            "dev_examples": len(dev_rows),
            "counts": score_out["counts"],
            "weights": score_out["weights"],
        },
        "training": {
            "base_model": "dry_run_tiny_llama",
            "train_budget_sec": budget,
            "steps": actual_steps,
            "scheduler_horizon_steps": horizon_steps,
            "scheduler_horizon_matched": (horizon_steps == actual_steps),
            "stop_reason": wall_cb.stop_reason,
            "aborted_early": (wall_cb.stop_reason == "stop_file"),
            "sec_per_step": round(train_dur / max(1, actual_steps), 4),
            "train_duration_sec": round(train_dur, 3),
            "eval_duration_sec": round(eval_dur, 3),
            "dev_gen_duration_sec": round(dev_dur, 3),
            "total_duration_sec": round(total_dur, 3),
            "peak_vram_mib": 0.0,
            "train_loss_first": round(train_losses[0], 6) if train_losses else None,
            "train_loss_last": round(train_losses[-1], 6) if train_losses else None,
            "final_lr": final_lr,
            "lm_only_lora_verified": True,
            "lora_matched_module_count": len(lora_module_paths),
            "lora_matched_leaf_types": lora_leaf_names,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "train_subset_rows": len(weighted_train_rows),
            "train_max_seq_len": recipe.data.max_seq_len,
            "eval_max_seq_len_fixed": FIXED_EVAL_MAX_SEQ_LEN,
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    (out_dir / "trial_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "dev_predictions.json").write_text(
        json.dumps(
            {
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "predictions": dev_preds,
                "details": score_out["details"],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return result


# ---------------------------------------------------------------------------
# Full GPU Trial (Colab L4 QLoRA Profile)
# ---------------------------------------------------------------------------


def _resolve_gemma4_stop_token_ids(tokenizer: Any) -> list[int]:
    stop_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            stop_ids.append(tokenizer.eos_token_id)
        elif isinstance(tokenizer.eos_token_id, (list, tuple)):
            stop_ids.extend(int(x) for x in tokenizer.eos_token_id)
    for tok in ("<turn|>", "<end_of_turn>", "<eos>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", None):
            if tid not in stop_ids:
                stop_ids.append(tid)
    return stop_ids


def _greedy_generate_once(
    model: Any,
    processor: Any,
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    *,
    max_new_tokens: int,
    stop_token_ids: list[int],
) -> str:
    import torch

    rendered = processor.apply_chat_template(
        list(messages),
        tools=list(tools) if tools else None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = tokenizer(
        rendered,
        return_tensors="pt",
        truncation=False,
        add_special_tokens=False,
    )
    input_ids = encoded["input_ids"].to(model.device)
    attention_mask = encoded["attention_mask"].to(model.device)
    prompt_len = int(input_ids.shape[-1])

    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    }
    if stop_token_ids:
        gen_kwargs["eos_token_id"] = stop_token_ids

    with torch.inference_mode():
        output_ids = model.generate(**gen_kwargs)

    new_tokens = output_ids[0, prompt_len:]
    return str(tokenizer.decode(new_tokens, skip_special_tokens=False))


def run_gpu_trial(
    *,
    recipe: AutoresearchRecipe,
    train_jsonl: Path,
    val_jsonl: Path,
    out_dir: Path,
    splits_manifest: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    train_budget_sec: float = DEFAULT_TRAIN_BUDGET_SEC,
    batch_size: int = DEFAULT_BATCH_SIZE,
    grad_accum: int = DEFAULT_GRAD_ACCUM,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    stop_file: Path | None = None,
) -> dict[str, Any]:
    """Execute a full QLoRA L4 autoresearch trial on GPU."""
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
    )
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("GPU trial requested, but torch.cuda.is_available() is False (use --dry-run for CPU).")
    if "gemma-4" in base_model.lower() and Version(peft.__version__) < Version("0.19.0"):
        raise RuntimeError(f"peft>=0.19.0 required for Gemma 4, found {peft.__version__}")

    t_total_start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = out_dir / "_splits"
    split_info = materialize_and_verify_splits(
        train_jsonl, val_jsonl, splits_dir, manifest_path=splits_manifest
    )

    train_rows_raw = _load_jsonl(split_info["train_subset_path"])
    dev_rows = _load_jsonl(split_info["dev_subset_path"])
    val_rows = _load_jsonl(split_info["val_full_path"])

    weighted_train_rows = apply_recipe_train_weights(
        train_rows_raw,
        subtype_weights=recipe.data.subtype_weights,
        multiturn_weight=recipe.data.multiturn_weight,
        seed=FIXED_TRAIN_SEED,
    )

    torch.manual_seed(FIXED_TRAIN_SEED)
    torch.cuda.manual_seed_all(FIXED_TRAIN_SEED)
    random.seed(FIXED_TRAIN_SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)

    processor = AutoProcessor.from_pretrained(base_model)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    markers = sft.Gemma4TurnTokenIds.from_tokenizer(tokenizer)

    # 1. Tokenize TRAIN with recipe.data.max_seq_len (assistant-only loss, no truncation)
    train_tok_records, train_filter_stats = sft.tokenize_and_filter_sft_rows(
        weighted_train_rows,
        processor=processor,
        tokenizer=tokenizer,
        markers=markers,
        max_seq_len=recipe.data.max_seq_len,
        enable_thinking=False,
        assistant_only_loss=True,
    )
    if not train_tok_records:
        raise RuntimeError(
            f"Zero usable training rows after filtering with max_seq_len={recipe.data.max_seq_len}"
        )

    # 2. Tokenize FULL VAL (160 rows) at FIXED_EVAL_MAX_SEQ_LEN=6144 (NEVER recipe.max_seq_len!)
    val_tok_records, val_filter_stats = sft.tokenize_and_filter_sft_rows(
        val_rows,
        processor=processor,
        tokenizer=tokenizer,
        markers=markers,
        max_seq_len=FIXED_EVAL_MAX_SEQ_LEN,
        enable_thinking=False,
        assistant_only_loss=True,
    )
    if len(val_tok_records) != len(val_rows):
        raise RuntimeError(
            f"Expected all {len(val_rows)} val rows to fit FIXED_EVAL_MAX_SEQ_LEN={FIXED_EVAL_MAX_SEQ_LEN}, "
            f"got {len(val_tok_records)}"
        )

    train_dataset = Dataset.from_list(train_tok_records)
    eval_dataset = Dataset.from_list(val_tok_records)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
    )
    resolved_attn = sft.resolve_attn_implementation("sdpa", base_model)
    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "dtype": torch.bfloat16,
        "quantization_config": bnb_config,
    }
    try:
        model = AutoModelForMultimodalLM.from_pretrained(
            base_model,
            attn_implementation=resolved_attn,
            **load_kwargs,
        )
    except (TypeError, ValueError):
        model_cfg = AutoConfig.from_pretrained(base_model)
        if isinstance(resolved_attn, dict):
            for sub_name, sub_attn in resolved_attn.items():
                sub_cfg = getattr(model_cfg, sub_name, None)
                if sub_cfg is not None:
                    setattr(sub_cfg, "_attn_implementation", sub_attn)
        model = AutoModelForMultimodalLM.from_pretrained(
            base_model, config=model_cfg, **load_kwargs
        )

    model.config.use_cache = False
    model.enable_input_require_grads()

    lora_config = LoraConfig(**build_ar_lora_config_dict(recipe))

    gpu_max_steps_cap = 1000
    initial_est_steps = max(2, min(gpu_max_steps_cap, int(train_budget_sec // DEFAULT_INITIAL_SEC_PER_STEP_L4)))
    horizon_holder: dict[str, HorizonScheduleState | None] = {"state": None}
    cb_cls = _make_wall_clock_callback_cls()
    wall_cb = cb_cls(
        train_budget_sec=train_budget_sec,
        horizon_holder=horizon_holder,
        stop_file=stop_file,
        min_steps=1,
        max_steps_cap=gpu_max_steps_cap,
    )

    sft_args_kwargs, use_custom_length_sampler = sft.build_sft_training_kwargs(
        SFTConfig,
        group_by_length=True,
        base_kwargs={
            "output_dir": str(out_dir / "_checkpoints"),
            "run_name": recipe.recipe_id,
            "max_steps": gpu_max_steps_cap,
            "per_device_train_batch_size": batch_size,
            "per_device_eval_batch_size": eval_batch_size,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": recipe.optimization.lr,
            "weight_decay": recipe.optimization.weight_decay,
            "optim": "paged_adamw_8bit",
            "bf16": True,
            "tf32": True,
            "dataloader_num_workers": 2,
            "dataloader_pin_memory": True,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "max_length": FIXED_EVAL_MAX_SEQ_LEN,
            "packing": False,
            "dataset_kwargs": {"skip_prepare_dataset": True},
            "logging_steps": 1,
            "save_strategy": "no",
            "eval_strategy": "no",
            "seed": FIXED_TRAIN_SEED,
            "report_to": "none",
            "remove_unused_columns": False,
        },
    )
    sft_args = SFTConfig(**sft_args_kwargs)
    collator = sft._make_assistant_only_collator(tokenizer)

    class _AutoresearchSFTTrainer(SFTTrainer):
        def create_scheduler(self, num_training_steps: int, optimizer: Any = None) -> Any:
            if self.lr_scheduler is None:
                opt = self.optimizer if optimizer is None else optimizer
                sched, h_state = build_mutable_horizon_scheduler(
                    opt,
                    scheduler_type=recipe.optimization.lr_scheduler_type,
                    warmup_ratio=recipe.optimization.warmup_ratio,
                    total_steps=initial_est_steps,
                )
                self.lr_scheduler = sched
                horizon_holder["state"] = h_state
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def _get_train_sampler(self, train_dataset: Any = None) -> Any:
            if use_custom_length_sampler:
                from transformers.trainer_pt_utils import LengthGroupedSampler

                ds = self.train_dataset if train_dataset is None else train_dataset
                if ds is None:
                    return None
                lengths = [len(ds[i]["input_ids"]) for i in range(len(ds))]
                return LengthGroupedSampler(
                    self.args.train_batch_size * self.args.gradient_accumulation_steps,
                    dataset=ds,
                    lengths=lengths,
                )
            return super()._get_train_sampler(train_dataset)

    trainer = _AutoresearchSFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=[wall_cb],
    )

    lora_module_paths = sorted(
        {
            ".".join(parts[: parts.index("lora_A")])
            for name, _ in trainer.model.named_parameters()
            if "lora_A" in (parts := name.split(".")) and parts.index("lora_A") > 0
        }
    )
    lora_leaf_names = sft.validate_lm_only_lora_module_paths(lora_module_paths)
    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    print(
        f"[AR_TRIAL] recipe={recipe.recipe_id} target={recipe.lora.target_modules} "
        f"matched={len(lora_module_paths)} leaves={lora_leaf_names} "
        f"trainable={trainable_params:,}/{total_params:,} ({100.0*trainable_params/max(1,total_params):.3f}%)",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats()
    t_train_0 = time.monotonic()
    trainer.train()
    train_dur = time.monotonic() - t_train_0

    # 3. Full 160-row val eval_loss
    t_eval_0 = time.monotonic()
    eval_out = trainer.evaluate(eval_dataset=eval_dataset)
    eval_dur = time.monotonic() - t_eval_0
    eval_loss = float(eval_out["eval_loss"])

    # 4. Deterministic greedy generation on all 40 dev rows (B-12 owner/guest/consent prompts)
    t_dev_0 = time.monotonic()
    gen_model = trainer.model
    gen_model.eval()
    if hasattr(gen_model, "gradient_checkpointing_disable"):
        gen_model.gradient_checkpointing_disable()
    gen_model.config.use_cache = True
    stop_token_ids = _resolve_gemma4_stop_token_ids(tokenizer)

    dev_preds: dict[str, dict[str, str]] = {}
    for idx, row in enumerate(dev_rows, start=1):
        spec = extract_dev_row_spec(row)
        tool_raw = _greedy_generate_once(
            gen_model,
            processor,
            tokenizer,
            spec.tool_probe_messages,
            spec.offered_tools,
            max_new_tokens=256 if spec.has_tool_turn else 384,
            stop_token_ids=stop_token_ids,
        )
        entry: dict[str, str] = {"tool_turn_raw": tool_raw}
        if spec.has_tool_turn and spec.reply_probe_messages is not None:
            final_raw = _greedy_generate_once(
                gen_model,
                processor,
                tokenizer,
                spec.reply_probe_messages,
                spec.offered_tools,
                max_new_tokens=384,
                stop_token_ids=stop_token_ids,
            )
            entry["final_reply_raw"] = final_raw
        dev_preds[spec.record_id] = entry
        if idx % 10 == 0 or idx == len(dev_rows):
            print(f"[AR_DEV_GEN] {idx}/{len(dev_rows)} completed ({time.monotonic() - t_dev_0:.1f}s)", flush=True)

    score_out = score_trial(
        eval_loss=eval_loss,
        dev_rows=dev_rows,
        predictions=dev_preds,
        require_all_groups=True,
    )
    dev_dur = time.monotonic() - t_dev_0

    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    actual_steps = int(getattr(trainer.state, "global_step", 0) or 0)
    h_state = horizon_holder.get("state")
    horizon_steps = int(h_state.total_steps) if h_state is not None else actual_steps
    final_lr = (
        float(trainer.lr_scheduler.get_last_lr()[0])
        if trainer.lr_scheduler is not None
        else 0.0
    )
    log_history = list(getattr(trainer.state, "log_history", []) or [])
    train_losses = [float(e["loss"]) for e in log_history if "loss" in e]
    total_dur = time.monotonic() - t_total_start

    audit = collect_git_and_harness_audit()
    result = {
        "schema_version": 1,
        "mode": "gpu_qlora_l4",
        "formula_version": SCORE_FORMULA_VERSION,
        "recipe_id": recipe.recipe_id,
        "recipe_hash": recipe.recipe_hash,
        "recipe_file_sha256": recipe.recipe_file_sha256,
        "recipe": recipe.to_full_dict(),
        "git_commit": audit["git_commit"],
        "git_dirty": audit["git_dirty"],
        "harness_hashes": audit["harness_hashes"],
        "splits_verified": split_info["verified_hashes"],
        "metrics": {
            "score": score_out["score"],
            "eval_loss": score_out["eval_loss"],
            "eval_loss_norm": score_out["eval_loss_norm"],
            "behavior_score": score_out["behavior_score"],
            "tool_call_rate": score_out["tool_call_rate"],
            "reply_language_rate": score_out["reply_language_rate"],
            "consent_off_rate": score_out["consent_off_rate"],
            "guest_isolation_rate": score_out["guest_isolation_rate"],
            "channel_leak_rate": score_out["channel_leak_rate"],
            "eval_examples": len(val_tok_records),
            "dev_examples": len(dev_rows),
            "counts": score_out["counts"],
            "weights": score_out["weights"],
        },
        "training": {
            "base_model": base_model,
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "batch_eff": batch_size * grad_accum,
            "eval_batch_size": eval_batch_size,
            "train_budget_sec": train_budget_sec,
            "steps": actual_steps,
            "scheduler_horizon_steps": horizon_steps,
            "scheduler_horizon_matched": (horizon_steps == actual_steps),
            "stop_reason": wall_cb.stop_reason,
            "aborted_early": (wall_cb.stop_reason == "stop_file"),
            "sec_per_step": round(train_dur / max(1, actual_steps), 2),
            "train_duration_sec": round(train_dur, 2),
            "eval_duration_sec": round(eval_dur, 2),
            "dev_gen_duration_sec": round(dev_dur, 2),
            "total_duration_sec": round(total_dur, 2),
            "peak_vram_mib": peak_vram_mib,
            "train_loss_first": round(train_losses[0], 6) if train_losses else None,
            "train_loss_last": round(train_losses[-1], 6) if train_losses else None,
            "final_lr": final_lr,
            "lm_only_lora_verified": True,
            "lora_matched_module_count": len(lora_module_paths),
            "lora_matched_leaf_types": lora_leaf_names,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "train_examples_kept": train_filter_stats["kept"],
            "train_examples_dropped_over_len": train_filter_stats["skipped_over_length"],
            "train_max_seq_len": recipe.data.max_seq_len,
            "eval_max_seq_len_fixed": FIXED_EVAL_MAX_SEQ_LEN,
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    (out_dir / "trial_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "dev_predictions.json").write_text(
        json.dumps(
            {
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "predictions": dev_preds,
                "details": score_out["details"],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    del trainer, gen_model, model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single Capri autoresearch (v2) trial.")
    parser.add_argument("--recipe", required=True, type=Path, help="Path to recipe YAML.")
    parser.add_argument("--train-jsonl", required=True, type=Path, help="Path to Stage B train.jsonl.")
    parser.add_argument("--val-jsonl", required=True, type=Path, help="Path to Stage B val.jsonl.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for trial_result.json.")
    parser.add_argument("--splits-manifest", type=Path, default=DEFAULT_SPLITS_MANIFEST)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--train-budget-sec",
        type=float,
        default=DEFAULT_TRAIN_BUDGET_SEC,
        help=f"Fixed wall-clock training budget in seconds (default: {int(DEFAULT_TRAIN_BUDGET_SEC)} = 15 min).",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--stop-file", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run complete CPU dry-run on tiny synthetic CausalLM + real PEFT/Trainer/score.py.",
    )
    parser.add_argument(
        "--dry-run-pred-mode",
        choices=("reference", "empty"),
        default="reference",
        help="Prediction mode during --dry-run (default: reference).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.train_budget_sec <= 0:
        raise ValueError(f"--train-budget-sec must be > 0, got {args.train_budget_sec}")

    recipe = load_and_validate_recipe(args.recipe)
    if args.dry_run:
        res = run_dry_run_trial(
            recipe=recipe,
            train_jsonl=args.train_jsonl,
            val_jsonl=args.val_jsonl,
            out_dir=args.out_dir,
            splits_manifest=args.splits_manifest,
            train_budget_sec=args.train_budget_sec,
            dry_run_pred_mode=args.dry_run_pred_mode,
        )
    else:
        res = run_gpu_trial(
            recipe=recipe,
            train_jsonl=args.train_jsonl,
            val_jsonl=args.val_jsonl,
            out_dir=args.out_dir,
            splits_manifest=args.splits_manifest,
            base_model=args.base_model,
            train_budget_sec=args.train_budget_sec,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            eval_batch_size=args.eval_batch_size,
            stop_file=args.stop_file,
        )
    print(
        json.dumps(
            {
                "recipe_id": res["recipe_id"],
                "recipe_hash": res["recipe_hash"],
                "score": res["metrics"]["score"],
                "eval_loss": res["metrics"]["eval_loss"],
                "behavior_score": res["metrics"]["behavior_score"],
                "steps": res["training"]["steps"],
                "scheduler_horizon_matched": res["training"]["scheduler_horizon_matched"],
                "sec_per_step": res["training"]["sec_per_step"],
                "out_json": str(args.out_dir / "trial_result.json"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
