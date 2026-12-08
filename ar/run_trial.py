#!/usr/bin/env python3
"""Single-trial runner for Capri Gemma 4 E4B Autoresearch (v2).

IMMUTABLE HARNESS FILE — an autoresearch agent MUST NEVER edit this file.

Runs one isolated trial for a validated ``ar/recipe.yaml``:
1. Verifies code provenance manifest (``ar/code_manifest.json`` covering ``ar/``, ``train/``,
   ``src/capri_ft/``, ``contracts/``) before training starts.
2. Validates ``recipe.yaml`` strictly against ``ar/recipe_schema.py`` (fail-closed).
3. Materializes & SHA-256-verifies Stage B ``train_subset`` (512) and ``dev_40`` (40)
   plus full ``val.jsonl`` (160) via ``ar/splits.py``, and applies subtype-level resampling
   with full pre/post-filter subtype distribution telemetry.
4. Trains QLoRA on the fixed L4 profile (4-bit NF4, BF16, SDPA text attention,
   ``bs=2, ga=8, batch_eff=16``, ``paged_adamw_8bit``, assistant-only loss masking,
   LM-only LoRA with multimodal towers excluded) for an exact, pre-declared fixed
   horizon of ``--fixed-steps`` optimizer steps (default ``16`` for Round 0; NO dynamic
   wall-clock horizon re-planning!), logging the actual LR used on every single step.
5. Enforces a whole-trial wall-clock deadline (``--trial-deadline-sec``, default ``2700 s``
   = 45 min covering train + eval + dev generation + scoring). Any trial that fails to
   complete all ``fixed_steps`` or exceeds the deadline is marked ``status="INCOMPLETE"``
   and excluded from ``baseline``/``keep``.
6. Evaluates ``eval_loss`` on ALL 160 ``val.jsonl`` rows at FIXED ``max_seq_len=6144``,
   runs deterministic greedy generation on all 40 ``dev`` rows (stopping tool turns cleanly
   at native Gemma 4 ``<|tool_response>`` handoff token), logs train/eval/gen VRAM
   ``allocated`` and ``reserved`` peaks, scores via ``ar/score.py`` (v2), and writes
   ``trial_result.json`` (aggregated metrics) + separate ``dev_predictions.json``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ar.build_code_manifest import (
    DEFAULT_CODE_MANIFEST,
    PINNED_HF_MODEL_ID,
    PINNED_HF_MODEL_REVISION,
    verify_code_manifest,
    verify_pinned_snapshot_tokenizer,
)
from ar.recipe_schema import (
    FOREIGN_TOOL_POOLS,
    MAX_FOREIGN_TOOL_SHARE,
    AutoresearchRecipe,
    load_and_validate_recipe,
)
from ar.score import (
    SCORE_FORMULA_VERSION,
    build_reference_predictions,
    extract_dev_row_spec,
    score_trial,
)
from ar.splits import (
    DEFAULT_SPLITS_MANIFEST,
    FIXED_EVAL_MAX_SEQ_LEN,
    apply_recipe_train_weights_with_stats,
    materialize_and_verify_eval_splits,
    materialize_and_verify_splits,
    sha256_file,
    summarize_mix_stats,
)
from train import train_sft_qlora as sft

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = PINNED_HF_MODEL_ID
DEFAULT_FIXED_STEPS = 16  # Fixed optimizer-step horizon
DEFAULT_TRIAL_DEADLINE_SEC = 4200.0  # 70 min whole-trial deadline (train + eval + dev gen + score + upload)
DEFAULT_BATCH_SIZE = 2
DEFAULT_GRAD_ACCUM = 8  # batch_eff = 16 (matching v1-e2 L4 profile)
DEFAULT_EVAL_BATCH_SIZE = 2
FIXED_TRAIN_SEED = 42


# ---------------------------------------------------------------------------
# Fixed-Horizon LR Scheduler with Exact Per-Step LR Logging
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FixedHorizonScheduleSpec:
    """Immutable fixed-step LR schedule specification (NEVER re-planned mid-run)."""

    scheduler_type: str
    warmup_ratio: float
    total_steps: int

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if self.scheduler_type not in ("cosine", "linear", "constant_with_warmup"):
            raise ValueError(f"Unsupported scheduler_type: {self.scheduler_type!r}")

    @property
    def warmup_steps(self) -> int:
        if self.warmup_ratio <= 0.0 or self.total_steps <= 1:
            return 0
        raw = int(round(self.total_steps * self.warmup_ratio))
        if raw == 0 and self.warmup_ratio > 0.0:
            raw = 1
        return min(raw, self.total_steps - 1)

    def lr_lambda(self, current_step: int) -> float:
        step = max(0, int(current_step))
        total = self.total_steps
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


def build_fixed_horizon_scheduler(
    optimizer: Any,
    *,
    scheduler_type: str,
    warmup_ratio: float,
    total_steps: int,
) -> tuple[Any, FixedHorizonScheduleSpec, list[dict[str, Any]]]:
    """Create a fixed-horizon ``LambdaLR`` that records exact ``lr_used`` on every step."""
    from torch.optim.lr_scheduler import LambdaLR

    spec = FixedHorizonScheduleSpec(
        scheduler_type=scheduler_type,
        warmup_ratio=warmup_ratio,
        total_steps=int(total_steps),
    )
    step_lr_log: list[dict[str, Any]] = []

    class _LoggingFixedHorizonLambdaLR(LambdaLR):
        def __init__(self, opt: Any) -> None:
            self._initialized = False
            self._lr_for_current_step = 0.0
            super().__init__(opt, lr_lambda=spec.lr_lambda)
            self._lr_for_current_step = float(self.get_last_lr()[0])
            self._initialized = True

        def step(self, epoch: int | None = None) -> None:  # type: ignore[override]
            if not getattr(self, "_initialized", False):
                super().step(epoch)
                return
            lr_used = float(self._lr_for_current_step)
            super().step(epoch)
            lr_after = float(self.get_last_lr()[0])
            step_lr_log.append(
                {
                    "step": len(step_lr_log) + 1,
                    "lr_used": lr_used,
                    "lr_after_step": lr_after,
                }
            )
            self._lr_for_current_step = lr_after

    return _LoggingFixedHorizonLambdaLR(optimizer), spec, step_lr_log


def _make_trial_deadline_callback_cls() -> type:
    from transformers import TrainerCallback

    class TrialDeadlineCallback(TrainerCallback):
        """Hard wall-clock deadline guard. Never alters LR horizon; exceeding deadline -> INCOMPLETE."""

        def __init__(
            self,
            *,
            t_trial_start: float,
            trial_deadline_sec: float,
            fixed_steps: int,
            stop_file: Path | None = None,
        ) -> None:
            self.t_trial_start = float(t_trial_start)
            self.trial_deadline_sec = float(trial_deadline_sec)
            self.fixed_steps = int(fixed_steps)
            self.stop_file = stop_file
            self.deadline_exceeded = False
            self.stop_file_aborted = False

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            step = int(getattr(state, "global_step", 0) or 0)
            elapsed = time.monotonic() - self.t_trial_start
            if self.stop_file is not None and self.stop_file.exists() and step < self.fixed_steps:
                self.stop_file_aborted = True
                control.should_training_stop = True
                return control
            if elapsed >= self.trial_deadline_sec and step < self.fixed_steps:
                self.deadline_exceeded = True
                control.should_training_stop = True
                return control
            return control

    return TrialDeadlineCallback


# ---------------------------------------------------------------------------
# Audit & LoRA Helpers
# ---------------------------------------------------------------------------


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


def _resolve_audit_info(
    repo_root: Path,
    *,
    code_manifest_path: Path,
    skip_code_manifest: bool = False,
) -> dict[str, Any]:
    """Verify code provenance manifest (fail-closed) and resolve non-'unknown' git commit."""
    verified_cm: dict[str, Any] | None = None
    if not skip_code_manifest:
        verified_cm = verify_code_manifest(repo_root, manifest_path=code_manifest_path)

    git_commit: str | None = None
    git_dirty: bool | None = None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and len(res.stdout.strip()) == 40:
            git_commit = res.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if st.returncode == 0:
            git_dirty = bool(st.stdout.strip())
    except Exception:
        pass

    if not git_commit:
        if verified_cm and verified_cm.get("git_commit"):
            git_commit = str(verified_cm["git_commit"])
        else:
            raise RuntimeError("Cannot determine git_commit (no .git and no verified code_manifest.json)")

    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "code_manifest_verified": verified_cm is not None,
        "code_manifest": verified_cm,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_trial_artifacts(
    *,
    out_dir: Path,
    private_out_dir: Path | None,
    result: dict[str, Any],
    dev_predictions_payload: dict[str, Any] | None,
) -> dict[str, str]:
    """Write ``trial_result.json`` and (optionally private) ``dev_predictions.json`` returning SHA-256s."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "trial_result.json"
    res_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    hashes = {"trial_result.json": sha256_file(res_path)}

    if dev_predictions_payload is not None:
        pred_dir = private_out_dir if private_out_dir is not None else out_dir
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_path = pred_dir / "dev_predictions.json"
        pred_path.write_text(
            json.dumps(dev_predictions_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        hashes["dev_predictions.json"] = sha256_file(pred_path)
    return hashes


# ---------------------------------------------------------------------------
# Offline CPU Dry-Run (Tiny Synthetic CausalLM + Real PEFT + Fixed-Steps Trainer + score v2)
# ---------------------------------------------------------------------------


def _classify_row_source(row: dict[str, Any]) -> str:
    """Classify one SFT training row into its canonical source bucket for consumption accounting."""
    pool = str(row.get("pool") or "").strip()
    if pool:
        return pool
    src = str(row.get("source") or "").lower()
    if "aya" in src:
        return "aya_uk"
    if "oasst2" in src:
        return "oasst2_en"
    if "self_replay" in src:
        return "self_replay"
    if str(row.get("origin") or "").lower() == "open":
        return str(row.get("category") or "open_other")
    return "capri"


def _summarize_source_counts(counts: Counter[str] | dict[str, int]) -> tuple[dict[str, int], dict[str, float]]:
    clean = {str(k): int(v) for k, v in sorted(counts.items()) if int(v) > 0}
    total = sum(clean.values())
    shares = {k: round(v / float(total), 6) for k, v in clean.items()} if total > 0 else {}
    return clean, shares


def _make_source_tracking_collator(base_collator: Any) -> Any:
    """Wrap any HF collator to preserve `_capri_src_idx` as a tensor for main-process step accounting."""
    import torch

    def _collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        src_indices: list[int] = []
        cleaned: list[dict[str, Any]] = []
        for f in features:
            if "_capri_src_idx" in f:
                src_indices.append(int(f["_capri_src_idx"]))
                cleaned.append({k: v for k, v in f.items() if k != "_capri_src_idx"})
            else:
                cleaned.append(f)
        batch = base_collator(cleaned)
        if src_indices:
            batch["_capri_src_idx"] = torch.tensor(src_indices, dtype=torch.long)
        return batch

    return _collate


def _load_full_mix_train_rows(
    *,
    train_jsonl: Path,
    recipe: AutoresearchRecipe,
    open_pools_dir: Path | None,
    stage_b3_pools_dir: Path | None = None,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load full base train mix + recipe-specified open/Stage B3 pools (fail-closed on missing pool/short count/foreign cap)."""
    base_rows = _load_jsonl(train_jsonl)
    combined = list(base_rows)
    pool_counts: dict[str, int] = {}
    foreign_count = 0

    for pool_name, req_count in sorted(recipe.data.extra_pools.items()):
        if open_pools_dir is None:
            raise ValueError(f"Recipe requests extra_pool {pool_name!r}, but --open-pools-dir was not provided")
        pool_path = Path(open_pools_dir) / f"{pool_name}.jsonl"
        if not pool_path.is_file():
            raise FileNotFoundError(f"Required open pool file missing: {pool_path}")
        p_rows = _load_jsonl(pool_path)
        if len(p_rows) < int(req_count):
            raise ValueError(
                f"Open pool {pool_name!r} has only {len(p_rows)} rows, but recipe requested {req_count}"
            )
        selected = p_rows[: int(req_count)]
        combined.extend(selected)
        pool_counts[pool_name] = len(selected)
        if pool_name in FOREIGN_TOOL_POOLS or any(bool(r.get("foreign_tools")) for r in selected):
            foreign_count += len(selected)

    stage_b3_pool = getattr(recipe.data, "stage_b3_pool", None)
    stage_b3_rows_count = 0
    if stage_b3_pool:
        if stage_b3_pools_dir is None:
            raise ValueError(
                f"Recipe requests stage_b3_pool={stage_b3_pool!r}, but --stage-b3-pools-dir was not provided"
            )
        b3_path = Path(stage_b3_pools_dir) / f"stage_b3_{stage_b3_pool}.jsonl"
        if not b3_path.is_file():
            raise FileNotFoundError(f"Required Stage B3 pool file missing: {b3_path}")
        b3_rows = _load_jsonl(b3_path)
        if not b3_rows:
            raise ValueError(f"Stage B3 pool file is empty: {b3_path}")
        for r in b3_rows:
            if not r.get("pool"):
                r["pool"] = f"stage_b3_{stage_b3_pool}"
        combined.extend(b3_rows)
        stage_b3_rows_count = len(b3_rows)

    total_n = len(combined)
    foreign_share = (foreign_count / float(total_n)) if total_n > 0 else 0.0
    if foreign_share > MAX_FOREIGN_TOOL_SHARE + 1e-9:
        raise ValueError(
            f"Full mix foreign-tool share {foreign_share:.4f} ({foreign_count}/{total_n}) exceeds 10% cap"
        )

    rng = random.Random(int(seed))
    rng.shuffle(combined)
    return combined, {
        "train_mode": "full_mix",
        "base_dataset": recipe.data.base_dataset,
        "base_train_rows": len(base_rows),
        "extra_pool_counts": pool_counts,
        "stage_b3_pool": stage_b3_pool,
        "stage_b3_rows": stage_b3_rows_count,
        "total_train_rows": total_n,
        "foreign_tool_rows": foreign_count,
        "foreign_tool_share": round(foreign_share, 6),
    }


def run_dry_run_trial(
    *,
    recipe: AutoresearchRecipe,
    train_jsonl: Path,
    val_jsonl: Path,
    out_dir: Path,
    private_out_dir: Path | None,
    splits_manifest: Path,
    code_manifest_path: Path,
    fixed_steps: int,
    trial_deadline_sec: float,
    dry_run_pred_mode: str = "reference",
    skip_code_manifest: bool = False,
    open_pools_dir: Path | None = None,
    stage_b3_pools_dir: Path | None = None,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

    t_total_start = time.monotonic()
    audit = _resolve_audit_info(
        PROJECT_ROOT,
        code_manifest_path=code_manifest_path,
        skip_code_manifest=skip_code_manifest,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    train_seed = int(getattr(recipe.optimization, "seed", FIXED_TRAIN_SEED))
    if recipe.data.train_mode == "full_mix":
        train_rows_raw, _full_mix_meta = _load_full_mix_train_rows(
            train_jsonl=train_jsonl,
            recipe=recipe,
            open_pools_dir=open_pools_dir,
            stage_b3_pools_dir=stage_b3_pools_dir,
            seed=train_seed,
        )
        split_info = materialize_and_verify_eval_splits(
            val_jsonl,
            out_dir / "_splits",
            manifest_path=splits_manifest,
            train_ids_to_check={str(r.get("id") or "") for r in train_rows_raw if r.get("id")},
        )
    else:
        split_info = materialize_and_verify_splits(
            train_jsonl, val_jsonl, out_dir / "_splits", manifest_path=splits_manifest
        )
        train_rows_raw = _load_jsonl(split_info["train_subset_path"])
    dev_rows = _load_jsonl(split_info["dev_subset_path"])
    val_rows = _load_jsonl(split_info["val_full_path"])

    weighted_train_rows, train_mix_pre_filter = apply_recipe_train_weights_with_stats(
        train_rows_raw,
        subtype_weights=recipe.data.subtype_weights,
        multiturn_weight=recipe.data.multiturn_weight,
        seed=train_seed,
    )

    torch.manual_seed(train_seed)
    random.seed(train_seed)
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

    loaded_by_source, _ = _summarize_source_counts(Counter(_classify_row_source(r) for r in weighted_train_rows))
    dry_train_slice = weighted_train_rows[:64]
    dry_row_sources = [_classify_row_source(r) for r in dry_train_slice]
    consumed_counter: Counter[str] = Counter()

    def _synth_dataset(rows: Sequence[dict[str, Any]], limit: int, *, include_src_idx: bool = False) -> Dataset:
        recs = []
        for idx, row in enumerate(rows[:limit]):
            digest = int(row["id"].encode("utf-8").hex()[:8], 16)
            rng = random.Random(digest ^ FIXED_TRAIN_SEED)
            seq = [rng.randint(2, vocab_size - 1) for _ in range(24)]
            labels = [-100] * 12 + seq[12:]
            rec_item: dict[str, Any] = {"input_ids": seq, "attention_mask": [1] * 24, "labels": labels}
            if include_src_idx:
                rec_item["_capri_src_idx"] = idx
            recs.append(rec_item)
        return Dataset.from_list(recs)

    tiny_train_ds = _synth_dataset(weighted_train_rows, limit=64, include_src_idx=True)
    tiny_val_ds = _synth_dataset(val_rows, limit=32, include_src_idx=False)

    step_lr_log_holder: dict[str, list[dict[str, Any]]] = {"log": []}
    sched_spec_holder: dict[str, FixedHorizonScheduleSpec | None] = {"spec": None}
    deadline_cb = _make_trial_deadline_callback_cls()(
        t_trial_start=t_total_start,
        trial_deadline_sec=trial_deadline_sec,
        fixed_steps=fixed_steps,
    )

    class _FixedDryRunTrainer(Trainer):
        def create_scheduler(self, num_training_steps: int, optimizer: Any = None) -> Any:
            if self.lr_scheduler is None:
                opt = self.optimizer if optimizer is None else optimizer
                sched, spec, lr_log = build_fixed_horizon_scheduler(
                    opt,
                    scheduler_type=recipe.optimization.lr_scheduler_type,
                    warmup_ratio=recipe.optimization.warmup_ratio,
                    total_steps=fixed_steps,
                )
                self.lr_scheduler = sched
                sched_spec_holder["spec"] = spec
                step_lr_log_holder["log"] = lr_log
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def training_step(self, model: Any, inputs: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            src_idx_t = inputs.pop("_capri_src_idx", None)
            if src_idx_t is not None:
                for idx_val in src_idx_t.detach().cpu().tolist():
                    consumed_counter[dry_row_sources[int(idx_val)]] += 1
            return super().training_step(model, inputs, *args, **kwargs)

    from transformers import default_data_collator

    tr_args = TrainingArguments(
        output_dir=str(out_dir / "_dry_run_ckpt"),
        max_steps=fixed_steps,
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
        seed=train_seed,
        data_seed=train_seed,
        remove_unused_columns=False,
    )
    trainer = _FixedDryRunTrainer(
        model=peft_model,
        args=tr_args,
        train_dataset=tiny_train_ds,
        eval_dataset=tiny_val_ds,
        data_collator=_make_source_tracking_collator(default_data_collator),
        callbacks=[deadline_cb],
    )

    t_train_0 = time.monotonic()
    trainer.train()
    train_dur = time.monotonic() - t_train_0
    actual_steps = int(getattr(trainer.state, "global_step", 0) or 0)
    step_lr_log = step_lr_log_holder["log"]
    consumed_by_source, consumed_shares_by_source = _summarize_source_counts(consumed_counter)
    consumed_examples_total = sum(consumed_by_source.values())

    incomplete_reason: str | None = None
    if deadline_cb.deadline_exceeded or (time.monotonic() - t_total_start) >= trial_deadline_sec:
        incomplete_reason = f"trial_deadline_exceeded({trial_deadline_sec}s,steps={actual_steps}/{fixed_steps})"
    elif deadline_cb.stop_file_aborted:
        incomplete_reason = f"stop_file_aborted(steps={actual_steps}/{fixed_steps})"
    elif actual_steps < fixed_steps:
        incomplete_reason = f"incomplete_steps({actual_steps}/{fixed_steps})"

    vram_telemetry = {
        "train_peak_allocated_mib": 0.0,
        "train_peak_reserved_mib": 0.0,
        "eval_peak_allocated_mib": 0.0,
        "eval_peak_reserved_mib": 0.0,
        "gen_peak_allocated_mib": 0.0,
        "gen_peak_reserved_mib": 0.0,
        "overall_peak_allocated_mib": 0.0,
        "overall_peak_reserved_mib": 0.0,
    }

    eval_dur = 0.0
    dev_dur = 0.0
    metrics_block: dict[str, Any] | None = None
    dev_preds_payload: dict[str, Any] | None = None

    if incomplete_reason is None:
        t_eval_0 = time.monotonic()
        eval_out = trainer.evaluate(eval_dataset=tiny_val_ds)
        eval_dur = time.monotonic() - t_eval_0
        eval_loss = float(eval_out["eval_loss"])

        t_dev_0 = time.monotonic()
        if dry_run_pred_mode == "reference":
            dev_preds = build_reference_predictions(dev_rows)
        else:
            dev_preds = {str(r["id"]): {"tool_turn_raw": "", "final_reply_raw": ""} for r in dev_rows}
        score_out = score_trial(
            eval_loss=eval_loss,
            dev_rows=dev_rows,
            predictions=dev_preds,
            require_all_groups=True,
        )
        dev_dur = time.monotonic() - t_dev_0
        if (time.monotonic() - t_total_start) >= trial_deadline_sec:
            incomplete_reason = f"trial_deadline_exceeded_post_eval({trial_deadline_sec}s)"
        else:
            metrics_block = {
                "score": score_out["score"],
                "effective_score": score_out["effective_score"],
                "disqualified": score_out["disqualified"],
                "disqualification_reasons": score_out["disqualification_reasons"],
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
            }
            dev_preds_payload = {
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "predictions": dev_preds,
                "details": score_out["details"],
            }

    log_history = list(getattr(trainer.state, "log_history", []) or [])
    train_losses = [float(e["loss"]) for e in log_history if "loss" in e]
    total_dur = time.monotonic() - t_total_start
    status_str = "OK" if incomplete_reason is None else "INCOMPLETE"

    result = {
        "schema_version": 2,
        "status": status_str,
        "incomplete_reason": incomplete_reason,
        "mode": "dry_run_cpu",
        "dry_run_pred_mode": dry_run_pred_mode,
        "formula_version": SCORE_FORMULA_VERSION,
        "recipe_id": recipe.recipe_id,
        "replica_of": recipe.replica_of,
        "recipe_hash": recipe.recipe_hash,
        "recipe_file_sha256": recipe.recipe_file_sha256,
        "recipe": recipe.to_full_dict(),
        "git_commit": audit["git_commit"],
        "git_dirty": audit["git_dirty"],
        "code_manifest_verified": audit["code_manifest_verified"],
        "code_manifest": audit["code_manifest"],
        "splits_verified": split_info["verified_hashes"],
        "metrics": metrics_block,
        "training": {
            "base_model": "dry_run_tiny_llama",
            "hf_model_revision": PINNED_HF_MODEL_REVISION,
            "fixed_steps": fixed_steps,
            "steps": actual_steps,
            "scheduler_horizon_steps": fixed_steps,
            "scheduler_horizon_matched": (actual_steps == fixed_steps),
            "horizon_replanning_enabled": False,
            "trial_deadline_sec": trial_deadline_sec,
            "step_lr_log": step_lr_log,
            "sec_per_step": round(train_dur / max(1, actual_steps), 4),
            "train_duration_sec": round(train_dur, 3),
            "eval_duration_sec": round(eval_dur, 3),
            "dev_gen_duration_sec": round(dev_dur, 3),
            "total_duration_sec": round(total_dur, 3),
            "peak_vram_mib": 0.0,
            "vram_telemetry": vram_telemetry,
            "train_loss_first": round(train_losses[0], 6) if train_losses else None,
            "train_loss_last": round(train_losses[-1], 6) if train_losses else None,
            "final_lr": step_lr_log[-1]["lr_after_step"] if step_lr_log else 0.0,
            "lm_only_lora_verified": True,
            "lora_matched_module_count": len(lora_module_paths),
            "lora_matched_leaf_types": lora_leaf_names,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "train_mix_pre_filter": train_mix_pre_filter,
            "train_mix_post_filter": train_mix_pre_filter,
            "loaded_by_source": loaded_by_source,
            "consumed_examples_total": consumed_examples_total,
            "consumed_by_source": consumed_by_source,
            "consumed_shares_by_source": consumed_shares_by_source,
            "train_max_seq_len": recipe.data.max_seq_len,
            "eval_max_seq_len_fixed": FIXED_EVAL_MAX_SEQ_LEN,
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    _write_trial_artifacts(
        out_dir=out_dir,
        private_out_dir=private_out_dir,
        result=result,
        dev_predictions_payload=dev_preds_payload,
    )
    return result


# ---------------------------------------------------------------------------
# Full GPU Trial (Colab L4 QLoRA Profile, Pinned HF Snapshot, Fixed Steps)
# ---------------------------------------------------------------------------


def _resolve_gemma4_stop_token_ids(
    tokenizer: Any,
    *,
    include_tool_response: bool = False,
) -> list[int]:
    stop_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            stop_ids.append(tokenizer.eos_token_id)
        elif isinstance(tokenizer.eos_token_id, (list, tuple)):
            stop_ids.extend(int(x) for x in tokenizer.eos_token_id)
    tokens: list[str] = ["<turn|>", "<end_of_turn>", "<eos>"]
    if include_tool_response:
        tokens.append("<|tool_response>")
    for tok in tokens:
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

    normalized_messages = sft.normalize_messages_for_gemma4(list(messages))
    rendered = processor.apply_chat_template(
        normalized_messages,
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
    private_out_dir: Path | None,
    splits_manifest: Path,
    code_manifest_path: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    hf_revision: str = PINNED_HF_MODEL_REVISION,
    fixed_steps: int = DEFAULT_FIXED_STEPS,
    trial_deadline_sec: float = DEFAULT_TRIAL_DEADLINE_SEC,
    batch_size: int = DEFAULT_BATCH_SIZE,
    grad_accum: int = DEFAULT_GRAD_ACCUM,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    stop_file: Path | None = None,
    skip_code_manifest: bool = False,
    open_pools_dir: Path | None = None,
    stage_b3_pools_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute a full QLoRA L4 autoresearch trial with fixed step horizon and pinned HF snapshot."""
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
    if Version(peft.__version__) < Version("0.19.0"):
        raise RuntimeError(f"peft>=0.19.0 required for Gemma 4, found {peft.__version__}")

    t_total_start = time.monotonic()
    audit = _resolve_audit_info(
        PROJECT_ROOT,
        code_manifest_path=code_manifest_path,
        skip_code_manifest=skip_code_manifest,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    train_seed = int(getattr(recipe.optimization, "seed", FIXED_TRAIN_SEED))
    if recipe.data.train_mode == "full_mix":
        train_rows_raw, _full_mix_meta = _load_full_mix_train_rows(
            train_jsonl=train_jsonl,
            recipe=recipe,
            open_pools_dir=open_pools_dir,
            stage_b3_pools_dir=stage_b3_pools_dir,
            seed=train_seed,
        )
        split_info = materialize_and_verify_eval_splits(
            val_jsonl,
            out_dir / "_splits",
            manifest_path=splits_manifest,
            train_ids_to_check={str(r.get("id") or "") for r in train_rows_raw if r.get("id")},
        )
    else:
        split_info = materialize_and_verify_splits(
            train_jsonl, val_jsonl, out_dir / "_splits", manifest_path=splits_manifest
        )
        train_rows_raw = _load_jsonl(split_info["train_subset_path"])
    dev_rows = _load_jsonl(split_info["dev_subset_path"])
    val_rows = _load_jsonl(split_info["val_full_path"])

    weighted_train_rows, train_mix_pre_filter = apply_recipe_train_weights_with_stats(
        train_rows_raw,
        subtype_weights=recipe.data.subtype_weights,
        multiturn_weight=recipe.data.multiturn_weight,
        seed=train_seed,
    )

    torch.manual_seed(train_seed)
    torch.cuda.manual_seed_all(train_seed)
    random.seed(train_seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)

    # Load BOTH processor and model from the EXACT SAME pinned local snapshot or pinned HF revision
    base_model_path = Path(base_model)
    is_local_snapshot = base_model_path.is_dir()
    if is_local_snapshot:
        verify_pinned_snapshot_tokenizer(base_model_path)
        hf_load_common: dict[str, Any] = {"local_files_only": True}
    else:
        hf_load_common = {"revision": hf_revision}

    processor = AutoProcessor.from_pretrained(base_model, **hf_load_common)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    markers = sft.Gemma4TurnTokenIds.from_tokenizer(tokenizer)

    # 1. Tokenize TRAIN with recipe.data.max_seq_len (track surviving rows for post-filter stats)
    train_tok_records: list[dict[str, Any]] = []
    surviving_train_rows: list[dict[str, Any]] = []
    skipped_over_length = 0
    for row in weighted_train_rows:
        ids, attn_mask, labels, _ = sft.build_assistant_only_labels_from_messages(
            row,
            processor=processor,
            tokenizer=tokenizer,
            enable_thinking=False,
        )
        if len(ids) > recipe.data.max_seq_len:
            skipped_over_length += 1
            continue
        if all(lbl == sft.IGNORE_INDEX for lbl in labels):
            continue
        train_tok_records.append(
            {
                "input_ids": ids,
                "attention_mask": attn_mask,
                "labels": labels,
                "_capri_src_idx": len(surviving_train_rows),
            }
        )
        surviving_train_rows.append(row)

    if not train_tok_records:
        raise RuntimeError(f"Zero usable training rows after max_seq_len={recipe.data.max_seq_len}")
    row_sources = [_classify_row_source(r) for r in surviving_train_rows]
    loaded_by_source, _ = _summarize_source_counts(Counter(row_sources))
    consumed_counter: Counter[str] = Counter()
    train_mix_post_filter = summarize_mix_stats(
        surviving_train_rows,
        baseline_counts=train_mix_pre_filter.get("baseline_subtype_counts"),
    )

    # 2. Tokenize FULL VAL (160 rows) at FIXED_EVAL_MAX_SEQ_LEN=6144
    val_tok_records, _ = sft.tokenize_and_filter_sft_rows(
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
    resolved_attn = sft.resolve_attn_implementation("sdpa", PINNED_HF_MODEL_ID)
    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "dtype": torch.bfloat16,
        "quantization_config": bnb_config,
        **hf_load_common,
    }
    try:
        model = AutoModelForMultimodalLM.from_pretrained(
            base_model,
            attn_implementation=resolved_attn,
            **load_kwargs,
        )
    except (TypeError, ValueError):
        model_cfg = AutoConfig.from_pretrained(base_model, **hf_load_common)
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

    step_lr_log_holder: dict[str, list[dict[str, Any]]] = {"log": []}
    deadline_cb = _make_trial_deadline_callback_cls()(
        t_trial_start=t_total_start,
        trial_deadline_sec=trial_deadline_sec,
        fixed_steps=fixed_steps,
        stop_file=stop_file,
    )

    sft_args_kwargs, use_custom_length_sampler = sft.build_sft_training_kwargs(
        SFTConfig,
        group_by_length=True,
        base_kwargs={
            "output_dir": str(out_dir / "_checkpoints"),
            "run_name": recipe.recipe_id,
            "max_steps": fixed_steps,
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
            "seed": train_seed,
            "data_seed": train_seed,
            "report_to": "none",
            "remove_unused_columns": False,
        },
    )
    sft_args = SFTConfig(**sft_args_kwargs)
    collator = _make_source_tracking_collator(sft._make_assistant_only_collator(tokenizer))

    class _FixedAutoresearchSFTTrainer(SFTTrainer):
        def create_scheduler(self, num_training_steps: int, optimizer: Any = None) -> Any:
            if self.lr_scheduler is None:
                opt = self.optimizer if optimizer is None else optimizer
                sched, _, lr_log = build_fixed_horizon_scheduler(
                    opt,
                    scheduler_type=recipe.optimization.lr_scheduler_type,
                    warmup_ratio=recipe.optimization.warmup_ratio,
                    total_steps=fixed_steps,
                )
                self.lr_scheduler = sched
                step_lr_log_holder["log"] = lr_log
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def training_step(self, model: Any, inputs: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            src_idx_t = inputs.pop("_capri_src_idx", None)
            if src_idx_t is not None:
                for idx_val in src_idx_t.detach().cpu().tolist():
                    consumed_counter[row_sources[int(idx_val)]] += 1
            return super().training_step(model, inputs, *args, **kwargs)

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
                    generator=torch.Generator().manual_seed(train_seed),
                )
            return super()._get_train_sampler(train_dataset)

    trainer = _FixedAutoresearchSFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=[deadline_cb],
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
        f"[AR_TRIAL] recipe={recipe.recipe_id} fixed_steps={fixed_steps} train_seed={train_seed} target={recipe.lora.target_modules} "
        f"matched={len(lora_module_paths)} leaves={lora_leaf_names} "
        f"trainable={trainable_params:,}/{total_params:,} ({100.0*trainable_params/max(1,total_params):.3f}%)",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats()
    t_train_0 = time.monotonic()
    trainer.train()
    train_dur = time.monotonic() - t_train_0
    train_peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    train_peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)

    actual_steps = int(getattr(trainer.state, "global_step", 0) or 0)
    step_lr_log = step_lr_log_holder["log"]
    incomplete_reason: str | None = None
    if deadline_cb.deadline_exceeded or (time.monotonic() - t_total_start) >= trial_deadline_sec:
        incomplete_reason = f"trial_deadline_exceeded({trial_deadline_sec}s,steps={actual_steps}/{fixed_steps})"
    elif deadline_cb.stop_file_aborted:
        incomplete_reason = f"stop_file_aborted(steps={actual_steps}/{fixed_steps})"
    elif actual_steps < fixed_steps:
        incomplete_reason = f"incomplete_steps({actual_steps}/{fixed_steps})"

    eval_dur = 0.0
    dev_dur = 0.0
    eval_peak_alloc = 0.0
    eval_peak_res = 0.0
    gen_peak_alloc = 0.0
    gen_peak_res = 0.0
    metrics_block: dict[str, Any] | None = None
    dev_preds_payload: dict[str, Any] | None = None

    if incomplete_reason is None:
        # 3. Full 160-row val eval_loss
        torch.cuda.reset_peak_memory_stats()
        t_eval_0 = time.monotonic()
        eval_out = trainer.evaluate(eval_dataset=eval_dataset)
        eval_dur = time.monotonic() - t_eval_0
        eval_peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        eval_peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
        eval_loss = float(eval_out["eval_loss"])

        if (time.monotonic() - t_total_start) >= trial_deadline_sec:
            incomplete_reason = f"trial_deadline_exceeded_after_eval({trial_deadline_sec}s)"
        else:
            # 4. Greedy generation on all 40 dev rows (stopping tool turns at <|tool_response>)
            torch.cuda.reset_peak_memory_stats()
            t_dev_0 = time.monotonic()
            gen_model = trainer.model
            gen_model.eval()
            if hasattr(gen_model, "gradient_checkpointing_disable"):
                gen_model.gradient_checkpointing_disable()
            gen_model.config.use_cache = True
            tool_stop_ids = _resolve_gemma4_stop_token_ids(tokenizer, include_tool_response=True)
            reply_stop_ids = _resolve_gemma4_stop_token_ids(tokenizer, include_tool_response=False)

            dev_preds: dict[str, dict[str, str]] = {}
            for idx, row in enumerate(dev_rows, start=1):
                if (time.monotonic() - t_total_start) >= trial_deadline_sec:
                    incomplete_reason = f"trial_deadline_exceeded_during_dev_gen({idx}/{len(dev_rows)})"
                    break
                spec = extract_dev_row_spec(row)
                tool_raw = _greedy_generate_once(
                    gen_model,
                    processor,
                    tokenizer,
                    spec.tool_probe_messages,
                    spec.offered_tools,
                    max_new_tokens=256 if spec.has_tool_turn else 384,
                    stop_token_ids=tool_stop_ids if spec.has_tool_turn else reply_stop_ids,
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
                        stop_token_ids=reply_stop_ids,
                    )
                    entry["final_reply_raw"] = final_raw
                dev_preds[spec.record_id] = entry
                if idx % 10 == 0 or idx == len(dev_rows):
                    print(f"[AR_DEV_GEN] {idx}/{len(dev_rows)} completed ({time.monotonic() - t_dev_0:.1f}s)", flush=True)

            gen_peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            gen_peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
            dev_dur = time.monotonic() - t_dev_0

            if incomplete_reason is None:
                score_out = score_trial(
                    eval_loss=eval_loss,
                    dev_rows=dev_rows,
                    predictions=dev_preds,
                    require_all_groups=True,
                )
                metrics_block = {
                    "score": score_out["score"],
                    "effective_score": score_out["effective_score"],
                    "disqualified": score_out["disqualified"],
                    "disqualification_reasons": score_out["disqualification_reasons"],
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
                }
                dev_preds_payload = {
                    "recipe_id": recipe.recipe_id,
                    "recipe_hash": recipe.recipe_hash,
                    "predictions": dev_preds,
                    "details": score_out["details"],
                }

    overall_peak_alloc = max(train_peak_alloc, eval_peak_alloc, gen_peak_alloc)
    overall_peak_res = max(train_peak_res, eval_peak_res, gen_peak_res)
    vram_telemetry = {
        "train_peak_allocated_mib": train_peak_alloc,
        "train_peak_reserved_mib": train_peak_res,
        "eval_peak_allocated_mib": eval_peak_alloc,
        "eval_peak_reserved_mib": eval_peak_res,
        "gen_peak_allocated_mib": gen_peak_alloc,
        "gen_peak_reserved_mib": gen_peak_res,
        "overall_peak_allocated_mib": overall_peak_alloc,
        "overall_peak_reserved_mib": overall_peak_res,
    }
    print(f"[AR_VRAM] {json.dumps(vram_telemetry)}", flush=True)

    log_history = list(getattr(trainer.state, "log_history", []) or [])
    train_losses = [float(e["loss"]) for e in log_history if "loss" in e]
    total_dur = time.monotonic() - t_total_start
    status_str = "OK" if incomplete_reason is None else "INCOMPLETE"

    result = {
        "schema_version": 2,
        "status": status_str,
        "incomplete_reason": incomplete_reason,
        "mode": "gpu_qlora_l4",
        "formula_version": SCORE_FORMULA_VERSION,
        "recipe_id": recipe.recipe_id,
        "replica_of": recipe.replica_of,
        "recipe_hash": recipe.recipe_hash,
        "recipe_file_sha256": recipe.recipe_file_sha256,
        "recipe": recipe.to_full_dict(),
        "git_commit": audit["git_commit"],
        "git_dirty": audit["git_dirty"],
        "code_manifest_verified": audit["code_manifest_verified"],
        "code_manifest": audit["code_manifest"],
        "splits_verified": split_info["verified_hashes"],
        "metrics": metrics_block,
        "training": {
            "base_model": base_model,
            "hf_model_revision": hf_revision,
            "loaded_from_local_snapshot": is_local_snapshot,
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "train_seed": train_seed,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "batch_eff": batch_size * grad_accum,
            "eval_batch_size": eval_batch_size,
            "fixed_steps": fixed_steps,
            "steps": actual_steps,
            "scheduler_horizon_steps": fixed_steps,
            "scheduler_horizon_matched": (actual_steps == fixed_steps),
            "horizon_replanning_enabled": False,
            "trial_deadline_sec": trial_deadline_sec,
            "step_lr_log": step_lr_log,
            "sec_per_step": round(train_dur / max(1, actual_steps), 2),
            "train_duration_sec": round(train_dur, 2),
            "eval_duration_sec": round(eval_dur, 2),
            "dev_gen_duration_sec": round(dev_dur, 2),
            "total_duration_sec": round(total_dur, 2),
            "peak_vram_mib": overall_peak_alloc,
            "vram_telemetry": vram_telemetry,
            "train_loss_first": round(train_losses[0], 6) if train_losses else None,
            "train_loss_last": round(train_losses[-1], 6) if train_losses else None,
            "final_lr": step_lr_log[-1]["lr_after_step"] if step_lr_log else 0.0,
            "lm_only_lora_verified": True,
            "lora_matched_module_count": len(lora_module_paths),
            "lora_matched_leaf_types": lora_leaf_names,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "train_examples_kept": len(train_tok_records),
            "train_examples_dropped_over_len": skipped_over_length,
            "train_mix_pre_filter": train_mix_pre_filter,
            "train_mix_post_filter": train_mix_post_filter,
            "loaded_by_source": loaded_by_source,
            "consumed_examples_total": sum(consumed_counter.values()),
            "consumed_by_source": _summarize_source_counts(consumed_counter)[0],
            "consumed_shares_by_source": _summarize_source_counts(consumed_counter)[1],
            "train_max_seq_len": recipe.data.max_seq_len,
            "eval_max_seq_len_fixed": FIXED_EVAL_MAX_SEQ_LEN,
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    _write_trial_artifacts(
        out_dir=out_dir,
        private_out_dir=private_out_dir,
        result=result,
        dev_predictions_payload=dev_preds_payload,
    )

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single Capri autoresearch (v2) trial.")
    parser.add_argument("--recipe", required=True, type=Path, help="Path to recipe YAML.")
    parser.add_argument("--train-jsonl", required=True, type=Path, help="Path to Stage B train.jsonl.")
    parser.add_argument("--val-jsonl", required=True, type=Path, help="Path to Stage B val.jsonl.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for trial_result.json.")
    parser.add_argument(
        "--private-out-dir",
        type=Path,
        default=None,
        help="Optional separate private directory for raw dev_predictions.json.",
    )
    parser.add_argument("--splits-manifest", type=Path, default=DEFAULT_SPLITS_MANIFEST)
    parser.add_argument("--code-manifest", type=Path, default=DEFAULT_CODE_MANIFEST)
    parser.add_argument(
        "--skip-code-manifest",
        action="store_true",
        help="Testing-only bypass for code_manifest verification.",
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--hf-revision", default=PINNED_HF_MODEL_REVISION)
    parser.add_argument(
        "--fixed-steps",
        type=int,
        default=DEFAULT_FIXED_STEPS,
        help=f"Fixed optimizer-step horizon for all trials in the round (default: {DEFAULT_FIXED_STEPS}).",
    )
    parser.add_argument(
        "--trial-deadline-sec",
        type=float,
        default=DEFAULT_TRIAL_DEADLINE_SEC,
        help=f"Whole-trial wall-clock deadline in seconds (default: {int(DEFAULT_TRIAL_DEADLINE_SEC)} = 50 min).",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--stop-file", type=Path, default=None)
    parser.add_argument(
        "--open-pools-dir",
        type=Path,
        default=None,
        help="Optional directory containing provenance-verified open pool JSONL files for full_mix recipes.",
    )
    parser.add_argument(
        "--stage-b3-pools-dir",
        type=Path,
        default=None,
        help="Optional directory containing finalized Stage B3 Capri pool JSONL files for vx_round3 recipes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run complete CPU dry-run on tiny synthetic CausalLM + real PEFT/Trainer/score v2.",
    )
    parser.add_argument(
        "--dry-run-pred-mode",
        choices=("reference", "empty"),
        default="reference",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.fixed_steps < 1:
        raise ValueError(f"--fixed-steps must be >= 1, got {args.fixed_steps}")
    if args.trial_deadline_sec <= 0:
        raise ValueError(f"--trial-deadline-sec must be > 0, got {args.trial_deadline_sec}")

    recipe = load_and_validate_recipe(args.recipe)
    if args.dry_run:
        res = run_dry_run_trial(
            recipe=recipe,
            train_jsonl=args.train_jsonl,
            val_jsonl=args.val_jsonl,
            out_dir=args.out_dir,
            private_out_dir=args.private_out_dir,
            splits_manifest=args.splits_manifest,
            code_manifest_path=args.code_manifest,
            fixed_steps=args.fixed_steps,
            trial_deadline_sec=args.trial_deadline_sec,
            dry_run_pred_mode=args.dry_run_pred_mode,
            skip_code_manifest=args.skip_code_manifest,
            open_pools_dir=args.open_pools_dir,
            stage_b3_pools_dir=args.stage_b3_pools_dir,
        )
    else:
        res = run_gpu_trial(
            recipe=recipe,
            train_jsonl=args.train_jsonl,
            val_jsonl=args.val_jsonl,
            out_dir=args.out_dir,
            private_out_dir=args.private_out_dir,
            splits_manifest=args.splits_manifest,
            code_manifest_path=args.code_manifest,
            base_model=args.base_model,
            hf_revision=args.hf_revision,
            fixed_steps=args.fixed_steps,
            trial_deadline_sec=args.trial_deadline_sec,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            eval_batch_size=args.eval_batch_size,
            stop_file=args.stop_file,
            skip_code_manifest=args.skip_code_manifest,
            open_pools_dir=args.open_pools_dir,
            stage_b3_pools_dir=args.stage_b3_pools_dir,
        )
    m = res.get("metrics") or {}
    print(
        json.dumps(
            {
                "status": res["status"],
                "incomplete_reason": res["incomplete_reason"],
                "recipe_id": res["recipe_id"],
                "recipe_hash": res["recipe_hash"],
                "score": m.get("score"),
                "effective_score": m.get("effective_score"),
                "disqualified": m.get("disqualified"),
                "eval_loss": m.get("eval_loss"),
                "behavior_score": m.get("behavior_score"),
                "steps": res["training"]["steps"],
                "fixed_steps": res["training"]["fixed_steps"],
                "sec_per_step": res["training"]["sec_per_step"],
                "out_json": str(args.out_dir / "trial_result.json"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
