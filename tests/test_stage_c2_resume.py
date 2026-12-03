"""Offline CPU tests for Stage C2 resume-from-checkpoint support (capri-sft-v1 -> capri-sft-v1-e2)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from trl import SFTConfig

from train import stage_c_driver, train_sft_qlora as sft

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_110_EPOCH = 1.0186480186480187
CHECKPOINT_110_BEST_METRIC = 0.41317281126976013
CHECKPOINT_110_LR = 7.902084249171041e-05
CHECKPOINT_110_STEP_111_LR = 7.787e-05


def _make_synthetic_checkpoint_110(
    ckpt_dir: Path,
    *,
    best_model_checkpoint: str | None = None,
    use_real_sft_config: bool = True,
) -> Path:
    """Create a realistic synthetic checkpoint-110 matching exact GCS checkpoint facts."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = best_model_checkpoint if best_model_checkpoint is not None else str(ckpt_dir)

    (ckpt_dir / "adapter_model.safetensors").write_bytes(b"FAKE_SAFETENSORS")
    (ckpt_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 32}),
        encoding="utf-8",
    )
    torch.save({"state": {}, "param_groups": [{"lr": CHECKPOINT_110_LR}]}, ckpt_dir / "optimizer.pt")
    torch.save(
        {
            "last_epoch": 110,
            "_step_count": 111,
            "_last_lr": [CHECKPOINT_110_LR, CHECKPOINT_110_LR],
        },
        ckpt_dir / "scheduler.pt",
    )
    torch.save({"python": None, "numpy": None, "cpu": torch.get_rng_state()}, ckpt_dir / "rng_state.pth")
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": 110,
                "max_steps": 216,
                "epoch": CHECKPOINT_110_EPOCH,
                "best_metric": CHECKPOINT_110_BEST_METRIC,
                "best_model_checkpoint": best_ckpt,
                "best_global_step": 110,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if use_real_sft_config:
        sft_kwargs, _ = sft.build_sft_training_kwargs(
            SFTConfig,
            group_by_length=True,
            base_kwargs={
                "output_dir": str(ckpt_dir.parent),
                "run_name": "capri-sft-v1",
                "num_train_epochs": 2.0,
                "max_steps": -1,
                "per_device_train_batch_size": 2,
                "per_device_eval_batch_size": 2,
                "gradient_accumulation_steps": 8,
                "learning_rate": 1.5e-4,
                "warmup_steps": 0.05,
                "weight_decay": 0.01,
                "lr_scheduler_type": "cosine",
                "optim": "paged_adamw_8bit",
                "gradient_checkpointing": True,
                "eval_steps": 25,
                "save_steps": 25,
                "logging_steps": 5,
                "seed": 42,
                "load_best_model_at_end": True,
                "eval_strategy": "steps",
                "save_strategy": "steps",
                "report_to": "none",
                "use_cpu": True,
            },
        )
        ta = SFTConfig(**sft_kwargs)
    else:
        ta = SimpleNamespace(
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=8,
            train_sampling_strategy="group_by_length",
            optim="paged_adamw_8bit",
            learning_rate=1.5e-4,
            warmup_steps=0.05,
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            num_train_epochs=2.0,
            max_steps=-1,
            eval_steps=25,
            save_steps=25,
            logging_steps=5,
            seed=42,
            gradient_checkpointing=True,
            load_best_model_at_end=True,
        )
    torch.save(ta, ckpt_dir / "training_args.bin")
    return ckpt_dir


def _make_base_cfg(**overrides: Any) -> sft.SFTTrainConfig:
    cfg = sft.parse_args(
        [
            "--config",
            str(PROJECT_ROOT / "configs" / "sft_v1.json"),
            "--run-name",
            "capri-sft-v1-e2",
        ]
    )
    if not overrides:
        return cfg
    data = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}
    data.update(overrides)
    return sft.SFTTrainConfig(**data)


# ---------------------------------------------------------------------------
# 1. load_resume_checkpoint_metadata
# ---------------------------------------------------------------------------


def test_load_resume_checkpoint_metadata_valid_and_missing_files(tmp_path: Path) -> None:
    ckpt_dir = _make_synthetic_checkpoint_110(tmp_path / "capri-sft-v1" / "checkpoint-110")
    meta = sft.load_resume_checkpoint_metadata(ckpt_dir)

    assert meta["global_step"] == 110
    assert meta["max_steps"] == 216
    assert meta["epoch"] == pytest.approx(CHECKPOINT_110_EPOCH)
    assert meta["best_metric"] == pytest.approx(CHECKPOINT_110_BEST_METRIC)
    assert meta["best_model_checkpoint"] == str(ckpt_dir)
    assert meta["scheduler_last_epoch"] == 110
    assert meta["scheduler_last_lr"][0] == pytest.approx(CHECKPOINT_110_LR)

    prof = meta["profile"]
    assert prof["batch_size"] == 2
    assert prof["eval_batch_size"] == 2
    assert prof["grad_accum"] == 8
    assert prof["group_by_length"] is True
    assert prof["optim"] == "paged_adamw_8bit"
    assert prof["lr"] == pytest.approx(1.5e-4)
    assert prof["warmup_steps"] == pytest.approx(0.05)
    assert prof["weight_decay"] == pytest.approx(0.01)
    assert prof["seed"] == 42
    assert prof["num_train_epochs"] == pytest.approx(2.0)
    assert prof["eval_steps"] == 25
    assert prof["save_steps"] == 25
    assert prof["gradient_checkpointing"] is True

    # Missing any required file must fail closed
    for req_file in sft.REQUIRED_RESUME_CHECKPOINT_FILES:
        bad_dir = _make_synthetic_checkpoint_110(tmp_path / f"missing_{req_file.replace('.', '_')}")
        (bad_dir / req_file).unlink()
        with pytest.raises(FileNotFoundError, match=req_file):
            sft.load_resume_checkpoint_metadata(bad_dir)


# ---------------------------------------------------------------------------
# 2. resolve_resume_training_profile
# ---------------------------------------------------------------------------


def test_resolve_resume_training_profile_locks_across_gpu_tiers_and_rejects_conflicts(
    tmp_path: Path,
) -> None:
    ckpt_dir = _make_synthetic_checkpoint_110(tmp_path / "checkpoint-110")
    meta = sft.load_resume_checkpoint_metadata(ckpt_dir)
    cfg = _make_base_cfg(resume_from_checkpoint=str(ckpt_dir), no_reduce_max_steps=True)

    # Even on H100_80GB or A100_80GB (which normally use BF16 + gc=False + adamw_torch_fused + eval_bs=4),
    # resume MUST lock bs=2, eval_bs=2, ga=8, group_by_length=True, optim=paged_adamw_8bit, 4bit=True, gc=True!
    for gpu_name, vram, expected_tier in (
        ("NVIDIA H100 80GB HBM3", 80.0, "H100_80GB"),
        ("NVIDIA A100-SXM4-80GB", 80.0, "A100_80GB"),
        ("NVIDIA A100-SXM4-40GB", 40.0, "A100_40GB"),
        ("NVIDIA L4", 22.5, "L4_24GB"),
    ):
        gpu_prof = sft.resolve_gpu_training_profile(gpu_name, vram, batch_eff=16)
        locked = sft.resolve_resume_training_profile(meta, cfg, gpu_prof, planned_total_steps=216)
        assert locked["tier"] == expected_tier
        assert locked["batch_size"] == 2
        assert locked["eval_batch_size"] == 2
        assert locked["grad_accum"] == 8
        assert locked["group_by_length"] is True
        assert locked["optim"] == "paged_adamw_8bit"
        assert locked["load_in_4bit"] is True
        assert locked["gradient_checkpointing"] is True
        assert locked["est_cu_per_hour"] == gpu_prof["est_cu_per_hour"]
        assert locked["locked_from_checkpoint"] is True

    h100_prof = sft.resolve_gpu_training_profile("NVIDIA H100 80GB HBM3", 80.0, batch_eff=16)

    # Conflict checks: lr, warmup_ratio, weight_decay, seed, epochs, max_steps < 216
    with pytest.raises(ValueError, match="lr mismatch"):
        sft.resolve_resume_training_profile(meta, _make_base_cfg(lr=2.0e-4), h100_prof)
    with pytest.raises(ValueError, match="warmup_ratio mismatch"):
        sft.resolve_resume_training_profile(meta, _make_base_cfg(warmup_ratio=0.10), h100_prof)
    with pytest.raises(ValueError, match="weight_decay mismatch"):
        sft.resolve_resume_training_profile(meta, _make_base_cfg(weight_decay=0.05), h100_prof)
    with pytest.raises(ValueError, match="seed mismatch"):
        sft.resolve_resume_training_profile(meta, _make_base_cfg(seed=99), h100_prof)
    with pytest.raises(ValueError, match="epochs mismatch"):
        sft.resolve_resume_training_profile(meta, _make_base_cfg(epochs=1.0), h100_prof)
    with pytest.raises(ValueError, match="cfg.max_steps"):
        sft.resolve_resume_training_profile(meta, _make_base_cfg(max_steps=180), h100_prof)
    with pytest.raises(ValueError, match="planned_total_steps"):
        sft.resolve_resume_training_profile(meta, cfg, h100_prof, planned_total_steps=200)


# ---------------------------------------------------------------------------
# 3. validate_resume_state_on_begin & validate_resume_step_lr
# ---------------------------------------------------------------------------


def test_validate_resume_state_on_begin_and_step_lr(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoint-110"
    ckpt_dir.mkdir()

    class _FakeSched:
        def __init__(self, lr: float) -> None:
            self._lr = lr

        def get_last_lr(self) -> list[float]:
            return [self._lr, self._lr]

    good_state = SimpleNamespace(
        global_step=110,
        epoch=CHECKPOINT_110_EPOCH,
        max_steps=216,
        best_metric=CHECKPOINT_110_BEST_METRIC,
        best_model_checkpoint=str(ckpt_dir),
    )

    # Valid begin state passes
    verified = sft.validate_resume_state_on_begin(
        state=good_state,
        expected_step=110,
        expected_epoch=CHECKPOINT_110_EPOCH,
        expected_max_steps=216,
        expected_best_metric=CHECKPOINT_110_BEST_METRIC,
        expected_best_ckpt=str(ckpt_dir),
        expected_lr=CHECKPOINT_110_LR,
        base_lr=1.5e-4,
        lr_scheduler=_FakeSched(CHECKPOINT_110_LR),
    )
    assert verified["global_step"] == 110
    assert verified["lr"] == pytest.approx(CHECKPOINT_110_LR)

    # Valid first resumed step (111) passes
    step_ok = sft.validate_resume_step_lr(
        step=111,
        expected_step_after=111,
        expected_lr_before=CHECKPOINT_110_LR,
        base_lr=1.5e-4,
        lr_scheduler=_FakeSched(CHECKPOINT_110_STEP_111_LR),
    )
    assert step_ok["step"] == 111
    assert step_ok["lr_after"] == pytest.approx(CHECKPOINT_110_STEP_111_LR)

    # Fail: global_step=0 (silent restart!)
    with pytest.raises(RuntimeError, match="RESUME_INTEGRITY_FAILED"):
        sft.validate_resume_state_on_begin(
            state=SimpleNamespace(**{**good_state.__dict__, "global_step": 0}),
            expected_step=110,
            expected_epoch=CHECKPOINT_110_EPOCH,
            expected_max_steps=216,
            expected_best_metric=CHECKPOINT_110_BEST_METRIC,
            expected_best_ckpt=str(ckpt_dir),
            expected_lr=CHECKPOINT_110_LR,
            base_lr=1.5e-4,
            lr_scheduler=_FakeSched(CHECKPOINT_110_LR),
        )

    # Fail: LR reset to peak 1.5e-4
    with pytest.raises(RuntimeError, match="RESUME_INTEGRITY_FAILED"):
        sft.validate_resume_state_on_begin(
            state=good_state,
            expected_step=110,
            expected_epoch=CHECKPOINT_110_EPOCH,
            expected_max_steps=216,
            expected_best_metric=CHECKPOINT_110_BEST_METRIC,
            expected_best_ckpt=str(ckpt_dir),
            expected_lr=CHECKPOINT_110_LR,
            base_lr=1.5e-4,
            lr_scheduler=_FakeSched(1.5e-4),
        )

    # Fail: warmup restart LR = 1e-5
    with pytest.raises(RuntimeError, match="RESUME_INTEGRITY_FAILED"):
        sft.validate_resume_state_on_begin(
            state=good_state,
            expected_step=110,
            expected_epoch=CHECKPOINT_110_EPOCH,
            expected_max_steps=216,
            expected_best_metric=CHECKPOINT_110_BEST_METRIC,
            expected_best_ckpt=str(ckpt_dir),
            expected_lr=CHECKPOINT_110_LR,
            base_lr=1.5e-4,
            lr_scheduler=_FakeSched(1e-5),
        )

    # Fail: missing best_model_checkpoint directory on disk
    missing_ckpt = str(tmp_path / "deleted-checkpoint-110")
    with pytest.raises(RuntimeError, match="RESUME_INTEGRITY_FAILED"):
        sft.validate_resume_state_on_begin(
            state=SimpleNamespace(**{**good_state.__dict__, "best_model_checkpoint": missing_ckpt}),
            expected_step=110,
            expected_epoch=CHECKPOINT_110_EPOCH,
            expected_max_steps=216,
            expected_best_metric=CHECKPOINT_110_BEST_METRIC,
            expected_best_ckpt=missing_ckpt,
            expected_lr=CHECKPOINT_110_LR,
            base_lr=1.5e-4,
            lr_scheduler=_FakeSched(CHECKPOINT_110_LR),
        )

    # Fail: step 111 LR jumps back to peak 1.5e-4
    with pytest.raises(RuntimeError, match="RESUME_INTEGRITY_FAILED"):
        sft.validate_resume_step_lr(
            step=111,
            expected_step_after=111,
            expected_lr_before=CHECKPOINT_110_LR,
            base_lr=1.5e-4,
            lr_scheduler=_FakeSched(1.5e-4),
        )


# ---------------------------------------------------------------------------
# 4. ResumeIntegrityCallback + final-step eval/save trigger at step 216
# ---------------------------------------------------------------------------


def test_resume_integrity_callback_and_final_step_eval_save_at_216(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt_dir = _make_synthetic_checkpoint_110(tmp_path / "checkpoint-110")
    meta = sft.load_resume_checkpoint_metadata(ckpt_dir)
    holder: dict[str, Any] = {}
    cb = sft.ResumeIntegrityCallback(
        ckpt_meta=meta,
        base_lr=1.5e-4,
        has_eval_dataset=True,
        eval_steps=25,
        verification_holder=holder,
    )

    class _FakeSched:
        def __init__(self, lr: float) -> None:
            self.lr = lr

        def get_last_lr(self) -> list[float]:
            return [self.lr]

    sched = _FakeSched(CHECKPOINT_110_LR)
    state = SimpleNamespace(
        global_step=110,
        epoch=CHECKPOINT_110_EPOCH,
        max_steps=216,
        best_metric=CHECKPOINT_110_BEST_METRIC,
        best_model_checkpoint=str(ckpt_dir),
    )
    # Simulate stale stop flags restored from graceful-stop checkpoint-110
    control = SimpleNamespace(
        should_training_stop=True,
        should_epoch_stop=True,
        should_evaluate=False,
        should_save=False,
    )

    cb.on_train_begin(None, state, control, lr_scheduler=sched)
    assert control.should_training_stop is False
    assert control.should_epoch_stop is False
    assert holder["on_train_begin"]["global_step"] == 110

    # Step 111: LR decays cleanly; NOT final step -> no forced eval/save
    state.global_step = 111
    sched.lr = CHECKPOINT_110_STEP_111_LR
    cb.on_step_end(None, state, control, lr_scheduler=sched)
    assert holder["first_resumed_step"]["step"] == 111
    assert control.should_evaluate is False
    assert control.should_save is False

    # Step 215: not final step -> still False
    state.global_step = 215
    cb.on_step_end(None, state, control, lr_scheduler=sched)
    assert control.should_evaluate is False
    assert control.should_save is False

    # Step 216 (216 % 25 != 0): MUST force evaluate + save so step 216 competes for best_model_checkpoint!
    state.global_step = 216
    cb.on_step_end(None, state, control, lr_scheduler=sched)
    assert control.should_evaluate is True
    assert control.should_save is True

    out = capsys.readouterr().out
    assert "[RESUME_VERIFIED]" in out
    assert "[RESUME_STEP_VERIFIED]" in out


# ---------------------------------------------------------------------------
# 5. SpeedForecastAndBudgetCallback probe-step counting & no_reduce_max_steps
# ---------------------------------------------------------------------------


def test_speed_forecast_callback_resume_probe_and_no_reduce_max_steps(tmp_path: Path) -> None:
    now_box = [1000.0]

    def _fake_clock() -> float:
        return now_box[0]

    cfg = _make_base_cfg(
        resume_from_checkpoint=str(tmp_path / "checkpoint-110"),
        no_reduce_max_steps=True,
        budget_limit_cu=5.0,  # Intentionally tight so forecast triggers reduce_max_steps!
        has_cheaper_fallback=False,
        probe_steps=5,
        stop_file=str(tmp_path / "no_stop_file"),
    )
    l4_prof = sft.resolve_gpu_training_profile("NVIDIA L4", 22.5, batch_eff=16)
    fc_holder: dict[str, Any] = {}
    fb_flag = {"flag": False}
    cb = sft.SpeedForecastAndBudgetCallback(
        cfg=cfg,
        out_dir=tmp_path / "out",
        gpu_name="NVIDIA L4",
        gpu_profile=l4_prof,
        planned_total_steps=216,
        val_examples=96,
        eval_steps=25,
        batch_eff=16,
        gpu_cu_per_hour=2.0,
        export_reserve_cu=1.0,
        est_export_hours=0.21,
        has_eval_dataset=True,
        start_step=110,
        forecast_holder=fc_holder,
        fallback_triggered=fb_flag,
        clock=_fake_clock,
    )

    control = SimpleNamespace(should_training_stop=False, should_evaluate=False, should_save=False)

    # Steps 111..114 must NOT fire probe!
    for step, dt in ((111, 120.0), (112, 100.0), (113, 100.0), (114, 100.0)):
        now_box[0] += dt
        cb.on_step_end(None, SimpleNamespace(global_step=step), control)
        assert cb.probed is False
        assert fc_holder == {}

    # Step 115 (5th resumed step) fires probe using remaining=106 steps (216 - 110) and ~100 s/step!
    now_box[0] += 100.0
    cb.on_step_end(None, SimpleNamespace(global_step=115), control)
    assert cb.probed is True
    assert fc_holder["probe_step"] == 115
    assert fc_holder["start_step"] == 110
    assert fc_holder["planned_steps"] == 106
    assert fc_holder["remaining_steps"] == 106
    assert fc_holder["measured_sec_per_step"] == pytest.approx(100.0, rel=1e-3)
    # Forecast exceeds 5.0 CU -> decision is reduce_max_steps, BUT no_reduce_max_steps blocks shrinking!
    assert fc_holder["decision"] == "reduce_max_steps"
    assert cb.adjusted_max_steps is None
    assert control.should_training_stop is False
    assert fb_flag["flag"] is False

    # On intermediate tier with has_cheaper_fallback=True, fallback_cheaper_gpu MUST still work even when resuming!
    cfg_h100 = _make_base_cfg(
        resume_from_checkpoint=str(tmp_path / "checkpoint-110"),
        no_reduce_max_steps=True,
        budget_limit_cu=5.0,
        has_cheaper_fallback=True,
        probe_steps=5,
        stop_file=str(tmp_path / "no_stop_file"),
    )
    h100_prof = sft.resolve_gpu_training_profile("NVIDIA H100 80GB HBM3", 80.0, batch_eff=16)
    fb_h100 = {"flag": False}
    cb_h100 = sft.SpeedForecastAndBudgetCallback(
        cfg=cfg_h100,
        out_dir=tmp_path / "out_h100",
        gpu_name="NVIDIA H100 80GB HBM3",
        gpu_profile=h100_prof,
        planned_total_steps=216,
        val_examples=96,
        eval_steps=25,
        batch_eff=16,
        gpu_cu_per_hour=15.5,
        export_reserve_cu=2.5,
        est_export_hours=0.12,
        has_eval_dataset=True,
        start_step=110,
        fallback_triggered=fb_h100,
        clock=_fake_clock,
    )
    ctrl_h100 = SimpleNamespace(should_training_stop=False, should_evaluate=False, should_save=False)
    for step in range(111, 116):
        now_box[0] += 50.0
        cb_h100.on_step_end(None, SimpleNamespace(global_step=step), ctrl_h100)
    assert cb_h100.probed is True
    assert fb_h100["flag"] is True
    assert ctrl_h100.should_training_stop is True


# ---------------------------------------------------------------------------
# 6. stage_c_driver.py dry-run, collision guard & train_sft_qlora.py dry-run
# ---------------------------------------------------------------------------


def test_stage_c_driver_resume_dry_run_and_collision_guard() -> None:
    ckpt_gcs = "gs://your-gcs-bucket/capri-gemma4-e4b/runs/capri-sft-v1/checkpoints/checkpoint-110"
    ckpt_local = "/content/outputs/capri-sft-v1/checkpoint-110"

    # 1. Valid Stage C2 resume dry-run under new run name capri-sft-v1-e2
    res_ok = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train" / "stage_c_driver.py"),
            "--dry-run",
            "--run-name",
            "capri-sft-v1-e2",
            "--resume-from-gcs",
            ckpt_gcs,
            "--resume-local-dir",
            ckpt_local,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(res_ok.stdout)
    assert plan["run_name"] == "capri-sft-v1-e2"
    assert plan["sft_gcs_uri"].endswith("/runs/capri-sft-v1-e2")
    assert plan["export_gcs_uri"].endswith("/exports/capri-sft-v1-e2")
    assert plan["resume_from_gcs"] == ckpt_gcs
    assert plan["resume_local_dir"] == ckpt_local
    assert plan["resume_source_run"] == "capri-sft-v1"
    assert plan["no_reduce_max_steps"] is True
    assert plan["require_4bit"] is True

    # 2. Auto-derivation of --resume-local-dir when omitted
    derived = stage_c_driver.resolve_resume_config(
        ckpt_gcs,
        None,
        run_name="capri-sft-v1-e2",
        gcs_root="gs://your-gcs-bucket/capri-gemma4-e4b",
    )
    assert derived["resume_local_dir"] == "/content/outputs/capri-sft-v1/checkpoint-110"

    # 3. Collision guard MUST reject --run-name capri-sft-v1 when resuming from runs/capri-sft-v1/...
    with pytest.raises(ValueError, match="collision"):
        stage_c_driver.resolve_resume_config(
            ckpt_gcs,
            ckpt_local,
            run_name="capri-sft-v1",
            gcs_root="gs://your-gcs-bucket/capri-gemma4-e4b",
        )
    res_bad = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train" / "stage_c_driver.py"),
            "--dry-run",
            "--run-name",
            "capri-sft-v1",
            "--resume-from-gcs",
            ckpt_gcs,
            "--resume-local-dir",
            ckpt_local,
        ],
        capture_output=True,
        text=True,
    )
    assert res_bad.returncode != 0
    assert "collision" in (res_bad.stderr + res_bad.stdout).lower()

    # 4. train_sft_qlora.py --dry-run includes resume_from_checkpoint & no_reduce_max_steps=True
    res_sft = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train" / "train_sft_qlora.py"),
            "--config",
            str(PROJECT_ROOT / "configs" / "sft_v1.json"),
            "--run-name",
            "capri-sft-v1-e2",
            "--resume-from-checkpoint",
            ckpt_local,
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    sft_plan = json.loads(res_sft.stdout)
    assert sft_plan["resume_from_checkpoint"] == ckpt_local
    assert sft_plan["no_reduce_max_steps"] is True
    assert sft_plan["config"]["resume_from_checkpoint"] == ckpt_local
    assert sft_plan["config"]["no_reduce_max_steps"] is True


# ---------------------------------------------------------------------------
# 7. scripts/run_stage_C.sh resume forwarding, CAPRI_LOG_PREFIX & collision guard
# ---------------------------------------------------------------------------


def test_run_stage_c_sh_resume_forwarding_log_prefix_and_collision_guard(tmp_path: Path) -> None:
    bash_res = subprocess.run(
        ["bash", "-n", str(PROJECT_ROOT / "scripts" / "run_stage_C.sh")],
        capture_output=True,
        text=True,
    )
    assert bash_res.returncode == 0, bash_res.stderr

    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    for d in (fake_gcs, job_dir, bin_dir):
        d.mkdir(parents=True, exist_ok=True)

    gcs_b_dir = fake_gcs / "bucket" / "capri-gemma4-e4b" / "data" / "stage_B" / "final"
    gcs_b_dir.mkdir(parents=True)
    tr = gcs_b_dir / "train.jsonl"
    va = gcs_b_dir / "val.jsonl"
    tr.write_text('{"id":"tr1"}\n', encoding="utf-8")
    va.write_text('{"id":"va1"}\n', encoding="utf-8")
    m_path = job_dir / "stage_B_manifest.json"
    m_path.write_text(
        json.dumps(
            {
                "stage": "stage_B_final",
                "thresholds": {"passed": True, "failures": []},
                "files": {
                    "train.jsonl": {"sha256": stage_c_driver.compute_sha256(tr)},
                    "val.jsonl": {"sha256": stage_c_driver.compute_sha256(va)},
                },
            }
        ),
        encoding="utf-8",
    )
    (job_dir / "sa-key.json").write_text("{}", encoding="utf-8")
    (job_dir / "capri_repo_C.tar.gz").write_bytes(b"tar")
    (job_dir / "stage_c_driver.py").write_text("# driver\n", encoding="utf-8")
    # Pre-existing C1 log must NOT be clobbered when CAPRI_LOG_PREFIX=stage_C2!
    (job_dir / "stage_C.out").write_text("PRESERVED_C1_LOG\n", encoding="utf-8")

    gcloud_bin = bin_dir / "gcloud"
    gcloud_bin.write_text(
        f"""#!/usr/bin/env python3
import shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
args = sys.argv[1:]
def to_path(uri):
    assert uri.startswith("gs://")
    return ROOT / uri[5:]
if args[:2] == ["storage", "cat"]:
    p = to_path(args[2])
    if not p.is_file():
        sys.exit(1)
    sys.stdout.buffer.write(p.read_bytes())
    sys.exit(0)
if args[:2] == ["storage", "cp"]:
    src, dst = args[2], args[3]
    p_dst = to_path(dst) if dst.startswith("gs://") else Path(dst)
    p_src = to_path(src) if src.startswith("gs://") else Path(src)
    p_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_src, p_dst)
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    gcloud_bin.chmod(gcloud_bin.stat().st_mode | stat.S_IXUSR)

    captured_entry = tmp_path / "captured_entry.py"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import hashlib, json, re, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
CAP = Path({str(captured_entry)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 100.00 compute units")
    print("Active assignments: 0")
    sys.exit(0)
if cmd in ("new", "upload", "stop"):
    sys.exit(0)
if cmd == "exec":
    f_idx = args.index("--file") + 1
    entry_txt = Path(args[f_idx]).read_text(encoding="utf-8")
    CAP.write_text(entry_txt, encoding="utf-8")
    m = re.search(r'"--status-gcs-uri",\\s*\\x27([^\\x27]+)\\x27', entry_txt)
    status_uri = m.group(1) if m else ""
    status_p = ROOT / status_uri[5:] if status_uri.startswith("gs://") else None
    exp_dir = ROOT / "bucket" / "capri-gemma4-e4b" / "exports" / "capri-sft-v1-e2"
    exp_dir.mkdir(parents=True, exist_ok=True)
    gguf = exp_dir / "capri-sft-v1-e2-q4_k_m.gguf"
    gguf.write_bytes(b"GGUF_C2_OK")
    h = hashlib.sha256(gguf.read_bytes()).hexdigest()
    (exp_dir / "SHA256SUMS").write_text(f"{{h}}  capri-sft-v1-e2-q4_k_m.gguf\\n")
    if status_p:
        status_p.parent.mkdir(parents=True, exist_ok=True)
        status_p.write_text(json.dumps({{"status": "DONE", "exit_code": 0}}))
    print("STAGE_C_STATUS=DONE STAGE_C_EXIT_CODE=0")
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    resume_gcs = "gs://bucket/capri-gemma4-e4b/runs/capri-sft-v1/checkpoints/checkpoint-110"
    resume_local = "/content/outputs/capri-sft-v1/checkpoint-110"
    base_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "COLAB_BIN": str(colab_bin),
        "CAPRI_SA_KEY": str(job_dir / "sa-key.json"),
        "CAPRI_JOB_DIR": str(job_dir),
        "CAPRI_GCS_ROOT": "gs://bucket/capri-gemma4-e4b",
        "CAPRI_STAGE_B_MANIFEST": str(m_path),
        "CAPRI_GPU_ORDER": "L4",
        "CAPRI_WATCHDOG_POLL_SEC": "1",
        "CAPRI_STOP_CONFIRM_WAIT_SEC": "0",
        "CAPRI_RESUME_FROM_GCS": resume_gcs,
        "CAPRI_RESUME_LOCAL_DIR": resume_local,
        "CAPRI_LOG_PREFIX": "stage_C2",
    }

    # 1. Collision guard in run_stage_C.sh rejects CAPRI_RUN_NAME=capri-sft-v1 BEFORE touching Colab!
    r_col = subprocess.run(
        ["bash", str(PROJECT_ROOT / "scripts" / "run_stage_C.sh")],
        env={**base_env, "CAPRI_RUN_NAME": "capri-sft-v1"},
        capture_output=True,
        text=True,
    )
    assert r_col.returncode != 0
    assert "collides" in r_col.stderr.lower()

    # 2. Valid Stage C2 run under capri-sft-v1-e2 forwards resume args & isolates logs
    r_ok = subprocess.run(
        ["bash", str(PROJECT_ROOT / "scripts" / "run_stage_C.sh")],
        env={**base_env, "CAPRI_RUN_NAME": "capri-sft-v1-e2"},
        capture_output=True,
        text=True,
    )
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    assert (job_dir / "stage_C.out").read_text(encoding="utf-8") == "PRESERVED_C1_LOG\n"
    assert (job_dir / "stage_C2.out").is_file()
    assert (job_dir / "stage_C2_l4_tier1.out").is_file()

    entry_txt = captured_entry.read_text(encoding="utf-8")
    assert "--resume-from-gcs" in entry_txt
    assert resume_gcs in entry_txt
    assert "--resume-local-dir" in entry_txt
    assert resume_local in entry_txt
    assert "if True:\n    cmd.append(\"--no-reduce-max-steps\")" in entry_txt

    # 3. watch_stage_C_epoch1.py running guard aborts fail-closed BEFORE Colab!
    pgrep_stub = bin_dir / "pgrep"
    pgrep_stub.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    pgrep_stub.chmod(pgrep_stub.stat().st_mode | stat.S_IXUSR)
    r_watch = subprocess.run(
        ["bash", str(PROJECT_ROOT / "scripts" / "run_stage_C.sh")],
        env={**base_env, "CAPRI_RUN_NAME": "capri-sft-v1-e2"},
        capture_output=True,
        text=True,
    )
    assert r_watch.returncode != 0
    assert "watch_stage_C_epoch1.py" in r_watch.stderr


def test_download_resume_checkpoint_from_gcs_no_double_nesting_and_driver_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    src_ckpt = _make_synthetic_checkpoint_110(tmp_path / "remote_ckpt_110")
    dst_dir = tmp_path / "content" / "outputs" / "capri-sft-v1" / "checkpoint-110"
    # Pre-seed stale file to verify clean overwrite without double-nesting
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "stale.tmp").write_text("old", encoding="utf-8")

    seen_cmds: list[list[str]] = []

    def _fake_stream_cmd(cmd: list[str], label: str, log_fh: Any, **kwargs: Any) -> int:
        seen_cmds.append(cmd)
        assert cmd[:4] == ["gcloud", "storage", "cp", "--recursive"]
        assert cmd[4].endswith("/checkpoint-110/*")
        target = Path(cmd[5])
        for f in src_ckpt.iterdir():
            if f.is_file():
                (target / f.name).write_bytes(f.read_bytes())
        return 0

    monkeypatch.setattr(stage_c_driver, "_stream_cmd", _fake_stream_cmd)
    out_dir = stage_c_driver.download_resume_checkpoint_from_gcs(
        "gs://your-gcs-bucket/capri-gemma4-e4b/runs/capri-sft-v1/checkpoints/checkpoint-110",
        dst_dir,
        io.StringIO(),
    )
    assert out_dir == dst_dir
    assert not (dst_dir / "stale.tmp").exists()
    assert not (dst_dir / "checkpoint-110").exists()
    assert (dst_dir / "trainer_state.json").is_file()
    assert len(seen_cmds) == 1

    # Verify CLI rejects gs:// passed to train_sft_qlora --resume-from-checkpoint
    with pytest.raises(ValueError, match="local checkpoint directory path"):
        sft.parse_args(
            [
                "--resume-from-checkpoint",
                "gs://your-gcs-bucket/capri-gemma4-e4b/runs/capri-sft-v1/checkpoints/checkpoint-110",
            ]
        )

    # Verify stage_c_driver source enforces stale stop-file cleanup and disables OOM fallback on resume
    drv_src = (PROJECT_ROOT / "train" / "stage_c_driver.py").read_text(encoding="utf-8")
    assert "Path(args.stop_file).unlink(missing_ok=True)" in drv_src
    assert 'if resume_cfg["enabled"]:' in drv_src
    assert "refusing OOM fallback" in drv_src
    assert "--require-4bit" in drv_src

