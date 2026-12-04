"""Red->Green tests for Codex Gate AR5 fixes (all-pairs noise, provisional ledger, budget/timers, 9th recipe)."""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ar import colab_queue_driver, recipe_schema

REPO_ROOT = Path(__file__).resolve().parents[1]
AR_DIR = REPO_ROOT / "ar"
ROUND1_DIR = AR_DIR / "rounds" / "round1"
LAUNCHER = REPO_ROOT / "scripts" / "run_stage_C.sh"
RUN_AR_SH = AR_DIR / "run_autoresearch.sh"
LOCAL_STAGE_B_DIR = Path("/home/cyberdid/Projects/finetune/overseer/data_B")


def _mk_entry(
    rid: str,
    score: float | None,
    *,
    status: str = "OK",
    disqualified: bool = False,
    replica_of: str | None = None,
) -> dict[str, Any]:
    return {
        "round_id": "round1",
        "attempt_id": f"{rid}__a1",
        "recipe_id": rid,
        "replica_of": replica_of,
        "status": status,
        "decision": "disqualified" if disqualified else ("provisional" if status == "OK" else status.lower()),
        "disqualified": disqualified,
        "score": score,
        "effective_score": 0.0 if (disqualified or score is None) else score,
        "gpu_type": "H100",
        "artifact_hashes": {
            "recipe.yaml": {"sha256": "a" * 64},
            "trial_result.json": {"sha256": "b" * 64},
        },
    }


# ---------------------------------------------------------------------------
# Fix 1 — Missing / INCOMPLETE / DQ 06 OR 07 MUST force winner=None (no 1-pair winner!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario",
    [
        "missing_07",
        "incomplete_07",
        "dq_07",
        "missing_06",
        "dq_06",
        "dq_03",
    ],
)
def test_ar5_fix1_any_missing_incomplete_or_dq_noise_pair_forces_winner_null(scenario: str) -> None:
    pairs = [
        ("r1_00_baseline_v1_e2", "r1_06_baseline_seed2"),
        ("r1_03_lr25e5_r32a64_subtypes", "r1_07_replica_best_seed2"),
    ]
    entries: list[dict[str, Any]] = [
        _mk_entry("r1_00_baseline_v1_e2", 0.700),
        _mk_entry("r1_01_lr25e5", 0.780),
        _mk_entry("r1_03_lr25e5_r32a64_subtypes", 0.790, disqualified=(scenario == "dq_03")),
    ]
    if scenario == "missing_06":
        pass
    elif scenario == "dq_06":
        entries.append(_mk_entry("r1_06_baseline_seed2", 0.705, disqualified=True, replica_of="r1_00_baseline_v1_e2"))
    else:
        entries.append(_mk_entry("r1_06_baseline_seed2", 0.705, replica_of="r1_00_baseline_v1_e2"))

    if scenario == "missing_07":
        pass
    elif scenario == "incomplete_07":
        entries.append(_mk_entry("r1_07_replica_best_seed2", None, status="INCOMPLETE", disqualified=True, replica_of="r1_03_lr25e5_r32a64_subtypes"))
    elif scenario == "dq_07":
        entries.append(_mk_entry("r1_07_replica_best_seed2", 0.785, disqualified=True, replica_of="r1_03_lr25e5_r32a64_subtypes"))
    else:
        entries.append(_mk_entry("r1_07_replica_best_seed2", 0.785, replica_of="r1_03_lr25e5_r32a64_subtypes"))

    summary = colab_queue_driver._build_round_summary(
        session_attempt_id="sess_ar5_fix1",
        baseline_recipe_id="r1_00_baseline_v1_e2",
        baseline_verified=True,
        baseline_score=0.700,
        baseline_attempt_id="r1_00_baseline_v1_e2__a1",
        replica_score=0.705 if scenario not in ("missing_06", "dq_06") else None,
        replica_attempt_id="r1_06_baseline_seed2__a1",
        entries=entries,
        round_id="round1",
        expected_recipe_ids=[
            "r1_00_baseline_v1_e2",
            "r1_06_baseline_seed2",
            "r1_01_lr25e5",
            "r1_03_lr25e5_r32a64_subtypes",
            "r1_07_replica_best_seed2",
        ],
        baseline_replica_recipe_id="r1_06_baseline_seed2",
        noise_replica_pairs=pairs,
    )
    assert summary["winner"] is None, f"scenario={scenario} MUST NOT pick a winner from 1 pair! got {summary}"
    assert summary["round_winner_recipe_id"] is None
    assert summary["noise_floor"] is None
    assert summary["replica_ok"] is False
    assert summary["winner_reason"]
    assert all(v["keep"] is False for v in summary["candidate_verdicts"])


# ---------------------------------------------------------------------------
# Fix 2 — Ledger is provisional only (NO keep=true); summary is authoritative!
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(),
    reason="Local Stage B snapshot missing",
)
def test_ar5_fix2_ledger_provisional_only_and_summary_rejects_0_015_at_final_0_030_noise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce exact Codex scenario:
    - 00 = 0.700, 06 = 0.708 (initial pair diff = 0.008)
    - 01 = 0.715 (gain = +0.015 > 0.008, but < final noise 0.030!)
    - 03 = 0.750, 07 = 0.720 (second pair diff = 0.030 -> final noise_floor = 0.030)
    Verify:
    - NO ledger entry has decision == 'keep' or keep == True (candidates are 'provisional');
    - round_summary.json has noise_floor == 0.030, rejects 01 (keep=False), keeps 03 (+0.050 > 0.030).
    """
    from tests.test_codex_gate_ar1_fixes import _make_fake_gcloud_with_gen

    fake_gcs = tmp_path / "fake_gcs"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    _make_fake_gcloud_with_gen(bin_dir, fake_gcs)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    q_dir = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "queue"
    q_dir.mkdir(parents=True)
    for fname in (
        "01_r1_00_baseline_v1_e2.yaml",
        "02_r1_06_baseline_seed2.yaml",
        "03_r1_01_lr25e5.yaml",
        "05_r1_03_lr25e5_r32a64_subtypes.yaml",
        "06_r1_07_replica_best_seed2.yaml",
    ):
        (q_dir / fname).write_bytes((ROUND1_DIR / fname).read_bytes())

    score_map = {
        "r1_00_baseline_v1_e2": 0.700,
        "r1_06_baseline_seed2": 0.708,
        "r1_01_lr25e5": 0.715,
        "r1_03_lr25e5_r32a64_subtypes": 0.750,
        "r1_07_replica_best_seed2": 0.720,
    }

    def _fake_trial_subproc(cmd: Any, *, cwd: Path, env: dict[str, str], trial_log_path: Path, timeout_sec: float) -> tuple[int, bool]:
        cmd_list = list(cmd)
        rec_p = Path(cmd_list[cmd_list.index("--recipe") + 1])
        out_dir = Path(cmd_list[cmd_list.index("--out-dir") + 1])
        rec = recipe_schema.load_and_validate_recipe(rec_p)
        sc = score_map[rec.recipe_id]
        out_dir.mkdir(parents=True, exist_ok=True)
        trial_log_path.write_text(f"stub trial {rec.recipe_id}\n", encoding="utf-8")
        payload = {
            "schema_version": 2,
            "formula_version": "v3",
            "status": "OK",
            "recipe_id": rec.recipe_id,
            "recipe_hash": rec.recipe_hash,
            "replica_of": rec.replica_of,
            "git_commit": "a" * 40,
            "code_manifest": {"code_manifest_sha256": "c" * 64},
            "metrics": {
                "score": sc,
                "effective_score": sc,
                "disqualified": False,
                "disqualification_reasons": [],
                "eval_loss": 0.55,
                "eval_loss_norm": 0.57695,
                "behavior_score": 0.90,
                "tool_call_rate": 0.90,
                "reply_language_rate": 0.95,
                "consent_off_rate": 1.0,
                "guest_isolation_rate": 1.0,
                "channel_leak_rate": 0.0,
            },
            "training": {
                "hf_model_revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
                "steps": 16,
                "fixed_steps": 16,
                "scheduler_horizon_matched": True,
                "sec_per_step": 10.0,
                "peak_vram_mib": 14000.0,
                "vram_telemetry": {"overall_peak_allocated_mib": 14000.0},
            },
        }
        (out_dir / "trial_result.json").write_text(json.dumps(payload), encoding="utf-8")
        return 0, False

    monkeypatch.setattr(colab_queue_driver, "_run_trial_subprocess_with_deadline", _fake_trial_subproc)

    summary = colab_queue_driver.run_queue_loop(
        gcs_root="gs://bucket/capri-gemma4-e4b",
        repo_dir=REPO_ROOT,
        train_jsonl=LOCAL_STAGE_B_DIR / "train.jsonl",
        val_jsonl=LOCAL_STAGE_B_DIR / "val.jsonl",
        work_dir=tmp_path / "work",
        splits_manifest=AR_DIR / "splits_manifest_v2.json",
        status_gcs_uris=[
            "gs://bucket/capri-gemma4-e4b/autoresearch/driver_status.json",
        ],
        stop_file=tmp_path / "STOP",
        base_model="google/gemma-4-E4B-it",
        round_id="round1",
        expected_recipe_ids=list(score_map.keys()),
        baseline_recipe_id="r1_00_baseline_v1_e2",
        baseline_replica_recipe_id="r1_06_baseline_seed2",
        noise_replica_pairs=[
            ("r1_00_baseline_v1_e2", "r1_06_baseline_seed2"),
            ("r1_03_lr25e5_r32a64_subtypes", "r1_07_replica_best_seed2"),
        ],
        fixed_steps=16,
        trial_deadline_sec=4200.0,
        idle_timeout_sec=0.05,
        poll_interval_sec=0.01,
        budget_limit_cu=60.0,
        graceful_stop_cu=55.0,
        gpu_name="NVIDIA H100 80GB HBM3",
        skip_code_manifest=True,
    )
    assert summary["status"] == "DONE"

    ar_gcs = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch"
    ledger = [json.loads(l) for l in (ar_gcs / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(ledger) == 5
    for entry in ledger:
        assert entry["decision"] != "keep", f"Ledger MUST NOT emit final decision='keep'! {entry}"
        assert entry.get("keep") is not True, f"Ledger MUST NOT emit keep=True! {entry}"
    e_01 = next(e for e in ledger if e["recipe_id"] == "r1_01_lr25e5")
    assert e_01["decision"] == "provisional"
    e_03 = next(e for e in ledger if e["recipe_id"] == "r1_03_lr25e5_r32a64_subtypes")
    assert e_03["decision"] == "provisional"

    rs = json.loads((ar_gcs / "latest_round_summary_round1.json").read_text(encoding="utf-8"))
    assert rs["noise_floor"] == pytest.approx(0.030)
    verdicts = {v["recipe_id"]: v for v in rs["candidate_verdicts"]}
    assert verdicts["r1_01_lr25e5"]["keep"] is False
    assert verdicts["r1_03_lr25e5_r32a64_subtypes"]["keep"] is True
    assert rs["winner"] == "r1_03_lr25e5_r32a64_subtypes"


# ---------------------------------------------------------------------------
# Fix 3 — Budget 60/55/58, GPU-aware rates, timers >= N_trials*4200 + 1800, H100 @ 12 CU/hr runs all 9 trials
# ---------------------------------------------------------------------------


def test_ar5_fix3_budget_60_55_58_timers_and_h100_12cu_does_not_stop_before_9th_trial(tmp_path: Path) -> None:
    from tests.test_codex_gate_ar0_fixes import _setup_ar_launcher_env

    ar_sh = RUN_AR_SH.read_text(encoding="utf-8")
    assert 'CAPRI_BUDGET_LIMIT_CU:-110.0' in ar_sh or 'CAPRI_BUDGET_LIMIT_CU:-110}' in ar_sh
    assert 'CAPRI_GRACEFUL_STOP_CU:-100.0' in ar_sh or 'CAPRI_GRACEFUL_STOP_CU:-100}' in ar_sh
    assert 'CAPRI_HARD_STOP_CU:-105.0' in ar_sh or 'CAPRI_HARD_STOP_CU:-105}' in ar_sh

    m_wall = re.search(r"CAPRI_WALL_TIMEOUT_SEC:-(\d+)", ar_sh)
    m_alloc = re.search(r"CAPRI_ALLOC_TO_STOP_DEADLINE_SEC:-(\d+)", ar_sh)
    assert m_wall and m_alloc
    min_required_sec = 9 * 4200 + 1800  # 39600s
    assert int(m_wall.group(1)) >= min_required_sec, f"wall timeout {m_wall.group(1)} < {min_required_sec}"
    assert int(m_alloc.group(1)) >= min_required_sec, f"alloc_to_stop {m_alloc.group(1)} < {min_required_sec}"

    # GPU forecast rates
    assert colab_queue_driver.estimate_cu_rate_for_gpu("NVIDIA H100 80GB HBM3") == pytest.approx(13.0)
    assert colab_queue_driver.estimate_cu_rate_for_gpu("NVIDIA A100-SXM4-40GB") == pytest.approx(6.0)
    assert colab_queue_driver.estimate_cu_rate_for_gpu("NVIDIA L4") == pytest.approx(3.0)

    # Pre-trial budget on H100 before 9th trial: 8 trials x 22 min + 5 min bootstrap = 181 min = 3.017h
    # At 13 CU/hr forecast -> 39.22 CU spent; next trial ~4.8 CU + 0.5 reserve = 44.52 <= 55.0 -> ALLOWED!
    allowed, ceiling, proj = colab_queue_driver.check_pre_trial_budget(
        est_cu_spent=39.22,
        est_next_trial_cu=4.8,
        stop_reserve_cu=0.5,
        budget_limit_cu=60.0,
        graceful_stop_cu=55.0,
    )
    assert allowed is True and ceiling == pytest.approx(55.0) and proj < 55.0

    # REAL launcher watchdog test on H100 at 12 CU/hr across 8 trials (3.5 hr = 42.0 CU spent):
    # MUST NOT upload STOP file or trigger HARD_STOP before the 9th trial!
    fake_gcs, _, bin_dir, env = _setup_ar_launcher_env(tmp_path)
    calls_log = tmp_path / "colab_calls.log"
    stop_uploaded = tmp_path / "stop_uploaded"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
LOG = Path({str(calls_log)!r})
STOP_UP = Path({str(stop_uploaded)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with LOG.open("a") as fh:
    fh.write(" ".join(args) + "\\n")
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    uc = LOG.with_suffix(".ucnt")
    n = int(uc.read_text()) if uc.exists() else 0
    uc.write_text(str(n + 1))
    if n < 3:
        print("Current balance: 100.00 compute units")
        print("Active assignments: 0")
    else:
        # 3.5 hr on H100 @ 12 CU/hr = 42.00 CU spent (entering 9th trial!)
        print("Current balance: 58.00 compute units")
        print("Active assignments: 1")
    sys.exit(0)
if cmd == "upload":
    if "/content/STAGE_C_STOP_FOR_EXPORT" in args:
        STOP_UP.write_text("STOP_TRIGGERED")
    sys.exit(0)
if cmd == "exec":
    time.sleep(2.5)
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    r_h100 = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={
            **env,
            "COLAB_BIN": str(colab_bin),
            "CAPRI_GPU_ORDER": "H100",
            "CAPRI_BUDGET_LIMIT_CU": "60.0",
            "CAPRI_GRACEFUL_STOP_CU": "55.0",
            "CAPRI_HARD_STOP_CU": "58.0",
            "CAPRI_RATE_ELAPSED_SIM_SEC": str(int(3.5 * 3600)),  # 3.5 hr -> measured 12.0 CU/hr
        },
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert not stop_uploaded.exists(), (
        f"Watchdog stopped H100 prematurely at 42.0 CU (12 CU/hr, entering 9th trial)!\n"
        f"{r_h100.stdout}\n{r_h100.stderr}"
    )
    assert "HARD_STOP" not in (r_h100.stdout + r_h100.stderr)
    assert "status=OK" in (r_h100.stdout + r_h100.stderr)


# ---------------------------------------------------------------------------
# Fix 4 — 9th recipe 08_official_lr2e4_r32a64 & exact 9-recipe order
# ---------------------------------------------------------------------------


def test_ar5_fix4_ninth_recipe_official_gemma_tool_use_and_exact_order() -> None:
    files = sorted(ROUND1_DIR.glob("*.yaml"))
    assert len(files) == 9, f"Expected 9 Round 1 recipes, got {[f.name for f in files]}"
    recipes = [recipe_schema.load_and_validate_recipe(f) for f in files]
    expected_ids = [
        "r1_00_baseline_v1_e2",
        "r1_06_baseline_seed2",
        "r1_01_lr25e5",
        "r1_02_lr25e5_r32a64",
        "r1_03_lr25e5_r32a64_subtypes",
        "r1_07_replica_best_seed2",
        "r1_04_lr35e5",
        "r1_05_lr35e5_r32a64_subtypes",
        "r1_08_official_lr2e4_r32a64",
    ]
    assert [r.recipe_id for r in recipes] == expected_ids

    r08 = recipes[-1]
    assert r08.lora.r == 32
    assert r08.lora.alpha == 64
    assert r08.lora.dropout == pytest.approx(0.0)
    assert r08.lora.target_modules == "all_linear"
    assert r08.optimization.lr == pytest.approx(2e-4)
    assert r08.optimization.warmup_ratio == pytest.approx(0.05)
    assert r08.optimization.lr_scheduler_type == "cosine"
    assert r08.optimization.weight_decay == pytest.approx(0.01)
    assert r08.optimization.seed == 42
    assert r08.data.max_seq_len == 6144
    assert r08.data.multiturn_weight == pytest.approx(1.0)
    assert r08.data.subtype_weights == {}

    ar_sh = RUN_AR_SH.read_text(encoding="utf-8")
    assert ",".join(expected_ids) in ar_sh
