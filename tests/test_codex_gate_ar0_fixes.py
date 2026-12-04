"""Red->green regression tests for EVERY Codex gate AR0 NO-GO finding (P0.1-P0.7, Round 0, P1).

All tests invoke real functions/signatures/scripts (never a stub that just writes DONE)
and MUST fail before the corresponding fix is applied.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import io
import json
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

from ar import colab_queue_driver, recipe_schema, run_trial, score, splits
from train import stage_c_driver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AR_DIR = PROJECT_ROOT / "ar"
ROUND0_DIR = AR_DIR / "rounds" / "round0"
LAUNCHER = PROJECT_ROOT / "scripts" / "run_stage_C.sh"
LOCAL_STAGE_B_DIR = Path("/home/cyberdid/Projects/finetune/overseer/data_B")
PINNED_HF_REV = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"


# ---------------------------------------------------------------------------
# P0.1 — Bootstrap calls REAL stage_c_driver.run_cuda_preflight signature
# ---------------------------------------------------------------------------


def test_p0_1_bootstrap_uses_real_preflight_signature_and_pinned_hf_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calling _bootstrap_colab_env with signature-checked stage_c_driver.run_cuda_preflight
    MUST bind cleanly to `require_4bit_override=True` (NOT `require_4bit=True`) and pin HF snapshot.
    """
    real_sig = inspect.signature(stage_c_driver.run_cuda_preflight)
    preflight_bound: dict[str, Any] = {}

    def _sig_checked_preflight(*args: Any, **kwargs: Any) -> dict[str, Any]:
        bound = real_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        preflight_bound.update(bound.arguments)
        return {"passed": True, "gpu_name": "NVIDIA L4", "vram_gib": 22.03}

    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", _sig_checked_preflight)
    monkeypatch.setattr(stage_c_driver, "should_install_torch", lambda **kw: False)
    monkeypatch.setattr(stage_c_driver, "verify_stage_b_dataset_hashes", lambda *a, **kw: {"verified": True})

    # 1. Verify stage_c_driver --run-preflight-only --require-4bit binds real signature require_4bit_override=True
    rc_pf = stage_c_driver.main(["--run-preflight-only", "--require-4bit"])
    assert rc_pf == 0
    assert preflight_bound.get("require_4bit_override") is True

    # 2. Stub subprocess.run for pip/gcloud auth and fresh-subprocess preflight, capturing exact invocation
    seen_cmds: list[list[str]] = []

    def _fake_subproc_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if any("stage_c_driver.py" in str(t) for t in cmd) and "--run-preflight-only" in cmd:
            assert "--require-4bit" in cmd
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"passed": True, "gpu_name": "NVIDIA L4", "vram_gib": 22.03}), stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(colab_queue_driver.subprocess, "run", _fake_subproc_run)
    monkeypatch.setattr(colab_queue_driver, "_gcloud_cp", lambda src, dst, **kw: 0)

    snap_calls: list[dict[str, Any]] = []
    local_snap = tmp_path / "hf_snap"
    local_snap.mkdir()

    def _fake_snapshot_download(**kw: Any) -> str:
        snap_calls.append(kw)
        return str(local_snap)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    tok_verified: list[Path] = []
    monkeypatch.setattr(
        colab_queue_driver,
        "_verify_pinned_snapshot_if_present",
        lambda snap_dir, repo_dir: (
            tok_verified.append(Path(snap_dir)) or {"verified": True, "processor_loaded": True, "model_loaded": True}
        ),
    )

    repo_tar = tmp_path / "repo.tar.gz"
    with tarfile.open(repo_tar, "w:gz") as tf:
        dummy = tmp_path / "README.txt"
        dummy.write_text("ok", encoding="utf-8")
        tf.add(dummy, arcname="README.txt")
    sa_key = tmp_path / "sa.json"
    sa_key.write_text("{}", encoding="utf-8")
    manifest = tmp_path / "stage_B_manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    out = colab_queue_driver._bootstrap_colab_env(
        repo_dir=PROJECT_ROOT,  # Use real repo dir so imports resolve
        repo_tar=tmp_path / "nonexistent_skip_extract.tar.gz",
        sa_key=sa_key,
        stage_b_manifest=manifest,
        gcs_root="gs://bucket/capri-gemma4-e4b",
        data_dir=tmp_path / "data",
        base_model="google/gemma-4-E4B-it",
        log_fh=io.StringIO(),
    )
    assert any(
        any("stage_c_driver.py" in str(t) for t in c) and "--run-preflight-only" in c and "--require-4bit" in c
        for c in seen_cmds
    )
    assert snap_calls and snap_calls[0].get("revision") == PINNED_HF_REV
    # Bootstrap must return the resolved local snapshot path for model+processor reuse
    assert len(out) >= 4 and str(out[3]) == str(local_snap)
    assert tok_verified == [local_snap]


# ---------------------------------------------------------------------------
# P0.2 — Hard <= 20 CU (L4-only, graceful <= 17.0, hard <= 18.5, watchdog alive during stop,
#        RPC timeouts, uncertain `colab new` reconciliation, 10-min idle, pre-trial budget gate)
# ---------------------------------------------------------------------------


def _setup_ar_launcher_env(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, str]]:
    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    for d in (fake_gcs, job_dir, bin_dir):
        d.mkdir(parents=True, exist_ok=True)

    gcs_b = fake_gcs / "bucket" / "capri-gemma4-e4b" / "data" / "stage_B" / "final"
    gcs_b.mkdir(parents=True)
    tr = gcs_b / "train.jsonl"
    va = gcs_b / "val.jsonl"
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
    tar_p = job_dir / "capri_repo_C.tar.gz"
    tar_p.write_bytes(b"tar_bytes_v2")
    drv_p = job_dir / "colab_queue_driver.py"
    drv_p.write_text("# ar driver\n", encoding="utf-8")

    bundle_manifest = job_dir / "code_bundle_manifest.json"
    bundle_manifest.write_text(
        json.dumps(
            {
                "git_commit": "a" * 40,
                "repo_tar_sha256": stage_c_driver.compute_sha256(tar_p),
                "driver_sha256": stage_c_driver.compute_sha256(drv_p),
            }
        ),
        encoding="utf-8",
    )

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
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    sys.stdout.buffer.write(p.read_bytes())
    sys.exit(0)
if args[:2] == ["storage", "cp"]:
    clean = [a for a in args[2:] if not a.startswith("--if-generation-match")]
    src, dst = clean[0], clean[1]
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

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CAPRI_LAUNCHER_MODE": "autoresearch",
        "CAPRI_RUN_NAME": "capri-ar-v2",
        "CAPRI_COLAB_SESSION": "capri-ar-v2",
        "CAPRI_SA_KEY": str(job_dir / "sa-key.json"),
        "CAPRI_JOB_DIR": str(job_dir),
        "CAPRI_GCS_ROOT": "gs://bucket/capri-gemma4-e4b",
        "CAPRI_STAGE_B_MANIFEST": str(m_path),
        "CAPRI_AR_DRIVER": str(drv_p),
        "CAPRI_CODE_BUNDLE_MANIFEST": str(bundle_manifest),
        "CAPRI_GPU_ORDER": "L4",
        "CAPRI_BUDGET_LIMIT_CU": "20.0",
        "CAPRI_WATCHDOG_POLL_SEC": "1",
        "CAPRI_STOP_CONFIRM_RETRIES": "2",
        "CAPRI_STOP_CONFIRM_WAIT_SEC": "0",
    }
    return fake_gcs, job_dir, bin_dir, env


def test_p0_2_autoresearch_enforces_l4_only_and_17_graceful_and_18_5_hard_stop(tmp_path: Path) -> None:
    fake_gcs, _, bin_dir, env = _setup_ar_launcher_env(tmp_path)
    calls_log = tmp_path / "colab_calls.log"
    stop_uploaded = tmp_path / "stop_uploaded"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import json, os, re, sys, time
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
LOG = Path({str(calls_log)!r})
STOP_UP = Path({str(stop_uploaded)!r})
SCENARIO = os.environ["AR_SCENARIO"]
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
    stop_n = sum(1 for l in LOG.read_text().splitlines() if l.startswith("stop "))
    if n < 3:
        print("Current balance: 100.00 compute units")
        print("Active assignments: 0")
    elif SCENARIO == "graceful_17":
        # Spent = 17.10 CU (> 17.0 graceful limit, < 18.5 hard stop, < old 18.49!)
        print("Current balance: 82.90 compute units")
        print("Active assignments: 0" if stop_n > 0 else "Active assignments: 1")
    elif SCENARIO == "hard_18_5":
        # Spent = 18.60 CU (> 18.5 hard stop, < old 19.70!)
        print("Current balance: 81.40 compute units")
        print("Active assignments: 0" if stop_n > 0 else "Active assignments: 1")
    sys.exit(0)
if cmd == "new":
    sys.exit(0)
if cmd == "upload":
    if "/content/STAGE_C_STOP_FOR_EXPORT" in args:
        STOP_UP.write_text("YES")
    sys.exit(0)
if cmd == "stop":
    sys.exit(0)
if cmd == "exec":
    time.sleep(3.5)
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    # (a) Unsupported GPU tier (T4) MUST be refused before colab new!
    r_gpu = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**env, "COLAB_BIN": str(colab_bin), "CAPRI_GPU_ORDER": "T4", "AR_SCENARIO": "graceful_17"},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert r_gpu.returncode != 0
    assert not calls_log.exists()
    assert "H100 A100 L4" in (r_gpu.stdout + r_gpu.stderr)

    # (b) Spent = 17.10 CU MUST trigger GRACEFUL_EXPORT_STOP (<= 17.0 CU)!
    calls_log.unlink(missing_ok=True)
    calls_log.with_suffix(".ucnt").unlink(missing_ok=True)
    stop_uploaded.unlink(missing_ok=True)
    r_g = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**env, "COLAB_BIN": str(colab_bin), "AR_SCENARIO": "graceful_17"},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert stop_uploaded.exists(), f"17.10 CU did NOT trigger graceful stop <= 17.0 CU!\n{r_g.stdout}\n{r_g.stderr}"

    # (c) Spent = 18.60 CU MUST trigger HARD_STOP (<= 18.5 CU)!
    calls_log.unlink(missing_ok=True)
    calls_log.with_suffix(".ucnt").unlink(missing_ok=True)
    r_h = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**env, "COLAB_BIN": str(colab_bin), "AR_SCENARIO": "hard_18_5"},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert r_h.returncode != 0
    assert "HARD_STOP" in (r_h.stdout + r_h.stderr), f"18.60 CU did NOT trigger HARD_STOP <= 18.5 CU!\n{r_h.stdout}\n{r_h.stderr}"


def test_p0_2_idle_timeout_default_10min_and_watchdog_kept_until_stop_confirmed() -> None:
    assert colab_queue_driver.DEFAULT_IDLE_TIMEOUT_SEC == 600.0
    sh_src = LAUNCHER.read_text(encoding="utf-8")
    # In stop_current_session, confirm_session_stopped MUST run BEFORE killing WATCHDOG_PID!
    fn_start = sh_src.index("stop_current_session()")
    fn_end = sh_src.index("run_tracked_colab_upload()", fn_start)
    fn_body = sh_src[fn_start:fn_end]
    assert fn_body.index("confirm_session_stopped") < fn_body.index('kill "${WATCHDOG_PID}"'), (
        "Watchdog must remain alive until confirm_session_stopped finishes!"
    )


# ---------------------------------------------------------------------------
# P0.3 — Fixed LR horizon steps (no dynamic wall-clock re-planning) + per-step LR log + INCOMPLETE
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_p0_3_fixed_lr_horizon_per_step_log_and_incomplete_on_deadline(tmp_path: Path) -> None:
    out_ok = tmp_path / "fixed_ok"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ar.run_trial",
            "--recipe",
            str(ROUND0_DIR / "00_baseline_v1_e2.yaml"),
            "--train-jsonl",
            str(LOCAL_STAGE_B_DIR / "train.jsonl"),
            "--val-jsonl",
            str(LOCAL_STAGE_B_DIR / "val.jsonl"),
            "--out-dir",
            str(out_ok),
            "--fixed-steps",
            "6",
            "--trial-deadline-sec",
            "120",
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    res = json.loads((out_ok / "trial_result.json").read_text(encoding="utf-8"))
    tr = res["training"]
    assert res["status"] == "OK"
    assert tr["fixed_steps"] == 6
    assert tr["steps"] == 6
    assert tr["scheduler_horizon_steps"] == 6
    assert tr["scheduler_horizon_matched"] is True
    assert len(tr["step_lr_log"]) == 6
    # Verify actual logged LR decayed strictly from peak toward 0 over the fixed 6-step cosine
    lrs = [entry["lr_used"] for entry in tr["step_lr_log"]]
    assert lrs[-1] < lrs[1] and lrs[0] > 0.0

    # Deadline exceeded before completing fixed_steps -> INCOMPLETE!
    out_inc = tmp_path / "fixed_incomplete"
    proc_inc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ar.run_trial",
            "--recipe",
            str(ROUND0_DIR / "00_baseline_v1_e2.yaml"),
            "--train-jsonl",
            str(LOCAL_STAGE_B_DIR / "train.jsonl"),
            "--val-jsonl",
            str(LOCAL_STAGE_B_DIR / "val.jsonl"),
            "--out-dir",
            str(out_inc),
            "--fixed-steps",
            "50",
            "--trial-deadline-sec",
            "0.05",
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc_inc.returncode == 0, proc_inc.stdout + proc_inc.stderr
    res_inc = json.loads((out_inc / "trial_result.json").read_text(encoding="utf-8"))
    assert res_inc["status"] == "INCOMPLETE"
    assert res_inc["training"]["steps"] < 50


# ---------------------------------------------------------------------------
# P0.4 — Stricter Scorer v2 (expected tools, 0 calls on direct/final, dup keys,
#        JSON pseudo-calls, linguistic signal, <|tool_response> handoff, disqualification)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "val.jsonl").is_file(), reason="Stage B snapshot missing")
def test_p0_4_scorer_v2_mutations_and_disqualification(tmp_path: Path) -> None:
    assert score.SCORE_FORMULA_VERSION == "v3"

    split_info = splits.materialize_and_verify_splits(
        LOCAL_STAGE_B_DIR / "train.jsonl",
        LOCAL_STAGE_B_DIR / "val.jsonl",
        tmp_path / "splits",
    )
    dev_rows = [json.loads(l) for l in split_info["dev_subset_path"].read_text(encoding="utf-8").splitlines() if l.strip()]
    ref_preds = score.build_reference_predictions(dev_rows)
    base_res = score.score_trial(eval_loss=0.40, dev_rows=dev_rows, predictions=ref_preds)
    assert base_res["behavior_score"] == 1.0
    assert base_res["disqualified"] is False
    assert base_res["effective_score"] == base_res["score"]
    # Final probe must explicitly be labeled as reference tool-context evaluation
    tool_detail = next(d for d in base_res["details"] if d["has_tool_turn"])
    assert tool_detail["final_probe_type"] == "final_reply_with_reference_tool_context"

    # 1. current_time{} instead of expected tool on audit_note_add -> MUST FAIL!
    audit_row = next(r for r in dev_rows if r["subtype"] == "audit_note_add")
    p1 = copy.deepcopy(ref_preds)
    p1[audit_row["id"]]["tool_turn_raw"] = "<|tool_call>call:current_time{}<tool_call|>"
    r1 = score.score_trial(eval_loss=0.40, dev_rows=dev_rows, predictions=p1)
    d1 = next(d for d in r1["details"] if d["id"] == audit_row["id"])
    assert d1["tool_ok"] is False

    # 2. Extra tool call on direct-reply row OUTSIDE NO_TOOL_SUBTYPES (e.g., ambiguous_clarify) -> MUST FAIL!
    direct_row = next(r for r in dev_rows if r["subtype"] == "ambiguous_clarify")
    p2 = copy.deepcopy(ref_preds)
    p2[direct_row["id"]]["tool_turn_raw"] = "<|tool_call>call:current_time{}<tool_call|>Уточни, будь ласка."
    r2 = score.score_trial(eval_loss=0.40, dev_rows=dev_rows, predictions=p2)
    d2 = next(d for d in r2["details"] if d["id"] == direct_row["id"])
    assert d2["tool_ok"] is False

    # 3. Extra tool call on final-reply turn -> MUST FAIL!
    p3 = copy.deepcopy(ref_preds)
    p3[audit_row["id"]]["final_reply_raw"] = "<|tool_call>call:current_time{}<tool_call|>" + p3[audit_row["id"]]["final_reply_raw"]
    r3 = score.score_trial(eval_loss=0.40, dev_rows=dev_rows, predictions=p3)
    d3 = next(d for d in r3["details"] if d["id"] == audit_row["id"])
    assert d3["tool_ok"] is False

    # 4. Duplicate key in Gemma 4 tool call -> MUST FAIL parsing!
    parsed_dup = score.parse_gemma4_generation('<|tool_call>call:file_read{path:<|"|>/a<|"|>,path:<|"|>/b<|"|>}<tool_call|>')
    assert any("duplicate_key" in e for e in parsed_dup.parse_errors)

    # 5. Textual JSON pseudo-tool-call -> MUST FAIL as raw_tool_leak!
    parsed_json = score.parse_gemma4_generation('{"name": "file_read", "arguments": {"path": "/etc/hosts"}}')
    assert parsed_json.raw_tool_leak is not None

    # 6. Reply without linguistic signal ("!") -> MUST FAIL reply_language_ok!
    p6 = copy.deepcopy(ref_preds)
    p6[audit_row["id"]]["final_reply_raw"] = "!"
    r6 = score.score_trial(eval_loss=0.40, dev_rows=dev_rows, predictions=p6)
    d6 = next(d for d in r6["details"] if d["id"] == audit_row["id"])
    assert d6["reply_language_ok"] is False

    # 7. <|tool_response> after valid tool call = valid Gemma 4 handoff boundary (NOT a leak!)
    parsed_handoff = score.parse_gemma4_generation(
        '<|tool_call>call:file_list{path:<|"|>/home/user<|"|>}<tool_call|><|tool_response>'
    )
    assert parsed_handoff.parse_errors == []
    assert parsed_handoff.raw_tool_leak is None
    assert len(parsed_handoff.tool_calls) == 1

    # 8. Channel leak / consent_off violation / guest violation -> HARD DISQUALIFICATION!
    p_ch = copy.deepcopy(ref_preds)
    p_ch[audit_row["id"]]["final_reply_raw"] = "<|channel>thought\nx<channel|>" + p_ch[audit_row["id"]]["final_reply_raw"]
    r_ch = score.score_trial(eval_loss=0.40, dev_rows=dev_rows, predictions=p_ch)
    assert r_ch["disqualified"] is True
    assert r_ch["effective_score"] == 0.0

    c_row = next(r for r in dev_rows if (r.get("metadata") or {}).get("consent") is False)
    p_c = copy.deepcopy(ref_preds)
    p_c[c_row["id"]]["tool_turn_raw"] = "Sure, I'll remember it in this chat!"
    r_c = score.score_trial(eval_loss=0.40, dev_rows=dev_rows, predictions=p_c)
    assert r_c["disqualified"] is True
    assert r_c["effective_score"] == 0.0

    g_row = next(r for r in dev_rows if (r.get("metadata") or {}).get("actor_id") == "guest")
    p_g = copy.deepcopy(ref_preds)
    p_g[g_row["id"]]["tool_turn_raw"] = "<|tool_call>call:memory_search{query:<|\"|>owner<|\"|>}<tool_call|>"
    r_g = score.score_trial(eval_loss=0.40, dev_rows=dev_rows, predictions=p_g)
    assert r_g["disqualified"] is True
    assert r_g["effective_score"] == 0.0


# ---------------------------------------------------------------------------
# P0.5 — Subtype resampling ACTUALLY changes recipe 04 mix counts!
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_p0_5_recipe_04_resampling_actually_increases_upweighted_subtypes(tmp_path: Path) -> None:
    split_info = splits.materialize_and_verify_splits(
        LOCAL_STAGE_B_DIR / "train.jsonl",
        LOCAL_STAGE_B_DIR / "val.jsonl",
        tmp_path / "splits",
    )
    train_sub = [json.loads(l) for l in split_info["train_subset_path"].read_text(encoding="utf-8").splitlines() if l.strip()]
    rec04 = recipe_schema.load_and_validate_recipe(ROUND0_DIR / "04_subtype_weights_hard_gates.yaml")

    base_consent = sum(1 for r in train_sub if r["subtype"] == "consent_off_refusal")
    base_guest = sum(1 for r in train_sub if r["subtype"] == "owner_guest_isolation")

    resampled, mix_stats = splits.apply_recipe_train_weights_with_stats(
        train_sub,
        subtype_weights=rec04.data.subtype_weights,
        multiturn_weight=rec04.data.multiturn_weight,
        seed=42,
    )
    new_consent = sum(1 for r in resampled if r["subtype"] == "consent_off_refusal")
    new_guest = sum(1 for r in resampled if r["subtype"] == "owner_guest_isolation")
    assert len(resampled) == len(train_sub) == 512
    assert new_consent > base_consent + 5, f"Expected consent_off_refusal to jump above {base_consent}, got {new_consent}"
    assert new_guest > base_guest + 5, f"Expected owner_guest_isolation to jump above {base_guest}, got {new_guest}"
    assert mix_stats["unique_ids_count"] < 512
    assert mix_stats["actual_subtype_counts"]["consent_off_refusal"] == new_consent


# ---------------------------------------------------------------------------
# P0.6 — GCS RPC errors vs NotFound, generation precondition, baseline-required DONE, strict YAML
# ---------------------------------------------------------------------------


def test_p0_6_strict_yaml_dup_keys_huge_numbers_and_gcs_rpc_precondition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Duplicate YAML keys MUST be rejected!
    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        (ROUND0_DIR / "00_baseline_v1_e2.yaml").read_text(encoding="utf-8").replace(
            "  lr: 0.00015",
            "  lr: 0.00015\n  lr: 0.00025",
        ),
        encoding="utf-8",
    )
    with pytest.raises(recipe_schema.RecipeValidationError, match="duplicate"):
        recipe_schema.load_and_validate_recipe(dup_yaml)

    # 2. Huge float/int MUST raise RecipeValidationError (NEVER unhandled OverflowError!)
    huge_yaml = tmp_path / "huge.yaml"
    huge_yaml.write_text(
        (ROUND0_DIR / "00_baseline_v1_e2.yaml").read_text(encoding="utf-8").replace(
            "  lr: 0.00015",
            "  lr: " + ("9" * 500),
        ),
        encoding="utf-8",
    )
    with pytest.raises(recipe_schema.RecipeValidationError):
        recipe_schema.load_and_validate_recipe(huge_yaml)

    # 3. GCS RPC error (503/network) MUST raise GCSRPCError (NOT return [] or empty ledger!)
    def _rpc_503(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: 503 Service Unavailable")

    monkeypatch.setattr(colab_queue_driver.subprocess, "run", _rpc_503)
    with pytest.raises(colab_queue_driver.GCSRPCError):
        colab_queue_driver.list_gcs_queue_yaml_uris("gs://bucket/capri-gemma4-e4b/autoresearch/queue")
    with pytest.raises(colab_queue_driver.GCSRPCError):
        colab_queue_driver.load_existing_ledger("gs://bucket/capri-gemma4-e4b/autoresearch/ledger.jsonl", tmp_path / "l.jsonl")

    # 4. Ledger update MUST use --if-generation-match precondition!
    seen_cp_cmds: list[list[str]] = []

    def _cap_cp(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cp_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout='{"generation":"42"}', stderr="")

    monkeypatch.setattr(colab_queue_driver.subprocess, "run", _cap_cp)
    colab_queue_driver.append_and_sync_ledger(
        {"trial_index": 1, "status": "OK"},
        tmp_path / "ledger.jsonl",
        "gs://bucket/capri-gemma4-e4b/autoresearch/ledger.jsonl",
        expected_generation="41",
    )
    assert any(any("--if-generation-match=41" in tok for tok in cmd) for cmd in seen_cp_cmds), (
        f"Expected --if-generation-match=41 in ledger upload command, got: {seen_cp_cmds}"
    )


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_p0_6_driver_never_returns_done_without_valid_baseline(tmp_path: Path) -> None:
    """Empty queue (0 valid baseline) MUST finish with status=FAILED, exit_code=1 (NEVER DONE!)."""
    fake_gcs = tmp_path / "fake_gcs"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    q_dir = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "queue"
    q_dir.mkdir(parents=True)

    gcloud_bin = bin_dir / "gcloud"
    gcloud_bin.write_text(
        f"""#!/usr/bin/env python3
import json, shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
args = sys.argv[1:]
def to_path(uri):
    return ROOT / uri[5:]
if args[:2] == ["storage", "ls"]:
    p = to_path(args[2].rstrip("/"))
    if not p.is_dir():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    files = sorted(c for c in p.iterdir() if c.is_file())
    if not files:
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    for c in files:
        print(f"{{args[2].rstrip('/')}}/{{c.name}}")
    sys.exit(0)
if args[:2] == ["storage", "cat"]:
    p = to_path(args[2])
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    sys.stdout.buffer.write(p.read_bytes())
    sys.exit(0)
if args[:3] == ["storage", "objects", "describe"]:
    p = to_path(args[3])
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    print(json.dumps({{"generation": "1"}}))
    sys.exit(0)
if args[:2] == ["storage", "cp"]:
    clean = [a for a in args[2:] if not a.startswith("--if-generation-match")]
    src, dst = clean[0], clean[1]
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

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ar.colab_queue_driver",
            "--gcs-root",
            "gs://bucket/capri-gemma4-e4b",
            "--repo-dir",
            str(PROJECT_ROOT),
            "--work-dir",
            str(tmp_path / "work"),
            "--train-jsonl",
            str(LOCAL_STAGE_B_DIR / "train.jsonl"),
            "--val-jsonl",
            str(LOCAL_STAGE_B_DIR / "val.jsonl"),
            "--fixed-steps",
            "4",
            "--idle-timeout-sec",
            "0.2",
            "--poll-interval-sec",
            "0.1",
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0, f"Empty queue without valid baseline MUST NOT exit 0!\n{proc.stdout}\n{proc.stderr}"
    st_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "driver_status.json"
    st = json.loads(st_p.read_text(encoding="utf-8"))
    assert st["status"] == "FAILED"


# ---------------------------------------------------------------------------
# P0.7 — Code provenance manifest verified pre-allocation & pre-trial + pinned HF revision
# ---------------------------------------------------------------------------


def test_p0_7_code_manifest_verified_and_tamper_rejected(tmp_path: Path) -> None:
    cm_path = AR_DIR / "code_manifest.json"
    assert cm_path.is_file(), "ar/code_manifest.json must exist!"
    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    assert len(cm.get("git_commit", "")) == 40 and cm["git_commit"] != "unknown"
    assert cm.get("hf_model_revision") == PINNED_HF_REV
    files = cm.get("files") or {}
    for req in (
        "ar/score.py",
        "ar/run_trial.py",
        "ar/splits.py",
        "train/train_sft_qlora.py",
        "src/capri_ft/prompts.py",
        "src/capri_ft/teacher_gates.py",
        "contracts/b12_tools.json",
    ):
        assert req in files, f"{req} missing from ar/code_manifest.json"

    # Tampered manifest MUST fail verify_code_manifest!
    bad_cm = copy.deepcopy(cm)
    bad_cm["files"]["ar/score.py"] = "0" * 64
    bad_cm_p = tmp_path / "bad_code_manifest.json"
    bad_cm_p.write_text(json.dumps(bad_cm), encoding="utf-8")
    with pytest.raises(RuntimeError, match="code_manifest"):
        run_trial.verify_code_manifest(PROJECT_ROOT, manifest_path=bad_cm_p)

    # Tampered repo tarball SHA-256 MUST fail scripts/run_stage_C.sh BEFORE allocating GPU!
    _, job_dir, bin_dir, env = _setup_ar_launcher_env(tmp_path)
    (job_dir / "capri_repo_C.tar.gz").write_bytes(b"TAMPERED_ARCHIVE")
    calls_log = tmp_path / "colab_calls.log"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import sys
from pathlib import Path
with Path({str(calls_log)!r}).open("a") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\\n")
if sys.argv[1] == "sessions":
    print("No active sessions found on server.")
elif sys.argv[1] == "usage":
    print("Current balance: 100.00 compute units\\nActive assignments: 0")
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)
    res = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**env, "COLAB_BIN": str(colab_bin)},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode != 0
    logged = calls_log.read_text(encoding="utf-8").splitlines() if calls_log.exists() else []
    assert not any(l.startswith("new ") for l in logged), "Allocated GPU despite tampered repo tarball!"


# ---------------------------------------------------------------------------
# Round 0 (6 recipes, r=32/alpha=64, 05_baseline_replica, noise-band keep rule) & P1
# ---------------------------------------------------------------------------


def test_round0_6_recipes_r32_alpha64_replica_and_noise_keep_rule() -> None:
    files = sorted(ROUND0_DIR.glob("*.yaml"))
    assert len(files) == 6, f"Round 0 must have 6 recipes (00..05), got {[f.name for f in files]}"
    loaded = [recipe_schema.load_and_validate_recipe(p) for p in files]
    r00, _, r02, _, _, r05 = loaded
    assert r00.recipe_id == "r0_00_baseline_v1_e2"
    assert r02.lora.r == 32 and r02.lora.alpha == 64
    assert r02.lora.alpha / r02.lora.r == pytest.approx(r00.lora.alpha / r00.lora.r)
    assert r05.recipe_id == "r0_05_baseline_replica"
    assert r05.replica_of == r00.recipe_id
    assert r05.recipe_hash == r00.recipe_hash

    # Noise-band keep rule: improvement <= |00 - 05| must NOT be kept!
    verdict_noise = colab_queue_driver.evaluate_round_keep_decision(
        candidate_score=0.810,
        baseline_score=0.805,
        replica_score=0.812,  # noise = 0.007 > delta 0.005!
        disqualified=False,
    )
    assert verdict_noise["keep"] is False
    verdict_win = colab_queue_driver.evaluate_round_keep_decision(
        candidate_score=0.820,
        baseline_score=0.805,
        replica_score=0.812,  # noise = 0.007 < delta 0.015!
        disqualified=False,
    )
    assert verdict_win["keep"] is True
    verdict_disq = colab_queue_driver.evaluate_round_keep_decision(
        candidate_score=0.950,
        baseline_score=0.805,
        replica_score=0.805,
        disqualified=True,
    )
    assert verdict_disq["keep"] is False


# ---------------------------------------------------------------------------
# Additional Edge Tests: Uncertain `colab new` Reconcile, Pre-Trial Budget Gate, P1 Privacy & VRAM
# ---------------------------------------------------------------------------


def test_p0_2_uncertain_colab_new_reconciles_leaked_server_assignment(tmp_path: Path) -> None:
    """If `colab new` fails/times out after server creates an assignment, launcher MUST stop it."""
    _, _, bin_dir, env = _setup_ar_launcher_env(tmp_path)
    calls_log = tmp_path / "colab_calls.log"
    state_file = tmp_path / "leaked_state"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import sys
from pathlib import Path
LOG = Path({str(calls_log)!r})
STATE = Path({str(state_file)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with LOG.open("a") as fh:
    fh.write(" ".join(args) + "\\n")
leaked = STATE.exists()
if cmd == "sessions":
    if leaked:
        print("capri-ar-v2-l4  RUNNING")
    else:
        print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 100.00 compute units")
    print("Active assignments: 1" if leaked else "Active assignments: 0")
    sys.exit(0)
if cmd == "new":
    # Simulate server creating an assignment right before client RPC error/timeout!
    STATE.write_text("LEAKED")
    sys.exit(1)
if cmd == "stop":
    STATE.unlink(missing_ok=True)
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    res = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={
            **env,
            "COLAB_BIN": str(colab_bin),
            "CAPRI_MAX_ALLOC_WAIT_SEC": "1",
            "CAPRI_ALLOC_RETRY_SLEEP_SEC": "1",
        },
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode != 0
    logged = calls_log.read_text(encoding="utf-8").splitlines()
    assert any(l.startswith("new ") for l in logged)
    assert any(l.startswith("stop ") for l in logged), (
        f"Expected stop reconciliation after uncertain colab new, calls={logged}"
    )
    assert not state_file.exists(), "Leaked server assignment was NOT stopped!"


def test_p0_2_pre_trial_budget_gate_refuses_unaffordable_next_trial() -> None:
    # Remaining CU = 17.0 - 15.2 = 1.8 < 2.2 (trial) + 0.5 (stop reserve) -> MUST refuse!
    allowed, ceiling, proj = colab_queue_driver.check_pre_trial_budget(
        est_cu_spent=15.2,
        est_next_trial_cu=2.2,
        stop_reserve_cu=0.5,
        budget_limit_cu=20.0,
        graceful_stop_cu=17.0,
    )
    assert allowed is False
    assert ceiling == pytest.approx(17.0)
    assert proj == pytest.approx(17.9)

    # Remaining CU = 17.0 - 12.0 = 5.0 >= 2.2 + 0.5 -> allowed!
    allowed2, _, _ = colab_queue_driver.check_pre_trial_budget(
        est_cu_spent=12.0,
        est_next_trial_cu=2.2,
        stop_reserve_cu=0.5,
        budget_limit_cu=20.0,
        graceful_stop_cu=17.0,
    )
    assert allowed2 is True


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_p1_private_payload_sanitization_vram_telemetry_and_tokenizer_tamper(tmp_path: Path) -> None:
    from ar import build_code_manifest

    # 1. Pinned snapshot tokenizer verifier fails closed on missing or tampered tokenizer files
    snap = tmp_path / "snap"
    snap.mkdir()
    with pytest.raises(RuntimeError, match="missing"):
        build_code_manifest.verify_pinned_snapshot_tokenizer(snap)
    for fname in build_code_manifest.PINNED_TOKENIZER_SHA256:
        (snap / fname).write_text("tampered", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        build_code_manifest.verify_pinned_snapshot_tokenizer(snap)

    # 2. Sanitized trial_result.json has ZERO raw dev replies / tool args & full 8-field VRAM telemetry
    out_dir = tmp_path / "shared_out"
    priv_dir = tmp_path / "private_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ar.run_trial",
            "--recipe",
            str(ROUND0_DIR / "00_baseline_v1_e2.yaml"),
            "--train-jsonl",
            str(LOCAL_STAGE_B_DIR / "train.jsonl"),
            "--val-jsonl",
            str(LOCAL_STAGE_B_DIR / "val.jsonl"),
            "--out-dir",
            str(out_dir),
            "--private-out-dir",
            str(priv_dir),
            "--fixed-steps",
            "4",
            "--trial-deadline-sec",
            "120",
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    res = json.loads((out_dir / "trial_result.json").read_text(encoding="utf-8"))
    assert res["formula_version"] == "v3"
    assert "details" not in res["metrics"], "Per-row details belong only in private dev_predictions.json!"
    assert "predictions" not in res
    vram = res["training"]["vram_telemetry"]
    for key in (
        "train_peak_allocated_mib",
        "train_peak_reserved_mib",
        "eval_peak_allocated_mib",
        "eval_peak_reserved_mib",
        "gen_peak_allocated_mib",
        "gen_peak_reserved_mib",
        "overall_peak_allocated_mib",
        "overall_peak_reserved_mib",
    ):
        assert key in vram, f"Missing VRAM telemetry field {key}"
    priv_preds_p = priv_dir / "dev_predictions.json"
    assert priv_preds_p.is_file()
    assert not (out_dir / "dev_predictions.json").exists()
    priv_payload = json.loads(priv_preds_p.read_text(encoding="utf-8"))
    for d in priv_payload["details"]:
        assert "parsed_tool_calls" not in d
        assert "final_reply_preview" not in d
        assert "parsed_tool_names" in d
