"""Red->green regression tests for the 4 narrow Codex Gate AR2 NO-GO items.

Every test exercises real launcher/driver logic and MUST FAIL on origin/autoresearch@a5f1d16
before the corresponding surgical fix is applied.
"""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from ar import colab_queue_driver
from train import stage_c_driver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AR_DIR = PROJECT_ROOT / "ar"
ROUND0_DIR = AR_DIR / "rounds" / "round0"
LAUNCHER = PROJECT_ROOT / "scripts" / "run_stage_C.sh"
LOCAL_STAGE_B_DIR = Path("/home/cyberdid/Projects/finetune/overseer/data_B")


def _make_fake_gcloud(bin_dir: Path, fake_gcs: Path) -> Path:
    gcloud_bin = bin_dir / "gcloud"
    gcloud_bin.write_text(
        f"""#!/usr/bin/env python3
import json, shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
GEN_FILE = ROOT / ".generations.json"
args = sys.argv[1:]
def to_path(uri):
    assert uri.startswith("gs://")
    return ROOT / uri[5:]
def load_gens():
    return json.loads(GEN_FILE.read_text()) if GEN_FILE.is_file() else {{}}
def save_gens(d):
    GEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    GEN_FILE.write_text(json.dumps(d))
if args[:2] == ["storage", "cat"]:
    p = to_path(args[2])
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    sys.stdout.buffer.write(p.read_bytes())
    sys.exit(0)
if args[:2] == ["storage", "ls"]:
    p = to_path(args[2].rstrip("/"))
    if not p.is_dir():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    files = [c for c in sorted(p.iterdir()) if c.is_file()]
    if not files:
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    for child in files:
        print(f"{{args[2].rstrip('/')}}/{{child.name}}")
    sys.exit(0)
if args[:3] == ["storage", "objects", "describe"]:
    uri = args[3]
    p = to_path(uri)
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    gens = load_gens()
    print(json.dumps({{"generation": str(gens.get(uri, 1))}}))
    sys.exit(0)
if args[:2] == ["storage", "cp"]:
    gen_match = None
    clean = []
    for tok in args[2:]:
        if tok.startswith("--if-generation-match="):
            gen_match = tok.split("=", 1)[1]
        else:
            clean.append(tok)
    src, dst = clean[0], clean[1]
    p_dst = to_path(dst) if dst.startswith("gs://") else Path(dst)
    p_src = to_path(src) if src.startswith("gs://") else Path(src)
    if dst.startswith("gs://") and gen_match is not None:
        gens = load_gens()
        cur = str(gens.get(dst, 1)) if p_dst.is_file() else "0"
        if cur != gen_match:
            print(f"ERROR: 412 PreconditionFailed: expected {{gen_match}}, got {{cur}}", file=sys.stderr)
            sys.exit(1)
    p_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_src, p_dst)
    if dst.startswith("gs://"):
        gens = load_gens()
        gens[dst] = int(gens.get(dst, 0)) + 1
        save_gens(gens)
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    gcloud_bin.chmod(gcloud_bin.stat().st_mode | stat.S_IXUSR)
    return gcloud_bin


def _setup_launcher_env(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, str]]:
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
    tar_p.write_bytes(b"tar_bytes_ar3")
    drv_p = job_dir / "colab_queue_driver.py"
    drv_p.write_text("# ar driver\n", encoding="utf-8")
    bundle_p = job_dir / "code_bundle_manifest.json"
    bundle_p.write_text(
        json.dumps(
            {
                "git_commit": "d" * 40,
                "repo_tar_sha256": stage_c_driver.compute_sha256(tar_p),
                "driver_sha256": stage_c_driver.compute_sha256(drv_p),
            }
        ),
        encoding="utf-8",
    )
    _make_fake_gcloud(bin_dir, fake_gcs)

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
        "CAPRI_CODE_BUNDLE_MANIFEST": str(bundle_p),
        "CAPRI_GPU_ORDER": "L4",
        "CAPRI_BUDGET_LIMIT_CU": "20.0",
        "CAPRI_GRACEFUL_STOP_CU": "17.0",
        "CAPRI_HARD_STOP_CU": "18.5",
        "CAPRI_WATCHDOG_POLL_SEC": "1",
        "CAPRI_ORPHAN_WATCHDOG_POLL_SEC": "1",
        "CAPRI_STOP_CONFIRM_RETRIES": "2",
        "CAPRI_STOP_CONFIRM_WAIT_SEC": "0",
        "CAPRI_MAX_ALLOC_WAIT_SEC": "10",
        "CAPRI_ALLOC_RETRY_SLEEP_SEC": "1",
    }
    return fake_gcs, job_dir, bin_dir, env


# ---------------------------------------------------------------------------
# Item 1 — TERM during `colab new` after named session created MUST reconcile & stop it!
# ---------------------------------------------------------------------------


def test_ar2_item1_sigterm_during_colab_new_reconciles_and_stops_created_session(tmp_path: Path) -> None:
    """Sending SIGTERM to run_stage_C.sh WHILE `colab new` is in progress (having already
    created a named session on server) MUST reconcile sessions, stop the named session with
    `Active assignments: 0` confirmation, write FAILED to GCS, and exit non-zero!
    """
    fake_gcs, _, bin_dir, env = _setup_launcher_env(tmp_path)
    calls_log = tmp_path / "colab_calls.log"
    session_active = tmp_path / "named_session_active"
    new_ready = tmp_path / "new_created_session"

    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import sys, time
from pathlib import Path
LOG = Path({str(calls_log)!r})
ACTIVE = Path({str(session_active)!r})
READY = Path({str(new_ready)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with LOG.open("a") as fh:
    fh.write(" ".join(args) + "\\n")
if cmd == "sessions":
    if ACTIVE.exists():
        print("[capri-ar-v2-l4] m-s-term123 | Hardware: L4 | Shape: Standard | Variant: GPU")
    else:
        print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 99.80 compute units")
    print("Active assignments: 1" if ACTIVE.exists() else "Active assignments: 0")
    sys.exit(0)
if cmd == "new":
    # Server already created & recorded named session, then `colab new` is still waiting
    ACTIVE.write_text("ACTIVE")
    READY.write_text("READY")
    time.sleep(30)
    sys.exit(0)
if cmd == "stop":
    ACTIVE.unlink(missing_ok=True)
    print("[colab] Session terminated.")
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    proc = subprocess.Popen(
        ["bash", str(LAUNCHER)],
        env={**env, "COLAB_BIN": str(colab_bin)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait until stub `colab new` has created the named session
        deadline = time.monotonic() + 10.0
        while not new_ready.exists():
            assert time.monotonic() < deadline, "Timed out waiting for stub `colab new` to start"
            assert proc.poll() is None, f"Launcher exited early: {proc.communicate()}"
            time.sleep(0.05)

        # Send SIGTERM to launcher while `colab new` is running!
        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert proc.returncode != 0
    logged = calls_log.read_text(encoding="utf-8").splitlines()
    assert any(l.startswith("stop ") and "capri-ar-v2-l4" in l for l in logged), (
        f"TERM during `colab new` did NOT stop created named session!\n"
        f"calls={logged}\nstdout={stdout}\nstderr={stderr}"
    )
    assert not session_active.exists(), "Named session remained ACTIVE after SIGTERM!"
    st_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "driver_status.json"
    assert st_p.is_file(), f"Missing FAILED status in GCS after SIGTERM!\nstdout={stdout}\nstderr={stderr}"
    assert json.loads(st_p.read_text(encoding="utf-8"))["status"] == "FAILED"


# ---------------------------------------------------------------------------
# Item 2 — Round = exact 6 expected recipe_ids (7th rejected, other replica_of=00 != 05)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_ar2_item2_unexpected_7th_recipe_rejected_and_other_replica_cannot_replace_05(
    tmp_path: Path,
) -> None:
    """1. A 7th recipe outside expected_recipe_ids MUST be rejected (never executed, logged as
       `rejected_unexpected_recipe`) and can NEVER become winner.
    2. Another recipe with `replica_of: r0_00_baseline_v1_e2` (not `r0_05_baseline_replica`)
       MUST NOT substitute for missing/incomplete `r0_05_baseline_replica`!
    """
    # Part A: _build_round_summary MUST ignore other replica_of=00 when 05 is INCOMPLETE,
    # AND MUST ignore any unexpected 7th recipe even if present in entries!
    summary = colab_queue_driver._build_round_summary(
        session_attempt_id="sess_strict",
        baseline_recipe_id="r0_00_baseline_v1_e2",
        baseline_replica_recipe_id="r0_05_baseline_replica",
        baseline_verified=True,
        baseline_score=0.800,
        baseline_attempt_id="a001",
        replica_score=None,
        replica_attempt_id=None,
        round_id="round0",
        expected_recipe_ids=(
            "r0_00_baseline_v1_e2",
            "r0_01_lr_25e5",
            "r0_05_baseline_replica",
        ),
        entries=[
            {
                "round_id": "round0",
                "recipe_id": "r0_00_baseline_v1_e2",
                "status": "OK",
                "disqualified": False,
                "score": 0.800,
            },
            {
                "round_id": "round0",
                "recipe_id": "r0_01_lr_25e5",
                "status": "OK",
                "disqualified": False,
                "score": 0.900,
            },
            {
                "round_id": "round0",
                "recipe_id": "r0_05_baseline_replica",
                "replica_of": "r0_00_baseline_v1_e2",
                "status": "INCOMPLETE",
                "disqualified": True,
                "score": None,
            },
            # Impostor replica with replica_of=00 -> MUST NOT substitute for 05!
            {
                "round_id": "round0",
                "recipe_id": "r0_99_impostor_replica",
                "replica_of": "r0_00_baseline_v1_e2",
                "status": "OK",
                "disqualified": False,
                "score": 0.801,
            },
            # Unexpected 7th recipe -> MUST NOT enter verdicts or become winner!
            {
                "round_id": "round0",
                "recipe_id": "r0_07_unexpected_sneak",
                "status": "OK",
                "disqualified": False,
                "score": 0.999,
            },
        ],
    )
    assert summary["replica_ok"] is False, f"Impostor replica_of=00 replaced incomplete 05! {summary}"
    assert summary["winner"] is None, f"Winner must be None when 05 is INCOMPLETE! {summary}"
    assert all(c["recipe_id"] != "r0_07_unexpected_sneak" for c in summary["candidate_verdicts"])

    # Part B: Real queue driver rejects 7th recipe in queue without executing ar.run_trial!
    fake_gcs = tmp_path / "fake_gcs"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    _make_fake_gcloud(bin_dir, fake_gcs)

    q_dir = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "queue"
    q_dir.mkdir(parents=True)
    (q_dir / "00_baseline_v1_e2.yaml").write_bytes((ROUND0_DIR / "00_baseline_v1_e2.yaml").read_bytes())
    (q_dir / "05_baseline_replica.yaml").write_bytes((ROUND0_DIR / "05_baseline_replica.yaml").read_bytes())
    extra = yaml.safe_load((ROUND0_DIR / "01_lr_25e5.yaml").read_text(encoding="utf-8"))
    extra["recipe_id"] = "r0_07_unexpected_extra"
    extra["optimization"]["lr"] = 0.0003
    (q_dir / "07_unexpected_extra.yaml").write_text(yaml.safe_dump(extra), encoding="utf-8")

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
            "--round-id",
            "round0",
            "--expected-recipe-ids",
            "r0_00_baseline_v1_e2,r0_05_baseline_replica",
            "--fixed-steps",
            "4",
            "--trial-deadline-sec",
            "120",
            "--est-trial-cu",
            "0.1",
            "--stop-reserve-cu",
            "0.1",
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
        timeout=90,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ar_gcs = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch"
    ledger = [
        json.loads(l)
        for l in (ar_gcs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    extra_entries = [e for e in ledger if e.get("recipe_id") == "r0_07_unexpected_extra"]
    assert len(extra_entries) == 1
    assert extra_entries[0]["decision"] == "rejected_unexpected_recipe", extra_entries[0]
    assert extra_entries[0]["status"] != "OK"
    rs = json.loads((ar_gcs / "latest_round_summary_round0.json").read_text(encoding="utf-8"))
    assert rs["winner"] != "r0_07_unexpected_extra"
    assert all(c["recipe_id"] != "r0_07_unexpected_extra" for c in rs["candidate_verdicts"])


# ---------------------------------------------------------------------------
# Item 3 — Single shared 3000s whole-trial budget across subprocess + ALL uploads (3040s -> INCOMPLETE)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_ar2_item3_shared_3000s_budget_across_all_uploads_marks_3040s_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a mocked monotonic clock: subprocess finishes at 2980s, then 4 sequential uploads take
    15s each (total 3040s > 3000s).
    - Remaining timeout MUST shrink on each upload (NOT reset to 20s on every upload!).
    - Final status in BOTH ledger.jsonl AND trial_result.json MUST be INCOMPLETE (NEVER OK at 3040s!).
    """
    fake_gcs = tmp_path / "fake_gcs"
    ar_gcs = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch"
    q_dir = ar_gcs / "queue"
    q_dir.mkdir(parents=True)
    (q_dir / "00_baseline_v1_e2.yaml").write_bytes((ROUND0_DIR / "00_baseline_v1_e2.yaml").read_bytes())

    clock = {"now": 1000.0}
    upload_timeouts_seen: list[tuple[str, float]] = []
    gcs_store: dict[str, bytes] = {
        "gs://bucket/capri-gemma4-e4b/autoresearch/queue/00_baseline_v1_e2.yaml": (
            ROUND0_DIR / "00_baseline_v1_e2.yaml"
        ).read_bytes()
    }

    def _fake_monotonic() -> float:
        return clock["now"]

    def _fake_list_queue(prefix: str) -> list[str]:
        return sorted(u for u in gcs_store if u.startswith(prefix.rstrip("/") + "/") and u.endswith(".yaml"))

    def _fake_get_gen(uri: str, **kw: Any) -> str:
        return "1" if uri in gcs_store else "0"

    def _fake_load_ledger(uri: str, local_p: Path) -> list[dict[str, Any]]:
        if uri not in gcs_store:
            return []
        raw = gcs_store[uri].decode("utf-8")
        local_p.parent.mkdir(parents=True, exist_ok=True)
        local_p.write_text(raw, encoding="utf-8")
        return [json.loads(l) for l in raw.splitlines() if l.strip()]

    def _fake_gcloud_cp(src: str, dst: str, *, if_generation_match: str | None = None, timeout: float = 60.0) -> int:
        if src.startswith("gs://"):
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            Path(dst).write_bytes(gcs_store[src])
            return 0
        # Simulate slow 15s per trial artifact upload!
        if "/results/" in dst or "/attempts/" in dst:
            upload_timeouts_seen.append((dst.rsplit("/", 1)[-1], float(timeout)))
            clock["now"] += 15.0
        gcs_store[dst] = Path(src).read_bytes()
        return 0

    def _fake_run_trial_subproc(
        cmd: list[str], *, cwd: Path, env: dict[str, str], trial_log_path: Path, timeout_sec: float
    ) -> tuple[int, bool]:
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        priv_dir = Path(cmd[cmd.index("--private-out-dir") + 1])
        # Subprocess finishes at 2980s (20s remaining before 3000s deadline!)
        clock["now"] += 2980.0
        trial_log_path.write_text("trial log\n", encoding="utf-8")
        (priv_dir / "dev_predictions.json").write_text('{"predictions": {}}\n', encoding="utf-8")
        (out_dir / "trial_result.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "status": "OK",
                    "incomplete_reason": None,
                    "formula_version": "v2",
                    "git_commit": "d" * 40,
                    "code_manifest": {"code_manifest_sha256": "e" * 64},
                    "metrics": {
                        "score": 0.85,
                        "effective_score": 0.85,
                        "disqualified": False,
                        "disqualification_reasons": [],
                        "eval_loss": 0.4,
                        "eval_loss_norm": 0.67,
                        "behavior_score": 1.0,
                        "tool_call_rate": 1.0,
                        "reply_language_rate": 1.0,
                        "consent_off_rate": 1.0,
                        "guest_isolation_rate": 1.0,
                        "channel_leak_rate": 0.0,
                    },
                    "training": {
                        "hf_model_revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
                        "steps": 16,
                        "fixed_steps": 16,
                        "scheduler_horizon_matched": True,
                        "sec_per_step": 114.0,
                        "peak_vram_mib": 14000.0,
                        "vram_telemetry": {},
                    },
                }
            ),
            encoding="utf-8",
        )
        return 0, False

    monkeypatch.setattr(colab_queue_driver.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(colab_queue_driver.time, "sleep", lambda s: clock.__setitem__("now", clock["now"] + float(s)))
    monkeypatch.setattr(colab_queue_driver, "list_gcs_queue_yaml_uris", _fake_list_queue)
    monkeypatch.setattr(colab_queue_driver, "get_gcs_object_generation", _fake_get_gen)
    monkeypatch.setattr(colab_queue_driver, "load_existing_ledger", _fake_load_ledger)
    monkeypatch.setattr(colab_queue_driver, "_gcloud_cp", _fake_gcloud_cp)
    monkeypatch.setattr(colab_queue_driver, "_run_trial_subprocess_with_deadline", _fake_run_trial_subproc)

    colab_queue_driver.run_queue_loop(
        gcs_root="gs://bucket/capri-gemma4-e4b",
        repo_dir=PROJECT_ROOT,
        train_jsonl=LOCAL_STAGE_B_DIR / "train.jsonl",
        val_jsonl=LOCAL_STAGE_B_DIR / "val.jsonl",
        work_dir=tmp_path / "work",
        splits_manifest=AR_DIR / "splits_manifest.json",
        status_gcs_uris=["gs://bucket/capri-gemma4-e4b/autoresearch/driver_status.json"],
        stop_file=tmp_path / "STOP",
        base_model="google/gemma-4-E4B-it",
        round_id="round0",
        expected_recipe_ids=("r0_00_baseline_v1_e2",),
        fixed_steps=16,
        trial_deadline_sec=3000.0,
        idle_timeout_sec=1.0,
        poll_interval_sec=0.5,
        budget_limit_cu=20.0,
        graceful_stop_cu=17.0,
        est_trial_cu=2.5,
        stop_reserve_cu=0.5,
        gpu_name="NVIDIA L4",
        dry_run=True,
        skip_code_manifest=True,
    )

    # 1. Ledger MUST mark the 3040s trial INCOMPLETE (NEVER OK!)
    ledger_raw = gcs_store["gs://bucket/capri-gemma4-e4b/autoresearch/ledger.jsonl"].decode("utf-8")
    entries = [json.loads(l) for l in ledger_raw.splitlines() if l.strip()]
    assert len(entries) == 1
    assert entries[0]["status"] == "INCOMPLETE", (
        f"Trial finished at >3000s (total 3040s) was erroneously marked {entries[0]['status']!r}!"
    )
    # 2. The uploaded trial_result.json referenced by ledger MUST ALSO have status == INCOMPLETE!
    res_uri = entries[0]["result_gcs_uri"]
    res_obj = json.loads(gcs_store[res_uri].decode("utf-8"))
    assert res_obj["status"] == "INCOMPLETE", (
        f"Contradiction! {res_uri} has status={res_obj['status']!r} while ledger has INCOMPLETE!"
    )
    # 3. Consecutive OK-phase uploads MUST have strictly decreasing timeout budget (not constant!)
    ok_phase_timeouts = [t for _, t in upload_timeouts_seen[:2]]
    assert len(ok_phase_timeouts) >= 2 and ok_phase_timeouts[1] < ok_phase_timeouts[0], (
        f"Expected shrinking shared timeout across sequential uploads, got {upload_timeouts_seen}"
    )


# ---------------------------------------------------------------------------
# Item 4 — Budget clock starts from SUCCESSFUL L4 allocation (NOT 55-min wait before `new` succeeds!)
# ---------------------------------------------------------------------------


def test_ar2_item4_budget_clock_starts_at_successful_l4_allocation_not_retry_wait(
    tmp_path: Path,
) -> None:
    """55 min waiting for L4 availability + 5 trials × 45 min + 5 min bootstrap:
    - Launcher MUST pass `--alloc-epoch-sec` >= time of SUCCESSFUL `colab new` (NOT first failed attempt!).
    - Pre-trial check before 05_baseline_replica sees ~11.5 CU spent (NOT 14.25 CU), so
      11.5 + 2.5 + 0.5 = 14.5 <= 17.0 -> 05 MUST NOT be rejected!
    """
    _, job_dir, bin_dir, env = _setup_launcher_env(tmp_path)
    captured_entry = tmp_path / "captured_entry.py"
    attempt_file = tmp_path / "attempt_count"
    t_success_file = tmp_path / "t_success_epoch"

    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import sys, time
from pathlib import Path
CAP = Path({str(captured_entry)!r})
ATT = Path({str(attempt_file)!r})
TSUC = Path({str(t_success_file)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 100.00 compute units")
    print("Active assignments: 0")
    sys.exit(0)
if cmd == "new":
    n = int(ATT.read_text()) if ATT.exists() else 0
    ATT.write_text(str(n + 1))
    if n == 0:
        # Simulate L4 unavailable on first attempt, waiting 3s before retry succeeds
        time.sleep(2.5)
        sys.exit(1)
    TSUC.write_text(str(int(time.time())))
    sys.exit(0)
if cmd in ("upload", "stop"):
    sys.exit(0)
if cmd == "exec":
    f_idx = args.index("--file") + 1
    CAP.write_text(Path(args[f_idx]).read_text(encoding="utf-8"), encoding="utf-8")
    print("STAGE_C_STATUS=FAILED STAGE_C_EXIT_CODE=1")
    sys.exit(1)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    t_before_launcher = int(time.time())
    subprocess.run(
        ["bash", str(LAUNCHER)],
        env={
            **env,
            "COLAB_BIN": str(colab_bin),
            "CAPRI_ALLOC_RETRY_SLEEP_SEC": "1",
        },
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert captured_entry.is_file()
    assert t_success_file.is_file()
    entry_txt = captured_entry.read_text(encoding="utf-8")
    t_success = int(t_success_file.read_text(encoding="utf-8").strip())

    import re

    m = re.search(r'"--alloc-epoch-sec",\s*"(\d+)"', entry_txt)
    assert m is not None, f"Missing --alloc-epoch-sec in entry:\n{entry_txt}"
    passed_epoch = int(m.group(1))
    # Must be at/after the successful retry started (NOT >=3s earlier at the first failed attempt!)
    assert passed_epoch >= t_success - 1, (
        f"--alloc-epoch-sec ({passed_epoch}) started at failed attempt 1 (t_before={t_before_launcher}), "
        f"instead of successful allocation (t_success={t_success})!"
    )

    # Verify exact numerical scenario from prompt:
    # 55 min L4 wait (0 CU) + 5 min bootstrap + 5 trials × 45 min = 230 min = 3.833 hr × 3.0 CU/hr = 11.50 CU
    elapsed_since_success_sec = (5 + 5 * 45) * 60.0
    spent_cu = (elapsed_since_success_sec / 3600.0) * colab_queue_driver.estimate_cu_rate_for_gpu("NVIDIA L4")
    assert spent_cu == pytest.approx(11.5, abs=1e-6)
    allowed, ceiling, proj = colab_queue_driver.check_pre_trial_budget(
        est_cu_spent=spent_cu,
        est_next_trial_cu=colab_queue_driver.DEFAULT_EST_TRIAL_CU,
        stop_reserve_cu=colab_queue_driver.DEFAULT_STOP_RESERVE_CU,
        budget_limit_cu=20.0,
        graceful_stop_cu=17.0,
    )
    assert allowed is True, f"05_baseline_replica rejected! spent={spent_cu}, proj={proj}, ceiling={ceiling}"
    assert proj == pytest.approx(14.5, abs=1e-6)
