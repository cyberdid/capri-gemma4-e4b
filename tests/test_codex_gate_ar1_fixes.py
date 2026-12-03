"""Red->green regression tests for Codex Gate AR1 NO-GO blockers (1-4).

All tests exercise real driver/launcher/subprocess logic (no stub-DONE) and
MUST FAIL on origin/autoresearch@4db0906 before the corresponding fix is applied.
"""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

from ar import colab_queue_driver, run_trial
from train import stage_c_driver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AR_DIR = PROJECT_ROOT / "ar"
ROUND0_DIR = AR_DIR / "rounds" / "round0"
LAUNCHER = PROJECT_ROOT / "scripts" / "run_stage_C.sh"
LOCAL_STAGE_B_DIR = Path("/home/cyberdid/Projects/finetune/overseer/data_B")
PINNED_HF_REV = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"


def _make_fake_gcloud_with_gen(bin_dir: Path, fake_gcs: Path) -> Path:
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


def _setup_launcher_fixture(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, str]]:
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
    tar_p.write_bytes(b"tar_bytes_ar2")
    drv_p = job_dir / "colab_queue_driver.py"
    drv_p.write_text("# ar driver\n", encoding="utf-8")
    bundle_p = job_dir / "code_bundle_manifest.json"
    bundle_p.write_text(
        json.dumps(
            {
                "git_commit": "c" * 40,
                "repo_tar_sha256": stage_c_driver.compute_sha256(tar_p),
                "driver_sha256": stage_c_driver.compute_sha256(drv_p),
            }
        ),
        encoding="utf-8",
    )
    _make_fake_gcloud_with_gen(bin_dir, fake_gcs)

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
        "CAPRI_MAX_ALLOC_WAIT_SEC": "2",
        "CAPRI_ALLOC_RETRY_SLEEP_SEC": "1",
    }
    return fake_gcs, job_dir, bin_dir, env


# ---------------------------------------------------------------------------
# Blocker 1 — Fresh-process preflight (ignores stale parent torch) + full pinned HF snapshot check
# ---------------------------------------------------------------------------


def test_ar1_blocker1_preflight_runs_in_fresh_subprocess_ignoring_stale_parent_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If parent process already imported stale CPU torch BEFORE pip install,
    bootstrap MUST run CUDA preflight in a FRESH Python subprocess (stage_c_driver --run-preflight-only --require-4bit)
    so it never sees the parent process's stale torch module!
    """
    # Inject a stale CPU-only torch module into the PARENT process's sys.modules
    stale_torch = types.ModuleType("torch")
    stale_torch.__version__ = "2.1.0+cpu"  # type: ignore[attr-defined]
    stale_cuda = types.SimpleNamespace(is_available=lambda: False)
    stale_version = types.SimpleNamespace(cuda=None)
    stale_torch.cuda = stale_cuda  # type: ignore[attr-defined]
    stale_torch.version = stale_version  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", stale_torch)

    # Track real subprocess.run commands; allow pip/gcloud auth, and for fresh preflight subprocess
    # return realistic JSON output ONLY if invoked as a fresh subprocess with --run-preflight-only --require-4bit!
    seen_cmds: list[list[str]] = []
    real_subproc_run = subprocess.run

    def _intercept_subproc(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if any("stage_c_driver.py" in str(tok) for tok in cmd) and "--run-preflight-only" in cmd:
            assert "--require-4bit" in cmd, "Fresh preflight subprocess MUST pass --require-4bit!"
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"passed": True, "gpu_name": "NVIDIA L4", "vram_gib": 22.03}),
                stderr="",
            )
        if any("verify_pinned_snapshot" in str(tok) or "--verify-snapshot-only" in str(tok) for tok in cmd):
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"verified": True, "processor_loaded": True, "model_loaded": True}),
                stderr="",
            )
        if cmd and (cmd[0] == "gcloud" or (len(cmd) >= 3 and cmd[1:3] == ["-m", "pip"])):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real_subproc_run(cmd, **kw)

    monkeypatch.setattr(colab_queue_driver.subprocess, "run", _intercept_subproc)
    monkeypatch.setattr(colab_queue_driver, "_gcloud_cp", lambda src, dst, **kw: 0)
    monkeypatch.setattr(stage_c_driver, "verify_stage_b_dataset_hashes", lambda *a, **kw: {"verified": True})

    # If bootstrap erroneously calls stage_c_driver.run_cuda_preflight in-process, it will see stale_torch
    # and raise RuntimeError (NO monkeypatch of stage_c_driver.run_cuda_preflight!).
    local_snap = tmp_path / "hf_snap"
    local_snap.mkdir()

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: str(local_snap))

    sa_key = tmp_path / "sa.json"
    sa_key.write_text("{}", encoding="utf-8")
    manifest = tmp_path / "stage_B_manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    out = colab_queue_driver._bootstrap_colab_env(
        repo_dir=PROJECT_ROOT,
        repo_tar=tmp_path / "skip.tar.gz",
        sa_key=sa_key,
        stage_b_manifest=manifest,
        gcs_root="gs://bucket/capri-gemma4-e4b",
        data_dir=tmp_path / "data",
        base_model="google/gemma-4-E4B-it",
        log_fh=open(os.devnull, "w"),
    )
    assert len(out) == 4 and out[2] == "NVIDIA L4" and str(out[3]) == str(local_snap)
    assert any(
        any("stage_c_driver.py" in str(tok) for tok in c)
        and "--run-preflight-only" in c
        and "--require-4bit" in c
        for c in seen_cmds
    ), f"Expected fresh-process stage_c_driver --run-preflight-only --require-4bit, got: {seen_cmds}"


def test_ar1_blocker1_full_pinned_snapshot_rejects_missing_preprocessor_config(tmp_path: Path) -> None:
    """Partial HF snapshot missing preprocessor_config.json / model weights MUST fail closed
    BEFORE Trial 1!
    """
    from ar import build_code_manifest

    # Copy real tokenizer files if cached, else test against real verifier function that checks
    # preprocessor_config.json + AutoProcessor + weights!
    assert hasattr(colab_queue_driver, "verify_full_pinned_snapshot_local"), (
        "colab_queue_driver must define verify_full_pinned_snapshot_local!"
    )
    snap = tmp_path / "partial_snap"
    snap.mkdir()
    real_cache = Path(
        "/data/moved/cache/huggingface/hub/models--google--gemma-4-E4B-it/snapshots/" + PINNED_HF_REV
    )
    if real_cache.is_dir():
        for fname in build_code_manifest.PINNED_TOKENIZER_SHA256:
            (snap / fname).write_bytes((real_cache / fname).read_bytes())
        if (real_cache / "config.json").is_file():
            (snap / "config.json").write_bytes((real_cache / "config.json").read_bytes())
        # Intentionally omit preprocessor_config.json and weights -> MUST FAIL!
        with pytest.raises(RuntimeError, match="preprocessor_config|safetensors|AutoProcessor"):
            colab_queue_driver.verify_full_pinned_snapshot_local(snap, load_model_weights=False)
    else:
        with pytest.raises(RuntimeError):
            colab_queue_driver.verify_full_pinned_snapshot_local(snap, load_model_weights=False)


# ---------------------------------------------------------------------------
# Blocker 2 — Orphan `?` assignment after uncertain `colab new` + surviving watchdog on failed stop
# ---------------------------------------------------------------------------


def test_ar1_blocker2_orphan_unnamed_assignment_writes_failed_and_leaves_monitor_watchdog(
    tmp_path: Path,
) -> None:
    """When `colab new` fails/times out and server reports an unnamed `[?]` assignment
    (which `colab stop --session` cannot unassign), launcher MUST:
    1. NOT exit silently or retry blindly;
    2. Write GCS FAILED status with reason == 'orphan_assignment_unstoppable';
    3. Leave a detached monitor watchdog logging Active assignments & balance;
    4. Exit non-zero.
    """
    fake_gcs, job_dir, bin_dir, env = _setup_launcher_fixture(tmp_path)
    calls_log = tmp_path / "colab_calls.log"
    orphan_created = tmp_path / "orphan_created"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import sys
from pathlib import Path
LOG = Path({str(calls_log)!r})
ORPHAN = Path({str(orphan_created)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with LOG.open("a") as fh:
    fh.write(" ".join(args) + "\\n")
if cmd == "sessions":
    if ORPHAN.exists():
        print("[?] m-s-orphan12345 | Hardware: L4 | Shape: Standard | Variant: GPU")
    else:
        print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 99.50 compute units")
    print("Active assignments: 1" if ORPHAN.exists() else "Active assignments: 0")
    sys.exit(0)
if cmd == "new":
    ORPHAN.write_text("YES")
    sys.exit(124)  # Simulated timeout right after server allocated unnamed assignment!
if cmd == "stop":
    # Real colab-cli 0.8.0 behavior: unnamed '?' session is not in local store -> cannot unassign!
    print("[colab] Session 'capri-ar-v2-l4' not found.")
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    orphan_pid: int | None = None
    try:
        res = subprocess.run(
            ["bash", str(LAUNCHER)],
            env={**env, "COLAB_BIN": str(colab_bin)},
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert res.returncode != 0

        # 1. Must write GCS FAILED status with exact reason 'orphan_assignment_unstoppable'
        st_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "driver_status.json"
        assert st_p.is_file(), f"Missing FAILED status in GCS!\nstdout={res.stdout}\nstderr={res.stderr}"
        st = json.loads(st_p.read_text(encoding="utf-8"))
        assert st["status"] == "FAILED"
        assert st.get("reason") == "orphan_assignment_unstoppable", f"Unexpected reason: {st}"

        # 2. Must leave detached monitor watchdog alive logging Active assignments & balance!
        pid_files = list(job_dir.glob(".orphan_watchdog_*.pid"))
        assert pid_files, f"Expected detached orphan watchdog PID file in {job_dir}"
        orphan_pid = int(pid_files[0].read_text(encoding="utf-8").strip())
        os.kill(orphan_pid, 0)  # Must still be alive after launcher exited!

        # Wait briefly for at least 1 log tick
        time.sleep(1.2)
        log_files = list(job_dir.glob("*orphan_watchdog*.log"))
        assert log_files, "Expected orphan monitor watchdog log file"
        wlog = log_files[0].read_text(encoding="utf-8")
        assert "Active assignments" in wlog or "active=1" in wlog
        assert "99.50" in wlog or "balance=" in wlog
    finally:
        if orphan_pid is not None:
            try:
                os.kill(orphan_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def test_ar1_blocker2_watchdog_NOT_killed_when_stop_confirmation_fails(tmp_path: Path) -> None:
    """When stop confirmation FAILS (Active assignments stays 1), watchdog MUST NOT be killed!"""
    fake_gcs, job_dir, bin_dir, env = _setup_launcher_fixture(tmp_path)
    calls_log = tmp_path / "colab_calls.log"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import json, re, sys, time
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
LOG = Path({str(calls_log)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with LOG.open("a") as fh:
    fh.write(" ".join(args) + "\\n")
new_n = sum(1 for l in LOG.read_text().splitlines() if l.startswith("new "))
if cmd == "sessions":
    if new_n > 0:
        print("[capri-ar-v2-l4] m-s-stuck | Hardware: L4 | Shape: Standard | Variant: GPU")
    else:
        print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 98.00 compute units")
    print("Active assignments: 1" if new_n > 0 else "Active assignments: 0")
    sys.exit(0)
if cmd in ("new", "upload"):
    sys.exit(0)
if cmd == "stop":
    sys.exit(1)  # Stop fails -> Active assignments remains 1!
if cmd == "exec":
    time.sleep(0.5)
    print("STAGE_C_STATUS=FAILED STAGE_C_EXIT_CODE=1")
    sys.exit(1)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    surviving_pid: int | None = None
    try:
        res = subprocess.run(
            ["bash", str(LAUNCHER)],
            env={**env, "COLAB_BIN": str(colab_bin)},
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert res.returncode != 0
        pid_files = list(job_dir.glob(".surviving_watchdog_*.pid"))
        assert pid_files, (
            f"Watchdog was killed despite failed stop confirmation! Expected surviving PID file in {job_dir}.\n"
            f"stdout={res.stdout}\nstderr={res.stderr}"
        )
        surviving_pid = int(pid_files[0].read_text(encoding="utf-8").strip())
        os.kill(surviving_pid, 0)  # Must genuinely still be running!
    finally:
        if surviving_pid is not None:
            try:
                os.kill(surviving_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


# ---------------------------------------------------------------------------
# Blocker 3 — round_id scoping, all 6 expected recipes required for DONE,
#             missing replica 05 -> winner: null (NOT noise_floor=0.0!)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_ar1_blocker3_old_baseline_with_zero_new_trials_is_not_done_and_no_replica_gives_null_winner(
    tmp_path: Path,
) -> None:
    """1. Pre-existing baseline + higher-scoring candidate in ledger + 0 new trials MUST NOT return DONE!
    2. Candidate beating baseline WITHOUT valid replica 05 MUST yield winner=None (missing replica != 0 noise!).
    """
    fake_gcs = tmp_path / "fake_gcs"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    _make_fake_gcloud_with_gen(bin_dir, fake_gcs)

    ar_dir_gcs = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch"
    (ar_dir_gcs / "queue").mkdir(parents=True)
    # Seed an OLD ledger containing a baseline and a higher-scoring candidate (NO 05 replica, 0 new trials!)
    old_entries = [
        {
            "trial_index": 1,
            "round_id": "round_old",
            "attempt_id": "r0_00_baseline_v1_e2__20260101T000000Z_a001",
            "queue_file": "00_baseline_v1_e2.yaml",
            "recipe_id": "r0_00_baseline_v1_e2",
            "recipe_hash": "a" * 64,
            "status": "OK",
            "decision": "baseline",
            "disqualified": False,
            "score": 0.800,
            "effective_score": 0.800,
            "artifact_hashes": {"trial_result.json": {"sha256": "1" * 64, "bytes": 100}},
        },
        {
            "trial_index": 2,
            "round_id": "round_old",
            "attempt_id": "r0_01_lr_25e5__20260101T001000Z_a002",
            "queue_file": "01_lr_25e5.yaml",
            "recipe_id": "r0_01_lr_25e5",
            "recipe_hash": "b" * 64,
            "status": "OK",
            "decision": "keep",
            "disqualified": False,
            "score": 0.850,
            "effective_score": 0.850,
            "artifact_hashes": {"trial_result.json": {"sha256": "2" * 64, "bytes": 100}},
        },
    ]
    (ar_dir_gcs / "ledger.jsonl").write_text(
        "\n".join(json.dumps(e) for e in old_entries) + "\n",
        encoding="utf-8",
    )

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
    assert proc.returncode != 0, (
        f"Old ledger baseline + 0 new trials MUST NOT return DONE!\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    st = json.loads((ar_dir_gcs / "driver_status.json").read_text(encoding="utf-8"))
    assert st["status"] == "FAILED"

    # Also test candidate beating baseline WITHOUT valid 05 replica -> winner MUST be None, keep MUST be False!
    verdict_no_rep = colab_queue_driver.evaluate_round_keep_decision(
        candidate_score=0.900,
        baseline_score=0.800,
        replica_score=None,
        disqualified=False,
    )
    assert verdict_no_rep["keep"] is False, (
        f"Missing replica 05 MUST NOT default to 0 noise threshold! got {verdict_no_rep}"
    )
    summary_no_rep = colab_queue_driver._build_round_summary(
        session_attempt_id="sess_test",
        baseline_recipe_id="r0_00_baseline_v1_e2",
        baseline_verified=True,
        baseline_score=0.800,
        baseline_attempt_id="a001",
        replica_score=None,
        replica_attempt_id=None,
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
        ],
    )
    assert summary_no_rep.get("winner") is None
    assert summary_no_rep.get("round_winner_recipe_id") is None


def test_ar1_blocker3_launcher_rejects_done_without_verified_current_round_summary(
    tmp_path: Path,
) -> None:
    """Launcher MUST verify current round's round_summary.json (all 6 expected recipes present),
    NOT merely non-empty ledger.jsonl!
    """
    fake_gcs, _, bin_dir, env = _setup_launcher_fixture(tmp_path)
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import json, re, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 100.00 compute units\\nActive assignments: 0")
    sys.exit(0)
if cmd in ("new", "upload", "stop"):
    sys.exit(0)
if cmd == "exec":
    f_idx = args.index("--file") + 1
    entry_txt = Path(args[f_idx]).read_text(encoding="utf-8")
    m = re.search(r'"--status-gcs-uri",\\s*\\x27([^\\x27]+)\\x27', entry_txt)
    status_uri = m.group(1) if m else ""
    # Write deceptive DONE + non-empty ledger WITHOUT valid round_summary.json covering all 6 recipes!
    done_p = {{
        "status": "DONE",
        "exit_code": 0,
        "round_id": "round0",
        "baseline_recipe_id": "r0_00_baseline_v1_e2",
        "baseline_verified": True,
        "artifacts_verified": True,
        "round_valid_trials": 1,
    }}
    for uri in (status_uri, "gs://bucket/capri-gemma4-e4b/autoresearch/driver_status.json"):
        if uri.startswith("gs://"):
            p = ROOT / uri[5:]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(done_p))
    led_p = ROOT / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "ledger.jsonl"
    led_p.parent.mkdir(parents=True, exist_ok=True)
    led_p.write_text('{{"trial_index": 1, "status": "OK"}}\\n')
    print("STAGE_C_STATUS=DONE STAGE_C_EXIT_CODE=0")
    sys.exit(0)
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
        timeout=20,
    )
    assert res.returncode != 0, (
        "Launcher accepted DONE with missing/incomplete round_summary.json!\n"
        f"stdout={res.stdout}\nstderr={res.stderr}"
    )


# ---------------------------------------------------------------------------
# Item 4 — 3000s trial deadline, unified status BEFORE upload, 3.0 CU/hr from allocation time
# ---------------------------------------------------------------------------


def test_ar1_item4_deadline_3000s_3cu_rate_and_alloc_epoch_budget_accounting() -> None:
    assert run_trial.DEFAULT_TRIAL_DEADLINE_SEC == 3000.0
    assert colab_queue_driver.DEFAULT_TRIAL_DEADLINE_SEC == 3000.0
    assert colab_queue_driver.estimate_cu_rate_for_gpu("NVIDIA L4") == pytest.approx(3.0)
    assert colab_queue_driver.DEFAULT_EST_TRIAL_CU == pytest.approx(2.5)
    assert colab_queue_driver.DEFAULT_STOP_RESERVE_CU == pytest.approx(0.5)

    # Check --alloc-epoch-sec exists and accounts for time since allocation (including bootstrap!)
    ns = colab_queue_driver.parse_args(["--alloc-epoch-sec", "1700000000"])
    assert ns.alloc_epoch_sec == pytest.approx(1700000000.0)


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_ar1_item4_trial_result_and_ledger_status_never_contradict_on_deadline(tmp_path: Path) -> None:
    """When a trial exceeds trial_deadline_sec, trial_result.json uploaded to GCS and ledger.jsonl
    MUST BOTH report status == 'INCOMPLETE' (NEVER 'OK' in trial_result.json and 'INCOMPLETE' in ledger)!
    """
    fake_gcs = tmp_path / "fake_gcs"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    _make_fake_gcloud_with_gen(bin_dir, fake_gcs)

    q_dir = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "queue"
    q_dir.mkdir(parents=True)
    (q_dir / "00_baseline_v1_e2.yaml").write_bytes((ROUND0_DIR / "00_baseline_v1_e2.yaml").read_bytes())

    # Use a tiny deadline (1.5s) where dry-run finishes around ~2-3s, forcing deadline overrun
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
            "r0_00_baseline_v1_e2",
            "--fixed-steps",
            "12",
            "--trial-deadline-sec",
            "1.5",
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
        timeout=60,
    )
    ar_gcs = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch"
    ledger_p = ar_gcs / "ledger.jsonl"
    assert ledger_p.is_file(), f"Missing ledger.jsonl\nstdout={proc.stdout}\nstderr={proc.stderr}"
    entries = [json.loads(l) for l in ledger_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["status"] == "INCOMPLETE", f"Expected INCOMPLETE on tiny deadline, got {entry}"

    # Verify uploaded trial_result.json ALSO has status == 'INCOMPLETE' (ZERO contradiction!)
    res_uri = entry.get("result_gcs_uri")
    if res_uri:
        res_p = fake_gcs / res_uri[5:]
        assert res_p.is_file()
        res_obj = json.loads(res_p.read_text(encoding="utf-8"))
        assert res_obj["status"] == "INCOMPLETE", (
            f"Contradiction! trial_result.json has status={res_obj['status']!r} while ledger has 'INCOMPLETE'!"
        )


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_ar1_blocker3_partial_round_missing_expected_recipes_refuses_done_and_winner_is_null(
    tmp_path: Path,
) -> None:
    """Running only 2 of 6 expected Round 0 recipes (00 + 01, missing 02..05) MUST:
    - Exit non-zero with status == 'FAILED' (NEVER DONE);
    - Write round_summary.json with missing_expected_recipe_ids listing the 4 missing IDs;
    - Set winner == None and keep == False for candidate 01 (because 05 replica is missing!).
    """
    fake_gcs = tmp_path / "fake_gcs"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    _make_fake_gcloud_with_gen(bin_dir, fake_gcs)

    q_dir = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "queue"
    q_dir.mkdir(parents=True)
    (q_dir / "00_baseline_v1_e2.yaml").write_bytes((ROUND0_DIR / "00_baseline_v1_e2.yaml").read_bytes())
    (q_dir / "01_lr_25e5.yaml").write_bytes((ROUND0_DIR / "01_lr_25e5.yaml").read_bytes())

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
    assert proc.returncode != 0, f"Partial 2/6 round MUST NOT return DONE!\n{proc.stdout}\n{proc.stderr}"
    ar_gcs = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch"
    st = json.loads((ar_gcs / "driver_status.json").read_text(encoding="utf-8"))
    assert st["status"] == "FAILED"
    assert st["all_expected_present"] is False
    assert st["winner"] is None
    rs = json.loads((ar_gcs / "latest_round_summary_round0.json").read_text(encoding="utf-8"))
    assert rs["winner"] is None
    assert rs["replica_ok"] is False
    assert len(rs["missing_expected_recipe_ids"]) == 4
    assert all(c["keep"] is False for c in rs["candidate_verdicts"])
