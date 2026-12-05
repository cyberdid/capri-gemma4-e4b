"""Red->green tests for Stage C detached launcher, auto-staging, and GCS stall monitoring.

Covers all 5 requirements for scripts/run_stage_C.sh (stage_c mode only; autoresearch unchanged):
(a) Hung `colab exec` printing "RuntimeError: Connection was lost." does not block beyond timeout.
(b) Stale GCS log (>=20m / configurable) or missing log after startup window -> `driver_stalled` + stop.
(c) Detached launch + GCS monitoring -> `DONE` in GCS succeeds cleanly even if a diagnostic probe fails.
(d) Auto-staging builds `capri_repo_C.tar.gz` via `git archive HEAD` + `train/stage_c_driver.py` from HEAD
    overwriting stale JOB_DIR files, and fails closed on a dirty git working tree.
(e) Autoresearch mode path remains behaviorally unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts" / "run_stage_C.sh"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_clean_git_repo(repo_dir: Path) -> str:
    """Create a minimal clean git repository with train/stage_c_driver.py & configs/sft_v2.json."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "train").mkdir(parents=True, exist_ok=True)
    (repo_dir / "configs").mkdir(parents=True, exist_ok=True)
    (repo_dir / "manifests").mkdir(parents=True, exist_ok=True)
    (repo_dir / "train" / "stage_c_driver.py").write_text(
        "# fresh HEAD stage_c_driver marker v2_fix2\nprint('OK')\n",
        encoding="utf-8",
    )
    (repo_dir / "configs" / "sft_v2.json").write_text(
        (REPO_ROOT / "configs" / "sft_v2.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (repo_dir / "README.md").write_text("clean repo fixture\n", encoding="utf-8")

    env_git = {
        "PATH": os.environ["PATH"],
        "HOME": str(repo_dir.parent),
        "TMPDIR": str(repo_dir.parent),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), env=env_git, check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), env=env_git, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "init fixture"],
        cwd=str(repo_dir),
        env=env_git,
        check=True,
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True
    ).strip()


def _setup_env(
    tmp_path: Path,
    *,
    repo_dir: Path,
    run_name: str = "capri-sft-v2",
) -> tuple[Path, Path, Path, dict[str, str]]:
    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    for d in (fake_gcs, job_dir, bin_dir):
        d.mkdir(parents=True, exist_ok=True)

    gcs_b = fake_gcs / "bucket" / "capri-gemma4-e4b" / "data" / "stage_B_v2" / "final"
    gcs_b.mkdir(parents=True)
    tr = gcs_b / "train.jsonl"
    va = gcs_b / "val.jsonl"
    tr.write_text('{"id":"tr1"}\n', encoding="utf-8")
    va.write_text('{"id":"va1"}\n', encoding="utf-8")

    m_path = repo_dir / "manifests" / "stage_B_v2_manifest.json"
    m_path.write_text(
        json.dumps(
            {
                "stage": "stage_B_v2_final",
                "thresholds": {"passed": True, "failures": []},
                "files": {
                    "train.jsonl": {"sha256": _sha256_file(tr), "lines": 1},
                    "val.jsonl": {"sha256": _sha256_file(va), "lines": 1},
                },
            }
        ),
        encoding="utf-8",
    )
    # Re-commit manifest so repo stays clean!
    env_git = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "add", "manifests/stage_B_v2_manifest.json"], cwd=str(repo_dir), env=env_git, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add manifest"], cwd=str(repo_dir), env=env_git, check=True)

    sa_key = job_dir / "sa-key.json"
    sa_key.write_text("{}", encoding="utf-8")

    # Stub gcloud supporting cat, cp, and `ls -l` (for GCS log mtime monitoring!)
    gcloud_bin = bin_dir / "gcloud"
    gcloud_bin.write_text(
        f"""#!/usr/bin/env python3
import datetime, os, shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
args = sys.argv[1:]
def to_path(uri):
    assert uri.startswith("gs://"), uri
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
if args[:2] == ["storage", "ls"]:
    # Support `gcloud storage ls -l gs://...`
    uri = args[-1]
    p = to_path(uri)
    if not p.is_file():
        sys.exit(1)
    st = p.stat()
    ts = datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{{st.st_size:10d}}  {{ts}}  {{uri}}")
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    gcloud_bin.chmod(gcloud_bin.stat().st_mode | stat.S_IXUSR)

    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "CAPRI_REPO_ROOT": str(repo_dir),
        "CAPRI_CONFIG": "configs/sft_v2.json",
        "CAPRI_RUN_NAME": run_name,
        "CAPRI_SA_KEY": str(sa_key),
        "CAPRI_JOB_DIR": str(job_dir),
        "CAPRI_GCS_ROOT": "gs://bucket/capri-gemma4-e4b",
        "CAPRI_GPU_ORDER": "L4",
        "CAPRI_WATCHDOG_POLL_SEC": "1",
        "CAPRI_STOP_CONFIRM_RETRIES": "2",
        "CAPRI_STOP_CONFIRM_WAIT_SEC": "0",
        "CAPRI_COLAB_LAUNCH_TIMEOUT_SEC": "3",
        "CAPRI_COLAB_PROBE_TIMEOUT_SEC": "2",
        "CAPRI_COLAB_PROBE_RETRIES": "1",
        "CAPRI_STAGE_C_MONITOR_POLL_SEC": "1",
        "CAPRI_STAGE_C_STARTUP_STALL_SEC": "5",
        "CAPRI_STAGE_C_LOG_STALE_SEC": "1500",
    }
    return fake_gcs, job_dir, bin_dir, env


# ---------------------------------------------------------------------------
# (a) Hung `colab exec` printing "Connection was lost" does not block launcher
# ---------------------------------------------------------------------------


def test_a_hung_colab_exec_connection_lost_does_not_block_launcher(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _make_clean_git_repo(repo_dir)
    fake_gcs, job_dir, bin_dir, env = _setup_env(tmp_path, repo_dir=repo_dir)
    ev_log = tmp_path / "colab_events.log"

    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import sys, time
from pathlib import Path
EV = Path({str(ev_log)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with EV.open("a") as fh:
    fh.write("CMD:" + " ".join(args) + "\\n")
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
    # Reproduces Attempt 3 failure: prints Connection was lost and hangs forever!
    print("RuntimeError: Connection was lost.", flush=True)
    time.sleep(300)
    sys.exit(1)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    t0 = time.monotonic()
    res = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={
            **env,
            "COLAB_BIN": str(colab_bin),
            "CAPRI_COLAB_LAUNCH_TIMEOUT_SEC": "2",
            "CAPRI_STAGE_C_STARTUP_STALL_SEC": "3",
            "CAPRI_STAGE_C_MONITOR_POLL_SEC": "1",
        },
        capture_output=True,
        text=True,
        timeout=25,
    )
    elapsed = time.monotonic() - t0
    assert res.returncode != 0
    assert elapsed < 20.0, f"Hung colab exec blocked launcher for {elapsed:.1f}s!"
    status_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "runs" / "capri-sft-v2" / "stage_c_status.json"
    assert status_p.is_file(), f"Expected FAILED status written to GCS:\n{res.stdout}\n{res.stderr}"
    st = json.loads(status_p.read_text(encoding="utf-8"))
    assert st["status"] == "FAILED"
    assert "driver_stalled" in st.get("reason", "")
    ev_lines = ev_log.read_text(encoding="utf-8").splitlines()
    assert any(ln.startswith("CMD:stop ") for ln in ev_lines), "Must stop session after stall!"


# ---------------------------------------------------------------------------
# (b) Stale GCS log (>= 20 min old) triggers driver_stalled + stops session
# ---------------------------------------------------------------------------


def test_b_stale_gcs_log_20min_triggers_driver_stalled_and_stops_session(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _make_clean_git_repo(repo_dir)
    fake_gcs, job_dir, bin_dir, env = _setup_env(tmp_path, repo_dir=repo_dir)
    ev_log = tmp_path / "colab_events.log"
    gcs_log_file = fake_gcs / "bucket" / "capri-gemma4-e4b" / "logs" / "capri-sft-v2.log"

    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
EV = Path({str(ev_log)!r})
LOGF = Path({str(gcs_log_file)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with EV.open("a") as fh:
    fh.write("CMD:" + " ".join(args) + "\\n")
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
    txt = Path(args[f_idx]).read_text(encoding="utf-8")
    if "STAGE_C_DRIVER_LAUNCHED" in txt:
        # Simulate driver launched detached and wrote a GCS log whose mtime is 21 minutes old (stale!)
        LOGF.parent.mkdir(parents=True, exist_ok=True)
        LOGF.write_text("step 1 loss=0.72\\n", encoding="utf-8")
        stale_ts = time.time() - 1260  # 21 minutes ago (> 20 min threshold = 1200s)
        os.utime(LOGF, (stale_ts, stale_ts))
        print("STAGE_C_DRIVER_LAUNCHED pid=4242")
        sys.exit(0)
    # Diagnostic probe reports alive, proving stall detector catches hung-but-alive driver!
    print("STAGE_C_PROBE=ALIVE pid=4242")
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
            "CAPRI_STAGE_C_LOG_STALE_SEC": "1200",
            "CAPRI_STAGE_C_MONITOR_POLL_SEC": "1",
        },
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert "driver_stalled" in combined, combined
    status_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "runs" / "capri-sft-v2" / "stage_c_status.json"
    assert status_p.is_file()
    st = json.loads(status_p.read_text(encoding="utf-8"))
    assert st["status"] == "FAILED"
    assert st.get("reason") == "driver_stalled"
    ev_lines = ev_log.read_text(encoding="utf-8").splitlines()
    assert any(ln.startswith("CMD:stop ") for ln in ev_lines)


# ---------------------------------------------------------------------------
# (c) Detached launch + GCS DONE completes cleanly (single failed probe tolerated)
# ---------------------------------------------------------------------------


def test_c_detached_launch_and_gcs_done_succeeds_even_with_failed_probe(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _make_clean_git_repo(repo_dir)
    fake_gcs, job_dir, bin_dir, env = _setup_env(tmp_path, repo_dir=repo_dir)
    ev_log = tmp_path / "colab_events.log"
    gcs_root_dir = fake_gcs / "bucket" / "capri-gemma4-e4b"
    probe_cnt = tmp_path / "probe.cnt"
    tier_uri_file = tmp_path / "tier_uri.txt"

    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import hashlib, json, re, sys, time
from pathlib import Path
EV = Path({str(ev_log)!r})
GCS = Path({str(gcs_root_dir)!r})
FAKE_GCS = Path({str(fake_gcs)!r})
PCNT = Path({str(probe_cnt)!r})
TUF = Path({str(tier_uri_file)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with EV.open("a") as fh:
    fh.write("CMD:" + " ".join(args) + "\\n")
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
    txt = Path(args[f_idx]).read_text(encoding="utf-8")
    if "STAGE_C_DRIVER_LAUNCHED" in txt:
        # Verify entry script launches detached with start_new_session=True (setsid semantics)
        assert "start_new_session=True" in txt or "setsid" in txt
        m = re.search(r'"--status-gcs-uri",\\s*\\x27([^\\x27]+)\\x27', txt)
        assert m, txt
        TUF.write_text(m.group(1), encoding="utf-8")
        # Write fresh log in GCS; authoritative tier DONE will arrive on 1st probe!
        log_f = GCS / "logs" / "capri-sft-v2.log"
        log_f.parent.mkdir(parents=True, exist_ok=True)
        log_f.write_text("[STAGE_C_CONFIG_OK] run_name=capri-sft-v2\\n", encoding="utf-8")
        print("STAGE_C_DRIVER_LAUNCHED pid=9876")
        sys.exit(0)
    # Diagnostic probe: 1st probe FAILS (transient error must NOT fail the run!) and writes authoritative tier DONE to GCS!
    n = int(PCNT.read_text()) if PCNT.exists() else 0
    PCNT.write_text(str(n + 1))
    exp_dir = GCS / "exports" / "capri-sft-v2"
    exp_dir.mkdir(parents=True, exist_ok=True)
    gguf = exp_dir / "capri-sft-v2-q4_k_m.gguf"
    gguf.write_bytes(b"VALID_V2_GGUF")
    h = hashlib.sha256(gguf.read_bytes()).hexdigest()
    (exp_dir / "SHA256SUMS").write_text(f"{{h}}  capri-sft-v2-q4_k_m.gguf\\n", encoding="utf-8")
    tier_uri = TUF.read_text(encoding="utf-8").strip()
    st_f = FAKE_GCS / tier_uri[5:]
    st_f.parent.mkdir(parents=True, exist_ok=True)
    st_f.write_text(json.dumps({{"status": "DONE", "exit_code": 0, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}))
    print("RuntimeError: transient probe drop", file=sys.stderr)
    sys.exit(1)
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
            "CAPRI_STAGE_C_MONITOR_POLL_SEC": "1",
        },
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "STAGE C SUCCESSFULLY VERIFIED" in res.stdout
    ev_lines = ev_log.read_text(encoding="utf-8").splitlines()
    assert any(ln.startswith("CMD:stop ") for ln in ev_lines)


# ---------------------------------------------------------------------------
# (d) Auto-staging builds exact HEAD archive & driver, overwrites stale, fails on dirty tree
# ---------------------------------------------------------------------------


def test_d_auto_staging_uses_git_archive_head_and_fails_closed_on_dirty_tree(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    _make_clean_git_repo(repo_dir)
    fake_gcs, job_dir, bin_dir, env = _setup_env(tmp_path, repo_dir=repo_dir)
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()

    # Seed STALE / autoresearch files into JOB_DIR — attempt-local staging MUST NOT overwrite them,
    # and MUST stage exact HEAD archive & driver into JOB_DIR/attempts/<attempt_id>/!
    (job_dir / "capri_repo_C.tar.gz").write_bytes(b"AR_SHARED_TARBALL_BYTES")
    (job_dir / "stage_c_driver.py").write_text("# STALE OLD DRIVER FROM C2\n", encoding="utf-8")

    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        """#!/usr/bin/env python3
import sys
args = sys.argv[1:]
cmd = args[0] if args else ""
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    # Fail on balance so launcher stops cleanly AFTER auto-staging and BEFORE GPU allocation!
    print("ERROR: stop_after_staging", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    # 1. Clean repo -> auto-staging runs BEFORE allocation into attempt-local dir without touching shared JOB_DIR tarball
    res_clean = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**env, "COLAB_BIN": str(colab_bin)},
        capture_output=True,
        text=True,
        timeout=20,
    )
    # Launcher fails later at `colab usage` (intentional), AFTER auto-staging completed
    assert head_sha[:12] in res_clean.stdout or head_sha in res_clean.stdout, res_clean.stdout + res_clean.stderr
    assert "AUTO_STAGE_OK" in res_clean.stdout, res_clean.stdout + res_clean.stderr
    assert (job_dir / "capri_repo_C.tar.gz").read_bytes() == b"AR_SHARED_TARBALL_BYTES"

    attempt_dirs = sorted((job_dir / "attempts").iterdir())
    assert len(attempt_dirs) == 1
    stage_dir = attempt_dirs[0]

    staged_driver = (stage_dir / "stage_c_driver.py").read_text(encoding="utf-8")
    expected_driver = subprocess.check_output(
        ["git", "show", f"{head_sha}:train/stage_c_driver.py"], cwd=str(repo_dir), text=True
    )
    assert staged_driver == expected_driver
    assert "STALE OLD DRIVER" not in staged_driver

    # Verify staged tarball has exact same contents as `git archive <head_sha>`
    expected_tar = tmp_path / "expected_head.tar.gz"
    with expected_tar.open("wb") as fh:
        subprocess.run(
            ["git", "archive", "--format=tar.gz", head_sha],
            cwd=str(repo_dir),
            stdout=fh,
            check=True,
        )
    def _tar_contents(p: Path) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        with tarfile.open(p, "r:gz") as tf:
            for m in tf.getmembers():
                if m.isfile():
                    fh = tf.extractfile(m)
                    assert fh is not None
                    out[m.name] = fh.read()
        return out

    assert _tar_contents(stage_dir / "capri_repo_C.tar.gz") == _tar_contents(expected_tar)
    assert _sha256_file(stage_dir / "capri_repo_C.tar.gz") in res_clean.stdout
    assert _sha256_file(stage_dir / "stage_c_driver.py") in res_clean.stdout

    # 2. Dirty working tree -> MUST fail closed BEFORE any colab call!
    (repo_dir / "README.md").write_text("UNCOMMITTED DIRTY EDIT\n", encoding="utf-8")
    res_dirty = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**env, "COLAB_BIN": str(colab_bin)},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res_dirty.returncode != 0
    assert "dirty" in (res_dirty.stderr + res_dirty.stdout).lower()
    assert "PRE-CHECK COLAB" not in res_dirty.stdout


# ---------------------------------------------------------------------------
# (e) Autoresearch mode remains behaviorally unchanged
# ---------------------------------------------------------------------------


def test_e_autoresearch_mode_unchanged_by_stage_c_changes() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    # Autoresearch still keeps its provenance check, streaming Popen entry, and round_summary verification
    assert "PRE-FLIGHT CODE BUNDLE PROVENANCE CHECK" in text
    assert '"/content/colab_queue_driver.py"' in text
    assert "AR_QUEUE_DRIVER_EXIT_CODE" in text
    assert "verify_gcs_autoresearch_done" in text
