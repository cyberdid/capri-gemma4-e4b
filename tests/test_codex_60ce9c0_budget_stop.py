"""Red->green regression tests for Codex audit 60ce9c0 §4 fail-closed CU budget & stop fixes.

Covers all 5 required items in scripts/run_stage_C.sh:
1. Empty / invalid / error CU balance refuses GPU allocation (0 `colab new` calls).
2. Error or invalid balance during watchdog polling is NEVER treated as OK and fails closed.
3. Watchdog starts immediately after GPU allocation (BEFORE `colab upload` commands).
4. Failed stop confirmation (or missing `Active assignments: 0`) exits non-zero and writes FAILED.
5. Graceful-to-hard stop reserve scales dynamically with the measured CU burn rate.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
from pathlib import Path

import pytest

from train import stage_c_driver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = PROJECT_ROOT / "scripts" / "run_stage_C.sh"


def _make_stub_env(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, str]]:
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

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CAPRI_SA_KEY": str(job_dir / "sa-key.json"),
        "CAPRI_JOB_DIR": str(job_dir),
        "CAPRI_GCS_ROOT": "gs://bucket/capri-gemma4-e4b",
        "CAPRI_STAGE_B_MANIFEST": str(m_path),
        "CAPRI_GPU_ORDER": "L4",
        "CAPRI_BUDGET_LIMIT_CU": "24.0",
        "CAPRI_WATCHDOG_POLL_SEC": "1",
        "CAPRI_WATCHDOG_MAX_POLL_FAILURES": "2",
        "CAPRI_STOP_CONFIRM_RETRIES": "2",
        "CAPRI_STOP_CONFIRM_WAIT_SEC": "0",
        "CAPRI_RATE_MIN_ELAPSED_SEC": "1",
        "CAPRI_EXPORT_WRAPUP_MIN": "25",
    }
    return fake_gcs, job_dir, bin_dir, env


@pytest.mark.parametrize("mode", ["empty", "nan", "negative", "error_exit"])
def test_1_empty_or_invalid_balance_refuses_gpu_allocation(tmp_path: Path, mode: str) -> None:
    """Empty, non-numeric, or failing `colab usage` MUST abort BEFORE allocating any GPU."""
    _, _, bin_dir, env = _make_stub_env(tmp_path)
    calls_log = tmp_path / "colab_calls.log"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import os, sys
from pathlib import Path
LOG = Path({str(calls_log)!r})
MODE = os.environ["STUB_BAL_MODE"]
args = sys.argv[1:]
cmd = args[0] if args else ""
with LOG.open("a") as fh:
    fh.write(" ".join(args) + "\\n")
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    if MODE == "empty":
        print("Active assignments: 0")
        sys.exit(0)
    if MODE == "nan":
        print("Current balance: NaN compute units")
        print("Active assignments: 0")
        sys.exit(0)
    if MODE == "negative":
        print("Current balance: -5.00 compute units")
        print("Active assignments: 0")
        sys.exit(0)
    if MODE == "error_exit":
        print("ERROR: auth token expired", file=sys.stderr)
        sys.exit(1)
if cmd == "new":
    print("ALLOCATED_WHEN_BALANCE_INVALID", file=sys.stderr)
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    res = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**env, "COLAB_BIN": str(colab_bin), "STUB_BAL_MODE": mode},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode != 0, f"mode={mode}: launcher must fail closed on invalid initial balance"
    assert "TRYING GPU" not in res.stdout, f"mode={mode}: entered GPU tier loop despite invalid initial balance"
    logged = calls_log.read_text(encoding="utf-8").splitlines()
    new_calls = [ln for ln in logged if ln.startswith("new ")]
    assert new_calls == [], f"mode={mode}: GPU must NOT be allocated, got {new_calls}"


@pytest.mark.parametrize("poll_mode", ["empty_output", "garbage_value", "nonzero_exit"])
def test_2_watchdog_balance_poll_error_never_ok_and_fails_closed(
    tmp_path: Path, poll_mode: str
) -> None:
    """Balance poll errors during training MUST NOT be logged as OK and MUST fail closed."""
    fake_gcs, _, bin_dir, env = _make_stub_env(tmp_path)
    events_log = tmp_path / "events.log"
    exec_finished = tmp_path / "exec_finished"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
EV = Path({str(events_log)!r})
FIN = Path({str(exec_finished)!r})
POLL_MODE = os.environ["STUB_POLL_MODE"]
args = sys.argv[1:]
cmd = args[0] if args else ""
with EV.open("a") as fh:
    fh.write("CMD:" + " ".join(args) + "\\n")
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    uc_f = EV.with_suffix(".ucnt")
    n = int(uc_f.read_text()) if uc_f.exists() else 0
    uc_f.write_text(str(n + 1))
    stop_n = sum(1 for ln in EV.read_text().splitlines() if ln.startswith("CMD:stop "))
    if n < 3 or stop_n > 0:
        print("Current balance: 100.00 compute units")
        print("Active assignments: 0")
        sys.exit(0)
    if POLL_MODE == "empty_output":
        sys.exit(0)
    if POLL_MODE == "garbage_value":
        print("Current balance: NOT_A_NUMBER compute units")
        print("Active assignments: 1")
        sys.exit(0)
    if POLL_MODE == "nonzero_exit":
        print("502 Bad Gateway", file=sys.stderr)
        sys.exit(1)
if cmd in ("new", "upload", "stop"):
    sys.exit(0)
if cmd == "exec":
    time.sleep(8)
    FIN.write_text("FINISHED")
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    res = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**env, "COLAB_BIN": str(colab_bin), "STUB_POLL_MODE": poll_mode},
        capture_output=True,
        text=True,
        timeout=20,
    )
    combined = res.stdout + res.stderr
    assert res.returncode != 0, f"poll_mode={poll_mode}: launcher must fail closed"
    assert not exec_finished.exists(), f"poll_mode={poll_mode}: exec should have been killed on repeated poll errors"
    assert "status=OK" not in combined, f"poll_mode={poll_mode}: poll error was falsely treated as OK:\n{combined}"
    status_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "runs" / "capri-sft-v1" / "stage_c_status.json"
    assert status_p.is_file()
    assert json.loads(status_p.read_text(encoding="utf-8"))["status"] == "FAILED"


def test_3_watchdog_starts_immediately_after_allocation_before_uploads(tmp_path: Path) -> None:
    """CU watchdog MUST start right after `colab new` succeeds, BEFORE `colab upload` finishes."""
    fake_gcs, _, bin_dir, env = _make_stub_env(tmp_path)
    events_log = tmp_path / "events.log"
    exec_started = tmp_path / "exec_started"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import sys, time
from pathlib import Path
EV = Path({str(events_log)!r})
EX = Path({str(exec_started)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with EV.open("a") as fh:
    fh.write("CMD:" + " ".join(args) + "\\n")
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    uc_f = EV.with_suffix(".ucnt")
    n = int(uc_f.read_text()) if uc_f.exists() else 0
    uc_f.write_text(str(n + 1))
    stop_n = sum(1 for ln in EV.read_text().splitlines() if ln.startswith("CMD:stop "))
    if n < 3:
        print("Current balance: 100.00 compute units")
        print("Active assignments: 0")
    else:
        # Immediately at HARD_STOP (spent 23.80 >= 23.70) during the upload phase!
        print("Current balance: 76.20 compute units")
        print("Active assignments: 0" if stop_n > 0 else "Active assignments: 1")
    sys.exit(0)
if cmd == "new":
    sys.exit(0)
if cmd == "upload":
    # Simulate slow upload so watchdog running immediately after allocation fires BEFORE exec
    time.sleep(2.5)
    sys.exit(0)
if cmd == "stop":
    sys.exit(0)
if cmd == "exec":
    EX.write_text("EXEC_STARTED")
    time.sleep(5)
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
    assert res.returncode != 0
    assert not exec_started.exists(), "HARD_STOP during upload should abort before `colab exec` starts"
    ev_lines = events_log.read_text(encoding="utf-8").splitlines()
    new_idx = next(i for i, ln in enumerate(ev_lines) if ln.startswith("CMD:new "))
    post_new = ev_lines[new_idx + 1 :]
    usage_after_new = [i for i, ln in enumerate(post_new) if ln.startswith("CMD:usage")]
    upload_indices = [i for i, ln in enumerate(post_new) if ln.startswith("CMD:upload ")]
    assert usage_after_new, "Watchdog must poll usage after allocation"
    assert upload_indices, "Expected upload attempt after allocation"
    assert usage_after_new[0] < upload_indices[-1] or len(upload_indices) < 4, (
        f"Watchdog did not start before uploads completed! Post-new events: {post_new}"
    )
    status_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "runs" / "capri-sft-v1" / "stage_c_status.json"
    assert status_p.is_file()
    assert json.loads(status_p.read_text(encoding="utf-8"))["status"] == "FAILED"


@pytest.mark.parametrize("stop_bug_mode", ["active_stays_1", "usage_fails_missing_active"])
def test_4_failed_stop_confirmation_returns_nonzero_and_failed(
    tmp_path: Path, stop_bug_mode: str
) -> None:
    """Even when training + GGUF export report DONE, failing to confirm `Active assignments: 0`
    MUST return non-zero exit code and write FAILED to GCS status.
    """
    fake_gcs, _, bin_dir, env = _make_stub_env(tmp_path)
    events_log = tmp_path / "events.log"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import hashlib, json, os, re, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
EV = Path({str(events_log)!r})
MODE = os.environ["STUB_STOP_BUG"]
args = sys.argv[1:]
cmd = args[0] if args else ""
with EV.open("a") as fh:
    fh.write("CMD:" + " ".join(args) + "\\n")
if cmd == "sessions":
    if MODE == "usage_fails_missing_active":
        # Sessions says no active, but usage fails -> must NOT confirm without Active assignments: 0!
        print("No active sessions found on server.")
    else:
        stop_n = sum(1 for ln in EV.read_text().splitlines() if ln.startswith("CMD:stop "))
        new_n = sum(1 for ln in EV.read_text().splitlines() if ln.startswith("CMD:new "))
        if new_n == 0:
            print("No active sessions found on server.")
        else:
            print("[?] gpu-l4-stuck | Hardware: L4")
    sys.exit(0)
if cmd == "usage":
    stop_n = sum(1 for ln in EV.read_text().splitlines() if ln.startswith("CMD:stop "))
    if stop_n == 0:
        print("Current balance: 100.00 compute units")
        print("Active assignments: 0")
        sys.exit(0)
    if MODE == "active_stays_1":
        print("Current balance: 98.00 compute units")
        print("Active assignments: 1")
        sys.exit(0)
    if MODE == "usage_fails_missing_active":
        print("ERROR: usage endpoint unavailable", file=sys.stderr)
        sys.exit(1)
if cmd in ("new", "upload"):
    sys.exit(0)
if cmd == "stop":
    sys.exit(1)
if cmd == "exec":
    f_idx = args.index("--file") + 1
    entry_txt = Path(args[f_idx]).read_text(encoding="utf-8")
    m = re.search(r'"--status-gcs-uri",\\s*\\x27([^\\x27]+)\\x27', entry_txt)
    status_uri = m.group(1) if m else ""
    status_p = ROOT / status_uri[5:] if status_uri.startswith("gs://") else None
    exp_dir = ROOT / "bucket" / "capri-gemma4-e4b" / "exports" / "capri-sft-v1"
    exp_dir.mkdir(parents=True, exist_ok=True)
    gguf = exp_dir / "capri-sft-v1-q4_k_m.gguf"
    gguf.write_bytes(b"GGUF_OK")
    h = hashlib.sha256(gguf.read_bytes()).hexdigest()
    (exp_dir / "SHA256SUMS").write_text(f"{{h}}  capri-sft-v1-q4_k_m.gguf\\n")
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

    res = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**env, "COLAB_BIN": str(colab_bin), "STUB_STOP_BUG": stop_bug_mode},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode != 0, (
        f"mode={stop_bug_mode}: launcher returned 0 despite failed stop confirmation!\n"
        f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    )
    status_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "runs" / "capri-sft-v1" / "stage_c_status.json"
    assert status_p.is_file(), f"mode={stop_bug_mode}: expected FAILED status in GCS"
    status_obj = json.loads(status_p.read_text(encoding="utf-8"))
    assert status_obj["status"] == "FAILED"


def test_5_dynamic_export_reserve_scales_with_measured_cu_rate(tmp_path: Path) -> None:
    """Graceful-to-hard stop reserve MUST scale with the measured CU burn rate so wrap-up
    (next step + eval + upload + export) fits BEFORE HARD_STOP.

    Here L4 has BUDGET_LIMIT_CU=12.0 and static reserve=1.0 (which would wait until spent>=11.0).
    With measured burn rate > 5 CU/hr and wrapup=25 min, dynamic reserve exceeds 2.38 CU, so
    at spent=10.20 CU (< 11.0 static threshold!) the watchdog MUST trigger GRACEFUL_EXPORT_STOP
    and upload /content/STAGE_C_STOP_FOR_EXPORT.
    """
    fake_gcs, _, bin_dir, env = _make_stub_env(tmp_path)
    events_log = tmp_path / "events.log"
    stop_uploaded = tmp_path / "stop_uploaded"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import hashlib, json, re, sys, time
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
EV = Path({str(events_log)!r})
STOP_UP = Path({str(stop_uploaded)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with EV.open("a") as fh:
    fh.write("CMD:" + " ".join(args) + "\\n")
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    uc_f = EV.with_suffix(".ucnt")
    n = int(uc_f.read_text()) if uc_f.exists() else 0
    uc_f.write_text(str(n + 1))
    stop_n = sum(1 for ln in EV.read_text().splitlines() if ln.startswith("CMD:stop "))
    if n < 2:
        # Initial start balance = 100.00
        print("Current balance: 100.00 compute units")
        print("Active assignments: 0")
    elif n == 2:
        # Pre-alloc balance = 91.00 (spent=9.00, remaining=3.00 >= 2.50 min L4)
        print("Current balance: 91.00 compute units")
        print("Active assignments: 0")
    else:
        # Session burned 1.20 CU since allocation (total spent=10.20 < 11.00 static L4 threshold!).
        # Over ~1-2s (or with simulated 600s elapsed -> 7.2 CU/hr), dynamic reserve > 3.0 CU,
        # so spent=10.20 >= 12.0 - reserve MUST trigger GRACEFUL_EXPORT_STOP!
        print("Current balance: 89.80 compute units")
        print("Active assignments: 0" if stop_n > 0 else "Active assignments: 1")
    sys.exit(0)
if cmd == "new":
    sys.exit(0)
if cmd == "upload":
    if "/content/STAGE_C_STOP_FOR_EXPORT" in args:
        STOP_UP.write_text("UPLOADED")
    sys.exit(0)
if cmd == "stop":
    sys.exit(0)
if cmd == "exec":
    # Wait up to 4s for watchdog to upload STAGE_C_STOP_FOR_EXPORT
    for _ in range(20):
        if STOP_UP.exists():
            break
        time.sleep(0.2)
    f_idx = args.index("--file") + 1
    entry_txt = Path(args[f_idx]).read_text(encoding="utf-8")
    m = re.search(r'"--status-gcs-uri",\\s*\\x27([^\\x27]+)\\x27', entry_txt)
    status_uri = m.group(1) if m else ""
    status_p = ROOT / status_uri[5:] if status_uri.startswith("gs://") else None
    exp_dir = ROOT / "bucket" / "capri-gemma4-e4b" / "exports" / "capri-sft-v1"
    exp_dir.mkdir(parents=True, exist_ok=True)
    gguf = exp_dir / "capri-sft-v1-q4_k_m.gguf"
    gguf.write_bytes(b"GGUF_OK")
    h = hashlib.sha256(gguf.read_bytes()).hexdigest()
    (exp_dir / "SHA256SUMS").write_text(f"{{h}}  capri-sft-v1-q4_k_m.gguf\\n")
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

    res = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={
            **env,
            "COLAB_BIN": str(colab_bin),
            "CAPRI_BUDGET_LIMIT_CU": "12.0",
            "CAPRI_EXPORT_WRAPUP_MIN": "25",
            "CAPRI_RATE_MIN_ELAPSED_SEC": "1",
            "CAPRI_RATE_ELAPSED_SIM_SEC": "600",  # 1.20 CU in 600s = 7.20 CU/hr measured rate
        },
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert stop_uploaded.exists(), (
        "Watchdog failed to upload STAGE_C_STOP_FOR_EXPORT despite measured burn rate 7.20 CU/hr "
        f"(spent=10.20/12.00 CU, wrapup=25 min requires 3.00 CU gap + 0.30 hard margin = 3.30 CU reserve)!\n"
        f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    )
    assert "GRACEFUL_EXPORT_STOP" in (res.stdout + res.stderr)
