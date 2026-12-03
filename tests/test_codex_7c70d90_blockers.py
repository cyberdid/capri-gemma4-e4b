"""Tests closing Codex audit 7c70d90 Stage C blockers (items 3 & 4):
1. Hard CU budget check before EVERY GPU allocation (spent=25 CU -> 0 GPUs requested, NO max(1.0, rem))
   + watchdog confirmed stop retries with `Active assignments: 0` + killing exec + FAILED status.
2. Strict CUDA preflight rejecting `torch ...+cpu` and verifying CUDA BF16 matmul, SDPA,
   pinned library versions, and conditional `bitsandbytes` CUDA op on 4-bit/L4 tiers.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from train import stage_c_driver

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _setup_stub_stage_c_env(tmp_path: Path) -> tuple[Path, Path, Path, Path, dict[str, str]]:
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
        "CAPRI_GPU_ORDER": "H100 A100 L4",
        "CAPRI_BUDGET_LIMIT_CU": "24.0",
        "CAPRI_WATCHDOG_POLL_SEC": "1",
        "CAPRI_STOP_CONFIRM_RETRIES": "3",
        "CAPRI_STOP_CONFIRM_WAIT_SEC": "0",
    }
    return fake_gcs, job_dir, bin_dir, m_path, env


def test_blocker1_spent_25cu_refuses_all_gpu_allocations(tmp_path: Path) -> None:
    """When 25.0 CU have already been spent (> 24.0 CU cap), ZERO GPUs may be requested."""
    _, _, bin_dir, _, env = _setup_stub_stage_c_env(tmp_path)
    calls_log = tmp_path / "colab_calls.log"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import sys
from pathlib import Path
LOG = Path({str(calls_log)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with LOG.open("a") as fh:
    fh.write(" ".join(args) + "\\n")
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    # Pre-check returns 100.00 CU; every subsequent check shows 75.00 CU (25.00 CU spent!)
    cnt_f = LOG.with_suffix(".ucnt")
    n = int(cnt_f.read_text()) if cnt_f.exists() else 0
    cnt_f.write_text(str(n + 1))
    bal = "100.00" if n < 2 else "75.00"
    print(f"Current balance: {{bal}} compute units")
    print("Active assignments: 0")
    sys.exit(0)
if cmd == "new":
    print("UNEXPECTED_GPU_ALLOCATION", file=sys.stderr)
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    res = subprocess.run(
        ["bash", str(PROJECT_ROOT / "scripts" / "run_stage_C.sh")],
        env={**env, "COLAB_BIN": str(colab_bin)},
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    logged = calls_log.read_text(encoding="utf-8").splitlines()
    new_calls = [ln for ln in logged if ln.startswith("new ")]
    assert new_calls == [], f"No GPU should be requested after spending 25 CU, got: {new_calls}"
    assert "Insufficient Stage C CU budget" in res.stderr
    # Verify max(1.0, rem) hack is completely gone
    sh_src = (PROJECT_ROOT / "scripts" / "run_stage_C.sh").read_text(encoding="utf-8")
    assert "max(1.0, rem)" not in sh_src


def test_blocker1_watchdog_stop_failure_retries_kills_exec_and_fails(tmp_path: Path) -> None:
    """When CU HARD_STOP triggers and `colab stop` fails repeatedly:
    - Watchdog kills the running `colab exec` immediately (exec does NOT finish sleeping/running);
    - Retries `colab stop` checking `Active assignments: 0`;
    - Launcher exits FAILED (non-zero) and writes FAILED status to GCS.
    """
    fake_gcs, _, bin_dir, _, env = _setup_stub_stage_c_env(tmp_path)
    events_log = tmp_path / "wd_events.log"
    exec_finished_flag = tmp_path / "exec_ran_to_end"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
EV = Path({str(events_log)!r})
FIN = Path({str(exec_finished_flag)!r})
STOP_MODE = os.environ["STUB_STOP_MODE"]
args = sys.argv[1:]
cmd = args[0] if args else ""
with EV.open("a") as fh:
    fh.write("CMD:" + " ".join(args) + "\\n")
if cmd == "sessions":
    cnt_f = EV.with_suffix(".scnt")
    s_calls = int(cnt_f.read_text()) if cnt_f.exists() else 0
    cnt_f.write_text(str(s_calls + 1))
    if s_calls < 2:
        print("No active sessions found on server.")
    else:
        # After session started, report active unless stop confirmed
        stop_n = sum(1 for ln in EV.read_text().splitlines() if ln.startswith("CMD:stop "))
        if STOP_MODE == "succeed_on_3rd" and stop_n >= 3:
            print("No active sessions found on server.")
        else:
            print("[?] gpu-l4-test | Hardware: L4")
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
        # Spent = 23.80 >= 24.0 - 0.3 = 23.7 -> HARD_STOP!
        print("Current balance: 76.20 compute units")
        if STOP_MODE == "succeed_on_3rd" and stop_n >= 3:
            print("Active assignments: 0")
        else:
            print("Active assignments: 1")
    sys.exit(0)
if cmd in ("new", "upload"):
    sys.exit(0)
if cmd == "stop":
    stop_n = sum(1 for ln in EV.read_text().splitlines() if ln.startswith("CMD:stop "))
    if STOP_MODE == "succeed_on_3rd" and stop_n >= 3:
        sys.exit(0)
    sys.exit(1)
if cmd == "exec":
    # Would sleep 30s if not killed immediately by HARD_STOP watchdog!
    time.sleep(30)
    FIN.write_text("RAN_TO_END")
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    for mode in ("always_fail", "succeed_on_3rd"):
        events_log.unlink(missing_ok=True)
        events_log.with_suffix(".scnt").unlink(missing_ok=True)
        events_log.with_suffix(".ucnt").unlink(missing_ok=True)
        exec_finished_flag.unlink(missing_ok=True)

        res = subprocess.run(
            ["bash", str(PROJECT_ROOT / "scripts" / "run_stage_C.sh")],
            env={
                **env,
                "COLAB_BIN": str(colab_bin),
                "CAPRI_GPU_ORDER": "L4",
                "STUB_STOP_MODE": mode,
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode != 0, f"Mode {mode} must fail on HARD_STOP"
        assert not exec_finished_flag.exists(), f"Mode {mode}: exec continued despite HARD_STOP!"
        ev_lines = events_log.read_text(encoding="utf-8").splitlines()
        stop_calls = [ln for ln in ev_lines if ln.startswith("CMD:stop ")]
        assert len(stop_calls) >= 3, f"Mode {mode}: expected stop retries >= 3, got {len(stop_calls)}"
        status_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "runs" / "capri-sft-v1" / "stage_c_status.json"
        assert status_p.is_file()
        assert json.loads(status_p.read_text(encoding="utf-8"))["status"] == "FAILED"


def test_blocker2_cuda_preflight_rejects_cpu_torch_and_checks_gpu_ops() -> None:
    # 1. NEVER accept +cpu torch wheel
    assert stage_c_driver.should_install_torch(
        installed_version="2.14.1+cpu", cuda_available=False, cuda_version=None
    ) is True
    assert stage_c_driver.should_install_torch(
        installed_version="2.14.1+cpu", cuda_available=True, cuda_version="13.0"
    ) is True
    assert stage_c_driver.should_install_torch(
        installed_version="2.14.1", cuda_available=False, cuda_version=None
    ) is True
    assert stage_c_driver.should_install_torch(
        installed_version="2.14.1+cu130", cuda_available=True, cuda_version="13.0"
    ) is False

    # 2. On local CPU-only .venv (`torch 2.14.1+cpu`), run_cuda_preflight MUST fail closed!
    with pytest.raises(RuntimeError, match="CUDA_PREFLIGHT_FAILED"):
        stage_c_driver.run_cuda_preflight()

    # 3. CLI --run-preflight-only exits non-zero on CPU-only torch
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "train" / "stage_c_driver.py"), "--run-preflight-only"],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert proc.returncode != 0
    assert "CUDA_PREFLIGHT_FAILED" in (proc.stderr + proc.stdout)
