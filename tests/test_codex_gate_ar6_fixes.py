"""Red->Green tests for Codex Gate AR6 fixes (float trial deadline in bash + 110/100/105 H100 budget)."""
from __future__ import annotations

import stat
import subprocess
from pathlib import Path

import pytest

from ar import colab_queue_driver

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts" / "run_stage_C.sh"
RUN_AR_SH = REPO_ROOT / "ar" / "run_autoresearch.sh"


@pytest.mark.parametrize("deadline_val", ["4200.0", "4200"])
def test_ar6_fix1_float_and_int_trial_deadline_pass_bash_to_allocation(
    tmp_path: Path,
    deadline_val: str,
) -> None:
    """Real bash execution of `scripts/run_stage_C.sh` with CAPRI_AR_TRIAL_DEADLINE_SEC='4200.0'
    and '4200' MUST NOT crash on bash arithmetic and MUST reach `colab new` allocation!
    """
    from tests.test_codex_gate_ar0_fixes import _setup_ar_launcher_env

    _, _, bin_dir, env = _setup_ar_launcher_env(tmp_path)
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
    print("Current balance: 150.00 compute units")
    print("Active assignments: 0")
    sys.exit(0)
if cmd == "new":
    sys.exit(0)
if cmd == "exec":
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
            "CAPRI_GPU_ORDER": "L4",
            "CAPRI_AR_TRIAL_DEADLINE_SEC": deadline_val,
        },
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert calls_log.is_file(), f"Launcher crashed before reaching colab! stderr={res.stderr}\nstdout={res.stdout}"
    calls = calls_log.read_text(encoding="utf-8").splitlines()
    assert any(c.startswith("new ") for c in calls), (
        f"Expected launcher to reach `colab new` for deadline={deadline_val}, calls={calls}\nstderr={res.stderr}"
    )


def test_ar6_fix2_budget_110_100_105_h100_8x30min_plus_5min_allows_trial_9(tmp_path: Path) -> None:
    """With Round 1 defaults (110/100/105 CU), H100 after 8 trials x 30 min + 5 min bootstrap
    (245 min = 4.0833h, 49.0 CU actual @ 12 CU/hr, 53.08 CU forecast @ 13 CU/hr, 6.5 CU/trial):
    1. `run_autoresearch.sh` defaults are 110 / 100 / 105 CU;
    2. `check_pre_trial_budget` ALLOWS trial 9 (60.08 <= 100.0);
    3. Real launcher watchdog on H100 @ 12 CU/hr at 49.0 CU spent stays status=OK (no stop!).
    """
    from tests.test_codex_gate_ar0_fixes import _setup_ar_launcher_env

    ar_sh = RUN_AR_SH.read_text(encoding="utf-8")
    assert "CAPRI_BUDGET_LIMIT_CU:-110" in ar_sh
    assert "CAPRI_GRACEFUL_STOP_CU:-100" in ar_sh
    assert "CAPRI_HARD_STOP_CU:-105" in ar_sh
    assert colab_queue_driver.DEFAULT_BUDGET_LIMIT_CU == pytest.approx(110.0)
    assert colab_queue_driver.DEFAULT_GRACEFUL_STOP_CU == pytest.approx(100.0)

    # Exact Codex pre-trial forecast calculation for trial 9 on H100:
    elapsed_hr = (8 * 30.0 + 5.0) / 60.0  # 245 min = 4.083333... hr
    cu_rate = colab_queue_driver.estimate_cu_rate_for_gpu("NVIDIA H100 80GB HBM3")  # 13.0
    est_spent = elapsed_hr * cu_rate  # 53.0833 CU
    next_trial_cu = 0.5 * cu_rate  # 6.50 CU (30-min observed trial)
    allowed, ceiling, proj = colab_queue_driver.check_pre_trial_budget(
        est_cu_spent=est_spent,
        est_next_trial_cu=next_trial_cu,
        stop_reserve_cu=0.5,
        budget_limit_cu=colab_queue_driver.DEFAULT_BUDGET_LIMIT_CU,
        graceful_stop_cu=colab_queue_driver.DEFAULT_GRACEFUL_STOP_CU,
    )
    assert proj == pytest.approx(60.0833, abs=0.01)
    assert ceiling == pytest.approx(100.0)
    assert allowed is True, f"Trial 9 MUST NOT be blocked on H100! proj={proj}, ceiling={ceiling}"

    # Real launcher + watchdog on H100 with 110/100/105 CU at 49.0 CU actual spent (12 CU/hr x 245 min)
    _, _, bin_dir, env = _setup_ar_launcher_env(tmp_path)
    calls_log = tmp_path / "colab_calls.log"
    stop_uploaded = tmp_path / "stop_uploaded"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import sys, time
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
        print("Current balance: 150.00 compute units")
        print("Active assignments: 0")
    else:
        # 245 min @ 12 CU/hr = 49.00 CU spent -> balance 101.00
        print("Current balance: 101.00 compute units")
        print("Active assignments: 1")
    sys.exit(0)
if cmd == "upload":
    if "/content/STAGE_C_STOP_FOR_EXPORT" in args:
        STOP_UP.write_text("STOP")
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
            "CAPRI_BUDGET_LIMIT_CU": "110.0",
            "CAPRI_GRACEFUL_STOP_CU": "100.0",
            "CAPRI_HARD_STOP_CU": "105.0",
            "CAPRI_RATE_ELAPSED_SIM_SEC": str(245 * 60),
        },
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert not stop_uploaded.exists(), f"Watchdog stopped H100 at 49.0/110.0 CU!\n{r_h100.stdout}\n{r_h100.stderr}"
    assert "HARD_STOP" not in (r_h100.stdout + r_h100.stderr)
    assert "status=OK" in (r_h100.stdout + r_h100.stderr), f"Expected watchdog status=OK!\n{r_h100.stdout}\n{r_h100.stderr}"
