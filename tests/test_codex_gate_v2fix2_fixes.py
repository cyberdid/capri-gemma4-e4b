"""Red->green tests for all 5 Codex NO-GO findings in codex_gate_V2fix2.md.

All tests run strictly inside pytest `tmp_path` (HOME, TMPDIR, GIT_CONFIG_GLOBAL isolated;
zero writes outside `tmp_path`; zero real Colab/network/GPU calls).

1. Authoritative attempt-specific tier status only; stale canonical FAILED ignored even if
   pre-launch GCS read fails; launcher publishes canonical status AFTER stop + GGUF verify.
2. Independent stop handle (endpoint captured after allocation); when 401/404 removes local
   session record so `colab stop -s` says "not found", launcher unassigns via
   `colab_cli.common.state.client.unassign(endpoint)` and confirms `Active assignments: 0`.
3. Resilient GCS monitoring: single/transient GCS read errors after log seen (and past 30m
   startup window) retain last good generation/mtime and do not kill healthy run; default
   log-stale threshold is 25m (1500s); PID probe detects real Linux zombie (`Z`) processes.
4. Monotonic deadline bounds sleeps & RPCs and rejects late terminal status; stop + confirm
   `Active assignments: 0` strictly precedes FAILED publish on stall/timeout; post-stop GGUF
   read is timeout-bounded; zero/negative timeout overrides fail closed immediately.
5. Single captured git commit resolves config, manifest, driver, and repo tarball; staging
   uses attempt-local directory and never overwrites `JOB_DIR/capri_repo_C.tar.gz` (autoresearch).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts" / "run_stage_C.sh"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_env(tmp_path: Path) -> dict[str, str]:
    return {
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


def _make_clean_git_repo(tmp_path: Path, repo_dir: Path, fake_gcs: Path) -> tuple[str, Path, Path]:
    """Create a clean git repo with sft_v2.json, matching stage_B_v2_manifest.json, and driver."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "train").mkdir(parents=True, exist_ok=True)
    (repo_dir / "configs").mkdir(parents=True, exist_ok=True)
    (repo_dir / "manifests").mkdir(parents=True, exist_ok=True)

    gcs_data = fake_gcs / "bucket" / "capri-gemma4-e4b" / "data" / "stage_B_v2" / "final"
    gcs_data.mkdir(parents=True, exist_ok=True)
    tr = gcs_data / "train.jsonl"
    va = gcs_data / "val.jsonl"
    tr.write_text('{"id":"tr1"}\n', encoding="utf-8")
    va.write_text('{"id":"va1"}\n', encoding="utf-8")

    (repo_dir / "train" / "stage_c_driver.py").write_text(
        "# clean HEAD stage_c_driver v2_fix3\nprint('OK')\n",
        encoding="utf-8",
    )
    (repo_dir / "configs" / "sft_v2.json").write_text(
        (REPO_ROOT / "configs" / "sft_v2.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    manifest_p = repo_dir / "manifests" / "stage_B_v2_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "stage": "stage_B_v2_final",
                "thresholds": {"passed": True, "failures": []},
                "files": {
                    "train.jsonl": {"sha256": _sha256_file(tr), "lines": 1},
                    "val.jsonl": {"sha256": _sha256_file(va), "lines": 1},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (repo_dir / "README.md").write_text("clean repo fixture\n", encoding="utf-8")

    env_git = _git_env(tmp_path)
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), env=env_git, check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), env=env_git, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo_dir), env=env_git, check=True)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), env=env_git, text=True
    ).strip()
    return commit, tr, va


def _base_env(
    tmp_path: Path,
    *,
    repo_dir: Path,
    job_dir: Path,
    bin_dir: Path,
    colab_bin: Path,
) -> dict[str, str]:
    sa_key = job_dir / "sa-key.json"
    sa_key.write_text("{}", encoding="utf-8")
    return {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "COLAB_BIN": str(colab_bin),
        "CAPRI_REPO_ROOT": str(repo_dir),
        "CAPRI_CONFIG": "configs/sft_v2.json",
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
        "CAPRI_STAGE_C_STARTUP_STALL_SEC": "10",
        "CAPRI_STAGE_C_LOG_STALE_SEC": "1500",
    }


def _write_exec(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


# ---------------------------------------------------------------------------
# 1. Authoritative tier status only + launcher publishes canonical AFTER stop+verify
# ---------------------------------------------------------------------------


def test_1_authoritative_tier_status_ignores_stale_canonical_failed_and_publishes_after_verify(
    tmp_path: Path,
) -> None:
    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    repo_dir = tmp_path / "repo"
    for d in (fake_gcs, job_dir, bin_dir):
        d.mkdir(parents=True, exist_ok=True)
    _make_clean_git_repo(tmp_path, repo_dir, fake_gcs)

    # Pre-seed a STALE canonical FAILED status from an earlier aborted attempt!
    canonical_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "runs" / "capri-sft-v2" / "stage_c_status.json"
    canonical_p.parent.mkdir(parents=True, exist_ok=True)
    canonical_p.write_text(
        json.dumps({"status": "FAILED", "exit_code": 1, "reason": "stale_previous_attempt"}),
        encoding="utf-8",
    )

    events_log = tmp_path / "events.log"
    cat_canon_cnt = tmp_path / "cat_canon.cnt"

    # Stub gcloud: fails FIRST read of canonical status (reproducing pre-launch timeout!),
    # logs all cp/cat events so we can verify exact ordering (stop -> gguf verify -> canonical cp).
    _write_exec(
        bin_dir / "gcloud",
        f"""#!/usr/bin/env python3
import datetime, shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
EV = Path({str(events_log)!r})
CNT = Path({str(cat_canon_cnt)!r})
args = sys.argv[1:]
def to_path(uri):
    assert uri.startswith("gs://"), uri
    return ROOT / uri[5:]
if args[:2] == ["storage", "cat"]:
    uri = args[2]
    with EV.open("a") as fh:
        fh.write(f"GCLOUD:cat:{{uri}}\\n")
    if uri.endswith("/stage_c_status.json"):
        n = int(CNT.read_text()) if CNT.exists() else 0
        CNT.write_text(str(n + 1))
        if n == 0:
            # Simulate pre-launch RPC failure!
            sys.exit(124)
    p = to_path(uri)
    if not p.is_file():
        sys.exit(1)
    sys.stdout.buffer.write(p.read_bytes())
    sys.exit(0)
if args[:2] == ["storage", "cp"]:
    src, dst = args[2], args[3]
    with EV.open("a") as fh:
        fh.write(f"GCLOUD:cp:{{dst}}\\n")
    p_dst = to_path(dst) if dst.startswith("gs://") else Path(dst)
    p_src = to_path(src) if src.startswith("gs://") else Path(src)
    p_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_src, p_dst)
    sys.exit(0)
if args[:2] == ["storage", "ls"]:
    uri = args[-1]
    p = to_path(uri)
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    st = p.stat()
    ts = datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{{st.st_size:10d}}  {{ts}}  {{uri}}#1001")
    sys.exit(0)
sys.exit(0)
""",
    )

    # Stub colab: driver writes ONLY tier status (DONE) after 1 poll (never touches canonical!),
    # plus valid GGUF export.
    tier_uri_file = tmp_path / "tier_uri.txt"
    probe_cnt = tmp_path / "probe.cnt"
    colab_bin = bin_dir / "colab"
    _write_exec(
        colab_bin,
        f"""#!/usr/bin/env python3
import hashlib, json, re, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
EV = Path({str(events_log)!r})
TUF = Path({str(tier_uri_file)!r})
PCNT = Path({str(probe_cnt)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with EV.open("a") as fh:
    fh.write(f"COLAB:{{cmd}}\\n")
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
    txt = Path(args[args.index("--file") + 1]).read_text(encoding="utf-8")
    if "STAGE_C_DRIVER_LAUNCHED" in txt:
        m = re.search(r'"--status-gcs-uri",\\s*\\x27([^\\x27]+)\\x27', txt)
        assert m, txt
        TUF.write_text(m.group(1), encoding="utf-8")
        log_p = ROOT / "bucket" / "capri-gemma4-e4b" / "logs" / "capri-sft-v2.log"
        log_p.parent.mkdir(parents=True, exist_ok=True)
        log_p.write_text("fresh driver log line 1\\n", encoding="utf-8")
        print("STAGE_C_DRIVER_LAUNCHED pid=7777")
        sys.exit(0)
    # On 1st probe: write ONLY attempt-specific tier DONE + GGUF (leave canonical STALE FAILED!)
    tier_uri = TUF.read_text(encoding="utf-8").strip()
    tier_p = ROOT / tier_uri[5:]
    tier_p.parent.mkdir(parents=True, exist_ok=True)
    tier_p.write_text(json.dumps({{"status": "DONE", "exit_code": 0, "best_eval_loss": 0.42}}), encoding="utf-8")
    exp_dir = ROOT / "bucket" / "capri-gemma4-e4b" / "exports" / "capri-sft-v2"
    exp_dir.mkdir(parents=True, exist_ok=True)
    gguf = exp_dir / "capri-sft-v2-q4_k_m.gguf"
    gguf.write_bytes(b"VALID_GGUF_V2_BYTES")
    h = hashlib.sha256(gguf.read_bytes()).hexdigest()
    (exp_dir / "SHA256SUMS").write_text(f"{{h}}  capri-sft-v2-q4_k_m.gguf\\n", encoding="utf-8")
    print("STAGE_C_PROBE=ALIVE pid=7777")
    sys.exit(0)
sys.exit(0)
""",
    )

    env = _base_env(tmp_path, repo_dir=repo_dir, job_dir=job_dir, bin_dir=bin_dir, colab_bin=colab_bin)
    res = subprocess.run(["bash", str(LAUNCHER)], env=env, capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, f"Stale canonical FAILED must be ignored!\n{res.stdout}\n{res.stderr}"
    assert "STAGE C SUCCESSFULLY VERIFIED" in res.stdout

    # Canonical status MUST have been updated by the launcher AFTER stop + GGUF verification!
    canon_obj = json.loads(canonical_p.read_text(encoding="utf-8"))
    assert canon_obj["status"] == "DONE", canon_obj
    assert canon_obj["exit_code"] == 0, canon_obj
    assert canon_obj.get("best_eval_loss") == 0.42, canon_obj

    ev_lines = events_log.read_text(encoding="utf-8").splitlines()
    stop_idx = next(i for i, ln in enumerate(ev_lines) if ln == "COLAB:stop")
    gguf_idx = next(i for i, ln in enumerate(ev_lines) if ln.endswith(".gguf"))
    canon_cp_idx = next(i for i, ln in enumerate(ev_lines) if ln.startswith("GCLOUD:cp:") and ln.endswith("/stage_c_status.json"))
    assert stop_idx < gguf_idx < canon_cp_idx, f"Expected stop < gguf_verify < canonical_cp, got {ev_lines}"


# ---------------------------------------------------------------------------
# 2. Independent endpoint handle unassigns when 401/404 removes local session
# ---------------------------------------------------------------------------


def test_2_independent_endpoint_handle_unassigns_when_colab_stop_loses_local_session(
    tmp_path: Path,
) -> None:
    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    repo_dir = tmp_path / "repo"
    pylibs = tmp_path / "pylibs"
    for d in (fake_gcs, job_dir, bin_dir, pylibs / "colab_cli"):
        d.mkdir(parents=True, exist_ok=True)
    _make_clean_git_repo(tmp_path, repo_dir, fake_gcs)

    state_file = tmp_path / "server_state.json"
    state_file.write_text(json.dumps({"active": False, "local_known": False, "endpoint": "m-s-ep-401404", "unassigned": []}))

    # Real mock `colab_cli.common.state.client.unassign(endpoint)` on PYTHONPATH!
    (pylibs / "colab_cli" / "__init__.py").write_text("", encoding="utf-8")
    (pylibs / "colab_cli" / "common.py").write_text(
        f"""import json
from pathlib import Path

STATE_P = Path({str(state_file)!r})

class _Assignment:
    def __init__(self, endpoint):
        self.endpoint = endpoint

class _Client:
    def list_assignments(self):
        st = json.loads(STATE_P.read_text())
        return [_Assignment(st["endpoint"])] if st["active"] else []

    def unassign(self, endpoint: str):
        st = json.loads(STATE_P.read_text())
        st["unassigned"].append(endpoint)
        if endpoint == st["endpoint"]:
            st["active"] = False
            st["local_known"] = False
        STATE_P.write_text(json.dumps(st))

class _State:
    client = _Client()

state = _State()
""",
        encoding="utf-8",
    )

    _write_exec(
        bin_dir / "gcloud",
        f"""#!/usr/bin/env python3
import datetime, shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
args = sys.argv[1:]
def to_path(uri):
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
    print("ERROR: matched no objects", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
""",
    )

    colab_bin = bin_dir / "colab"
    _write_exec(
        colab_bin,
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
STATE_P = Path({str(state_file)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
st = json.loads(STATE_P.read_text())
if cmd == "sessions":
    if not st["active"]:
        print("[colab] No active sessions found on server.")
    elif st["local_known"]:
        print(f"[capri-stage-C-v2-l4] {{st['endpoint']}} | Hardware: L4 | Shape: STANDARD | Variant: GPU")
    else:
        print(f"[?] {{st['endpoint']}} | Hardware: L4 | Shape: STANDARD | Variant: GPU")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 100.00 compute units")
    print(f"Active assignments: {{1 if st['active'] else 0}}")
    sys.exit(0)
if cmd == "new":
    st["active"] = True
    st["local_known"] = True
    STATE_P.write_text(json.dumps(st))
    print("[colab] Session READY.")
    sys.exit(0)
if cmd == "upload":
    sys.exit(0)
if cmd == "exec":
    txt = Path(args[args.index("--file") + 1]).read_text(encoding="utf-8")
    if "STAGE_C_DRIVER_LAUNCHED" in txt:
        print("STAGE_C_DRIVER_LAUNCHED pid=5555")
        sys.exit(0)
    # Probe hits 401/404 -> colab-cli 0.8.0 deletes local session record while server assignment stays active!
    st["local_known"] = False
    STATE_P.write_text(json.dumps(st))
    print("HTTP 401 Unauthorized — pruned local session", file=sys.stderr)
    sys.exit(1)
if cmd == "stop":
    # Mirrors colab-cli 0.8.0: if local session record was deleted, prints "not found" and does NOT unassign!
    if st["local_known"]:
        st["active"] = False
        st["local_known"] = False
        STATE_P.write_text(json.dumps(st))
        print("[colab] Session terminated.")
    else:
        print("[colab] Session 'capri-stage-C-v2-l4' not found.")
    sys.exit(0)
sys.exit(0)
""",
    )

    env = _base_env(tmp_path, repo_dir=repo_dir, job_dir=job_dir, bin_dir=bin_dir, colab_bin=colab_bin)
    env["PYTHONPATH"] = f"{pylibs}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")
    env["CAPRI_STAGE_C_STARTUP_STALL_SEC"] = "3"
    env["CAPRI_STAGE_C_MONITOR_POLL_SEC"] = "1"

    res = subprocess.run(["bash", str(LAUNCHER)], env=env, capture_output=True, text=True, timeout=25)
    assert res.returncode != 0  # stalled cleanly
    st = json.loads(state_file.read_text(encoding="utf-8"))
    assert "m-s-ep-401404" in st["unassigned"], f"Expected fallback state.client.unassign(endpoint), got {st}\n{res.stdout}\n{res.stderr}"
    assert st["active"] is False, f"Server assignment must be released!\n{res.stdout}\n{res.stderr}"
    assert "stop_confirmation_failed" not in (res.stdout + res.stderr)
    assert "Active assignments: 0" in (res.stdout + res.stderr)


# ---------------------------------------------------------------------------
# 3. Resilient GCS monitoring (survives transient errors past 30m) + zombie detection
# ---------------------------------------------------------------------------


def test_3_resilient_gcs_monitoring_and_real_zombie_probe_detection(tmp_path: Path) -> None:
    # 3a. Default log-stale threshold MUST be 1500s (25 minutes)
    launcher_src = LAUNCHER.read_text(encoding="utf-8")
    assert "STAGE_C_LOG_STALE_SEC:-1500" in launcher_src, "Default log-stale threshold must be 25 min (1500s)"

    # 3b. Real Linux zombie process detection in the embedded PROBE_SCRIPT
    m = re.search(r"cat > \"\$\{PROBE_SCRIPT\}\" <<'PYEOF'\n(.*?)\nPYEOF", launcher_src, re.DOTALL)
    assert m, "Could not locate embedded PROBE_SCRIPT in run_stage_C.sh"
    probe_code = m.group(1)
    # Spawn a real child that exits immediately; do NOT reap yet -> genuine Linux OS zombie ('Z')!
    zombie_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        # Wait briefly until kernel transitions child to zombie ('Z')
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            stat_p = Path(f"/proc/{zombie_proc.pid}/stat")
            if stat_p.is_file() and ") Z " in stat_p.read_text(encoding="utf-8", errors="ignore"):
                break
            time.sleep(0.05)
        pid_file = tmp_path / "driver.pid"
        out_file = tmp_path / "driver.out"
        pid_file.write_text(f"{zombie_proc.pid}\n", encoding="utf-8")
        out_file.write_text("last line\n", encoding="utf-8")
        adapted_probe = probe_code.replace("/content/stage_c_driver.pid", str(pid_file)).replace(
            "/content/stage_c_driver.out", str(out_file)
        )
        probe_res = subprocess.run(
            [sys.executable, "-c", adapted_probe],
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert probe_res.returncode == 0, probe_res.stderr
        assert "STAGE_C_PROBE=EXITED" in probe_res.stdout, (
            f"Probe MUST detect Linux zombie process as EXITED, got: {probe_res.stdout!r}"
        )
    finally:
        zombie_proc.wait(timeout=5)

    # 3c. Transient GCS ls errors AFTER log was seen and PAST startup_stall window must NOT kill run!
    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    repo_dir = tmp_path / "repo"
    for d in (fake_gcs, job_dir, bin_dir):
        d.mkdir(parents=True, exist_ok=True)
    _make_clean_git_repo(tmp_path, repo_dir, fake_gcs)

    ls_cnt = tmp_path / "ls.cnt"
    tier_uri_file = tmp_path / "tier_uri.txt"
    _write_exec(
        bin_dir / "gcloud",
        f"""#!/usr/bin/env python3
import datetime, hashlib, json, shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
LSC = Path({str(ls_cnt)!r})
TUF = Path({str(tier_uri_file)!r})
args = sys.argv[1:]
def to_path(uri):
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
    uri = args[-1]
    n = int(LSC.read_text()) if LSC.exists() else 0
    LSC.write_text(str(n + 1))
    # n=0: pre-launch (MISSING), n=1: first poll (OK fresh log), n=2,3: transient 503 errors PAST startup_stall!
    # n>=4: recovered with fresh gen + tier DONE!
    if n == 0:
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    if n in (2, 3):
        print("ERROR: 503 Service Unavailable transient GCS RPC error", file=sys.stderr)
        sys.exit(1)
    p = to_path(uri)
    if n >= 4:
        p.write_text("fresh log update after transient gcs glitch\\n", encoding="utf-8")
        tier_uri = TUF.read_text(encoding="utf-8").strip()
        tp = to_path(tier_uri)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(json.dumps({{"status": "DONE", "exit_code": 0}}))
        exp_dir = ROOT / "bucket" / "capri-gemma4-e4b" / "exports" / "capri-sft-v2"
        exp_dir.mkdir(parents=True, exist_ok=True)
        gguf = exp_dir / "capri-sft-v2-q4_k_m.gguf"
        gguf.write_bytes(b"HEALTHY_GGUF")
        h = hashlib.sha256(gguf.read_bytes()).hexdigest()
        (exp_dir / "SHA256SUMS").write_text(f"{{h}}  capri-sft-v2-q4_k_m.gguf\\n")
    st = p.stat()
    ts = datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{{st.st_size:10d}}  {{ts}}  {{uri}}#{{1000 + n}}")
    sys.exit(0)
sys.exit(0)
""",
    )

    colab_bin = bin_dir / "colab"
    _write_exec(
        colab_bin,
        f"""#!/usr/bin/env python3
import re, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
TUF = Path({str(tier_uri_file)!r})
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
    txt = Path(args[args.index("--file") + 1]).read_text(encoding="utf-8")
    if "STAGE_C_DRIVER_LAUNCHED" in txt:
        m = re.search(r'"--status-gcs-uri",\\s*\\x27([^\\x27]+)\\x27', txt)
        TUF.write_text(m.group(1), encoding="utf-8")
        log_p = ROOT / "bucket" / "capri-gemma4-e4b" / "logs" / "capri-sft-v2.log"
        log_p.parent.mkdir(parents=True, exist_ok=True)
        log_p.write_text("initial fresh log\\n", encoding="utf-8")
        print("STAGE_C_DRIVER_LAUNCHED pid=8888")
        sys.exit(0)
    print("STAGE_C_PROBE=ALIVE pid=8888")
    sys.exit(0)
sys.exit(0)
""",
    )

    env = _base_env(tmp_path, repo_dir=repo_dir, job_dir=job_dir, bin_dir=bin_dir, colab_bin=colab_bin)
    env["CAPRI_STAGE_C_STARTUP_STALL_SEC"] = "1"  # Guaranteed exceeded by poll 2/3!
    env["CAPRI_STAGE_C_MONITOR_POLL_SEC"] = "1"
    res = subprocess.run(["bash", str(LAUNCHER)], env=env, capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, f"Transient GCS errors after log seen killed healthy run!\n{res.stdout}\n{res.stderr}"
    assert "STAGE C SUCCESSFULLY VERIFIED" in res.stdout


# ---------------------------------------------------------------------------
# 4. Monotonic deadline, stop BEFORE publish FAILED, bounded GGUF read, reject <=0 timeouts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_var,bad_val",
    [
        ("CAPRI_COLAB_LAUNCH_TIMEOUT_SEC", "0"),
        ("CAPRI_COLAB_RPC_TIMEOUT_SEC", "0"),
        ("CAPRI_GCLOUD_RPC_TIMEOUT_SEC", "-5"),
        ("CAPRI_STAGE_C_LOG_STALE_SEC", "0"),
        ("CAPRI_WALL_TIMEOUT_SEC", "0"),
        ("CAPRI_GCS_ARTIFACT_READ_TIMEOUT_SEC", "0"),
    ],
)
def test_4a_zero_or_negative_timeout_overrides_fail_closed(
    tmp_path: Path, bad_var: str, bad_val: str
) -> None:
    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    repo_dir = tmp_path / "repo"
    for d in (fake_gcs, job_dir, bin_dir):
        d.mkdir(parents=True, exist_ok=True)
    _make_clean_git_repo(tmp_path, repo_dir, fake_gcs)

    _write_exec(bin_dir / "gcloud", "#!/usr/bin/env bash\necho SHOULD_NOT_RUN_GCLOUD >&2\nexit 98\n")
    colab_bin = bin_dir / "colab"
    _write_exec(colab_bin, "#!/usr/bin/env bash\necho SHOULD_NOT_RUN >&2\nexit 99\n")
    env = _base_env(tmp_path, repo_dir=repo_dir, job_dir=job_dir, bin_dir=bin_dir, colab_bin=colab_bin)
    env[bad_var] = bad_val
    res = subprocess.run(["bash", str(LAUNCHER)], env=env, capture_output=True, text=True, timeout=15)
    assert res.returncode != 0, f"{bad_var}={bad_val} must be rejected!"
    assert "SHOULD_NOT_RUN" not in res.stderr
    assert "SHOULD_NOT_RUN_GCLOUD" not in res.stderr
    assert bad_var in (res.stderr + res.stdout) or "timeout" in (res.stderr + res.stdout).lower() or "> 0" in (res.stderr + res.stdout)


def test_4b_stop_before_publish_failed_and_monotonic_deadline_bounds_sleep(tmp_path: Path) -> None:
    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    repo_dir = tmp_path / "repo"
    for d in (fake_gcs, job_dir, bin_dir):
        d.mkdir(parents=True, exist_ok=True)
    _make_clean_git_repo(tmp_path, repo_dir, fake_gcs)

    events_log = tmp_path / "events.log"
    _write_exec(
        bin_dir / "gcloud",
        f"""#!/usr/bin/env python3
import datetime, shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
EV = Path({str(events_log)!r})
args = sys.argv[1:]
def to_path(uri):
    return ROOT / uri[5:]
if args[:2] == ["storage", "cat"]:
    p = to_path(args[2])
    if not p.is_file():
        sys.exit(1)
    sys.stdout.buffer.write(p.read_bytes())
    sys.exit(0)
if args[:2] == ["storage", "cp"]:
    src, dst = args[2], args[3]
    with EV.open("a") as fh:
        fh.write(f"GCLOUD:cp:{{dst}}\\n")
    p_dst = to_path(dst) if dst.startswith("gs://") else Path(dst)
    p_src = to_path(src) if src.startswith("gs://") else Path(src)
    p_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_src, p_dst)
    sys.exit(0)
if args[:2] == ["storage", "ls"]:
    uri = args[-1]
    p = to_path(uri)
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    st = p.stat()
    ts = datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{{st.st_size:10d}}  {{ts}}  {{uri}}#1001")
    sys.exit(0)
sys.exit(0)
""",
    )

    colab_bin = bin_dir / "colab"
    _write_exec(
        colab_bin,
        f"""#!/usr/bin/env python3
import sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
EV = Path({str(events_log)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with EV.open("a") as fh:
    fh.write(f"COLAB:{{cmd}}\\n")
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
    txt = Path(args[args.index("--file") + 1]).read_text(encoding="utf-8")
    if "STAGE_C_DRIVER_LAUNCHED" in txt:
        log_p = ROOT / "bucket" / "capri-gemma4-e4b" / "logs" / "capri-sft-v2.log"
        log_p.parent.mkdir(parents=True, exist_ok=True)
        log_p.write_text("alive log\\n", encoding="utf-8")
        print("STAGE_C_DRIVER_LAUNCHED pid=3333")
        sys.exit(0)
    print("STAGE_C_PROBE=ALIVE pid=3333")
    sys.exit(0)
sys.exit(0)
""",
    )

    # Set WALL_TIMEOUT_SEC=3 while POLL_SEC=60 -> monotonic deadline MUST cut sleep short!
    env = _base_env(tmp_path, repo_dir=repo_dir, job_dir=job_dir, bin_dir=bin_dir, colab_bin=colab_bin)
    env["CAPRI_WALL_TIMEOUT_SEC"] = "3"
    env["CAPRI_STAGE_C_MONITOR_POLL_SEC"] = "60"
    env["CAPRI_STAGE_C_STARTUP_STALL_SEC"] = "600"

    t0 = time.monotonic()
    res = subprocess.run(["bash", str(LAUNCHER)], env=env, capture_output=True, text=True, timeout=15)
    elapsed = time.monotonic() - t0
    assert res.returncode != 0
    assert elapsed < 10.0, f"Poll sleep overran monotonic wall deadline ({elapsed:.1f}s)!"

    ev_lines = events_log.read_text(encoding="utf-8").splitlines()
    stop_idx = next(i for i, ln in enumerate(ev_lines) if ln == "COLAB:stop")
    cp_idx = next(i for i, ln in enumerate(ev_lines) if ln.startswith("GCLOUD:cp:") and ln.endswith("/stage_c_status.json"))
    assert stop_idx < cp_idx, f"Session stop MUST happen BEFORE publishing FAILED status! events={ev_lines}"


def test_4c_post_stop_gguf_verification_is_timeout_bounded(tmp_path: Path) -> None:
    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    repo_dir = tmp_path / "repo"
    for d in (fake_gcs, job_dir, bin_dir):
        d.mkdir(parents=True, exist_ok=True)
    _make_clean_git_repo(tmp_path, repo_dir, fake_gcs)

    _write_exec(
        bin_dir / "gcloud",
        f"""#!/usr/bin/env python3
import shutil, sys, time
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
args = sys.argv[1:]
def to_path(uri):
    return ROOT / uri[5:]
if args[:2] == ["storage", "cat"]:
    uri = args[2]
    if uri.endswith(".gguf"):
        # Hang mid-stream forever to verify bounded post-stop artifact read!
        sys.stdout.buffer.write(b"PARTIAL_GGUF")
        sys.stdout.buffer.flush()
        time.sleep(300)
        sys.exit(0)
    p = to_path(uri)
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
    )

    colab_bin = bin_dir / "colab"
    _write_exec(
        colab_bin,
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
    print("Current balance: 100.00 compute units")
    print("Active assignments: 0")
    sys.exit(0)
if cmd in ("new", "upload", "stop"):
    sys.exit(0)
if cmd == "exec":
    txt = Path(args[args.index("--file") + 1]).read_text(encoding="utf-8")
    m = re.search(r'"--status-gcs-uri",\\s*\\x27([^\\x27]+)\\x27', txt)
    tp = ROOT / m.group(1)[5:]
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(json.dumps({{"status": "DONE", "exit_code": 0}}))
    exp_dir = ROOT / "bucket" / "capri-gemma4-e4b" / "exports" / "capri-sft-v2"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "SHA256SUMS").write_text("a" * 64 + "  capri-sft-v2-q4_k_m.gguf\\n")
    print("STAGE_C_DRIVER_LAUNCHED pid=4444")
    sys.exit(0)
sys.exit(0)
""",
    )

    env = _base_env(tmp_path, repo_dir=repo_dir, job_dir=job_dir, bin_dir=bin_dir, colab_bin=colab_bin)
    env["CAPRI_GCS_ARTIFACT_READ_TIMEOUT_SEC"] = "2"
    env["CAPRI_GCLOUD_RPC_TIMEOUT_SEC"] = "2"

    t0 = time.monotonic()
    res = subprocess.run(["bash", str(LAUNCHER)], env=env, capture_output=True, text=True, timeout=15)
    elapsed = time.monotonic() - t0
    assert res.returncode != 0
    assert elapsed < 10.0, f"Post-stop GGUF verification hung for {elapsed:.1f}s!"
    assert "timed out" in (res.stdout + res.stderr).lower()


# ---------------------------------------------------------------------------
# 5. Single captured commit + attempt-local staging preserves autoresearch tarball
# ---------------------------------------------------------------------------


def test_5_single_commit_and_attempt_local_staging_preserves_ar_tarball(tmp_path: Path) -> None:
    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    repo_dir = tmp_path / "repo"
    caller_cwd = tmp_path / "caller_cwd"
    for d in (fake_gcs, job_dir, bin_dir, caller_cwd / "configs"):
        d.mkdir(parents=True, exist_ok=True)
    head_sha, _, _ = _make_clean_git_repo(tmp_path, repo_dir, fake_gcs)

    # Decoy config in caller CWD (must NEVER be read!)
    (caller_cwd / "configs" / "sft_v2.json").write_text(
        json.dumps({"run_name": "DECOY_CWD_RUN", "data_subdir": "data/DECOY_CWD"}),
        encoding="utf-8",
    )

    # Pre-existing autoresearch tarball in JOB_DIR (must NEVER be read for config OR overwritten!)
    ar_tar = job_dir / "capri_repo_C.tar.gz"
    decoy_cfg = tmp_path / "decoy_tar_cfg.json"
    decoy_cfg.write_text(json.dumps({"run_name": "DECOY_TAR_RUN", "data_subdir": "data/DECOY_TAR"}), encoding="utf-8")
    with tarfile.open(ar_tar, "w:gz") as tf:
        tf.add(decoy_cfg, arcname="configs/sft_v2.json")
    ar_tar_sha_before = _sha256_file(ar_tar)

    uploads_log = tmp_path / "uploads.log"
    _write_exec(
        bin_dir / "gcloud",
        f"""#!/usr/bin/env python3
import shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
args = sys.argv[1:]
def to_path(uri):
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
    )

    colab_bin = bin_dir / "colab"
    _write_exec(
        colab_bin,
        f"""#!/usr/bin/env python3
import hashlib, json, re, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
ULOG = Path({str(uploads_log)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 100.00 compute units")
    print("Active assignments: 0")
    sys.exit(0)
if cmd in ("new", "stop"):
    sys.exit(0)
if cmd == "upload":
    # args: upload --session <sess> <src> <dst>
    src_p, dst_p = args[-2], args[-1]
    with ULOG.open("a") as fh:
        fh.write(f"{{src_p}}=>{{dst_p}}\\n")
    sys.exit(0)
if cmd == "exec":
    txt = Path(args[args.index("--file") + 1]).read_text(encoding="utf-8")
    m = re.search(r'"--status-gcs-uri",\\s*\\x27([^\\x27]+)\\x27', txt)
    tp = ROOT / m.group(1)[5:]
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(json.dumps({{"status": "DONE", "exit_code": 0}}))
    exp_dir = ROOT / "bucket" / "capri-gemma4-e4b" / "exports" / "capri-sft-v2"
    exp_dir.mkdir(parents=True, exist_ok=True)
    gguf = exp_dir / "capri-sft-v2-q4_k_m.gguf"
    gguf.write_bytes(b"OK_GGUF")
    h = hashlib.sha256(gguf.read_bytes()).hexdigest()
    (exp_dir / "SHA256SUMS").write_text(f"{{h}}  capri-sft-v2-q4_k_m.gguf\\n")
    print("STAGE_C_DRIVER_LAUNCHED pid=6666")
    sys.exit(0)
sys.exit(0)
""",
    )

    env = _base_env(tmp_path, repo_dir=repo_dir, job_dir=job_dir, bin_dir=bin_dir, colab_bin=colab_bin)
    # Run from caller_cwd containing decoy config!
    res = subprocess.run(
        ["bash", str(LAUNCHER)],
        env=env,
        cwd=str(caller_cwd),
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert res.returncode == 0, f"Expected clean run using HEAD config/manifest/driver:\n{res.stdout}\n{res.stderr}"
    assert "DECOY_CWD_RUN" not in (res.stdout + res.stderr)
    assert "DECOY_TAR_RUN" not in (res.stdout + res.stderr)
    assert head_sha in res.stdout

    # Autoresearch shared tarball MUST NOT be overwritten!
    assert _sha256_file(ar_tar) == ar_tar_sha_before, "Stage C overwrote shared JOB_DIR/capri_repo_C.tar.gz!"

    # All uploaded repo/manifest/driver artifacts must come from attempt-local staging dir!
    upload_pairs = {
        dst: src
        for src, dst in (ln.split("=>", 1) for ln in uploads_log.read_text(encoding="utf-8").splitlines())
    }
    for remote in ("/content/capri_repo_C.tar.gz", "/content/stage_c_driver.py", "/content/stage_B_manifest.json"):
        local_src = Path(upload_pairs[remote])
        assert str(job_dir / "attempts") in str(local_src), (
            f"Expected {remote} uploaded from attempt-local staging dir, got {local_src}"
        )
        assert local_src.is_file()

    # Check scripts/run_stage_C.sh does not resolve HEAD twice for archive/show
    launcher_src = LAUNCHER.read_text(encoding="utf-8")
    assert "archive --format=tar.gz HEAD" not in launcher_src
    assert "show HEAD:train/stage_c_driver.py" not in launcher_src
