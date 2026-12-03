"""Red->green regression tests for the Codex Gate AR3 final-upload blocker.

All tests exercise real `colab_queue_driver` logic (real `run_queue_loop`, `_upload_immutable_artifact`,
`_run_gcloud`, `append_and_sync_ledger`) with a fake GCS backend and MUST FAIL on `d3f0925` before fixes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from ar import colab_queue_driver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AR_DIR = PROJECT_ROOT / "ar"
ROUND0_DIR = AR_DIR / "rounds" / "round0"
LOCAL_STAGE_B_DIR = Path("/home/cyberdid/Projects/finetune/overseer/data_B")


def _make_ok_trial_result(recipe_id: str) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "status": "OK",
        "incomplete_reason": None,
        "formula_version": "v2",
        "recipe_id": recipe_id,
        "git_commit": "e" * 40,
        "code_manifest": {"code_manifest_sha256": "f" * 64},
        "metrics": {
            "score": 0.85,
            "effective_score": 0.85,
            "disqualified": False,
            "disqualification_reasons": [],
            "eval_loss": 0.40,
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


class _FakeGCSBackend:
    """In-memory GCS emulator backing real `gcloud` subprocess calls in `_run_gcloud`."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.generations: dict[str, int] = {}
        self.cp_timeouts: list[tuple[str, float]] = []
        self.timeout_after_write_uris: set[str] = set()
        self._timed_out_once: set[str] = set()
        self.clock: dict[str, float] | None = None
        self.advance_on_cp: dict[str, float] = {}
        self.conflict_on_suffix: dict[str, bytes] = {}

    def handle_subprocess_run(
        self, cmd: list[str], *, capture_output: bool = True, text: bool = True, timeout: float = 30.0
    ) -> subprocess.CompletedProcess[Any]:
        assert cmd[0] == "gcloud"
        args = cmd[1:]

        def _ret(rc: int, out: bytes, err: str = "") -> subprocess.CompletedProcess[Any]:
            if text:
                return subprocess.CompletedProcess(cmd, rc, stdout=out.decode("utf-8", errors="replace"), stderr=err)
            return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=err.encode("utf-8"))

        if args[:2] == ["storage", "ls"]:
            prefix = args[2].rstrip("/") + "/"
            matched = sorted(u for u in self.objects if u.startswith(prefix))
            if not matched:
                return _ret(1, b"", "ERROR: matched no objects")
            return _ret(0, ("\n".join(matched) + "\n").encode("utf-8"))

        if args[:2] == ["storage", "cat"]:
            uri = args[2]
            if uri not in self.objects:
                return _ret(1, b"", "ERROR: matched no objects")
            return _ret(0, self.objects[uri])

        if args[:3] == ["storage", "objects", "describe"]:
            uri = args[3]
            if uri not in self.objects:
                return _ret(1, b"", "ERROR: matched no objects")
            gen = str(self.generations.get(uri, 1))
            return _ret(0, json.dumps({"generation": gen}).encode("utf-8"))

        if args[:2] == ["storage", "cp"]:
            gen_match: str | None = None
            clean: list[str] = []
            for tok in args[2:]:
                if tok.startswith("--if-generation-match="):
                    gen_match = tok.split("=", 1)[1]
                else:
                    clean.append(tok)
            src, dst = clean[0], clean[1]
            if src.startswith("gs://"):
                if src not in self.objects:
                    return _ret(1, b"", "ERROR: matched no objects")
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(self.objects[src])
                return _ret(0, b"")

            # Upload local -> gs://
            self.cp_timeouts.append((dst.rsplit("/", 1)[-1], float(timeout)))
            if self.clock is not None:
                for suffix, dt in self.advance_on_cp.items():
                    if dst.endswith(suffix):
                        self.clock["now"] += dt

            # Inject pre-existing conflicting bytes for conflict test
            for suffix, corrupt_bytes in self.conflict_on_suffix.items():
                if dst.endswith(suffix) and dst not in self.objects:
                    self.objects[dst] = corrupt_bytes
                    self.generations[dst] = 1

            cur_gen = str(self.generations.get(dst, 1)) if dst in self.objects else "0"
            if gen_match is not None and cur_gen != gen_match:
                return _ret(1, b"", f"ERROR: 412 PreconditionFailed: expected {gen_match}, got {cur_gen}")

            data = Path(src).read_bytes()
            self.objects[dst] = data
            self.generations[dst] = self.generations.get(dst, 0) + 1

            # Simulate client timeout AFTER GCS already committed the write!
            for pat in self.timeout_after_write_uris:
                if dst.endswith(pat) and dst not in self._timed_out_once:
                    self._timed_out_once.add(dst)
                    raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

            return _ret(0, b"")

        return _ret(0, b"")


# ---------------------------------------------------------------------------
# Item 1 & Item 2 — Status finalized ONCE before final upload; late final upload
#                   never flips status; final uploads use own fixed timeout (>= 90s)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_ar3_item1_and_2_late_final_upload_never_flips_status_and_uses_fixed_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Subprocess + supporting uploads finish at 2990s (< 3000s) -> status finalized ONCE as OK.
    Then final trial_result.json upload takes 25s (finishing at 3015s > 3000s):
    1. Final trial_result.json & ledger uploads MUST use fixed independent timeout (90s, NOT 10s!).
    2. Status MUST remain OK in BOTH trial_result.json AND ledger.jsonl (NEVER flipped to INCOMPLETE,
       and NO stray trial_result_incomplete.json created!).
    """
    gcs = _FakeGCSBackend()
    gcs.objects["gs://bucket/capri-gemma4-e4b/autoresearch/queue/00_baseline_v1_e2.yaml"] = (
        ROUND0_DIR / "00_baseline_v1_e2.yaml"
    ).read_bytes()
    clock = {"now": 1000.0}
    gcs.clock = clock
    gcs.advance_on_cp = {"trial_result.json": 25.0}  # Finishes at 2990 + 25 = 3015s!

    def _fake_run_trial(
        cmd: list[str], *, cwd: Path, env: dict[str, str], trial_log_path: Path, timeout_sec: float
    ) -> tuple[int, bool]:
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        priv_dir = Path(cmd[cmd.index("--private-out-dir") + 1])
        clock["now"] += 2990.0  # 10s left before 3000s when supporting uploads finish
        trial_log_path.write_text("log\n", encoding="utf-8")
        (priv_dir / "dev_predictions.json").write_text('{"predictions": {}}\n', encoding="utf-8")
        (out_dir / "trial_result.json").write_text(
            json.dumps(_make_ok_trial_result("r0_00_baseline_v1_e2")),
            encoding="utf-8",
        )
        return 0, False

    monkeypatch.setattr(colab_queue_driver.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(colab_queue_driver.time, "sleep", lambda s: clock.__setitem__("now", clock["now"] + float(s)))
    monkeypatch.setattr(colab_queue_driver.subprocess, "run", gcs.handle_subprocess_run)
    monkeypatch.setattr(colab_queue_driver, "_run_trial_subprocess_with_deadline", _fake_run_trial)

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
        gpu_name="NVIDIA L4",
        dry_run=True,
        skip_code_manifest=True,
    )

    # 1. Fixed independent timeout (90s) on final trial_result.json and ledger.jsonl uploads!
    tr_timeouts = [t for name, t in gcs.cp_timeouts if name == "trial_result.json"]
    led_timeouts = [t for name, t in gcs.cp_timeouts if name == "ledger.jsonl"]
    assert tr_timeouts and tr_timeouts[0] >= 90.0, f"Expected fixed >=90s timeout for trial_result.json, got {tr_timeouts}"
    assert led_timeouts and led_timeouts[0] >= 90.0, f"Expected fixed >=90s timeout for ledger.jsonl, got {led_timeouts}"

    # 2. Late final upload MUST NOT flip status after finalization and MUST NOT create *_incomplete.json!
    assert not any(u.endswith("trial_result_incomplete.json") for u in gcs.objects), (
        f"Stray trial_result_incomplete.json created: {[u for u in gcs.objects if 'trial_result' in u]}"
    )
    entries = [
        json.loads(l)
        for l in gcs.objects["gs://bucket/capri-gemma4-e4b/autoresearch/ledger.jsonl"].decode("utf-8").splitlines()
        if l.strip()
    ]
    assert len(entries) == 1
    assert entries[0]["status"] == "OK", f"Late final upload erroneously flipped status: {entries[0]}"
    res_obj = json.loads(gcs.objects[entries[0]["result_gcs_uri"]].decode("utf-8"))
    assert res_obj["status"] == "OK"


# ---------------------------------------------------------------------------
# Item 3a — Client timeout AFTER GCS wrote object -> retry gets 412 -> SHA matches -> OK!
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_ar3_item3_timeout_after_gcs_write_412_matching_sha_succeeds_and_writes_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When write-once `if-generation-match=0` upload times out AFTER GCS already committed the bytes,
    retry gets `412 Precondition Failed` -> driver reads existing object, verifies SHA-256 matches local
    file, treats upload as SUCCESS, writes ledger, and completes cleanly!
    """
    gcs = _FakeGCSBackend()
    gcs.objects["gs://bucket/capri-gemma4-e4b/autoresearch/queue/00_baseline_v1_e2.yaml"] = (
        ROUND0_DIR / "00_baseline_v1_e2.yaml"
    ).read_bytes()
    # Both recipe.yaml and trial_result.json simulate client timeout AFTER GCS already wrote them!
    gcs.timeout_after_write_uris = {"recipe.yaml", "trial_result.json"}

    def _fake_run_trial(
        cmd: list[str], *, cwd: Path, env: dict[str, str], trial_log_path: Path, timeout_sec: float
    ) -> tuple[int, bool]:
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        priv_dir = Path(cmd[cmd.index("--private-out-dir") + 1])
        trial_log_path.write_text("log\n", encoding="utf-8")
        (priv_dir / "dev_predictions.json").write_text('{"predictions": {}}\n', encoding="utf-8")
        (out_dir / "trial_result.json").write_text(
            json.dumps(_make_ok_trial_result("r0_00_baseline_v1_e2")),
            encoding="utf-8",
        )
        return 0, False

    monkeypatch.setattr(colab_queue_driver.subprocess, "run", gcs.handle_subprocess_run)
    monkeypatch.setattr(colab_queue_driver, "_run_trial_subprocess_with_deadline", _fake_run_trial)

    summary = colab_queue_driver.run_queue_loop(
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
        idle_timeout_sec=0.1,
        poll_interval_sec=0.05,
        gpu_name="NVIDIA L4",
        dry_run=True,
        skip_code_manifest=True,
    )
    assert summary["status"] == "DONE"
    assert summary["exit_code"] == 0
    ledger_uri = "gs://bucket/capri-gemma4-e4b/autoresearch/ledger.jsonl"
    assert ledger_uri in gcs.objects
    entries = [json.loads(l) for l in gcs.objects[ledger_uri].decode("utf-8").splitlines() if l.strip()]
    assert len(entries) == 1
    assert entries[0]["status"] == "OK"


# ---------------------------------------------------------------------------
# Item 3b — 412 with MISMATCHED SHA -> trial FAILED (reason: artifact_conflict), driver continues!
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(), reason="Stage B snapshot missing")
def test_ar3_item3_412_conflicting_sha_marks_trial_failed_and_driver_continues_next_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When write-once `if-generation-match=0` gets 412 and existing GCS object has a DIFFERENT
    SHA-256, driver MUST NOT crash: it marks that trial FAILED with reason `artifact_conflict`,
    writes ledger, and continues processing the next queued trial!
    """
    gcs = _FakeGCSBackend()
    gcs.objects["gs://bucket/capri-gemma4-e4b/autoresearch/queue/00_baseline_v1_e2.yaml"] = (
        ROUND0_DIR / "00_baseline_v1_e2.yaml"
    ).read_bytes()
    gcs.objects["gs://bucket/capri-gemma4-e4b/autoresearch/queue/01_lr_25e5.yaml"] = (
        ROUND0_DIR / "01_lr_25e5.yaml"
    ).read_bytes()
    # Inject conflicting object ONLY for the first trial's trial_result.json (a001)!
    gcs.conflict_on_suffix = {"a001/trial_result.json": b'{"status": "CORRUPT_CONFLICT"}\n'}

    def _fake_run_trial(
        cmd: list[str], *, cwd: Path, env: dict[str, str], trial_log_path: Path, timeout_sec: float
    ) -> tuple[int, bool]:
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        priv_dir = Path(cmd[cmd.index("--private-out-dir") + 1])
        rec_p = Path(cmd[cmd.index("--recipe") + 1])
        rid = "r0_00_baseline_v1_e2" if "00_baseline" in rec_p.name else "r0_01_lr_25e5"
        trial_log_path.write_text("log\n", encoding="utf-8")
        (priv_dir / "dev_predictions.json").write_text('{"predictions": {}}\n', encoding="utf-8")
        (out_dir / "trial_result.json").write_text(
            json.dumps(_make_ok_trial_result(rid)),
            encoding="utf-8",
        )
        return 0, False

    monkeypatch.setattr(colab_queue_driver.subprocess, "run", gcs.handle_subprocess_run)
    monkeypatch.setattr(colab_queue_driver, "_run_trial_subprocess_with_deadline", _fake_run_trial)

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
        expected_recipe_ids=("r0_00_baseline_v1_e2", "r0_01_lr_25e5"),
        fixed_steps=16,
        trial_deadline_sec=3000.0,
        idle_timeout_sec=0.1,
        poll_interval_sec=0.05,
        gpu_name="NVIDIA L4",
        dry_run=True,
        skip_code_manifest=True,
    )

    ledger_uri = "gs://bucket/capri-gemma4-e4b/autoresearch/ledger.jsonl"
    entries = [json.loads(l) for l in gcs.objects[ledger_uri].decode("utf-8").splitlines() if l.strip()]
    assert len(entries) == 2, f"Driver crashed instead of continuing to 2nd trial! entries={entries}"
    assert entries[0]["recipe_id"] == "r0_00_baseline_v1_e2"
    assert entries[0]["status"] == "FAILED"
    assert "artifact_conflict" in str(entries[0].get("reason") or "")
    # 2nd trial MUST have run and succeeded cleanly!
    assert entries[1]["recipe_id"] == "r0_01_lr_25e5"
    assert entries[1]["status"] == "OK"
