"""Tests for Gemma 4 `processor_config.json` snapshot check and Colab diagnostics."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from ar import build_code_manifest, colab_queue_driver

REPO_ROOT = Path(__file__).resolve().parents[1]
PINNED_HF_REV = build_code_manifest.PINNED_HF_MODEL_REVISION
REAL_CACHE = Path(
    f"/data/moved/cache/huggingface/hub/models--google--gemma-4-E4B-it/snapshots/{PINNED_HF_REV}"
)


def _populate_base_snapshot(
    snap: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, str, dict[str, Any]]]:
    snap.mkdir(parents=True, exist_ok=True)
    if REAL_CACHE.is_dir():
        for fname in build_code_manifest.PINNED_TOKENIZER_SHA256:
            (snap / fname).write_bytes((REAL_CACHE / fname).read_bytes())
        (snap / "config.json").write_bytes((REAL_CACHE / "config.json").read_bytes())
    else:
        for fname in build_code_manifest.PINNED_TOKENIZER_SHA256:
            (snap / fname).write_text("placeholder", encoding="utf-8")
        (snap / "config.json").write_text('{"model_type": "gemma4"}\n', encoding="utf-8")
        monkeypatch.setattr(
            build_code_manifest,
            "verify_pinned_snapshot_tokenizer",
            lambda _p: dict(build_code_manifest.PINNED_TOKENIZER_SHA256),
        )
    (snap / "model.safetensors").write_bytes(b"fake-safetensors-bytes")

    calls: list[tuple[str, str, dict[str, Any]]] = []

    class _FakeAutoProcessor:
        @staticmethod
        def from_pretrained(path: str, **kwargs: Any) -> object:
            calls.append(("AutoProcessor", path, dict(kwargs)))
            return object()

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(path: str, **kwargs: Any) -> Any:
            calls.append(("AutoConfig", path, dict(kwargs)))
            return types.SimpleNamespace(model_type="gemma4")

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = _FakeAutoProcessor  # type: ignore[attr-defined]
    fake_transformers.AutoConfig = _FakeAutoConfig  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return calls


def test_gemma4_snapshot_with_processor_config_and_no_preprocessor_config_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemma 4 E4B pinned snapshot ships `processor_config.json` (not `preprocessor_config.json`)."""
    snap = tmp_path / "gemma4_snap"
    calls = _populate_base_snapshot(snap, monkeypatch)
    (snap / "processor_config.json").write_text(
        json.dumps({"processor_class": "Gemma4Processor"}) + "\n",
        encoding="utf-8",
    )
    assert not (snap / "preprocessor_config.json").exists()

    info = colab_queue_driver.verify_full_pinned_snapshot_local(snap, load_model_weights=False)
    assert info["verified"] is True
    assert info["processor_loaded"] is True
    assert info["safetensors_shards"] == 1
    assert calls == [
        ("AutoProcessor", str(snap), {"local_files_only": True}),
        ("AutoConfig", str(snap), {"local_files_only": True}),
    ]


def test_snapshot_missing_both_processor_and_preprocessor_config_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing BOTH `processor_config.json` and `preprocessor_config.json` MUST fail closed."""
    snap = tmp_path / "incomplete_snap"
    calls = _populate_base_snapshot(snap, monkeypatch)
    assert not (snap / "processor_config.json").exists()
    assert not (snap / "preprocessor_config.json").exists()

    with pytest.raises(RuntimeError, match="processor_config\\.json.*preprocessor_config\\.json"):
        colab_queue_driver.verify_full_pinned_snapshot_local(snap, load_model_weights=False)
    assert calls == [], "Must fail before calling AutoProcessor when both processor configs are absent"


def test_driver_uploads_driver_log_to_private_logs_on_bootstrap_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On bootstrap failure, `main()` MUST still upload `driver.log` to `autoresearch_private/logs/`."""
    work_dir = tmp_path / "ar_work"
    sa_key = tmp_path / "sa-key.json"
    sa_key.write_text("{}", encoding="utf-8")

    uploaded: list[tuple[str, str]] = []

    def _fake_bootstrap(**kwargs: Any) -> tuple[Path, Path, str, str]:
        log_fh = kwargs["log_fh"]
        log_fh.write("[bootstrap] preflight ok, failing snapshot check\n")
        log_fh.flush()
        raise RuntimeError("simulated bootstrap failure")

    def _fake_publish(payload: dict[str, Any], **kwargs: Any) -> None:
        return None

    def _fake_gcloud_cp(src: str, dst: str, **kwargs: Any) -> int:
        uploaded.append((src, dst))
        return 0

    monkeypatch.setattr(colab_queue_driver, "_bootstrap_colab_env", _fake_bootstrap)
    monkeypatch.setattr(colab_queue_driver, "publish_driver_status", _fake_publish)
    monkeypatch.setattr(colab_queue_driver, "_gcloud_cp", _fake_gcloud_cp)

    rc = colab_queue_driver.main(
        [
            "--gcs-root",
            "gs://test-bucket/capri-gemma4-e4b",
            "--work-dir",
            str(work_dir),
            "--sa-key",
            str(sa_key),
            "--round-id",
            "round0",
        ]
    )
    assert rc == 1
    assert not sa_key.exists(), "SA key must still be deleted in finally after log upload"
    private_log_uploads = [
        (src, dst)
        for src, dst in uploaded
        if dst.startswith("gs://test-bucket/capri-gemma4-e4b/autoresearch_private/logs/")
        and dst.endswith(".log")
    ]
    assert len(private_log_uploads) == 1, f"Expected driver.log upload on failure, got: {uploaded}"
    log_text = (work_dir / "driver.log").read_text(encoding="utf-8")
    assert "simulated bootstrap failure" in log_text


def test_colab_entry_streams_driver_output_via_popen() -> None:
    """`scripts/run_stage_C.sh` autoresearch colab_entry MUST stream driver stdout/stderr with flush."""
    script_text = (REPO_ROOT / "scripts" / "run_stage_C.sh").read_text(encoding="utf-8")
    anchor = script_text.index('COLAB_ENTRY="${JOB_DIR}/${LOG_PREFIX}_colab_entry_${GPU_TYPE,,}.py"')
    start = script_text.index('if [[ "${LAUNCHER_MODE}" == "autoresearch" ]]; then', anchor)
    end = script_text.index('print(f"AR_QUEUE_DRIVER_EXIT_CODE={rc}", flush=True)', start)
    block = script_text[start:end]
    assert "subprocess.Popen(" in block
    assert "stdout=subprocess.PIPE" in block
    assert "stderr=subprocess.STDOUT" in block
    assert "flush=True" in block
    assert "subprocess.call(" not in block
