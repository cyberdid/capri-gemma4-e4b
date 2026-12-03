"""Red->green regression tests for Codex audit 6f4194d GCS-to-Ollama import fixes:
1. Strict 5-file allowlist in SHA256SUMS (rejects path traversal, extra/missing files, bad names).
2. Staging directory + `sha256sum --strict -c` before promoting to final download dir;
   `--dry-run` never calls gcloud; cannot override `--gguf` / `--tokenizer-dir` via `"$@"`.
3. Loopback-only enforcement for `OLLAMA_HOST` / `--ollama-url` propagated to `ollama create`.
4. B-12 profile JSON published atomically ONLY AFTER smoke tests pass (not written on failure).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WRAPPER_SH = PROJECT_ROOT / "scripts" / "import_gguf_from_gcs.sh"
IMPORT_PY = PROJECT_ROOT / "scripts" / "import_to_ollama.py"


def _load_import_mod():
    spec = importlib.util.spec_from_file_location("import_to_ollama_audit", IMPORT_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tok_dir(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(WordLevel(vocab={"<unk>": 0, "<bos>": 1, "<eos>": 2, "Capri": 3}, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    (dest / "tokenizer.json").write_text(tok.to_str(), encoding="utf-8")
    (dest / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<bos>", "eos_token": "<eos>"}), encoding="utf-8"
    )
    (dest / "chat_template.jinja").write_text("{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}", encoding="utf-8")
    return dest


def _setup_fake_gcs_bundle(tmp_path: Path, run_name: str = "capri-sft-v1-e2") -> tuple[Path, Path, Path, dict[str, str]]:
    fake_gcs = tmp_path / "fake_gcs"
    bin_dir = tmp_path / "bin"
    asset_root = tmp_path / "assets"
    for d in (fake_gcs, bin_dir, asset_root):
        d.mkdir(parents=True, exist_ok=True)

    exp_dir = fake_gcs / "bucket" / "capri-gemma4-e4b" / "exports" / run_name
    tok_dir = _make_tok_dir(exp_dir / "tokenizer")
    gguf_name = f"{run_name}-q4_k_m.gguf"
    (exp_dir / gguf_name).write_bytes(b"FAKE_GGUF_BYTES")
    (exp_dir / "Modelfile").write_text(f"FROM ./{gguf_name}\n", encoding="utf-8")

    files_5 = [
        gguf_name,
        "Modelfile",
        "tokenizer/chat_template.jinja",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
    ]
    sums_lines = []
    for rel in files_5:
        h = hashlib.sha256((exp_dir / rel).read_bytes()).hexdigest()
        sums_lines.append(f"{h}  {rel}")
    (exp_dir / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    gcloud_log = tmp_path / "gcloud.log"
    gcloud_bin = bin_dir / "gcloud"
    gcloud_bin.write_text(
        f"""#!/usr/bin/env python3
import shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
LOG = Path({str(gcloud_log)!r})
args = sys.argv[1:]
with LOG.open("a") as fh:
    fh.write(" ".join(args) + "\\n")
if args[:2] == ["storage", "cp"]:
    src, dst = args[2], args[3]
    p_src = ROOT / src[5:] if src.startswith("gs://") else Path(src)
    p_dst = ROOT / dst[5:] if dst.startswith("gs://") else Path(dst)
    if not p_src.is_file():
        sys.exit(1)
    p_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_src, p_dst)
    sys.exit(0)
sys.exit(1)
""",
        encoding="utf-8",
    )
    gcloud_bin.chmod(gcloud_bin.stat().st_mode | stat.S_IXUSR)

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CAPRI_GCS_ROOT": "gs://bucket/capri-gemma4-e4b",
        "CAPRI_RUN_NAME": run_name,
        "CAPRI_OLLAMA_TAG": "test-q4km",
        "CAPRI_ASSET_ROOT": str(asset_root),
        "CAPRI_PROFILE_OUT": str(tmp_path / "deploy" / "profile.json"),
    }
    return fake_gcs, exp_dir, gcloud_log, env


@pytest.mark.parametrize("tamper_kind", ["path_traversal", "missing_file", "extra_6th_file", "abs_path"])
def test_1_wrapper_rejects_sha256sums_outside_5_file_allowlist(tmp_path: Path, tamper_kind: str) -> None:
    _, exp_dir, gcloud_log, env = _setup_fake_gcs_bundle(tmp_path)
    lines = (exp_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    fake_sha = "a" * 64
    if tamper_kind == "path_traversal":
        lines[1] = f"{fake_sha}  ../escape.txt"
    elif tamper_kind == "missing_file":
        lines = lines[:-1]
    elif tamper_kind == "extra_6th_file":
        lines.append(f"{fake_sha}  extra_payload.bin")
    elif tamper_kind == "abs_path":
        lines[1] = f"{fake_sha}  /tmp/abs_modelfile"
    (exp_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = subprocess.run(
        ["bash", str(WRAPPER_SH)],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode != 0, f"{tamper_kind}: wrapper must reject non-allowlisted SHA256SUMS"
    # Must fail BEFORE downloading any artifact other than SHA256SUMS!
    cp_lines = gcloud_log.read_text(encoding="utf-8").splitlines() if gcloud_log.exists() else []
    assert len(cp_lines) == 1 and "SHA256SUMS" in cp_lines[0], (
        f"{tamper_kind}: downloaded artifacts before validating 5-file allowlist: {cp_lines}"
    )


def test_2_wrapper_dry_run_skips_gcs_and_blocks_gguf_override_and_uses_strict_sha256(tmp_path: Path) -> None:
    _, _, gcloud_log, env = _setup_fake_gcs_bundle(tmp_path)
    # (a) --dry-run must NOT call gcloud and must NOT write profile
    res_dry = subprocess.run(
        ["bash", str(WRAPPER_SH), "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_dry.returncode == 0, res_dry.stdout + res_dry.stderr
    assert not gcloud_log.exists(), "wrapper --dry-run must NOT download from GCS"
    assert not Path(env["CAPRI_PROFILE_OUT"]).exists(), "wrapper --dry-run must NOT write profile"

    # (b) Passing --gguf or --tokenizer-dir in "$@" must be rejected fail-closed
    for bad_arg in ("--gguf", "--tokenizer-dir"):
        res_ovr = subprocess.run(
            ["bash", str(WRAPPER_SH), bad_arg, "/tmp/evil"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res_ovr.returncode != 0, f"wrapper must refuse overriding {bad_arg}"

    # (c) Wrapper must use `sha256sum --strict -c`
    src = WRAPPER_SH.read_text(encoding="utf-8")
    assert "sha256sum --strict -c" in src


def test_3_loopback_enforced_for_ollama_url_and_propagated_to_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_import_mod()
    # Non-loopback URLs must be rejected
    for bad_url in (
        "http://0.0.0.0:11434",
        "http://192.168.1.10:11434",
        "http://evil.example.com:11434",
        "https://10.0.0.5:11434",
        "ftp://127.0.0.1:11434",
    ):
        with pytest.raises(ValueError, match="loopback"):
            mod.validate_loopback_ollama_url(bad_url)

    # Loopback URLs accepted
    assert mod.validate_loopback_ollama_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert mod.validate_loopback_ollama_url("http://localhost:11434/") == "http://localhost:11434"
    assert mod.validate_loopback_ollama_url("http://[::1]:11434") == "http://[::1]:11434"

    # create_ollama_model must override inherited remote OLLAMA_HOST with validated loopback URL!
    captured_env: dict[str, str] = {}
    monkeypatch.setenv("OLLAMA_HOST", "http://evil.example.com:11434")
    monkeypatch.setattr(mod.shutil, "which", lambda cmd: "/usr/bin/ollama")

    def _fake_run(cmd, *, env=None, check=False, **kwargs):
        if env:
            captured_env.update(env)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(mod.subprocess, "run", _fake_run)
    mod.create_ollama_model("capri-gemma4-e4b:test", "FROM /tmp/a.gguf\n", ollama_url="http://127.0.0.1:11434")
    assert captured_env.get("OLLAMA_HOST") == "http://127.0.0.1:11434"


def test_4_profile_not_written_when_smoke_fails_and_written_after_smoke_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_import_mod()
    tok_dir = _make_tok_dir(tmp_path / "tok")
    gguf_file = tmp_path / "model.gguf"
    gguf_file.write_bytes(b"GGUF_CONTENT")
    profile_out = tmp_path / "deploy" / "capri-profile.json"

    monkeypatch.setattr(mod, "create_ollama_model", lambda *a, **kw: None)
    monkeypatch.setattr(
        mod,
        "fetch_ollama_metadata",
        lambda *a, **kw: {
            "server_version": "0.33.3",
            "manifest_digest": "b" * 64,
            "native_template_sha256": "c" * 64,
        },
    )

    # Case A: smoke fails -> rc=2 AND profile_out MUST NOT be written!
    monkeypatch.setattr(mod, "run_smoke_tests", lambda *a, **kw: {"passed": False, "reason": "fail"})
    rc_fail = mod.main(
        [
            "--gguf",
            str(gguf_file),
            "--tokenizer-dir",
            str(tok_dir),
            "--tag",
            "test",
            "--asset-root",
            str(tmp_path / "assets"),
            "--profile-out",
            str(profile_out),
        ]
    )
    assert rc_fail == 2
    assert not profile_out.exists(), "B-12 profile MUST NOT be published when smoke tests fail!"

    # Case B: smoke passes -> rc=0 AND profile_out IS written!
    monkeypatch.setattr(mod, "run_smoke_tests", lambda *a, **kw: {"passed": True})
    rc_ok = mod.main(
        [
            "--gguf",
            str(gguf_file),
            "--tokenizer-dir",
            str(tok_dir),
            "--tag",
            "test",
            "--asset-root",
            str(tmp_path / "assets"),
            "--profile-out",
            str(profile_out),
        ]
    )
    assert rc_ok == 0
    assert profile_out.is_file()
    parsed = json.loads(profile_out.read_text(encoding="utf-8"))
    assert parsed["model"] == "capri-gemma4-e4b:test"


def test_5_wrapper_stages_valid_5_file_bundle_strict_sha256_and_replaces_stale_dir(
    tmp_path: Path,
) -> None:
    _, _, gcloud_log, env = _setup_fake_gcs_bundle(tmp_path)
    bin_dir = Path(env["PATH"].split(":")[0])
    # Pre-seed a stale file in DOWNLOAD_DIR to verify staging atomically replaces it
    dl_dir = Path(env["CAPRI_ASSET_ROOT"]) / "downloads" / env["CAPRI_RUN_NAME"]
    dl_dir.mkdir(parents=True, exist_ok=True)
    (dl_dir / "stale_old_tokenizer.json").write_text("STALE", encoding="utf-8")

    captured_uv = tmp_path / "uv_args.txt"
    uv_bin = bin_dir / "uv"
    uv_bin.write_text(
        f"""#!/usr/bin/env python3
import sys
from pathlib import Path
Path({str(captured_uv)!r}).write_text("\\n".join(sys.argv[1:]) + "\\n", encoding="utf-8")
sys.exit(0)
""",
        encoding="utf-8",
    )
    uv_bin.chmod(uv_bin.stat().st_mode | stat.S_IXUSR)

    res = subprocess.run(
        ["bash", str(WRAPPER_SH), "--skip-smoke"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert not (dl_dir / "stale_old_tokenizer.json").exists(), "Stale download dir was not cleanly replaced!"
    assert (dl_dir / "capri-sft-v1-e2-q4_k_m.gguf").is_file()
    assert (dl_dir / "tokenizer" / "chat_template.jinja").is_file()
    uv_args = captured_uv.read_text(encoding="utf-8").splitlines()
    assert "--gguf" in uv_args
    assert str(dl_dir / "capri-sft-v1-e2-q4_k_m.gguf") in uv_args
    assert "--skip-smoke" in uv_args

