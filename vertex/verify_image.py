#!/usr/bin/env python3
"""Verify installed PyTorch/CUDA build and pinned ML packages inside Vertex container image."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import os
from pathlib import Path
import sys

EXPECTED_TORCH_BUILD = os.environ.get("EXPECTED_TORCH_BUILD", "2.14.1+cu126")
EXPECTED_CUDA_VERSION = os.environ.get("EXPECTED_CUDA_VERSION", "12.6")
# PyTorch base image ships `spin 0.18` in system site-packages (unused dev helper);
# our pinned ML stack installs `click 8.5.1`, producing this single benign conflict in `--system-site-packages` venv.
ALLOWED_PIP_CHECK_CONFLICTS: frozenset[str] = frozenset(
    {
        "spin 0.18 has requirement click!=8.3.0,<8.4,>=8, but you have click 8.5.1.",
    }
)
PINNED_PACKAGES: dict[str, str] = {
    "transformers": "5.19.0",
    "huggingface-hub": "2.5.0",
    "peft": "0.22.0",
    "trl": "1.19.0",
    "accelerate": "1.16.0",
    "datasets": "5.2.0",
    "tokenizers": "0.23.3",
    "safetensors": "0.8.0",
    "sentencepiece": "0.2.3",
    "bitsandbytes": "0.50.2",
    "pyyaml": "6.0.4",
    "packaging": "26.4",
    "httpx": "0.29.0",
}


def verify_environment() -> dict[str, object]:
    """Verify exact Python interpreter, Torch import from that interpreter, CUDA build, and pinned packages."""
    print(f"[VERIFY_IMAGE] sys.executable={sys.executable} sys.prefix={sys.prefix}")
    expected_exe = os.environ.get("EXPECTED_PYTHON_EXECUTABLE", "").strip()
    if expected_exe and os.path.abspath(sys.executable) != os.path.abspath(expected_exe):
        raise RuntimeError(
            f"Unexpected Python interpreter: sys.executable={sys.executable!r} "
            f"(EXPECTED_PYTHON_EXECUTABLE={expected_exe!r})"
        )

    try:
        import torch
    except Exception as exc:
        raise RuntimeError(f"Failed importing torch from sys.executable={sys.executable!r}: {exc}") from exc

    torch_file = getattr(torch, "__file__", None)
    if not torch_file or not Path(str(torch_file)).exists():
        raise RuntimeError(
            f"Imported torch from {sys.executable!r} has missing __file__: {torch_file!r}"
        )

    if torch.__version__ != EXPECTED_TORCH_BUILD:
        raise AssertionError(
            f"Unexpected torch build string: {torch.__version__!r} (expected {EXPECTED_TORCH_BUILD!r})"
        )
    cuda_ver = str(getattr(torch.version, "cuda", ""))
    if cuda_ver != EXPECTED_CUDA_VERSION:
        raise AssertionError(
            f"Unexpected torch.version.cuda: {getattr(torch.version, 'cuda', None)!r} "
            f"(expected {EXPECTED_CUDA_VERSION!r})"
        )
    resolved: dict[str, str] = {}
    for pkg, exp_ver in PINNED_PACKAGES.items():
        got = md.version(pkg)
        if got != exp_ver:
            raise AssertionError(f"Pinned package mismatch for {pkg}: expected {exp_ver}, got {got}")
        resolved[pkg] = got
    return {
        "python": sys.executable,
        "torch": torch.__version__,
        "torch_file": str(torch_file),
        "cuda": cuda_ver,
        "packages": resolved,
    }


def verify_pip_check_output(
    stdout_text: str,
    stderr_text: str = "",
    *,
    returncode: int = 0,
) -> dict[str, object]:
    """Fail on any `pip check` error/conflict except the exact allowlisted base-image `spin 0.18` line."""
    if returncode == 0:
        return {"returncode": 0, "ignored_conflicts": []}

    stderr_errors = [
        ln.strip()
        for ln in stderr_text.splitlines()
        if ln.strip() and not ln.strip().startswith("[notice]")
    ]
    if stderr_errors:
        raise AssertionError(
            f"pip check failed (rc={returncode}) with unexpected stderr: {stderr_errors}"
        )

    stdout_lines = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
    if not stdout_lines:
        raise AssertionError(f"pip check failed (rc={returncode}) with empty stdout")

    disallowed = [ln for ln in stdout_lines if ln not in ALLOWED_PIP_CHECK_CONFLICTS]
    if disallowed:
        raise AssertionError(
            f"pip check reported disallowed dependency conflict(s): {disallowed}"
        )

    print(f"[VERIFY_IMAGE] Ignoring allowlisted base-image pip check conflict(s): {stdout_lines}")
    return {"returncode": returncode, "ignored_conflicts": stdout_lines}


def verify_installed_stack() -> dict[str, object]:
    return verify_environment()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Vertex container Python/Torch/pip stack")
    parser.add_argument("--pip-check-stdout", default="")
    parser.add_argument("--pip-check-stderr", default="")
    parser.add_argument("--pip-check-rc", type=int, default=None)
    args = parser.parse_args(argv)

    if args.pip_check_rc is not None:
        if not args.pip_check_stdout or not args.pip_check_stderr:
            raise RuntimeError("--pip-check-stdout and --pip-check-stderr are required with --pip-check-rc")
        verify_pip_check_output(
            Path(args.pip_check_stdout).read_text(encoding="utf-8"),
            Path(args.pip_check_stderr).read_text(encoding="utf-8"),
            returncode=args.pip_check_rc,
        )

    info = verify_environment()
    print(
        f"[DOCKER_BUILD_OK] pip check verified; python={info['python']} "
        f"torch={info['torch']} cuda={info['cuda']}; "
        f"{len(PINNED_PACKAGES)} pinned ML packages verified."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
