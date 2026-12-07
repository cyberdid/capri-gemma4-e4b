#!/usr/bin/env python3
"""Build and verify the immutable Capri Autoresearch code provenance manifest & Colab bundle.

Tracks exact SHA-256 digests of all immutable harness, training, policy-gate, and B-12
contract files (``ar/``, ``train/``, ``src/capri_ft/``, ``contracts/``), plus the pinned
HuggingFace base model snapshot revision (``4ecc2ba63bcac23ba4a767fc87025b1450f84c9c``)
and git commit SHA (so Colab archives without ``.git/`` never fall back to ``unknown``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CODE_MANIFEST = Path(__file__).resolve().parent / "code_manifest.json"

PINNED_HF_MODEL_ID = "google/gemma-4-E4B-it"
PINNED_HF_MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"

# Exact tokenizer/template SHA-256 hashes from manifests/stage_B_manifest.json
PINNED_TOKENIZER_SHA256: dict[str, str] = {
    "tokenizer.json": "91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
    "chat_template.jinja": "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
}

# Every immutable code/config file that controls training, splits, gating, or scoring.
# NOTE: ar/recipe.yaml and ar/rounds/* are intentionally excluded because recipes are the search space.
TRACKED_CODE_FILES: tuple[str, ...] = (
    "ar/__init__.py",
    "ar/recipe_schema.py",
    "ar/splits.py",
    "ar/splits_manifest.json",
    "ar/splits_manifest_v2.json",
    "ar/score.py",
    "ar/run_trial.py",
    "ar/colab_queue_driver.py",
    "ar/run_autoresearch.sh",
    "ar/build_code_manifest.py",
    "scripts/run_stage_C.sh",
    "scripts/run_vertex.sh",
    "vertex/entrypoint.py",
    "vertex/launcher.py",
    "train/train_sft_qlora.py",
    "train/stage_c_driver.py",
    "src/capri_ft/contracts.py",
    "src/capri_ft/prompts.py",
    "src/capri_ft/teacher_gates.py",
    "src/capri_ft/validate.py",
    "src/capri_ft/leakage.py",
    "contracts/b12_tools.json",
    "contracts/b12_runtime_strings.json",
    "contracts/b12_system_prompt.txt",
    "contracts/b12_persona_prompt.txt",
    "contracts/b12_runtime_profile.json",
    "manifests/stage_B_manifest.json",
    "manifests/stage_B_v2_manifest.json",
    "manifests/open_pools_r2_manifest.json",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_git_commit(repo_root: Path = PROJECT_ROOT) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=5,
    )
    if res.returncode != 0 or len(res.stdout.strip()) != 40:
        raise RuntimeError(f"Failed to resolve 40-char git HEAD commit in {repo_root}")
    return res.stdout.strip()


def build_code_manifest_dict(
    repo_root: Path = PROJECT_ROOT,
    *,
    git_commit: str | None = None,
) -> dict[str, Any]:
    commit = git_commit or resolve_git_commit(repo_root)
    if len(commit) != 40 or commit == "unknown":
        raise ValueError(f"git_commit must be a 40-char hex SHA, got {commit!r}")
    files: dict[str, str] = {}
    for rel in TRACKED_CODE_FILES:
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Tracked code manifest file missing: {p}")
        files[rel] = sha256_file(p)
    return {
        "schema_version": 1,
        "git_commit": commit,
        "hf_model_id": PINNED_HF_MODEL_ID,
        "hf_model_revision": PINNED_HF_MODEL_REVISION,
        "tokenizer_sha256": dict(PINNED_TOKENIZER_SHA256),
        "files": files,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def verify_code_manifest(
    repo_root: Path = PROJECT_ROOT,
    *,
    manifest_path: Path = DEFAULT_CODE_MANIFEST,
) -> dict[str, Any]:
    """Fail-closed verifier checking EVERY tracked file in ``code_manifest.json``."""
    if not manifest_path.is_file():
        raise RuntimeError(f"code_manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    commit = str(manifest.get("git_commit") or "")
    if len(commit) != 40 or commit == "unknown":
        raise RuntimeError(f"code_manifest invalid git_commit: {commit!r}")
    if manifest.get("hf_model_revision") != PINNED_HF_MODEL_REVISION:
        raise RuntimeError(
            f"code_manifest hf_model_revision mismatch: expected {PINNED_HF_MODEL_REVISION!r}, "
            f"got {manifest.get('hf_model_revision')!r}"
        )
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("code_manifest missing 'files' map")

    mismatches: list[str] = []
    for rel, exp_sha in sorted(files.items()):
        p = repo_root / rel
        if not p.is_file():
            mismatches.append(f"missing:{rel}")
            continue
        got_sha = sha256_file(p)
        if got_sha != exp_sha:
            mismatches.append(f"sha_mismatch:{rel}(expected={exp_sha[:12]},got={got_sha[:12]})")
    if mismatches:
        raise RuntimeError(
            "code_manifest integrity verification FAILED: " + ", ".join(mismatches[:10])
        )
    return {
        "git_commit": commit,
        "hf_model_id": manifest.get("hf_model_id"),
        "hf_model_revision": manifest.get("hf_model_revision"),
        "verified_files_count": len(files),
        "code_manifest_sha256": sha256_file(manifest_path),
    }


def verify_pinned_snapshot_tokenizer(snapshot_dir: Path) -> dict[str, str]:
    """Verify tokenizer/chat_template SHA-256 inside a local HF snapshot directory."""
    verified: dict[str, str] = {}
    for fname, exp_sha in PINNED_TOKENIZER_SHA256.items():
        fp = snapshot_dir / fname
        if not fp.is_file():
            raise RuntimeError(f"Pinned HF snapshot missing {fname}: {fp}")
        got_sha = sha256_file(fp)
        if got_sha != exp_sha:
            raise RuntimeError(
                f"Pinned HF snapshot {fname} SHA-256 mismatch: expected={exp_sha}, got={got_sha}"
            )
        verified[fname] = got_sha
    return verified


def package_colab_bundle(
    out_dir: Path,
    *,
    repo_root: Path = PROJECT_ROOT,
    git_ref: str = "HEAD",
) -> dict[str, Any]:
    """Create ``capri_repo_C.tar.gz``, ``colab_queue_driver.py``, and ``code_bundle_manifest.json``
    with SHA-256 hashes verified by ``scripts/run_stage_C.sh`` BEFORE GPU allocation.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    commit_res = subprocess.run(
        ["git", "rev-parse", git_ref],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    commit = commit_res.stdout.strip()
    tar_path = out_dir / "capri_repo_C.tar.gz"
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(tar_path), commit],
        cwd=str(repo_root),
        check=True,
    )
    drv_src = repo_root / "ar" / "colab_queue_driver.py"
    drv_dst = out_dir / "colab_queue_driver.py"
    shutil.copy2(drv_src, drv_dst)
    manifest_src = repo_root / "manifests" / "stage_B_manifest.json"
    if manifest_src.is_file():
        shutil.copy2(manifest_src, out_dir / "stage_B_manifest.json")

    bundle = {
        "schema_version": 1,
        "git_commit": commit,
        "hf_model_id": PINNED_HF_MODEL_ID,
        "hf_model_revision": PINNED_HF_MODEL_REVISION,
        "repo_tar_sha256": sha256_file(tar_path),
        "driver_sha256": sha256_file(drv_dst),
        "code_manifest_sha256": sha256_file(repo_root / "ar" / "code_manifest.json"),
        "packaged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    bundle_path = out_dir / "code_bundle_manifest.json"
    bundle_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build/verify Capri autoresearch code manifest & Colab bundle.")
    parser.add_argument("--manifest-out", type=Path, default=DEFAULT_CODE_MANIFEST)
    parser.add_argument("--repo-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--package-bundle-dir", type=Path, default=None)
    parser.add_argument("--git-ref", default="HEAD")
    parser.add_argument(
        "--stamp-git-commit",
        default="",
        help="Verify tracked files and stamp exact 40-char git_commit into manifest (for .git-less Cloud Build images).",
    )
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()

    if args.verify:
        info = verify_code_manifest(repo_root, manifest_path=args.manifest_out)
        print(json.dumps(info, indent=2))
        return 0

    if args.package_bundle_dir is not None:
        verify_code_manifest(repo_root, manifest_path=args.manifest_out)
        bundle = package_colab_bundle(args.package_bundle_dir, repo_root=repo_root, git_ref=args.git_ref)
        print(json.dumps(bundle, indent=2))
        return 0

    stamp_sha = str(args.stamp_git_commit or "").strip().lower()
    if stamp_sha:
        if len(stamp_sha) != 40 or not all(c in "0123456789abcdef" for c in stamp_sha):
            raise ValueError(f"--stamp-git-commit must be a 40-char lowercase hex SHA, got {args.stamp_git_commit!r}")
        verify_code_manifest(repo_root, manifest_path=args.manifest_out)
        manifest = build_code_manifest_dict(repo_root, git_commit=stamp_sha)
    else:
        manifest = build_code_manifest_dict(repo_root)

    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest_out": str(args.manifest_out),
                "git_commit": manifest["git_commit"],
                "hf_model_revision": manifest["hf_model_revision"],
                "files_count": len(manifest["files"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
