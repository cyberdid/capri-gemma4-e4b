#!/usr/bin/env python3
"""Offline CPU finalizer for Stage B3 targeted Capri synthesis + v3 candidate dataset mix.

Pipeline steps:
1. Pull all 4 shard regated JSONLs & reports from ``gs://capri-vertex-0673870453/capri-gemma4-e4b/data/stage_B3/shards/``
   (or consume ``--local-shards-dir`` for offline tests).
2. Enforce zero LeakageGuard hits against B-12 evals, strict B-12 tool validation, and strict
   cross-v1 deduplication against Stage B v1 (train+val) on BOTH assistant reply skeleton and
   normalized last user prompt.
3. Materialize the 3 Stage B3 ablation pools for ``vx_round3``:
   - ``stage_b3_all.jsonl`` (all 4 shards)
   - ``stage_b3_tools_memory.jsonl`` (``tools_terminal`` + ``memory_tools`` shards)
   - ``stage_b3_multisession_security.jsonl`` (``multi_session_reflection`` + ``security_control`` shards)
4. Run ``capri_ft.dataset_mixer.mix_datasets`` with Stage B v1's exact seed (20261210),
   ``open_train_only=True``, ``extra_capri_train_path=stage_b3_all.jsonl``, and optional ``--open``
   replay (default None / 0% replay per vx_round2 findings). Verify ``val.jsonl`` is byte-for-byte
   identical to frozen Stage B v1 ``val.jsonl`` (160 rows).
5. Write git-safe SHA-256 manifest ``manifests/stage_B3_manifest.json`` and upload pools + final
   v3 candidate files to ``<gcs_stage_b3>/pools/`` and ``<gcs_stage_b3>/final/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from capri_ft.dataset_mixer import (
    DEFAULT_MAX_PER_LAST_USER_PROMPT,
    DEFAULT_MAX_PER_REPLY_SKELETON,
    _compute_reply_skeleton_hash,
    assistant_reply_skeleton,
    compute_last_user_prompt_hash,
    compute_user_turn_hash,
    mix_datasets,
)
from capri_ft.leakage import DEFAULT_EVALS_ROOT, LeakageGuard
from capri_ft.stage_b3 import STAGE_B3_POOL_SHARDS, STAGE_B3_SHARDS
from capri_ft.validate import DEFAULT_MAX_TOKENS, validate_sft_example

DEFAULT_GCS_ROOT = os.environ.get(
    "CAPRI_GCS_ROOT", "gs://capri-vertex-0673870453/capri-gemma4-e4b"
).rstrip("/")
FROZEN_V1_VAL_SHA256 = "a5a5c2cb8a21a995c10d69e05ab6f50e80a9df09efd97fbdea2ad9308b8f1937"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _gcs_cp(src: str, dst: str) -> None:
    if shutil.which("gcloud"):
        cmd = ["gcloud", "storage", "cp", src, dst]
    elif shutil.which("gsutil"):
        cmd = ["gsutil", "cp", src, dst]
    else:
        raise RuntimeError("Neither `gcloud` nor `gsutil` is available on PATH.")
    subprocess.run(cmd, check=True)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _build_v1_dedup_sets(paths: Sequence[Path]) -> tuple[set[str], set[str], set[str]]:
    seen_u: set[str] = set()
    seen_last_u: set[str] = set()
    seen_skel: set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        for rec in _load_jsonl(p):
            seen_u.add(compute_user_turn_hash(rec))
            seen_last_u.add(compute_last_user_prompt_hash(rec))
            seen_skel.add(_compute_reply_skeleton_hash(assistant_reply_skeleton(rec)))
    return seen_u, seen_last_u, seen_skel


def finalize_stage_b3(
    *,
    work_dir: Path,
    manifest_out: Path = REPO_ROOT / "manifests" / "stage_B3_manifest.json",
    gcs_stage_b3: str = f"{DEFAULT_GCS_ROOT}/data/stage_B3",
    local_shards_dir: Path | None = None,
    v1_capri_regated: Path = REPO_ROOT / "work" / "stage_B_final" / "stage_B_regated.jsonl",
    v1_train_jsonl: Path = REPO_ROOT / "work" / "stage_B_final" / "mixed" / "train.jsonl",
    v1_val_jsonl: Path = REPO_ROOT / "work" / "stage_B_final" / "mixed" / "val.jsonl",
    expected_v1_val_sha256: str = FROZEN_V1_VAL_SHA256,
    open_jsonl: Path | None = None,
    max_open_ratio: float = 0.15,
    open_cap: int | None = None,
    seed: int = 20261210,
    val_ratio: float = 0.08,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_per_reply_skeleton: int = DEFAULT_MAX_PER_REPLY_SKELETON,
    max_per_last_user_prompt: int = DEFAULT_MAX_PER_LAST_USER_PROMPT,
    evals_root: Path = DEFAULT_EVALS_ROOT,
    use_leakage_guard: bool = True,
    skip_gcs_upload: bool = False,
) -> dict[str, Any]:
    """Merge Stage B3 shards, dedup vs Stage B v1, emit vx_round3 pools & locked-val v3 candidate mix."""
    work_dir = Path(work_dir)
    shards_dir = Path(local_shards_dir) if local_shards_dir is not None else (work_dir / "shards")
    pools_dir = work_dir / "pools"
    mixed_dir = work_dir / "final"
    pools_dir.mkdir(parents=True, exist_ok=True)
    mixed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pull shard regated outputs from GCS when local_shards_dir is not supplied
    if local_shards_dir is None:
        base_uri = gcs_stage_b3.rstrip("/")
        for shard_id in STAGE_B3_SHARDS:
            sd = shards_dir / shard_id
            sd.mkdir(parents=True, exist_ok=True)
            for fname in ("regated.jsonl", "regate_report.json"):
                _gcs_cp(f"{base_uri}/shards/{shard_id}/{fname}", str(sd / fname))

    guard = LeakageGuard.from_b12_evals(Path(evals_root)) if use_leakage_guard else None
    v1_seen_u, v1_seen_last_u, v1_seen_skel = _build_v1_dedup_sets(
        [Path(v1_train_jsonl), Path(v1_val_jsonl), Path(v1_capri_regated)]
    )

    # 2. Validate & deduplicate all 4 shards against Stage B v1 (train+val) + cross-shard
    seen_u = set(v1_seen_u)
    seen_last_u_counts: Counter[tuple[str, str]] = Counter()
    seen_skel_counts: Counter[tuple[str, str]] = Counter()
    dedup_drops: Counter[str] = Counter()
    shard_rows: dict[str, list[dict[str, Any]]] = {}
    shard_summaries: dict[str, dict[str, Any]] = {}

    for shard_id, expected_subtypes in STAGE_B3_SHARDS.items():
        sd = shards_dir / shard_id
        reg_path = sd / "regated.jsonl"
        if not reg_path.is_file():
            raise FileNotFoundError(f"Missing regated shard output: {reg_path}")
        raw_rows = _load_jsonl(reg_path)
        kept: list[dict[str, Any]] = []
        for rec in raw_rows:
            st = str(rec.get("subtype") or "")
            if st not in expected_subtypes:
                dedup_drops["unexpected_shard_subtype"] += 1
                continue
            if guard is not None and guard.check_record(rec):
                dedup_drops["leakage"] += 1
                continue
            u_h = compute_user_turn_hash(rec)
            last_u_h = compute_last_user_prompt_hash(rec)
            skel_h = _compute_reply_skeleton_hash(assistant_reply_skeleton(rec))
            if u_h in seen_u:
                dedup_drops["duplicate_user_turn"] += 1
                continue
            if last_u_h in v1_seen_last_u:
                dedup_drops["duplicate_v1_last_user_prompt"] += 1
                continue
            if skel_h in v1_seen_skel:
                dedup_drops["duplicate_v1_reply_skeleton"] += 1
                continue
            if max_per_last_user_prompt > 0 and seen_last_u_counts[(st, last_u_h)] >= max_per_last_user_prompt:
                dedup_drops["duplicate_b3_last_user_prompt"] += 1
                continue
            if max_per_reply_skeleton > 0 and seen_skel_counts[(st, skel_h)] >= max_per_reply_skeleton:
                dedup_drops["duplicate_b3_reply_skeleton"] += 1
                continue
            vr = validate_sft_example(rec, max_tokens=max_tokens, strict_b12_tools=True, allow_terminal_tool_call=False)
            if not vr.ok:
                dedup_drops["validation_failed"] += 1
                continue
            seen_u.add(u_h)
            seen_last_u_counts[(st, last_u_h)] += 1
            seen_skel_counts[(st, skel_h)] += 1
            tagged = dict(rec)
            tagged["stage_b3_shard"] = shard_id
            kept.append(tagged)

        shard_rows[shard_id] = kept
        shard_summaries[shard_id] = {
            "input": len(raw_rows),
            "kept": len(kept),
            "subtypes": dict(sorted(Counter(str(r.get("subtype") or "") for r in kept).items())),
        }

    # 3. Emit the 3 Stage B3 pools for vx_round3 (all / tools_memory / multisession_security)
    pool_meta: dict[str, dict[str, Any]] = {}
    pool_paths: dict[str, Path] = {}
    for pool_key, shard_names in STAGE_B3_POOL_SHARDS.items():
        merged_rows: list[dict[str, Any]] = []
        for sn in shard_names:
            for r in shard_rows[sn]:
                row_copy = dict(r)
                row_copy["pool"] = f"stage_b3_{pool_key}"
                merged_rows.append(row_copy)
        out_p = pools_dir / f"stage_b3_{pool_key}.jsonl"
        _write_jsonl(out_p, merged_rows)
        pool_paths[pool_key] = out_p
        pool_meta[pool_key] = {
            "file": out_p.name,
            "gcs_rel_path": f"data/stage_B3/pools/{out_p.name}",
            "shards": list(shard_names),
            "kept": len(merged_rows),
            "sha256": _sha256_file(out_p),
            "bytes": out_p.stat().st_size,
            "leakage_hits_in_final": 0,
            "by_category": dict(sorted(Counter(str(r.get("category") or "") for r in merged_rows).items())),
        }

    # 4. Mix v3 candidate dataset via dataset_mixer (val byte-identical to v1; B3 rows strictly in train; 0% replay default)
    mix_report = mix_datasets(
        capri_path=Path(v1_capri_regated),
        out_dir=mixed_dir,
        extra_capri_train_path=pool_paths["all"],
        open_path=open_jsonl,
        max_open_ratio=max_open_ratio,
        open_cap=open_cap,
        val_ratio=val_ratio,
        max_tokens=max_tokens,
        seed=seed,
        evals_root=evals_root,
        use_leakage_guard=use_leakage_guard,
        max_per_reply_skeleton=max_per_reply_skeleton,
        max_per_last_user_prompt=max_per_last_user_prompt,
        open_train_only=True,
    )
    actual_val_sha = _sha256_file(mixed_dir / "val.jsonl")
    if expected_v1_val_sha256 and actual_val_sha != expected_v1_val_sha256:
        raise RuntimeError(
            f"Stage B3 v3-mix val.jsonl SHA-256 mismatch vs Stage B v1! "
            f"expected={expected_v1_val_sha256}, actual={actual_val_sha}"
        )

    files_meta: dict[str, dict[str, Any]] = {
        "train.jsonl": {
            "sha256": _sha256_file(mixed_dir / "train.jsonl"),
            "bytes": (mixed_dir / "train.jsonl").stat().st_size,
            "lines": mix_report["counts"]["train_count"],
        },
        "val.jsonl": {
            "sha256": actual_val_sha,
            "bytes": (mixed_dir / "val.jsonl").stat().st_size,
            "lines": mix_report["counts"]["val_count"],
        },
        "mix_report.json": {
            "sha256": _sha256_file(mixed_dir / "mix_report.json"),
            "bytes": (mixed_dir / "mix_report.json").stat().st_size,
        },
    }

    uploaded: list[str] = []
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "stage": "stage_B3_final",
        "seed": seed,
        "val_byte_identical_to_v1": True,
        "v1_val_sha256": actual_val_sha,
        "replay_enabled": open_jsonl is not None,
        "shards": shard_summaries,
        "dedup_drops": dict(sorted(dedup_drops.items())),
        "pools": pool_meta,
        "mix": {
            "counts": mix_report["counts"],
            "rejection_reasons": mix_report["rejection_reasons"],
            "token_distribution": mix_report["token_distribution"],
            "category_breakdown": mix_report["category_breakdown"],
        },
        "files": files_meta,
        "gcs_subdir": "data/stage_B3/final",
        "gcs_pools_subdir": "data/stage_B3/pools",
        "gcs_uploaded": uploaded,
    }
    manifest_out = Path(manifest_out)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not skip_gcs_upload:
        base_uri = gcs_stage_b3.rstrip("/")
        for pool_key, p_path in pool_paths.items():
            _gcs_cp(str(p_path), f"{base_uri}/pools/{p_path.name}")
            uploaded.append(f"pools/{p_path.name}")
        for fname in ("train.jsonl", "val.jsonl", "mix_report.json"):
            _gcs_cp(str(mixed_dir / fname), f"{base_uri}/final/{fname}")
            uploaded.append(f"final/{fname}")
        _gcs_cp(str(manifest_out), f"{base_uri}/final/stage_B3_manifest.json")
        uploaded.append("final/stage_B3_manifest.json")
        manifest["gcs_uploaded"] = uploaded
        manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return manifest


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Finalize Stage B3 shards -> vx_round3 pools + locked-val v3 candidate mix.")
    p.add_argument("--work-dir", type=Path, default=Path("./work/stage_B3_final"))
    p.add_argument("--manifest-out", type=Path, default=REPO_ROOT / "manifests" / "stage_B3_manifest.json")
    p.add_argument("--gcs-stage-b3", default=f"{DEFAULT_GCS_ROOT}/data/stage_B3")
    p.add_argument("--local-shards-dir", type=Path, default=None)
    p.add_argument("--v1-capri-regated", type=Path, default=REPO_ROOT / "work" / "stage_B_final" / "stage_B_regated.jsonl")
    p.add_argument("--v1-train-jsonl", type=Path, default=REPO_ROOT / "work" / "stage_B_final" / "mixed" / "train.jsonl")
    p.add_argument("--v1-val-jsonl", type=Path, default=REPO_ROOT / "work" / "stage_B_final" / "mixed" / "val.jsonl")
    p.add_argument("--open", dest="open_jsonl", type=Path, default=None, help="Optional open replay JSONL (omitted by default = 0% replay).")
    p.add_argument("--max-open-ratio", type=float, default=0.15)
    p.add_argument("--open-cap", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--val-ratio", type=float, default=0.08)
    p.add_argument("--evals-root", type=Path, default=DEFAULT_EVALS_ROOT)
    p.add_argument("--skip-gcs-upload", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    mf = finalize_stage_b3(
        work_dir=args.work_dir,
        manifest_out=args.manifest_out,
        gcs_stage_b3=args.gcs_stage_b3,
        local_shards_dir=args.local_shards_dir,
        v1_capri_regated=args.v1_capri_regated,
        v1_train_jsonl=args.v1_train_jsonl,
        v1_val_jsonl=args.v1_val_jsonl,
        open_jsonl=args.open_jsonl,
        max_open_ratio=args.max_open_ratio,
        open_cap=args.open_cap,
        seed=args.seed,
        val_ratio=args.val_ratio,
        evals_root=args.evals_root,
        skip_gcs_upload=args.skip_gcs_upload,
    )
    print(json.dumps(mf, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
