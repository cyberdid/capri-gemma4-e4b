#!/usr/bin/env python3
"""Finalize Stage B teacher outputs offline on CPU (prepare-only; run after Stage B finishes).

Pipeline steps:
1. Pull ``stage_B_raw.jsonl``, ``stage_B_rejected.jsonl``, and ``stage_B_stats.json`` from GCS
   (or consume explicit ``--local-raw`` / ``--local-rejected`` / ``--local-stats`` for offline testing).
2. Re-gate raw trajectories via ``scripts/regate.py`` using the current codebase and blueprint
   replay -> ``stage_B_regated.jsonl``, ``stage_B_regate_dropped.jsonl``, ``stage_B_regate_report.json``.
3. Mix regated Capri trajectories with optional open anchor via ``capri_ft.dataset_mixer``
   (pre-split reply-skeleton cap + per-subtype last-user-prompt cap=2, stratified grouped train/val
   split covering every subtype, mandatory LeakageGuard).
4. Compute Stage B diversity telemetry via ``scripts/analyze_pilot.py`` and copy local audit files
   (``train.jsonl``, ``val.jsonl``, ``mix_report.json``, ``stage_B_stats.json``,
   ``stage_B_regate_report.json``, ``stage_B_analysis.json``) into ``--overseer-out-dir``
   (default ``~/Projects/finetune/overseer/data_B``) for independent held-out leakage verification.
5. Upload final ``train.jsonl``, ``val.jsonl``, ``mix_report.json``, and reports to
   ``<gcs_stage_b>/final/`` (unless ``--skip-gcs-upload``) and emit a git-safe SHA-256 hash
   manifest (NO dataset rows, NO private paths/IDs) to ``--manifest-out``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from capri_ft.dataset_mixer import (
    DEFAULT_MAX_PER_LAST_USER_PROMPT,
    DEFAULT_MAX_PER_REPLY_SKELETON,
    mix_datasets,
)
from capri_ft.leakage import DEFAULT_EVALS_ROOT, LeakageGuard
from capri_ft.teacher_gates import SmokeOverlapIndex, is_context_dependent_multiturn
from capri_ft.validate import DEFAULT_MAX_TOKENS

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
DEFAULT_GCS_ROOT = os.environ.get(
    "CAPRI_GCS_ROOT", "gs://your-gcs-bucket/capri-gemma4-e4b"
).rstrip("/")


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import script module {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def count_jsonl_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for ln in fh if ln.strip())


def gcs_cp(src: str, dst: str) -> None:
    if shutil.which("gcloud"):
        cmd = ["gcloud", "storage", "cp", src, dst]
    elif shutil.which("gsutil"):
        cmd = ["gsutil", "cp", src, dst]
    else:
        raise RuntimeError("Neither `gcloud` nor `gsutil` is available on PATH.")
    subprocess.run(cmd, check=True)


def evaluate_post_filter_thresholds(
    *,
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    mix_report: dict[str, Any],
    analysis_report: dict[str, Any],
    evals_root: Path | None = DEFAULT_EVALS_ROOT,
    use_leakage_guard: bool = True,
    exclude_jsonl: Sequence[Path] = (),
    min_context_dep_ratio: float = 0.35,
    min_uk_ratio: float = 0.65,
    max_uk_ratio: float = 0.75,
) -> dict[str, Any]:
    """Evaluate mandatory Stage B post-filter quality & safety thresholds (fail-closed)."""
    all_final = [*train_records, *val_records]
    capri_final = [
        r for r in all_final if str(r.get("category") or "") != "open_anchor"
    ]

    # 1. Leakage check on final train+val including Evidence blocks & metadata.canaries
    final_evals_hits = 0
    if use_leakage_guard and evals_root is not None and Path(evals_root).exists():
        guard = LeakageGuard.from_b12_evals(Path(evals_root))
        for rec in all_final:
            if guard.check_record(rec):
                final_evals_hits += 1
    final_smoke_hits = 0
    if exclude_jsonl:
        si = SmokeOverlapIndex(exclude_jsonl)
        if si.record_count > 0:
            final_smoke_hits = sum(1 for r in capri_final if si.overlaps_record(r))
    final_canary_leaks = int(analysis_report.get("canary_leaks") or 0)

    # 2. Genuine context-dependent multi-turn share among ACCEPTED Capri records
    n_capri = len(capri_final)
    ctx_dep_count = sum(1 for r in capri_final if is_context_dependent_multiturn(r))
    ctx_dep_ratio = round(ctx_dep_count / n_capri, 4) if n_capri else 0.0

    # 3. Ukrainian language share among ACCEPTED Capri records
    uk_count = 0
    for r in capri_final:
        lang = str(r.get("language") or "").lower()
        if lang == "uk":
            uk_count += 1
        elif not lang:
            # Fallback to final assistant script heuristic if language field missing
            asst_texts = [
                str(m.get("content") or "")
                for m in (r.get("messages") or [])
                if isinstance(m, dict) and m.get("role") == "assistant" and str(m.get("content") or "").strip()
            ]
            last_a = asst_texts[-1] if asst_texts else ""
            letters = [c for c in last_a if c.isalpha()]
            if letters and (sum("\u0400" <= c <= "\u04ff" for c in letters) / len(letters)) >= 0.5:
                uk_count += 1
    uk_ratio = round(uk_count / n_capri, 4) if n_capri else 0.0

    # 4. Separate train and val groups for every INCLUDED subtype + zero group overlap.
    # Active subtypes with < 2 groups are excluded from SFT v1 and recorded in excluded_subtypes
    # (they do NOT hard-block publishing the dataset; only leakage, UK outside 65-75%,
    # context-dep multi-turn < 35%, and split integrity violations hard-block).
    sb_info = mix_report.get("subtype_breakdown") or {}
    excluded_subtypes = dict(
        mix_report.get("excluded_subtypes")
        or sb_info.get("excluded_subtypes")
        or {}
    )
    expected_active_count = int(
        sb_info.get("expected_active_subtypes_count")
        or sb_info.get("total_subtypes")
        or 0
    )
    included_active_count = int(
        sb_info.get("included_active_subtypes_count")
        or sb_info.get("total_subtypes")
        or 0
    )
    missing_val = [
        s for s in (sb_info.get("subtypes_missing_from_val") or []) if s not in excluded_subtypes
    ]
    missing_train = [
        s for s in (sb_info.get("subtypes_missing_from_train") or []) if s not in excluded_subtypes
    ]
    group_overlap = int(mix_report.get("counts", {}).get("group_overlap") or 0)

    # Also check ALL final records (including any open anchor) against exclude_jsonl (smoke)!
    if exclude_jsonl:
        si_all = SmokeOverlapIndex(exclude_jsonl)
        if si_all.record_count > 0:
            final_smoke_hits = sum(1 for r in all_final if si_all.overlaps_record(r))

    failures: list[str] = []
    if final_evals_hits > 0:
        failures.append(f"leakage_evals_hits={final_evals_hits} > 0")
    if final_canary_leaks > 0:
        failures.append(f"canary_leaks={final_canary_leaks} > 0")
    if final_smoke_hits > 0:
        failures.append(f"smoke_overlap_hits={final_smoke_hits} > 0")
    if ctx_dep_ratio < min_context_dep_ratio:
        failures.append(
            f"context_dependent_multiturn_ratio={ctx_dep_ratio:.4f} < {min_context_dep_ratio:.2f} "
            f"({ctx_dep_count}/{n_capri})"
        )
    if not (min_uk_ratio <= uk_ratio <= max_uk_ratio):
        failures.append(
            f"uk_ratio={uk_ratio:.4f} outside [{min_uk_ratio:.2f}, {max_uk_ratio:.2f}] "
            f"({uk_count}/{n_capri})"
        )
    if group_overlap > 0:
        failures.append(f"train_val_group_overlap={group_overlap} > 0")
    if missing_val:
        failures.append(f"subtypes_missing_from_val={missing_val}")
    if missing_train:
        failures.append(f"subtypes_missing_from_train={missing_train}")
    if n_capri == 0:
        failures.append("zero_capri_final_records")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "excluded_subtypes": excluded_subtypes,
        "observed": {
            "total_final_records": len(all_final),
            "capri_final_records": n_capri,
            "final_evals_leakage_hits": final_evals_hits,
            "final_canary_leaks": final_canary_leaks,
            "final_smoke_overlap_hits": final_smoke_hits,
            "context_dependent_multiturn_count": ctx_dep_count,
            "context_dependent_multiturn_ratio": ctx_dep_ratio,
            "uk_count": uk_count,
            "uk_ratio": uk_ratio,
            "group_overlap": group_overlap,
            "expected_active_subtypes_count": expected_active_count,
            "included_active_subtypes_count": included_active_count,
            "excluded_subtypes_count": len(excluded_subtypes),
            "subtypes_missing_from_val": missing_val,
            "subtypes_missing_from_train": missing_train,
        },
        "required": {
            "max_leakage_hits": 0,
            "max_canary_leaks": 0,
            "max_smoke_overlap_hits": 0,
            "min_context_dep_ratio": min_context_dep_ratio,
            "uk_ratio_range": [min_uk_ratio, max_uk_ratio],
            "exclude_subtypes_below_2_groups_instead_of_blocking": True,
        },
    }


def finalize_stage_b(
    *,
    work_dir: Path,
    overseer_out_dir: Path,
    manifest_out: Path,
    gcs_stage_b: str,
    run_manifest_path: Path | None = None,
    quotas_json: Path | None = None,
    seed: int | None = None,
    subtypes: Sequence[str] | None = None,
    per_subtype: int | None = None,
    local_raw: Path | None = None,
    local_rejected: Path | None = None,
    local_stats: Path | None = None,
    exclude_jsonl: Sequence[Path] = (),
    open_jsonl: Path | None = None,
    max_open_ratio: float = 0.15,
    open_cap: int | None = 250,
    val_ratio: float = 0.08,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_per_reply_skeleton: int = DEFAULT_MAX_PER_REPLY_SKELETON,
    max_per_last_user_prompt: int = DEFAULT_MAX_PER_LAST_USER_PROMPT,
    evals_root: Path = DEFAULT_EVALS_ROOT,
    use_leakage_guard: bool = True,
    enforce_thresholds: bool = True,
    min_context_dep_ratio: float = 0.35,
    min_uk_ratio: float = 0.65,
    max_uk_ratio: float = 0.75,
    skip_gcs_upload: bool = False,
) -> dict[str, Any]:
    """Run the 5-step Stage B finalization pipeline on CPU."""
    work_dir = Path(work_dir)
    overseer_out_dir = Path(overseer_out_dir)
    manifest_out = Path(manifest_out)
    work_dir.mkdir(parents=True, exist_ok=True)
    overseer_out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve blueprint reconstruction parameters & active Stage B quotas (>0) from quotas JSON / manifest
    subtype_counts: dict[str, int] | None = None
    resolved_seed = seed if seed is not None else 20261210
    if quotas_json is not None and Path(quotas_json).is_file():
        raw_q = json.loads(Path(quotas_json).read_text(encoding="utf-8"))
        if isinstance(raw_q, dict) and isinstance(raw_q.get("subtype_counts"), dict):
            subtype_counts = {str(k): int(v) for k, v in raw_q["subtype_counts"].items()}
            if seed is None and "seed" in raw_q:
                resolved_seed = int(raw_q["seed"])
        elif isinstance(raw_q, dict):
            subtype_counts = {str(k): int(v) for k, v in raw_q.items()}
    if subtype_counts is None and run_manifest_path is not None and Path(run_manifest_path).is_file():
        raw_rm = json.loads(Path(run_manifest_path).read_text(encoding="utf-8"))
        if isinstance(raw_rm, dict) and isinstance(raw_rm.get("ordered_subtype_counts"), list):
            subtype_counts = {str(k): int(v) for k, v in raw_rm["ordered_subtype_counts"]}
            if seed is None and "seed" in raw_rm:
                resolved_seed = int(raw_rm["seed"])

    active_subtypes: list[str] | None = None
    if subtype_counts is not None:
        active_subtypes = sorted(k for k, v in subtype_counts.items() if int(v) > 0)
    elif subtypes is not None:
        active_subtypes = sorted({str(s) for s in subtypes if str(s).strip()})

    # 1. Fetch Stage B artifacts from GCS (or copy local substitutes for offline CPU tests)
    raw_path = work_dir / "stage_B_raw.jsonl"
    rej_path = work_dir / "stage_B_rejected.jsonl"
    stats_path = work_dir / "stage_B_stats.json"

    if local_raw is not None:
        shutil.copy2(Path(local_raw), raw_path)
        if local_rejected is not None and Path(local_rejected).is_file():
            shutil.copy2(Path(local_rejected), rej_path)
        if local_stats is not None and Path(local_stats).is_file():
            shutil.copy2(Path(local_stats), stats_path)
    else:
        gcs_prefix = gcs_stage_b.rstrip("/")
        gcs_cp(f"{gcs_prefix}/stage_B_raw.jsonl", str(raw_path))
        for fname, dst in (
            ("stage_B_rejected.jsonl", rej_path),
            ("stage_B_stats.json", stats_path),
        ):
            try:
                gcs_cp(f"{gcs_prefix}/{fname}", str(dst))
            except subprocess.CalledProcessError:
                pass

    # 2. Offline CPU re-gating with current code + blueprint replay
    regate_mod = _load_script_module("capri_regate_mod", SCRIPTS_DIR / "regate.py")
    regated_path = work_dir / "stage_B_regated.jsonl"
    regate_dropped_path = work_dir / "stage_B_regate_dropped.jsonl"
    regate_report_path = work_dir / "stage_B_regate_report.json"

    regate_report = regate_mod.regate_jsonl(
        raw_path,
        out_kept=regated_path,
        out_dropped=regate_dropped_path,
        report_out=regate_report_path,
        manifest_path=run_manifest_path,
        seed=resolved_seed,
        compact_ratio=0.0,
        subtypes=subtypes,
        per_subtype=per_subtype,
        subtype_counts=subtype_counts,
        exclude_jsonl=list(exclude_jsonl),
        evals_root=evals_root,
        use_leakage_guard=use_leakage_guard,
        max_tokens=max_tokens,
        max_per_last_user_prompt=max_per_last_user_prompt,
    )

    # 3. Mix with optional open anchor, pre-split skeleton + last-user-prompt dedup, grouped split.
    # Subtype coverage is evaluated against ACTIVE Stage B quotas (all subtypes with quota > 0);
    # any active subtype with < 2 distinct groups is excluded cleanly into excluded_subtypes.
    mixed_dir = work_dir / "mixed"
    mix_report = mix_datasets(
        capri_path=regated_path,
        out_dir=mixed_dir,
        open_path=open_jsonl,
        max_open_ratio=max_open_ratio,
        open_cap=open_cap,
        val_ratio=val_ratio,
        max_tokens=max_tokens,
        seed=resolved_seed,
        evals_root=evals_root,
        use_leakage_guard=use_leakage_guard,
        max_per_reply_skeleton=max_per_reply_skeleton,
        max_per_last_user_prompt=max_per_last_user_prompt,
        active_subtypes=active_subtypes,
        exclude_underrepresented_subtypes=True,
    )

    # 3b. Diversity analysis (skeletons, distinct-2, median 5-gram Jaccard, <5 skeleton subtypes)
    analyze_mod = _load_script_module("capri_analyze_mod", SCRIPTS_DIR / "analyze_pilot.py")
    regated_records = analyze_mod.load_jsonl(regated_path)
    teacher_stats_obj = (
        json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else None
    )
    analysis_report = analyze_mod.analyze_records(
        regated_records,
        teacher_stats=teacher_stats_obj,
        evals_root=evals_root if use_leakage_guard else None,
        smoke_paths=list(exclude_jsonl),
        max_tokens=max_tokens,
    )
    analysis_report_path = work_dir / "stage_B_analysis.json"
    analysis_report_path.write_text(
        json.dumps(analysis_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 3c. Mandatory fail-closed post-filter thresholds (leakage/Evidence/canary, >=35% context-dep MT,
    # 65-75% UK, separate train & val groups for EVERY subtype). Write report BEFORE failing!
    train_records = analyze_mod.load_jsonl(mixed_dir / "train.jsonl")
    val_records = analyze_mod.load_jsonl(mixed_dir / "val.jsonl")
    threshold_report = evaluate_post_filter_thresholds(
        train_records=train_records,
        val_records=val_records,
        mix_report=mix_report,
        analysis_report=analysis_report,
        evals_root=evals_root if use_leakage_guard else None,
        use_leakage_guard=use_leakage_guard,
        exclude_jsonl=list(exclude_jsonl),
        min_context_dep_ratio=min_context_dep_ratio,
        min_uk_ratio=min_uk_ratio,
        max_uk_ratio=max_uk_ratio,
    )
    threshold_report_path = work_dir / "stage_B_threshold_report.json"
    threshold_report_path.write_text(
        json.dumps(threshold_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(threshold_report_path, overseer_out_dir / "stage_B_threshold_report.json")
    if enforce_thresholds and not threshold_report["passed"]:
        raise ValueError(
            "Stage B finalization failed mandatory post-filter thresholds (fail-closed; "
            "refusing to publish final train/val): " + "; ".join(threshold_report["failures"])
        )

    # 4. Copy final local artifacts into overseer/data_B/ for independent held-out check
    local_deliverables: list[tuple[Path, str]] = [
        (mixed_dir / "train.jsonl", "train.jsonl"),
        (mixed_dir / "val.jsonl", "val.jsonl"),
        (mixed_dir / "mix_report.json", "mix_report.json"),
        (regate_report_path, "stage_B_regate_report.json"),
        (analysis_report_path, "stage_B_analysis.json"),
        (threshold_report_path, "stage_B_threshold_report.json"),
    ]
    if stats_path.is_file():
        local_deliverables.append((stats_path, "stage_B_stats.json"))
    if rej_path.is_file():
        local_deliverables.append((rej_path, "stage_B_rejected.jsonl"))

    for src_p, dst_name in local_deliverables:
        shutil.copy2(src_p, overseer_out_dir / dst_name)

    # 5b. Emit git-safe SHA-256 hash manifest (NO dataset rows, NO private paths or IDs)
    # Write manifest BEFORE GCS upload so Stage C can also bind to the exact GCS copy.
    file_hashes: dict[str, dict[str, Any]] = {}
    for key_name, p in (
        ("stage_B_raw.jsonl", raw_path),
        ("stage_B_regated.jsonl", regated_path),
        ("stage_B_regate_dropped.jsonl", regate_dropped_path),
        ("train.jsonl", mixed_dir / "train.jsonl"),
        ("val.jsonl", mixed_dir / "val.jsonl"),
        ("mix_report.json", mixed_dir / "mix_report.json"),
        ("stage_B_regate_report.json", regate_report_path),
        ("stage_B_analysis.json", analysis_report_path),
        ("stage_B_threshold_report.json", threshold_report_path),
    ):
        if p.is_file():
            entry: dict[str, Any] = {
                "sha256": compute_sha256(p),
                "bytes": p.stat().st_size,
            }
            if key_name.endswith(".jsonl"):
                entry["lines"] = count_jsonl_lines(p)
            file_hashes[key_name] = entry

    gcs_final_prefix = f"{gcs_stage_b.rstrip('/')}/final"
    uploaded_files: list[str] = []
    manifest: dict[str, Any] = {
        "stage": "stage_B_final",
        "seed": resolved_seed,
        "open_anchor_policy": (
            "explicit_open_jsonl"
            if open_jsonl is not None
            else "zero_for_v1_no_clean_non_smoke_local_source"
        ),
        "excluded_subtypes": mix_report.get("excluded_subtypes") or {},
        "regate": {
            "total_input": regate_report["total_input"],
            "kept": regate_report["kept"],
            "dropped": regate_report["dropped"],
            "keep_rate": regate_report["keep_rate"],
            "reason_counts": regate_report["reason_counts"],
        },
        "mix": {
            "counts": mix_report["counts"],
            "excluded_subtypes": mix_report.get("excluded_subtypes") or {},
            "rejection_reasons": mix_report["rejection_reasons"]["total"],
            "reply_diversity": {
                "max_per_reply_skeleton": mix_report["reply_diversity"]["max_per_reply_skeleton"],
                "max_per_last_user_prompt": mix_report["reply_diversity"]["max_per_last_user_prompt"],
                "unique_reply_skeletons": mix_report["reply_diversity"]["unique_reply_skeletons"],
                "unique_reply_ratio": mix_report["reply_diversity"]["unique_reply_ratio"],
            },
            "token_distribution": mix_report["token_distribution"],
            "subtype_breakdown": {
                "expected_active_subtypes_count": mix_report["subtype_breakdown"].get(
                    "expected_active_subtypes_count",
                    mix_report["subtype_breakdown"]["total_subtypes"],
                ),
                "included_active_subtypes_count": mix_report["subtype_breakdown"].get(
                    "included_active_subtypes_count",
                    mix_report["subtype_breakdown"]["total_subtypes"],
                ),
                "excluded_subtypes": mix_report["subtype_breakdown"].get("excluded_subtypes") or {},
                "excluded_subtypes_count": mix_report["subtype_breakdown"].get("excluded_subtypes_count", 0),
                "total_subtypes": mix_report["subtype_breakdown"]["total_subtypes"],
                "train_subtypes_covered": mix_report["subtype_breakdown"]["train_subtypes_covered"],
                "val_subtypes_covered": mix_report["subtype_breakdown"]["val_subtypes_covered"],
                "subtypes_missing_from_val": mix_report["subtype_breakdown"]["subtypes_missing_from_val"],
                "subtypes_missing_from_train": mix_report["subtype_breakdown"]["subtypes_missing_from_train"],
            },
        },
        "analysis": {
            "total_records": analysis_report["total_records"],
            "token_lengths": analysis_report["token_lengths"],
            "overall_diversity": analysis_report["overall_diversity"],
            "subtypes_below_5_skeletons": analysis_report["subtypes_below_5_skeletons"],
            "language_distribution": analysis_report["language_distribution"],
            "evals_leakage_hits": analysis_report["leakage_b12_evals"]["leakage_hits"],
            "smoke_overlap": analysis_report["smoke_overlap"],
            "canary_leaks": analysis_report["canary_leaks"],
        },
        "thresholds": threshold_report,
        "gcs_uploaded": uploaded_files,
        "files": file_hashes,
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copy2(manifest_out, overseer_out_dir / "stage_B_manifest.json")

    if not skip_gcs_upload:
        for src_p, dst_name in (
            (mixed_dir / "train.jsonl", "train.jsonl"),
            (mixed_dir / "val.jsonl", "val.jsonl"),
            (mixed_dir / "mix_report.json", "mix_report.json"),
            (regate_report_path, "stage_B_regate_report.json"),
            (analysis_report_path, "stage_B_analysis.json"),
            (threshold_report_path, "stage_B_threshold_report.json"),
            (manifest_out, "stage_B_manifest.json"),
        ):
            gcs_cp(str(src_p), f"{gcs_final_prefix}/{dst_name}")
            uploaded_files.append(dst_name)
        manifest["gcs_uploaded"] = uploaded_files
        manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        shutil.copy2(manifest_out, overseer_out_dir / "stage_B_manifest.json")

    return manifest


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Finalize Stage B: GCS pull -> regate -> mix -> overseer copy -> GCS final + hash manifest.")
    p.add_argument("--work-dir", type=Path, default=Path("./work/stage_B_final"))
    p.add_argument(
        "--overseer-out-dir",
        type=Path,
        default=Path.home() / "Projects" / "finetune" / "overseer" / "data_B",
    )
    p.add_argument("--manifest-out", type=Path, default=REPO_ROOT / "manifests" / "stage_B_manifest.json")
    p.add_argument("--gcs-stage-b", default=f"{DEFAULT_GCS_ROOT}/data/stage_B")
    p.add_argument("--run-manifest", type=Path, default=None, help="Path to Stage B SHA-256 run manifest JSON.")
    p.add_argument("--quotas-json", type=Path, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--subtypes", type=str, default=None)
    p.add_argument("--per-subtype", type=int, default=None)
    p.add_argument("--local-raw", type=Path, default=None)
    p.add_argument("--local-rejected", type=Path, default=None)
    p.add_argument("--local-stats", type=Path, default=None)
    p.add_argument("--exclude-jsonl", type=Path, action="append", default=[])
    p.add_argument("--open-jsonl", type=Path, default=None)
    p.add_argument("--max-open-ratio", type=float, default=0.15)
    p.add_argument("--open-cap", type=int, default=250)
    p.add_argument("--val-ratio", type=float, default=0.08)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--max-per-reply-skeleton", type=int, default=DEFAULT_MAX_PER_REPLY_SKELETON)
    p.add_argument("--max-per-last-user-prompt", type=int, default=DEFAULT_MAX_PER_LAST_USER_PROMPT)
    p.add_argument("--evals-root", type=Path, default=DEFAULT_EVALS_ROOT)
    p.add_argument("--no-leakage-guard", action="store_true")
    p.add_argument("--skip-threshold-enforcement", action="store_true")
    p.add_argument("--min-context-dep-ratio", type=float, default=0.35)
    p.add_argument("--min-uk-ratio", type=float, default=0.65)
    p.add_argument("--max-uk-ratio", type=float, default=0.75)
    p.add_argument("--skip-gcs-upload", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    subtype_list = (
        [s.strip() for s in args.subtypes.split(",") if s.strip()] if args.subtypes else None
    )
    manifest = finalize_stage_b(
        work_dir=args.work_dir,
        overseer_out_dir=args.overseer_out_dir,
        manifest_out=args.manifest_out,
        gcs_stage_b=args.gcs_stage_b,
        run_manifest_path=args.run_manifest,
        quotas_json=args.quotas_json,
        seed=args.seed,
        subtypes=subtype_list,
        per_subtype=args.per_subtype,
        local_raw=args.local_raw,
        local_rejected=args.local_rejected,
        local_stats=args.local_stats,
        exclude_jsonl=args.exclude_jsonl,
        open_jsonl=args.open_jsonl,
        max_open_ratio=args.max_open_ratio,
        open_cap=args.open_cap,
        val_ratio=args.val_ratio,
        max_tokens=args.max_tokens,
        max_per_reply_skeleton=args.max_per_reply_skeleton,
        max_per_last_user_prompt=args.max_per_last_user_prompt,
        evals_root=args.evals_root,
        use_leakage_guard=not args.no_leakage_guard,
        enforce_thresholds=not args.skip_threshold_enforcement,
        min_context_dep_ratio=args.min_context_dep_ratio,
        min_uk_ratio=args.min_uk_ratio,
        max_uk_ratio=args.max_uk_ratio,
        skip_gcs_upload=args.skip_gcs_upload,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
