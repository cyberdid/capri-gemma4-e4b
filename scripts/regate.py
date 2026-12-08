#!/usr/bin/env python3
"""Offline CPU re-gating script for saved Capri teacher trajectory JSONL files.

Reconstructs the deterministic blueprints for a run (bound via ``--manifest`` or
``--subtype-counts-json`` / ``--subtypes`` / ``--count`` + ``--seed`` + ``--exclude-jsonl``),
verifies manifest index & quota-order fingerprints (fail-closed!), enforces manifest
``excluded_scenario_ids`` (e.g., retry fixtures where production B-12 EmbeddingGemma 2
recalls gold on Turn 1), verifies per-ID prompt/history fingerprints, selects at most ONE
passing record per ``scenario_id`` deterministically (dropping duplicates with
``duplicate_scenario_id``), and executes full sandbox replay + ``verify_resumed_trajectory``
+ ``LeakageGuard`` + ``SmokeOverlapIndex``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from capri_ft.capri_synth import (
    generate_blueprints,
    verify_trajectory,
)
from capri_ft.validate import DEFAULT_MAX_TOKENS
from capri_ft.leakage import DEFAULT_EVALS_ROOT, LeakageGuard, resolve_default_evals_root
from capri_ft.teacher_gates import (
    SmokeOverlapIndex,
    compute_blueprint_fingerprint,
    compute_record_prompt_fingerprint,
    verify_resumed_trajectory,
)


def compute_smoke_index_fingerprint(smoke_index: SmokeOverlapIndex) -> str:
    payload = json.dumps(sorted(smoke_index.exact_hashes), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_quotas_order_fingerprint(
    *,
    seed: int,
    compact_ratio: float,
    max_per_last_user_prompt: int,
    subtype_counts: dict[str, int] | None,
    subtypes: Sequence[str] | None = None,
    per_subtype: int | None = None,
    count: int = 0,
    pool_profile: str = "default",
) -> str:
    """Hash ordered quota keys + generation settings so any key permutation or seed drift fails closed."""
    ordered_counts = [[str(k), int(v)] for k, v in (subtype_counts or {}).items()]
    data: dict[str, Any] = {
        "seed": int(seed),
        "compact_ratio": float(compact_ratio),
        "max_per_last_user_prompt": int(max_per_last_user_prompt),
        "ordered_subtype_counts": ordered_counts,
        "subtypes": list(subtypes) if subtypes else None,
        "per_subtype": int(per_subtype) if per_subtype is not None else None,
        "count": int(count),
    }
    if str(pool_profile or "default") != "default":
        data["pool_profile"] = str(pool_profile)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_run_manifest(
    *,
    seed: int,
    subtype_counts: dict[str, int],
    exclude_jsonl: Sequence[Path | str],
    evals_root: Path | None = None,
    compact_ratio: float = 0.0,
    max_per_last_user_prompt: int = 2,
    excluded_scenario_ids: dict[str, str] | Sequence[str] = (),
    pool_profile: str = "default",
) -> dict[str, Any]:
    """Generate a git-safe SHA-256 blueprint & index manifest for deterministic regate binding."""
    eff_evals = Path(evals_root) if evals_root is not None else resolve_default_evals_root()
    guard = LeakageGuard.from_b12_evals(eff_evals) if eff_evals.exists() else None
    smoke_index = SmokeOverlapIndex(exclude_jsonl)
    bps = generate_blueprints(
        0,
        seed=seed,
        compact_ratio=compact_ratio,
        subtype_counts=subtype_counts,
        smoke_index=smoke_index if smoke_index.record_count > 0 else None,
        leakage_guard=guard,
        max_per_last_user_prompt=max_per_last_user_prompt,
        attach_runtime_context=True,
        pool_profile=pool_profile,
    )
    if isinstance(excluded_scenario_ids, dict):
        excl_map = {str(k): str(v) for k, v in sorted(excluded_scenario_ids.items())}
    else:
        excl_map = {str(k): "manifest_excluded" for k in sorted(excluded_scenario_ids)}

    bp_fps: dict[str, dict[str, Any]] = {}
    for bp in bps:
        fp = compute_blueprint_fingerprint(bp)
        bp_fps[bp.scenario_id] = {
            "subtype": fp["subtype"],
            "language": fp["language"],
            "history_turns_count": fp["history_turns_count"],
            "user_turns_count": fp["user_turns_count"],
            "system_sha256": fp["system_sha256"],
            "history_sha256": fp["history_sha256"],
            "user_turns_sha256": fp["user_turns_sha256"],
        }

    return {
        "schema_version": 1,
        "seed": int(seed),
        "compact_ratio": float(compact_ratio),
        "max_per_last_user_prompt": int(max_per_last_user_prompt),
        "pool_profile": str(pool_profile),
        "ordered_subtype_counts": [[str(k), int(v)] for k, v in subtype_counts.items()],
        "quotas_order_sha256": compute_quotas_order_fingerprint(
            seed=seed,
            compact_ratio=compact_ratio,
            max_per_last_user_prompt=max_per_last_user_prompt,
            subtype_counts=subtype_counts,
            pool_profile=pool_profile,
        ),
        "smoke_index_records": smoke_index.record_count,
        "smoke_index_sha256": compute_smoke_index_fingerprint(smoke_index),
        "leakage_guard_snippets": guard.stats()["indexed_snippets"] if guard is not None else 0,
        "blueprints_total": len(bps),
        "excluded_scenario_ids": excl_map,
        "blueprint_fingerprints": bp_fps,
    }


def _canonical_record_hash(rec: dict[str, Any]) -> str:
    payload = json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _stable_attempt_sort_key(rec: dict[str, Any], line_no: int) -> tuple[int, str, int]:
    meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    try:
        attempts = int(meta.get("attempts_used") or 999999)
    except (TypeError, ValueError):
        attempts = 999999
    return (attempts, _canonical_record_hash(rec), line_no)


def regate_jsonl(
    input_path: Path,
    *,
    out_kept: Path,
    out_dropped: Path | None = None,
    report_out: Path | None = None,
    seed: int = 42,
    count: int = 0,
    compact_ratio: float = 0.0,
    use_fixed_full: bool = False,
    subtypes: Sequence[str] | None = None,
    per_subtype: int | None = None,
    subtype_counts: dict[str, int] | None = None,
    exclude_jsonl: Sequence[Path | str] = (),
    evals_root: Path | None = None,
    use_leakage_guard: bool = True,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_per_last_user_prompt: int = 2,
    manifest_path: Path | None = None,
    excluded_scenario_ids: Sequence[str] | dict[str, str] = (),
    pool_profile: str = "default",
) -> dict[str, Any]:
    """Re-gate a saved trajectory JSONL file offline on CPU (fail-closed against manifest)."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")

    manifest: dict[str, Any] | None = None
    manifest_excl: dict[str, str] = {}
    manifest_fps: dict[str, dict[str, Any]] = {}

    if manifest_path is not None:
        mp = Path(manifest_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Regate manifest not found: {mp}")
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        # If caller did not explicitly pass subtype_counts, adopt ordered_subtype_counts from manifest
        if subtype_counts is None and isinstance(manifest.get("ordered_subtype_counts"), list):
            subtype_counts = {str(k): int(v) for k, v in manifest["ordered_subtype_counts"]}
            seed = int(manifest.get("seed", seed))
            compact_ratio = float(manifest.get("compact_ratio", compact_ratio))
            max_per_last_user_prompt = int(
                manifest.get("max_per_last_user_prompt", max_per_last_user_prompt)
            )
            pool_profile = str(manifest.get("pool_profile", pool_profile))
        raw_excl = manifest.get("excluded_scenario_ids") or {}
        if isinstance(raw_excl, dict):
            manifest_excl.update({str(k): str(v) for k, v in raw_excl.items()})
        elif isinstance(raw_excl, list):
            manifest_excl.update({str(k): "manifest_excluded" for k in raw_excl})
        if isinstance(manifest.get("blueprint_fingerprints"), dict):
            manifest_fps = manifest["blueprint_fingerprints"]

    if isinstance(excluded_scenario_ids, dict):
        manifest_excl.update({str(k): str(v) for k, v in excluded_scenario_ids.items()})
    else:
        for sid in excluded_scenario_ids:
            manifest_excl.setdefault(str(sid), "explicit_excluded")

    eff_evals = Path(evals_root) if evals_root is not None else resolve_default_evals_root()
    guard = LeakageGuard.from_b12_evals(eff_evals) if use_leakage_guard else None
    smoke_index = SmokeOverlapIndex(exclude_jsonl)

    # Fail-closed verification of index & ordered-quota fingerprints against manifest
    if manifest is not None:
        exp_q_hash = manifest.get("quotas_order_sha256")
        got_q_hash = compute_quotas_order_fingerprint(
            seed=seed,
            compact_ratio=compact_ratio,
            max_per_last_user_prompt=max_per_last_user_prompt,
            subtype_counts=subtype_counts,
            subtypes=subtypes,
            per_subtype=per_subtype,
            count=count,
            pool_profile=pool_profile,
        )
        if exp_q_hash and got_q_hash != exp_q_hash:
            raise ValueError(
                f"Manifest quotas/seed/order fingerprint mismatch: expected {exp_q_hash}, got {got_q_hash}. "
                "Refusing to regate with mismatched blueprint ordering or seed."
            )
        exp_smoke_n = manifest.get("smoke_index_records")
        exp_smoke_hash = manifest.get("smoke_index_sha256")
        got_smoke_hash = compute_smoke_index_fingerprint(smoke_index)
        if exp_smoke_n is not None and smoke_index.record_count != int(exp_smoke_n):
            raise ValueError(
                f"Manifest smoke_index_records mismatch: expected {exp_smoke_n}, got {smoke_index.record_count}. "
                "Pass the exact Stage B smoke --exclude-jsonl files."
            )
        if exp_smoke_hash and got_smoke_hash != exp_smoke_hash:
            raise ValueError(
                f"Manifest smoke_index_sha256 mismatch: expected {exp_smoke_hash}, got {got_smoke_hash}."
            )
        exp_lg_n = manifest.get("leakage_guard_snippets")
        if exp_lg_n and guard is not None and guard.stats()["indexed_snippets"] != int(exp_lg_n):
            raise ValueError(
                f"Manifest leakage_guard_snippets mismatch: expected {exp_lg_n}, "
                f"got {guard.stats()['indexed_snippets']}."
            )

    bp_by_id: dict[str, Any] = {}
    if subtype_counts or subtypes or count > 0:
        bps = generate_blueprints(
            count,
            seed=seed,
            compact_ratio=compact_ratio,
            use_fixed_full=use_fixed_full,
            subtypes=subtypes,
            per_subtype=per_subtype,
            subtype_counts=subtype_counts,
            smoke_index=smoke_index if smoke_index.record_count > 0 else None,
            leakage_guard=guard,
            max_per_last_user_prompt=max_per_last_user_prompt,
            attach_runtime_context=True,
            pool_profile=pool_profile,
        )
        bp_by_id = {bp.scenario_id: bp for bp in bps}

        # Verify reconstructed blueprint fingerprints match manifest (if provided)
        if manifest_fps:
            for sid, mfp in manifest_fps.items():
                bp = bp_by_id.get(sid)
                if bp is None:
                    raise ValueError(f"Manifest blueprint ID missing from reconstructed set: {sid}")
                actual_fp = compute_blueprint_fingerprint(bp)
                if (
                    actual_fp["user_turns_sha256"] != mfp.get("user_turns_sha256")
                    or (
                        "history_sha256" in mfp
                        and actual_fp["history_sha256"] != mfp.get("history_sha256")
                    )
                    or (
                        "system_sha256" in mfp
                        and actual_fp["system_sha256"] != mfp.get("system_sha256")
                    )
                ):
                    raise ValueError(
                        f"Reconstructed blueprint drift detected for {sid}: "
                        f"expected user_turns_sha256={mfp.get('user_turns_sha256')}, "
                        f"got {actual_fp['user_turns_sha256']}"
                    )

    out_kept = Path(out_kept)
    out_kept.parent.mkdir(parents=True, exist_ok=True)
    if out_dropped is not None:
        out_dropped = Path(out_dropped)
        out_dropped.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: evaluate every row independently
    passing_by_id: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    passing_without_id: list[dict[str, Any]] = []
    dropped_records: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    per_subtype_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"input": 0, "kept": 0, "dropped": 0}
    )
    total_input = 0

    with input_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            total_input += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                reason_counts["invalid_json"] += 1
                dropped_records.append(
                    {"line": line_no, "regate_reasons": [f"invalid_json:{exc}"]}
                )
                continue
            if not isinstance(rec, dict):
                reason_counts["non_object"] += 1
                dropped_records.append(
                    {"line": line_no, "regate_reasons": ["non_object"]}
                )
                continue

            st = str(rec.get("subtype") or "unknown")
            rid = str(rec.get("id") or "")
            per_subtype_counts[st]["input"] += 1

            errs: list[str] = []
            if rid and rid in manifest_excl:
                errs.append(f"manifest_excluded_scenario_id:{manifest_excl[rid]}")
            if manifest_fps and rid:
                mfp = manifest_fps.get(rid)
                if mfp is None:
                    errs.append("manifest_unknown_scenario_id")
                else:
                    h_cnt = int(mfp.get("history_turns_count") or 0)
                    rfp = compute_record_prompt_fingerprint(
                        rec, history_turns_count=h_cnt
                    )
                    if (
                        rfp["subtype"] != mfp.get("subtype")
                        or rfp["user_turns_sha256"] != mfp.get("user_turns_sha256")
                        or (
                            "history_sha256" in mfp
                            and rfp["history_sha256"] != mfp.get("history_sha256")
                        )
                        or (
                            "system_sha256" in mfp
                            and rfp["system_sha256"] != mfp.get("system_sha256")
                        )
                    ):
                        errs.append("regate_blueprint_fingerprint_mismatch")
            if smoke_index.record_count > 0 and smoke_index.overlaps_record(rec):
                errs.append("smoke_overlap")
            errs.extend(
                verify_trajectory(
                    rec,
                    max_tokens=max_tokens,
                    validate_sft=True,
                    leakage_guard=guard,
                )
            )
            errs.extend(verify_resumed_trajectory(rec, bp=bp_by_id.get(rid)))
            errs = list(dict.fromkeys(errs))

            if errs:
                per_subtype_counts[st]["dropped"] += 1
                for e in errs:
                    reason_counts[e.split(":", 1)[0]] += 1
                dropped_records.append({**rec, "regate_reasons": errs})
            else:
                if rid:
                    passing_by_id[rid].append((line_no, rec))
                else:
                    passing_without_id.append(rec)

    # Pass 2: select at most ONE valid attempt per scenario_id by stable deterministic rule;
    # drop every extra duplicate with 'duplicate_scenario_id'.
    kept_with_order: list[tuple[int, dict[str, Any]]] = []
    for rid, cands in passing_by_id.items():
        ranked = sorted(cands, key=lambda pair: _stable_attempt_sort_key(pair[1], pair[0]))
        winner_line, winner_rec = ranked[0]
        kept_with_order.append((winner_line, winner_rec))
        st_w = str(winner_rec.get("subtype") or "unknown")
        per_subtype_counts[st_w]["kept"] += 1
        for dup_line, dup_rec in ranked[1:]:
            st_d = str(dup_rec.get("subtype") or "unknown")
            per_subtype_counts[st_d]["dropped"] += 1
            reason_counts["duplicate_scenario_id"] += 1
            dropped_records.append(
                {**dup_rec, "regate_reasons": ["duplicate_scenario_id"]}
            )

    kept_with_order.sort(key=lambda pair: pair[0])
    kept_records = [r for _, r in kept_with_order] + passing_without_id
    for r in passing_without_id:
        per_subtype_counts[str(r.get("subtype") or "unknown")]["kept"] += 1

    with out_kept.open("w", encoding="utf-8") as kfh:
        for rec in kept_records:
            kfh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if out_dropped is not None:
        with out_dropped.open("w", encoding="utf-8") as dfh:
            for rec in dropped_records:
                dfh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    report = {
        "input": str(input_path),
        "out_kept": str(out_kept),
        "out_dropped": str(out_dropped) if out_dropped is not None else None,
        "manifest": str(manifest_path) if manifest_path is not None else None,
        "blueprints_loaded": len(bp_by_id),
        "manifest_excluded_ids_count": len(manifest_excl),
        "total_input": total_input,
        "kept": len(kept_records),
        "dropped": len(dropped_records),
        "keep_rate": round(len(kept_records) / total_input, 4) if total_input else 0.0,
        "reason_counts": dict(reason_counts.most_common()),
        "per_subtype": dict(sorted(per_subtype_counts.items())),
    }
    if report_out is not None:
        report_out = Path(report_out)
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline CPU re-gating for Capri teacher JSONL")
    p.add_argument("--input", type=Path, required=True, help="Saved teacher JSONL to re-gate")
    p.add_argument("--out-kept", type=Path, required=True, help="Output JSONL for passing records")
    p.add_argument("--out-dropped", type=Path, default=None, help="Optional JSONL for dropped records")
    p.add_argument("--report-out", type=Path, default=None, help="Optional JSON summary report")
    p.add_argument("--manifest", type=Path, default=None, help="Optional Stage B SHA-256 run manifest JSON")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--compact-ratio", type=float, default=0.0)
    p.add_argument("--use-fixed-full", action="store_true")
    p.add_argument("--subtypes", type=str, default=None)
    p.add_argument("--per-subtype", type=int, default=None)
    p.add_argument("--subtype-counts-json", type=Path, default=None)
    p.add_argument("--exclude-jsonl", action="append", default=[])
    p.add_argument("--evals-root", type=Path, default=DEFAULT_EVALS_ROOT)
    p.add_argument("--no-leakage-guard", action="store_true")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--max-per-last-user-prompt", type=int, default=2)
    p.add_argument("--pool-profile", choices=("default", "stage_b3"), default="default")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    subtype_list = (
        [s.strip() for s in args.subtypes.split(",") if s.strip()] if args.subtypes else None
    )
    subtype_counts_map: dict[str, int] | None = None
    if args.subtype_counts_json:
        raw_sc = json.loads(args.subtype_counts_json.read_text(encoding="utf-8"))
        if isinstance(raw_sc, dict) and isinstance(raw_sc.get("subtype_counts"), dict):
            raw_sc = raw_sc["subtype_counts"]
        subtype_counts_map = {str(k): int(v) for k, v in raw_sc.items()}
    report = regate_jsonl(
        args.input,
        out_kept=args.out_kept,
        out_dropped=args.out_dropped,
        report_out=args.report_out,
        manifest_path=args.manifest,
        seed=args.seed,
        count=args.count,
        compact_ratio=args.compact_ratio,
        use_fixed_full=args.use_fixed_full,
        subtypes=subtype_list,
        per_subtype=args.per_subtype,
        subtype_counts=subtype_counts_map,
        exclude_jsonl=args.exclude_jsonl,
        evals_root=args.evals_root,
        use_leakage_guard=not args.no_leakage_guard,
        max_tokens=args.max_tokens,
        max_per_last_user_prompt=args.max_per_last_user_prompt,
        pool_profile=args.pool_profile,
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
