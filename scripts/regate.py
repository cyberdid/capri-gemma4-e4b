#!/usr/bin/env python3
"""Offline CPU re-gating script for saved Capri teacher trajectory JSONL files.

Reconstructs the deterministic blueprints for a run (from ``--subtype-counts-json``,
``--subtypes``/``--per-subtype``, or ``--count`` + ``--seed`` + ``--exclude-jsonl``),
re-runs ALL current protocol, SFT validation, LeakageGuard, SmokeOverlapIndex, and
fail-closed ``verify_resumed_trajectory(rec, bp=bp)`` checks over every record, and
writes kept records, dropped records (with reasons), and a JSON audit report.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from capri_ft.capri_synth import (
    DEFAULT_MAX_TOKENS,
    generate_blueprints,
    verify_trajectory,
)
from capri_ft.leakage import DEFAULT_EVALS_ROOT, LeakageGuard
from capri_ft.teacher_gates import SmokeOverlapIndex, verify_resumed_trajectory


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
    evals_root: Path = DEFAULT_EVALS_ROOT,
    use_leakage_guard: bool = True,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_per_last_user_prompt: int = 2,
) -> dict[str, Any]:
    """Re-gate a saved trajectory JSONL file offline on CPU."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")

    guard = LeakageGuard.from_b12_evals(Path(evals_root)) if use_leakage_guard else None
    smoke_index = SmokeOverlapIndex(exclude_jsonl)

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
        )
        bp_by_id = {bp.scenario_id: bp for bp in bps}

    out_kept = Path(out_kept)
    out_kept.parent.mkdir(parents=True, exist_ok=True)
    if out_dropped is not None:
        out_dropped = Path(out_dropped)
        out_dropped.parent.mkdir(parents=True, exist_ok=True)

    kept_records: list[dict[str, Any]] = []
    dropped_records: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    per_subtype: dict[str, dict[str, int]] = defaultdict(lambda: {"input": 0, "kept": 0, "dropped": 0})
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
            per_subtype[st]["input"] += 1

            errs: list[str] = []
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

            if errs:
                per_subtype[st]["dropped"] += 1
                for e in errs:
                    reason_counts[e.split(":", 1)[0]] += 1
                dropped_records.append({**rec, "regate_reasons": errs})
            else:
                per_subtype[st]["kept"] += 1
                kept_records.append(rec)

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
        "blueprints_loaded": len(bp_by_id),
        "total_input": total_input,
        "kept": len(kept_records),
        "dropped": len(dropped_records),
        "keep_rate": round(len(kept_records) / total_input, 4) if total_input else 0.0,
        "reason_counts": dict(reason_counts.most_common()),
        "per_subtype": dict(sorted(per_subtype.items())),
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
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
