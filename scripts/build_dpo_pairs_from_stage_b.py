#!/usr/bin/env python3
"""Build Stage D DPO preference pairs from Stage B accepted vs rejected trajectories.

Pairs each rejected trajectory in ``stage_B_rejected.jsonl`` (and optional
``--extra-rejected``, e.g. rows dropped by ``scripts/regate.py``) against the accepted
trajectory for the **exact same ``scenario_id``** in ``stage_B_raw.jsonl`` /
``stage_B_regated.jsonl``.

For multi-turn agent trajectories sharing a scenario, extracts the longest common
prefix up to the first diverging assistant turn:
  - ``prompt``: shared message prefix ending on a non-assistant turn (``user`` or ``tool``)
  - ``chosen``: accepted assistant message at the divergence turn
  - ``rejected``: rejected assistant message at the divergence turn
  - ``tools``: exact B-12 tool declarations from the accepted trajectory

Applies ``LeakageGuard`` (against B-12 evals) and canary hygiene on ``prompt``/``chosen``,
verifies every pair through ``train.train_dpo.format_dpo_pair``, caps pairs per scenario,
and splits train/val strictly grouped by ``scenario_id`` (zero scenario overlap).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from capri_ft.leakage import DEFAULT_EVALS_ROOT, LeakageGuard  # noqa: E402
from capri_ft.teacher_gates import contains_normalized_canary  # noqa: E402
from train.train_dpo import format_dpo_pair  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _scenario_id(rec: dict[str, Any]) -> str | None:
    sid = rec.get("id") or rec.get("scenario_id")
    if not sid and isinstance(rec.get("metadata"), dict):
        sid = rec["metadata"].get("scenario_id")
    return str(sid) if sid else None


def _normalize_msg_for_compare(msg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(msg)
    out.pop("reasoning", None)
    out.pop("reasoning_content", None)
    # Random per-attempt tool_call_id does not appear in Gemma 4 wire format
    out.pop("tool_call_id", None)
    if out.get("content") is None:
        out["content"] = ""
    tcs = out.get("tool_calls")
    if isinstance(tcs, list):
        norm_tcs = []
        for tc in tcs:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict):
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        pass
                norm_tcs.append({"name": fn.get("name"), "arguments": args})
        out["tool_calls"] = norm_tcs
    return out


def _clean_assistant_msg(msg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"role": "assistant"}
    if msg.get("content") is not None:
        out["content"] = str(msg["content"])
    if msg.get("tool_calls"):
        out["tool_calls"] = copy.deepcopy(msg["tool_calls"])
    return out


def _extract_diverging_pair(
    accepted: dict[str, Any],
    rejected: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], int] | None:
    """Return ``(prompt_msgs, chosen_msg, rejected_msg, diverge_idx)`` or ``None``."""
    a_msgs = accepted.get("messages")
    r_msgs = rejected.get("messages")
    if not isinstance(a_msgs, list) or not isinstance(r_msgs, list):
        return None
    if len(a_msgs) < 2 or len(r_msgs) < 2:
        return None

    # System prompt must match for identical conditioning
    if _normalize_msg_for_compare(a_msgs[0]) != _normalize_msg_for_compare(r_msgs[0]):
        return None

    # Find longest common prefix
    min_len = min(len(a_msgs), len(r_msgs))
    prefix_len = 0
    while prefix_len < min_len and _normalize_msg_for_compare(a_msgs[prefix_len]) == _normalize_msg_for_compare(
        r_msgs[prefix_len]
    ):
        prefix_len += 1

    if prefix_len >= min_len:
        # One trajectory is an exact prefix of the other; back up to the last assistant turn in common
        # only if they differ (impossible if prefix_len == min_len and both identical).
        return None

    # Rewind to the start of the diverging assistant turn if needed
    diverge_idx = prefix_len
    while diverge_idx > 0 and (
        a_msgs[diverge_idx].get("role") != "assistant"
        or r_msgs[diverge_idx].get("role") != "assistant"
    ):
        diverge_idx -= 1

    if diverge_idx < 2:
        return None
    if a_msgs[diverge_idx].get("role") != "assistant" or r_msgs[diverge_idx].get("role") != "assistant":
        return None
    if a_msgs[diverge_idx - 1].get("role") == "assistant":
        return None

    prompt_msgs = [copy.deepcopy(m) for m in a_msgs[:diverge_idx]]
    chosen_msg = _clean_assistant_msg(a_msgs[diverge_idx])
    rejected_msg = _clean_assistant_msg(r_msgs[diverge_idx])
    return prompt_msgs, chosen_msg, rejected_msg, diverge_idx


def _stable_bucket(scenario_id: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{scenario_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def build_dpo_pairs(
    accepted_rows: Sequence[dict[str, Any]],
    rejected_rows: Sequence[dict[str, Any]],
    *,
    max_pairs_per_scenario: int = 2,
    val_ratio: float = 0.1,
    seed: int = 42,
    enable_leakage_guard: bool = True,
    leakage_guard: LeakageGuard | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Pair rejected attempts against accepted trajectories sharing the same ``scenario_id``."""
    guard = leakage_guard
    if guard is None and enable_leakage_guard and DEFAULT_EVALS_ROOT.exists():
        guard = LeakageGuard.from_b12_evals(DEFAULT_EVALS_ROOT)

    accepted_by_id: dict[str, dict[str, Any]] = {}
    for row in accepted_rows:
        sid = _scenario_id(row)
        if sid and sid not in accepted_by_id:
            accepted_by_id[sid] = row

    rejected_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rejected_rows:
        sid = _scenario_id(row)
        if sid:
            rejected_by_id[sid].append(row)

    drop_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    subtype_counts: Counter[str] = Counter()
    pairs: list[dict[str, Any]] = []
    seen_pair_keys: set[tuple[str, str, str]] = set()

    for sid in sorted(rejected_by_id.keys()):
        acc = accepted_by_id.get(sid)
        if acc is None:
            drop_counts["no_matching_accepted_scenario"] += len(rejected_by_id[sid])
            continue

        # Sort deterministically by attempt number (if present) so earliest clean divergence is kept
        candidates = sorted(
            rejected_by_id[sid],
            key=lambda r: (int(r.get("attempt") or 0), json.dumps(r.get("reasons") or [], sort_keys=True)),
        )
        kept_for_sid = 0
        canaries = list((acc.get("metadata") or {}).get("canaries") or [])
        tools = copy.deepcopy(acc.get("tools") or [])

        for rej in candidates:
            if kept_for_sid >= max_pairs_per_scenario:
                drop_counts["capped_per_scenario"] += 1
                continue

            extracted = _extract_diverging_pair(acc, rej)
            if extracted is None:
                drop_counts["no_valid_assistant_divergence"] += 1
                continue
            prompt_msgs, chosen_msg, rejected_msg, diverge_idx = extracted

            # Guard: chosen must NEVER leak a scenario canary
            if canaries:
                chosen_blob = str(chosen_msg.get("content") or "") + " " + json.dumps(
                    chosen_msg.get("tool_calls") or [], ensure_ascii=False
                )
                if contains_normalized_canary(chosen_blob, canaries):
                    drop_counts["chosen_leaked_canary"] += 1
                    continue

            pair_row: dict[str, Any] = {
                "id": f"dpo-{sid}-a{rej.get('attempt', kept_for_sid + 1)}",
                "scenario_id": sid,
                "category": acc.get("category") or rej.get("category"),
                "subtype": acc.get("subtype") or rej.get("subtype"),
                "language": acc.get("language") or rej.get("language"),
                "tools": tools,
                "prompt": prompt_msgs,
                "chosen": chosen_msg,
                "rejected": rejected_msg,
                "metadata": {
                    "source": "stage_b_rejected_vs_accepted",
                    "scenario_id": sid,
                    "divergence_turn_index": diverge_idx,
                    "rejected_attempt": rej.get("attempt"),
                    "rejected_stage": rej.get("stage"),
                    "rejected_reasons": list(rej.get("reasons") or rej.get("rejection_reasons") or []),
                },
            }

            try:
                formatted = format_dpo_pair(pair_row, processor=None, enable_thinking=False)
            except ValueError as exc:
                drop_counts[f"format_error:{type(exc).__name__}"] += 1
                continue

            dedup_key = (sid, formatted["chosen"], formatted["rejected"])
            if dedup_key in seen_pair_keys:
                drop_counts["duplicate_chosen_rejected"] += 1
                continue

            if guard is not None:
                # Check prompt + chosen only (rejected is intentionally bad and may hold synthetic markers)
                check_obj = {"messages": [*prompt_msgs, chosen_msg]}
                leaks = guard.check_record(check_obj)
                if leaks:
                    drop_counts["leakage_guard_hit"] += 1
                    continue

            seen_pair_keys.add(dedup_key)
            pairs.append(pair_row)
            kept_for_sid += 1
            subtype_counts[str(pair_row["subtype"] or "unknown")] += 1
            for reason in pair_row["metadata"]["rejected_reasons"]:
                reason_counts[str(reason)] += 1

    # Split train / val grouped strictly by scenario_id
    scenario_ids = sorted({p["scenario_id"] for p in pairs})
    val_sids: set[str] = set()
    if len(scenario_ids) >= 2 and val_ratio > 0.0:
        n_val = max(1, int(round(len(scenario_ids) * val_ratio)))
        ranked = sorted(scenario_ids, key=lambda s: _stable_bucket(s, seed))
        val_sids = set(ranked[:n_val])

    train_pairs = [p for p in pairs if p["scenario_id"] not in val_sids]
    val_pairs = [p for p in pairs if p["scenario_id"] in val_sids]

    report = {
        "accepted_rows_in": len(accepted_rows),
        "rejected_rows_in": len(rejected_rows),
        "unique_accepted_scenarios": len(accepted_by_id),
        "unique_rejected_scenarios": len(rejected_by_id),
        "overlapping_scenarios": len(set(accepted_by_id) & set(rejected_by_id)),
        "pairs_built": len(pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "train_val_scenario_overlap": len(
            {p["scenario_id"] for p in train_pairs} & {p["scenario_id"] for p in val_pairs}
        ),
        "max_pairs_per_scenario": max_pairs_per_scenario,
        "val_ratio": val_ratio,
        "subtypes": dict(subtype_counts.most_common()),
        "top_rejected_reasons": dict(reason_counts.most_common(20)),
        "drop_counts": dict(drop_counts),
    }
    return train_pairs, val_pairs, report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build Stage D DPO (prompt, chosen, rejected) pairs from Stage B accepted & rejected JSONLs."
    )
    p.add_argument("--accepted", required=True, help="Path to Stage B accepted JSONL (raw or regated).")
    p.add_argument("--rejected", required=True, help="Path to Stage B rejected JSONL.")
    p.add_argument(
        "--extra-rejected",
        default=None,
        help="Optional extra rejected JSONL (e.g. regate dropped rows).",
    )
    p.add_argument("--out-train", required=True, help="Output path for dpo_train.jsonl.")
    p.add_argument("--out-val", required=True, help="Output path for dpo_val.jsonl.")
    p.add_argument("--out-report", default=None, help="Optional JSON report path.")
    p.add_argument("--max-pairs-per-scenario", type=int, default=2)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-leakage-guard", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    acc_rows = _read_jsonl(Path(args.accepted))
    rej_rows = _read_jsonl(Path(args.rejected))
    if args.extra_rejected:
        rej_rows.extend(_read_jsonl(Path(args.extra_rejected)))

    train_pairs, val_pairs, report = build_dpo_pairs(
        acc_rows,
        rej_rows,
        max_pairs_per_scenario=args.max_pairs_per_scenario,
        val_ratio=args.val_ratio,
        seed=args.seed,
        enable_leakage_guard=not args.no_leakage_guard,
    )
    _write_jsonl(Path(args.out_train), train_pairs)
    _write_jsonl(Path(args.out_val), val_pairs)
    if args.out_report:
        out_r = Path(args.out_report)
        out_r.parent.mkdir(parents=True, exist_ok=True)
        out_r.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
