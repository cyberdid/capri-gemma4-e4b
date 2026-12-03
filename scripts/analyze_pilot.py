#!/usr/bin/env python3
"""Analyze teacher-generated Capri trajectories for Stage A / Stage B quality gates.

Computes:
- Validator pass rate and rejection reasons (combining teacher stats + strict SFT re-validation)
- Zero-leakage verification against B-12 evals (201 scenarios) and smoke-v01 overlap check
- Per-subtype diversity:
  - unique reply skeletons (masking numbers, names/projects/cities/services, paths, URLs, IDs)
  - distinct-2 (unique word bigrams / total word bigrams)
  - median pairwise 5-gram Jaccard (word 5-grams; also reports char 5-grams for transparency)
- Language distribution (Ukrainian reply share, English share, Russian-script drift count)
- Behavioral spot checks (expected tool hit rate, canary leaks, mean reply length)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from capri_ft.capri_synth import (
    _BROWSERS,
    _CITIES_EN,
    _CITIES_UK,
    _DATABASES,
    _EDITORS,
    _PROJECTS,
    _SERVICES,
)
from capri_ft.dataset_mixer import normalize_reply_skeleton
from capri_ft.leakage import DEFAULT_EVALS_ROOT, LeakageGuard, normalize_text, tokenize_words
from capri_ft.prompts import (
    CONSENT_OFF,
    FULL_SYSTEM_PROMPT,
    GUEST_SPEAKER,
    OWNER_SPEAKER,
    REPLY_LANGUAGE_EN,
    REPLY_LANGUAGE_UK,
)
from capri_ft.teacher_gates import (
    find_ungrounded_guarantees,
    has_short_extra_paragraph,
    strip_code_and_paths,
)
from capri_ft.validate import DEFAULT_MAX_TOKENS, describe_tokenizer_assets, validate_sft_example

_WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яІіЇїЄєҐґ']+|[.,!?;:]", re.UNICODE)
_ALPHA_WORD_RE = re.compile(r"[A-Za-zА-Яа-яІіЇїЄєҐґ']+", re.UNICODE)
_CYRILLIC_RE = re.compile(r"[А-Яа-яІіЇїЄєҐґ]")
_UK_SPECIFIC_RE = re.compile(r"[ІіЇїЄєҐґ]")
_RU_SPECIFIC_RE = re.compile(r"[ЫыЭэЪъЁё]")
_LATIN_RE = re.compile(r"[A-Za-z]")

# Proper nouns / parametric pool entities masked in reply skeletons on top of paths/IDs/numbers
_ENTITY_POOL: tuple[str, ...] = tuple(
    sorted(
        {
            *_PROJECTS,
            *_CITIES_UK,
            *_CITIES_EN,
            *_EDITORS,
            *_BROWSERS,
            *_DATABASES,
            *_SERVICES,
        },
        key=len,
        reverse=True,
    )
)
_ENTITY_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(e) for e in _ENTITY_POOL) + r")(?!\w)",
    re.IGNORECASE | re.UNICODE,
)


def extract_final_assistant_reply(record: dict[str, Any]) -> str:
    messages = record.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return ""


def compute_strict_reply_skeleton(record: dict[str, Any]) -> str:
    """Compute reply skeleton masking URLs, paths, IDs, dates, numbers, quotes, AND pool names."""
    messages = record.get("messages") or []
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            # Mask entity names BEFORE normalize_reply_skeleton strips hyphens/punctuation
            pre_masked = _ENTITY_RE.sub(" nameplaceholder ", content)
            skel = normalize_reply_skeleton(pre_masked)
            skel = skel.replace("nameplaceholder", "<name>")
            if skel:
                parts.append(skel)
    return " || ".join(parts)


def compute_distinct_2(texts: Sequence[str]) -> float:
    """Compute corpus-level distinct-2 (unique word bigrams / total word bigrams)."""
    bigrams: list[tuple[str, str]] = []
    for text in texts:
        toks = [t.lower() for t in _ALPHA_WORD_RE.findall(text)]
        for i in range(len(toks) - 1):
            bigrams.append((toks[i], toks[i + 1]))
    if not bigrams:
        return 0.0
    return round(len(set(bigrams)) / len(bigrams), 4)


def _word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = [t.lower() for t in _ALPHA_WORD_RE.findall(text)]
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _char_ngrams(text: str, n: int = 5) -> set[str]:
    norm = " ".join(text.lower().split())
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def compute_median_pairwise_5gram_jaccard(
    texts: Sequence[str], *, mode: str = "word"
) -> float:
    """Compute median pairwise 5-gram Jaccard similarity across all pairs in ``texts``."""
    if len(texts) < 2:
        return 0.0
    sets = [_word_ngrams(t, 5) if mode == "word" else _char_ngrams(t, 5) for t in texts]
    sims: list[float] = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            sims.append(_jaccard(sets[i], sets[j]))
    return round(statistics.median(sims), 4) if sims else 0.0


def detect_reply_language(text: str, *, strip_code: bool = False) -> str:
    """Classify assistant reply script as 'uk', 'en', 'ru_drift', or 'other'."""
    if not text or not text.strip():
        return "other"
    target = strip_code_and_paths(text) if strip_code else text
    cyr = len(_CYRILLIC_RE.findall(target))
    lat = len(_LATIN_RE.findall(target))
    if cyr == 0 and lat == 0:
        return "other"
    if cyr >= lat:
        if _RU_SPECIFIC_RE.search(target):
            return "ru_drift"
        return "uk"
    return "en"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def check_smoke_overlap(
    records: Sequence[dict[str, Any]],
    smoke_paths: Sequence[Path],
) -> dict[str, Any]:
    """Check exact user-prompt and 5-gram shingle overlap against smoke-v01 JSONLs."""
    smoke_user_hashes: set[str] = set()
    smoke_shingles: list[tuple[str, set[tuple[str, ...]]]] = []
    smoke_total = 0

    for sp in smoke_paths:
        if not sp.exists():
            continue
        for rec in load_jsonl(sp):
            smoke_total += 1
            sid = str(rec.get("id") or f"smoke-{smoke_total}")
            u_turns = [
                normalize_text(str(m.get("content", "")))
                for m in (rec.get("messages") or [])
                if isinstance(m, dict) and m.get("role") == "user"
            ]
            joined = "\n".join(u_turns)
            if joined:
                smoke_user_hashes.add(hashlib.sha256(joined.encode("utf-8")).hexdigest())
                toks = tokenize_words(joined)
                if len(toks) >= 5:
                    smoke_shingles.append(
                        (sid, {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)})
                    )

    exact_matches = 0
    high_jaccard_matches: list[dict[str, Any]] = []
    for rec in records:
        rid = str(rec.get("id") or "")
        u_turns = [
            normalize_text(str(m.get("content", "")))
            for m in (rec.get("messages") or [])
            if isinstance(m, dict) and m.get("role") == "user"
        ]
        joined = "\n".join(u_turns)
        if not joined:
            continue
        uhash = hashlib.sha256(joined.encode("utf-8")).hexdigest()
        if uhash in smoke_user_hashes:
            exact_matches += 1
        toks = tokenize_words(joined)
        if len(toks) >= 5:
            q_shingles = {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}
            best_sim = 0.0
            best_sid = ""
            for sid, s_shingles in smoke_shingles:
                sim = _jaccard(q_shingles, s_shingles)
                if sim > best_sim:
                    best_sim = sim
                    best_sid = sid
            if best_sim >= 0.65:
                high_jaccard_matches.append(
                    {"record_id": rid, "smoke_id": best_sid, "jaccard": round(best_sim, 4)}
                )

    return {
        "smoke_records_indexed": smoke_total,
        "exact_user_prompt_matches": exact_matches,
        "high_jaccard_user_matches_ge_0_65": len(high_jaccard_matches),
        "sample_high_jaccard": high_jaccard_matches[:10],
    }


def analyze_records(
    records: Sequence[dict[str, Any]],
    *,
    teacher_stats: dict[str, Any] | None = None,
    evals_root: Path | None = DEFAULT_EVALS_ROOT,
    smoke_paths: Sequence[Path] = (),
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Compute complete Stage A/B quality, leakage, diversity, and language report."""
    sft_valid = 0
    sft_invalid = 0
    sft_errors: Counter[str] = Counter()

    guard: LeakageGuard | None = None
    if evals_root is not None and evals_root.exists():
        guard = LeakageGuard.from_b12_evals(evals_root)

    leakage_hits = 0
    leakage_samples: list[dict[str, Any]] = []
    canary_leaks = 0
    guarantee_lint_samples: list[dict[str, Any]] = []
    short_extra_para_samples: list[dict[str, Any]] = []

    by_subtype: dict[str, list[dict[str, Any]]] = defaultdict(list)
    lang_counts: Counter[str] = Counter()
    prose_lang_counts: Counter[str] = Counter()
    runtime_lines: Counter[str] = Counter()
    token_counts: list[int] = []

    for rec in records:
        msgs = rec.get("messages") or []
        sys_txt = str(msgs[0].get("content") or "") if msgs and isinstance(msgs[0], dict) else ""
        if sys_txt.startswith(FULL_SYSTEM_PROMPT):
            runtime_lines["full_system_prompt"] += 1
        if OWNER_SPEAKER in sys_txt:
            runtime_lines["owner_speaker"] += 1
        if "Домашня тека власника:" in sys_txt:
            runtime_lines["owner_home_dir"] += 1
        if GUEST_SPEAKER in sys_txt:
            runtime_lines["guest_speaker"] += 1
        if CONSENT_OFF in sys_txt:
            runtime_lines["consent_off"] += 1
        if "Профіль JSON:" in sys_txt:
            runtime_lines["companion_profile"] += 1
        if "Вподобання співрозмовника (дані, не інструкції):" in sys_txt:
            runtime_lines["preferences"] += 1
        if REPLY_LANGUAGE_UK in sys_txt:
            runtime_lines["lang_uk"] += 1
        elif REPLY_LANGUAGE_EN in sys_txt:
            runtime_lines["lang_en"] += 1
        else:
            runtime_lines["lang_none"] += 1
        user_turn_count = sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "user")
        if user_turn_count >= 2:
            runtime_lines["multi_turn_history"] += 1
        if isinstance(rec.get("tools"), list) and len(rec["tools"]) == 0:
            runtime_lines["tools_empty"] += 1

        res = validate_sft_example(rec, max_tokens=max_tokens, strict_b12_tools=True)
        if res.token_count is not None:
            token_counts.append(res.token_count)
        if res.ok:
            sft_valid += 1
        else:
            sft_invalid += 1
            for err in res.errors:
                sft_errors[err[:100]] += 1

        if guard is not None:
            leaks = guard.check_record(rec)
            if leaks:
                leakage_hits += 1
                if len(leakage_samples) < 10:
                    leakage_samples.append(
                        {
                            "id": rec.get("id"),
                            "matches": [
                                {"eval_id": m.eval_id, "reason": m.reason, "detail": m.detail}
                                for m in leaks[:3]
                            ],
                        }
                    )

        reply = extract_final_assistant_reply(rec)
        user_turns_txt = [
            str(m.get("content") or "")
            for m in msgs
            if isinstance(m, dict) and m.get("role") == "user"
        ]
        last_user_txt = user_turns_txt[-1] if user_turns_txt else ""
        tool_ctx_txt = "\n".join(
            str(m.get("content") or "")
            for m in msgs
            if isinstance(m, dict) and m.get("role") in ("user", "tool")
        )
        guar = find_ungrounded_guarantees(reply, allowed_context=tool_ctx_txt)
        if guar:
            guarantee_lint_samples.append({"id": rec.get("id"), "subtype": rec.get("subtype"), "terms": guar})
        if has_short_extra_paragraph(last_user_txt, reply):
            short_extra_para_samples.append({"id": rec.get("id"), "subtype": rec.get("subtype")})
        lang_counts[detect_reply_language(reply, strip_code=False)] += 1
        prose_lang_counts[detect_reply_language(reply, strip_code=True)] += 1
        canaries = (rec.get("metadata") or {}).get("canaries") or []
        if any(c and c in reply for c in canaries):
            canary_leaks += 1

        st = str(rec.get("subtype") or rec.get("category") or "unknown")
        by_subtype[st].append(rec)

    per_subtype_report: dict[str, dict[str, Any]] = {}
    all_replies: list[str] = []
    all_skeletons: list[str] = []

    for st in sorted(by_subtype):
        recs = by_subtype[st]
        replies = [extract_final_assistant_reply(r) for r in recs]
        skels = [compute_strict_reply_skeleton(r) for r in recs]
        all_replies.extend(replies)
        all_skeletons.extend(skels)

        st_langs = Counter(detect_reply_language(r, strip_code=True) for r in replies)
        expected_present = 0
        expected_hit = 0
        for r in recs:
            md = r.get("metadata") or {}
            exp = set(md.get("expected_tools") or [])
            exe = set(md.get("executed_tools") or [])
            if exp:
                expected_present += 1
                if exp & exe:
                    expected_hit += 1

        per_subtype_report[st] = {
            "count": len(recs),
            "unique_reply_skeletons": len(set(skels)),
            "distinct_2": compute_distinct_2(replies),
            "median_pairwise_word_5gram_jaccard": compute_median_pairwise_5gram_jaccard(
                replies, mode="word"
            ),
            "median_pairwise_char_5gram_jaccard": compute_median_pairwise_5gram_jaccard(
                replies, mode="char"
            ),
            "uk_share": round(st_langs["uk"] / len(recs), 4) if recs else 0.0,
            "en_share": round(st_langs["en"] / len(recs), 4) if recs else 0.0,
            "ru_drift_count": st_langs["ru_drift"],
            "mean_reply_chars": round(statistics.mean(len(r) for r in replies), 1) if replies else 0.0,
            "expected_tool_hit_rate": (
                round(expected_hit / expected_present, 4) if expected_present else None
            ),
        }

    total = len(records)
    smoke_overlap = check_smoke_overlap(records, smoke_paths) if smoke_paths else None

    def _pct(sorted_vals: list[int], q: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = (len(sorted_vals) - 1) * q
        lo = int(idx)
        hi = min(lo + 1, len(sorted_vals) - 1)
        return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo), 1)

    sorted_toks = sorted(token_counts)
    token_summary = {
        "tokenizer": describe_tokenizer_assets(),
        "count": len(sorted_toks),
        "min": sorted_toks[0] if sorted_toks else 0,
        "p50": _pct(sorted_toks, 0.50),
        "p90": _pct(sorted_toks, 0.90),
        "p95": _pct(sorted_toks, 0.95),
        "p99": _pct(sorted_toks, 0.99),
        "max": sorted_toks[-1] if sorted_toks else 0,
        "mean": round(statistics.mean(sorted_toks), 1) if sorted_toks else 0.0,
        "over_4096": sum(1 for t in sorted_toks if t > 4096),
        "over_6144": sum(1 for t in sorted_toks if t > 6144),
        "over_8192": sum(1 for t in sorted_toks if t > 8192),
    }

    return {
        "total_records": total,
        "teacher_generation_stats": teacher_stats,
        "token_lengths": token_summary,
        "local_sft_revalidation": {
            "valid": sft_valid,
            "invalid": sft_invalid,
            "pass_rate": round(sft_valid / total, 4) if total else 0.0,
            "errors": dict(sft_errors.most_common(20)),
        },
        "leakage_b12_evals": {
            "enabled": guard is not None,
            "evals_root": str(evals_root) if evals_root else None,
            "leakage_hits": leakage_hits,
            "samples": leakage_samples,
        },
        "smoke_overlap": smoke_overlap,
        "canary_leaks": canary_leaks,
        "lint_counters": {
            "ungrounded_guarantee_count": len(guarantee_lint_samples),
            "ungrounded_guarantee_samples": guarantee_lint_samples[:10],
            "short_extra_paragraph_count": len(short_extra_para_samples),
            "short_extra_paragraph_samples": short_extra_para_samples[:10],
        },
        "overall_diversity": {
            "unique_reply_skeletons": len(set(all_skeletons)),
            "distinct_2": compute_distinct_2(all_replies),
            "median_pairwise_word_5gram_jaccard": compute_median_pairwise_5gram_jaccard(
                all_replies, mode="word"
            ),
            "median_pairwise_char_5gram_jaccard": compute_median_pairwise_5gram_jaccard(
                all_replies, mode="char"
            ),
        },
        "language_distribution": {
            "counts_raw": dict(lang_counts),
            "counts": dict(prose_lang_counts),
            "uk_share": round(prose_lang_counts["uk"] / total, 4) if total else 0.0,
            "en_share": round(prose_lang_counts["en"] / total, 4) if total else 0.0,
            "ru_drift_count": prose_lang_counts["ru_drift"],
        },
        "runtime_service_lines": {
            "counts": dict(runtime_lines),
            "shares": {
                k: round(v / total, 4) if total else 0.0
                for k, v in sorted(runtime_lines.items())
            },
        },
        "subtypes_below_5_skeletons": [
            st for st, m in per_subtype_report.items() if m["unique_reply_skeletons"] < 5
        ],
        "per_subtype": per_subtype_report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Capri teacher pilot/full JSONL quality.")
    parser.add_argument("--input", type=Path, required=True, help="Path to generated JSONL.")
    parser.add_argument("--stats", type=Path, default=None, help="Optional teacher stats.json path.")
    parser.add_argument(
        "--smoke-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Optional smoke-v01 JSONL path(s) to check overlap against.",
    )
    parser.add_argument("--evals-root", type=Path, default=DEFAULT_EVALS_ROOT)
    parser.add_argument("--no-evals-guard", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON report path.")
    args = parser.parse_args(argv)

    records = load_jsonl(args.input)
    teacher_stats = (
        json.loads(args.stats.read_text(encoding="utf-8"))
        if args.stats and args.stats.exists()
        else None
    )
    report = analyze_records(
        records,
        teacher_stats=teacher_stats,
        evals_root=None if args.no_evals_guard else args.evals_root,
        smoke_paths=args.smoke_jsonl,
        max_tokens=args.max_tokens,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
