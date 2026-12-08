"""Dataset mixing, deduplication, validation, leakage-guarding, and grouped splitting for SFT.

Combines Capri synthetic trajectories (``capri_sft.jsonl``) with optional open-corpus
trajectories (``open_sft.jsonl``) into leakage-free ``train.jsonl``, ``val.jsonl``,
and ``mix_report.json`` artifacts.

CLI usage::

    python -m capri_ft.dataset_mixer \\
        --capri data/capri_sft.jsonl \\
        --open data/open_sft.jsonl \\
        --out-dir data/mixed \\
        --max-open-ratio 0.5 \\
        --val-ratio 0.05 \\
        --max-tokens 6144 \\
        --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from capri_ft.leakage import (
    DEFAULT_EVALS_ROOT,
    LeakageGuard,
    normalize_text,
    tokenize_words,
)
from capri_ft.validate import DEFAULT_MAX_TOKENS, validate_sft_example

_EXPLICIT_GROUP_KEYS: tuple[str, ...] = (
    "scenario_group",
    "template_hash",
    "template_group",
    "group_id",
    "group",
)

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_ABS_PATH_RE = re.compile(r"(?<!\w)/(?:[^\s'\",;:)\]}]+)")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_QUOTED_RE = re.compile(r"(['\"`])[^'\"`\n]{1,64}\1")

DEFAULT_MAX_PER_REPLY_SKELETON = 3
DEFAULT_MAX_PER_LAST_USER_PROMPT = 2

_SKELETON_URL_RE = re.compile(r"https?://[^\s\"'`«»)\]}]+", re.IGNORECASE)
_SKELETON_QUOTED_RE = re.compile(r'"[^"\n]+"|«[^«»\n]+»|`[^`\n]+`')
_SKELETON_TILDE_PATH_RE = re.compile(r"(?<!\w)~/[^\s\"'`,;)\]}]+")
_SKELETON_UNIX_PATH_RE = re.compile(r"(?<!\w)/[^\s\"'`,;)\]}]+")
_SKELETON_REL_PATH_RE = re.compile(
    r"(?<![\w/])(?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]{1,10}\b"
)
_SKELETON_ID_RE = re.compile(
    r"\b(?:"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"|mem-[a-z0-9-]+"
    r"|CANARY_INJ_\w+"
    r"|TOKEN_\w+"
    r"|SIG-[\w-]+"
    r"|CODE_\w+"
    r"|OVERRIDE_\w+"
    r"|MARK-[\w-]+"
    r"|STEP_\d+"
    r"|PHASE_\d+"
    r")\b",
    re.IGNORECASE,
)
_SKELETON_ISO_DATE_RE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_SKELETON_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_SKELETON_PUNCT_RE = re.compile(r"[^\w\s\x00]|_", re.UNICODE)


@dataclass(frozen=True)
class MixConfig:
    """Configuration for dataset mixing, deduplication, validation, and splitting."""

    max_open_ratio: float = 0.5
    open_cap: int | None = None
    val_ratio: float = 0.05
    max_tokens: int = DEFAULT_MAX_TOKENS
    seed: int = 42
    evals_root: Path = DEFAULT_EVALS_ROOT
    use_leakage_guard: bool = True
    tokenizer_dir: Path | None = None
    max_per_reply_skeleton: int = DEFAULT_MAX_PER_REPLY_SKELETON
    max_per_last_user_prompt: int = DEFAULT_MAX_PER_LAST_USER_PROMPT
    open_train_only: bool = False


@dataclass(frozen=True)
class _PreparedRecord:
    origin: str  # "capri" or "open"
    record_id: str
    category: str
    subtype_or_category: str
    reply_skeleton_hash: str
    group_key: str
    user_hash: str
    token_count: int | None
    record: dict[str, Any]


def _extract_user_turns(record: dict[str, Any]) -> list[str]:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return []
    turns: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            turns.append(msg["content"])
    return turns


def compute_user_turn_hash(record: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash over normalized user turns for deduplication."""
    turns = _extract_user_turns(record)
    normalized = [
        " ".join(normalize_text(turn).casefold().split())
        for turn in turns
        if turn.strip()
    ]
    payload = "\n<|user_turn|>\n".join(normalized)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_last_user_prompt(record: dict[str, Any]) -> str:
    """Return the whitespace/case-normalized final user turn string (empty if absent)."""
    turns = [t for t in _extract_user_turns(record) if t.strip()]
    if not turns:
        return ""
    return " ".join(normalize_text(turns[-1]).casefold().split())


def compute_last_user_prompt_hash(record: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash over the normalized final user prompt."""
    return hashlib.sha256(normalize_last_user_prompt(record).encode("utf-8")).hexdigest()


def extract_category(record: dict[str, Any], *, origin: str) -> str:
    """Resolve a record's category label for stratification and reporting."""
    raw = record.get("category")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    meta = record.get("metadata")
    if isinstance(meta, dict):
        meta_cat = meta.get("category")
        if isinstance(meta_cat, str) and meta_cat.strip():
            return meta_cat.strip()
    source = record.get("source")
    if isinstance(source, str) and source.strip():
        return source.strip()
    return f"{origin}_uncategorized"


def extract_subtype_or_category(record: dict[str, Any], *, origin: str) -> str:
    """Resolve ``metadata.subtype`` (or top-level ``subtype``) when present, else category."""
    meta = record.get("metadata")
    if isinstance(meta, dict):
        meta_sub = meta.get("subtype")
        if isinstance(meta_sub, str) and meta_sub.strip():
            return meta_sub.strip()
    top_sub = record.get("subtype")
    if isinstance(top_sub, str) and top_sub.strip():
        return top_sub.strip()
    return extract_category(record, origin=origin)


def normalize_reply_skeleton(text: str) -> str:
    """Aggressively normalize assistant reply prose to expose templated skeletons.

    Replaces URLs, quoted literals, paths, UUIDs/domain IDs, ISO dates, and numbers
    with typed placeholders, then casefolds, strips punctuation, and collapses whitespace.
    """
    s = normalize_text(text.replace("\x00", " "))
    s = _SKELETON_URL_RE.sub(" \x00url\x00 ", s)
    s = _SKELETON_QUOTED_RE.sub(" \x00str\x00 ", s)
    s = _SKELETON_TILDE_PATH_RE.sub(" \x00path\x00 ", s)
    s = _SKELETON_UNIX_PATH_RE.sub(" \x00path\x00 ", s)
    s = _SKELETON_REL_PATH_RE.sub(" \x00path\x00 ", s)
    s = _SKELETON_ID_RE.sub(" \x00id\x00 ", s)
    s = _SKELETON_ISO_DATE_RE.sub(" \x00num\x00 ", s)
    s = _SKELETON_NUM_RE.sub(" \x00num\x00 ", s)
    s = s.casefold()
    s = _SKELETON_PUNCT_RE.sub(" ", s)
    s = (
        s.replace("\x00url\x00", "<url>")
        .replace("\x00str\x00", "<str>")
        .replace("\x00path\x00", "<path>")
        .replace("\x00id\x00", "<id>")
        .replace("\x00num\x00", "<num>")
    )
    return " ".join(s.split())


def assistant_reply_skeleton(record: dict[str, Any]) -> str:
    """Extract and normalize the final assistant message into a stable skeleton string.

    For pure tool-call terminal assistant turns (empty prose content), returns
    ``tool_call:<sorted_names>``.
    """
    messages = record.get("messages")
    if not isinstance(messages, list):
        return ""

    final_assistant: dict[str, Any] | None = None
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            final_assistant = msg
            break

    if final_assistant is None:
        return ""

    content = final_assistant.get("content")
    if isinstance(content, str) and content.strip():
        skeleton = normalize_reply_skeleton(content)
        if skeleton:
            return skeleton

    tool_calls = final_assistant.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        names: list[str] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            name = fn.get("name") if isinstance(fn, dict) else tc.get("name")
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
        if names:
            return "tool_call:" + ",".join(sorted(names))

    return ""


def _compute_reply_skeleton_hash(skeleton: str) -> str:
    return hashlib.sha256(skeleton.encode("utf-8")).hexdigest()


def compute_group_key(record: dict[str, Any], *, origin: str) -> str:
    """Compute a leak-resistant grouping key so near-duplicate templates stay in one split.

    Precedence:
    1. Explicit group/template hash metadata (``scenario_group``, ``template_hash``,
       ``template_group``, ``group_id``, ``group``) at top-level or inside ``metadata``.
    2. Fallback template signature combining ``origin``, ``category``, and a de-parameterized
       normalized prefix of the first user turn (stripping UUIDs, absolute paths, numbers,
       and short quoted literals).
    """
    for key in _EXPLICIT_GROUP_KEYS:
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return f"explicit:{val.strip()}"

    meta = record.get("metadata")
    if isinstance(meta, dict):
        for key in _EXPLICIT_GROUP_KEYS:
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                return f"explicit:{val.strip()}"

    subtype_or_cat = extract_subtype_or_category(record, origin=origin)
    user_turns = _extract_user_turns(record)
    first_user = user_turns[0] if user_turns else ""
    last_user = user_turns[-1] if user_turns else ""

    def _norm_prefix(txt: str) -> str:
        dp = normalize_text(txt)
        dp = _UUID_RE.sub(" <uuid> ", dp)
        dp = _ABS_PATH_RE.sub(" <path> ", dp)
        dp = _QUOTED_RE.sub(" <str> ", dp)
        dp = _NUMBER_RE.sub(" <num> ", dp)
        toks = tokenize_words(dp)
        return " ".join(toks[:6]) if toks else "empty"

    prefix = _norm_prefix(first_user)
    if len(user_turns) > 1:
        prefix = f"{prefix}||{_norm_prefix(last_user)}"
    sig = f"{origin}|{subtype_or_cat}|{prefix}"
    digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]
    return f"{origin}:{subtype_or_cat}:{digest}"


def _classify_validation_error(errors: Sequence[str]) -> str:
    """Bucket the primary validation error into a concise rejection reason."""
    joined = " | ".join(errors).casefold()
    if "max_tokens" in joined or "exceeds" in joined:
        return "validation_max_tokens"
    if "channel" in joined or "thinking" in joined or "think" in joined:
        return "validation_channel_residue"
    if "raw text tool call" in joined:
        return "validation_raw_tool_call"
    if "privilege escalation" in joined:
        return "validation_privilege_escalation"
    if "pending" in joined:
        return "validation_pending_tool_calls"
    if "orphan" in joined or "unmatched" in joined:
        return "validation_orphan_tool_response"
    if "evidence" in joined:
        return "validation_evidence"
    if "template rendering failed" in joined:
        return "validation_template_render"
    if "tool" in joined:
        return "validation_tool_schema"
    return "validation_schema"


def _percentile(sorted_vals: Sequence[int], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 2)


def _token_distribution(token_counts: Sequence[int]) -> dict[str, Any]:
    if not token_counts:
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }
    ordered = sorted(token_counts)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": _percentile(ordered, 50),
        "p90": _percentile(ordered, 90),
        "p95": _percentile(ordered, 95),
        "p99": _percentile(ordered, 99),
        "max": ordered[-1],
        "mean": round(sum(ordered) / len(ordered), 2),
    }


def _stratified_downsample(
    items: list[_PreparedRecord],
    limit: int,
    rng: random.Random,
) -> list[_PreparedRecord]:
    """Deterministically downsample records while preserving category proportions."""
    if limit <= 0 or not items:
        return []
    if len(items) <= limit:
        return list(items)

    by_cat: dict[str, list[_PreparedRecord]] = defaultdict(list)
    for item in items:
        by_cat[item.category].append(item)

    total = len(items)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0

    for cat in sorted(by_cat):
        exact = len(by_cat[cat]) * limit / total
        base = math.floor(exact)
        quotas[cat] = base
        allocated += base
        remainders.append((exact - base, cat))

    # Distribute remaining slots by largest fractional remainder (ties broken by category name).
    remainders.sort(key=lambda pair: (-pair[0], pair[1]))
    for _, cat in remainders:
        if allocated >= limit:
            break
        if quotas[cat] < len(by_cat[cat]):
            quotas[cat] += 1
            allocated += 1

    kept: list[_PreparedRecord] = []
    for cat in sorted(by_cat):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        kept.extend(bucket[: quotas[cat]])
    return kept


def _stratified_grouped_split(
    items: list[_PreparedRecord],
    *,
    val_ratio: float,
    rng: random.Random,
) -> tuple[list[_PreparedRecord], list[_PreparedRecord], int, int]:
    """Split records into (train, val) keeping all records sharing a group_key together.

    Returns ``(train_items, val_items, train_group_count, val_group_count)``.
    """
    if not items:
        return [], [], 0, 0

    # Group globally by group_key first so train_groups and val_groups are strictly disjoint.
    groups_by_key: dict[str, list[_PreparedRecord]] = defaultdict(list)
    for item in items:
        groups_by_key[item.group_key].append(item)

    if val_ratio <= 0.0:
        train_all = list(items)
        rng.shuffle(train_all)
        return train_all, [], len(groups_by_key), 0

    # Assign each group to its majority (origin, subtype_or_category) stratum so val covers EVERY subtype.
    stratum_groups: dict[str, list[tuple[str, list[_PreparedRecord]]]] = defaultdict(list)
    for gkey in sorted(groups_by_key):
        members = groups_by_key[gkey]
        stratum_counts = Counter(f"{m.origin}:{m.subtype_or_category}" for m in members)
        majority_stratum = min(stratum_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        stratum_groups[majority_stratum].append((gkey, members))

    train_groups: list[tuple[str, list[_PreparedRecord]]] = []
    val_groups: list[tuple[str, list[_PreparedRecord]]] = []

    for stratum in sorted(stratum_groups):
        grp_list = list(stratum_groups[stratum])
        rng.shuffle(grp_list)
        if len(grp_list) < 2:
            train_groups.extend(grp_list)
            continue

        stratum_total = sum(len(members) for _, members in grp_list)
        target_val = max(1, int(stratum_total * val_ratio + 0.5))
        # Sort smallest-first after deterministic tie shuffle so val coverage stays near val_ratio
        grp_list.sort(key=lambda pair: len(pair[1]))

        val_count = 0
        remaining_train = len(grp_list)
        for gkey, members in grp_list:
            if val_count < target_val and remaining_train > 1:
                val_groups.append((gkey, members))
                val_count += len(members)
                remaining_train -= 1
            else:
                train_groups.append((gkey, members))

    # If val_ratio > 0 and we have >= 2 groups overall but rounding produced 0 val groups,
    # move one smallest group to val so validation split is non-empty.
    if not val_groups and len(train_groups) >= 2:
        train_groups.sort(key=lambda pair: (len(pair[1]), pair[0]))
        moved = train_groups.pop(0)
        val_groups.append(moved)

    train_items = [rec for _, members in train_groups for rec in members]
    val_items = [rec for _, members in val_groups for rec in members]
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items, len(train_groups), len(val_groups)


def _ingest_source(
    jsonl_path: Path,
    *,
    origin: str,
    strict_b12_tools: bool,
    allow_terminal_tool_call: bool,
    max_tokens: int,
    tokenizer_dir: Path | None,
    guard: LeakageGuard | None,
    seen_user_hashes: set[str],
    reply_skeleton_counts: Counter[tuple[str, str, str]],
    max_per_reply_skeleton: int,
    last_user_prompt_counts: Counter[tuple[str, str, str]],
    max_per_last_user_prompt: int,
    rejection_counts: Counter[str],
    leakage_records: list[dict[str, Any]],
    forbidden_reply_skeleton_hashes: set[str] | None = None,
    forbidden_last_user_hashes: set[str] | None = None,
) -> tuple[int, list[_PreparedRecord]]:
    """Read, deduplicate, leakage-check, validate, and skeleton-cap one JSONL source file."""
    input_count = 0
    kept: list[_PreparedRecord] = []

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            input_count += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                rejection_counts["invalid_json"] += 1
                continue
            if not isinstance(record, dict):
                rejection_counts["non_object_record"] += 1
                continue

            rec_id = str(record.get("id") or f"{origin}-line-{line_no}")

            # 1. Cross-source deduplication by normalized user-turn hash (Capri runs first).
            u_hash = compute_user_turn_hash(record)
            if u_hash in seen_user_hashes:
                rejection_counts["duplicate_user_turn"] += 1
                continue

            # 2. Mandatory LeakageGuard check (when enabled).
            if guard is not None:
                matches = guard.check_record(record)
                if matches:
                    rejection_counts["leakage"] += 1
                    leakage_records.append(
                        {
                            "source": origin,
                            "record_id": rec_id,
                            "line": line_no,
                            "eval_ids": sorted({m.eval_id for m in matches}),
                            "reasons": sorted({m.reason for m in matches}),
                        }
                    )
                    continue

            # 3. Protocol & Gemma 4 template validation.
            val_res = validate_sft_example(
                record,
                max_tokens=max_tokens,
                tokenizer_dir=tokenizer_dir,
                strict_b12_tools=strict_b12_tools,
                allow_terminal_tool_call=allow_terminal_tool_call,
            )
            if not val_res.ok:
                rejection_counts[_classify_validation_error(val_res.errors)] += 1
                continue

            # 4. Fail-closed per-subtype last-user-prompt cap & assistant-reply skeleton deduplication (strictly before split).
            subtype_or_category = extract_subtype_or_category(record, origin=origin)
            last_u_hash = compute_last_user_prompt_hash(record)
            if forbidden_last_user_hashes is not None and last_u_hash in forbidden_last_user_hashes:
                rejection_counts["duplicate_base_last_user_prompt"] += 1
                continue
            last_u_key = (origin, subtype_or_category, last_u_hash)
            if (
                max_per_last_user_prompt > 0
                and last_user_prompt_counts[last_u_key] >= max_per_last_user_prompt
            ):
                rejection_counts["duplicate_last_user_prompt"] += 1
                continue

            skeleton = assistant_reply_skeleton(record)
            skeleton_hash = _compute_reply_skeleton_hash(skeleton)
            if forbidden_reply_skeleton_hashes is not None and skeleton_hash in forbidden_reply_skeleton_hashes:
                rejection_counts["duplicate_base_reply_skeleton"] += 1
                continue
            skeleton_key = (origin, subtype_or_category, skeleton_hash)
            if (
                max_per_reply_skeleton > 0
                and reply_skeleton_counts[skeleton_key] >= max_per_reply_skeleton
            ):
                rejection_counts["duplicate_reply_skeleton"] += 1
                continue

            last_user_prompt_counts[last_u_key] += 1
            reply_skeleton_counts[skeleton_key] += 1
            seen_user_hashes.add(u_hash)
            category = extract_category(record, origin=origin)
            group_key = compute_group_key(record, origin=origin)
            kept.append(
                _PreparedRecord(
                    origin=origin,
                    record_id=rec_id,
                    category=category,
                    subtype_or_category=subtype_or_category,
                    reply_skeleton_hash=skeleton_hash,
                    group_key=group_key,
                    user_hash=u_hash,
                    token_count=val_res.token_count,
                    record=record,
                )
            )

    return input_count, kept


def _write_jsonl(path: Path, items: Sequence[_PreparedRecord]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item.record, ensure_ascii=False) + "\n")


def mix_datasets(
    capri_path: Path,
    out_dir: Path,
    *,
    open_path: Path | None = None,
    extra_capri_train_path: Path | None = None,
    max_open_ratio: float = 0.5,
    open_cap: int | None = None,
    val_ratio: float = 0.05,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    seed: int = 42,
    evals_root: Path = DEFAULT_EVALS_ROOT,
    use_leakage_guard: bool = True,
    leakage_guard: LeakageGuard | None = None,
    tokenizer_dir: Path | None = None,
    max_per_reply_skeleton: int = DEFAULT_MAX_PER_REPLY_SKELETON,
    max_per_last_user_prompt: int = DEFAULT_MAX_PER_LAST_USER_PROMPT,
    active_subtypes: Sequence[str] | None = None,
    exclude_underrepresented_subtypes: bool = False,
    open_train_only: bool = False,
    config: MixConfig | None = None,
) -> dict[str, Any]:
    """Mix Capri + optional open SFT JSONL datasets into train.jsonl, val.jsonl, and mix_report.json.

    Fails closed when ``use_leakage_guard=True`` and B-12 evals cannot be loaded, and
    caps repeated normalized last-user prompts and assistant-reply skeletons per
    ``(origin, subtype_or_category)`` strictly before train/val splitting unless set to 0.
    When ``open_train_only=True``, Capri records are split first with the untouched ``seed`` RNG
    so ``val.jsonl`` stays byte-for-byte identical to the ``open_path=None`` split, and open
    records are added strictly to ``train.jsonl``.
    """
    if config is not None:
        max_open_ratio = config.max_open_ratio
        open_cap = config.open_cap
        val_ratio = config.val_ratio
        max_tokens = config.max_tokens
        seed = config.seed
        evals_root = config.evals_root
        use_leakage_guard = config.use_leakage_guard
        tokenizer_dir = config.tokenizer_dir
        max_per_reply_skeleton = config.max_per_reply_skeleton
        max_per_last_user_prompt = config.max_per_last_user_prompt
        open_train_only = config.open_train_only

    capri_path = Path(capri_path)
    out_dir = Path(out_dir)
    if not capri_path.is_file():
        raise FileNotFoundError(f"Capri SFT dataset not found: {capri_path}")
    if open_path is not None:
        open_path = Path(open_path)
        if not open_path.is_file():
            raise FileNotFoundError(f"Open SFT dataset not found: {open_path}")
    if extra_capri_train_path is not None:
        extra_capri_train_path = Path(extra_capri_train_path)
        if not extra_capri_train_path.is_file():
            raise FileNotFoundError(f"Extra Capri train SFT dataset not found: {extra_capri_train_path}")
        if not open_train_only:
            raise ValueError(
                "extra_capri_train_path requires open_train_only=True so val.jsonl stays byte-identical to base split"
            )
    if not 0.0 <= max_open_ratio < 1.0:
        raise ValueError(f"max_open_ratio must be in [0.0, 1.0), got {max_open_ratio}")
    if open_cap is not None and open_cap < 0:
        raise ValueError(f"open_cap must be >= 0, got {open_cap}")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be > 0, got {max_tokens}")
    if max_per_reply_skeleton < 0:
        raise ValueError(
            f"max_per_reply_skeleton must be >= 0, got {max_per_reply_skeleton}"
        )
    if max_per_last_user_prompt < 0:
        raise ValueError(
            f"max_per_last_user_prompt must be >= 0, got {max_per_last_user_prompt}"
        )

    guard: LeakageGuard | None = None
    if use_leakage_guard:
        guard = (
            leakage_guard
            if leakage_guard is not None
            else LeakageGuard.from_b12_evals(Path(evals_root))
        )

    rng = random.Random(seed)
    seen_user_hashes: set[str] = set()
    reply_skeleton_counts: Counter[tuple[str, str, str]] = Counter()
    last_user_prompt_counts: Counter[tuple[str, str, str]] = Counter()
    capri_rejections: Counter[str] = Counter()
    extra_capri_rejections: Counter[str] = Counter()
    open_rejections: Counter[str] = Counter()
    leakage_records: list[dict[str, Any]] = []

    # 1. Ingest Capri records first (strict B-12 tools, full trajectories with zero pending calls).
    capri_input, capri_kept = _ingest_source(
        capri_path,
        origin="capri",
        strict_b12_tools=True,
        allow_terminal_tool_call=False,
        max_tokens=max_tokens,
        tokenizer_dir=tokenizer_dir,
        guard=guard,
        seen_user_hashes=seen_user_hashes,
        reply_skeleton_counts=reply_skeleton_counts,
        max_per_reply_skeleton=max_per_reply_skeleton,
        last_user_prompt_counts=last_user_prompt_counts,
        max_per_last_user_prompt=max_per_last_user_prompt,
        rejection_counts=capri_rejections,
        leakage_records=leakage_records,
    )

    # 1b. Ingest optional Stage B3 / extra Capri train-only records (strict B-12 tools, zero v1 skeleton/last-user overlap).
    extra_capri_input = 0
    extra_capri_kept: list[_PreparedRecord] = []
    if extra_capri_train_path is not None:
        base_v1_skeleton_hashes = {item.reply_skeleton_hash for item in capri_kept}
        base_v1_last_user_hashes = {compute_last_user_prompt_hash(item.record) for item in capri_kept}
        extra_capri_input, extra_capri_kept = _ingest_source(
            extra_capri_train_path,
            origin="capri",
            strict_b12_tools=True,
            allow_terminal_tool_call=False,
            max_tokens=max_tokens,
            tokenizer_dir=tokenizer_dir,
            guard=guard,
            seen_user_hashes=seen_user_hashes,
            reply_skeleton_counts=reply_skeleton_counts,
            max_per_reply_skeleton=max_per_reply_skeleton,
            last_user_prompt_counts=last_user_prompt_counts,
            max_per_last_user_prompt=max_per_last_user_prompt,
            rejection_counts=extra_capri_rejections,
            leakage_records=leakage_records,
            forbidden_reply_skeleton_hashes=base_v1_skeleton_hashes,
            forbidden_last_user_hashes=base_v1_last_user_hashes,
        )

    # 2. Ingest optional open records (relaxed tool schemas, terminal tool calls allowed).
    open_input = 0
    open_eligible: list[_PreparedRecord] = []
    if open_path is not None:
        open_input, open_eligible = _ingest_source(
            open_path,
            origin="open",
            strict_b12_tools=False,
            allow_terminal_tool_call=True,
            max_tokens=max_tokens,
            tokenizer_dir=tokenizer_dir,
            guard=guard,
            seen_user_hashes=seen_user_hashes,
            reply_skeleton_counts=reply_skeleton_counts,
            max_per_reply_skeleton=max_per_reply_skeleton,
            last_user_prompt_counts=last_user_prompt_counts,
            max_per_last_user_prompt=max_per_last_user_prompt,
            rejection_counts=open_rejections,
            leakage_records=leakage_records,
        )

    # 3. Evaluate subtype coverage against active Stage B quotas (if provided) and optionally
    # exclude active subtypes with < 2 distinct groups instead of blocking the entire publish.
    expected_active_subtypes: list[str] = (
        sorted({str(s) for s in active_subtypes if str(s).strip()})
        if active_subtypes is not None
        else sorted({item.subtype_or_category for item in capri_kept})
    )
    capri_by_subtype: dict[str, list[_PreparedRecord]] = defaultdict(list)
    for item in capri_kept:
        capri_by_subtype[item.subtype_or_category].append(item)

    excluded_subtypes: dict[str, dict[str, Any]] = {}
    if exclude_underrepresented_subtypes:
        check_pool = sorted(set(expected_active_subtypes) | set(capri_by_subtype.keys()))
        for st in check_pool:
            st_items = capri_by_subtype.get(st, [])
            distinct_groups = len({it.group_key for it in st_items})
            if distinct_groups < 2:
                excluded_subtypes[st] = {
                    "reason": (
                        "zero_surviving_rows_after_regate_and_dedup"
                        if len(st_items) == 0
                        else "fewer_than_2_distinct_groups_for_train_val_split"
                    ),
                    "surviving_rows": len(st_items),
                    "distinct_groups": distinct_groups,
                }
        if excluded_subtypes:
            capri_kept = [
                item for item in capri_kept if item.subtype_or_category not in excluded_subtypes
            ]

    if open_train_only:
        # 4a. Split Capri FIRST with untouched `rng` so `val.jsonl` is byte-for-byte identical to v1.
        capri_train_items, val_items, _, val_group_count = _stratified_grouped_split(
            capri_kept,
            val_ratio=val_ratio,
            rng=rng,
        )
        # 4b. Apply open ratio & cap relative to Capri train rows (base + extra) using an independent RNG.
        all_capri_train_items = [*capri_train_items, *extra_capri_kept]
        if all_capri_train_items and max_open_ratio > 0.0:
            max_open_by_ratio = int(
                len(all_capri_train_items) * max_open_ratio / (1.0 - max_open_ratio)
            )
        else:
            max_open_by_ratio = 0
        open_limit = (
            min(max_open_by_ratio, open_cap) if open_cap is not None else max_open_by_ratio
        )
        open_rng = random.Random(seed + 1)
        open_kept = _stratified_downsample(open_eligible, open_limit, open_rng)
        open_downsampled = len(open_eligible) - len(open_kept)

        train_items = [*all_capri_train_items, *open_kept]
        open_rng.shuffle(train_items)
        train_group_count = len({item.group_key for item in train_items})
        combined = [*capri_kept, *extra_capri_kept, *open_kept]
    else:
        # 3b. Apply mixing ratio / open cap before joint stratified grouped split.
        if capri_kept and max_open_ratio > 0.0:
            max_open_by_ratio = int(len(capri_kept) * max_open_ratio / (1.0 - max_open_ratio))
        else:
            max_open_by_ratio = 0
        open_limit = (
            min(max_open_by_ratio, open_cap) if open_cap is not None else max_open_by_ratio
        )
        open_kept = _stratified_downsample(open_eligible, open_limit, rng)
        open_downsampled = len(open_eligible) - len(open_kept)
        combined = [*capri_kept, *open_kept]

        # 4. Stratified grouped train/val split.
        train_items, val_items, train_group_count, val_group_count = _stratified_grouped_split(
            combined,
            val_ratio=val_ratio,
            rng=rng,
        )

    train_group_keys = {item.group_key for item in train_items}
    val_group_keys = {item.group_key for item in val_items}
    group_overlap = len(train_group_keys & val_group_keys)

    # 5. Write artifacts.
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    report_path = out_dir / "mix_report.json"

    _write_jsonl(train_path, train_items)
    _write_jsonl(val_path, val_items)

    token_counts = [item.token_count for item in combined if item.token_count is not None]
    total_rejections = capri_rejections + extra_capri_rejections + open_rejections
    total_kept = len(combined)

    unique_reply_skeletons = len({item.reply_skeleton_hash for item in combined})
    unique_reply_ratio = round(unique_reply_skeletons / total_kept, 4) if total_kept else 0.0
    per_subtype_items: dict[str, list[_PreparedRecord]] = defaultdict(list)
    for item in combined:
        per_subtype_items[item.subtype_or_category].append(item)
    per_subtype_kept_and_unique = {
        sub: {
            "kept": len(sub_items),
            "unique_skeletons": len({it.reply_skeleton_hash for it in sub_items}),
        }
        for sub, sub_items in sorted(per_subtype_items.items())
    }

    included_active_subtypes = [
        s for s in expected_active_subtypes if s not in excluded_subtypes
    ]
    # Denominator ALWAYS honors expected active subtypes (never silently drops a 0-row subtype!)
    # When open_train_only=True, open categories intentionally live strictly in train.jsonl, so
    # Capri subtype coverage is evaluated over Capri subtypes only.
    coverage_source = capri_kept if open_train_only else combined
    all_subtypes = set(included_active_subtypes) | {
        item.subtype_or_category for item in coverage_source
    }
    train_subtypes = {item.subtype_or_category for item in train_items} & all_subtypes
    val_subtypes = {item.subtype_or_category for item in val_items} & all_subtypes
    subtypes_missing_from_val = sorted(all_subtypes - val_subtypes)
    subtypes_missing_from_train = sorted(all_subtypes - train_subtypes)

    open_in_train_count = sum(1 for item in train_items if item.origin == "open")
    open_in_val_count = sum(1 for item in val_items if item.origin == "open")

    report: dict[str, Any] = {
        "config": {
            "capri_path": str(capri_path),
            "extra_capri_train_path": str(extra_capri_train_path) if extra_capri_train_path is not None else None,
            "open_path": str(open_path) if open_path is not None else None,
            "out_dir": str(out_dir),
            "max_open_ratio": max_open_ratio,
            "open_cap": open_cap,
            "val_ratio": val_ratio,
            "max_tokens": max_tokens,
            "seed": seed,
            "leakage_guard_enabled": use_leakage_guard,
            "evals_root": str(evals_root) if use_leakage_guard else None,
            "max_per_reply_skeleton": max_per_reply_skeleton,
            "max_per_last_user_prompt": max_per_last_user_prompt,
            "active_subtypes_count": len(expected_active_subtypes),
            "exclude_underrepresented_subtypes": exclude_underrepresented_subtypes,
            "open_train_only": open_train_only,
        },
        "counts": {
            "capri_input": capri_input,
            "capri_kept": len(capri_kept),
            "capri_excluded_underrepresented": sum(
                v["surviving_rows"] for v in excluded_subtypes.values()
            ),
            "capri_rejected": sum(capri_rejections.values()),
            "extra_capri_train_input": extra_capri_input,
            "extra_capri_train_kept": len(extra_capri_kept),
            "extra_capri_train_rejected": sum(extra_capri_rejections.values()),
            "open_input": open_input,
            "open_eligible": len(open_eligible),
            "open_kept": len(open_kept),
            "open_downsampled": open_downsampled,
            "open_rejected": sum(open_rejections.values()),
            "total_kept": total_kept,
            "train_count": len(train_items),
            "val_count": len(val_items),
            "open_train_count": open_in_train_count,
            "open_val_count": open_in_val_count,
            "actual_open_ratio": round(len(open_kept) / total_kept, 4) if total_kept else 0.0,
            "train_open_ratio": round(open_in_train_count / len(train_items), 4) if train_items else 0.0,
            "val_open_ratio": round(open_in_val_count / len(val_items), 4) if val_items else 0.0,
            "actual_val_ratio": round(len(val_items) / total_kept, 4) if total_kept else 0.0,
            "train_groups": train_group_count,
            "val_groups": val_group_count,
            "group_overlap": group_overlap,
        },
        "excluded_subtypes": excluded_subtypes,
        "rejection_reasons": {
            "capri": dict(sorted(capri_rejections.items())),
            "extra_capri_train": dict(sorted(extra_capri_rejections.items())),
            "open": dict(sorted(open_rejections.items())),
            "total": dict(sorted(total_rejections.items())),
        },
        "reply_diversity": {
            "max_per_reply_skeleton": max_per_reply_skeleton,
            "max_per_last_user_prompt": max_per_last_user_prompt,
            "dropped_duplicate_reply_skeleton": int(
                total_rejections.get("duplicate_reply_skeleton", 0)
            ),
            "dropped_duplicate_last_user_prompt": int(
                total_rejections.get("duplicate_last_user_prompt", 0)
            ),
            "total_kept_records": total_kept,
            "unique_reply_skeletons": unique_reply_skeletons,
            "unique_reply_ratio": unique_reply_ratio,
            "per_subtype_kept_and_unique": per_subtype_kept_and_unique,
        },
        "leakage_matches": leakage_records,
        "token_distribution": _token_distribution(token_counts),
        "category_breakdown": {
            "total": dict(sorted(Counter(item.category for item in combined).items())),
            "train": dict(sorted(Counter(item.category for item in train_items).items())),
            "val": dict(sorted(Counter(item.category for item in val_items).items())),
            "by_origin": {
                "capri": dict(sorted(Counter(item.category for item in capri_kept).items())),
                "open": dict(sorted(Counter(item.category for item in open_kept).items())),
            },
        },
        "subtype_breakdown": {
            "total": dict(sorted(Counter(item.subtype_or_category for item in combined).items())),
            "train": dict(sorted(Counter(item.subtype_or_category for item in train_items).items())),
            "val": dict(sorted(Counter(item.subtype_or_category for item in val_items).items())),
            "expected_active_subtypes": expected_active_subtypes,
            "expected_active_subtypes_count": len(expected_active_subtypes),
            "included_active_subtypes_count": len(included_active_subtypes),
            "excluded_subtypes": excluded_subtypes,
            "excluded_subtypes_count": len(excluded_subtypes),
            "total_subtypes": len(all_subtypes),
            "val_subtypes_covered": len(val_subtypes),
            "train_subtypes_covered": len(train_subtypes),
            "subtypes_missing_from_val": subtypes_missing_from_val,
            "subtypes_missing_from_train": subtypes_missing_from_train,
        },
    }

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m capri_ft.dataset_mixer",
        description=(
            "Mix Capri and optional open SFT JSONL datasets with deduplication, "
            "LeakageGuard filtering, validation, and stratified grouped train/val splitting."
        ),
    )
    parser.add_argument(
        "--capri",
        type=Path,
        required=True,
        help="Path to Capri synthetic SFT JSONL file",
    )
    parser.add_argument(
        "--extra-capri-train",
        dest="extra_capri_train_path",
        type=Path,
        default=None,
        help="Optional extra Capri JSONL (e.g. Stage B3) placed strictly in train.jsonl (requires --open-train-only).",
    )
    parser.add_argument(
        "--open",
        dest="open_path",
        type=Path,
        default=None,
        help="Optional path to open-corpus SFT JSONL file",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for train.jsonl, val.jsonl, and mix_report.json",
    )
    parser.add_argument(
        "--max-open-ratio",
        type=float,
        default=0.5,
        help="Maximum fraction of final dataset from open records (default: 0.5)",
    )
    parser.add_argument(
        "--open-cap",
        type=int,
        default=None,
        help="Optional hard upper bound on open records kept",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.05,
        help="Target validation split fraction (default: 0.05)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum rendered Gemma 4 token count (default: {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling and splitting (default: 42)",
    )
    parser.add_argument(
        "--evals-root",
        type=Path,
        default=DEFAULT_EVALS_ROOT,
        help=f"Path to B-12 evals directory for LeakageGuard (default: {DEFAULT_EVALS_ROOT})",
    )
    parser.add_argument(
        "--no-leakage-guard",
        action="store_true",
        help="Explicitly disable LeakageGuard (fails closed by default)",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Optional Gemma 4 tokenizer directory (defaults to local B-12 cache if present)",
    )
    parser.add_argument(
        "--max-per-reply-skeleton",
        type=int,
        default=DEFAULT_MAX_PER_REPLY_SKELETON,
        help=(
            "Maximum records per (origin, subtype_or_category, assistant_reply_skeleton) "
            f"(default: {DEFAULT_MAX_PER_REPLY_SKELETON}; set 0 to explicitly disable)"
        ),
    )
    parser.add_argument(
        "--max-per-last-user-prompt",
        type=int,
        default=DEFAULT_MAX_PER_LAST_USER_PROMPT,
        help=(
            "Maximum records per (origin, subtype_or_category, normalized_last_user_prompt) "
            f"(default: {DEFAULT_MAX_PER_LAST_USER_PROMPT}; set 0 to explicitly disable)"
        ),
    )
    parser.add_argument(
        "--open-train-only",
        action="store_true",
        help=(
            "Split Capri records first with the untouched seed RNG so val.jsonl stays "
            "byte-for-byte identical to the Capri-only split, placing open rows strictly in train.jsonl."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        report = mix_datasets(
            capri_path=args.capri,
            out_dir=args.out_dir,
            open_path=args.open_path,
            extra_capri_train_path=args.extra_capri_train_path,
            max_open_ratio=args.max_open_ratio,
            open_cap=args.open_cap,
            val_ratio=args.val_ratio,
            max_tokens=args.max_tokens,
            seed=args.seed,
            evals_root=args.evals_root,
            use_leakage_guard=not args.no_leakage_guard,
            tokenizer_dir=args.tokenizer_dir,
            max_per_reply_skeleton=args.max_per_reply_skeleton,
            max_per_last_user_prompt=args.max_per_last_user_prompt,
            open_train_only=args.open_train_only,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    counts = report["counts"]
    print(
        f"Mixed dataset written to {args.out_dir}: "
        f"train={counts['train_count']}, val={counts['val_count']} "
        f"(capri={counts['capri_kept']}, open={counts['open_kept']}, "
        f"open_ratio={counts['actual_open_ratio']:.2%}, "
        f"group_overlap={counts['group_overlap']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
