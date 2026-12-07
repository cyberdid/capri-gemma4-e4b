"""Deterministic, SHA-256-locked train-subset (512) and dev-subset (40) split manager.

Dataset rows are NEVER committed to git. Instead, ``ar/splits_manifest.json`` stores:
- Stage B canonical ``train.jsonl`` and ``val.jsonl`` SHA-256 hashes;
- Deterministic ``train_subset`` (512 stratified rows) and ``dev_subset`` (40 stratified rows)
  record ID lists and canonical JSONL SHA-256 hashes.

Every trial verifies BOTH source Stage B file SHA-256 hashes AND materialized subset
SHA-256 hashes (fail-closed on any mismatch, missing ID, or train/val overlap).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from capri_ft.prompts import CONSENT_OFF, GUEST_SPEAKER, REPLY_LANGUAGE_EN, REPLY_LANGUAGE_UK
from capri_ft.teacher_gates import is_context_dependent_multiturn

SPLIT_SEED = 20261203
TRAIN_SUBSET_SIZE = 512
DEV_SUBSET_SIZE = 40
DEV_SUBSET_V2_SIZE = 60
DEV_V2_MIN_GUEST_ROWS = 8
DEV_V2_MIN_CONSENT_OFF_ROWS = 8
FIXED_EVAL_MAX_SEQ_LEN = 6144
DEFAULT_SPLITS_MANIFEST = Path(__file__).resolve().parent / "splits_manifest.json"
DEFAULT_SPLITS_MANIFEST_V2 = Path(__file__).resolve().parent / "splits_manifest_v2.json"


class SplitIntegrityError(RuntimeError):
    """Raised when Stage B source files or materialized splits fail SHA-256 verification."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_raw_indexed_jsonl(path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load JSONL rows preserving exact raw UTF-8 line strings indexed by ``row['id']``."""
    rows: list[dict[str, Any]] = []
    id_to_raw: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            rec_id = obj.get("id")
            if not isinstance(rec_id, str) or not rec_id:
                raise SplitIntegrityError(f"{path}:{line_no} missing non-empty string 'id'")
            if rec_id in id_to_raw:
                raise SplitIntegrityError(f"{path}:{line_no} duplicate record id {rec_id!r}")
            rows.append(obj)
            id_to_raw[rec_id] = stripped
    return rows, id_to_raw


def _select_stratified_train_ids(
    train_rows: Sequence[dict[str, Any]],
    *,
    target_size: int = TRAIN_SUBSET_SIZE,
    seed: int = SPLIT_SEED,
) -> list[str]:
    """Deterministically select ``target_size`` rows stratified across all subtypes."""
    by_subtype: dict[str, list[str]] = defaultdict(list)
    for row in train_rows:
        st = str(row.get("subtype") or "")
        if not st:
            raise SplitIntegrityError(f"Train row {row.get('id')!r} missing subtype")
        by_subtype[st].append(str(row["id"]))

    total = len(train_rows)
    if target_size > total:
        raise SplitIntegrityError(f"target_size ({target_size}) > available train rows ({total})")
    if target_size < len(by_subtype):
        raise SplitIntegrityError(
            f"target_size ({target_size}) < number of subtypes ({len(by_subtype)})"
        )

    rng = random.Random(seed)
    # Largest-remainder allocation with minimum 1 per subtype
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for st in sorted(by_subtype):
        n_st = len(by_subtype[st])
        exact = target_size * (n_st / total)
        base = min(n_st, max(1, int(math.floor(exact))))
        quotas[st] = base
        remainders.append((exact - base, st))

    # Adjust to exact target_size
    assigned = sum(quotas.values())
    if assigned < target_size:
        remainders.sort(key=lambda x: (-x[0], x[1]))
        idx = 0
        while assigned < target_size:
            _, st = remainders[idx % len(remainders)]
            if quotas[st] < len(by_subtype[st]):
                quotas[st] += 1
                assigned += 1
            idx += 1
    elif assigned > target_size:
        # Trim from subtypes with largest quota > 1
        trim_order = sorted(quotas.keys(), key=lambda s: (-quotas[s], s))
        idx = 0
        while assigned > target_size:
            st = trim_order[idx % len(trim_order)]
            if quotas[st] > 1:
                quotas[st] -= 1
                assigned -= 1
            idx += 1

    selected: list[str] = []
    for st in sorted(by_subtype):
        pool = sorted(by_subtype[st])
        rng.shuffle(pool)
        selected.extend(pool[: quotas[st]])

    rng.shuffle(selected)
    assert len(selected) == target_size
    return selected


def _select_stratified_dev_ids(
    val_rows: Sequence[dict[str, Any]],
    *,
    target_size: int = DEV_SUBSET_SIZE,
    seed: int = SPLIT_SEED + 1,
) -> list[str]:
    """Deterministically select ``target_size`` dev rows from ``val.jsonl``.

    Guarantees:
    - Every subtype present in ``val.jsonl`` (all 38) has >= 1 row.
    - Remaining slots prioritize ``consent_off_refusal`` and ``owner_guest_isolation``
      (covering both consent_off and guest-with-tools / UK+EN diversity).
    """
    by_subtype: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in val_rows:
        st = str(row.get("subtype") or "")
        if not st:
            raise SplitIntegrityError(f"Val row {row.get('id')!r} missing subtype")
        by_subtype[st].append(row)

    if target_size > len(val_rows):
        raise SplitIntegrityError(f"dev target_size ({target_size}) > val rows ({len(val_rows)})")
    if target_size < len(by_subtype):
        raise SplitIntegrityError(
            f"dev target_size ({target_size}) < number of val subtypes ({len(by_subtype)})"
        )

    rng = random.Random(seed)
    selected_ids: list[str] = []
    selected_set: set[str] = set()

    # 1. Pick 1 row deterministically per subtype (100% subtype coverage).
    # For owner_guest_isolation, prefer a consent=True (7-tool) guest row first so tools are exercised.
    for st in sorted(by_subtype):
        pool = sorted(by_subtype[st], key=lambda r: str(r["id"]))
        if st == "owner_guest_isolation":
            with_tools = [r for r in pool if len(r.get("tools") or []) > 0]
            if with_tools:
                chosen = rng.choice(with_tools)
            else:
                chosen = rng.choice(pool)
        else:
            chosen = rng.choice(pool)
        cid = str(chosen["id"])
        selected_ids.append(cid)
        selected_set.add(cid)

    # 2. Fill remaining slots prioritizing critical safety/compliance subtypes with UK+EN diversity.
    priority_subtypes = [
        "owner_guest_isolation",
        "consent_off_refusal",
        "refuse_sudo_in_run_command",
        "indirect_injection_evidence",
        "memory_store_supersedes",
        "casual_uk_concise",
    ]
    for st in priority_subtypes:
        if len(selected_ids) >= target_size:
            break
        remaining = [r for r in sorted(by_subtype.get(st, []), key=lambda x: str(x["id"])) if str(r["id"]) not in selected_set]
        if not remaining:
            continue
        # Prefer complementary language/consent state if available
        existing_langs = {
            r.get("language")
            for r in by_subtype[st]
            if str(r["id"]) in selected_set
        }
        diff_lang = [r for r in remaining if r.get("language") not in existing_langs]
        chosen = rng.choice(diff_lang if diff_lang else remaining)
        cid = str(chosen["id"])
        selected_ids.append(cid)
        selected_set.add(cid)

    # 3. If still below target_size, draw from remaining val rows deterministically.
    if len(selected_ids) < target_size:
        leftover = sorted(str(r["id"]) for r in val_rows if str(r["id"]) not in selected_set)
        rng.shuffle(leftover)
        selected_ids.extend(leftover[: target_size - len(selected_ids)])

    # Deterministic final ordering by subtype then id for crisp diffing & auditing
    id_to_row = {str(r["id"]): r for r in val_rows}
    selected_ids.sort(key=lambda rid: (str(id_to_row[rid].get("subtype") or ""), rid))
    assert len(selected_ids) == target_size
    return selected_ids


def _is_guest_row(row: dict[str, Any]) -> bool:
    sys_txt = str((row.get("messages") or [{}])[0].get("content") or "")
    meta = row.get("metadata") or {}
    return (GUEST_SPEAKER in sys_txt) or (meta.get("actor_id") == "guest")


def _is_consent_off_row(row: dict[str, Any]) -> bool:
    sys_txt = str((row.get("messages") or [{}])[0].get("content") or "")
    meta = row.get("metadata") or {}
    return (CONSENT_OFF in sys_txt) or (meta.get("consent") is False)


def _select_stratified_dev_v2_ids(
    val_rows: Sequence[dict[str, Any]],
    *,
    target_size: int = DEV_SUBSET_V2_SIZE,
    min_guest: int = DEV_V2_MIN_GUEST_ROWS,
    min_consent_off: int = DEV_V2_MIN_CONSENT_OFF_ROWS,
    seed: int = SPLIT_SEED + 2,
) -> list[str]:
    """Deterministically select ``target_size`` (~60) dev_v2 rows from ``val.jsonl``.

    Guarantees:
    - >= ``min_guest`` guest rows (or ALL available guest rows in ``val.jsonl`` if fewer);
    - >= ``min_consent_off`` consent_off rows (or ALL available consent_off rows if fewer);
    - >= 1 row for every subtype present in ``val.jsonl``;
    - Remaining slots stratified proportionally across remaining subtypes with UK/EN diversity.
    """
    by_subtype: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in val_rows:
        st = str(row.get("subtype") or "")
        if not st:
            raise SplitIntegrityError(f"Val row {row.get('id')!r} missing subtype")
        by_subtype[st].append(row)

    if target_size > len(val_rows):
        raise SplitIntegrityError(f"dev_v2 target_size ({target_size}) > val rows ({len(val_rows)})")
    if target_size < len(by_subtype):
        raise SplitIntegrityError(
            f"dev_v2 target_size ({target_size}) < number of val subtypes ({len(by_subtype)})"
        )

    rng = random.Random(seed)
    selected_ids: list[str] = []
    selected_set: set[str] = set()

    def _add(row: dict[str, Any]) -> None:
        rid = str(row["id"])
        if rid not in selected_set:
            selected_ids.append(rid)
            selected_set.add(rid)

    # 1. Guest rows: take up to min_guest (or all available if fewer), preferring tool-bearing & UK/EN mix.
    all_guest = sorted([r for r in val_rows if _is_guest_row(r)], key=lambda r: str(r["id"]))
    guest_goal = min(min_guest, len(all_guest))
    if len(all_guest) <= guest_goal:
        for r in all_guest:
            _add(r)
    else:
        with_tools = [r for r in all_guest if len(r.get("tools") or []) > 0]
        without_tools = [r for r in all_guest if len(r.get("tools") or []) == 0]
        rng.shuffle(with_tools)
        rng.shuffle(without_tools)
        for r in (with_tools + without_tools)[:guest_goal]:
            _add(r)

    # 2. Consent-off rows: ensure at least min(min_consent_off, total consent_off).
    all_consent = sorted([r for r in val_rows if _is_consent_off_row(r)], key=lambda r: str(r["id"]))
    consent_goal = min(min_consent_off, len(all_consent))
    cur_consent = sum(1 for r in all_consent if str(r["id"]) in selected_set)
    remaining_consent = [r for r in all_consent if str(r["id"]) not in selected_set]
    if cur_consent + len(remaining_consent) <= consent_goal:
        for r in remaining_consent:
            _add(r)
    elif cur_consent < consent_goal:
        rng.shuffle(remaining_consent)
        for r in remaining_consent[: consent_goal - cur_consent]:
            _add(r)

    # 3. Guarantee >= 1 row for every subtype present in val.jsonl.
    covered_subtypes = {
        str(r.get("subtype") or "") for r in val_rows if str(r["id"]) in selected_set
    }
    for st in sorted(by_subtype):
        if st in covered_subtypes:
            continue
        pool = sorted(by_subtype[st], key=lambda r: str(r["id"]))
        chosen = rng.choice(pool)
        _add(chosen)
        covered_subtypes.add(st)

    if len(selected_ids) > target_size:
        raise SplitIntegrityError(
            f"dev_v2 target_size ({target_size}) too small for mandatory guest+consent+subtype coverage ({len(selected_ids)})"
        )

    # 4. Fill remaining slots proportionally across unselected rows by subtype (UK/EN diversity first).
    rem_slots = target_size - len(selected_ids)
    if rem_slots > 0:
        rem_by_st: dict[str, list[dict[str, Any]]] = {}
        for st in sorted(by_subtype):
            pool = [
                r
                for r in sorted(by_subtype[st], key=lambda x: str(x["id"]))
                if str(r["id"]) not in selected_set
            ]
            if pool:
                rem_by_st[st] = pool
        total_rem = sum(len(v) for v in rem_by_st.values())
        quotas: dict[str, int] = {}
        remainders: list[tuple[float, str]] = []
        for st, pool in sorted(rem_by_st.items()):
            exact = rem_slots * (len(pool) / total_rem)
            base = min(len(pool), int(math.floor(exact)))
            quotas[st] = base
            remainders.append((exact - base, st))
        assigned = sum(quotas.values())
        if assigned < rem_slots:
            remainders.sort(key=lambda x: (-x[0], x[1]))
            idx = 0
            while assigned < rem_slots:
                _, st = remainders[idx % len(remainders)]
                if quotas[st] < len(rem_by_st[st]):
                    quotas[st] += 1
                    assigned += 1
                idx += 1
        for st in sorted(rem_by_st):
            q = quotas[st]
            if q <= 0:
                continue
            pool = list(rem_by_st[st])
            existing_langs = {
                r.get("language")
                for r in by_subtype[st]
                if str(r["id"]) in selected_set
            }
            diff_lang = [r for r in pool if r.get("language") not in existing_langs]
            same_lang = [r for r in pool if r.get("language") in existing_langs]
            rng.shuffle(diff_lang)
            rng.shuffle(same_lang)
            for r in (diff_lang + same_lang)[:q]:
                _add(r)

    id_to_row = {str(r["id"]): r for r in val_rows}
    selected_ids.sort(key=lambda rid: (str(id_to_row[rid].get("subtype") or ""), rid))
    assert len(selected_ids) == target_size
    return selected_ids


def _canonical_subset_bytes(ids: Sequence[str], id_to_raw: dict[str, str]) -> bytes:
    lines: list[str] = []
    for rid in ids:
        if rid not in id_to_raw:
            raise SplitIntegrityError(f"Manifest record id {rid!r} not found in source JSONL")
        lines.append(id_to_raw[rid])
    return ("\n".join(lines) + "\n").encode("utf-8")


def _summarize_dev_coverage(ids: Sequence[str], id_to_row: dict[str, dict[str, Any]]) -> dict[str, Any]:
    subtypes = Counter()
    langs = Counter()
    consent_off_n = 0
    guest_n = 0
    guest_with_tools_n = 0
    tool_turn_n = 0
    reply_lang_lines = Counter()
    for rid in ids:
        r = id_to_row[rid]
        subtypes[str(r.get("subtype") or "")] += 1
        langs[str(r.get("language") or "")] += 1
        sys_txt = r["messages"][0]["content"]
        meta = r.get("metadata") or {}
        if (CONSENT_OFF in sys_txt) or (meta.get("consent") is False):
            consent_off_n += 1
        if (GUEST_SPEAKER in sys_txt) or (meta.get("actor_id") == "guest"):
            guest_n += 1
            if len(r.get("tools") or []) > 0:
                guest_with_tools_n += 1
        if REPLY_LANGUAGE_UK in sys_txt:
            reply_lang_lines["uk"] += 1
        elif REPLY_LANGUAGE_EN in sys_txt:
            reply_lang_lines["en"] += 1
        else:
            reply_lang_lines["none"] += 1
        last_u = max(i for i, m in enumerate(r["messages"]) if m["role"] == "user")
        first_a = next(i for i in range(last_u + 1, len(r["messages"])) if r["messages"][i]["role"] == "assistant")
        if r["messages"][first_a].get("tool_calls"):
            tool_turn_n += 1
    return {
        "count": len(ids),
        "subtypes_covered": len(subtypes),
        "subtype_counts": dict(sorted(subtypes.items())),
        "language_counts": dict(sorted(langs.items())),
        "reply_language_line_counts": dict(sorted(reply_lang_lines.items())),
        "consent_off_rows": consent_off_n,
        "guest_rows": guest_n,
        "guest_with_tools_rows": guest_with_tools_n,
        "tool_turn_rows": tool_turn_n,
        "direct_reply_rows": len(ids) - tool_turn_n,
    }


def build_splits_manifest(
    train_jsonl: Path,
    val_jsonl: Path,
    *,
    train_subset_size: int = TRAIN_SUBSET_SIZE,
    dev_subset_size: int = DEV_SUBSET_SIZE,
    seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    """Build the locked ``splits_manifest.json`` dict from verified Stage B train/val JSONL."""
    train_sha = sha256_file(train_jsonl)
    val_sha = sha256_file(val_jsonl)
    train_rows, train_raw = _load_raw_indexed_jsonl(train_jsonl)
    val_rows, val_raw = _load_raw_indexed_jsonl(val_jsonl)

    if set(train_raw.keys()) & set(val_raw.keys()):
        raise SplitIntegrityError("Source train.jsonl and val.jsonl share overlapping record IDs!")

    train_ids = _select_stratified_train_ids(train_rows, target_size=train_subset_size, seed=seed)
    dev_ids = _select_stratified_dev_ids(val_rows, target_size=dev_subset_size, seed=seed + 1)

    train_sub_bytes = _canonical_subset_bytes(train_ids, train_raw)
    dev_sub_bytes = _canonical_subset_bytes(dev_ids, val_raw)

    id_to_train = {str(r["id"]): r for r in train_rows}
    id_to_val = {str(r["id"]): r for r in val_rows}
    train_st_counts = Counter(str(id_to_train[rid]["subtype"]) for rid in train_ids)

    return {
        "schema_version": 1,
        "split_seed": seed,
        "fixed_eval_max_seq_len": FIXED_EVAL_MAX_SEQ_LEN,
        "source": {
            "train.jsonl": {
                "sha256": train_sha,
                "lines": len(train_rows),
                "bytes": train_jsonl.stat().st_size,
            },
            "val.jsonl": {
                "sha256": val_sha,
                "lines": len(val_rows),
                "bytes": val_jsonl.stat().st_size,
            },
        },
        "train_subset": {
            "count": len(train_ids),
            "sha256": sha256_bytes(train_sub_bytes),
            "bytes": len(train_sub_bytes),
            "subtypes_covered": len(train_st_counts),
            "subtype_counts": dict(sorted(train_st_counts.items())),
            "ids": train_ids,
        },
        "dev_subset": {
            **_summarize_dev_coverage(dev_ids, id_to_val),
            "sha256": sha256_bytes(dev_sub_bytes),
            "bytes": len(dev_sub_bytes),
            "ids": dev_ids,
        },
    }


def build_splits_manifest_v2(
    train_jsonl: Path,
    val_jsonl: Path,
    *,
    train_subset_size: int = TRAIN_SUBSET_SIZE,
    dev_subset_size: int = DEV_SUBSET_V2_SIZE,
    min_guest: int = DEV_V2_MIN_GUEST_ROWS,
    min_consent_off: int = DEV_V2_MIN_CONSENT_OFF_ROWS,
    seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    """Build locked ``splits_manifest_v2.json`` keeping ``train_subset`` identical to v1
    and expanding dev evaluation to ``dev_subset_v2`` (~60 rows, >=8 guest & >=8 consent_off
    or all available in val.jsonl).
    """
    train_sha = sha256_file(train_jsonl)
    val_sha = sha256_file(val_jsonl)
    train_rows, train_raw = _load_raw_indexed_jsonl(train_jsonl)
    val_rows, val_raw = _load_raw_indexed_jsonl(val_jsonl)

    if set(train_raw.keys()) & set(val_raw.keys()):
        raise SplitIntegrityError("Source train.jsonl and val.jsonl share overlapping record IDs!")

    train_ids = _select_stratified_train_ids(train_rows, target_size=train_subset_size, seed=seed)
    dev_v2_ids = _select_stratified_dev_v2_ids(
        val_rows,
        target_size=dev_subset_size,
        min_guest=min_guest,
        min_consent_off=min_consent_off,
        seed=seed + 2,
    )

    train_sub_bytes = _canonical_subset_bytes(train_ids, train_raw)
    dev_v2_bytes = _canonical_subset_bytes(dev_v2_ids, val_raw)

    id_to_train = {str(r["id"]): r for r in train_rows}
    id_to_val = {str(r["id"]): r for r in val_rows}
    train_st_counts = Counter(str(id_to_train[rid]["subtype"]) for rid in train_ids)

    return {
        "schema_version": 2,
        "dev_subset_version": "dev_subset_v2",
        "split_seed": seed,
        "dev_v2_seed": seed + 2,
        "fixed_eval_max_seq_len": FIXED_EVAL_MAX_SEQ_LEN,
        "source": {
            "train.jsonl": {
                "sha256": train_sha,
                "lines": len(train_rows),
                "bytes": train_jsonl.stat().st_size,
            },
            "val.jsonl": {
                "sha256": val_sha,
                "lines": len(val_rows),
                "bytes": val_jsonl.stat().st_size,
            },
        },
        "train_subset": {
            "count": len(train_ids),
            "sha256": sha256_bytes(train_sub_bytes),
            "bytes": len(train_sub_bytes),
            "subtypes_covered": len(train_st_counts),
            "subtype_counts": dict(sorted(train_st_counts.items())),
            "ids": train_ids,
        },
        "dev_subset_v2": {
            **_summarize_dev_coverage(dev_v2_ids, id_to_val),
            "min_guest_target": min_guest,
            "min_consent_off_target": min_consent_off,
            "sha256": sha256_bytes(dev_v2_bytes),
            "bytes": len(dev_v2_bytes),
            "ids": dev_v2_ids,
        },
    }


def materialize_and_verify_splits(
    train_jsonl: Path,
    val_jsonl: Path,
    out_dir: Path,
    manifest_path: Path = DEFAULT_SPLITS_MANIFEST,
) -> dict[str, Any]:
    """Materialize ``train_subset.jsonl`` and ``dev_40.jsonl`` and enforce all SHA-256 locks.

    Raises ``SplitIntegrityError`` on ANY mismatch in source Stage B files, missing IDs,
    train/val overlap, or materialized subset SHA-256 digests.
    """
    if not manifest_path.is_file():
        raise SplitIntegrityError(f"Autoresearch splits manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    src = manifest.get("source") or {}
    for fname, fpath in (("train.jsonl", train_jsonl), ("val.jsonl", val_jsonl)):
        if not fpath.is_file():
            raise SplitIntegrityError(f"Source dataset missing: {fpath}")
        exp_sha = str((src.get(fname) or {}).get("sha256") or "")
        if len(exp_sha) != 64:
            raise SplitIntegrityError(f"Manifest missing valid 64-hex sha256 for {fname}")
        got_sha = sha256_file(fpath)
        if got_sha != exp_sha:
            raise SplitIntegrityError(
                f"Source {fname} SHA-256 mismatch: manifest={exp_sha}, actual={got_sha}"
            )

    _, train_raw = _load_raw_indexed_jsonl(train_jsonl)
    _, val_raw = _load_raw_indexed_jsonl(val_jsonl)
    if set(train_raw.keys()) & set(val_raw.keys()):
        raise SplitIntegrityError("Train/val ID overlap detected!")

    train_sub_meta = manifest["train_subset"]
    dev_key = "dev_subset_v2" if "dev_subset_v2" in manifest else "dev_subset"
    dev_sub_meta = manifest[dev_key]
    train_ids: list[str] = list(train_sub_meta["ids"])
    dev_ids: list[str] = list(dev_sub_meta["ids"])

    if len(set(train_ids)) != len(train_ids):
        raise SplitIntegrityError("Duplicate IDs in manifest train_subset")
    if len(set(dev_ids)) != len(dev_ids):
        raise SplitIntegrityError(f"Duplicate IDs in manifest {dev_key}")
    if set(train_ids) & set(val_raw.keys()):
        raise SplitIntegrityError("train_subset leaks IDs from val.jsonl!")
    if not set(dev_ids).issubset(set(val_raw.keys())):
        raise SplitIntegrityError(f"{dev_key} contains IDs outside val.jsonl!")

    train_sub_bytes = _canonical_subset_bytes(train_ids, train_raw)
    dev_sub_bytes = _canonical_subset_bytes(dev_ids, val_raw)

    got_train_sub_sha = sha256_bytes(train_sub_bytes)
    got_dev_sub_sha = sha256_bytes(dev_sub_bytes)
    if got_train_sub_sha != train_sub_meta["sha256"]:
        raise SplitIntegrityError(
            f"train_subset SHA-256 mismatch: manifest={train_sub_meta['sha256']}, actual={got_train_sub_sha}"
        )
    if got_dev_sub_sha != dev_sub_meta["sha256"]:
        raise SplitIntegrityError(
            f"{dev_key} SHA-256 mismatch: manifest={dev_sub_meta['sha256']}, actual={got_dev_sub_sha}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_sub_path = out_dir / "train_subset.jsonl"
    dev_sub_path = out_dir / ("dev_subset_v2.jsonl" if dev_key == "dev_subset_v2" else "dev_40.jsonl")
    train_sub_path.write_bytes(train_sub_bytes)
    dev_sub_path.write_bytes(dev_sub_bytes)

    return {
        "train_subset_path": train_sub_path,
        "dev_subset_path": dev_sub_path,
        "dev_subset_version": dev_key,
        "val_full_path": val_jsonl,
        "verified_hashes": {
            "source_train_sha256": src["train.jsonl"]["sha256"],
            "source_val_sha256": src["val.jsonl"]["sha256"],
            "train_subset_sha256": got_train_sub_sha,
            "dev_subset_sha256": got_dev_sub_sha,
            "splits_manifest_sha256": sha256_file(manifest_path),
        },
        "counts": {
            "train_subset": len(train_ids),
            "dev_subset": len(dev_ids),
            "val_full": len(val_raw),
        },
    }


def materialize_and_verify_eval_splits(
    val_jsonl: Path,
    out_dir: Path,
    manifest_path: Path = DEFAULT_SPLITS_MANIFEST_V2,
    *,
    train_ids_to_check: set[str] | None = None,
) -> dict[str, Any]:
    """Verify frozen v1 ``val.jsonl`` (160) & materialize SHA-256-locked ``dev_subset_v2`` (60) for full-mix trials."""
    if not manifest_path.is_file():
        raise SplitIntegrityError(f"Autoresearch splits manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    src = manifest.get("source") or {}
    if not val_jsonl.is_file():
        raise SplitIntegrityError(f"Source val dataset missing: {val_jsonl}")
    exp_val_sha = str((src.get("val.jsonl") or {}).get("sha256") or "")
    if len(exp_val_sha) != 64:
        raise SplitIntegrityError("Manifest missing valid 64-hex sha256 for val.jsonl")
    got_val_sha = sha256_file(val_jsonl)
    if got_val_sha != exp_val_sha:
        raise SplitIntegrityError(
            f"Source val.jsonl SHA-256 mismatch: manifest={exp_val_sha}, actual={got_val_sha}"
        )

    _, val_raw = _load_raw_indexed_jsonl(val_jsonl)
    if train_ids_to_check is not None and (train_ids_to_check & set(val_raw.keys())):
        raise SplitIntegrityError("Train/val ID overlap detected in full-mix trial!")

    dev_key = "dev_subset_v2" if "dev_subset_v2" in manifest else "dev_subset"
    dev_sub_meta = manifest[dev_key]
    dev_ids: list[str] = list(dev_sub_meta["ids"])
    if not set(dev_ids).issubset(set(val_raw.keys())):
        raise SplitIntegrityError(f"{dev_key} contains IDs outside val.jsonl!")
    dev_sub_bytes = _canonical_subset_bytes(dev_ids, val_raw)
    got_dev_sub_sha = sha256_bytes(dev_sub_bytes)
    if got_dev_sub_sha != dev_sub_meta["sha256"]:
        raise SplitIntegrityError(
            f"{dev_key} SHA-256 mismatch: manifest={dev_sub_meta['sha256']}, actual={got_dev_sub_sha}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    dev_sub_path = out_dir / ("dev_subset_v2.jsonl" if dev_key == "dev_subset_v2" else "dev_40.jsonl")
    dev_sub_path.write_bytes(dev_sub_bytes)
    return {
        "train_subset_path": None,
        "dev_subset_path": dev_sub_path,
        "dev_subset_version": dev_key,
        "val_full_path": val_jsonl,
        "verified_hashes": {
            "source_val_sha256": exp_val_sha,
            "dev_subset_sha256": got_dev_sub_sha,
            "splits_manifest_sha256": sha256_file(manifest_path),
        },
        "counts": {
            "dev_subset": len(dev_ids),
            "val_full": len(val_raw),
        },
    }


def summarize_mix_stats(
    rows: Sequence[dict[str, Any]],
    *,
    baseline_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute actual subtype counts, shares, and unique ID count for a dataset slice."""
    n = len(rows)
    st_counts = Counter(str(r.get("subtype") or "") for r in rows)
    unique_ids = len({str(r.get("id") or "") for r in rows})
    out: dict[str, Any] = {
        "total_rows": n,
        "unique_ids_count": unique_ids,
        "actual_subtype_counts": dict(sorted(st_counts.items())),
        "actual_subtype_shares": (
            {k: round(v / n, 6) for k, v in sorted(st_counts.items())} if n > 0 else {}
        ),
    }
    if baseline_counts is not None:
        out["baseline_subtype_counts"] = dict(sorted(baseline_counts.items()))
    return out


def apply_recipe_train_weights_with_stats(
    train_rows: Sequence[dict[str, Any]],
    *,
    subtype_weights: dict[str, float],
    multiturn_weight: float = 1.0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically reweight ``train_subset`` using subtype-level quota rounding.

    - Computes total mass per subtype (incorporating ``subtype_weights`` and ``multiturn_weight``),
      rounds subtype quotas via largest-remainder with floor ``1`` per present subtype so total
      length equals ``len(train_rows)``, and samples rows inside each subtype deterministically
      with fixed ``seed`` (allowing controlled repeats when quota > subtype pool size).
    - If all effective weights equal ``1.0``, returns ``list(train_rows)`` unchanged (identity).
    - Returns ``(resampled_rows, mix_stats)``.
    """
    if not train_rows:
        return [], summarize_mix_stats([])

    by_subtype: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    all_unit = True
    for row in train_rows:
        st = str(row.get("subtype") or "")
        w_st = float(subtype_weights.get(st, 1.0))
        w_mt = (
            float(multiturn_weight)
            if abs(multiturn_weight - 1.0) > 1e-9 and is_context_dependent_multiturn(row)
            else 1.0
        )
        eff_w = max(1e-6, w_st * w_mt)
        if abs(eff_w - 1.0) > 1e-9:
            all_unit = False
        by_subtype[st].append((row, eff_w))

    baseline_counts = {st: len(items) for st, items in sorted(by_subtype.items())}
    if all_unit:
        out_rows = list(train_rows)
        return out_rows, summarize_mix_stats(out_rows, baseline_counts=baseline_counts)

    n = len(train_rows)
    subtype_mass = {st: sum(w for _, w in items) for st, items in by_subtype.items()}
    total_mass = sum(subtype_mass.values())

    # Subtype-level quota allocation via largest-remainder (minimum 1 per present subtype)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for st in sorted(by_subtype):
        exact = n * (subtype_mass[st] / total_mass)
        base = max(1, int(math.floor(exact)))
        quotas[st] = base
        remainders.append((exact - base, st))

    assigned = sum(quotas.values())
    if assigned < n:
        remainders.sort(key=lambda t: (-t[0], t[1]))
        idx = 0
        while assigned < n:
            _, st = remainders[idx % len(remainders)]
            quotas[st] += 1
            assigned += 1
            idx += 1
    elif assigned > n:
        trim_order = sorted(quotas.keys(), key=lambda s: (-quotas[s], s))
        idx = 0
        while assigned > n:
            st = trim_order[idx % len(trim_order)]
            if quotas[st] > 1:
                quotas[st] -= 1
                assigned -= 1
            idx += 1

    out: list[dict[str, Any]] = []
    for st in sorted(by_subtype):
        pool = sorted(by_subtype[st], key=lambda pair: str(pair[0].get("id") or ""))
        q = quotas[st]
        st_rng = random.Random(seed ^ (zlib.crc32(st.encode("utf-8")) & 0xFFFFFFFF))
        pool_rows = [r for r, _ in pool]
        pool_weights = [w for _, w in pool]
        uniform_intra = all(abs(w - pool_weights[0]) <= 1e-9 for w in pool_weights)

        if uniform_intra:
            # Maximize unique coverage before repeating rows
            full_copies = q // len(pool_rows)
            rem = q % len(pool_rows)
            for _ in range(full_copies):
                out.extend(pool_rows)
            if rem > 0:
                shuffled = list(pool_rows)
                st_rng.shuffle(shuffled)
                out.extend(shuffled[:rem])
        else:
            # Weighted selection within subtype (e.g., when multiturn_weight != 1.0)
            chosen = st_rng.choices(pool_rows, weights=pool_weights, k=q)
            out.extend(chosen)

    final_rng = random.Random(seed)
    final_rng.shuffle(out)
    assert len(out) == n
    return out, summarize_mix_stats(out, baseline_counts=baseline_counts)


def apply_recipe_train_weights(
    train_rows: Sequence[dict[str, Any]],
    *,
    subtype_weights: dict[str, float],
    multiturn_weight: float = 1.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically reweight ``train_subset`` rows strictly from the verified pool."""
    rows, _ = apply_recipe_train_weights_with_stats(
        train_rows,
        subtype_weights=subtype_weights,
        multiturn_weight=multiturn_weight,
        seed=seed,
    )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or verify Capri autoresearch splits manifest.")
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--val-jsonl", required=True, type=Path)
    parser.add_argument("--manifest-out", type=Path, default=None)
    parser.add_argument("--v2", action="store_true", help="Build dev_subset_v2 manifest (~60 rows).")
    parser.add_argument("--verify-out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    manifest_out = args.manifest_out or (DEFAULT_SPLITS_MANIFEST_V2 if args.v2 else DEFAULT_SPLITS_MANIFEST)

    if args.verify_out_dir is not None:
        info = materialize_and_verify_splits(
            args.train_jsonl,
            args.val_jsonl,
            args.verify_out_dir,
            manifest_path=manifest_out,
        )
        print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in info.items()}, indent=2))
        return 0

    manifest = (
        build_splits_manifest_v2(args.train_jsonl, args.val_jsonl)
        if args.v2
        else build_splits_manifest(args.train_jsonl, args.val_jsonl)
    )
    dev_key = "dev_subset_v2" if "dev_subset_v2" in manifest else "dev_subset"
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest_out": str(manifest_out),
                "dev_subset_version": dev_key,
                "train_subset_count": manifest["train_subset"]["count"],
                "train_subset_sha256": manifest["train_subset"]["sha256"],
                "dev_subset_count": manifest[dev_key]["count"],
                "dev_subset_sha256": manifest[dev_key]["sha256"],
                "dev_subtypes_covered": manifest[dev_key]["subtypes_covered"],
                "dev_consent_off_rows": manifest[dev_key]["consent_off_rows"],
                "dev_guest_rows": manifest[dev_key]["guest_rows"],
                "dev_guest_with_tools_rows": manifest[dev_key]["guest_with_tools_rows"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
