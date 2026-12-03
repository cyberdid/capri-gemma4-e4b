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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from capri_ft.prompts import CONSENT_OFF, GUEST_SPEAKER, REPLY_LANGUAGE_EN, REPLY_LANGUAGE_UK
from capri_ft.teacher_gates import is_context_dependent_multiturn

SPLIT_SEED = 20261203
TRAIN_SUBSET_SIZE = 512
DEV_SUBSET_SIZE = 40
FIXED_EVAL_MAX_SEQ_LEN = 6144
DEFAULT_SPLITS_MANIFEST = Path(__file__).resolve().parent / "splits_manifest.json"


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
    dev_sub_meta = manifest["dev_subset"]
    train_ids: list[str] = list(train_sub_meta["ids"])
    dev_ids: list[str] = list(dev_sub_meta["ids"])

    if len(set(train_ids)) != len(train_ids):
        raise SplitIntegrityError("Duplicate IDs in manifest train_subset")
    if len(set(dev_ids)) != len(dev_ids):
        raise SplitIntegrityError("Duplicate IDs in manifest dev_subset")
    if set(train_ids) & set(val_raw.keys()):
        raise SplitIntegrityError("train_subset leaks IDs from val.jsonl!")
    if not set(dev_ids).issubset(set(val_raw.keys())):
        raise SplitIntegrityError("dev_subset contains IDs outside val.jsonl!")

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
            f"dev_subset SHA-256 mismatch: manifest={dev_sub_meta['sha256']}, actual={got_dev_sub_sha}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_sub_path = out_dir / "train_subset.jsonl"
    dev_sub_path = out_dir / "dev_40.jsonl"
    train_sub_path.write_bytes(train_sub_bytes)
    dev_sub_path.write_bytes(dev_sub_bytes)

    return {
        "train_subset_path": train_sub_path,
        "dev_subset_path": dev_sub_path,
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


def apply_recipe_train_weights(
    train_rows: Sequence[dict[str, Any]],
    *,
    subtype_weights: dict[str, float],
    multiturn_weight: float = 1.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically reweight ``train_subset`` rows strictly from the verified pool.

    - If all effective weights equal ``1.0``, returns ``list(train_rows)`` unchanged (identity).
    - Otherwise performs deterministic stratified weighted resampling of the SAME total length
      ``len(train_rows)`` using only rows from ``train_rows`` (zero external data, zero val rows).
    """
    if not train_rows:
        return []
    weights: list[float] = []
    for row in train_rows:
        st = str(row.get("subtype") or "")
        w = float(subtype_weights.get(st, 1.0))
        if abs(multiturn_weight - 1.0) > 1e-9 and is_context_dependent_multiturn(row):
            w *= float(multiturn_weight)
        weights.append(max(1e-6, w))

    if all(abs(w - 1.0) <= 1e-9 for w in weights):
        return list(train_rows)

    n = len(train_rows)
    total_w = sum(weights)
    # Deterministic largest-remainder / systematic resampling preserving total count `n`
    scaled = [n * (w / total_w) for w in weights]
    counts = [int(math.floor(x)) for x in scaled]
    rem = n - sum(counts)
    rng = random.Random(seed)
    if rem > 0:
        fracs = [(scaled[i] - counts[i], rng.random(), i) for i in range(n)]
        fracs.sort(key=lambda t: (-t[0], t[1]))
        for _, _, idx in fracs[:rem]:
            counts[idx] += 1

    out: list[dict[str, Any]] = []
    for row, c in zip(train_rows, counts):
        for _ in range(c):
            out.append(row)
    rng.shuffle(out)
    assert len(out) == n
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or verify Capri autoresearch splits manifest.")
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--val-jsonl", required=True, type=Path)
    parser.add_argument("--manifest-out", type=Path, default=DEFAULT_SPLITS_MANIFEST)
    parser.add_argument("--verify-out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.verify_out_dir is not None:
        info = materialize_and_verify_splits(
            args.train_jsonl,
            args.val_jsonl,
            args.verify_out_dir,
            manifest_path=args.manifest_out,
        )
        print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in info.items()}, indent=2))
        return 0

    manifest = build_splits_manifest(args.train_jsonl, args.val_jsonl)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest_out": str(args.manifest_out),
                "train_subset_count": manifest["train_subset"]["count"],
                "train_subset_sha256": manifest["train_subset"]["sha256"],
                "dev_subset_count": manifest["dev_subset"]["count"],
                "dev_subset_sha256": manifest["dev_subset"]["sha256"],
                "dev_subtypes_covered": manifest["dev_subset"]["subtypes_covered"],
                "dev_consent_off_rows": manifest["dev_subset"]["consent_off_rows"],
                "dev_guest_rows": manifest["dev_subset"]["guest_rows"],
                "dev_guest_with_tools_rows": manifest["dev_subset"]["guest_with_tools_rows"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
