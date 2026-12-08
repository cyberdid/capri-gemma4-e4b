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
from capri_ft.leakage import DEFAULT_EVALS_ROOT, LeakageGuard, normalize_text, resolve_default_evals_root
from capri_ft.stage_b3 import (
    B12_EVALS_EXPECTED_SNIPPETS,
    STAGE_B3_POOL_SHARDS,
    STAGE_B3_SHARDS,
    STAGE_B3_TEACHER_DIGEST,
    STAGE_B3_TOKENIZER_SHA256,
    strip_stage_b3_framing,
)
from capri_ft.validate import DEFAULT_MAX_TOKENS, resolve_default_tokenizer_dir, validate_sft_example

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


def compute_unframed_last_user_hash(rec: dict[str, Any]) -> str:
    """Hash the last user turn AFTER stripping any Stage B3 framing prefix or closing directive."""
    msgs = rec.get("messages") or []
    u_msgs = [str(m.get("content") or "") for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
    raw_last = u_msgs[-1] if u_msgs else ""
    bare = strip_stage_b3_framing(raw_last)
    norm = " ".join(normalize_text(bare).casefold().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def compute_unframed_user_turn_hash(rec: dict[str, Any]) -> str:
    """Hash all user turns AFTER stripping any Stage B3 framing prefix or closing directive."""
    msgs = rec.get("messages") or []
    bare_turns = [
        " ".join(normalize_text(strip_stage_b3_framing(str(m.get("content") or ""))).casefold().split())
        for m in msgs
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    return hashlib.sha256("\n---\n".join(bare_turns).encode("utf-8")).hexdigest()


def _build_v1_dedup_sets(
    paths: Sequence[Path],
) -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    seen_u: set[str] = set()
    seen_last_u: set[str] = set()
    seen_skel: set[str] = set()
    seen_unframed_u: set[str] = set()
    seen_unframed_last_u: set[str] = set()
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen Stage B v1 file is missing: {p}")
        for rec in _load_jsonl(p):
            seen_u.add(compute_user_turn_hash(rec))
            seen_last_u.add(compute_last_user_prompt_hash(rec))
            seen_skel.add(_compute_reply_skeleton_hash(assistant_reply_skeleton(rec)))
            seen_unframed_u.add(compute_unframed_user_turn_hash(rec))
            seen_unframed_last_u.add(compute_unframed_last_user_hash(rec))
    return seen_u, seen_last_u, seen_skel, seen_unframed_u, seen_unframed_last_u


def _verify_pinned_e4b_tokenizer(tokenizer_dir: Path | None) -> tuple[Path, dict[str, str]]:
    """Fail-closed SHA-256 verification of the pinned Gemma 4 E4B tokenizer (revision 4ecc2ba)."""
    tok_dir = (Path(tokenizer_dir) if tokenizer_dir is not None else resolve_default_tokenizer_dir()).resolve()
    if not tok_dir.is_dir():
        raise FileNotFoundError(f"Pinned Gemma 4 E4B tokenizer directory not found: {tok_dir}")
    verified: dict[str, str] = {}
    for fname, exp_sha in STAGE_B3_TOKENIZER_SHA256.items():
        fp = tok_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing pinned E4B tokenizer file {fname!r} in {tok_dir}")
        got_sha = _sha256_file(fp)
        if got_sha != exp_sha:
            raise ValueError(
                f"Pinned E4B tokenizer {fname!r} SHA-256 mismatch: expected {exp_sha}, got {got_sha} ({fp})"
            )
        verified[fname] = got_sha
    return tok_dir, verified


def _verify_frozen_v1_inputs(
    *,
    v1_manifest_path: Path,
    v1_capri_regated: Path,
    v1_train_jsonl: Path,
    v1_val_jsonl: Path,
) -> dict[str, str]:
    """Fail-closed SHA-256 verification of all frozen Stage B v1 inputs against stage_B_manifest.json."""
    mp = Path(v1_manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"Frozen Stage B v1 manifest not found: {mp}")
    mf = json.loads(mp.read_text(encoding="utf-8"))
    files_map = mf.get("files") if isinstance(mf, dict) else None
    if not isinstance(files_map, dict):
        raise ValueError(f"Invalid Stage B v1 manifest (missing 'files'): {mp}")

    verified: dict[str, str] = {}
    for key, fpath in (
        ("stage_B_regated.jsonl", Path(v1_capri_regated)),
        ("train.jsonl", Path(v1_train_jsonl)),
        ("val.jsonl", Path(v1_val_jsonl)),
    ):
        if not fpath.is_file():
            raise FileNotFoundError(f"Required frozen Stage B v1 input missing: {fpath}")
        entry = files_map.get(key)
        exp_sha = str(entry.get("sha256") if isinstance(entry, dict) else (entry or "")).strip().lower()
        if len(exp_sha) != 64:
            raise ValueError(f"Stage B v1 manifest missing valid 64-hex SHA-256 for {key!r}: {mp}")
        got_sha = _sha256_file(fpath)
        if got_sha != exp_sha:
            raise ValueError(
                f"Frozen Stage B v1 {key!r} SHA-256 mismatch: expected {exp_sha}, got {got_sha} ({fpath})"
            )
        verified[key] = got_sha
    return verified


def finalize_stage_b3(
    *,
    work_dir: Path,
    manifest_out: Path = REPO_ROOT / "manifests" / "stage_B3_manifest.json",
    gcs_stage_b3: str = f"{DEFAULT_GCS_ROOT}/data/stage_B3",
    local_shards_dir: Path | None = None,
    run_summary_path: Path | None = None,
    v1_manifest_path: Path = REPO_ROOT / "manifests" / "stage_B_manifest.json",
    v1_capri_regated: Path = REPO_ROOT / "work" / "stage_B_final" / "stage_B_regated.jsonl",
    v1_train_jsonl: Path = REPO_ROOT / "work" / "stage_B_final" / "mixed" / "train.jsonl",
    v1_val_jsonl: Path = REPO_ROOT / "work" / "stage_B_final" / "mixed" / "val.jsonl",
    expected_v1_val_sha256: str = FROZEN_V1_VAL_SHA256,
    expected_run_id: str | None = None,
    expected_teacher_digest: str = STAGE_B3_TEACHER_DIGEST,
    open_jsonl: Path | None = None,
    max_open_ratio: float = 0.15,
    open_cap: int | None = None,
    seed: int = 20261210,
    val_ratio: float = 0.08,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_per_reply_skeleton: int = DEFAULT_MAX_PER_REPLY_SKELETON,
    max_per_last_user_prompt: int = DEFAULT_MAX_PER_LAST_USER_PROMPT,
    evals_root: Path | None = None,
    tokenizer_dir: Path | None = None,
    use_leakage_guard: bool = True,
    skip_gcs_upload: bool = False,
) -> dict[str, Any]:
    """Merge Stage B3 shards from launcher-verified DONE immutable attempt outputs -> vx_round3 pools & v3 mix."""
    work_dir = Path(work_dir)
    shards_dir = Path(local_shards_dir) if local_shards_dir is not None else (work_dir / "shards")
    pools_dir = work_dir / "pools"
    mixed_dir = work_dir / "final"
    pools_dir.mkdir(parents=True, exist_ok=True)
    mixed_dir.mkdir(parents=True, exist_ok=True)

    # 0. Verify ALL frozen Stage B v1 inputs exist & match manifests/stage_B_manifest.json (fail-closed!)
    v1_verified_hashes = _verify_frozen_v1_inputs(
        v1_manifest_path=Path(v1_manifest_path),
        v1_capri_regated=Path(v1_capri_regated),
        v1_train_jsonl=Path(v1_train_jsonl),
        v1_val_jsonl=Path(v1_val_jsonl),
    )

    # 0b. Verify pinned Gemma 4 E4B tokenizer & pinned B-12 evals index (472 snippets) BEFORE reading shards
    verified_tok_dir, verified_tok_hashes = _verify_pinned_e4b_tokenizer(tokenizer_dir)
    eff_evals = Path(evals_root) if evals_root is not None else resolve_default_evals_root()
    guard = LeakageGuard.from_b12_evals(eff_evals) if use_leakage_guard else None
    if guard is not None:
        n_snippets = int(guard.stats()["indexed_snippets"])
        if n_snippets != B12_EVALS_EXPECTED_SNIPPETS:
            raise ValueError(
                f"Pinned B-12 evals LeakageGuard snippet count mismatch: "
                f"expected {B12_EVALS_EXPECTED_SNIPPETS}, got {n_snippets} ({eff_evals})"
            )

    # 1. Require launcher's DONE run_summary.json for expected_run_id (NEVER trust mutable top-level shard paths!)
    base_uri = gcs_stage_b3.rstrip("/")
    eff_expected_run_id = str(expected_run_id or "").strip()
    if run_summary_path is not None:
        summary_file = Path(run_summary_path)
    elif local_shards_dir is not None:
        summary_file = shards_dir / "run_summary.json"
    else:
        if not eff_expected_run_id:
            raise ValueError("--expected-run-id is required to fetch launcher DONE run_summary.json from GCS")
        summary_file = work_dir / f"run_summary_{eff_expected_run_id}.json"
        _gcs_cp(f"{base_uri}/runs/{eff_expected_run_id}/run_summary.json", str(summary_file))

    if not summary_file.is_file():
        raise FileNotFoundError(f"Missing launcher DONE run_summary.json: {summary_file}")
    run_summary = json.loads(summary_file.read_text(encoding="utf-8"))
    if not isinstance(run_summary, dict) or str(run_summary.get("status") or "") != "DONE":
        raise ValueError(
            f"Launcher run_summary.json status must be 'DONE', got {run_summary.get('status')!r} ({summary_file})"
        )
    summary_run_id = str(run_summary.get("run_id") or "").strip()
    if not summary_run_id:
        raise ValueError(f"Launcher run_summary.json missing non-empty run_id ({summary_file})")
    if eff_expected_run_id and summary_run_id != eff_expected_run_id:
        raise ValueError(
            f"Launcher run_summary.json run_id mismatch: expected {eff_expected_run_id!r}, got {summary_run_id!r}"
        )
    if expected_teacher_digest and str(run_summary.get("teacher_digest") or "") != expected_teacher_digest:
        raise ValueError(
            f"Launcher run_summary.json teacher_digest mismatch: expected {expected_teacher_digest!r}, "
            f"got {run_summary.get('teacher_digest')!r}"
        )
    summary_shards = run_summary.get("shards")
    if not isinstance(summary_shards, dict) or set(summary_shards.keys()) != set(STAGE_B3_SHARDS.keys()):
        raise ValueError(
            f"Launcher run_summary.json shards mismatch: expected {sorted(STAGE_B3_SHARDS)}, "
            f"got {sorted(summary_shards.keys()) if isinstance(summary_shards, dict) else summary_shards!r}"
        )

    # Pull ONLY immutable launcher-selected attempt outputs from GCS when local_shards_dir is not supplied
    selected_attempts: dict[str, dict[str, str]] = {}
    for shard_id in STAGE_B3_SHARDS:
        s_ent = summary_shards[shard_id]
        if not isinstance(s_ent, dict) or str(s_ent.get("status") or "") != "OK":
            raise ValueError(f"run_summary shard {shard_id!r} status is not OK: {s_ent!r}")
        if str(s_ent.get("run_id") or "") != summary_run_id:
            raise ValueError(
                f"run_summary shard {shard_id!r} run_id mismatch: {s_ent.get('run_id')!r} != {summary_run_id!r}"
            )
        att_id = str(s_ent.get("attempt_id") or "").strip()
        req_id = str(s_ent.get("request_id") or "").strip()
        reg_sha = str(s_ent.get("regated_sha256") or "").strip().lower()
        if not att_id:
            raise ValueError(f"run_summary shard {shard_id!r} missing attempt_id")
        if len(reg_sha) != 64:
            raise ValueError(f"run_summary shard {shard_id!r} missing valid 64-hex regated_sha256: {reg_sha!r}")
        selected_attempts[shard_id] = {
            "attempt_id": att_id,
            "request_id": req_id,
            "regated_sha256": reg_sha,
        }
        if local_shards_dir is None:
            att_local_dir = shards_dir / shard_id / "attempts" / att_id
            att_local_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("regated.jsonl", "regate_report.json", "shard_status.json"):
                _gcs_cp(f"{base_uri}/shards/{shard_id}/attempts/{att_id}/{fname}", str(att_local_dir / fname))

    (
        v1_seen_u,
        v1_seen_last_u,
        v1_seen_skel,
        v1_seen_unframed_u,
        v1_seen_unframed_last_u,
    ) = _build_v1_dedup_sets([Path(v1_train_jsonl), Path(v1_val_jsonl), Path(v1_capri_regated)])

    # 2. Verify all 4 immutable attempt shard_status.json & hashes, enforce pre-framing + global dedup, require >=1 surviving row/shard
    seen_u = set(v1_seen_u)
    seen_unframed_u = set(v1_seen_unframed_u)
    # GLOBAL caps across all 4 merged shards (NOT keyed per subtype!)
    seen_last_u_counts: Counter[str] = Counter()
    seen_unframed_last_u_counts: Counter[str] = Counter()
    seen_skel_counts: Counter[str] = Counter()
    dedup_drops: Counter[str] = Counter()
    shard_rows: dict[str, list[dict[str, Any]]] = {}
    shard_summaries: dict[str, dict[str, Any]] = {}
    shared_run_id = summary_run_id

    for shard_id, expected_subtypes in STAGE_B3_SHARDS.items():
        sel = selected_attempts[shard_id]
        att_dir = shards_dir / shard_id / "attempts" / sel["attempt_id"]
        reg_path = att_dir / "regated.jsonl"
        st_path = att_dir / "shard_status.json"
        if not st_path.is_file():
            raise FileNotFoundError(f"Missing immutable shard_status.json for shard {shard_id!r}: {st_path}")
        if not reg_path.is_file():
            raise FileNotFoundError(f"Missing immutable regated.jsonl for shard {shard_id!r}: {reg_path}")

        sh_st = json.loads(st_path.read_text(encoding="utf-8"))
        if not isinstance(sh_st, dict) or str(sh_st.get("status") or "") != "OK":
            raise ValueError(f"Shard {shard_id!r} status is not OK: {sh_st!r}")
        if str(sh_st.get("shard_id") or "") != shard_id:
            raise ValueError(f"Shard {shard_id!r} shard_status.json shard_id mismatch: {sh_st.get('shard_id')!r}")
        sh_run_id = str(sh_st.get("run_id") or "").strip()
        if sh_run_id != shared_run_id:
            raise ValueError(
                f"Shard {shard_id!r} run_id mismatch: got {sh_run_id!r}, expected run_id {shared_run_id!r}"
            )
        if str(sh_st.get("attempt_id") or "").strip() != sel["attempt_id"]:
            raise ValueError(
                f"Shard {shard_id!r} attempt_id mismatch: expected {sel['attempt_id']!r}, got {sh_st.get('attempt_id')!r}"
            )
        if sel["request_id"] and str(sh_st.get("request_id") or "").strip() != sel["request_id"]:
            raise ValueError(
                f"Shard {shard_id!r} request_id mismatch: expected {sel['request_id']!r}, got {sh_st.get('request_id')!r}"
            )
        if expected_teacher_digest and str(sh_st.get("teacher_digest") or "") != expected_teacher_digest:
            raise ValueError(
                f"Shard {shard_id!r} teacher_digest mismatch: expected {expected_teacher_digest!r}, "
                f"got {sh_st.get('teacher_digest')!r}"
            )
        exp_reg_sha = str(sh_st.get("regated_sha256") or "").strip().lower()
        got_reg_sha = _sha256_file(reg_path)
        if len(exp_reg_sha) != 64 or got_reg_sha != exp_reg_sha or got_reg_sha != sel["regated_sha256"]:
            raise ValueError(
                f"Shard {shard_id!r} regated.jsonl SHA-256 mismatch: "
                f"summary={sel['regated_sha256']}, status={exp_reg_sha}, actual={got_reg_sha}"
            )

        raw_rows = _load_jsonl(reg_path)
        if "regate_kept" in sh_st and int(sh_st["regate_kept"]) != len(raw_rows):
            raise ValueError(
                f"Shard {shard_id!r} row count mismatch: shard_status regate_kept={sh_st['regate_kept']} "
                f"vs regated.jsonl lines={len(raw_rows)}"
            )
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
            unframed_u_h = compute_unframed_user_turn_hash(rec)
            unframed_last_u_h = compute_unframed_last_user_hash(rec)
            skel_h = _compute_reply_skeleton_hash(assistant_reply_skeleton(rec))
            if u_h in seen_u or unframed_u_h in seen_unframed_u:
                dedup_drops["duplicate_user_turn"] += 1
                continue
            if last_u_h in v1_seen_last_u or unframed_last_u_h in v1_seen_unframed_last_u:
                dedup_drops["duplicate_v1_last_user_prompt"] += 1
                continue
            if skel_h in v1_seen_skel:
                dedup_drops["duplicate_v1_reply_skeleton"] += 1
                continue
            if max_per_last_user_prompt > 0 and (
                seen_last_u_counts[last_u_h] >= max_per_last_user_prompt
                or seen_unframed_last_u_counts[unframed_last_u_h] >= max_per_last_user_prompt
            ):
                dedup_drops["duplicate_b3_last_user_prompt"] += 1
                continue
            if max_per_reply_skeleton > 0 and seen_skel_counts[skel_h] >= max_per_reply_skeleton:
                dedup_drops["duplicate_b3_reply_skeleton"] += 1
                continue
            vr = validate_sft_example(
                rec,
                max_tokens=max_tokens,
                tokenizer_dir=verified_tok_dir,
                strict_b12_tools=True,
                allow_terminal_tool_call=False,
                require_tokenizer=True,
            )
            if not vr.ok:
                dedup_drops["validation_failed"] += 1
                continue
            seen_u.add(u_h)
            seen_unframed_u.add(unframed_u_h)
            seen_last_u_counts[last_u_h] += 1
            seen_unframed_last_u_counts[unframed_last_u_h] += 1
            seen_skel_counts[skel_h] += 1
            tagged = dict(rec)
            tagged["stage_b3_shard"] = shard_id
            kept.append(tagged)

        if len(kept) < 1:
            raise ValueError(
                f"Shard {shard_id!r} has 0 surviving rows after filtering (input={len(raw_rows)}); "
                "refusing to publish Stage B3 dataset with a missing cluster."
            )

        shard_rows[shard_id] = kept
        shard_summaries[shard_id] = {
            "run_id": sh_run_id,
            "attempt_id": sel["attempt_id"],
            "request_id": sel["request_id"],
            "teacher_digest": sh_st.get("teacher_digest"),
            "regated_sha256": got_reg_sha,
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
        evals_root=eff_evals,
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
        "run_id": shared_run_id,
        "teacher_digest": expected_teacher_digest,
        "tokenizer_sha256": verified_tok_hashes,
        "b12_evals_snippets": guard.stats()["indexed_snippets"] if guard is not None else 0,
        "seed": seed,
        "v1_input_sha256": v1_verified_hashes,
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
    p.add_argument("--run-summary", type=Path, default=None, help="Optional local path to launcher DONE run_summary.json.")
    p.add_argument("--v1-manifest", type=Path, default=REPO_ROOT / "manifests" / "stage_B_manifest.json")
    p.add_argument("--v1-capri-regated", type=Path, default=REPO_ROOT / "work" / "stage_B_final" / "stage_B_regated.jsonl")
    p.add_argument("--v1-train-jsonl", type=Path, default=REPO_ROOT / "work" / "stage_B_final" / "mixed" / "train.jsonl")
    p.add_argument("--v1-val-jsonl", type=Path, default=REPO_ROOT / "work" / "stage_B_final" / "mixed" / "val.jsonl")
    p.add_argument("--expected-run-id", default=None, help="Expected Stage B3 synth run_id binding launcher run_summary.json & all 4 shards.")
    p.add_argument("--open", dest="open_jsonl", type=Path, default=None, help="Optional open replay JSONL (omitted by default = 0% replay).")
    p.add_argument("--max-open-ratio", type=float, default=0.15)
    p.add_argument("--open-cap", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--val-ratio", type=float, default=0.08)
    p.add_argument("--evals-root", type=Path, default=None)
    p.add_argument("--tokenizer-dir", type=Path, default=None)
    p.add_argument("--skip-gcs-upload", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    mf = finalize_stage_b3(
        work_dir=args.work_dir,
        manifest_out=args.manifest_out,
        gcs_stage_b3=args.gcs_stage_b3,
        local_shards_dir=args.local_shards_dir,
        run_summary_path=args.run_summary,
        v1_manifest_path=args.v1_manifest,
        v1_capri_regated=args.v1_capri_regated,
        v1_train_jsonl=args.v1_train_jsonl,
        v1_val_jsonl=args.v1_val_jsonl,
        expected_run_id=args.expected_run_id,
        open_jsonl=args.open_jsonl,
        max_open_ratio=args.max_open_ratio,
        open_cap=args.open_cap,
        seed=args.seed,
        val_ratio=args.val_ratio,
        evals_root=args.evals_root,
        tokenizer_dir=args.tokenizer_dir,
        skip_gcs_upload=args.skip_gcs_upload,
    )
    print(json.dumps(mf, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
