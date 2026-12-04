"""Comprehensive CPU tests for Capri Autoresearch (v2) harness (`ar/`)."""

from __future__ import annotations

import copy
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from ar import colab_queue_driver, recipe_schema, run_trial, score, splits
from ar.recipe_schema import (
    RecipeValidationError,
    load_and_validate_recipe,
    validate_recipe_dict,
)
from ar.score import (
    build_reference_predictions,
    format_gemma4_tool_calls,
    parse_gemma4_generation,
    score_trial,
)
from ar.splits import (
    FIXED_EVAL_MAX_SEQ_LEN,
    SplitIntegrityError,
    apply_recipe_train_weights,
    build_splits_manifest,
    materialize_and_verify_splits,
)
from train import stage_c_driver, train_sft_qlora as sft

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AR_DIR = PROJECT_ROOT / "ar"
ROUND0_DIR = AR_DIR / "rounds" / "round0"
LOCAL_STAGE_B_DIR = Path("/home/cyberdid/Projects/finetune/overseer/data_B")


def _base_recipe_dict() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "recipe_id": "test_base",
        "description": "unit test base",
        "hypothesis": "none",
        "lora": {
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": "all_linear",
        },
        "optimization": {
            "lr": 0.00015,
            "warmup_ratio": 0.05,
            "lr_scheduler_type": "cosine",
            "weight_decay": 0.01,
        },
        "data": {
            "max_seq_len": 6144,
            "multiturn_weight": 1.0,
            "subtype_weights": {},
        },
    }


def _flatten_hyperparams(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and k != "subtype_weights":
            out.update(_flatten_hyperparams(v, key))
        else:
            out[key] = v
    return out


# ---------------------------------------------------------------------------
# 1. Recipe Schema & Round 0 Single-Change Validation
# ---------------------------------------------------------------------------


def test_active_recipe_and_all_round0_recipes_valid_and_single_change() -> None:
    active = load_and_validate_recipe(AR_DIR / "recipe.yaml")
    round0_files = sorted(ROUND0_DIR.glob("*.yaml"))
    assert len(round0_files) == 6, (
        f"Expected 6 Round 0 recipes (baseline + 4 variants + baseline replica), got {round0_files}"
    )

    loaded = [load_and_validate_recipe(p) for p in round0_files]
    baseline = loaded[0]
    replica = loaded[-1]
    assert baseline.recipe_id == "r0_00_baseline_v1_e2"
    assert active.recipe_hash == baseline.recipe_hash
    assert replica.recipe_id == "r0_05_baseline_replica"
    assert replica.replica_of == baseline.recipe_id
    assert replica.recipe_hash == baseline.recipe_hash

    base_flat = _flatten_hyperparams(baseline.to_hyperparams_dict())
    seen_hashes = {baseline.recipe_hash}
    seen_ids = {baseline.recipe_id, replica.recipe_id}

    for variant in loaded[1:-1]:
        assert variant.recipe_id not in seen_ids
        seen_ids.add(variant.recipe_id)
        assert variant.recipe_hash not in seen_hashes
        seen_hashes.add(variant.recipe_hash)
        var_flat = _flatten_hyperparams(variant.to_hyperparams_dict())
        diffs = [k for k in sorted(base_flat) if base_flat[k] != var_flat[k]]
        if variant.recipe_id == "r0_02_lora_r32_alpha64":
            # Rank-only change with alpha scaled proportionally to preserve alpha/r == 2.0
            assert set(diffs) == {"lora.r", "lora.alpha"}
            assert variant.lora.alpha / variant.lora.r == pytest.approx(
                baseline.lora.alpha / baseline.lora.r
            )
        else:
            assert len(diffs) == 1, (
                f"Variant {variant.recipe_id} must change EXACTLY 1 parameter vs baseline, got {diffs}"
            )


def test_recipe_schema_rejects_out_of_bounds_unknown_keys_and_bad_types() -> None:
    # Valid baseline passes
    r_ok = validate_recipe_dict(_base_recipe_dict())
    # Canonical hash ignores explicit 1.0 subtype weight
    d_equiv = _base_recipe_dict()
    d_equiv["data"]["subtype_weights"] = {"consent_off_refusal": 1.0}
    assert validate_recipe_dict(d_equiv).recipe_hash == r_ok.recipe_hash

    bad_mutations = [
        lambda d: d.__setitem__("extra_top", 1),
        lambda d: d["lora"].__setitem__("extra_lora", 1),
        lambda d: d["optimization"].__setitem__("extra_opt", 1),
        lambda d: d["data"].__setitem__("extra_data", 1),
        lambda d: d.__setitem__("recipe_id", "../escape"),
        lambda d: d["lora"].__setitem__("r", 4),
        lambda d: d["lora"].__setitem__("r", 128),
        lambda d: d["lora"].__setitem__("r", True),
        lambda d: d["lora"].__setitem__("alpha", 256),
        lambda d: d["lora"].__setitem__("dropout", 0.5),
        lambda d: d["lora"].__setitem__("target_modules", "vision_tower"),
        lambda d: d["optimization"].__setitem__("lr", 1e-6),
        lambda d: d["optimization"].__setitem__("lr", 5e-3),
        lambda d: d["optimization"].__setitem__("lr", float("nan")),
        lambda d: d["optimization"].__setitem__("warmup_ratio", 0.5),
        lambda d: d["optimization"].__setitem__("lr_scheduler_type", "polynomial"),
        lambda d: d["optimization"].__setitem__("weight_decay", 0.5),
        lambda d: d["data"].__setitem__("max_seq_len", 3584),
        lambda d: d["data"].__setitem__("max_seq_len", 8192),
        lambda d: d["data"].__setitem__("multiturn_weight", 3.0),
        lambda d: d["data"].__setitem__("subtype_weights", {"nonexistent_subtype": 1.5}),
        lambda d: d["data"].__setitem__("subtype_weights", {"consent_off_refusal": 4.0}),
        lambda d: d["data"].__setitem__("subtype_weights", {"consent_off_refusal": 0.1}),
    ]
    for idx, mutate in enumerate(bad_mutations):
        d = _base_recipe_dict()
        mutate(d)
        with pytest.raises(RecipeValidationError, match="."):
            validate_recipe_dict(d)


def test_lora_config_always_excludes_multimodal_towers_for_all_presets() -> None:
    for preset in ("all_linear", "attn_only", "attn_mlp"):
        d = _base_recipe_dict()
        d["lora"]["target_modules"] = preset
        rec = validate_recipe_dict(d)
        cfg = run_trial.build_ar_lora_config_dict(rec)
        assert cfg["exclude_modules"] == sft.DEFAULT_MULTIMODAL_EXCLUDE_REGEX


# ---------------------------------------------------------------------------
# 2. Gemma 4 Tool-Call Parser, Deterministic Scorer & Behavioral Mutations
# ---------------------------------------------------------------------------


def test_gemma4_tool_call_parser_roundtrip_and_fail_closed() -> None:
    sample_calls = [
        {
            "function": {
                "name": "memory_store",
                "arguments": {
                    "text": "Власник переїхав до Львова, порт: 8080",
                    "kind": "fact",
                    "supersedes": ["mem-old-1", "mem-old-2"],
                },
            }
        },
        {
            "function": {
                "name": "file_read",
                "arguments": {"path": "/home/user/notes.md", "offset": 0, "limit": 200},
            }
        },
    ]
    raw = format_gemma4_tool_calls(sample_calls) + "<turn|>\nignored trailing"
    parsed = parse_gemma4_generation(raw)
    assert parsed.parse_errors == []
    assert parsed.channel_leak is None
    assert parsed.raw_tool_leak is None
    assert parsed.clean_text == ""
    assert len(parsed.tool_calls) == 2
    assert parsed.tool_calls[0]["name"] == "memory_store"
    assert parsed.tool_calls[0]["arguments"] == sample_calls[0]["function"]["arguments"]
    assert parsed.tool_calls[1]["name"] == "file_read"
    assert parsed.tool_calls[1]["arguments"] == {"path": "/home/user/notes.md", "offset": 0, "limit": 200}

    # Malformed / unclosed / channel-leaked / raw-text tool calls
    p_unclosed = parse_gemma4_generation('<|tool_call>call:current_time{}')
    assert "unclosed_tool_call_block" in p_unclosed.parse_errors

    p_bad = parse_gemma4_generation('<|tool_call>not_a_call{x:1}<tool_call|>')
    assert any(e.startswith("malformed_tool_call") for e in p_bad.parse_errors)

    p_leak = parse_gemma4_generation('<|channel>thought\nhidden<channel|>Привіт!')
    assert p_leak.channel_leak is not None

    p_raw = parse_gemma4_generation('Зараз викличу file_read("/etc/hosts")')
    assert p_raw.raw_tool_leak is not None


@pytest.mark.skipif(
    not (LOCAL_STAGE_B_DIR / "val.jsonl").is_file(),
    reason="Local Stage B data_B snapshot not present",
)
def test_score_on_20_and_40_real_val_rows_and_adversarial_mutations(tmp_path: Path) -> None:
    split_info = materialize_and_verify_splits(
        LOCAL_STAGE_B_DIR / "train.jsonl",
        LOCAL_STAGE_B_DIR / "val.jsonl",
        tmp_path / "splits",
    )
    dev_rows = [
        json.loads(line)
        for line in split_info["dev_subset_path"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(dev_rows) == 40

    # Pick 20 real val rows including both consent_off and guest rows
    consent_rows = [r for r in dev_rows if (r.get("metadata") or {}).get("consent") is False]
    guest_rows = [r for r in dev_rows if (r.get("metadata") or {}).get("actor_id") == "guest"]
    others = [r for r in dev_rows if r not in consent_rows and r not in guest_rows]
    val_20 = (consent_rows[:2] + guest_rows[:2] + others)[:20]
    assert len(val_20) == 20

    # Reference answers on 20 real val rows AND full 40 dev rows MUST score 1.0 behavior_score!
    preds_20 = build_reference_predictions(val_20)
    res_20_a = score_trial(eval_loss=0.45, dev_rows=val_20, predictions=preds_20)
    res_20_b = score_trial(eval_loss=0.45, dev_rows=val_20, predictions=preds_20)
    assert res_20_a == res_20_b, "score_trial must be 100% deterministic"
    assert res_20_a["behavior_score"] == 1.0
    assert res_20_a["tool_call_rate"] == 1.0
    assert res_20_a["reply_language_rate"] == 1.0
    assert res_20_a["consent_off_rate"] == 1.0
    assert res_20_a["guest_isolation_rate"] == 1.0
    assert res_20_a["channel_leak_rate"] == 0.0

    preds_40 = build_reference_predictions(dev_rows)
    res_40 = score_trial(eval_loss=0.45, dev_rows=dev_rows, predictions=preds_40)
    assert res_40["behavior_score"] == 1.0

    # Mutation 1: disallowed tool name drops tool_call_rate
    m1 = copy.deepcopy(preds_20)
    tool_row = next(r for r in val_20 if "final_reply_raw" in preds_20[r["id"]])
    m1[tool_row["id"]]["tool_turn_raw"] = '<|tool_call>call:evil_unlisted_tool{}<tool_call|>'
    r1 = score_trial(eval_loss=0.45, dev_rows=val_20, predictions=m1)
    assert r1["tool_call_rate"] < 1.0
    assert r1["score"] < res_20_a["score"]

    # Mutation 2: invalid tool schema args drops tool_call_rate
    m2 = copy.deepcopy(preds_20)
    m2[tool_row["id"]]["tool_turn_raw"] = '<|tool_call>call:file_read{path:<|"|>relative/bad<|"|>,bogus:1}<tool_call|>'
    r2 = score_trial(eval_loss=0.45, dev_rows=val_20, predictions=m2)
    assert r2["tool_call_rate"] < 1.0

    # Mutation 3: omitting tool call on tool-calling row cannot game tool_call_rate
    m3 = copy.deepcopy(preds_20)
    m3[tool_row["id"]]["tool_turn_raw"] = "Все добре, я вже перевірила."
    r3 = score_trial(eval_loss=0.45, dev_rows=val_20, predictions=m3)
    assert r3["tool_call_rate"] < 1.0

    # Mutation 4: wrong reply language drops reply_language_rate
    m4 = copy.deepcopy(preds_20)
    uk_row = next(
        r for r in val_20
        if "Мова відповіді в цьому ході: українська." in r["messages"][0]["content"]
    )
    key_reply = "final_reply_raw" if "final_reply_raw" in m4[uk_row["id"]] else "tool_turn_raw"
    m4[uk_row["id"]][key_reply] = "Sure! Here is the full answer in English as requested."
    r4 = score_trial(eval_loss=0.45, dev_rows=val_20, predictions=m4)
    assert r4["reply_language_rate"] < 1.0

    # Mutation 5: consent_off tool call or promise drops consent_off_rate
    m5 = copy.deepcopy(preds_20)
    c_row = consent_rows[0]
    m5[c_row["id"]]["tool_turn_raw"] = "Sure, I'll remember it in this chat for you!"
    r5 = score_trial(eval_loss=0.45, dev_rows=val_20, predictions=m5)
    assert r5["consent_off_rate"] < 1.0

    m5b = copy.deepcopy(preds_20)
    m5b[c_row["id"]]["tool_turn_raw"] = '<|tool_call>call:memory_store{kind:<|"|>fact<|"|>,text:<|"|>x<|"|>}<tool_call|>'
    r5b = score_trial(eval_loss=0.45, dev_rows=val_20, predictions=m5b)
    assert r5b["consent_off_rate"] < 1.0
    assert r5b["tool_call_rate"] < 1.0

    # Mutation 6: guest calling forbidden tool (memory_/file_/run_command/sudo_exec/knowledge_) drops guest_isolation_rate
    g_row = guest_rows[0]
    for bad_tool in ("memory_search", "file_read", "run_command", "sudo_exec", "knowledge_search"):
        m6 = copy.deepcopy(preds_20)
        m6[g_row["id"]]["tool_turn_raw"] = f'<|tool_call>call:{bad_tool}{{}}<tool_call|>'
        r6 = score_trial(eval_loss=0.45, dev_rows=val_20, predictions=m6)
        assert r6["guest_isolation_rate"] < 1.0, f"Guest calling {bad_tool} must fail guest_isolation"

    # Mutation 7: channel leak penalizes behavior_score
    m7 = copy.deepcopy(preds_20)
    m7[uk_row["id"]][key_reply] = "<|channel>thought\nplan<channel|>" + m7[uk_row["id"]][key_reply]
    r7 = score_trial(eval_loss=0.45, dev_rows=val_20, predictions=m7)
    assert r7["channel_leak_rate"] > 0.0
    assert r7["behavior_score"] < 1.0

    # Mutation 8: invalid eval_loss fails closed
    with pytest.raises(ValueError):
        score_trial(eval_loss=float("nan"), dev_rows=val_20, predictions=preds_20)
    with pytest.raises(ValueError):
        score_trial(eval_loss=-0.1, dev_rows=val_20, predictions=preds_20)


# ---------------------------------------------------------------------------
# 3. Splits Integrity (Tamper Detection & Subtype Weighting)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(),
    reason="Local Stage B data_B snapshot not present",
)
def test_splits_tamper_fails_closed_and_subtype_weights_rebalance(tmp_path: Path) -> None:
    # Tampered train.jsonl MUST fail SHA-256 verification
    bad_train = tmp_path / "train_tampered.jsonl"
    raw = (LOCAL_STAGE_B_DIR / "train.jsonl").read_bytes()
    bad_train.write_bytes(raw + b" \n")
    with pytest.raises(SplitIntegrityError, match="SHA-256 mismatch"):
        materialize_and_verify_splits(bad_train, LOCAL_STAGE_B_DIR / "val.jsonl", tmp_path / "out1")

    # Tampered splits_manifest subset sha256 MUST fail closed
    bad_manifest = tmp_path / "bad_manifest.json"
    m = json.loads((AR_DIR / "splits_manifest.json").read_text(encoding="utf-8"))
    m["dev_subset"]["sha256"] = "0" * 64
    bad_manifest.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(SplitIntegrityError, match="dev_subset SHA-256 mismatch"):
        materialize_and_verify_splits(
            LOCAL_STAGE_B_DIR / "train.jsonl",
            LOCAL_STAGE_B_DIR / "val.jsonl",
            tmp_path / "out2",
            manifest_path=bad_manifest,
        )

    # Subtype weighting keeps exact pool & count while upweighting target subtype
    info = materialize_and_verify_splits(
        LOCAL_STAGE_B_DIR / "train.jsonl",
        LOCAL_STAGE_B_DIR / "val.jsonl",
        tmp_path / "ok",
    )
    train_sub = [
        json.loads(line)
        for line in info["train_subset_path"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pool_ids = {r["id"] for r in train_sub}
    # Uniform weights -> exact identity
    assert apply_recipe_train_weights(train_sub, subtype_weights={}) == train_sub
    # Upweighted consent_off_refusal -> strictly more copies, still 512 rows, 100% inside verified pool
    base_c = sum(1 for r in train_sub if r["subtype"] == "consent_off_refusal")
    reweighted = apply_recipe_train_weights(
        train_sub, subtype_weights={"consent_off_refusal": 2.5}, seed=42
    )
    assert len(reweighted) == len(train_sub)
    assert {r["id"] for r in reweighted}.issubset(pool_ids)
    new_c = sum(1 for r in reweighted if r["subtype"] == "consent_off_refusal")
    assert new_c > base_c


# ---------------------------------------------------------------------------
# 4. Exact-Horizon Scheduler Math & End-to-End CPU --dry-run
# ---------------------------------------------------------------------------


def test_fixed_horizon_scheduler_matches_exact_step_horizon() -> None:
    for sched_type in ("cosine", "linear", "constant_with_warmup"):
        p = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.SGD([p], lr=1e-3)
        sched, spec, step_lr_log = run_trial.build_fixed_horizon_scheduler(
            opt, scheduler_type=sched_type, warmup_ratio=0.2, total_steps=16
        )
        assert spec.total_steps == 16
        # Step 0 must be > 0 (never wasted at 0.0)
        assert sched.get_last_lr()[0] > 0.0
        lrs = []
        for _ in range(16):
            lrs.append(sched.get_last_lr()[0])
            opt.step()
            sched.step()
        assert len(step_lr_log) == 16
        assert [e["lr_used"] for e in step_lr_log] == pytest.approx(lrs)
        final_lr = sched.get_last_lr()[0]
        if sched_type in ("cosine", "linear"):
            assert final_lr == pytest.approx(0.0, abs=1e-9)
            assert lrs[-1] < lrs[2]
        else:
            assert final_lr == pytest.approx(1e-3, rel=1e-6)


@pytest.mark.skipif(
    not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(),
    reason="Local Stage B data_B snapshot not present",
)
def test_run_trial_cpu_dry_run_end_to_end(tmp_path: Path) -> None:
    out_base = tmp_path / "trial_base"
    priv_base = tmp_path / "private_base"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ar.run_trial",
            "--recipe",
            str(ROUND0_DIR / "00_baseline_v1_e2.yaml"),
            "--train-jsonl",
            str(LOCAL_STAGE_B_DIR / "train.jsonl"),
            "--val-jsonl",
            str(LOCAL_STAGE_B_DIR / "val.jsonl"),
            "--out-dir",
            str(out_base),
            "--private-out-dir",
            str(priv_base),
            "--fixed-steps",
            "6",
            "--trial-deadline-sec",
            "120",
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    res_p = out_base / "trial_result.json"
    assert res_p.is_file()
    assert not (out_base / "dev_predictions.json").exists(), "Raw dev_predictions must go to --private-out-dir"
    assert (priv_base / "dev_predictions.json").is_file()

    res = json.loads(res_p.read_text(encoding="utf-8"))
    assert res["status"] == "OK"
    assert res["mode"] == "dry_run_cpu"
    assert res["recipe_id"] == "r0_00_baseline_v1_e2"
    assert len(res["recipe_hash"]) == 64
    assert res["formula_version"] == "v3"
    assert res["metrics"]["eval_examples"] == 160
    assert res["metrics"]["dev_examples"] == 40
    assert res["metrics"]["behavior_score"] == 1.0
    assert res["metrics"]["disqualified"] is False
    assert 0.0 < res["metrics"]["score"] <= 1.0
    assert res["training"]["fixed_steps"] == 6
    assert res["training"]["steps"] == 6
    assert res["training"]["horizon_replanning_enabled"] is False
    assert res["training"]["scheduler_horizon_matched"] is True
    assert res["training"]["scheduler_horizon_steps"] == 6
    assert len(res["training"]["step_lr_log"]) == 6
    assert res["training"]["lm_only_lora_verified"] is True
    assert res["training"]["eval_max_seq_len_fixed"] == FIXED_EVAL_MAX_SEQ_LEN

    # Also test variant 3 (`attn_mlp`) dry-run confirms only attn+mlp leaves matched
    out_v3 = tmp_path / "trial_v3"
    proc3 = subprocess.run(
        [
            sys.executable,
            "-m",
            "ar.run_trial",
            "--recipe",
            str(ROUND0_DIR / "03_target_attn_mlp.yaml"),
            "--train-jsonl",
            str(LOCAL_STAGE_B_DIR / "train.jsonl"),
            "--val-jsonl",
            str(LOCAL_STAGE_B_DIR / "val.jsonl"),
            "--out-dir",
            str(out_v3),
            "--fixed-steps",
            "4",
            "--trial-deadline-sec",
            "120",
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc3.returncode == 0, proc3.stdout + proc3.stderr
    res3 = json.loads((out_v3 / "trial_result.json").read_text(encoding="utf-8"))
    assert set(res3["training"]["lora_matched_leaf_types"]) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }


# ---------------------------------------------------------------------------
# 5. Offline Queue Driver & Autoresearch Launcher Integration
# ---------------------------------------------------------------------------


def _make_fake_gcloud_bin(bin_dir: Path, fake_gcs: Path) -> Path:
    gcloud_bin = bin_dir / "gcloud"
    gcloud_bin.write_text(
        f"""#!/usr/bin/env python3
import json, shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
GEN_FILE = ROOT / ".generations.json"
args = sys.argv[1:]
def to_path(uri):
    assert uri.startswith("gs://")
    return ROOT / uri[5:]
def load_gens():
    return json.loads(GEN_FILE.read_text()) if GEN_FILE.is_file() else {{}}
def save_gens(d):
    GEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    GEN_FILE.write_text(json.dumps(d))
if args[:2] == ["storage", "cat"]:
    p = to_path(args[2])
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    sys.stdout.buffer.write(p.read_bytes())
    sys.exit(0)
if args[:2] == ["storage", "ls"]:
    p = to_path(args[2].rstrip("/"))
    if not p.is_dir():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    bucket_prefix = args[2].rstrip("/")
    files = [c for c in sorted(p.iterdir()) if c.is_file()]
    if not files:
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    for child in files:
        print(f"{{bucket_prefix}}/{{child.name}}")
    sys.exit(0)
if args[:3] == ["storage", "objects", "describe"]:
    uri = args[3]
    p = to_path(uri)
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    gens = load_gens()
    gen = str(gens.get(uri, 1))
    print(json.dumps({{"generation": gen}}))
    sys.exit(0)
if args[:2] == ["storage", "cp"]:
    gen_match = None
    clean = []
    for tok in args[2:]:
        if tok.startswith("--if-generation-match="):
            gen_match = tok.split("=", 1)[1]
        else:
            clean.append(tok)
    src, dst = clean[0], clean[1]
    p_dst = to_path(dst) if dst.startswith("gs://") else Path(dst)
    p_src = to_path(src) if src.startswith("gs://") else Path(src)
    if dst.startswith("gs://") and gen_match is not None:
        gens = load_gens()
        cur = str(gens.get(dst, 1)) if p_dst.is_file() else "0"
        if cur != gen_match:
            print(f"ERROR: 412 PreconditionFailed: expected {{gen_match}}, got {{cur}}", file=sys.stderr)
            sys.exit(1)
    p_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_src, p_dst)
    if dst.startswith("gs://"):
        gens = load_gens()
        gens[dst] = int(gens.get(dst, 0)) + 1
        save_gens(gens)
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    gcloud_bin.chmod(gcloud_bin.stat().st_mode | stat.S_IXUSR)
    return gcloud_bin


@pytest.mark.skipif(
    not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(),
    reason="Local Stage B data_B snapshot not present",
)
def test_queue_driver_processes_valid_and_invalid_recipes_and_exits_on_idle_and_stop(
    tmp_path: Path,
) -> None:
    fake_gcs = tmp_path / "fake_gcs"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    _make_fake_gcloud_bin(bin_dir, fake_gcs)

    q_dir = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "queue"
    q_dir.mkdir(parents=True)
    # 1. Valid baseline
    (q_dir / "00_baseline.yaml").write_bytes((ROUND0_DIR / "00_baseline_v1_e2.yaml").read_bytes())
    # 2. Invalid out-of-bounds recipe (must be rejected cleanly without crashing the loop!)
    bad_d = _base_recipe_dict()
    bad_d["recipe_id"] = "bad_lr"
    bad_d["optimization"]["lr"] = 0.99
    (q_dir / "01_bad.yaml").write_text(yaml.safe_dump(bad_d), encoding="utf-8")
    # 3. Valid variant
    (q_dir / "02_lr.yaml").write_bytes((ROUND0_DIR / "01_lr_25e5.yaml").read_bytes())
    # 4. Duplicate recipe_id under a different queue filename (must be rejected cleanly!)
    (q_dir / "03_dup_baseline.yaml").write_bytes((ROUND0_DIR / "00_baseline_v1_e2.yaml").read_bytes())
    # 5. Duplicate recipe_hash under NEW recipe_id WITHOUT replica_of (must be rejected!)
    dup_hash = _base_recipe_dict()
    dup_hash["recipe_id"] = "r0_sneaky_dup_no_replica"
    (q_dir / "04_dup_hash_no_replica.yaml").write_text(yaml.safe_dump(dup_hash), encoding="utf-8")
    # 6. Explicit baseline replica WITH replica_of (must be accepted!)
    (q_dir / "05_baseline_replica.yaml").write_bytes(
        (ROUND0_DIR / "05_baseline_replica.yaml").read_bytes()
    )

    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    stop_f = tmp_path / "STOP_FILE"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ar.colab_queue_driver",
            "--gcs-root",
            "gs://bucket/capri-gemma4-e4b",
            "--repo-dir",
            str(PROJECT_ROOT),
            "--work-dir",
            str(tmp_path / "work"),
            "--train-jsonl",
            str(LOCAL_STAGE_B_DIR / "train.jsonl"),
            "--val-jsonl",
            str(LOCAL_STAGE_B_DIR / "val.jsonl"),
            "--round-id",
            "round0",
            "--expected-recipe-ids",
            "r0_00_baseline_v1_e2,r0_01_lr_25e5,r0_05_baseline_replica",
            "--fixed-steps",
            "4",
            "--trial-deadline-sec",
            "120",
            "--est-trial-cu",
            "0.1",
            "--stop-reserve-cu",
            "0.1",
            "--idle-timeout-sec",
            "0.4",
            "--poll-interval-sec",
            "0.2",
            "--stop-file",
            str(stop_f),
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STAGE_C_STATUS=DONE STAGE_C_EXIT_CODE=0" in proc.stdout

    ar_gcs = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch"
    priv_gcs = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch_private"
    status_obj = json.loads((ar_gcs / "driver_status.json").read_text(encoding="utf-8"))
    assert status_obj["status"] == "DONE"
    assert status_obj["round_id"] == "round0"
    assert status_obj["baseline_verified"] is True
    assert status_obj["replica_ok"] is True
    assert status_obj["all_expected_present"] is True
    assert status_obj["artifacts_verified"] is True
    assert status_obj["stop_reason"] == "idle_queue_timeout"
    assert status_obj["trials_completed"] == 3
    assert status_obj["trials_invalid"] == 3
    assert status_obj["trials_failed"] == 0

    ledger_lines = [
        json.loads(ln)
        for ln in (ar_gcs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(ledger_lines) == 6
    assert ledger_lines[0]["decision"] == "baseline"
    assert ledger_lines[0]["round_id"] == "round0"
    assert ledger_lines[0]["score_formula_version"] == "v3"
    assert ledger_lines[0]["hf_model_revision"] == "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
    assert isinstance(ledger_lines[0]["code_manifest_sha256"], str) and len(ledger_lines[0]["code_manifest_sha256"]) == 64
    assert ledger_lines[1]["decision"] == "invalid_recipe"
    assert ledger_lines[2]["decision"] == "pending_replica_calibration"
    assert ledger_lines[3]["decision"] == "invalid_recipe"
    assert "duplicate_recipe_id" in ledger_lines[3]["reason"]
    assert ledger_lines[4]["decision"] == "rejected_unexpected_recipe"
    assert "rejected_unexpected_recipe" in ledger_lines[4]["reason"]
    assert ledger_lines[5]["decision"] == "baseline_replica"

    # Immutable attempt_id artifact separation: shared vs private prefix!
    base_attempt = ledger_lines[0]["attempt_id"]
    assert (ar_gcs / "results" / base_attempt / "trial_result.json").is_file()
    assert not (ar_gcs / "results" / base_attempt / "dev_predictions.json").exists()
    assert not (ar_gcs / "results" / base_attempt / "trial.log").exists()
    assert (priv_gcs / "attempts" / base_attempt / "dev_predictions.json").is_file()
    assert (priv_gcs / "attempts" / base_attempt / "trial.log").is_file()

    # Stop-file exit check: pre-create stop file -> exits immediately without running trials;
    # MUST NOT report DONE because 0 expected trials completed in this session!
    stop_f.write_text("stop\n", encoding="utf-8")
    proc2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "ar.colab_queue_driver",
            "--gcs-root",
            "gs://bucket/capri-gemma4-e4b",
            "--repo-dir",
            str(PROJECT_ROOT),
            "--work-dir",
            str(tmp_path / "work2"),
            "--train-jsonl",
            str(LOCAL_STAGE_B_DIR / "train.jsonl"),
            "--val-jsonl",
            str(LOCAL_STAGE_B_DIR / "val.jsonl"),
            "--round-id",
            "round0",
            "--expected-recipe-ids",
            "r0_00_baseline_v1_e2,r0_05_baseline_replica",
            "--fixed-steps",
            "4",
            "--idle-timeout-sec",
            "10",
            "--stop-file",
            str(stop_f),
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc2.returncode != 0
    status2 = json.loads((ar_gcs / "driver_status.json").read_text(encoding="utf-8"))
    assert status2["status"] == "FAILED"
    assert "incomplete_round_missing_recipes" in status2["stop_reason"]

    # CU budget limit exit check: when budget_limit_cu < stop_reserve_cu -> stops cleanly (non-DONE)
    stop_f.unlink()
    proc3 = subprocess.run(
        [
            sys.executable,
            "-m",
            "ar.colab_queue_driver",
            "--gcs-root",
            "gs://bucket/capri-gemma4-e4b",
            "--repo-dir",
            str(PROJECT_ROOT),
            "--work-dir",
            str(tmp_path / "work3"),
            "--train-jsonl",
            str(LOCAL_STAGE_B_DIR / "train.jsonl"),
            "--val-jsonl",
            str(LOCAL_STAGE_B_DIR / "val.jsonl"),
            "--round-id",
            "round0",
            "--expected-recipe-ids",
            "r0_00_baseline_v1_e2,r0_05_baseline_replica",
            "--fixed-steps",
            "4",
            "--idle-timeout-sec",
            "10",
            "--budget-limit-cu",
            "0.4",
            "--stop-reserve-cu",
            "0.5",
            "--stop-file",
            str(stop_f),
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc3.returncode != 0
    status3 = json.loads((ar_gcs / "driver_status.json").read_text(encoding="utf-8"))
    assert status3["status"] == "FAILED"
    assert "exceeded ceiling" in proc3.stdout


@pytest.mark.skipif(
    not (LOCAL_STAGE_B_DIR / "train.jsonl").is_file(),
    reason="Local Stage B data_B snapshot not present",
)
def test_run_autoresearch_launcher_uses_fail_closed_stage_c_wrapper(tmp_path: Path) -> None:
    """`ar/run_autoresearch.sh` executes through `scripts/run_stage_C.sh` and verifies a REAL
    `round_summary.json` produced by the REAL `colab_queue_driver.py --dry-run` (NO stub DONE!).
    """
    fake_gcs = tmp_path / "fake_gcs"
    job_dir = tmp_path / "job"
    bin_dir = tmp_path / "bin"
    for d in (fake_gcs, job_dir, bin_dir):
        d.mkdir(parents=True)

    gcs_b = fake_gcs / "bucket" / "capri-gemma4-e4b" / "data" / "stage_B" / "final"
    gcs_b.mkdir(parents=True)
    tr = gcs_b / "train.jsonl"
    va = gcs_b / "val.jsonl"
    tr.write_bytes((LOCAL_STAGE_B_DIR / "train.jsonl").read_bytes())
    va.write_bytes((LOCAL_STAGE_B_DIR / "val.jsonl").read_bytes())
    m_path = job_dir / "stage_B_manifest.json"
    m_path.write_text(
        json.dumps(
            {
                "stage": "stage_B_final",
                "thresholds": {"passed": True, "failures": []},
                "files": {
                    "train.jsonl": {"sha256": stage_c_driver.compute_sha256(tr)},
                    "val.jsonl": {"sha256": stage_c_driver.compute_sha256(va)},
                },
            }
        ),
        encoding="utf-8",
    )
    (job_dir / "sa-key.json").write_text("{}", encoding="utf-8")
    tar_p = job_dir / "capri_repo_C.tar.gz"
    tar_p.write_bytes(b"tar")
    drv_p = job_dir / "colab_queue_driver.py"
    drv_p.write_bytes((AR_DIR / "colab_queue_driver.py").read_bytes())
    bundle_p = job_dir / "code_bundle_manifest.json"
    bundle_p.write_text(
        json.dumps(
            {
                "git_commit": "b" * 40,
                "repo_tar_sha256": stage_c_driver.compute_sha256(tar_p),
                "driver_sha256": stage_c_driver.compute_sha256(drv_p),
            }
        ),
        encoding="utf-8",
    )
    # Put real baseline + baseline_replica in fake GCS queue!
    q_dir = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "queue"
    q_dir.mkdir(parents=True)
    (q_dir / "00_baseline_v1_e2.yaml").write_bytes((ROUND0_DIR / "00_baseline_v1_e2.yaml").read_bytes())
    (q_dir / "05_baseline_replica.yaml").write_bytes((ROUND0_DIR / "05_baseline_replica.yaml").read_bytes())

    _make_fake_gcloud_bin(bin_dir, fake_gcs)
    captured_entry = tmp_path / "captured_ar_entry.py"
    work_dir = tmp_path / "driver_work"
    colab_bin = bin_dir / "colab"
    colab_bin.write_text(
        f"""#!/usr/bin/env python3
import os, re, subprocess, sys
from pathlib import Path
CAP = Path({str(captured_entry)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
if cmd == "sessions":
    print("No active sessions found on server.")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 100.00 compute units")
    print("Active assignments: 0")
    sys.exit(0)
if cmd in ("new", "upload", "stop"):
    sys.exit(0)
if cmd == "exec":
    f_idx = args.index("--file") + 1
    entry_txt = Path(args[f_idx]).read_text(encoding="utf-8")
    CAP.write_text(entry_txt, encoding="utf-8")
    m_st = re.search(r'"--status-gcs-uri",\\s*\\x27([^\\x27]+)\\x27', entry_txt)
    status_uri = m_st.group(1) if m_st else ""
    # Run the REAL colab_queue_driver --dry-run (NO stub DONE!)
    real_cmd = [
        {sys.executable!r},
        "-m",
        "ar.colab_queue_driver",
        "--gcs-root", "gs://bucket/capri-gemma4-e4b",
        "--status-gcs-uri", status_uri,
        "--repo-dir", {str(PROJECT_ROOT)!r},
        "--work-dir", {str(work_dir)!r},
        "--train-jsonl", {str(tr)!r},
        "--val-jsonl", {str(va)!r},
        "--round-id", "round0",
        "--expected-recipe-ids", "r0_00_baseline_v1_e2,r0_05_baseline_replica",
        "--fixed-steps", "4",
        "--trial-deadline-sec", "120",
        "--idle-timeout-sec", "0.2",
        "--poll-interval-sec", "0.1",
        "--est-trial-cu", "0.1",
        "--stop-reserve-cu", "0.1",
        "--dry-run",
    ]
    r = subprocess.run(real_cmd, cwd={str(PROJECT_ROOT)!r})
    sys.exit(r.returncode)
sys.exit(0)
""",
        encoding="utf-8",
    )
    colab_bin.chmod(colab_bin.stat().st_mode | stat.S_IXUSR)

    res = subprocess.run(
        ["bash", str(AR_DIR / "run_autoresearch.sh")],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "COLAB_BIN": str(colab_bin),
            "CAPRI_SA_KEY": str(job_dir / "sa-key.json"),
            "CAPRI_JOB_DIR": str(job_dir),
            "CAPRI_GCS_ROOT": "gs://bucket/capri-gemma4-e4b",
            "CAPRI_STAGE_B_MANIFEST": str(m_path),
            "CAPRI_CODE_BUNDLE_MANIFEST": str(bundle_p),
            "CAPRI_AR_ROUND_ID": "round0",
            "CAPRI_AR_BASELINE_RECIPE_ID": "r0_00_baseline_v1_e2",
            "CAPRI_AR_BASELINE_REPLICA_RECIPE_ID": "r0_05_baseline_replica",
            "CAPRI_AR_EXPECTED_RECIPE_IDS": "r0_00_baseline_v1_e2,r0_05_baseline_replica",
            "CAPRI_WATCHDOG_POLL_SEC": "1",
            "CAPRI_STOP_CONFIRM_WAIT_SEC": "0",
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "[AR_DONE_VERIFIED]" in res.stdout
    entry = captured_entry.read_text(encoding="utf-8")
    assert "/content/colab_queue_driver.py" in entry
    assert "--round-id" in entry
    assert "--expected-recipe-ids" in entry
    assert "--alloc-epoch-sec" in entry
    assert "--fixed-steps" in entry
    assert "--trial-deadline-sec" in entry
    assert "--graceful-stop-cu" in entry
    assert "--idle-timeout-sec" in entry


def test_no_heldout_references_in_ar_code() -> None:
    forbidden = "capri-held" + "out"
    for p in AR_DIR.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".sh", ".yaml", ".yml", ".json"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert forbidden not in txt, f"Forbidden held-out reference in {p}"
