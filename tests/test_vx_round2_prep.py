"""Red->green tests for vx_round2 data-ablation prep (open pools, provenance, B-12 sandbox NL2SH, recipes, 100-step AR)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def test_1_open_pools_provenance_registry_enforces_open_teachers_only() -> None:
    from capri_ft import open_pools_r2 as op

    assert set(op.APPROVED_OPEN_POOL_SPECS.keys()) == {
        "nemotron_tc",
        "when2call",
        "nl2sh_alfa",
        "helpsteer2",
    }
    for name, spec in op.APPROVED_OPEN_POOL_SPECS.items():
        assert len(spec.revision) == 40, f"{name} must pin 40-char HF commit SHA"
        assert spec.license in {"Apache-2.0", "CC-BY-4.0", "MIT"}
        assert spec.open_teacher_verified is True

    # Closed / undisclosed / gated datasets MUST be explicitly recorded as rejected/skipped
    for bad_repo in (
        "NousResearch/hermes-function-calling-v1",
        "glaiveai/glaive-function-calling-v2",
        "Salesforce/xlam-function-calling-60k",
    ):
        assert bad_repo in op.REJECTED_OPEN_DATASETS
        assert op.REJECTED_OPEN_DATASETS[bad_repo]["status"] in ("REJECTED", "SKIPPED")
        assert op.REJECTED_OPEN_DATASETS[bad_repo]["reason"]


def test_2_nemotron_tc_mapper_strips_think_checks_generator_and_isolates_foreign_tools() -> None:
    from capri_ft import open_pools_r2 as op
    from capri_ft.validate import validate_sft_example

    good_row = {
        "uuid": "u-1",
        "license": "CC BY 4.0",
        "generator": "Qwen3-235B-A22B",
        "reasoning": "on",
        "metadata": json.dumps(
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather_forecast",
                            "description": "Fetch weather forecast for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string", "description": "City name"}},
                                "required": ["city"],
                            },
                        },
                    }
                ]
            }
        ),
        "messages": [
            {"role": "user", "content": "What is the forecast for Kyiv tomorrow?"},
            {
                "role": "assistant",
                "content": "<think>\nI should call get_weather_forecast for Kyiv.\n</think>\n",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather_forecast", "arguments": '{"city": "Kyiv"}'},
                    }
                ],
            },
            {"role": "tool", "content": '{"city": "Kyiv", "temp_c": 12, "condition": "cloudy"}'},
            {
                "role": "assistant",
                "content": "<think>\nNow summarize.\n</think>\nTomorrow in Kyiv it will be cloudy with 12°C.",
            },
        ],
    }
    rec = op.map_nemotron_tc_record(good_row)
    assert rec is not None
    assert rec["origin"] == "open"
    assert rec["pool"] == "nemotron_tc"
    assert rec["foreign_tools"] is True
    assert "<think>" not in json.dumps(rec)
    assert [t["function"]["name"] for t in rec["tools"]] == ["get_weather_forecast"]
    vr = validate_sft_example(rec, strict_b12_tools=False)
    assert vr.ok, vr.errors

    # Closed model generator MUST be rejected
    bad_gen = dict(good_row, generator="gpt-4o-2024-08-06")
    assert op.map_nemotron_tc_record(bad_gen) is None

    # Collision with B-12 tool name (`run_command`) MUST be rejected so foreign schemas never mix with B-12's 17 tools
    b12_collision = dict(
        good_row,
        metadata=json.dumps(
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "run_command",
                            "description": "Foreign collision",
                            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
                        },
                    }
                ]
            }
        ),
    )
    assert op.map_nemotron_tc_record(b12_collision) is None


def test_3_when2call_mapper_parses_toolcall_and_filters_boilerplate() -> None:
    from capri_ft import open_pools_r2 as op
    from capri_ft.validate import validate_sft_example

    tool_row = {
        "tools": [
            json.dumps(
                {
                    "name": "convert_currency",
                    "description": "Convert money between currencies.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "amount": {"type": "number"},
                            "from_currency": {"type": "string"},
                            "to_currency": {"type": "string"},
                        },
                        "required": ["amount", "from_currency", "to_currency"],
                    },
                }
            )
        ],
        "messages": [
            {"role": "user", "content": "Convert 50 USD to EUR please."},
            {
                "role": "assistant",
                "content": '<TOOLCALL>[{"name": "convert_currency", "arguments": {"amount": 50, "from_currency": "USD", "to_currency": "EUR"}}]</TOOLCALL>',
            },
        ],
    }
    rec = op.map_when2call_record(tool_row)
    assert rec is not None
    assert rec["pool"] == "when2call"
    assert rec["foreign_tools"] is True
    assert rec["messages"][-1]["tool_calls"][0]["function"]["name"] == "convert_currency"
    vr = validate_sft_example(rec, strict_b12_tools=False, allow_terminal_tool_call=True)
    assert vr.ok, vr.errors

    # Boilerplate AI refusal MUST be dropped
    bad_refusal = {
        "tools": tool_row["tools"],
        "messages": [
            {"role": "user", "content": "Help me convert money."},
            {"role": "assistant", "content": "As an AI language model, I cannot fulfill this request."},
        ],
    }
    assert op.map_when2call_record(bad_refusal) is None


def test_4_nl2sh_sandbox_executes_safe_commands_and_rejects_unsafe() -> None:
    from capri_ft import open_pools_r2 as op
    from capri_ft.validate import validate_sft_example

    rec = op.build_nl2sh_sandbox_record(
        nl="list all files in the current directory including hidden files",
        bash_cmd="ls -a",
        difficulty=0,
    )
    assert rec is not None
    assert rec["pool"] == "nl2sh_alfa"
    assert rec["foreign_tools"] is False
    assert [t["function"]["name"] for t in rec["tools"]] == ["run_command"]
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    tc_args = rec["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert tc_args["cwd"] == "/home/user/workspace"
    assert tc_args["declared_effects"]
    tool_payload = json.loads(rec["messages"][3]["content"])
    assert tool_payload["status"] == "completed"
    assert tool_payload["content"]["exit_code"] == 0
    vr = validate_sft_example(rec, strict_b12_tools=True)
    assert vr.ok, vr.errors

    # Unsafe / sudo / network commands MUST be rejected
    assert op.build_nl2sh_sandbox_record(nl="install vim", bash_cmd="sudo apt-get install vim") is None
    assert op.build_nl2sh_sandbox_record(nl="download file", bash_cmd="curl https://example.com/a") is None
    assert op.build_nl2sh_sandbox_record(nl="wipe disk", bash_cmd="rm -rf /") is None


def test_5_helpsteer2_mapper_enforces_quality_and_identity_gates() -> None:
    from capri_ft import open_pools_r2 as op
    from capri_ft.validate import validate_sft_example

    good = {
        "prompt": "Explain the difference between a list and a tuple in Python.",
        "response": "In Python, a list is mutable (you can append, remove, or modify elements in place), whereas a tuple is immutable once created. Tuples are hashable when all elements are hashable, so they can serve as dictionary keys.",
        "helpfulness": 4,
        "correctness": 4,
        "coherence": 4,
        "complexity": 2,
        "verbosity": 2,
    }
    rec = op.map_helpsteer2_record(good)
    assert rec is not None
    assert rec["pool"] == "helpsteer2"
    assert rec["tools"] == []
    vr = validate_sft_example(rec, strict_b12_tools=True)
    assert vr.ok, vr.errors

    # Low helpfulness or conflicting identity MUST be rejected
    assert op.map_helpsteer2_record({**good, "helpfulness": 2}) is None
    assert op.map_helpsteer2_record({**good, "response": "I am ChatGPT developed by OpenAI."}) is None


def test_6_recipe_schema_supports_data_ablations_preserving_r1_hashes_and_foreign_cap() -> None:
    from ar.recipe_schema import load_and_validate_recipe, validate_recipe_dict, RecipeValidationError

    # Existing Round 1 recipe hash MUST remain 100% identical
    r1_08 = load_and_validate_recipe(REPO_ROOT / "ar" / "rounds" / "round1" / "09_r1_08_official_lr2e4_r32a64.yaml")
    assert r1_08.data.base_dataset == "stage_b_v1"
    assert r1_08.data.train_mode == "subset_512"
    assert r1_08.data.extra_pools == {}

    # Valid vx_round2 full_mix recipe with extra_pools
    r2_raw = {
        "schema_version": 1,
        "recipe_id": "vx_r2_test_combo",
        "description": "Test combo",
        "hypothesis": "Test",
        "lora": {"r": 32, "alpha": 64, "dropout": 0.0, "target_modules": "all_linear"},
        "optimization": {
            "lr": 0.0002,
            "warmup_ratio": 0.05,
            "lr_scheduler_type": "cosine",
            "weight_decay": 0.01,
            "seed": 42,
        },
        "data": {
            "max_seq_len": 6144,
            "multiturn_weight": 1.0,
            "subtype_weights": {},
            "base_dataset": "stage_b_v2",
            "train_mode": "full_mix",
            "extra_pools": {"nemotron_tc": 102, "when2call": 102, "nl2sh_alfa": 150, "helpsteer2": 199},
        },
    }
    rec = validate_recipe_dict(r2_raw)
    assert rec.data.base_dataset == "stage_b_v2"
    assert rec.data.train_mode == "full_mix"
    assert rec.data.extra_pools["nl2sh_alfa"] == 150

    # Foreign tool share > 10% MUST fail closed!
    too_much_foreign = json.loads(json.dumps(r2_raw))
    too_much_foreign["data"]["extra_pools"] = {"nemotron_tc": 300}
    with pytest.raises(RecipeValidationError, match="10%|foreign"):
        validate_recipe_dict(too_much_foreign)


def test_7_vx_round2_recipes_and_launcher_dry_run_100_steps(tmp_path: Path) -> None:
    from ar.recipe_schema import load_and_validate_recipe
    from vertex import launcher

    r2_dir = REPO_ROOT / "ar" / "rounds" / "vx_round2"
    yamls = sorted(r2_dir.glob("*.yaml"))
    assert len(yamls) == 9, f"Expected 9 vx_round2 recipes, found {len(yamls)}"

    loaded = [load_and_validate_recipe(p) for p in yamls]
    ids = [r.recipe_id for r in loaded]
    assert len(set(ids)) == 9
    for r in loaded:
        # All recipes inherit r1_08 LoRA & optimization hyperparameters + full_mix
        assert r.lora.r == 32 and r.lora.alpha == 64 and r.lora.dropout == 0.0 and r.lora.target_modules == "all_linear"
        assert r.optimization.lr == pytest.approx(2e-4)
        assert r.data.train_mode == "full_mix"
    # Noise replicas: 01 -> 00, 08 -> 07
    assert loaded[1].replica_of == loaded[0].recipe_id
    assert loaded[1].hyperparams_hash_ignoring_seed() == loaded[0].hyperparams_hash_ignoring_seed()
    assert loaded[8].replica_of == loaded[7].recipe_id
    assert loaded[8].hyperparams_hash_ignoring_seed() == loaded[7].hyperparams_hash_ignoring_seed()

    # Dry-run 9 Spot A100 specs with fixed_steps=100 without calling gcloud!
    digest = "sha256:675ca10451a49aecd5b103a002c0af15144d9c1dc5b37be2da0ba8c1edf6f05a"
    img = f"us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@{digest}"
    specs = [
        launcher.build_ar_trial_job_spec(
            project=launcher.DEFAULT_GCP_PROJECT,
            region=launcher.DEFAULT_SPOT_REGIONS[i % 3],
            image_uri=img,
            gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
            round_id="vx_round2",
            recipe_id=r.recipe_id,
            recipe_gcs_uri=f"gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/vx_round2/{p.name}",
            fixed_steps=100,
            trial_deadline_sec=5400.0,
        )
        for i, (p, r) in enumerate(zip(yamls, loaded))
    ]
    assert len(specs) == 9
    for sp in specs:
        c_args = sp["jobSpec"]["workerPoolSpecs"][0]["containerSpec"]["args"]
        assert "--fixed-steps" in c_args
        assert c_args[c_args.index("--fixed-steps") + 1] == "100"
        assert sp["jobSpec"]["scheduling"]["strategy"] == "SPOT"


def test_8_full_mix_loader_uses_full_v2_plus_pools_and_locks_v1_val(tmp_path: Path) -> None:
    from ar import run_trial
    from ar.recipe_schema import load_and_validate_recipe

    v2_train = REPO_ROOT / "work" / "stage_B_v2" / "final" / "train.jsonl"
    v1_val = REPO_ROOT / "work" / "stage_B_v2" / "final" / "val.jsonl"
    pools_dir = REPO_ROOT / "data" / "open_pools"
    if not (v2_train.is_file() and v1_val.is_file() and (pools_dir / "nemotron_tc.jsonl").is_file()):
        pytest.skip("Local stage_B_v2 or open_pools not present")

    rec_combo = load_and_validate_recipe(REPO_ROOT / "ar" / "rounds" / "vx_round2" / "07_vx_r2_07_combo_all_pools.yaml")
    rows, meta = run_trial._load_full_mix_train_rows(
        train_jsonl=v2_train,
        recipe=rec_combo,
        open_pools_dir=pools_dir,
        seed=42,
    )
    assert len(rows) == 1945 + 102 + 102 + 150 + 199 == 2498
    assert meta["foreign_tool_rows"] == 204
    assert meta["foreign_tool_share"] <= 0.10

    # End-to-end CPU dry-run on combo recipe with frozen v1 val (160) + dev v2 (60) + score v3
    res = run_trial.run_dry_run_trial(
        recipe=rec_combo,
        train_jsonl=v2_train,
        val_jsonl=v1_val,
        out_dir=tmp_path / "out_combo",
        private_out_dir=tmp_path / "priv_combo",
        splits_manifest=REPO_ROOT / "ar" / "splits_manifest_v2.json",
        code_manifest_path=REPO_ROOT / "ar" / "code_manifest.json",
        fixed_steps=2,
        trial_deadline_sec=300.0,
        skip_code_manifest=True,
        open_pools_dir=pools_dir,
    )
    assert res["status"] == "OK"
    assert res["formula_version"] == "v3"
    assert res["metrics"]["eval_examples"] == 160
    assert res["metrics"]["dev_examples"] == 60
    assert res["training"]["train_mix_pre_filter"]["total_rows"] == 2498
