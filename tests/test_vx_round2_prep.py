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


@pytest.fixture(autouse=True)
def _clean_vertex_adc_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate Vertex tests from unrelated Colab driver tests that mutate os.environ."""
    for var in ("CAPRI_SA_KEY_JSON", "CAPRI_SA_KEY_SECRET_REF", "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.delenv(var, raising=False)


def test_1_open_pools_provenance_registry_enforces_open_teachers_only() -> None:
    from capri_ft import open_pools_r2 as op

    assert set(op.APPROVED_OPEN_POOL_SPECS.keys()) == {
        "nemotron_tc",
        "when2call",
        "nl2sh_alfa",
        "human_replay_v2",
    }
    for name, spec in op.APPROVED_OPEN_POOL_SPECS.items():
        if name == "human_replay_v2":
            assert "aya=" in spec.revision and "oasst2=" in spec.revision
        else:
            assert len(spec.revision) == 40, f"{name} must pin 40-char HF commit SHA"
        assert spec.license in {"Apache-2.0", "CC-BY-4.0", "MIT"}
        assert spec.open_teacher_verified is True

    # Closed / undisclosed / gated / non-open-weight datasets MUST be explicitly recorded as rejected/skipped
    for bad_repo in (
        "nvidia/HelpSteer2",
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


def test_5_human_replay_v2_mapper_enforces_v2_quality_and_identity_gates() -> None:
    from capri_ft import open_pools_r2 as op
    from capri_ft.open_replay_v2 import map_aya_uk_replay_record, map_oasst2_en_replay_record
    from capri_ft.validate import validate_sft_example

    good_uk = {
        "inputs": "Поясни різницю між списком і кортежем у Python.",
        "targets": "У Python список є змінним (можна додавати, видаляти чи оновлювати елементи), а кортеж — незмінним після створення. Кортежі можна використовувати як ключі словника, якщо всі їхні елементи хешовані.",
        "language_code": "ukr",
        "language": "Ukrainian",
    }
    rec_uk = op.tag_human_replay_v2_record(map_aya_uk_replay_record(good_uk))
    assert rec_uk is not None
    assert rec_uk["pool"] == "human_replay_v2"
    assert rec_uk["tools"] == []
    vr_uk = validate_sft_example(rec_uk, strict_b12_tools=True)
    assert vr_uk.ok, vr_uk.errors

    good_en = {
        "turns": [(
            "Explain the difference between a list and a tuple in Python.",
            "In Python, a list is mutable (you can append, remove, or modify elements in place), whereas a tuple is immutable once created. Tuples are hashable when all elements are hashable, so they can serve as dictionary keys.",
        )]
    }
    rec_en = op.tag_human_replay_v2_record(map_oasst2_en_replay_record(good_en))
    assert rec_en is not None
    assert rec_en["pool"] == "human_replay_v2"
    assert rec_en["tools"] == []
    vr_en = validate_sft_example(rec_en, strict_b12_tools=True)
    assert vr_en.ok, vr_en.errors

    # Conflicting identity MUST be rejected
    assert op.tag_human_replay_v2_record(
        map_oasst2_en_replay_record({"turns": [("Who are you?", "I am ChatGPT developed by OpenAI.")]})
    ) is None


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
            "extra_pools": {"nemotron_tc": 102, "when2call": 102, "nl2sh_alfa": 150, "human_replay_v2": 43},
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
    assert len(rows) == 1945 + 102 + 102 + 150 + 43 == 2342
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
    assert res["training"]["train_mix_pre_filter"]["total_rows"] == 2342


def test_9_finding1_done_and_worker_reconcile_require_full_bound_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import subprocess
    from ar import splits
    from train import stage_c_driver
    from vertex import entrypoint, launcher

    d_hex = "36c495dc" + "0" * 56
    full_digest = f"sha256:{d_hex}"
    img = f"us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@{full_digest}"
    splits_mf = json.loads((REPO_ROOT / "ar" / "splits_manifest_v2.json").read_text(encoding="utf-8"))
    val_sha = splits_mf["source"]["val.jsonl"]["sha256"]
    dev_sha = splits_mf["dev_subset_v2"]["sha256"]
    r_sha = "a" * 64

    # 9a. Bare {"status": "OK"} payload MUST NOT produce DONE!
    reg_bad = launcher.SubmissionRegistry(local_path=tmp_path / "reg_9a.jsonl")
    rn = "projects/249916677093/locations/us-central1/customJobs/9001"
    out_bad = launcher.run_ar_round_orchestrator(
        round_id="vx_round2",
        recipe_specs=[{
            "recipe_id": "vx_r2_00_base_v2",
            "recipe_gcs_uri": "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/00.yaml",
            "recipe_sha256": r_sha,
            "train_mode": "full_mix",
        }],
        project=launcher.DEFAULT_GCP_PROJECT,
        regions=["us-central1"],
        image_uri=img,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        fixed_steps=100,
        min_comparable_results=1,
        poll_interval_sec=0.01,
        registry=reg_bad,
        verify_smoke_fn=lambda **_k: {"status": "OK"},
        reserve_round_gpu_fn=lambda **_k: {"gpu_type": "A100", "fixed_steps": 100},
        create_fn=lambda spec: (
            reg_bad.record_intent(
                request_id=spec["request_id"], project=spec["project"], region=spec["region"],
                display_name=spec["displayName"], labels=dict(spec["labels"]), mode="ar-trial",
                reserved_usd=2.0, max_runtime_sec=5700, round_id="vx_round2",
            ),
            reg_bad.record_submission(
                resource_name=rn, request_id=spec["request_id"], project=spec["project"], region=spec["region"],
                display_name=spec["displayName"], labels=dict(spec["labels"]), mode="ar-trial",
                reserved_usd=2.0, max_runtime_sec=5700, round_id="vx_round2",
            ),
            launcher.VertexJobHandle(
                resource_name=rn, display_name=spec["displayName"], region=spec["region"], labels=dict(spec["labels"])
            ),
        )[-1],
        describe_fn=lambda h: {
            "name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
            "state": "JOB_STATE_SUCCEEDED", "startTime": "2026-12-07T10:00:00Z", "endTime": "2026-12-07T10:30:00Z",
        },
        cancel_fn=lambda _h: None,
        read_status_fn=lambda _rid: {"status": "OK", "recipe_id": "vx_r2_00_base_v2"},
    )
    assert out_bad["status"] != "DONE"
    assert out_bad["completed"] == {}

    # 9b. Complete, finite, bound metadata produces DONE!
    reg_ok = launcher.SubmissionRegistry(local_path=tmp_path / "reg_9b.jsonl")
    rn_ok = "projects/249916677093/locations/us-central1/customJobs/9002"
    out_ok = launcher.run_ar_round_orchestrator(
        round_id="vx_round2",
        recipe_specs=[{
            "recipe_id": "vx_r2_00_base_v2",
            "recipe_gcs_uri": "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/00.yaml",
            "recipe_sha256": r_sha,
            "train_mode": "full_mix",
        }],
        project=launcher.DEFAULT_GCP_PROJECT,
        regions=["us-central1"],
        image_uri=img,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        fixed_steps=100,
        min_comparable_results=1,
        poll_interval_sec=0.01,
        registry=reg_ok,
        verify_smoke_fn=lambda **_k: {"status": "OK"},
        reserve_round_gpu_fn=lambda **_k: {"gpu_type": "A100", "fixed_steps": 100},
        create_fn=lambda spec: (
            reg_ok.record_intent(
                request_id=spec["request_id"], project=spec["project"], region=spec["region"],
                display_name=spec["displayName"], labels=dict(spec["labels"]), mode="ar-trial",
                reserved_usd=2.0, max_runtime_sec=5700, round_id="vx_round2",
            ),
            reg_ok.record_submission(
                resource_name=rn_ok, request_id=spec["request_id"], project=spec["project"], region=spec["region"],
                display_name=spec["displayName"], labels=dict(spec["labels"]), mode="ar-trial",
                reserved_usd=2.0, max_runtime_sec=5700, round_id="vx_round2",
            ),
            launcher.VertexJobHandle(
                resource_name=rn_ok, display_name=spec["displayName"], region=spec["region"], labels=dict(spec["labels"])
            ),
        )[-1],
        describe_fn=lambda h: {
            "name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
            "state": "JOB_STATE_SUCCEEDED", "startTime": "2026-12-07T10:00:00Z", "endTime": "2026-12-07T10:30:00Z",
        },
        cancel_fn=lambda _h: None,
        read_status_fn=lambda _rid: {
            "status": "OK",
            "round_id": "vx_round2",
            "recipe_id": "vx_r2_00_base_v2",
            "recipe_file_sha256": r_sha,
            "image_digest": full_digest,
            "fixed_steps": 100,
            "steps": 100,
            "scheduler_horizon_matched": True,
            "val_sha256": val_sha,
            "dev_subset_sha256": dev_sha,
            "score_formula_version": "v3",
            "score": 0.78,
            "eval_loss": 0.41,
            "behavior_score": 0.88,
        },
    )
    assert out_ok["status"] == "DONE"
    assert "vx_r2_00_base_v2" in out_ok["completed"]

    # 9c. Worker reconciliation MUST NOT reuse a ledger row whose digest/recipe_sha/horizon/eval_hashes mismatch!
    y_bytes = (REPO_ROOT / "ar" / "rounds" / "vx_round2" / "00_vx_r2_00_base_v2.yaml").read_bytes()
    y_sha = hashlib.sha256(y_bytes).hexdigest()
    stale_ledger = [{
        "round_id": "vx_round2",
        "trial_key": "vx_round2:vx_r2_00_base_v2:a1",
        "recipe_id": "vx_r2_00_base_v2",
        "recipe_file_sha256": "b" * 64,  # MISMATCH!
        "image_digest": full_digest,
        "fixed_steps": 100,
        "steps": 100,
        "scheduler_horizon_matched": True,
        "val_sha256": val_sha,
        "dev_subset_sha256": dev_sha,
        "score_formula_version": "v3",
        "gpu_type": "A100",
        "status": "OK",
        "score": 0.77,
        "eval_loss": 0.42,
        "behavior_score": 0.85,
    }]
    subproc_ran = {"hit": False}
    monkeypatch.setenv("CAPRI_IMAGE_DIGEST", full_digest)
    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", lambda **k: {"gpu_name": "NVIDIA A100"})
    monkeypatch.setattr(stage_c_driver, "verify_stage_b_dataset_hashes", lambda *a, **k: {})
    monkeypatch.setattr(entrypoint, "verify_full_pinned_snapshot_local", lambda *a, **k: None)
    monkeypatch.setattr(entrypoint, "_run_gcloud", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "not found"))
    monkeypatch.setattr(entrypoint, "load_existing_ledger", lambda *a, **k: [dict(r) for r in stale_ledger])
    monkeypatch.setattr(entrypoint, "_gcloud_cp", lambda src, dst, **k: (Path(dst).write_bytes(y_bytes) if str(dst).endswith(".yaml") else Path(dst).write_text("{}\n"), 0)[1])
    monkeypatch.setattr(entrypoint, "_upload_immutable_artifact", lambda *a, **k: {"sha256": "0" * 64})
    monkeypatch.setattr(entrypoint, "_publish_json_gcs", lambda *a, **k: None)
    monkeypatch.setattr(entrypoint, "append_ledger_entry_cas", lambda entry, **k: {**entry, "trial_index": 2})

    def _run_sub(cmd: Any, **k: Any) -> tuple[int, bool]:
        subproc_ran["hit"] = True
        out_d = Path(cmd[cmd.index("--out-dir") + 1])
        out_d.mkdir(parents=True, exist_ok=True)
        (out_d / "trial_result.json").write_text(
            json.dumps({
                "status": "OK",
                "formula_version": "v3",
                "splits_verified": {"source_val_sha256": val_sha, "dev_subset_sha256": dev_sha},
                "training": {"steps": 100, "fixed_steps": 100, "scheduler_horizon_matched": True, "consumed_examples_total": 1600, "consumed_by_source": {"capri": 1410, "aya_uk": 135, "oasst2_en": 55}},
                "metrics": {"score": 0.79, "eval_loss": 0.40, "behavior_score": 0.90, "disqualified": False},
            }),
            encoding="utf-8",
        )
        return 0, False

    monkeypatch.setattr(entrypoint, "_run_cancellable_trial_subprocess", _run_sub)
    snap = tmp_path / "snap_9c"
    snap.mkdir()
    rc = entrypoint.run_vertex_ar_trial(
        entrypoint.parse_args([
            "--mode", "ar-trial",
            "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--round-id", "vx_round2",
            "--attempt-num", "2",
            "--fixed-steps", "100",
            "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/00_vx_r2_00_base_v2.yaml",
            "--recipe-sha256", y_sha,
            "--recipe-generation", "1",
            "--base-model", str(snap),
            "--work-dir", str(tmp_path / "w_9c"),
            "--skip-code-manifest",
        ])
    )
    assert rc == 0 and subproc_ran["hit"] is True


def test_10_finding2_foreign_tool_calls_strictly_validated_against_schema() -> None:
    from capri_ft import open_pools_r2 as op

    assert hasattr(op, "validate_tool_call_against_schema")
    schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "unit": {"type": "string", "enum": ["c", "f"]},
        },
        "required": ["city", "days"],
    }
    assert op.validate_tool_call_against_schema({"city": "Kyiv", "days": 3, "unit": "c"}, schema) is True
    # Missing required
    assert op.validate_tool_call_against_schema({"city": "Kyiv"}, schema) is False
    # Wrong type (float/str/bool for integer)
    assert op.validate_tool_call_against_schema({"city": "Kyiv", "days": 3.5}, schema) is False
    assert op.validate_tool_call_against_schema({"city": "Kyiv", "days": "3"}, schema) is False
    assert op.validate_tool_call_against_schema({"city": "Kyiv", "days": True}, schema) is False
    # Unexpected extra key
    assert op.validate_tool_call_against_schema({"city": "Kyiv", "days": 3, "rogue": 1}, schema) is False

    # Every row in materialized pools MUST pass schema validation with 0 violations and exact counts 102/102!
    for pool_name in ("nemotron_tc", "when2call"):
        p = REPO_ROOT / "data" / "open_pools" / f"{pool_name}.jsonl"
        if not p.is_file():
            pytest.skip(f"Missing local pool {p}")
        lines = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 102
        for rec in lines:
            tmap = {t["function"]["name"]: t["function"]["parameters"] for t in rec["tools"]}
            for m in rec["messages"]:
                for tc in m.get("tool_calls") or []:
                    fn = tc["function"]["name"]
                    assert op.validate_tool_call_against_schema(tc["function"]["arguments"], tmap[fn]), (
                        f"{pool_name} {rec['id']} {fn} failed schema validation"
                    )


def test_11_finding3_prior_round_terminal_does_not_cancel_healthy_restarted_launcher(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from vertex import launcher

    reg = launcher.SubmissionRegistry(local_path=tmp_path / "reg_11.jsonl")
    # Prior launcher instance inst-old-1 finished/exited and wrote ROUND_TERMINAL for vx_round2
    reg.record_round_terminal(
        round_id="vx_round2",
        status="ABORTED",
        mode="ar-round",
        launcher_exited=True,
        launcher_instance_id="inst-old-1",
    )
    # Healthy restarted launcher inst-new-2 starts a job for the SAME round vx_round2 with a LIVE heartbeat
    rn_new = "projects/249916677093/locations/us-central1/customJobs/9102"
    rn_old = "projects/249916677093/locations/us-central1/customJobs/9101"
    for rn, req_id, inst, hb_uri in [
        (rn_new, "req-new-2", "inst-new-2", "gs://capri-vertex-0673870453/capri-gemma4-e4b/vertex_registry/heartbeats/new.json"),
        (rn_old, "req-old-1", "inst-old-1", "gs://capri-vertex-0673870453/capri-gemma4-e4b/vertex_registry/heartbeats/old.json"),
    ]:
        reg.record_intent(
            request_id=req_id, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=f"capri-ar-vx_round2-{req_id}-a1", labels={"project": "capri", "capri_request_id": req_id},
            mode="ar-trial", reserved_usd=2.0, max_runtime_sec=5700, round_id="vx_round2",
            launcher_instance_id=inst, heartbeat_gcs_uri=hb_uri, heartbeat_ttl_sec=120.0,
        )
        reg.record_submission(
            resource_name=rn, request_id=req_id, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=f"capri-ar-vx_round2-{req_id}-a1", labels={"project": "capri", "capri_request_id": req_id},
            mode="ar-trial", reserved_usd=2.0, max_runtime_sec=5700, round_id="vx_round2",
            launcher_instance_id=inst, heartbeat_gcs_uri=hb_uri, heartbeat_ttl_sec=120.0,
        )

    now_ref = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc).timestamp()
    cancelled: list[str] = []
    out = launcher.run_watchdog(
        project=launcher.DEFAULT_GCP_PROJECT,
        registry=reg,
        once=True,
        describe_fn=lambda h: {
            "name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
            "state": "JOB_STATE_RUNNING", "createTime": "2026-12-07T11:55:00Z", "startTime": "2026-12-07T11:56:00Z",
        },
        cancel_fn=lambda h: cancelled.append(h.resource_name),
        read_heartbeat_fn=lambda uri: (
            {"status": "ALIVE", "launcher_instance_id": "inst-new-2", "timestamp_utc": "2026-12-07T11:59:45Z", "heartbeat_ttl_sec": 120.0}
            if uri.endswith("new.json")
            else {"status": "EXITED", "launcher_instance_id": "inst-old-1", "timestamp_utc": "2026-12-07T11:58:00Z", "heartbeat_ttl_sec": 120.0}
        ),
        now_utc_fn=lambda: now_ref,
    )
    assert rn_new not in cancelled, f"Healthy restarted launcher job was falsely cancelled: {out}"
    assert rn_old in cancelled


def test_12_finding4_trial_records_actual_consumed_counts_by_source(tmp_path: Path) -> None:
    from ar import run_trial
    from ar.recipe_schema import load_and_validate_recipe

    v2_train = REPO_ROOT / "work" / "stage_B_v2" / "final" / "train.jsonl"
    v1_val = REPO_ROOT / "work" / "stage_B_v2" / "final" / "val.jsonl"
    pools_dir = REPO_ROOT / "data" / "open_pools"
    if not (v2_train.is_file() and v1_val.is_file() and (pools_dir / "nemotron_tc.jsonl").is_file()):
        pytest.skip("Local stage_B_v2 or open_pools not present")

    rec_combo = load_and_validate_recipe(REPO_ROOT / "ar" / "rounds" / "vx_round2" / "07_vx_r2_07_combo_all_pools.yaml")
    res = run_trial.run_dry_run_trial(
        recipe=rec_combo,
        train_jsonl=v2_train,
        val_jsonl=v1_val,
        out_dir=tmp_path / "out_12",
        private_out_dir=tmp_path / "priv_12",
        splits_manifest=REPO_ROOT / "ar" / "splits_manifest_v2.json",
        code_manifest_path=REPO_ROOT / "ar" / "code_manifest.json",
        fixed_steps=3,
        trial_deadline_sec=300.0,
        skip_code_manifest=True,
        open_pools_dir=pools_dir,
    )
    tr = res["training"]
    assert "loaded_by_source" in tr and "consumed_by_source" in tr and "consumed_examples_total" in tr
    assert tr["loaded_by_source"]["capri"] == 1715
    assert tr["loaded_by_source"]["aya_uk"] == 162
    assert tr["loaded_by_source"]["oasst2_en"] == 68
    assert tr["loaded_by_source"]["nemotron_tc"] == 102
    assert tr["loaded_by_source"]["when2call"] == 102
    assert tr["loaded_by_source"]["nl2sh_alfa"] == 150
    assert tr["loaded_by_source"]["human_replay_v2"] == 43
    assert tr["consumed_examples_total"] == sum(tr["consumed_by_source"].values())
    assert tr["consumed_examples_total"] > 0


def test_13_finding5_manifest_documents_round_policy_apigen_and_human_replay() -> None:
    mf = json.loads((REPO_ROOT / "manifests" / "open_pools_r2_manifest.json").read_text(encoding="utf-8"))
    policy = mf.get("provenance_policy")
    assert isinstance(policy, dict)
    assert policy.get("rule_id") == "no_closed_restrictive_tos_models"
    assert "OpenAI" in str(policy.get("disallowed_providers"))
    assert "Anthropic" in str(policy.get("disallowed_providers"))
    assert "Google" in str(policy.get("disallowed_providers"))

    w2c_prov = str(mf["pools"]["when2call"]["provenance"])
    assert "APIGen" in w2c_prov and "DeepSeek-V2-Chat" in w2c_prov and "Mixtral-8x22B" in w2c_prov
    assert "helpsteer2" not in mf["pools"]
    assert "nvidia/HelpSteer2" in mf["rejected_datasets"]
    hr_prov = str(mf["pools"]["human_replay_v2"]["provenance"])
    assert "CohereLabs/aya_dataset" in hr_prov and "OpenAssistant/oasst2" in hr_prov


def test_14_finding1b_mocked_retry_appends_fresh_ledger_publishes_status_and_rejects_float_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex VXR2b Finding 1:
    1) Completion validation & ledger matching MUST require exact int steps (reject 100.5, 100.0, '100', True).
    2) Real append_ledger_entry_cas MUST enforce the same input binding on retry: after rejecting a stale row
       and retraining, the worker MUST append the fresh row to the ledger AND publish fresh trial_status.json.
    3) A subsequent retry with matching inputs MUST reconcile to the fresh row (ignoring the stale row 1).
    """
    import hashlib
    import subprocess
    from ar.recipe_schema import load_and_validate_recipe
    from train import stage_c_driver
    from vertex import entrypoint, launcher

    val_sha, dev_sha = launcher._load_locked_eval_hashes()
    y_path = REPO_ROOT / "ar" / "rounds" / "vx_round2" / "00_vx_r2_00_base_v2.yaml"
    y_bytes = y_path.read_bytes()
    y_sha = hashlib.sha256(y_bytes).hexdigest()
    y_rec = load_and_validate_recipe(y_path)
    full_digest = "sha256:" + "e" * 64

    base_status = {
        "status": "OK",
        "round_id": "vx_round2",
        "recipe_id": "vx_r2_00_base_v2",
        "recipe_file_sha256": y_sha,
        "recipe_hash": y_rec.recipe_hash,
        "image_digest": full_digest,
        "fixed_steps": 100,
        "steps": 100,
        "scheduler_horizon_matched": True,
        "val_sha256": val_sha,
        "dev_subset_sha256": dev_sha,
        "score_formula_version": "v3",
        "score": 0.81,
        "eval_loss": 0.39,
        "behavior_score": 0.91,
    }
    ok_exact, reason_exact = launcher._validate_completed_trial_status(
        base_status,
        expected_round_id="vx_round2",
        expected_recipe_id="vx_r2_00_base_v2",
        expected_recipe_sha256=y_sha,
        expected_image_digest=full_digest,
        expected_fixed_steps=100,
        expected_val_sha256=val_sha,
        expected_dev_sha256=dev_sha,
    )
    assert ok_exact is True, reason_exact

    # Non-integer steps/fixed_steps MUST be rejected (100.5, 100.0, "100", True)
    for bad_val in (100.5, 100.0, "100", True):
        ok_s, _ = launcher._validate_completed_trial_status(
            {**base_status, "steps": bad_val},
            expected_round_id="vx_round2",
            expected_recipe_id="vx_r2_00_base_v2",
            expected_recipe_sha256=y_sha,
            expected_image_digest=full_digest,
            expected_fixed_steps=100,
            expected_val_sha256=val_sha,
            expected_dev_sha256=dev_sha,
        )
        assert ok_s is False, f"Must reject steps={bad_val!r}"
        ok_fs, _ = launcher._validate_completed_trial_status(
            {**base_status, "fixed_steps": bad_val},
            expected_round_id="vx_round2",
            expected_recipe_id="vx_r2_00_base_v2",
            expected_recipe_sha256=y_sha,
            expected_image_digest=full_digest,
            expected_fixed_steps=100,
            expected_val_sha256=val_sha,
            expected_dev_sha256=dev_sha,
        )
        assert ok_fs is False, f"Must reject fixed_steps={bad_val!r}"
        assert entrypoint._ledger_row_matches_current_inputs(
            {**base_status, "steps": bad_val},
            expected_recipe_file_sha256=y_sha,
            expected_recipe_hash=y_rec.recipe_hash,
            expected_image_digest=full_digest,
            expected_fixed_steps=100,
            expected_val_sha256=val_sha,
            expected_dev_sha256=dev_sha,
        ) is False

    # Full mocked retry through REAL append_ledger_entry_cas (NO mocking append_ledger_entry_cas!)
    remote_ledger: list[dict[str, Any]] = [{
        **base_status,
        "trial_key": "vx_round2:vx_r2_00_base_v2:a1",
        "attempt_id": "stale_attempt_1",
        "trial_index": 1,
        "gpu_type": "A100",
        "recipe_file_sha256": "b" * 64,  # STALE recipe sha!
        "score": 0.55,
    }]
    ledger_gen = {"v": 1}
    published_statuses: list[dict[str, Any]] = []
    subproc_calls = {"n": 0}

    def _fake_gcloud_cp(src: str, dst: str, if_generation_match: str | None = None, **k: Any) -> int:
        if str(dst).endswith("vertex_ledger.jsonl"):
            assert if_generation_match == str(ledger_gen["v"])
            remote_ledger[:] = [json.loads(ln) for ln in Path(src).read_text(encoding="utf-8").splitlines() if ln.strip()]
            ledger_gen["v"] += 1
            return 0
        if not str(dst).startswith("gs://"):
            if str(dst).endswith(".yaml"):
                Path(dst).write_bytes(y_bytes)
            else:
                Path(dst).write_text("{}\n", encoding="utf-8")
        return 0

    def _fake_subproc(cmd: Any, **k: Any) -> tuple[int, bool]:
        subproc_calls["n"] += 1
        out_d = Path(cmd[cmd.index("--out-dir") + 1])
        out_d.mkdir(parents=True, exist_ok=True)
        (out_d / "trial_result.json").write_text(
            json.dumps({
                "status": "OK",
                "formula_version": "v3",
                "splits_verified": {"source_val_sha256": val_sha, "dev_subset_sha256": dev_sha},
                "training": {
                    "steps": 100,
                    "fixed_steps": 100,
                    "scheduler_horizon_matched": True,
                    "loaded_by_source": {"capri": 1715, "aya_uk": 162, "oasst2_en": 68},
                    "consumed_examples_total": 1600,
                    "consumed_by_source": {"capri": 1410, "aya_uk": 135, "oasst2_en": 55},
                    "consumed_shares_by_source": {"capri": 0.88125, "aya_uk": 0.084375, "oasst2_en": 0.034375},
                },
                "metrics": {"score": 0.81, "eval_loss": 0.39, "behavior_score": 0.91, "disqualified": False},
            }),
            encoding="utf-8",
        )
        return 0, False

    monkeypatch.setenv("CAPRI_IMAGE_DIGEST", full_digest)
    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", lambda **k: {"gpu_name": "NVIDIA A100"})
    monkeypatch.setattr(stage_c_driver, "verify_stage_b_dataset_hashes", lambda *a, **k: {})
    monkeypatch.setattr(entrypoint, "verify_full_pinned_snapshot_local", lambda *a, **k: None)
    monkeypatch.setattr(entrypoint, "_run_gcloud", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "not found"))
    monkeypatch.setattr(entrypoint, "get_gcs_object_generation", lambda *a, **k: str(ledger_gen["v"]))
    monkeypatch.setattr(entrypoint, "load_existing_ledger", lambda *a, **k: [dict(r) for r in remote_ledger])
    monkeypatch.setattr(entrypoint, "_gcloud_cp", _fake_gcloud_cp)
    monkeypatch.setattr(entrypoint, "_upload_immutable_artifact", lambda *a, **k: {"sha256": "0" * 64})
    monkeypatch.setattr(entrypoint, "_publish_json_gcs", lambda payload, uri, **k: published_statuses.append(dict(payload)))
    monkeypatch.setattr(entrypoint, "_run_cancellable_trial_subprocess", _fake_subproc)

    snap = tmp_path / "snap_14"
    snap.mkdir()
    rc2 = entrypoint.run_vertex_ar_trial(
        entrypoint.parse_args([
            "--mode", "ar-trial",
            "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--round-id", "vx_round2",
            "--attempt-num", "2",
            "--fixed-steps", "100",
            "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/00_vx_r2_00_base_v2.yaml",
            "--recipe-sha256", y_sha,
            "--recipe-generation", "1",
            "--base-model", str(snap),
            "--work-dir", str(tmp_path / "w_14_a2"),
            "--skip-code-manifest",
        ])
    )
    assert rc2 == 0
    assert subproc_calls["n"] == 1
    assert len(remote_ledger) == 2, f"Fresh retry row MUST be appended, got ledger={remote_ledger}"
    assert remote_ledger[-1]["recipe_file_sha256"] == y_sha
    assert remote_ledger[-1]["image_digest"] == full_digest
    assert remote_ledger[-1]["score"] == pytest.approx(0.81)
    assert remote_ledger[-1]["trial_index"] == 2
    assert len(published_statuses) == 1, "Fresh trial_status.json MUST be published after retraining!"
    assert published_statuses[0]["score"] == pytest.approx(0.81)
    assert published_statuses[0]["recipe_file_sha256"] == y_sha
    assert published_statuses[0]["attempt_id"] == remote_ledger[-1]["attempt_id"]

    # Attempt 3 with the SAME current inputs MUST skip stale row 1 and reconcile cleanly to fresh row 2!
    rc3 = entrypoint.run_vertex_ar_trial(
        entrypoint.parse_args([
            "--mode", "ar-trial",
            "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--round-id", "vx_round2",
            "--attempt-num", "3",
            "--fixed-steps", "100",
            "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/00_vx_r2_00_base_v2.yaml",
            "--recipe-sha256", y_sha,
            "--recipe-generation", "1",
            "--base-model", str(snap),
            "--work-dir", str(tmp_path / "w_14_a3"),
            "--skip-code-manifest",
        ])
    )
    assert rc3 == 0
    assert subproc_calls["n"] == 1, "Attempt 3 MUST reconcile to fresh row 2 without re-running subprocess"
    assert len(remote_ledger) == 2
    assert len(published_statuses) == 2
    assert published_statuses[-1]["reconciled"] is True
    assert published_statuses[-1]["trial_index"] == 2
    assert published_statuses[-1]["score"] == pytest.approx(0.81)


def test_15_finding5b_helpsteer2_removed_replaced_by_human_aya_oasst2_replay() -> None:
    """Codex VXR2b Finding 5:
    HelpSteer2 MUST be removed from vx_round2 (Nemotron-3 22B lacks open weights) and replaced by
    100% human Apache-2.0 replay from pinned CohereLabs/aya_dataset (uk) + OpenAssistant/oasst2 (en, rank=0),
    disjoint from stage_B_v2's 230 replay rows, val.jsonl, and open_smoke.jsonl, preserving v2 uk/en ratio.
    """
    from ar.recipe_schema import ALLOWED_EXTRA_POOLS, load_and_validate_recipe
    from capri_ft import open_pools_r2 as op
    from capri_ft.open_datasets import user_turn_hash
    from capri_ft.open_replay_v2 import AYA_DATASET_REVISION, OASST2_DATASET_REVISION

    assert "helpsteer2" not in op.APPROVED_OPEN_POOL_SPECS
    assert "helpsteer2" not in ALLOWED_EXTRA_POOLS
    assert "nvidia/HelpSteer2" in op.REJECTED_OPEN_DATASETS
    assert "Nemotron-3 22B" in op.REJECTED_OPEN_DATASETS["nvidia/HelpSteer2"]["reason"]

    assert "human_replay_v2" in op.APPROVED_OPEN_POOL_SPECS
    assert "human_replay_v2" in ALLOWED_EXTRA_POOLS

    mf = json.loads((REPO_ROOT / "manifests" / "open_pools_r2_manifest.json").read_text(encoding="utf-8"))
    assert "helpsteer2" not in mf["pools"]
    assert "nvidia/HelpSteer2" in mf["rejected_datasets"]
    hr = mf["pools"]["human_replay_v2"]
    assert hr["license"] == "Apache-2.0"
    assert hr["foreign_tools"] is False
    assert hr["leakage_hits_in_final"] == 0
    assert AYA_DATASET_REVISION in str(hr["revision"]) and OASST2_DATASET_REVISION in str(hr["revision"])
    assert hr["kept"] == 43
    assert hr["target"] == 43
    assert hr["stats"]["aya_uk_kept"] == 30
    assert hr["stats"]["oasst2_en_kept"] == 13

    pool_path = REPO_ROOT / "data" / "open_pools" / "human_replay_v2.jsonl"
    assert not (REPO_ROOT / "data" / "open_pools" / "helpsteer2.jsonl").exists()
    if pool_path.is_file():
        rows = [json.loads(ln) for ln in pool_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 43
        assert sum(1 for r in rows if r["language"] == "uk") == 30
        assert sum(1 for r in rows if r["language"] == "en") == 13
        excl_hashes: set[str] = set()
        for ep in (
            REPO_ROOT / "work" / "stage_B_v2" / "open_replay_v2.jsonl",
            REPO_ROOT / "work" / "stage_B_v2" / "final" / "val.jsonl",
            REPO_ROOT / "data" / "open_smoke.jsonl",
        ):
            if ep.is_file():
                for ln in ep.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        excl_hashes.add(user_turn_hash(json.loads(ln)["messages"]))
        for r in rows:
            assert r["pool"] == "human_replay_v2"
            assert r["tools"] == []
            assert "license=Apache-2.0" in r["source"]
            assert user_turn_hash(r["messages"]) not in excl_hashes

    # Recipes 06-08 MUST NOT reference helpsteer2 and MUST use human_replay_v2: 43
    r2_dir = REPO_ROOT / "ar" / "rounds" / "vx_round2"
    yamls = sorted(r2_dir.glob("*.yaml"))
    assert len(yamls) == 9
    for p in yamls:
        txt = p.read_text(encoding="utf-8")
        assert "helpsteer2" not in txt.lower(), f"{p.name} still references helpsteer2"
    r06 = load_and_validate_recipe(yamls[6])
    r07 = load_and_validate_recipe(yamls[7])
    r08 = load_and_validate_recipe(yamls[8])
    assert r06.data.extra_pools == {"human_replay_v2": 43}
    assert "13.73%" in r06.description
    assert r07.data.extra_pools == {"nemotron_tc": 102, "when2call": 102, "nl2sh_alfa": 150, "human_replay_v2": 43}
    assert r08.data.extra_pools == r07.data.extra_pools
    assert r08.replica_of == r07.recipe_id


