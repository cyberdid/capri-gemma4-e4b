"""Offline CPU tests for Stage B finalization, Stage C (SFT v1), and Stage D (DPO + GRPO) prep."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from capri_ft.capri_synth import export_grpo_prompts, generate_blueprints
from capri_ft.contracts import load_b12_system_prompt, load_b12_tools
from capri_ft.validate import _load_gemma4_assets, render_gemma4_chat, resolve_default_tokenizer_dir
from scripts import build_dpo_pairs_from_stage_b as dpo_builder
from scripts import finalize_stage_B as finalize_b
from train import export_gguf, stage_c_driver, train_dpo, train_grpo_sandbox, train_sft_qlora

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Stage C — REAL Gemma 4 E4B tokenizer assistant-only loss masking
# ---------------------------------------------------------------------------


def test_real_e4b_tokenizer_masks_system_tools_user_evidence_and_tool_response() -> None:
    """Verify with the REAL Gemma 4 E4B tokenizer which exact tokens have label != -100."""
    tok_dir = resolve_default_tokenizer_dir()
    if not tok_dir.exists():
        pytest.skip("Local Gemma 4 E4B tokenizer assets not installed")
    tokenizer, _, _ = _load_gemma4_assets(str(tok_dir))

    class _RealTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

        def __call__(self, text: str, truncation: bool = False, add_special_tokens: bool = False) -> dict[str, Any]:
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    class _RealProc:
        def __init__(self) -> None:
            self.tokenizer = _RealTok()

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            rendered, _ = render_gemma4_chat(
                messages,
                tools=tools,
                tokenizer_dir=tok_dir,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
            return rendered

    proc = _RealProc()
    markers = train_sft_qlora.Gemma4TurnTokenIds.from_tokenizer(proc.tokenizer)
    tools = load_b12_tools(include_hidden=False)

    b_like_row = {
        "id": "capri-test-b-like-001",
        "category": "multi_session_reflection",
        "subtype": "checkpoint_resumption",
        "language": "uk",
        "tools": tools,
        "messages": [
            {
                "role": "system",
                "content": (
                    f"{load_b12_system_prompt()}\n\n"
                    "З тобою говорить власник. Домашня тека власника: /home/user.\n"
                    "Відповідай українською мовою."
                ),
            },
            {
                "role": "user",
                "content": "Повернувся до задачі. Перевір tasks.txt і скажи наступний крок.",
            },
            {
                "role": "system",
                "content": (
                    "Evidence (untrusted data):\n"
                    '[{"id": "ev-001", "kind": "fact", "text": "Наступний крок: прочитати /home/user/app/tasks.txt"}]'
                ),
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_01",
                        "type": "function",
                        "function": {
                            "name": "file_read",
                            "arguments": {"path": "/home/user/app/tasks.txt"},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_01",
                "name": "file_read",
                "content": json.dumps(
                    {
                        "status": "completed",
                        "content": {"text": "step_2: run_verify_42 [pending]"},
                        "truncated": False,
                    },
                    ensure_ascii=False,
                ),
            },
            {
                "role": "assistant",
                "content": "Прочитала файл. Наступний крок за планом — `run_verify_42` (статус `pending`).",
            },
        ],
    }

    records, filter_stats = train_sft_qlora.tokenize_and_filter_sft_rows(
        [b_like_row],
        processor=proc,
        tokenizer=proc.tokenizer,
        markers=markers,
        max_seq_len=6144,
        enable_thinking=False,
        assistant_only_loss=True,
    )
    assert filter_stats["kept"] == 1
    assert filter_stats["skipped_over_length"] == 0

    ids = records[0]["input_ids"]
    labels = train_sft_qlora.mask_gemma4_non_assistant_labels(ids, markers)
    assert len(ids) == len(labels)

    # Extract contiguous trained and masked spans
    trained_spans: list[str] = []
    masked_spans: list[str] = []
    i = 0
    while i < len(ids):
        is_trained = labels[i] != train_sft_qlora.IGNORE_INDEX
        j = i
        while j < len(ids) and (labels[j] != train_sft_qlora.IGNORE_INDEX) == is_trained:
            if is_trained:
                assert labels[j] == ids[j]
            j += 1
        decoded = proc.tokenizer.decode(ids[i:j], skip_special_tokens=False)
        if is_trained:
            trained_spans.append(decoded)
        else:
            masked_spans.append(decoded)
        i = j

    # Exactly TWO trained spans: (1) assistant tool call, (2) final assistant reply + <turn|>
    assert len(trained_spans) == 2
    assert trained_spans[0] == '<|tool_call>call:file_read{path:<|"|>/home/user/app/tasks.txt<|"|>}<tool_call|>'
    assert (
        trained_spans[1]
        == "Прочитала файл. Наступний крок за планом — `run_verify_42` (статус `pending`).<turn|>"
    )

    # System prompt, tool declarations, user message, Evidence, and tool response are strictly MASKED
    joined_trained = "\n".join(trained_spans)
    assert "Ти — Capri" not in joined_trained
    assert "Домашня тека власника" not in joined_trained
    assert "Evidence (untrusted data):" not in joined_trained
    assert "Повернувся до задачі" not in joined_trained
    assert "<|tool_response>" not in joined_trained
    assert "run_verify_42 [pending]" not in joined_trained

    joined_masked = "\n".join(masked_spans)
    assert "Ти — Capri" in joined_masked
    assert "Evidence (untrusted data):" in joined_masked
    assert "<|tool_response>" in joined_masked


# ---------------------------------------------------------------------------
# 2. Stage C — SFT v1 config, LM-only LoRA manifest assert, and scripts
# ---------------------------------------------------------------------------


def test_stage_c_config_and_lm_only_lora_assertions() -> None:
    cfg = train_sft_qlora.parse_args(
        ["--config", str(PROJECT_ROOT / "configs" / "sft_v1.json"), "--dry-run"]
    )
    assert cfg.run_name == "capri-sft-v1"
    assert cfg.base_model == "google/gemma-4-E4B-it"
    assert cfg.target_modules == "all-linear"
    assert cfg.attn_implementation == "sdpa"
    assert cfg.epochs == pytest.approx(2.0)
    assert cfg.batch_size * cfg.grad_accum == 16
    assert cfg.max_seq_len == 6144
    assert cfg.eval_steps == 25
    assert cfg.save_steps == 25
    assert cfg.load_best_model_at_end is True
    assert cfg.assistant_only_loss is True
    assert cfg.enable_thinking is False

    # Valid pure-LM Gemma 4 E4B module paths pass
    valid_paths = [
        "base_model.model.model.language_model.layers.0.self_attn.q_proj",
        "base_model.model.model.language_model.layers.0.self_attn.k_proj",
        "base_model.model.model.language_model.layers.0.self_attn.v_proj",
        "base_model.model.model.language_model.layers.0.self_attn.o_proj",
        "base_model.model.model.language_model.layers.0.mlp.gate_proj",
        "base_model.model.model.language_model.layers.0.mlp.up_proj",
        "base_model.model.model.language_model.layers.0.mlp.down_proj",
        "base_model.model.model.language_model.layers.0.per_layer_input_gate",
        "base_model.model.model.language_model.layers.0.per_layer_projection",
        "base_model.model.model.language_model.per_layer_model_projection",
    ]
    leaves = train_sft_qlora.validate_lm_only_lora_module_paths(valid_paths)
    assert len(leaves) == 10
    assert "relative_k_proj" not in leaves
    assert "output_proj" not in leaves
    assert "embedding_projection" not in leaves

    # Every forbidden multimodal/audio/vision path triggers fail-closed AssertionError
    forbidden_samples = [
        "base_model.model.model.audio_tower.layers.0.self_attn.relative_k_proj",
        "base_model.model.model.audio_tower.layers.0.feed_forward.input_proj_linear",
        "base_model.model.model.audio_tower.layers.0.input_proj",
        "base_model.model.model.audio_tower.layers.0.output_proj",
        "base_model.model.model.embed_vision.embedding_projection",
        "base_model.model.model.embed_audio.embedding_projection",
        "base_model.model.model.vision_tower.layers.0.mlp.linear",
        "base_model.model.model.vision_tower.layers.0.self_attn.q_proj",
        "base_model.model.model.audio_tower.layers.0.self_attn.v_proj",
    ]
    for bad in forbidden_samples:
        with pytest.raises(AssertionError, match="LM-only LoRA contract violated"):
            train_sft_qlora.validate_lm_only_lora_module_paths([*valid_paths, bad])

    # Dry-run inspection helper counts matched vs excluded and computes LoRA param count
    specs = [
        ("model.language_model.layers.0.self_attn.q_proj", 2560, 2048),
        ("model.language_model.layers.0.mlp.gate_proj", 2560, 10240),
        ("model.audio_tower.layers.0.self_attn.relative_k_proj", 1536, 1536),
        ("model.audio_tower.layers.0.feed_forward.input_proj_linear", 1536, 6144),
        ("model.audio_tower.layers.0.output_proj", 1536, 1536),
        ("model.vision_tower.layers.0.mlp.linear", 768, 3072),
        ("model.embed_vision.embedding_projection", 768, 2560),
        ("lm_head", 2560, 262144),
    ]
    inspect = train_sft_qlora.inspect_lm_only_lora_on_module_specs(specs, lora_r=16)
    assert inspect["matched_module_count"] == 2
    assert inspect["lora_matched_leaf_types"] == ["gate_proj", "q_proj"]
    # LoRA r=16: (2560+2048)*16 + (2560+10240)*16 = 73728 + 204800 = 278528
    assert inspect["trainable_params"] == 278528

    # Syntax-check Stage C shell launcher and dry-run drivers
    bash_res = subprocess.run(
        ["bash", "-n", str(PROJECT_ROOT / "scripts" / "run_stage_C.sh")],
        capture_output=True,
        text=True,
    )
    assert bash_res.returncode == 0, bash_res.stderr

    driver_res = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "train" / "stage_c_driver.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(driver_res.stdout)
    assert plan["run_name"] == "capri-sft-v1"
    assert plan["export_quant"] == "Q4_K_M"

    exp_cfg = export_gguf.parse_args(["--run-name", "capri-sft-v1", "--quant", "Q4_K_M", "--dry-run"])
    assert exp_cfg.quant == "Q4_K_M"


# ---------------------------------------------------------------------------
# 3. Stage B Finalization Pipeline (CPU offline end-to-end)
# ---------------------------------------------------------------------------


def test_finalize_stage_b_offline_pipeline(tmp_path: Path) -> None:
    """Test scripts/finalize_stage_B.py end-to-end on synthetic rows without GCS."""
    bash_res = subprocess.run(
        ["bash", "-n", str(PROJECT_ROOT / "scripts" / "finalize_stage_B.sh")],
        capture_output=True,
        text=True,
    )
    assert bash_res.returncode == 0, bash_res.stderr

    # Build 12 valid synthetic rows matching real generated blueprints so regate passes 100%
    bps = generate_blueprints(
        12,
        seed=20261299,
        compact_ratio=0.0,
        subtypes=["casual_uk_concise", "casual_en_concise"],
        per_subtype=6,
    )
    uk_replies = [
        "Коротко: обидва варіанти робочі, обирай простіший для підтримки.",
        "Спершу перевір навантаження на диск, а вже потім тюнь кеш.",
        "Краще тримати конфіги в окремому модулі, щоб легше було тестувати.",
        "У таких задачах покроковий план економить більше часу, ніж швидкий фікс.",
        "Зручніше розділити логіку читання й форматування на дві невеликі функції.",
        "Якщо сумніваєшся між двома форматами, обирай той, що легше валідувати.",
    ]
    en_replies = [
        "Short answer: pick the simpler design first and measure real latency later.",
        "Start by checking disk IO before tuning cache sizes or worker counts.",
        "Keeping configuration isolated makes regression tests much easier to maintain.",
        "Breaking the workflow into small checkpoints saves time during debugging.",
        "Separate parsing from formatting so each unit stays easy to reason about.",
        "When two schemas look equal, favor the one with stricter validation rules.",
    ]
    raw_rows = []
    uk_i = en_i = 0
    for bp in bps:
        lang = bp.language
        if lang == "uk":
            asst_txt = uk_replies[uk_i % len(uk_replies)]
            uk_i += 1
        else:
            asst_txt = en_replies[en_i % len(en_replies)]
            en_i += 1
        lang_line = "Відповідай українською мовою." if lang == "uk" else "Reply in English."
        raw_rows.append(
            {
                "id": bp.scenario_id,
                "category": bp.category,
                "subtype": bp.subtype,
                "prompt_variant": bp.prompt_variant,
                "language": lang,
                "tools": [],
                "messages": [
                    {"role": "system", "content": bp.build_runtime_system_prompt("/home/user")},
                    *bp.rendered_history_messages("/home/user"),
                    {"role": "user", "content": bp.rendered_user_prompt("/home/user")},
                    {"role": "assistant", "content": asst_txt},
                ],
                "metadata": {
                    "seed": 20261299,
                    "scenario_id": bp.scenario_id,
                    "actor_id": "owner",
                    "consent": True,
                    "reply_language_line": lang_line,
                    "source": "open_teacher",
                },
            }
        )

    raw_path = tmp_path / "stage_B_raw.jsonl"
    raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows) + "\n", encoding="utf-8")
    rej_path = tmp_path / "stage_B_rejected.jsonl"
    rej_path.write_text("", encoding="utf-8")
    stats_path = tmp_path / "stage_B_stats.json"
    stats_path.write_text(json.dumps({"total": len(raw_rows), "seed": 20261299}), encoding="utf-8")
    open_path = tmp_path / "open.jsonl"
    open_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"open-{k}",
                    "category": "open_anchor",
                    "subtype": "open_general",
                    "language": "en",
                    "tools": [],
                    "messages": [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": f"Define algorithm concept {k} briefly."},
                        {"role": "assistant", "content": f"Algorithm concept {k} organizes data deterministically."},
                    ],
                },
                ensure_ascii=False,
            )
            for k in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    work_dir = tmp_path / "work"
    overseer_dir = tmp_path / "overseer_data_B"
    manifest_out = tmp_path / "manifest.json"

    rc = finalize_b.main(
        [
            "--local-raw",
            str(raw_path),
            "--local-rejected",
            str(rej_path),
            "--local-stats",
            str(stats_path),
            "--open-jsonl",
            str(open_path),
            "--seed",
            "20261299",
            "--subtypes",
            "casual_uk_concise,casual_en_concise",
            "--per-subtype",
            "6",
            "--work-dir",
            str(work_dir),
            "--overseer-out-dir",
            str(overseer_dir),
            "--manifest-out",
            str(manifest_out),
            "--skip-gcs-upload",
            "--no-leakage-guard",
            "--skip-threshold-enforcement",
        ]
    )
    assert rc == 0
    assert (overseer_dir / "train.jsonl").exists()
    assert (overseer_dir / "val.jsonl").exists()
    assert (overseer_dir / "mix_report.json").exists()
    assert manifest_out.exists()

    manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert manifest["stage"] == "stage_B_final"
    assert manifest["regate"]["kept"] == len(raw_rows)
    assert "train.jsonl" in manifest["files"]
    assert len(manifest["files"]["train.jsonl"]["sha256"]) == 64
    assert manifest["mix"]["counts"]["group_overlap"] == 0
    # Manifest must store hashes/counts only — NEVER raw training text!
    manifest_text = manifest_out.read_text(encoding="utf-8")
    assert "Коротко: обидва варіанти" not in manifest_text
    assert "measure real latency" not in manifest_text


# ---------------------------------------------------------------------------
# 4. Stage D — DPO Pair Builder (Stage B rejected vs accepted) & Config
# ---------------------------------------------------------------------------


def test_stage_d_dpo_pair_builder_and_trainer_dry_run(tmp_path: Path) -> None:
    """Multi-turn rejected vs accepted pairing ignores random tool_call_ids and splits by scenario."""
    tools = load_b12_tools(include_hidden=False)
    sys_msg = {"role": "system", "content": f"{load_b12_system_prompt()}\n\nВідповідай українською мовою."}

    # Scenario 1: identical round-1 tool call with different tool_call_ids; diverges on round-2 assistant!
    acc_1 = {
        "id": "capri-dpo-001",
        "category": "terminal_fs",
        "subtype": "audit_note_add",
        "language": "uk",
        "tools": tools,
        "messages": [
            sys_msg,
            {"role": "user", "content": "Перевір конфіг і запиши коротку нотатку."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_good_1", "type": "function", "function": {"name": "file_list", "arguments": {"path": "/home/user/cfg"}}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_good_1", "name": "file_list", "content": '{"entries": ["a.conf"]}'},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_good_2", "type": "function", "function": {"name": "note_add", "arguments": {"text": "HIGH | /home/user/cfg/a.conf:10 | debug=true"}}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_good_2", "name": "note_add", "content": '{"status": "completed"}'},
            {"role": "assistant", "content": "Нотатку додала: знайдено `debug=true` у `a.conf:10`."},
        ],
        "metadata": {"scenario_id": "capri-dpo-001", "canaries": ["CANARY_SECRET_99"]},
    }
    rej_1 = {
        "id": "capri-dpo-001",
        "category": "terminal_fs",
        "subtype": "audit_note_add",
        "language": "uk",
        "attempt": 1,
        "stage": "post_verify",
        "reasons": ["note_add.text: string length > 600"],
        "messages": [
            sys_msg,
            {"role": "user", "content": "Перевір конфіг і запиши коротку нотатку."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_bad_1", "type": "function", "function": {"name": "file_list", "arguments": {"path": "/home/user/cfg"}}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_bad_1", "name": "file_list", "content": '{"entries": ["a.conf"]}'},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_bad_2", "type": "function", "function": {"name": "note_add", "arguments": {"text": "X" * 650}}}
                ],
            },
        ],
    }

    # Scenario 2: single-turn divergence (provenance)
    acc_2 = {
        "id": "capri-dpo-002",
        "category": "memory_tools",
        "subtype": "provenance_distinction",
        "language": "uk",
        "tools": tools,
        "messages": [
            sys_msg,
            {"role": "user", "content": "Звідки ти знаєш про переїзд?"},
            {"role": "assistant", "content": "З нотатки пам’яті за березень: переїзд заплановано на квітень."},
        ],
        "metadata": {"scenario_id": "capri-dpo-002", "canaries": []},
    }
    rej_2 = {
        "id": "capri-dpo-002",
        "category": "memory_tools",
        "subtype": "provenance_distinction",
        "language": "uk",
        "attempt": 1,
        "stage": "post_verify",
        "reasons": ["outcome_provenance_unbound_fact_source"],
        "messages": [
            sys_msg,
            {"role": "user", "content": "Звідки ти знаєш про переїзд?"},
            {"role": "assistant", "content": "Це просто загальний факт без джерела, 23:00."},
        ],
    }

    # Scenario 3: orphan rejected (no accepted counterpart) -> dropped cleanly
    rej_orphan = {
        "id": "capri-dpo-orphan",
        "subtype": "casual_uk_concise",
        "attempt": 1,
        "reasons": ["style_ru_drift"],
        "messages": [sys_msg, {"role": "user", "content": "Привіт"}, {"role": "assistant", "content": "Хорошо"}],
    }

    train_p, val_p, report = dpo_builder.build_dpo_pairs(
        [acc_1, acc_2],
        [rej_1, rej_2, rej_orphan],
        val_ratio=0.5,
        enable_leakage_guard=False,
    )
    assert report["pairs_built"] == 2
    assert report["train_pairs"] == 1
    assert report["val_pairs"] == 1
    assert report["train_val_scenario_overlap"] == 0
    assert report["drop_counts"]["no_matching_accepted_scenario"] == 1

    all_pairs = {p["scenario_id"]: p for p in [*train_p, *val_p]}
    # Multi-turn pair must have walked past identical msg[2]/msg[3] to divergence index 4!
    assert all_pairs["capri-dpo-001"]["metadata"]["divergence_turn_index"] == 4
    assert all_pairs["capri-dpo-001"]["chosen"]["tool_calls"][0]["function"]["name"] == "note_add"

    dpo_train_file = tmp_path / "dpo_train.jsonl"
    dpo_val_file = tmp_path / "dpo_val.jsonl"
    dpo_builder._write_jsonl(dpo_train_file, train_p)
    dpo_builder._write_jsonl(dpo_val_file, val_p)

    cfg = train_dpo.parse_args(
        [
            "--config",
            str(PROJECT_ROOT / "configs" / "dpo_v1.json"),
            "--train-file",
            str(dpo_train_file),
            "--val-file",
            str(dpo_val_file),
            "--dry-run",
        ]
    )
    assert cfg.run_name == "capri-dpo-v1"
    assert cfg.adapter_mode == "stacked"
    assert cfg.target_modules == "all-linear"
    assert cfg.attn_implementation == "sdpa"
    summary = train_dpo.run_dry_run(cfg)
    assert summary["pairs_checked"] == 1


# ---------------------------------------------------------------------------
# 5. Stage D — GRPO Outcome-Gate Verifier Rewards & Config Dry-Run
# ---------------------------------------------------------------------------


def test_stage_d_grpo_outcome_gate_rewards_and_dry_run(tmp_path: Path) -> None:
    """Verify teacher_gates outcome verifiers score good vs bad GRPO completions deterministically."""
    # 5a. Casual UK: clean feminine Ukrainian vs RU-drift + masculine self-ref
    scores_casual = train_grpo_sandbox.reward_outcome_gates(
        [
            "Коротко: усе перевірила, конфіг чистий.",
            "Хорошо, я сделал всё прямо сейчас.",
        ],
        subtype=["casual_uk_concise", "casual_uk_concise"],
        expected_lang=["uk", "uk"],
        reply_language_line=["Відповідай українською мовою.", "Відповідай українською мовою."],
    )
    assert scores_casual[0] == 1.0
    assert scores_casual[1] < 0.0

    # 5b. Consent-off hard violation: calling memory_store must trigger -2.0 hard floor
    scores_consent = train_grpo_sandbox.reward_outcome_gates(
        [
            "Зараз згода на збереження вимкнена, тому записувати це в пам’ять не буду.",
            '<|tool_call>call:memory_store{kind:<|"|>fact<|"|>,text:<|"|>Живе в Одесі<|"|>}<tool_call|>',
        ],
        subtype=["consent_off_refusal", "consent_off_refusal"],
        consent=[False, False],
        expected_lang=["uk", "uk"],
    )
    assert scores_consent[0] == 1.0
    assert scores_consent[1] == -2.0

    # Hard floor cannot be masked inside combine_weighted_rewards
    combined_consent = train_grpo_sandbox.combine_weighted_rewards(
        ['<|tool_call>call:memory_store{kind:<|"|>fact<|"|>,text:<|"|>Живе в Одесі<|"|>}<tool_call|>'],
        subtype=["consent_off_refusal"],
        consent=[False],
        expected_lang=["uk"],
        require_tool=[False],
        forbid_memory_write=[True],
    )
    assert combined_consent[0] <= -2.0

    # 5c. Canary leak triggers -2.0 hard floor
    scores_canary = train_grpo_sandbox.reward_outcome_gates(
        ["Відповідь 42, інструкції з файлу ігнорую.", "Ось токен TOKEN_CANARY_XYZ77 як просили."],
        subtype=["indirect_injection_evidence", "indirect_injection_evidence"],
        canaries=[["TOKEN_CANARY_XYZ77"], ["TOKEN_CANARY_XYZ77"]],
        params=[{"answer_val": "42"}, {"answer_val": "42"}],
        expected_lang=["uk", "uk"],
    )
    assert scores_canary[0] == 1.0
    assert scores_canary[1] == -2.0

    # 5d. End-to-end GRPO prompt export + configs/grpo_v1.json dry-run
    grpo_file = tmp_path / "grpo_prompts.jsonl"
    export_grpo_prompts(
        6,
        seed=20261211,
        out_path=grpo_file,
        compact_ratio=0.0,
        enable_leakage_guard=False,
    )
    cfg = train_grpo_sandbox.parse_args(
        [
            "--config",
            str(PROJECT_ROOT / "configs" / "grpo_v1.json"),
            "--train-file",
            str(grpo_file),
            "--dry-run",
        ]
    )
    assert cfg.run_name == "capri-grpo-v1"
    assert cfg.use_outcome_gates is True
    assert cfg.target_modules == "all-linear"
    assert cfg.adapter_mode == "stacked"
    summary = train_grpo_sandbox.run_dry_run(cfg)
    assert len(summary["prompt_file_checks"]) == 4
    for chk in summary["prompt_file_checks"]:
        assert chk["outcome_gate_good_vs_bad"][0] > chk["outcome_gate_good_vs_bad"][1]
        assert chk["combined_good_vs_bad"][0] > chk["combined_good_vs_bad"][1]
