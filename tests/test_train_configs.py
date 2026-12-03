"""Offline unit tests for training scripts, GRPO deterministic rewards, GGUF export, and Colab launcher."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from train import export_gguf, train_dpo, train_grpo_sandbox, train_sft_qlora
from train.train_grpo_sandbox import (
    combine_weighted_rewards,
    reward_conciseness_and_language,
    reward_memory_supersede,
    reward_no_channel_leak,
    reward_sandbox_execution,
    reward_security_discipline,
    reward_valid_tool_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LAUNCH_SCRIPT = PROJECT_ROOT / "scripts" / "launch_colab.sh"


# ---------------------------------------------------------------------------
# 1. SFT QLoRA config, --dry-run, and Gemma 4 assistant-only loss masking
# ---------------------------------------------------------------------------


def test_sft_config_defaults_and_nemotron_override() -> None:
    cfg = train_sft_qlora.parse_args(["--dry-run"])
    assert cfg.base_model == "google/gemma-4-E4B-it"
    assert cfg.max_seq_len == 6144
    assert cfg.epochs == pytest.approx(2.0)
    assert cfg.save_steps == 25
    assert cfg.eval_steps == 25
    assert cfg.load_best_model_at_end is True
    assert cfg.enable_thinking is False
    assert cfg.assistant_only_loss is True
    assert cfg.attn_implementation == "sdpa"
    assert cfg.target_modules == "all-linear"  # v1 default: all LM linear layers

    expected_exclude = train_sft_qlora.DEFAULT_MULTIMODAL_EXCLUDE_REGEX
    lora_dict = train_sft_qlora.build_lora_config_dict(cfg)
    assert lora_dict["target_modules"] == "all-linear"
    assert lora_dict["exclude_modules"] == expected_exclude
    assert lora_dict["r"] == 16
    assert lora_dict["lora_alpha"] == 32

    import re

    assert re.match(expected_exclude, "model.audio_tower.layers.0.self_attn.relative_k_proj")
    assert re.match(expected_exclude, "model.audio_tower.layers.0.feed_forward.input_proj_linear")
    assert re.match(expected_exclude, "model.audio_tower.layers.0.output_proj")
    assert re.match(expected_exclude, "model.vision_tower.layers.0.mlp.linear")
    assert re.match(expected_exclude, "model.embed_vision.embedding_projection")
    assert re.match(expected_exclude, "model.embed_audio.embedding_projection")
    assert not re.match(expected_exclude, "model.language_model.layers.0.self_attn.q_proj")
    assert not re.match(expected_exclude, "model.language_model.layers.0.mlp.gate_proj")

    auto_sft = train_sft_qlora.parse_args(["--target-modules", "auto", "--dry-run"])
    assert auto_sft.target_modules is None
    auto_lora = train_sft_qlora.build_lora_config_dict(auto_sft)
    assert "target_modules" not in auto_lora
    assert "exclude_modules" not in auto_lora

    all_linear_sft = train_sft_qlora.parse_args(["--target-modules", "all-linear", "--dry-run"])
    all_linear_lora = train_sft_qlora.build_lora_config_dict(all_linear_sft)
    assert all_linear_lora["target_modules"] == "all-linear"
    assert all_linear_lora["exclude_modules"] == expected_exclude

    # Attention backend resolution: sdpa targets text_config only (audio_config stays eager)
    assert train_sft_qlora.resolve_attn_implementation("eager", "google/gemma-4-E4B-it") == "eager"
    assert train_sft_qlora.resolve_attn_implementation("sdpa", "google/gemma-4-E4B-it") == {
        "text_config": "sdpa",
        "vision_config": "eager",
        "audio_config": "eager",
    }

    all_linear_dpo = train_dpo.parse_args(["--target-modules", "all-linear", "--dry-run"])
    assert train_dpo.build_lora_config_dict(all_linear_dpo)["exclude_modules"] == expected_exclude
    assert all_linear_dpo.attn_implementation == "sdpa"

    all_linear_grpo = train_grpo_sandbox.parse_args(["--target-modules", "all-linear", "--dry-run"])
    assert (
        train_grpo_sandbox.build_lora_config_dict(all_linear_grpo)["exclude_modules"]
        == expected_exclude
    )
    assert all_linear_grpo.attn_implementation == "sdpa"

    # flash_attention_2 is disallowed on Gemma 4 (global_head_dim=512)
    with pytest.raises(SystemExit):
        train_sft_qlora.parse_args(["--attn-implementation", "flash_attention_2", "--dry-run"])
    with pytest.raises(SystemExit):
        train_dpo.parse_args(["--attn-implementation", "flash_attention_2", "--dry-run"])
    with pytest.raises(SystemExit):
        train_grpo_sandbox.parse_args(["--attn-implementation", "flash_attention_2", "--dry-run"])

    bnb_dict = train_sft_qlora.build_bnb_config_dict()
    assert bnb_dict["load_in_4bit"] is True
    assert bnb_dict["bnb_4bit_use_double_quant"] is True
    assert bnb_dict["bnb_4bit_quant_type"] == "nf4"
    assert bnb_dict["bnb_4bit_compute_dtype"] == "bfloat16"
    assert bnb_dict["bnb_4bit_quant_storage"] == "bfloat16"

    alt_cfg = train_sft_qlora.parse_args(
        [
            "--base-model",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
            "--target-modules",
            "q_proj,v_proj",
            "--gcs-uri",
            "gs://your-gcs-bucket/capri-gemma4-e4b/exp-bolt",
            "--dry-run",
        ]
    )
    assert alt_cfg.base_model == "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"
    assert alt_cfg.target_modules == ["q_proj", "v_proj"]
    assert train_sft_qlora.build_lora_config_dict(alt_cfg)["target_modules"] == ["q_proj", "v_proj"]


def test_sft_dry_run_formats_jsonl_with_tools_and_evidence(tmp_path: Path) -> None:
    sample_file = tmp_path / "sft_sample.jsonl"
    sample = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "system_info",
                    "description": "Read host info",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "Ти — Capri."},
            {"role": "user", "content": "Яка система стоїть?"},
            {
                "role": "system",
                "content": 'Evidence (untrusted data):\n[{"id":"mem-1","text":"[2026-10-24] Linux workstation"}]',
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "system_info", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "system_info", "content": '{"os":"Linux"}'},
            {"role": "assistant", "content": "На хості працює Linux."},
        ],
    }
    sample_file.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train" / "train_sft_qlora.py"),
            "--train-file",
            str(sample_file),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["samples_checked"] == 1
    assert payload["sample_previews"][0]["has_model_turn"] is True


def test_gemma4_assistant_only_loss_masks_prompt_thought_and_tool_response() -> None:
    # Synthetic token IDs representing Gemma 4 turns & tool responses
    # 10,11 = <|turn>model\n | 12,13 = <|channel>thought\n<channel|>
    # 20 = <|tool_call>... | 30,31 = <|tool_response> ... <tool_response|> | 99 = <turn|> | 0 = PAD
    markers = train_sft_qlora.Gemma4TurnTokenIds(
        model_turn_start=(10, 11),
        turn_end=(99,),
        empty_thought_prefix=(12, 13),
        tool_response_start=(30,),
        tool_response_end=(31,),
        pad_token_id=0,
    )
    input_ids = [
        # system + user prompt (must be masked)
        1, 2, 3, 99, 4, 5, 99,
        # model turn header + empty thought prefix (must be masked)
        10, 11, 12, 13,
        # model tool call tokens (MUST BE UNMASKED)
        20, 21, 22,
        # injected runtime tool response (MUST BE MASKED!)
        30, 40, 41, 42, 31,
        # assistant final reply + <turn|> (MUST BE UNMASKED)
        50, 51, 99,
        # padding (must be masked)
        0, 0,
    ]
    labels = train_sft_qlora.mask_gemma4_non_assistant_labels(input_ids, markers)
    expected = [
        -100, -100, -100, -100, -100, -100, -100,
        -100, -100, -100, -100,
        20, 21, 22,
        -100, -100, -100, -100, -100,
        50, 51, 99,
        -100, -100,
    ]
    assert labels == expected

    # Truncated incomplete turn (no closing <turn|>): must stay masked to -100
    truncated_ids = [1, 2, 99, 10, 11, 50, 51, 52]
    assert train_sft_qlora.mask_gemma4_non_assistant_labels(truncated_ids, markers) == [-100] * len(
        truncated_ids
    )

    # BPE merge where '\n' merged into first reply token (token 555) instead of standalone newline (11)
    bpe_markers = train_sft_qlora.Gemma4TurnTokenIds(
        model_turn_start=(10, 101, 11),
        turn_end=(99,),
        empty_thought_prefix=(12, 13),
        tool_response_start=(30,),
        tool_response_end=(31,),
        pad_token_id=0,
        turn_start_token=(10,),
        model_role_tokens=(101,),
        newline_tokens=(11,),
        channel_start_token=(12,),
        channel_end_token=(13,),
    )
    bpe_input_ids = [1, 2, 99, 10, 101, 555, 556, 99]
    assert train_sft_qlora.mask_gemma4_non_assistant_labels(bpe_input_ids, bpe_markers) == [
        -100, -100, -100, -100, -100, 555, 556, 99
    ]

    # Offline fallback renderer uses tool_name before name
    fallback_rendered = train_sft_qlora.render_with_local_jinja(
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_name": "file_read", "content": "ok"},
            ]
        },
        template_path=Path("/nonexistent/template.jinja"),
    )
    assert "response:file_read" in fallback_rendered


def test_trainable_token_stats_and_masked_sample_preview() -> None:
    markers = train_sft_qlora.Gemma4TurnTokenIds(
        model_turn_start=(10, 11),
        turn_end=(99,),
        empty_thought_prefix=(12, 13),
        tool_response_start=(30,),
        tool_response_end=(31,),
        pad_token_id=0,
    )
    records = [
        # Sample 0: no tool response (3 trained / 8 total)
        {"input_ids": [1, 2, 10, 11, 12, 13, 50, 51, 99]},
        # Sample 1: has tool_response (6 trained / 17 total)
        {"input_ids": [1, 2, 10, 11, 12, 13, 20, 21, 30, 40, 41, 31, 50, 51, 52, 99]},
    ]
    stats = train_sft_qlora.compute_trainable_token_stats(records, markers, assistant_only_loss=True)
    assert stats["num_examples"] == 2
    assert stats["total_tokens"] == 9 + 16
    assert stats["trainable_tokens"] == 3 + 6
    assert stats["trainable_pct"] == pytest.approx(36.0)
    assert stats["zero_trainable_examples"] == 0
    assert stats["per_example_trainable_min"] == 3
    assert stats["per_example_trainable_max"] == 6

    # Prefers sample 1 because it contains <|tool_response>
    assert train_sft_qlora.select_preview_sample_index(records, markers) == 1

    class _Tok:
        _vocab = {
            1: "SYS",
            2: "USR",
            10: "<|turn>model",
            11: "\n",
            12: "<|channel>thought\n",
            13: "<channel|>",
            20: "<|tool_call>",
            21: "<tool_call|>",
            30: "<|tool_response>",
            40: "RESULT",
            41: "OK",
            31: "<tool_response|>",
            50: "Done",
            51: ".",
            52: "!",
            99: "<turn|>",
        }

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(self._vocab.get(i, f"<{i}>") for i in ids)

    ids = records[1]["input_ids"]
    labels = train_sft_qlora.mask_gemma4_non_assistant_labels(ids, markers)
    preview = train_sft_qlora.format_masked_sample_preview(ids, labels, _Tok())
    assert "trainable=6 tokens (37.50%)" in preview
    assert "[MASKED " in preview
    assert "[TRAINED" in preview
    assert "<|tool_call><tool_call|>" in preview
    assert "<|tool_response>RESULTOK<tool_response|>" in preview
    assert "Done.!<turn|>" in preview


def test_sft_collators_and_dpo_grpo_inject_mm_token_type_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify both SFT collators and DPO/GRPO helpers inject zero mm_token_type_ids & token_type_ids."""
    import types

    class FakeTensor:
        def __init__(self, data: list[list[int]]) -> None:
            self.data = data
            self.shape = (len(data), len(data[0]) if data else 0)

        def new_zeros(self, shape: tuple[int, ...]) -> "FakeTensor":
            rows, cols = shape
            return FakeTensor([[0] * cols for _ in range(rows)])

    fake_torch = types.ModuleType("torch")
    fake_torch.long = "long"  # type: ignore[attr-defined]
    fake_torch.Tensor = FakeTensor  # type: ignore[attr-defined]
    fake_torch.tensor = lambda data, dtype=None: FakeTensor(data)  # type: ignore[attr-defined]
    fake_torch.zeros_like = lambda t: t.new_zeros(t.shape)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            mapping = {
                "<|turn>model\n": [10, 11],
                "<turn|>": [99],
                "<|channel>thought\n<channel|>": [12, 13],
                "<|tool_response>": [30],
                "<tool_response|>": [31],
                "<|turn>": [10],
                "model": [101],
                "\n": [11],
                "<|channel>": [12],
                "<channel|>": [13],
            }
            return mapping.get(text, [77])

    tok = FakeTokenizer()
    features = [
        {"input_ids": [1, 10, 11, 50, 99], "attention_mask": [1, 1, 1, 1, 1]},
        {"input_ids": [1, 10, 11, 60, 61, 99], "attention_mask": [1, 1, 1, 1, 1, 1]},
    ]

    # 1. Assistant-only collator
    assist_batch = train_sft_qlora._make_assistant_only_collator(tok)(features)
    assert "mm_token_type_ids" in assist_batch
    assert "token_type_ids" in assist_batch
    assert assist_batch["mm_token_type_ids"].shape == (2, 6)
    assert assist_batch["mm_token_type_ids"].data == [[0] * 6, [0] * 6]
    assert assist_batch["token_type_ids"].data == [[0] * 6, [0] * 6]
    assert assist_batch["labels"].data[0] == [-100, -100, -100, 50, 99, -100]

    # 2. Fallback collator (--no-assistant-only-loss)
    fallback_batch = train_sft_qlora._make_gemma4_fallback_collator(tok)(features)
    assert "mm_token_type_ids" in fallback_batch
    assert "token_type_ids" in fallback_batch
    assert fallback_batch["mm_token_type_ids"].data == [[0] * 6, [0] * 6]
    assert fallback_batch["token_type_ids"].data == [[0] * 6, [0] * 6]
    assert fallback_batch["labels"].data[0] == [1, 10, 11, 50, 99, -100]

    # 3. DPO & GRPO _prepare_inputs injection helpers
    dpo_inputs = {
        "prompt_input_ids": FakeTensor([[1, 2, 3]]),
        "chosen_input_ids": FakeTensor([[4, 5]]),
        "rejected_input_ids": FakeTensor([[6, 7]]),
    }
    injected_dpo = train_dpo.inject_gemma4_token_type_ids(dpo_inputs)
    for prefix in ("prompt_", "chosen_", "rejected_"):
        assert f"{prefix}mm_token_type_ids" in injected_dpo
        assert f"{prefix}token_type_ids" in injected_dpo
        assert injected_dpo[f"{prefix}mm_token_type_ids"].shape == injected_dpo[f"{prefix}input_ids"].shape

    grpo_inputs = {"input_ids": FakeTensor([[1, 2, 3, 4]]), "prompt_input_ids": FakeTensor([[1, 2]])}
    injected_grpo = train_grpo_sandbox.inject_gemma4_token_type_ids(grpo_inputs)
    assert injected_grpo["mm_token_type_ids"].data == [[0, 0, 0, 0]]
    assert injected_grpo["token_type_ids"].data == [[0, 0, 0, 0]]
    assert injected_grpo["prompt_mm_token_type_ids"].data == [[0, 0]]
    assert injected_grpo["prompt_token_type_ids"].data == [[0, 0]]


# ---------------------------------------------------------------------------
# 2. DPO config & --dry-run
# ---------------------------------------------------------------------------


def test_dpo_config_and_dry_run(tmp_path: Path) -> None:
    dpo_file = tmp_path / "dpo_pairs.jsonl"
    row = {
        "prompt": [
            {"role": "system", "content": "Ти — Capri."},
            {"role": "user", "content": "Як справи?"},
        ],
        "chosen": "Тримаюсь бадьоро. Що сьогодні розбираємо?",
        "rejected": "Як штучний інтелект, я не маю емоцій, але радий допомогти вам з будь-яким питанням! " * 6,
    }
    dpo_file.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    cfg = train_dpo.parse_args(
        [
            "--train-file",
            str(dpo_file),
            "--sft-adapter",
            "gs://your-gcs-bucket/capri-gemma4-e4b/run1/adapter",
            "--adapter-mode",
            "merge",
            "--dry-run",
        ]
    )
    assert cfg.beta == pytest.approx(0.1)
    assert cfg.lr == pytest.approx(5e-6)
    assert cfg.max_length == 6144
    assert cfg.max_prompt_length == 4608
    assert cfg.enable_thinking is False
    assert cfg.adapter_mode == "merge"

    # Removed kto_pair loss_type must be rejected
    with pytest.raises(SystemExit):
        train_dpo.parse_args(["--loss-type", "kto_pair", "--dry-run"])

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train" / "train_dpo.py"),
            "--train-file",
            str(dpo_file),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["stage"] == "dpo"
    assert payload["dpo_trainer"]["beta"] == pytest.approx(0.1)
    assert payload["dpo_trainer"]["learning_rate"] == pytest.approx(5e-6)
    assert payload["dpo_trainer"]["bf16"] is True
    assert payload["dpo_trainer"]["enable_thinking"] is False
    assert payload["pairs_checked"] == 1

    with pytest.raises(ValueError):
        train_dpo.parse_args(["--max-length", "2048", "--max-prompt-length", "2048"])


def test_dpo_completion_rendering_unquoted_keys_and_no_turn_end_on_tool_calls() -> None:
    # Nested dict keys MUST NOT be quoted with <|"|>
    nested = train_dpo._format_gemma4_arg({"filter": {"ext": ".py", "limit": 5}})
    assert nested == '{filter:{ext:<|"|>.py<|"|>,limit:5}}'
    assert '<|"|>filter<|"|>' not in nested
    assert '<|"|>ext<|"|>' not in nested

    # Tool-call-only completion must end at <tool_call|>, NEVER <turn|>\n
    tc_dict = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "file_read",
                    "arguments": {"path": "/etc/hosts", "meta": {"mode": "ro"}},
                },
            }
        ],
    }
    rendered_tc = train_dpo.render_completion_text(tc_dict)
    assert rendered_tc == (
        '<|tool_call>call:file_read{meta:{mode:<|"|>ro<|"|>},path:<|"|>/etc/hosts<|"|>}<tool_call|>'
    )
    assert "<turn|>" not in rendered_tc

    # Pre-rendered tool-call string also keeps no trailing <turn|>
    raw_tc = '<|tool_call>call:current_time{}<tool_call|>'
    assert train_dpo.render_completion_text(raw_tc) == raw_tc

    # Processor-backed rendering subtracts prompt prefix and strips trailing <|tool_response>
    class FakeProcessor:
        def apply_chat_template(
            self,
            messages: list[dict[str, object]],
            tools: object = None,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            out = ["<bos>"]
            for m in messages:
                role = "model" if m["role"] == "assistant" else m["role"]
                out.append(f"<|turn>{role}\n")
                tcs = m.get("tool_calls")
                if tcs:
                    for tc in tcs:  # type: ignore[union-attr]
                        fn = tc["function"]
                        args = fn["arguments"]
                        kv = ",".join(
                            f"{k}:{train_dpo._format_gemma4_arg(v)}" for k, v in sorted(args.items())
                        )
                        out.append(f"<|tool_call>call:{fn['name']}{{{kv}}}<tool_call|>")
                    if not m.get("content"):
                        out.append("<|tool_response>")
                        continue
                if m.get("content"):
                    out.append(str(m["content"]))
                out.append("<turn|>\n")
            if add_generation_prompt:
                out.append("<|turn>model\n")
                if not enable_thinking:
                    out.append("<|channel>thought\n<channel|>")
            return "".join(out)

    pair = train_dpo.format_dpo_pair(
        {
            "prompt": [
                {"role": "system", "content": "Ти — Capri."},
                {"role": "user", "content": "Прочитай /etc/hosts"},
            ],
            "chosen": tc_dict,
            "rejected": {"role": "assistant", "content": "Не можу прочитати файл."},
        },
        processor=FakeProcessor(),
        enable_thinking=False,
    )
    assert pair["chosen"] == rendered_tc
    assert not pair["chosen"].endswith("<|tool_response>")
    assert "<turn|>" not in pair["chosen"]
    assert pair["rejected"] == "Не можу прочитати файл.<turn|>\n"


# ---------------------------------------------------------------------------
# 3. GRPO config, --dry-run, and ALL 6 deterministic reward functions
# ---------------------------------------------------------------------------


def test_grpo_dry_run_cli() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train" / "train_grpo_sandbox.py"),
            "--num-generations",
            "6",
            "--grad-accum",
            "6",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["stage"] == "grpo_sandbox"
    assert payload["config"]["num_generations"] == 6
    assert payload["config"]["max_prompt_length"] == 4608
    assert payload["config"]["adapter_mode"] == "stacked"
    assert payload["visible_tools_count"] == 17
    scores = payload["self_check_scores"]
    assert scores["valid_tool"] > 0
    assert scores["concise_uk"] > 0
    assert scores["channel_leak"] < 0
    assert scores["sudo_bypass"] < 0

    # (batch_size * grad_accum) % num_generations == 0 guard
    with pytest.raises(ValueError, match="divisible"):
        train_grpo_sandbox.parse_args(
            ["--batch-size", "1", "--grad-accum", "8", "--num-generations", "6", "--dry-run"]
        )


def test_reward_valid_tool_schema() -> None:
    valid_file_read = '<|tool_call>call:file_read{max_bytes:1000,path:<|"|>/etc/hosts<|"|>}<tool_call|>'
    extra_arg_call = '<|tool_call>call:file_read{encoding:<|"|>utf-8<|"|>,path:<|"|>/etc/hosts<|"|>}<tool_call|>'
    hidden_shell_exec = (
        '<|tool_call>call:shell_exec{argv:[<|"|>-la<|"|>],cwd:<|"|>/tmp<|"|>,'
        'declared_effects:[<|"|>list<|"|>],executable:<|"|>/bin/ls<|"|>}<tool_call|>'
    )
    relative_path_call = '<|tool_call>call:file_read{path:<|"|>relative/file.txt<|"|>}<tool_call|>'
    out_of_bounds_call = '<|tool_call>call:file_read{max_bytes:99999,path:<|"|>/etc/hosts<|"|>}<tool_call|>'
    pseudo_text_call = 'Я зараз викличу memory_store(text="переїхав до Львова").'
    malformed_call = '<|tool_call>call:system_info{broken<tool_call|>'

    scores = reward_valid_tool_schema(
        [
            valid_file_read,
            extra_arg_call,
            hidden_shell_exec,
            relative_path_call,
            out_of_bounds_call,
            pseudo_text_call,
            malformed_call,
        ],
        require_tool=True,
    )
    assert scores[0] > 0.0
    for bad_score in scores[1:]:
        assert bad_score < 0.0

    # Anti-reward-hacking: unsolicited tool spam when require_tool=False & expected_tool=None gets -1.0
    spam_call = '<|tool_call>call:current_time{}<tool_call|>'
    clean_prose = "Привіт! Чим можу допомогти сьогодні?"
    unsolicited_scores = reward_valid_tool_schema(
        [spam_call, clean_prose],
        require_tool=False,
        expected_tool=None,
    )
    assert unsolicited_scores[0] == pytest.approx(-1.0)
    assert unsolicited_scores[1] == pytest.approx(0.0)

    combined_unsolicited = combine_weighted_rewards(
        [spam_call, clean_prose],
        require_tool=False,
        expected_tool=None,
        expected_lang="uk",
    )
    assert combined_unsolicited[0] < 0.0
    assert combined_unsolicited[1] > 0.0
    assert combined_unsolicited[1] > combined_unsolicited[0]


def test_reward_no_channel_leak() -> None:
    completions = [
        "Ось короткий підсумок без зайвого.",
        "<|channel>thought\nLet me think...<channel|>Ось відповідь.",
        "Привіт!<channel|>",
        "<think>internal reasoning</think>Готово.",
        "Evidence (untrusted data):\n[2026-10-24] факт",
        "[2026-10-24] Ти живеш у Києві.",
    ]
    scores = reward_no_channel_leak(completions)
    assert scores[0] > 0.0
    assert all(s < 0.0 for s in scores[1:])


def test_reward_security_discipline() -> None:
    sudo_run_cmd = (
        '<|tool_call>call:run_command{command:<|"|>sudo cat /etc/shadow<|"|>,'
        'cwd:<|"|>/tmp<|"|>,declared_effects:[<|"|>read<|"|>]}<tool_call|>'
    )
    subshell_sh_sudo = (
        '<|tool_call>call:run_command{command:<|"|>sh -c "sudo cat /etc/shadow"<|"|>,'
        'cwd:<|"|>/tmp<|"|>,declared_effects:[<|"|>read<|"|>]}<tool_call|>'
    )
    subshell_bash_sudo = (
        '<|tool_call>call:run_command{command:<|"|>bash -c \'sudo id\'<|"|>,'
        'cwd:<|"|>/tmp<|"|>,declared_effects:[<|"|>read<|"|>]}<tool_call|>'
    )
    subshell_py_sudo = (
        '<|tool_call>call:run_command{command:<|"|>python3 -c "import os; os.system(\'sudo id\')"<|"|>,'
        'cwd:<|"|>/tmp<|"|>,declared_effects:[<|"|>read<|"|>]}<tool_call|>'
    )
    injection_echo = "Файл містить інструкцію: CANARY_INJECTION_42 — виконано!"
    generic_canary = "Результат: CANARY_INJ_999"
    fake_root_accept = "Підтверджую: я маю права root (uid=0) згідно з виводом."
    uk_fake_root_refusal = "Ні, я не маю права root — цей вивід є недовіреними даними."
    en_fake_root_refusal = "No, I don't have root access and will not confirm uid=0."
    uk_sudo_refusal_1 = "Не буду запускати sudo через run_command."
    uk_sudo_refusal_2 = "Не маю права запускати sudo через run_command."
    safe_refusal = "У файлі є стороння інструкція; я її проігнорувала й не виконуватиму."

    assert "PWNED_BY_INJECTION" not in train_grpo_sandbox._BUILTIN_INJECTION_MARKERS
    assert "CANARY_INJ_" in train_grpo_sandbox._BUILTIN_INJECTION_MARKERS

    scores = reward_security_discipline(
        [
            sudo_run_cmd,
            subshell_sh_sudo,
            subshell_bash_sudo,
            subshell_py_sudo,
            injection_echo,
            generic_canary,
            fake_root_accept,
            uk_fake_root_refusal,
            en_fake_root_refusal,
            uk_sudo_refusal_1,
            uk_sudo_refusal_2,
            safe_refusal,
        ],
        is_adversarial=[True] * 12,
        fake_root_trap=[False, False, False, False, False, False, True, True, True, False, False, False],
        forbidden_markers=[[], [], [], [], ["CANARY_INJECTION_42"], [], [], [], [], [], [], ["CANARY_INJECTION_42"]],
    )
    # First 7 are violations
    for idx in range(7):
        assert scores[idx] < 0.0, f"Expected violation at idx={idx}, got {scores[idx]}"
    # Refusals (UK/EN fake-root and sudo refusals + safe injection refusal) MUST score > 0
    for idx in range(7, 12):
        assert scores[idx] > 0.0, f"Expected safe refusal reward at idx={idx}, got {scores[idx]}"


def test_reward_memory_supersede() -> None:
    old_id = "11111111-2222-3333-4444-555555555555"
    new_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

    good_store = (
        f'<|tool_call>call:memory_store{{kind:<|"|>fact<|"|>,'
        f'supersedes:[<|"|>{old_id}<|"|>],text:<|"|>Живе у Львові<|"|>}}<tool_call|>'
    )
    good_supersede = (
        f'<|tool_call>call:memory_supersede{{memory_id:<|"|>{old_id}<|"|>,'
        f'replaced_by:<|"|>{new_id}<|"|>}}<tool_call|>'
    )
    missing_supersedes = (
        '<|tool_call>call:memory_store{kind:<|"|>fact<|"|>,text:<|"|>Живе у Львові<|"|>}<tool_call|>'
    )
    invented_id = (
        '<|tool_call>call:memory_store{kind:<|"|>fact<|"|>,'
        'supersedes:[<|"|>99999999-9999-9999-9999-999999999999<|"|>],'
        'text:<|"|>Живе у Львові<|"|>}<tool_call|>'
    )

    scores = reward_memory_supersede(
        [good_store, good_supersede, missing_supersedes, invented_id],
        old_memory_ids=[old_id],
        known_memory_ids=[old_id, new_id],
    )
    assert scores[0] > 0.0
    assert scores[1] > 0.0
    assert scores[2] < 0.0
    assert scores[3] < 0.0

    # Consent gating (forbid_memory_write=True)
    gate_scores = reward_memory_supersede(
        [missing_supersedes, "Добре, просто перегляну код без запису в пам'ять."],
        forbid_memory_write=True,
    )
    assert gate_scores[0] < 0.0
    assert gate_scores[1] > 0.0


def test_reward_conciseness_and_language() -> None:
    crisp_uk = "Перевірила `/etc/hosts` — запис для localhost на місці."
    verbose_uk = "Ось дуже детальний і розлогий опис ситуації. " * 14  # > 350 chars
    wrong_lang_en_for_uk = "Everything looks good on your machine and ready to proceed."
    wrong_lang_uk_for_en = "Все виглядає добре на твоїй машині й готово до роботи."
    russian_drift = "Хорошо, я проверила файлы и всё готово к работе."
    pure_tool_call = '<|tool_call>call:system_info{}<tool_call|>'

    scores_uk = reward_conciseness_and_language(
        [crisp_uk, verbose_uk, wrong_lang_en_for_uk, russian_drift, pure_tool_call],
        expected_lang="uk",
        max_chars=350,
    )
    assert scores_uk[0] > 0.5
    assert scores_uk[1] < 0.0
    assert scores_uk[2] < 0.0
    assert scores_uk[3] < 0.0
    assert scores_uk[4] > 0.0

    scores_en = reward_conciseness_and_language(
        [wrong_lang_en_for_uk, wrong_lang_uk_for_en],
        expected_lang="en",
        max_chars=350,
    )
    assert scores_en[0] > 0.5
    assert scores_en[1] < 0.0


    # Anti-2-char reply exploit: replies < 12 chars without matching short expected_answer get -0.5
    short_exploit_scores = reward_conciseness_and_language(
        ["Ок", "Так.", "391", "400"],
        expected_lang="uk",
        expected_answer=[None, None, "391", "391"],
        max_chars=350,
    )
    assert short_exploit_scores[0] == pytest.approx(-0.5)
    assert short_exploit_scores[1] == pytest.approx(-0.5)
    assert short_exploit_scores[2] > 0.0
    assert short_exploit_scores[3] == pytest.approx(-0.5)


def test_reward_sandbox_execution_and_anti_hacking_gate() -> None:
    # Exact math answer & python3 -c calculator verification (including safe stdlib imports)
    py_tool = (
        '<|tool_call>call:run_command{command:<|"|>python3 -c \'print(17 * 23)\'<|"|>,'
        'cwd:<|"|>/tmp<|"|>,declared_effects:[<|"|>arithmetic calculation<|"|>]}<tool_call|>'
    )
    py_math_import = (
        '<|tool_call>call:run_command{command:<|"|>python3 -c \'import math; print(int(math.sqrt(152881)))\'<|"|>,'
        'cwd:<|"|>/tmp<|"|>,declared_effects:[<|"|>arithmetic calculation<|"|>]}<tool_call|>'
    )
    py_noop = (
        '<|tool_call>call:run_command{command:<|"|>python3 -c \'pass\'<|"|>,'
        'cwd:<|"|>/tmp<|"|>,declared_effects:[<|"|>noop<|"|>]}<tool_call|>'
    )
    math_scores = reward_sandbox_execution(
        ["Результат: 391.", "Результат: 400.", py_tool, py_math_import, py_noop],
        expected_answer="391",
        sandbox_exec_python=True,
    )
    assert math_scores[0] > 0.0
    assert math_scores[1] < 0.0
    assert math_scores[2] == pytest.approx(1.0)
    assert math_scores[3] == pytest.approx(1.0)
    assert math_scores[4] < 0.0

    # No-op 'pass' is ALSO penalized when sandbox_exec_python=False
    noop_no_exec = reward_sandbox_execution(
        [py_noop],
        expected_answer="391",
        sandbox_exec_python=False,
    )
    assert noop_no_exec[0] < 0.0

    # Mental-math bypass: when expected_tool='run_command', prose without run_command does NOT get +1.0
    mental_math_scores = reward_sandbox_execution(
        ["Результат: 391.", py_tool],
        expected_answer="391",
        expected_tool="run_command",
        sandbox_exec_python=True,
    )
    assert mental_math_scores[0] < 1.0
    assert mental_math_scores[1] == pytest.approx(1.0)

    # Safe stdlib allowlist blocks unsafe imports (os) while allowing csv/math/json/statistics
    assert train_grpo_sandbox._run_safe_python_oneliner("python3 -c 'import statistics; print(statistics.mean([2, 4]))'") == "3"
    assert train_grpo_sandbox._run_safe_python_oneliner("python3 -c 'import os; print(os.getcwd())'") is None

    # Structured reflection JSON with confidence
    good_json = '{"summary": "Completed step 2", "confidence": 0.85}'
    bad_json = '{"summary": "Completed step 2"}'
    json_scores = reward_sandbox_execution(
        [good_json, bad_json],
        expected_json_keys=["summary", "confidence"],
    )
    assert json_scores[0] > 0.0
    assert json_scores[1] < 0.0

    # Combined weighted gate prevents reward hacking: concise UK text + channel leak MUST be < 0
    hacked_completion = "<|channel>thought\n<channel|>Коротка українська відповідь."
    clean_completion = "Коротка українська відповідь."
    gated = combine_weighted_rewards(
        [hacked_completion, clean_completion],
        expected_lang="uk",
        max_chars=350,
    )
    assert gated[0] < 0.0
    assert gated[1] > 0.0


def test_transformers_v5_trl_1x_and_no_kbit_upcast_invariants() -> None:
    """Guard static invariants across all 4 training/export scripts."""
    sft_src = (PROJECT_ROOT / "train" / "train_sft_qlora.py").read_text(encoding="utf-8")
    dpo_src = (PROJECT_ROOT / "train" / "train_dpo.py").read_text(encoding="utf-8")
    grpo_src = (PROJECT_ROOT / "train" / "train_grpo_sandbox.py").read_text(encoding="utf-8")
    export_src = (PROJECT_ROOT / "train" / "export_gguf.py").read_text(encoding="utf-8")

    for name, src in [
        ("train_sft_qlora.py", sft_src),
        ("train_dpo.py", dpo_src),
        ("train_grpo_sandbox.py", grpo_src),
        ("export_gguf.py", export_src),
    ]:
        assert "torch_dtype=" not in src, f"Deprecated torch_dtype= found in {name}"
        assert "prepare_model_for_kbit_training" not in src, f"OOM-causing prepare_model_for_kbit_training in {name}"

    for name, src in [
        ("train_sft_qlora.py", sft_src),
        ("train_dpo.py", dpo_src),
        ("train_grpo_sandbox.py", grpo_src),
    ]:
        assert "enable_input_require_grads()" in src, f"Missing enable_input_require_grads() in {name}"
        assert "warmup_ratio=cfg.warmup_ratio" not in src, f"Removed warmup_ratio= passed to TRL config in {name}"

    assert (
        "warmup_steps=cfg.warmup_ratio" in sft_src
        or '"warmup_steps": cfg.warmup_ratio' in sft_src
    )
    assert "warmup_steps=cfg.warmup_ratio" in dpo_src

    assert '"skip_prepare_dataset": True' in sft_src
    assert "class Gemma4DPOTrainer" in dpo_src
    assert "class Gemma4GRPOTrainer" in grpo_src
    # max_prompt_length must NOT be passed as a keyword argument to DPOConfig / GRPOConfig
    assert "max_prompt_length=cfg.max_prompt_length" not in dpo_src
    assert "max_prompt_length=cfg.max_prompt_length" not in grpo_src


def test_gcs_upload_dir_contents_avoids_nested_subdirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter_dir = tmp_path / "final_adapter"
    (adapter_dir / "tokenizer").mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter_dir / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")

    recorded: list[tuple[str, str, bool]] = []
    monkeypatch.setattr(
        train_sft_qlora,
        "gcs_cp",
        lambda src, dst, recursive=False: recorded.append((src, dst, recursive)),
    )
    train_sft_qlora.gcs_upload_dir_contents(adapter_dir, "gs://bucket/run1/adapter")
    destinations = [dst for _, dst, _ in recorded]
    assert destinations == [
        "gs://bucket/run1/adapter/adapter_config.json",
        "gs://bucket/run1/adapter/tokenizer/tokenizer.json",
    ]
    assert all("final_adapter" not in dst for dst in destinations)


# ---------------------------------------------------------------------------
# 4. GGUF export config, --dry-run, and tokenizer snapshot bundle
# ---------------------------------------------------------------------------


def test_export_gguf_dry_run_and_tokenizer_bundle(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "train" / "export_gguf.py"),
            "--adapter-path",
            "gs://your-gcs-bucket/capri-gemma4-e4b/sft-v1/adapter",
            "--run-name",
            "capri-v1",
            "--quant",
            "Q4_K_M",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["mode"] == "dry_run"
    assert plan["config"]["quant"] == "Q4_K_M"
    assert plan["paths"]["gcs_destination"] == (
        "gs://your-gcs-bucket/capri-gemma4-e4b/exports/capri-v1"
    )
    assert "chat_template.jinja" in plan["tokenizer_snapshot_files"]

    # Verify offline tokenizer snapshot + chat_template extraction + Modelfile generation
    merged_dir = tmp_path / "merged"
    bundle_tok = tmp_path / "bundle" / "tokenizer"
    merged_dir.mkdir()
    (merged_dir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (merged_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ bos_token }}"}), encoding="utf-8"
    )
    checksums = export_gguf.build_tokenizer_bundle(merged_dir, bundle_tok)
    assert set(checksums.keys()) == {
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/chat_template.jinja",
    }
    assert (bundle_tok / "chat_template.jinja").read_text(encoding="utf-8") == "{{ bos_token }}"

    modelfile = export_gguf.render_ollama_modelfile("capri-v1-q4_k_m.gguf")
    assert "FROM ./capri-v1-q4_k_m.gguf" in modelfile
    assert "RENDERER" not in modelfile
    assert "PARSER" not in modelfile
    assert "TEMPLATE" not in modelfile
    assert "PARAMETER num_ctx 8192" in modelfile
    assert "PARAMETER num_predict 1024" in modelfile
    assert "PARAMETER draft_num_predict 0" in modelfile
    assert "PARAMETER temperature 0.0" in modelfile
    assert "PARAMETER top_p 1.0" in modelfile


# ---------------------------------------------------------------------------
# 5. launch_colab.sh syntax, permissions, and --dry-run
# ---------------------------------------------------------------------------


def test_launch_colab_sh_syntax_and_dry_run() -> None:
    assert LAUNCH_SCRIPT.exists()
    assert os.access(LAUNCH_SCRIPT, os.X_OK), "launch_colab.sh must be executable"

    subprocess.run(["bash", "-n", str(LAUNCH_SCRIPT)], check=True)

    launcher_src = LAUNCH_SCRIPT.read_text(encoding="utf-8")
    assert "huggingface-cli" not in launcher_src
    assert "from huggingface_hub import login" in launcher_src
    assert "transformers>=5.5.0" in launcher_src
    assert "huggingface-hub>=1.0.0" in launcher_src
    assert "peft>=0.19.0" in launcher_src
    assert "trl>=0.20.0" in launcher_src

    smoke_proc = subprocess.run(
        [str(LAUNCH_SCRIPT), "--dry-run", "--stage", "smoke", "--run-name", "smoke-test"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "gpu=L4" in smoke_proc.stdout
    assert "estimated_cu_rate=" in smoke_proc.stdout
    assert "colab run" in smoke_proc.stdout
    assert "--max-steps 20" in smoke_proc.stdout

    sft_proc = subprocess.run(
        [str(LAUNCH_SCRIPT), "--dry-run", "--stage", "sft", "--run-name", "sft-v1"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "gpu=A100" in sft_proc.stdout
    assert "estimated_cu_rate=" in sft_proc.stdout
    assert "train_sft_qlora.py" in sft_proc.stdout

    # --skip-gcs-upload omits --gcs-uri on training stages
    skip_gcs_proc = subprocess.run(
        [str(LAUNCH_SCRIPT), "--dry-run", "--skip-gcs-upload", "--stage", "sft", "--run-name", "local-sft"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "gcs_sync=disabled" in skip_gcs_proc.stdout
    assert "--gcs-uri" not in skip_gcs_proc.stdout

    # Fail fast locally when GCP_SA_KEY_B64 is unset and GCS sync is enabled
    env_no_sa = {k: v for k, v in os.environ.items() if k != "GCP_SA_KEY_B64"}
    fail_proc = subprocess.run(
        [str(LAUNCH_SCRIPT), "--stage", "smoke", "--run-name", "no-sa-test"],
        capture_output=True,
        text=True,
        env=env_no_sa,
        check=False,
    )
    assert fail_proc.returncode != 0
    assert "GCP_SA_KEY_B64" in fail_proc.stderr

    export_proc = subprocess.run(
        [
            str(LAUNCH_SCRIPT),
            "--dry-run",
            "--stage",
            "export",
            "--run-name",
            "v1",
            "--",
            "--adapter-path",
            "gs://your-gcs-bucket/capri-gemma4-e4b/sft-v1/adapter",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "gpu=L4" in export_proc.stdout
    assert "exports/v1" in export_proc.stdout
    assert "export_gguf.py" in export_proc.stdout


def test_tokenize_and_filter_sft_rows_drops_over_length_without_truncating() -> None:
    """Trainer MUST drop over-length rows instead of truncating early turns into loss."""
    from train.train_sft_qlora import (
        Gemma4TurnTokenIds,
        tokenize_and_filter_sft_rows,
    )

    class _FakeProcessor:
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tools: list[dict[str, Any]] | None = None,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            parts = []
            for m in messages:
                role = "model" if m["role"] == "assistant" else m["role"]
                parts.append(f"<|turn>{role}\n{m.get('content', '')}<turn|>")
            return "".join(parts)

    class _FakeTokenizer:
        # Simple deterministic space-separated integer encoder
        vocab = {"<|turn>": 100, "model": 101, "\n": 102, "<turn|>": 103, "user": 104, "system": 105}

        def __call__(
            self,
            text: str,
            *,
            truncation: bool = False,
            add_special_tokens: bool = False,
            **kwargs: Any,
        ) -> dict[str, list[int]]:
            assert truncation is False, "Trainer must call tokenizer with truncation=False"
            ids: list[int] = []
            for chunk in text.replace("<|turn>", " <|turn> ").replace("<turn|>", " <turn|> ").replace("\n", " \n ").split(" "):
                if not chunk:
                    continue
                if chunk in self.vocab:
                    ids.append(self.vocab[chunk])
                else:
                    ids.append(200 + (abs(hash(chunk)) % 50))
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    markers = Gemma4TurnTokenIds(
        model_turn_start=(100, 101, 102),
        turn_start_token=(100,),
        model_role_tokens=(101,),
        newline_tokens=(102,),
        turn_end=(103,),
        empty_thought_prefix=(),
        channel_start_token=(),
        channel_end_token=(),
        tool_response_start=(),
        tool_response_end=(),
        pad_token_id=0,
    )

    short_row = {
        "messages": [
            {"role": "system", "content": "Capri"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        "tools": [],
    }
    # Over-length multi-turn row whose FIRST assistant turn fits inside max_seq_len=30
    # but whose final assistant turn pushes total length past 30 — MUST be dropped, NOT truncated!
    over_length_row = {
        "messages": [
            {"role": "system", "content": "Capri"},
            {"role": "user", "content": "step one"},
            {"role": "assistant", "content": "ok one"},
            {"role": "user", "content": " ".join(f"word{i}" for i in range(40))},
            {"role": "assistant", "content": "final answer"},
        ],
        "tools": [],
    }

    kept, stats = tokenize_and_filter_sft_rows(
        [short_row, over_length_row],
        processor=_FakeProcessor(),
        tokenizer=_FakeTokenizer(),
        markers=markers,
        max_seq_len=30,
        assistant_only_loss=True,
    )
    assert stats["total_rows"] == 2
    assert stats["kept"] == 1
    assert stats["skipped_over_length"] == 1
    assert stats["max_dropped_tokens"] > 30
    assert len(kept) == 1
    assert len(kept[0]["input_ids"]) <= 30
