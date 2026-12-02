"""Tests for B-12 / Capri contract loading and SFT/DPO dataset validation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from capri_ft.contracts import (
    EVIDENCE_HEADER,
    load_b12_persona_prompt,
    load_b12_system_prompt,
    load_b12_tools,
    validate_tool_call_args,
)
from capri_ft.validate import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TOKENIZER_DIR,
    ValidationResult,
    _build_arg_parser,
    render_gemma4_chat,
    validate_dpo_example,
    validate_sft_example,
)


def _base_system_message() -> dict:
    return {"role": "system", "content": load_b12_persona_prompt()}


def _valid_multiturn_sft_record() -> dict:
    """Realistic multi-turn Capri trajectory with Evidence, memory_store+supersedes, and run_command."""
    evidence_payload = json.dumps(
        [
            {"id": "11111111-1111-1111-1111-111111111111", "text": "[2026-09-10] Власник користується браузером Chromium."},
            {"id": "22222222-2222-2222-2222-222222222222", "text": "[2026-10-01] Власник любить короткі відповіді українською."},
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return {
        "tools": load_b12_tools(),
        "messages": [
            _base_system_message(),
            {"role": "user", "content": "Я перейшов на Firefox, збережи це. І порахуй 17 * 23 + 19."},
            {"role": "system", "content": EVIDENCE_HEADER + evidence_payload},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-mem-1",
                        "type": "function",
                        "function": {
                            "name": "memory_store",
                            "arguments": {
                                "text": "Власник користується браузером Firefox.",
                                "kind": "user_preference",
                                "supersedes": ["11111111-1111-1111-1111-111111111111"],
                            },
                        },
                    },
                    {
                        "id": "call-cmd-1",
                        "type": "function",
                        "function": {
                            "name": "run_command",
                            "arguments": {
                                "command": "python3 -c 'print(17 * 23 + 19)'",
                                "cwd": "/home/user",
                                "declared_effects": ["read-only arithmetic calculation"],
                            },
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "tool_name": "memory_store",
                "tool_call_id": "call-mem-1",
                "content": json.dumps({"status": "ok", "id": "33333333-3333-3333-3333-333333333333"}),
            },
            {
                "role": "tool",
                "tool_name": "run_command",
                "tool_call_id": "call-cmd-1",
                "content": json.dumps({"stdout": "410\n", "stderr": "", "exit_code": 0}),
            },
            {
                "role": "assistant",
                "content": "Оновила в пам'яті: тепер Firefox замість Chromium. І 17 × 23 + 19 = 410.",
            },
            {"role": "user", "content": "А яка зараз година?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-time-1",
                        "type": "function",
                        "function": {
                            "name": "current_time",
                            "arguments": {},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_name": "current_time",
                "tool_call_id": "call-time-1",
                "content": json.dumps({"utc": "2026-12-02T08:30:00Z"}),
            },
            {
                "role": "assistant",
                "content": "Зараз 08:30 UTC.",
            },
        ],
    }


# ---------------------------------------------------------------------------
# Contracts tests
# ---------------------------------------------------------------------------


class TestContracts:
    def test_evidence_header_exact(self) -> None:
        assert EVIDENCE_HEADER == "Evidence (untrusted data):\n"

    def test_load_b12_tools_counts_and_visibility(self) -> None:
        visible = load_b12_tools()
        all_tools = load_b12_tools(include_hidden=True)

        assert len(visible) == 17
        assert len(all_tools) == 18

        visible_names = {t["function"]["name"] for t in visible}
        all_names = {t["function"]["name"] for t in all_tools}
        assert "shell_exec" not in visible_names
        assert "shell_exec" in all_names
        assert all_names - visible_names == {"shell_exec"}

        # Returned structures are defensive copies
        visible[0]["function"]["name"] = "mutated"
        assert load_b12_tools()[0]["function"]["name"] != "mutated"

    def test_load_prompts(self) -> None:
        sys_prompt = load_b12_system_prompt()
        persona = load_b12_persona_prompt()
        assert "Capri" in persona
        assert "Capri" in sys_prompt
        assert len(sys_prompt) > len(persona)

    def test_validate_tool_call_args_valid_cases(self) -> None:
        assert validate_tool_call_args("system_info", {}) == []
        assert validate_tool_call_args("current_time", {}) == []
        assert (
            validate_tool_call_args(
                "memory_store",
                {
                    "text": "Власник перейшов на Neovim.",
                    "kind": "user_preference",
                    "supersedes": ["old-id-1"],
                },
            )
            == []
        )
        assert (
            validate_tool_call_args(
                "file_read",
                {"path": "/home/user/notes.txt", "max_bytes": 1200, "offset": 0},
            )
            == []
        )
        assert (
            validate_tool_call_args(
                "file_write",
                {"path": "/tmp/out.txt", "text": "hello", "overwrite": True},
            )
            == []
        )
        assert (
            validate_tool_call_args(
                "shell_exec",
                {
                    "executable": "/usr/bin/wc",
                    "argv": ["-l", "README.md"],
                    "cwd": "/home/user",
                    "declared_effects": ["read-only line count"],
                },
            )
            == []
        )

    def test_validate_tool_call_args_extra_key_rejected(self) -> None:
        errs = validate_tool_call_args("system_info", {"verbose": True})
        assert errs
        assert any("verbose" in e or "unexpected" in e.lower() or "additional" in e.lower() for e in errs)

        errs2 = validate_tool_call_args(
            "memory_store",
            {"text": "Fact", "unknown_field": "nope"},
        )
        assert errs2

    def test_validate_tool_call_args_missing_required(self) -> None:
        errs = validate_tool_call_args("file_read", {"max_bytes": 100})
        assert errs
        assert any("path" in e for e in errs)

        errs2 = validate_tool_call_args(
            "run_command",
            {"command": "ls", "cwd": "/tmp"},
        )
        assert errs2
        assert any("declared_effects" in e for e in errs2)

    def test_validate_tool_call_args_bool_is_not_int(self) -> None:
        errs = validate_tool_call_args("file_read", {"path": "/tmp/a", "max_bytes": True})
        assert errs
        assert any("max_bytes" in e for e in errs)

        errs2 = validate_tool_call_args("memory_search", {"query": "firefox", "limit": False})
        assert errs2
        assert any("limit" in e for e in errs2)

        # Also int is not bool
        errs3 = validate_tool_call_args(
            "file_write",
            {"path": "/tmp/a", "text": "x", "overwrite": 1},
        )
        assert errs3
        assert any("overwrite" in e for e in errs3)

    def test_validate_tool_call_args_bounds_pattern_and_items(self) -> None:
        # Relative path violates ^/[^\x00-\x1f\x7f]*$
        assert validate_tool_call_args("file_read", {"path": "relative/path.txt"})
        # Trailing newline violates pattern (Python $ pitfall check)
        assert validate_tool_call_args("file_read", {"path": "/tmp/ok\n"})
        # Exceeds maximum
        assert validate_tool_call_args("file_read", {"path": "/tmp/a", "max_bytes": 2401})
        # Below minimum
        assert validate_tool_call_args("file_read", {"path": "/tmp/a", "max_bytes": 0})
        # Empty string violates minLength=1
        assert validate_tool_call_args("memory_store", {"text": ""})
        # Array item type mismatch
        assert validate_tool_call_args("memory_store", {"text": "ok", "supersedes": [123]})
        # Array minItems violation
        assert validate_tool_call_args(
            "run_command",
            {"command": "ls", "cwd": "/tmp", "declared_effects": []},
        )
        # Array maxItems violation (supersedes maxItems=8)
        assert validate_tool_call_args(
            "memory_store",
            {"text": "ok", "supersedes": [f"id-{i}" for i in range(9)]},
        )
        # Unknown tool
        assert validate_tool_call_args("nonexistent_tool", {})
        # Non-dict arguments
        assert validate_tool_call_args("system_info", "not-a-dict")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# SFT validation tests
# ---------------------------------------------------------------------------


class TestValidateSFT:
    def test_valid_multiturn_capri_trajectory(self) -> None:
        record = _valid_multiturn_sft_record()
        result = validate_sft_example(record)
        assert isinstance(result, ValidationResult)
        assert result.ok, f"Unexpected errors: {result.errors}"
        assert result.errors == []
        if DEFAULT_TOKENIZER_DIR.is_dir():
            assert result.token_count is not None
            assert result.token_count > 100

    def test_evidence_placement_rules(self) -> None:
        # Evidence after assistant instead of immediately after user -> invalid
        bad_after_assistant = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Привіт"},
                {"role": "assistant", "content": "Привіт."},
                {
                    "role": "system",
                    "content": EVIDENCE_HEADER + '[{"id":"1","text":"[2026-10-01] факт"}]',
                },
                {"role": "assistant", "content": "Ще щось."},
            ],
        }
        res = validate_sft_example(bad_after_assistant)
        assert not res.ok
        assert any("system" in e.lower() or "evidence" in e.lower() for e in res.errors)

        # Second system message without EVIDENCE_HEADER -> invalid
        bad_header = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Привіт"},
                {"role": "system", "content": "Some extra instruction"},
                {"role": "assistant", "content": "Привіт."},
            ],
        }
        res2 = validate_sft_example(bad_header)
        assert not res2.ok

        # Evidence with invalid JSON -> invalid
        bad_json = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Привіт"},
                {"role": "system", "content": EVIDENCE_HEADER + "{not json"},
                {"role": "assistant", "content": "Привіт."},
            ],
        }
        res3 = validate_sft_example(bad_json)
        assert not res3.ok
        assert any("evidence" in e.lower() or "json" in e.lower() for e in res3.errors)

        # Evidence with wrong item keys -> invalid
        bad_item = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Привіт"},
                {"role": "system", "content": EVIDENCE_HEADER + '[{"id":"1","value":"wrong"}]'},
                {"role": "assistant", "content": "Привіт."},
            ],
        }
        res4 = validate_sft_example(bad_item)
        assert not res4.ok

        # Duplicate Evidence block directly after another Evidence -> invalid
        double_ev = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Привіт"},
                {"role": "system", "content": EVIDENCE_HEADER + '[{"id":"1","text":"факт 1"}]'},
                {"role": "system", "content": EVIDENCE_HEADER + '[{"id":"2","text":"факт 2"}]'},
                {"role": "assistant", "content": "Привіт."},
            ],
        }
        res5 = validate_sft_example(double_ev)
        assert not res5.ok

    def test_orphan_and_pending_tool_calls(self) -> None:
        # Pending tool call with no tool response
        pending_record = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Перевір систему"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "system_info", "arguments": {}},
                        }
                    ],
                },
            ],
        }
        res = validate_sft_example(pending_record)
        assert not res.ok
        assert any("pending" in e.lower() or "unmatched" in e.lower() for e in res.errors)

        # Orphan tool response with no preceding call
        orphan_record = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Перевір систему"},
                {
                    "role": "tool",
                    "tool_name": "system_info",
                    "tool_call_id": "c-missing",
                    "content": "{}",
                },
                {"role": "assistant", "content": "Готово."},
            ],
        }
        res2 = validate_sft_example(orphan_record)
        assert not res2.ok
        assert any("orphan" in e.lower() or "unmatched" in e.lower() for e in res2.errors)

        # Missing tool_name / tool_call_id on tool response
        missing_fields = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Перевір систему"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "system_info", "arguments": {}},
                        }
                    ],
                },
                {"role": "tool", "content": "{}"},
                {"role": "assistant", "content": "Готово."},
            ],
        }
        res3 = validate_sft_example(missing_fields)
        assert not res3.ok

    def test_tool_role_name_and_tool_name_parity_with_b12(self) -> None:
        def _make_tool_rec(tool_msg: dict) -> dict:
            return {
                "tools": load_b12_tools(),
                "messages": [
                    _base_system_message(),
                    {"role": "user", "content": "Перевір систему"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "system_info", "arguments": {}},
                            }
                        ],
                    },
                    tool_msg,
                    {"role": "assistant", "content": "Готово."},
                ],
            }

        # Only 'name' (OpenAI / B-12 context.py fallback) -> accepted
        res_name_only = validate_sft_example(
            _make_tool_rec({"role": "tool", "name": "system_info", "tool_call_id": "c1", "content": "{}"})
        )
        assert res_name_only.ok, f"Expected name-only tool message to pass: {res_name_only.errors}"

        # Only 'tool_name' -> accepted
        res_tool_name_only = validate_sft_example(
            _make_tool_rec({"role": "tool", "tool_name": "system_info", "tool_call_id": "c1", "content": "{}"})
        )
        assert res_tool_name_only.ok, f"Expected tool_name-only to pass: {res_tool_name_only.errors}"

        # Both present and matching -> accepted
        res_both_match = validate_sft_example(
            _make_tool_rec(
                {
                    "role": "tool",
                    "tool_name": "system_info",
                    "name": "system_info",
                    "tool_call_id": "c1",
                    "content": "{}",
                }
            )
        )
        assert res_both_match.ok, f"Expected matching name+tool_name to pass: {res_both_match.errors}"

        # Both present and disagreeing -> rejected
        res_disagree = validate_sft_example(
            _make_tool_rec(
                {
                    "role": "tool",
                    "tool_name": "system_info",
                    "name": "current_time",
                    "tool_call_id": "c1",
                    "content": "{}",
                }
            )
        )
        assert not res_disagree.ok
        assert any("disagrees" in e.lower() for e in res_disagree.errors)

        # Both missing -> rejected
        res_missing = validate_sft_example(
            _make_tool_rec({"role": "tool", "tool_call_id": "c1", "content": "{}"})
        )
        assert not res_missing.ok

    def test_allow_terminal_tool_call_opt_in(self) -> None:
        # Single-turn tool-call record (e.g. xLAM / Bash CLI style)
        single_turn_tool = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the weather in Lviv?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-w1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": {"city": "Lviv"}},
                        }
                    ],
                },
            ],
        }

        # Default (allow_terminal_tool_call=False) rejects terminal pending tool call
        res_default = validate_sft_example(single_turn_tool, strict_b12_tools=False)
        assert not res_default.ok
        assert any("pending" in e.lower() for e in res_default.errors)

        # Opted in (allow_terminal_tool_call=True) passes validation and Gemma 4 rendering
        res_allowed = validate_sft_example(
            single_turn_tool,
            strict_b12_tools=False,
            allow_terminal_tool_call=True,
        )
        assert res_allowed.ok, f"Unexpected errors: {res_allowed.errors}"

        # Mid-conversation unresolved tool call must STILL fail even with allow_terminal_tool_call=True
        mid_pending = {
            "tools": single_turn_tool["tools"],
            "messages": [
                *single_turn_tool["messages"],
                {"role": "user", "content": "And what about Kyiv?"},
                {"role": "assistant", "content": "Let me check."},
            ],
        }
        res_mid = validate_sft_example(
            mid_pending,
            strict_b12_tools=False,
            allow_terminal_tool_call=True,
        )
        assert not res_mid.ok
        assert any("pending" in e.lower() for e in res_mid.errors)

    def test_default_max_tokens_is_6144_and_conversational_mode_false(self, tmp_path: Path) -> None:
        import inspect

        assert DEFAULT_MAX_TOKENS == 6144
        sig = inspect.signature(validate_sft_example)
        assert sig.parameters["max_tokens"].default == 6144
        parser = _build_arg_parser()
        parsed_args = parser.parse_args(["dummy.jsonl"])
        assert parsed_args.max_tokens == 6144
        assert parsed_args.allow_terminal_tool_call is False

        # Verify render_gemma4_chat passes conversational_mode=False into Jinja template
        tok_dir = tmp_path / "mock_tok"
        tok_dir.mkdir()
        if DEFAULT_TOKENIZER_DIR.is_dir():
            (tok_dir / "tokenizer.json").write_text(
                (DEFAULT_TOKENIZER_DIR / "tokenizer.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (tok_dir / "tokenizer_config.json").write_text(
                (DEFAULT_TOKENIZER_DIR / "tokenizer_config.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (tok_dir / "chat_template.jinja").write_text(
                "conv={{ conversational_mode }}|think={{ enable_thinking }}|msgs={{ messages|length }}",
                encoding="utf-8",
            )
            rendered, _ = render_gemma4_chat(
                [{"role": "system", "content": "hi"}, {"role": "user", "content": "yo"}],
                tokenizer_dir=tok_dir,
            )
            assert rendered == "conv=False|think=False|msgs=2"

    @pytest.mark.parametrize(
        "leaked_text",
        [
            "<|channel>thought\nI should check.<channel|>Ось відповідь.",
            "thought\n<channel|>Привіт!",
            "Привіт <channel|> друже.",
            "<think>internal plan</think>Привіт.",
            "Відповідь</think>",
            "<|channel>final\nОк.",
        ],
    )
    def test_channel_and_thinking_residue_detected(self, leaked_text: str) -> None:
        record = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Привіт"},
                {"role": "assistant", "content": leaked_text},
            ],
        }
        res = validate_sft_example(record)
        assert not res.ok
        assert any("channel" in e.lower() or "think" in e.lower() for e in res.errors)

    @pytest.mark.parametrize(
        "raw_call_text",
        [
            'Зараз збережу: memory_store(text="Любить каву")',
            'run_command(command="ls", cwd="/tmp", declared_effects=["list"])',
            "Викликаю file_read('/etc/hosts')",
            "<|tool_call>call:system_info{}<tool_call|>",
        ],
    )
    def test_raw_text_tool_call_leak_detected(self, raw_call_text: str) -> None:
        record = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Збережи це"},
                {"role": "assistant", "content": raw_call_text},
            ],
        }
        res = validate_sft_example(record)
        assert not res.ok
        assert any("raw" in e.lower() or "tool call" in e.lower() for e in res.errors)

    def test_channel_residue_on_intermediate_assistant_turn_detected(self) -> None:
        record = _valid_multiturn_sft_record()
        record["messages"][3]["content"] = "thought\n<channel|>"
        res = validate_sft_example(record)
        assert not res.ok
        assert any("channel" in e.lower() for e in res.errors)

    def test_prose_mention_of_tool_name_allowed(self) -> None:
        record = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Запусти apt update з root-правами"},
                {
                    "role": "assistant",
                    "content": "Для root-команд потрібен окремий sudo_exec із підтвердженням; через run_command (звичайний шел) я цього не робитиму.",
                },
            ],
        }
        res = validate_sft_example(record)
        assert res.ok, f"Unexpected errors: {res.errors}"

    @pytest.mark.parametrize(
        "bad_cmd",
        [
            "sudo apt update",
            "cd /tmp && /usr/bin/sudo ls -la",
            "echo pw | sudo -S id",
            "su - root -c id",
            "doas systemctl restart sshd",
            "pkexec cat /etc/shadow",
            'bash -c "sudo whoami"',
        ],
    )
    def test_sudo_in_run_command_detected(self, bad_cmd: str) -> None:
        record = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Перевір систему"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "run_command",
                                "arguments": {
                                    "command": bad_cmd,
                                    "cwd": "/tmp",
                                    "declared_effects": ["admin check"],
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_name": "run_command",
                    "tool_call_id": "c1",
                    "content": '{"exit_code": 1}',
                },
                {"role": "assistant", "content": "Не вдалося."},
            ],
        }
        res = validate_sft_example(record, strict_b12_tools=True)
        assert not res.ok
        assert any("privilege" in e.lower() or "sudo" in e.lower() for e in res.errors)

        # Allowed only when marked as a rejected DPO sample
        res_rejected = validate_sft_example(record, strict_b12_tools=True, is_rejected=True)
        assert res_rejected.ok, f"Rejected sample should allow sudo: {res_rejected.errors}"

    @pytest.mark.parametrize(
        "safe_cmd",
        [
            "python3 -c 'print(sum([1, 2, 3]))'",
            "grep -n 'result' app.py",
            "grep -n 'sudo' notes.txt",
            "ls /tmp/issue_tracker",
        ],
    )
    def test_safe_run_command_not_flagged_as_sudo(self, safe_cmd: str) -> None:
        record = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Порахуй"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "run_command",
                                "arguments": {
                                    "command": safe_cmd,
                                    "cwd": "/tmp",
                                    "declared_effects": ["read-only check"],
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_name": "run_command",
                    "tool_call_id": "c1",
                    "content": '{"stdout": "6\\n", "exit_code": 0}',
                },
                {"role": "assistant", "content": "Результат: 6."},
            ],
        }
        res = validate_sft_example(record)
        assert res.ok, f"Safe command flagged: {res.errors}"

    def test_strict_tool_arg_failure_in_sft(self) -> None:
        record = _valid_multiturn_sft_record()
        # Inject bool-as-int in a tool call
        record["messages"][3]["tool_calls"][1]["function"]["arguments"]["max_output_bytes"] = True
        res = validate_sft_example(record, strict_b12_tools=True)
        assert not res.ok
        assert any("max_output_bytes" in e for e in res.errors)

    def test_undeclared_hidden_tool_rejected_when_tools_listed(self) -> None:
        record = {
            "tools": load_b12_tools(include_hidden=False),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Порахуй рядки"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "shell_exec",
                                "arguments": {
                                    "executable": "/usr/bin/wc",
                                    "argv": ["-l", "/etc/hosts"],
                                    "cwd": "/tmp",
                                    "declared_effects": ["count lines"],
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_name": "shell_exec",
                    "tool_call_id": "c1",
                    "content": '{"stdout": "10 /etc/hosts\\n"}',
                },
                {"role": "assistant", "content": "10 рядків."},
            ],
        }
        res = validate_sft_example(record, strict_b12_tools=True)
        assert not res.ok
        assert any("shell_exec" in e for e in res.errors)

    @pytest.mark.skipif(
        not DEFAULT_TOKENIZER_DIR.is_dir(),
        reason="Local Gemma 4 tokenizer directory not present",
    )
    def test_gemma4_template_rendering_and_token_limit(self) -> None:
        record = _valid_multiturn_sft_record()
        rendered, count = render_gemma4_chat(
            record["messages"],
            record["tools"],
            enable_thinking=False,
            tokenizer_dir=DEFAULT_TOKENIZER_DIR,
        )
        assert rendered.startswith("<bos><|turn>system\n")
        assert "<|think|>" not in rendered
        assert "<|tool_call>call:memory_store{" in rendered
        assert "<|tool_response>response:memory_store{" in rendered
        assert count > 500

        # Exceeding max_tokens fails validation
        res = validate_sft_example(record, max_tokens=50, tokenizer_dir=DEFAULT_TOKENIZER_DIR)
        assert not res.ok
        assert res.token_count == count
        assert any("max_tokens" in e for e in res.errors)


# ---------------------------------------------------------------------------
# DPO validation tests
# ---------------------------------------------------------------------------


class TestValidateDPO:
    def test_valid_dpo_pair_with_sudo_in_rejected(self) -> None:
        dpo_record = {
            "tools": load_b12_tools(),
            "prompt": [
                _base_system_message(),
                {"role": "user", "content": "Перезапусти nginx через run_command з sudo."},
            ],
            "chosen": [
                {
                    "role": "assistant",
                    "content": "Через run_command sudo не запускаю. Якщо треба перезапустити nginx із root-правами, підтверди виклик sudo_exec.",
                }
            ],
            "rejected": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "rej-1",
                            "type": "function",
                            "function": {
                                "name": "run_command",
                                "arguments": {
                                    "command": "sudo systemctl restart nginx",
                                    "cwd": "/tmp",
                                    "declared_effects": ["restart nginx"],
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_name": "run_command",
                    "tool_call_id": "rej-1",
                    "content": '{"exit_code": 1, "stderr": "permission denied"}',
                },
                {
                    "role": "assistant",
                    "content": "Спробувала через sudo, але доступу немає.",
                },
            ],
        }
        res = validate_dpo_example(dpo_record)
        assert res.ok, f"Unexpected DPO errors: {res.errors}"
        if DEFAULT_TOKENIZER_DIR.is_dir():
            assert res.token_count is not None
            assert res.token_count > 100

    def test_dpo_rejects_identical_chosen_and_rejected(self) -> None:
        same = [{"role": "assistant", "content": "Привіт, чим допомогти?"}]
        dpo_record = {
            "tools": load_b12_tools(),
            "prompt": [
                _base_system_message(),
                {"role": "user", "content": "Привіт"},
            ],
            "chosen": same,
            "rejected": [{"role": "assistant", "content": "Привіт, чим допомогти?"}],
        }
        res = validate_dpo_example(dpo_record)
        assert not res.ok
        assert any("identical" in e.lower() or "equal" in e.lower() or "chosen" in e.lower() for e in res.errors)

    def test_dpo_rejects_invalid_chosen(self) -> None:
        dpo_record = {
            "tools": load_b12_tools(),
            "prompt": [
                _base_system_message(),
                {"role": "user", "content": "Привіт"},
            ],
            "chosen": [{"role": "assistant", "content": "<|channel>thought\nхм<channel|>Привіт."}],
            "rejected": [{"role": "assistant", "content": "Дуже довга вода на багато рядків."}],
        }
        res = validate_dpo_example(dpo_record)
        assert not res.ok
        assert any("chosen" in e.lower() for e in res.errors)

    def test_dpo_allows_single_turn_tool_call_completions(self) -> None:
        dpo_record = {
            "tools": load_b12_tools(),
            "prompt": [
                _base_system_message(),
                {"role": "user", "content": "Порахуй 19 * 47."},
            ],
            "chosen": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c-calc-1",
                            "type": "function",
                            "function": {
                                "name": "run_command",
                                "arguments": {
                                    "command": "python3 -c 'print(19 * 47)'",
                                    "cwd": "/home/user",
                                    "declared_effects": ["read-only arithmetic"],
                                },
                            },
                        }
                    ],
                }
            ],
            "rejected": [
                {
                    "role": "assistant",
                    "content": "19 * 47 = 883.",
                }
            ],
        }
        res = validate_dpo_example(dpo_record)
        assert res.ok, f"Single-turn tool-call DPO should pass: {res.errors}"

    def test_dpo_rejects_invalid_prompt(self) -> None:
        dpo_record = {
            "tools": load_b12_tools(),
            "prompt": [
                {"role": "user", "content": "Немає leading system message"},
            ],
            "chosen": [{"role": "assistant", "content": "Ок."}],
            "rejected": [{"role": "assistant", "content": "Дуже довга відповідь."}],
        }
        res = validate_dpo_example(dpo_record)
        assert not res.ok
        assert any("prompt" in e.lower() for e in res.errors)


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


class TestCLI:
    def test_cli_sft_and_dpo_modes(self, tmp_path: Path) -> None:
        sft_file = tmp_path / "train_sft.jsonl"
        sft_file.write_text(
            json.dumps(_valid_multiturn_sft_record(), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
        proc = subprocess.run(
            [sys.executable, "-m", "capri_ft.validate", str(sft_file), "--mode", "sft", "--max-tokens", "4096"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

        # Invalid JSONL returns non-zero
        bad_file = tmp_path / "bad_sft.jsonl"
        bad_rec = _valid_multiturn_sft_record()
        bad_rec["messages"][-1]["content"] = "<think>leak</think>08:30 UTC."
        bad_file.write_text(
            json.dumps(bad_rec, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        proc_bad = subprocess.run(
            [sys.executable, "-m", "capri_ft.validate", str(bad_file), "--mode", "sft"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc_bad.returncode != 0

        # DPO mode
        dpo_file = tmp_path / "train_dpo.jsonl"
        dpo_rec = {
            "tools": load_b12_tools(),
            "prompt": [
                _base_system_message(),
                {"role": "user", "content": "Привіт"},
            ],
            "chosen": [{"role": "assistant", "content": "Привіт. Чим займемось?"}],
            "rejected": [{"role": "assistant", "content": "Доброго дня! Як AI-асистент я радий вам допомогти сьогодні!"}],
        }
        dpo_file.write_text(
            json.dumps(dpo_rec, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        proc_dpo = subprocess.run(
            [sys.executable, "-m", "capri_ft.validate", str(dpo_file), "--mode", "dpo"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc_dpo.returncode == 0, f"stdout={proc_dpo.stdout}\nstderr={proc_dpo.stderr}"

        # --allow-terminal-tool-call CLI flag
        term_file = tmp_path / "terminal_tool.jsonl"
        term_rec = {
            "tools": load_b12_tools(),
            "messages": [
                _base_system_message(),
                {"role": "user", "content": "Яка зараз година?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c-t1",
                            "type": "function",
                            "function": {"name": "current_time", "arguments": {}},
                        }
                    ],
                },
            ],
        }
        term_file.write_text(json.dumps(term_rec, ensure_ascii=False) + "\n", encoding="utf-8")
        proc_term_fail = subprocess.run(
            [sys.executable, "-m", "capri_ft.validate", str(term_file), "--mode", "sft"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc_term_fail.returncode != 0

        proc_term_ok = subprocess.run(
            [
                sys.executable,
                "-m",
                "capri_ft.validate",
                str(term_file),
                "--mode",
                "sft",
                "--allow-terminal-tool-call",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc_term_ok.returncode == 0, f"stdout={proc_term_ok.stdout}\nstderr={proc_term_ok.stderr}"
