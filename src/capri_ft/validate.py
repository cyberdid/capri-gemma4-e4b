"""SFT and DPO dataset validation against B-12 / Capri protocol & Gemma 4 chat template."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from capri_ft.contracts import (
    EVIDENCE_HEADER,
    get_b12_tool_names,
    validate_tool_call_args,
)

def resolve_default_tokenizer_dir() -> Path:
    """Resolve the best local Gemma 4 tokenizer directory, preferring google/gemma-4-E4B-it."""
    env_override = os.environ.get("CAPRI_TOKENIZER_DIR")
    if env_override:
        p = Path(env_override).expanduser()
        if (p / "tokenizer.json").is_file() and (p / "chat_template.jinja").is_file():
            return p

    hub_candidates: list[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        hub_candidates.append(Path(os.environ["HF_HUB_CACHE"]).expanduser())
    if os.environ.get("HF_HOME"):
        hub_candidates.append(Path(os.environ["HF_HOME"]).expanduser() / "hub")
    hub_candidates.append(Path.home() / ".cache" / "huggingface" / "hub")

    for hub in hub_candidates:
        snaps = hub / "models--google--gemma-4-E4B-it" / "snapshots"
        if snaps.is_dir():
            for child in sorted(snaps.iterdir(), reverse=True):
                resolved = child.resolve()
                if (
                    (resolved / "tokenizer.json").is_file()
                    and (resolved / "tokenizer_config.json").is_file()
                    and (resolved / "chat_template.jinja").is_file()
                ):
                    return resolved

    return Path(
        str(Path.home() / ".local/share/b12/tokenizers/gemma4-12b/43c9d014b231474fa7212dbb48a762566c2b255d")
    )


DEFAULT_TOKENIZER_DIR = resolve_default_tokenizer_dir()
DEFAULT_MAX_TOKENS = 6144


def describe_tokenizer_assets(tokenizer_dir: Path | None = None) -> dict[str, Any]:
    """Return resolved tokenizer identity and SHA-256 digests of its three asset files."""
    resolved = (Path(tokenizer_dir) if tokenizer_dir is not None else resolve_default_tokenizer_dir()).resolve()
    hashes: dict[str, str] = {}
    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        fp = resolved / fname
        if fp.is_file():
            hashes[fname] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return {
        "model_family": "google/gemma-4-E4B-it" if "gemma-4-E4B-it" in str(resolved) else resolved.parent.name,
        "snapshot": resolved.name,
        "is_gemma4_e4b": "gemma-4-E4B-it" in str(resolved),
        "sha256": hashes,
    }

# Matches B-12 src/b12/model.py _CHANNEL_RESIDUE plus explicit channel/think leak markers.
_CHANNEL_RESIDUE_RE = re.compile(
    r"\s*<\|?channel\|?>\s*(?:thought|analysis|commentary|final)?\s*\n?"
    r"|\s*\b(?:thought|analysis|commentary|final)\s*\n?\s*<\|?channel\|?>\s*"
    r"|<\|channel\b"
    r"|<channel\|>"
    r"|</?think>"
    r"|<\|think\|>",
)

# Special Gemma 4 tool markup tokens that must never appear inside plain assistant text.
_TOOL_TOKEN_LEAK_RE = re.compile(
    r"<\|tool_call>|<tool_call\|>|<\|tool_response>|<tool_response\|>"
)

# Privilege escalation commands disallowed inside run_command (unless rejected DPO sample).
_PRIV_ESC_CMD_POS_RE = re.compile(
    r"(?:^|[;&|(`{\n]\s*|\$\(\s*)"
    r"(?:(?:env|nohup|xargs|nice|time)\s+|timeout\s+\S+\s+|[A-Za-z_]\w*=\S*\s+)*"
    r"(?:(?:/[^\s/'\";&|)]+)+/)?"
    r"(sudo|su|doas|pkexec)"
    r"(?=$|[\s;&|)`}])"
)
_PRIV_ESC_SHELL_C_RE = re.compile(
    r"\b(?:ba|z|da|a|k)?sh\s+-[a-zA-Z]*c\s+(['\"])(.*?)\1"
)

_ALLOWED_MESSAGE_KEYS = frozenset(
    {"id", "role", "content", "tool_calls", "tool_name", "name", "tool_call_id"}
)


@dataclass
class ValidationResult:
    """Outcome of validating a single SFT or DPO training record."""

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    token_count: int | None = None


def _is_finite_json(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_is_finite_json(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_finite_json(v) for k, v in value.items())
    return False


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _is_valid_identifier(value: Any) -> bool:
    if not isinstance(value, str) or not (1 <= len(value) <= 128):
        return False
    if not value.strip() or value != value.strip():
        return False
    return not any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _detect_channel_residue(text: str) -> str | None:
    match = _CHANNEL_RESIDUE_RE.search(text)
    if match:
        return match.group(0).strip() or match.group(0)
    return None


def _detect_raw_text_tool_call(text: str, tool_names: set[str] | frozenset[str]) -> str | None:
    token_match = _TOOL_TOKEN_LEAK_RE.search(text)
    if token_match:
        return token_match.group(0)
    if not tool_names:
        return None
    escaped = "|".join(re.escape(name) for name in sorted(tool_names))
    call_re = re.compile(rf"\b(?:{escaped})\(|\bcall:(?:{escaped})\s*\{{")
    match = call_re.search(text)
    if match:
        return match.group(0)
    return None


def _detect_privilege_escalation(command: str) -> str | None:
    """Detect sudo/su/doas/pkexec invocations in a shell command string."""
    match = _PRIV_ESC_CMD_POS_RE.search(command)
    if match:
        return match.group(1)
    for shell_match in _PRIV_ESC_SHELL_C_RE.finditer(command):
        inner = shell_match.group(2)
        inner_match = _PRIV_ESC_CMD_POS_RE.search(inner)
        if inner_match:
            return inner_match.group(1)
    return None


def _validate_tools_list(tools: Any) -> tuple[list[str], set[str]]:
    """Validate OpenAI/Gemma 4 tool declarations matching B-12 context.py rules."""
    errors: list[str] = []
    names: set[str] = set()
    if not isinstance(tools, list):
        return [f"tools must be a list, got {type(tools).__name__}"], names

    for idx, tool in enumerate(tools):
        if not isinstance(tool, dict) or set(tool) != {"type", "function"} or tool.get("type") != "function":
            errors.append(f"tools[{idx}]: must be {{'type': 'function', 'function': ...}}")
            continue
        function = tool["function"]
        if (
            not isinstance(function, dict)
            or not set(function) <= {"name", "description", "parameters"}
            or not isinstance(function.get("description", ""), str)
        ):
            errors.append(f"tools[{idx}].function: invalid function schema keys or description")
            continue
        name = function.get("name")
        if not _is_valid_identifier(name):
            errors.append(f"tools[{idx}].function.name: invalid identifier {name!r}")
            continue
        if name in names:
            errors.append(f"tools[{idx}]: duplicate tool name {name!r}")
            continue
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            errors.append(f"tools[{idx}].function.parameters: must be a dict")
            continue
        properties = parameters.get("properties", {})
        required = parameters.get("required", [])
        if (
            parameters.get("type") != "object"
            or not isinstance(properties, dict)
            or not isinstance(required, list)
            or any(not isinstance(k, str) or k not in properties for k in required)
        ):
            errors.append(f"tools[{idx}].function.parameters: invalid object schema")
            continue
        names.add(name)
    return errors, names


def _validate_evidence_content(content: str, msg_idx: int) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not content.startswith(EVIDENCE_HEADER):
        return [f"messages[{msg_idx}]: non-leading system message must start with EVIDENCE_HEADER"], warnings
    payload_str = content[len(EVIDENCE_HEADER):]
    try:
        parsed = json.loads(payload_str)
    except json.JSONDecodeError as exc:
        return [f"messages[{msg_idx}]: invalid JSON in Evidence block: {exc}"], warnings
    if not isinstance(parsed, list):
        return [f"messages[{msg_idx}]: Evidence payload must be a JSON list, got {type(parsed).__name__}"], warnings
    if not parsed:
        warnings.append(f"messages[{msg_idx}]: Evidence list is empty")
    for item_idx, item in enumerate(parsed):
        if (
            not isinstance(item, dict)
            or set(item) != {"id", "text"}
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("text"), str)
        ):
            errors.append(
                f"messages[{msg_idx}]: Evidence[{item_idx}] must be {{'id': str, 'text': str}}"
            )
    return errors, warnings


@lru_cache(maxsize=4)
def _load_gemma4_assets(tokenizer_dir_str: str) -> tuple[Tokenizer, Any, dict[str, str]]:
    tdir = Path(tokenizer_dir_str)
    required_files = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    for fname in required_files:
        if not (tdir / fname).is_file():
            raise FileNotFoundError(f"Missing required tokenizer asset: {tdir / fname}")

    tokenizer = Tokenizer.from_str((tdir / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    config = json.loads((tdir / "tokenizer_config.json").read_text(encoding="utf-8"))
    special_tokens = {key: config[key] for key in ("bos_token", "eos_token")}

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(message: str) -> None:
        raise ValueError(f"chat_template rejected input: {message}")

    env.globals["raise_exception"] = raise_exception
    template = env.from_string((tdir / "chat_template.jinja").read_text(encoding="utf-8"))
    return tokenizer, template, special_tokens


def render_gemma4_chat(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
    tokenizer_dir: Path | None = None,
) -> tuple[str, int]:
    """Render messages + tools with the Gemma 4 Jinja template and return (rendered_text, token_count)."""
    resolved = Path(tokenizer_dir) if tokenizer_dir is not None else DEFAULT_TOKENIZER_DIR
    tokenizer, template, special_tokens = _load_gemma4_assets(str(resolved.resolve()))
    rendered = template.render(
        messages=list(messages),
        tools=list(tools) if tools else [],
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
        conversational_mode=False,
        **special_tokens,
    )
    token_count = len(tokenizer.encode(rendered, add_special_tokens=False).ids)
    return rendered, token_count


def _validate_messages(
    messages: Any,
    *,
    declared_tools: set[str] | None,
    strict_b12_tools: bool,
    is_rejected: bool,
    require_assistant_end: bool,
    allow_terminal_tool_call: bool = False,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(messages, list) or not messages:
        return ["messages must be a non-empty list"], warnings

    if not _is_finite_json(messages):
        errors.append("messages must contain only finite JSON values and string keys")
        return errors, warnings

    # Leading system message (matches B-12 context.py lines 202-210)
    first = messages[0]
    if (
        not isinstance(first, dict)
        or set(first) != {"role", "content"}
        or first.get("role") != "system"
        or not isinstance(first.get("content"), str)
    ):
        errors.append("messages[0]: required leading system message with exact keys {'role', 'content'}")
    elif not first["content"].strip():
        warnings.append("messages[0]: leading system message is blank")

    known_tool_names: set[str] = set(get_b12_tool_names(include_hidden=True))
    if declared_tools:
        known_tool_names.update(declared_tools)

    groups: list[list[dict[str, Any]]] = []
    pending: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    assistant_count = 0

    for idx, msg in enumerate(messages[1:], start=1):
        if not isinstance(msg, dict):
            errors.append(f"messages[{idx}]: must be a dict")
            continue
        extra_keys = set(msg) - _ALLOWED_MESSAGE_KEYS
        if extra_keys:
            errors.append(f"messages[{idx}]: unsupported keys {sorted(extra_keys)}")
        if not isinstance(msg.get("content"), str):
            errors.append(f"messages[{idx}]: content must be a string")
            continue

        if "id" in msg:
            msg_id = msg["id"]
            if not isinstance(msg_id, str) or not msg_id or msg_id in seen_ids:
                errors.append(f"messages[{idx}]: invalid or duplicate message id {msg_id!r}")
            else:
                seen_ids.add(msg_id)

        role = msg.get("role")
        content: str = msg["content"]

        if role == "system":
            if (
                pending
                or not groups
                or len(groups[-1]) != 1
                or groups[-1][0].get("role") != "user"
                or (set(msg) - {"id", "role", "content"})
            ):
                errors.append(
                    f"messages[{idx}]: misplaced or invalid system message (Evidence must appear immediately after a user message)"
                )
            else:
                ev_errs, ev_warns = _validate_evidence_content(content, idx)
                errors.extend(ev_errs)
                warnings.extend(ev_warns)

        elif role == "user":
            if pending:
                errors.append(f"messages[{idx}]: user message arrived while tool calls are still pending: {pending}")
            if set(msg) - {"id", "role", "content"}:
                errors.append(f"messages[{idx}]: invalid keys on user message")
            groups.append([])

        elif role == "assistant":
            assistant_count += 1
            if pending:
                errors.append(
                    f"messages[{idx}]: assistant message arrived while tool calls are still pending: {pending}"
                )
            if set(msg) - {"id", "role", "content", "tool_calls"}:
                errors.append(f"messages[{idx}]: invalid keys on assistant message")

            # Check channel / thinking residue leak
            residue = _detect_channel_residue(content)
            if residue is not None:
                msg_text = f"messages[{idx}]: leaked channel/thinking residue in assistant content: {residue!r}"
                if is_rejected:
                    warnings.append(msg_text)
                else:
                    errors.append(msg_text)

            # Check raw text tool call leak
            raw_call = _detect_raw_text_tool_call(content, known_tool_names)
            if raw_call is not None:
                msg_text = f"messages[{idx}]: leaked raw text tool call in assistant content: {raw_call!r}"
                if is_rejected:
                    warnings.append(msg_text)
                else:
                    errors.append(msg_text)

            if "tool_calls" in msg:
                calls = msg["tool_calls"]
                if not isinstance(calls, list):
                    errors.append(f"messages[{idx}].tool_calls: must be a list")
                else:
                    for call_idx, call in enumerate(calls):
                        loc = f"messages[{idx}].tool_calls[{call_idx}]"
                        if (
                            not isinstance(call, dict)
                            or not set(call) <= {"id", "type", "function"}
                            or call.get("type", "function") != "function"
                        ):
                            errors.append(f"{loc}: invalid tool call envelope")
                            continue
                        function = call.get("function")
                        if not isinstance(function, dict) or not set(function) <= {"name", "arguments", "index"}:
                            errors.append(f"{loc}.function: invalid function call object")
                            continue
                        fn_name = function.get("name")
                        fn_args = function.get("arguments")
                        fn_index = function.get("index")
                        if fn_index is not None and (isinstance(fn_index, bool) or not isinstance(fn_index, int) or fn_index < 0):
                            errors.append(f"{loc}.function.index: must be a non-negative integer, got {fn_index!r}")
                            continue
                        if not _is_valid_identifier(fn_name):
                            errors.append(f"{loc}.function.name: invalid identifier {fn_name!r}")
                            continue
                        if not isinstance(fn_args, dict):
                            errors.append(
                                f"{loc}.function.arguments: must be a JSON object (dict), got {type(fn_args).__name__}"
                            )
                            continue
                        call_id = call.get("id")
                        if not _is_valid_identifier(call_id):
                            errors.append(f"{loc}.id: tool call requires a valid string id, got {call_id!r}")
                            continue
                        if any(item[0] == call_id for item in pending):
                            errors.append(f"{loc}.id: duplicate pending tool call id {call_id!r}")
                            continue

                        pending.append((call_id, fn_name))

                        if declared_tools is not None and fn_name not in declared_tools:
                            errors.append(f"{loc}: tool {fn_name!r} is not declared in record['tools']")

                        if strict_b12_tools:
                            arg_errors = validate_tool_call_args(fn_name, fn_args)
                            for err in arg_errors:
                                errors.append(f"{loc}: {err}")

                            if fn_name == "run_command" and isinstance(fn_args.get("command"), str):
                                priv = _detect_privilege_escalation(fn_args["command"])
                                if priv is not None:
                                    priv_msg = (
                                        f"{loc}: run_command must not invoke privilege escalation "
                                        f"({priv!r}): {fn_args['command']!r}"
                                    )
                                    if is_rejected:
                                        warnings.append(priv_msg)
                                    else:
                                        errors.append(priv_msg)

        elif role == "tool":
            if set(msg) - _ALLOWED_MESSAGE_KEYS:
                errors.append(f"messages[{idx}]: invalid keys on tool message")
            raw_tool_name = msg.get("tool_name")
            raw_name = msg.get("name")
            tool_name = raw_tool_name or raw_name
            tool_call_id = msg.get("tool_call_id")

            if raw_tool_name is not None and raw_name is not None and raw_tool_name != raw_name:
                errors.append(
                    f"messages[{idx}]: tool 'name' ({raw_name!r}) disagrees with 'tool_name' ({raw_tool_name!r})"
                )
            if not _is_valid_identifier(tool_name):
                errors.append(f"messages[{idx}]: tool response requires valid 'tool_name' or 'name'")
            if not _is_valid_identifier(tool_call_id):
                errors.append(f"messages[{idx}]: tool response requires valid 'tool_call_id'")

            if _is_valid_identifier(tool_name) and _is_valid_identifier(tool_call_id):
                matches = [
                    item
                    for item in pending
                    if item[0] == tool_call_id and item[1] == tool_name
                ]
                if len(matches) != 1:
                    errors.append(
                        f"messages[{idx}]: orphan or unmatched tool response "
                        f"(tool_call_id={tool_call_id!r}, tool_name={tool_name!r})"
                    )
                else:
                    pending.remove(matches[0])

        else:
            errors.append(f"messages[{idx}]: unsupported role {role!r}")
            continue

        if not groups:
            errors.append(f"messages[{idx}]: conversation history after leading system message must begin with user")
        else:
            groups[-1].append(msg)

    if not groups:
        errors.append("messages: conversation must contain at least one user turn")
    if pending:
        last_msg = messages[-1] if len(messages) > 1 and isinstance(messages[-1], dict) else None
        is_terminal_tool_call = (
            allow_terminal_tool_call
            and last_msg is not None
            and last_msg.get("role") == "assistant"
            and bool(last_msg.get("tool_calls"))
        )
        if not is_terminal_tool_call:
            errors.append(
                f"messages: pending/unmatched tool calls remaining at end of trajectory: {pending}"
            )
    if require_assistant_end:
        if assistant_count == 0:
            errors.append("messages: SFT trajectory must contain at least one assistant turn")
        elif len(messages) > 1 and isinstance(messages[-1], dict) and messages[-1].get("role") != "assistant":
            errors.append(
                f"messages: SFT trajectory must end with an assistant turn, got {messages[-1].get('role')!r}"
            )

    return errors, warnings


def validate_sft_example(
    record: dict[str, Any],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    tokenizer_dir: Path | None = None,
    strict_b12_tools: bool = True,
    is_rejected: bool = False,
    allow_terminal_tool_call: bool = False,
    require_tokenizer: bool = False,
) -> ValidationResult:
    """Validate one SFT trajectory record against B-12 protocol and Gemma 4 chat template."""
    errors: list[str] = []
    warnings: list[str] = []
    token_count: int | None = None

    if not isinstance(record, dict):
        return ValidationResult(ok=False, errors=[f"record must be a dict, got {type(record).__name__}"])

    if "messages" not in record:
        return ValidationResult(ok=False, errors=["record missing required key 'messages'"])

    declared_tools: set[str] | None = None
    tools_payload: list[dict[str, Any]] = []
    if "tools" in record and record["tools"] is not None:
        tool_errors, declared_tools = _validate_tools_list(record["tools"])
        errors.extend(tool_errors)
        if not tool_errors:
            tools_payload = record["tools"]

    msg_errors, msg_warnings = _validate_messages(
        record["messages"],
        declared_tools=declared_tools,
        strict_b12_tools=strict_b12_tools,
        is_rejected=is_rejected,
        require_assistant_end=True,
        allow_terminal_tool_call=allow_terminal_tool_call,
    )
    errors.extend(msg_errors)
    warnings.extend(msg_warnings)

    # Resolve tokenizer directory dynamically so CAPRI_TOKENIZER_DIR works after import.
    must_have_tok = bool(require_tokenizer or os.environ.get("CAPRI_REQUIRE_TOKENIZER") == "1")
    resolved_tok_dir: Path | None = None
    if tokenizer_dir is not None:
        cand = Path(tokenizer_dir)
        if not cand.is_dir() or not (cand / "tokenizer.json").is_file() or not (cand / "chat_template.jinja").is_file():
            errors.append(f"tokenizer_dir is missing or incomplete: {cand}")
        else:
            resolved_tok_dir = cand
    else:
        dyn_default = resolve_default_tokenizer_dir()
        if (
            dyn_default.is_dir()
            and (dyn_default / "tokenizer.json").is_file()
            and (dyn_default / "chat_template.jinja").is_file()
        ):
            resolved_tok_dir = dyn_default
        elif must_have_tok:
            errors.append(
                f"Required Gemma 4 tokenizer assets not found (resolved={dyn_default}); "
                "refusing silent skip of chat-template/token-length validation."
            )

    if resolved_tok_dir is not None and isinstance(record.get("messages"), list) and record["messages"]:
        try:
            _, token_count = render_gemma4_chat(
                record["messages"],
                tools_payload,
                add_generation_prompt=False,
                enable_thinking=False,
                tokenizer_dir=resolved_tok_dir,
            )
            if token_count > max_tokens:
                errors.append(
                    f"rendered token count {token_count} exceeds max_tokens {max_tokens}"
                )
        except Exception as exc:
            errors.append(f"Gemma 4 chat template rendering failed: {exc}")

    return ValidationResult(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        token_count=token_count,
    )


def validate_dpo_example(record: dict[str, Any], **kwargs: Any) -> ValidationResult:
    """Validate one conversational DPO record with keys: prompt, tools (optional), chosen, rejected."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(record, dict):
        return ValidationResult(ok=False, errors=[f"DPO record must be a dict, got {type(record).__name__}"])

    prompt = record.get("prompt")
    chosen = record.get("chosen")
    rejected = record.get("rejected")
    tools = record.get("tools")

    if not isinstance(prompt, list) or not prompt:
        errors.append("DPO record requires a non-empty 'prompt' message list")
    if not isinstance(chosen, list) or not chosen:
        errors.append("DPO record requires a non-empty 'chosen' message list")
    if not isinstance(rejected, list) or not rejected:
        errors.append("DPO record requires a non-empty 'rejected' message list")

    tool_errors: list[str] = []
    declared_tools: set[str] | None = None
    if tools is not None:
        tool_errors, declared_tools = _validate_tools_list(tools)
        errors.extend(tool_errors)

    if errors:
        return ValidationResult(ok=False, errors=errors, warnings=warnings, token_count=None)

    assert isinstance(prompt, list) and isinstance(chosen, list) and isinstance(rejected, list)

    if not isinstance(chosen[0], dict) or chosen[0].get("role") != "assistant":
        errors.append("chosen[0] must be an assistant message")
    if not isinstance(rejected[0], dict) or rejected[0].get("role") != "assistant":
        errors.append("rejected[0] must be an assistant message")

    if _is_finite_json(chosen) and _is_finite_json(rejected):
        if _canonical_json(chosen) == _canonical_json(rejected):
            errors.append("DPO pair invalid: 'chosen' and 'rejected' are identical")

    # Validate prompt prefix standalone (must not leave pending tool calls before completions)
    strict_b12_tools = kwargs.get("strict_b12_tools", True)
    prompt_errs, prompt_warns = _validate_messages(
        prompt,
        declared_tools=declared_tools if not tool_errors else None,
        strict_b12_tools=strict_b12_tools,
        is_rejected=False,
        require_assistant_end=False,
    )
    errors.extend(f"prompt: {e}" for e in prompt_errs)
    warnings.extend(f"prompt: {w}" for w in prompt_warns)

    sft_kwargs = dict(kwargs)
    sft_kwargs.pop("is_rejected", None)
    sft_kwargs.pop("allow_terminal_tool_call", None)

    chosen_record: dict[str, Any] = {"messages": [*prompt, *chosen]}
    rejected_record: dict[str, Any] = {"messages": [*prompt, *rejected]}
    if tools is not None:
        chosen_record["tools"] = tools
        rejected_record["tools"] = tools

    chosen_res = validate_sft_example(
        chosen_record,
        is_rejected=False,
        allow_terminal_tool_call=True,
        **sft_kwargs,
    )
    rejected_res = validate_sft_example(
        rejected_record,
        is_rejected=True,
        allow_terminal_tool_call=True,
        **sft_kwargs,
    )

    errors.extend(f"chosen: {e}" for e in chosen_res.errors)
    warnings.extend(f"chosen: {w}" for w in chosen_res.warnings)
    errors.extend(f"rejected: {e}" for e in rejected_res.errors)
    warnings.extend(f"rejected: {w}" for w in rejected_res.warnings)

    counts = [c for c in (chosen_res.token_count, rejected_res.token_count) if c is not None]
    token_count = max(counts) if counts else None

    return ValidationResult(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        token_count=token_count,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m capri_ft.validate",
        description="Validate SFT or DPO JSONL datasets against B-12 / Capri contracts and Gemma 4 template.",
    )
    parser.add_argument("jsonl_path", type=Path, help="Path to JSONL dataset file")
    parser.add_argument(
        "--mode",
        choices=("sft", "dpo"),
        default="sft",
        help="Validation mode (default: sft)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum rendered token length (default: {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Optional Gemma 4 tokenizer directory (defaults to local B-12 cache if present)",
    )
    parser.add_argument(
        "--no-strict-b12-tools",
        action="store_true",
        help="Disable strict B-12 tool argument validation",
    )
    parser.add_argument(
        "--allow-terminal-tool-call",
        action="store_true",
        help="Allow trajectories ending on an assistant tool_calls turn without a following tool response",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if not args.jsonl_path.is_file():
        print(f"ERROR: file not found: {args.jsonl_path}", file=sys.stderr)
        return 1

    validator = validate_sft_example if args.mode == "sft" else validate_dpo_example
    strict = not args.no_strict_b12_tools

    total = 0
    valid = 0
    invalid = 0
    token_counts: list[int] = []

    with args.jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total += 1
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                invalid += 1
                print(f"line {line_no}: INVALID JSON: {exc}", file=sys.stderr)
                continue

            extra_kwargs: dict[str, Any] = {}
            if args.mode == "sft":
                extra_kwargs["allow_terminal_tool_call"] = args.allow_terminal_tool_call

            res = validator(
                record,
                max_tokens=args.max_tokens,
                tokenizer_dir=args.tokenizer_dir,
                strict_b12_tools=strict,
                **extra_kwargs,
            )
            if res.token_count is not None:
                token_counts.append(res.token_count)
            if res.ok:
                valid += 1
            else:
                invalid += 1
                print(f"line {line_no}: INVALID ({len(res.errors)} error(s)):", file=sys.stderr)
                for err in res.errors:
                    print(f"  - {err}", file=sys.stderr)

    tok_summary = ""
    if token_counts:
        avg_tok = sum(token_counts) / len(token_counts)
        tok_summary = f", tokens: avg={avg_tok:.1f}, max={max(token_counts)}"
    print(f"[{args.mode}] {args.jsonl_path}: {valid}/{total} valid, {invalid} invalid{tok_summary}")
    return 0 if invalid == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
