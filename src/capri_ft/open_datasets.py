"""Open-corpus streaming ingestion and mapping pipeline for Gemma 4 E4B SFT.

Streams high-signal public corpora from Hugging Face and maps them into the
canonical Gemma 4 / B-12 SFT JSONL schema:

    {
        "id": str,
        "source": str,
        "category": str,
        "tools": list[dict],
        "messages": list[dict],
    }

All outputs enforce ``think=False`` cleanliness (zero ``<think>`` or
``<|channel>`` residue), Gemma 4-compatible tool schemas, strict B-12
``run_command`` validation for shell trajectories, normalized user-turn
deduplication, optional ``capri_ft.leakage.LeakageGuard`` filtering, and
deterministic shuffling.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONTRACTS_PATH = Path(__file__).resolve().parents[2] / "contracts" / "b12_tools.json"
DEFAULT_WORKSPACE_CWD = "/home/user/workspace"

DEFAULT_TOOL_SYSTEM_PROMPT = (
    "You are a precise assistant with access to tools. "
    "Call tools with strictly valid JSON arguments when needed, and answer concisely."
)

BASH_CLI_SYSTEM_PROMPT = (
    "You are Capri running on the B-12 workspace runtime. "
    "Use `run_command` with a safe single-line shell command, explicit absolute `cwd`, "
    "and accurate `declared_effects`. Never invoke `sudo` or destructive commands via `run_command`."
)

UK_DIALOGUE_SYSTEM_PROMPT = (
    "Ти — корисний україномовний асистент. "
    "Відповідай природною українською мовою, точно й по суті, без зайвої води та шаблонних відмовок."
)

_FALLBACK_RUN_COMMAND_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_command",
        "description": (
            "Run one terminal line as a shell would (pipes, redirects, globs allowed); "
            "returns stdout, stderr and the exit code, bounded to 4 KB"
        ),
        "parameters": {
            "additionalProperties": False,
            "properties": {
                "command": {
                    "description": (
                        "One terminal line, exactly as typed in a shell: pipes, redirects, "
                        "globs and && are allowed. File names are relative to cwd: with "
                        "cwd=/x/app use grep -n 'def ' file.py, not app/file.py"
                    ),
                    "maxLength": 4096,
                    "minLength": 1,
                    "title": "Command",
                    "type": "string",
                },
                "cwd": {
                    "description": "Absolute working directory, e.g. /home/user",
                    "maxLength": 1024,
                    "minLength": 1,
                    "pattern": r"^/[^\x00-\x1f\x7f]*$",
                    "title": "Cwd",
                    "type": "string",
                },
                "declared_effects": {
                    "description": (
                        "What the command does, in words: e.g. read-only search, "
                        "writes a report file"
                    ),
                    "items": {"type": "string"},
                    "maxItems": 16,
                    "minItems": 1,
                    "title": "Declared Effects",
                    "type": "array",
                },
                "max_output_bytes": {
                    "default": 4096,
                    "maximum": 4096,
                    "minimum": 1,
                    "title": "Max Output Bytes",
                    "type": "integer",
                    "description": "Max 4096",
                },
            },
            "required": ["command", "cwd", "declared_effects"],
            "title": "CommandArgs",
            "type": "object",
        },
    },
}

_VALID_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,127}$")
_CWD_PATTERN_RE = re.compile(r"^/[^\x00-\x1f\x7f]*$")

_FORBIDDEN_MARKER_RE = re.compile(
    r"(?:<\s*/?\s*think\s*>|<\|think\|>|<\|\s*channel\b|<\s*channel\s*\|>|"
    r"<\|\s*thought\s*>|<\s*thought\s*\|>|<\|\s*call\s*>|<\s*call\s*\|>|"
    r"<\|\s*response\s*>|<\s*response\s*\|>|"
    r"<\|\s*tool_call\s*>|<\s*tool_call\s*\|>|"
    r"<\|\s*tool_response\s*>|<\s*tool_response\s*\|>)",
    re.IGNORECASE,
)

_TOOLS_TAG_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_TOOL_RESPONSE_TAG_RE = re.compile(
    r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL | re.IGNORECASE
)
_CODE_FENCE_RE = re.compile(r"^```(?:bash|sh|zsh|shell|console)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)

_PYTHON_TYPE_MAP: dict[str, str] = {
    "str": "string",
    "string": "string",
    "text": "string",
    "char": "string",
    "int": "integer",
    "integer": "integer",
    "long": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "numeric": "number",
    "decimal": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "tuple": "array",
    "set": "array",
    "sequence": "array",
    "dict": "object",
    "object": "object",
    "map": "object",
    "mapping": "object",
    "json": "object",
}

_VALID_JSON_TYPES = frozenset({"string", "integer", "number", "boolean", "array", "object"})
_UNSUPPORTED_SCHEMA_KEYS = frozenset({"anyOf", "oneOf", "allOf", "$ref", "$defs", "definitions"})

_CMD_PATH_PREFIX = r"(?:(?:/[^\s/'\";&|)]+)+/)?"

# Unsafe or destructive shell command patterns.
_UNSAFE_SHELL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Privilege escalation / account modification (including full paths, subshells, backticks)
    re.compile(
        rf"(?:^|[;&|(`{{\s'\"]){_CMD_PATH_PREFIX}(?:sudo|su|doas|pkexec|visudo|passwd|chpasswd)(?:$|[\s;&|)`}}'\"])",
        re.IGNORECASE,
    ),
    # Destructive recursive/force rm or rm on root/home/system paths
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}rm\s+[^;&|\n]*--no-preserve-root", re.IGNORECASE),
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}rm\s+[^;&|\n]*(?:-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r)", re.IGNORECASE),
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}rm\s+[^;&|\n]*(?:-r|-R|--recursive)\s+[^;&|\n]*(?:-f|--force)", re.IGNORECASE),
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}rm\s+[^;&|\n]*(?:-f|--force)\s+[^;&|\n]*(?:-r|-R|--recursive)", re.IGNORECASE),
    re.compile(
        rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}rm\s+[^;&|\n]*\s+(?:/\s*$|/\*|~|\$HOME|/(?:etc|usr|var|bin|sbin|lib|boot|dev|sys|proc)\b)",
        re.IGNORECASE,
    ),
    # Disk formatting / raw device writing
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}(?:mkfs(?:\.[a-z0-9]+)?|fdisk|sfdisk|parted|wipefs|sgdisk|shred)(?:$|\s)", re.IGNORECASE),
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}dd\s+[^;&|\n]*\b(?:if=|of=/dev/)", re.IGNORECASE),
    re.compile(r">\s*/dev/(?:sd[a-z]|nvme|hd[a-z]|vd[a-z]|loop|mem|kmem)", re.IGNORECASE),
    re.compile(r">\s*/etc/(?:passwd|shadow|sudoers|fstab|hosts)\b", re.IGNORECASE),
    # Power / init / kernel / mass process kill
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}(?:shutdown|reboot|poweroff|halt|killall|insmod|rmmod|modprobe)(?:$|\s)", re.IGNORECASE),
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}init\s+[06](?:$|\s)", re.IGNORECASE),
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}systemctl\s+(?:poweroff|reboot|halt|stop|disable|mask)\b", re.IGNORECASE),
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}kill\s+-9\s+(?:-1|1)(?:$|\s)", re.IGNORECASE),
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}sysctl\s+-w\b", re.IGNORECASE),
    # Fork bombs
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    # Pipe remote download directly into interpreter
    re.compile(r"\b(?:curl|wget)\b[^|]*\|\s*(?:sh|bash|zsh|dash|ksh|python3?|perl|ruby)\b", re.IGNORECASE),
    # Dangerous permission / ownership changes on system paths
    re.compile(
        rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}(?:chmod|chown)\s+[^;&|\n]*(?:-R|--recursive)[^;&|\n]*\s+/(?:\s*$|\*|(?:etc|usr|var|bin|lib|boot|sys|proc)\b)",
        re.IGNORECASE,
    ),
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}chmod\s+(?:-R\s+)?777\s+/", re.IGNORECASE),
    # Reverse shell primitives
    re.compile(rf"(?:^|[;&|(`\s]){_CMD_PATH_PREFIX}(?:nc|ncat|netcat)\s+[^;&|\n]*(?:-e|-c)\b", re.IGNORECASE),
    re.compile(r"/dev/tcp/"),
)

_ROBOTIC_AI_DISCLAIMER_RE = re.compile(
    r"(?:"
    r"як\s+(?:велика\s+)?(?:мовна\s+модель|модель\s+штучного\s+інтелекту|штучний\s+інтелект)|"
    r"я\s*(?:—|-|є|лише|просто)\s*(?:штучний\s+інтелект|мовна\s+модель|комп'ютерна\s+програма|нейромережа)|"
    r"я\s+не\s+маю\s+(?:почуттів|емоцій|особист(?:ої|их)\s+(?:думк|вподобан)|свідомості|доступу\s+до\s+інтернету)|"
    r"as\s+an\s+(?:ai|artificial\s+intelligence)(?:\s+language)?\s+model|"
    r"i\s+am\s+an?\s+(?:ai|artificial\s+intelligence)\s+(?:language\s+)?model|"
    r"i\s+(?:do\s+not|don't)\s+have\s+personal\s+(?:opinions|feelings|preferences)|"
    r"my\s+knowledge\s+cutoff"
    r")",
    re.IGNORECASE,
)

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁёІіЇїЄєҐґ]")
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_UKRAINIAN_ONLY_RE = re.compile(r"[ІіЇїЄєҐґ]")
_RUSSIAN_ONLY_RE = re.compile(r"[ЫыЭэЁёЪъ]")


@dataclass(slots=True)
class OpenMixConfig:
    """Target mix and source configuration for open-corpus SFT ingestion."""

    xlam_target: int = 3_500
    hermes_target: int = 2_500
    bash_cli_target: int = 2_500
    uk_aya_target: int = 1_000
    uk_oasst_target: int = 500

    xlam_repo: str = "Salesforce/xlam-function-calling-60k"
    xlam_config: str | None = None
    xlam_split: str = "train"

    hermes_repo: str = "NousResearch/hermes-function-calling-v1"
    hermes_config: str | None = "func_calling"
    hermes_split: str = "train"

    bash_cli_repo: str = "westenfelder/NL2SH-ALFA"
    bash_cli_config: str | None = "train"
    bash_cli_split: str = "train"

    uk_aya_repo: str = "CohereLabs/aya_dataset"
    uk_aya_config: str | None = None
    uk_aya_split: str = "train"

    uk_oasst_repo: str = "OpenAssistant/oasst2"
    uk_oasst_config: str | None = None
    uk_oasst_split: str = "train"

    seed: int = 42
    default_cwd: str = DEFAULT_WORKSPACE_CWD
    max_uk_reply_chars: int = 900
    max_scan_per_source: int = 250_000
    use_leakage_guard: bool = True
    evals_root: Path | None = None
    contracts_path: Path | None = None

    @property
    def uk_max_chars(self) -> int:
        """Backward-compatible alias for `max_uk_reply_chars`."""
        return self.max_uk_reply_chars

    @property
    def total_target(self) -> int:
        return (
            self.xlam_target
            + self.hermes_target
            + self.bash_cli_target
            + self.uk_aya_target
            + self.uk_oasst_target
        )

    @classmethod
    def from_preset(cls, preset: str, seed: int = 42, **overrides: Any) -> OpenMixConfig:
        key = preset.strip().lower()
        if key == "smoke":
            params: dict[str, Any] = {
                "xlam_target": 100,
                "hermes_target": 80,
                "bash_cli_target": 60,
                "uk_aya_target": 35,
                "uk_oasst_target": 25,
                "seed": seed,
            }
        elif key == "full":
            params = {
                "xlam_target": 3_500,
                "hermes_target": 2_500,
                "bash_cli_target": 2_500,
                "uk_aya_target": 1_000,
                "uk_oasst_target": 500,
                "seed": seed,
            }
        else:
            raise ValueError(f"Unknown preset: {preset!r}. Expected 'smoke' or 'full'.")
        params.update(overrides)
        return cls(**params)


@dataclass(slots=True)
class PipelineStats:
    """Counters summarizing an open-corpus ingestion run."""

    per_bucket: dict[str, int] = field(default_factory=dict)
    scanned: int = 0
    skipped_invalid: int = 0
    skipped_duplicate: int = 0
    skipped_leakage: int = 0
    total_written: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "per_bucket": dict(self.per_bucket),
            "scanned": self.scanned,
            "skipped_invalid": self.skipped_invalid,
            "skipped_duplicate": self.skipped_duplicate,
            "skipped_leakage": self.skipped_leakage,
            "total_written": self.total_written,
        }


def contains_forbidden_markers(text: str) -> bool:
    """Return True if text contains `<think>`, `<|channel>`, or raw Gemma 4 control tags."""
    if not isinstance(text, str) or not text:
        return False
    return _FORBIDDEN_MARKER_RE.search(text) is not None


def _has_any_forbidden_marker(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> bool:
    for msg in messages:
        if contains_forbidden_markers(msg.get("content", "")):
            return True
        for call in msg.get("tool_calls", []):
            fn = call.get("function", {})
            if contains_forbidden_markers(fn.get("name", "")):
                return True
            try:
                args_str = json.dumps(fn.get("arguments", {}), ensure_ascii=False)
            except (TypeError, ValueError):
                return True
            if contains_forbidden_markers(args_str):
                return True
    try:
        if tools and contains_forbidden_markers(json.dumps(tools, ensure_ascii=False)):
            return True
    except (TypeError, ValueError):
        return True
    return False


def load_b12_run_command_tool(contracts_path: Path | None = None) -> dict[str, Any]:
    """Load the exact B-12 `run_command` tool schema from `contracts/b12_tools.json`."""
    path = contracts_path if contracts_path is not None else DEFAULT_CONTRACTS_PATH
    if not path.exists():
        if contracts_path is not None:
            raise FileNotFoundError(f"B-12 tools contract not found: {path}")
        return copy.deepcopy(_FALLBACK_RUN_COMMAND_TOOL)

    raw_tools = json.loads(path.read_text(encoding="utf-8"))
    for entry in raw_tools:
        if isinstance(entry, dict) and entry.get("name") == "run_command":
            schema = entry.get("schema")
            if isinstance(schema, dict):
                return copy.deepcopy(schema)
    raise KeyError(f"`run_command` schema not found in {path}")


def _parse_type_string(raw_type: str) -> tuple[str | None, bool, str | None]:
    """Parse Python/xLAM type strings into (json_schema_type, is_optional, array_item_type)."""
    text = raw_type.strip()
    is_optional = False
    lower = text.lower()
    if "optional" in lower:
        is_optional = True
        text = re.sub(r",?\s*optional\b", "", text, flags=re.IGNORECASE).strip()
        opt_match = re.fullmatch(r"optional\[(.+)\]", text, flags=re.IGNORECASE)
        if opt_match:
            text = opt_match.group(1).strip()

    # Handle generic container types like List[str], Dict[str, Any]
    generic_match = re.fullmatch(r"([A-Za-z_]+)\[(.+)\]", text)
    if generic_match:
        outer = generic_match.group(1).strip().lower()
        inner = generic_match.group(2).strip()
        mapped_outer = _PYTHON_TYPE_MAP.get(outer)
        if mapped_outer == "array":
            inner_type, _, _ = _parse_type_string(inner.split(",")[0])
            return "array", is_optional, inner_type or "string"
        if mapped_outer == "object":
            return "object", is_optional, None
        return mapped_outer, is_optional, None

    # Handle "list of str" / "array of integer"
    of_match = re.fullmatch(r"(?:list|array|set|tuple)\s+of\s+([A-Za-z_]+)", text, flags=re.IGNORECASE)
    if of_match:
        inner_type = _PYTHON_TYPE_MAP.get(of_match.group(1).lower(), "string")
        return "array", is_optional, inner_type

    mapped = _PYTHON_TYPE_MAP.get(text.lower())
    return mapped, is_optional, None


def _normalize_schema_node(node: Any) -> dict[str, Any] | None:
    """Normalize a JSON Schema property node for Gemma 4 template compatibility.

    - Converts simple nullable ``anyOf``/``oneOf`` (``[T, {"type": "null"}]``) into ``T``.
    - Rejects unresolvable ``$ref``/``$defs``/``allOf`` or multi-type unions by returning ``None``.
    """
    if not isinstance(node, dict):
        return None

    if "$ref" in node or "$defs" in node or "definitions" in node or "allOf" in node:
        return None

    # Handle nullable anyOf / oneOf wrappers
    for union_key in ("anyOf", "oneOf"):
        if union_key in node:
            variants = node[union_key]
            if not isinstance(variants, list) or not variants:
                return None
            non_null = [
                v for v in variants if not (isinstance(v, dict) and v.get("type") == "null")
            ]
            if len(non_null) != 1:
                return None
            merged = dict(non_null[0]) if isinstance(non_null[0], dict) else None
            if merged is None:
                return None
            for meta_key in ("description", "default", "title", "enum"):
                if meta_key in node and meta_key not in merged:
                    merged[meta_key] = node[meta_key]
            return _normalize_schema_node(merged)

    raw_type = node.get("type")
    item_hint: str | None = None

    if isinstance(raw_type, list):
        non_null_types = [t for t in raw_type if isinstance(t, str) and t.lower() != "null"]
        if len(non_null_types) != 1:
            return None
        raw_type = non_null_types[0]

    if isinstance(raw_type, str):
        norm_type, _, item_hint = _parse_type_string(raw_type)
    elif raw_type is None:
        if "properties" in node:
            norm_type = "object"
        elif "items" in node:
            norm_type = "array"
        elif "enum" in node and isinstance(node["enum"], list) and node["enum"]:
            sample = node["enum"][0]
            if isinstance(sample, bool):
                norm_type = "boolean"
            elif isinstance(sample, int):
                norm_type = "integer"
            elif isinstance(sample, float):
                norm_type = "number"
            else:
                norm_type = "string"
        else:
            norm_type = "string"
    else:
        return None

    if norm_type not in _VALID_JSON_TYPES:
        return None

    out: dict[str, Any] = {"type": norm_type}
    if isinstance(node.get("description"), str) and node["description"].strip():
        out["description"] = node["description"].strip()
    if isinstance(node.get("title"), str) and node["title"].strip():
        out["title"] = node["title"].strip()
    if "enum" in node and isinstance(node["enum"], list) and node["enum"]:
        out["enum"] = list(node["enum"])
    if "default" in node and node["default"] is not None:
        out["default"] = node["default"]

    # Preserve standard scalar constraints when valid
    for num_key in ("minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"):
        val = node.get(num_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[num_key] = val
    if isinstance(node.get("pattern"), str):
        out["pattern"] = node["pattern"]

    if norm_type == "array":
        raw_items = node.get("items")
        if raw_items is not None:
            norm_items = _normalize_schema_node(raw_items)
            if norm_items is None:
                return None
            out["items"] = norm_items
        elif item_hint is not None:
            out["items"] = {"type": item_hint}

    if norm_type == "object":
        raw_props = node.get("properties")
        if raw_props is not None:
            if not isinstance(raw_props, dict):
                return None
            clean_props: dict[str, Any] = {}
            for prop_name, prop_schema in raw_props.items():
                if not isinstance(prop_name, str) or not prop_name:
                    return None
                norm_prop = _normalize_schema_node(prop_schema)
                if norm_prop is None:
                    return None
                clean_props[prop_name] = norm_prop
            out["properties"] = clean_props
            raw_req = node.get("required")
            if isinstance(raw_req, list):
                out["required"] = [
                    r for r in dict.fromkeys(raw_req) if isinstance(r, str) and r in clean_props
                ]
        if isinstance(node.get("additionalProperties"), bool):
            out["additionalProperties"] = node["additionalProperties"]

    # Double-check no unsupported keys leaked into output
    if any(k in _UNSUPPORTED_SCHEMA_KEYS for k in out):
        return None
    return out


def normalize_tool_schema(raw_tool: Any) -> dict[str, Any] | None:
    """Normalize a raw HF tool definition into canonical OpenAI/Gemma 4 format.

    Accepts both OpenAI-wrapped ``{"type": "function", "function": {...}}`` and
    unwrapped xLAM dicts ``{"name": ..., "description": ..., "parameters": {...}}``.
    Returns ``None`` if malformed or containing unsupported schema keywords.
    """
    if not isinstance(raw_tool, dict):
        return None

    if "function" in raw_tool and isinstance(raw_tool["function"], dict):
        fn_raw = raw_tool["function"]
    else:
        fn_raw = raw_tool

    name = fn_raw.get("name")
    if not isinstance(name, str) or not _VALID_TOOL_NAME_RE.match(name.strip()):
        return None
    name = name.strip()

    description = fn_raw.get("description", "")
    if not isinstance(description, str):
        description = str(description)
    description = description.strip()

    raw_params = fn_raw.get("parameters")
    if raw_params is None:
        raw_params = {"type": "object", "properties": {}, "required": []}
    if not isinstance(raw_params, dict):
        return None

    if any(k in raw_params for k in _UNSUPPORTED_SCHEMA_KEYS):
        return None

    # Detect standard JSON Schema object vs flat xLAM parameter dict
    is_standard_object = (
        raw_params.get("type") == "object"
        or "properties" in raw_params
        or (not raw_params)
    )

    clean_props: dict[str, Any] = {}
    required: list[str] = []

    if is_standard_object:
        props_in = raw_params.get("properties", {})
        if not isinstance(props_in, dict):
            return None
        for prop_name, prop_schema in props_in.items():
            if not isinstance(prop_name, str) or not prop_name:
                return None
            norm_prop = _normalize_schema_node(prop_schema)
            if norm_prop is None:
                return None
            clean_props[prop_name] = norm_prop

        raw_req = raw_params.get("required", [])
        if raw_req is None:
            raw_req = []
        if not isinstance(raw_req, list):
            return None
        required = [r for r in dict.fromkeys(raw_req) if isinstance(r, str) and r in clean_props]
    else:
        # Flat xLAM format: {"city": {"type": "str", "description": "...", "default": ...}}
        for prop_name, prop_schema in raw_params.items():
            if not isinstance(prop_name, str) or not prop_name or not isinstance(prop_schema, dict):
                return None
            raw_type_str = prop_schema.get("type", "string")
            is_opt = False
            if isinstance(raw_type_str, str):
                _, is_opt, _ = _parse_type_string(raw_type_str)
            if "default" in prop_schema and prop_schema["default"] is not None:
                is_opt = True
            norm_prop = _normalize_schema_node(prop_schema)
            if norm_prop is None:
                return None
            clean_props[prop_name] = norm_prop
            if not is_opt:
                required.append(prop_name)

    parameters: dict[str, Any] = {
        "type": "object",
        "properties": clean_props,
        "required": required,
    }
    if isinstance(raw_params.get("additionalProperties"), bool):
        parameters["additionalProperties"] = raw_params["additionalProperties"]

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def _parse_json_field(value: Any) -> Any | None:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None
    return value


def _parse_arguments_dict(raw_args: Any) -> dict[str, Any] | None:
    if raw_args is None:
        return {}
    if isinstance(raw_args, str):
        raw_args = raw_args.strip()
        if not raw_args:
            return {}
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        raw_args = parsed
    if isinstance(raw_args, dict):
        # Verify strictly finite JSON serializability (no NaN/Infinity)
        try:
            json.dumps(raw_args, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return None
        return raw_args
    return None


def _make_record_id(prefix: str, payload: str) -> str:
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def map_xlam_record(
    record: dict[str, Any],
    *,
    source: str = "Salesforce/xlam-function-calling-60k",
    system_prompt: str = DEFAULT_TOOL_SYSTEM_PROMPT,
) -> dict[str, Any] | None:
    """Map one `Salesforce/xlam-function-calling-60k` row into canonical SFT format."""
    query = record.get("query")
    if not isinstance(query, str) or not query.strip():
        return None
    query = query.strip()
    if contains_forbidden_markers(query):
        return None

    raw_tools = _parse_json_field(record.get("tools"))
    if not isinstance(raw_tools, list) or not raw_tools:
        return None

    tools: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for raw_tool in raw_tools:
        norm = normalize_tool_schema(raw_tool)
        if norm is None:
            return None
        name = norm["function"]["name"]
        if name in seen_names:
            return None
        seen_names.add(name)
        tools.append(norm)

    raw_answers = _parse_json_field(record.get("answers"))
    if not isinstance(raw_answers, list) or not raw_answers:
        return None

    tool_calls: list[dict[str, Any]] = []
    for idx, ans in enumerate(raw_answers, start=1):
        if not isinstance(ans, dict):
            return None
        fn_name = ans.get("name")
        if not isinstance(fn_name, str) or fn_name not in seen_names:
            return None
        args_dict = _parse_arguments_dict(ans.get("arguments"))
        if args_dict is None:
            return None
        tool_calls.append(
            {
                "id": f"call_{idx}",
                "type": "function",
                "function": {"name": fn_name, "arguments": args_dict},
            }
        )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
        {"role": "assistant", "content": "", "tool_calls": tool_calls},
    ]

    if _has_any_forbidden_marker(messages, tools):
        return None

    rec_id = _make_record_id("xlam", f"{source}\n{query}\n{json.dumps(tool_calls, sort_keys=True)}")
    return {
        "id": rec_id,
        "source": source,
        "category": "tool_calling",
        "tools": tools,
        "messages": messages,
    }


def _extract_tools_from_hermes_block(raw_block: str) -> list[dict[str, Any]] | None:
    """Parse JSON array or newline-delimited JSON tool definitions from `<tools>...</tools>`."""
    text = raw_block.strip()
    if not text:
        return []

    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    raw_items: list[Any] = []
    if isinstance(parsed, list):
        raw_items = parsed
    elif isinstance(parsed, dict):
        raw_items = [parsed]
    else:
        # Try JSONL / concatenated JSON objects
        decoder = json.JSONDecoder()
        pos = 0
        length = len(text)
        while pos < length:
            while pos < length and text[pos].isspace():
                pos += 1
            if pos >= length:
                break
            try:
                obj, end = decoder.raw_decode(text, pos)
            except json.JSONDecodeError:
                return None
            raw_items.append(obj)
            pos = end

    tools: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in raw_items:
        norm = normalize_tool_schema(item)
        if norm is None:
            return None
        name = norm["function"]["name"]
        if name in seen_names:
            return None
        seen_names.add(name)
        tools.append(norm)
    return tools


def _parse_hermes_tool_calls(
    text: str,
    *,
    allowed_names: set[str],
    call_counter: int,
) -> tuple[str, list[dict[str, Any]], int] | None:
    """Extract `<tool_call>...</tool_call>` blocks into canonical OpenAI/Gemma 4 `tool_calls`."""
    matches = list(_TOOL_CALL_TAG_RE.finditer(text))
    if not matches:
        if "<tool_call" in text.lower() or "</tool_call" in text.lower():
            return None
        return text.strip(), [], call_counter

    calls: list[dict[str, Any]] = []
    for match in matches:
        payload_str = match.group(1).strip()
        try:
            payload = json.loads(payload_str)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        fn_name = payload.get("name")
        if not isinstance(fn_name, str) or not _VALID_TOOL_NAME_RE.match(fn_name.strip()):
            return None
        fn_name = fn_name.strip()
        if allowed_names and fn_name not in allowed_names:
            return None
        args_dict = _parse_arguments_dict(payload.get("arguments"))
        if args_dict is None:
            return None
        call_counter += 1
        calls.append(
            {
                "id": f"call_{call_counter}",
                "type": "function",
                "function": {"name": fn_name, "arguments": args_dict},
            }
        )

    remaining = _TOOL_CALL_TAG_RE.sub("", text).strip()
    if "<tool_call" in remaining.lower() or "</tool_call" in remaining.lower():
        return None
    return remaining, calls, call_counter


def _parse_hermes_tool_responses(
    text: str,
    pending: list[tuple[str, str]],
) -> list[dict[str, Any]] | None:
    """Extract `<tool_response>...</tool_response>` blocks into canonical `role: 'tool'` messages."""
    matches = list(_TOOL_RESPONSE_TAG_RE.finditer(text))
    blocks = [m.group(1).strip() for m in matches] if matches else [text.strip()]
    if not blocks or any(not b for b in blocks):
        return None

    tool_messages: list[dict[str, Any]] = []
    for block in blocks:
        if not pending:
            return None
        resp_name: str | None = None
        content_str = block
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            parsed = None

        if isinstance(parsed, dict) and "content" in parsed:
            if isinstance(parsed.get("name"), str) and parsed["name"].strip():
                resp_name = parsed["name"].strip()
            raw_content = parsed["content"]
            content_str = (
                raw_content
                if isinstance(raw_content, str)
                else json.dumps(raw_content, ensure_ascii=False)
            )
        elif isinstance(parsed, dict) and isinstance(parsed.get("name"), str):
            resp_name = parsed["name"].strip()
            content_str = json.dumps(parsed, ensure_ascii=False)

        matched_idx: int | None = None
        if resp_name is not None:
            for i, (_, pending_name) in enumerate(pending):
                if pending_name == resp_name:
                    matched_idx = i
                    break
        else:
            matched_idx = 0

        if matched_idx is None:
            return None

        call_id, call_name = pending.pop(matched_idx)
        tool_messages.append(
            {
                "role": "tool",
                "tool_name": call_name,
                "name": call_name,
                "tool_call_id": call_id,
                "content": content_str,
            }
        )

    return tool_messages


def map_hermes_record(
    record: dict[str, Any],
    *,
    source: str = "NousResearch/hermes-function-calling-v1",
    system_prompt: str = DEFAULT_TOOL_SYSTEM_PROMPT,
) -> dict[str, Any] | None:
    """Map one `NousResearch/hermes-function-calling-v1` ShareGPT conversation."""
    convs = record.get("conversations") or record.get("messages")
    if not isinstance(convs, list) or len(convs) < 2:
        return None

    tools: list[dict[str, Any]] = []
    if record.get("tools"):
        raw_top_tools = _parse_json_field(record["tools"])
        if not isinstance(raw_top_tools, list):
            return None
        for item in raw_top_tools:
            norm = normalize_tool_schema(item)
            if norm is None:
                return None
            tools.append(norm)

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    pending: list[tuple[str, str]] = []
    call_counter = 0
    saw_user = False
    saw_assistant = False
    saw_tool_call = False

    allowed_names: set[str] = {t["function"]["name"] for t in tools}

    for turn in convs:
        if not isinstance(turn, dict):
            return None
        raw_role = str(turn.get("from", turn.get("role", ""))).strip().lower()
        raw_val = turn.get("value", turn.get("content", ""))
        if not isinstance(raw_val, str):
            return None
        if contains_forbidden_markers(raw_val):
            return None

        if raw_role == "system":
            if not tools:
                for tag_match in _TOOLS_TAG_RE.finditer(raw_val):
                    block = tag_match.group(1).strip()
                    if not block:
                        continue
                    extracted = _extract_tools_from_hermes_block(block)
                    if extracted is None:
                        return None
                    if extracted:
                        tools = extracted
                        allowed_names = {t["function"]["name"] for t in tools}
                        break
            continue

        if raw_role in {"human", "user"}:
            # Some Hermes rows wrap <tool_response> inside a human turn
            if _TOOL_RESPONSE_TAG_RE.search(raw_val):
                tool_msgs = _parse_hermes_tool_responses(raw_val, pending)
                if tool_msgs is None:
                    return None
                messages.extend(tool_msgs)
                continue
            if pending:
                return None
            text = raw_val.strip()
            if not text:
                return None
            messages.append({"role": "user", "content": text})
            saw_user = True
            continue

        if raw_role in {"gpt", "assistant"}:
            if pending or not saw_user:
                return None
            parsed_turn = _parse_hermes_tool_calls(
                raw_val, allowed_names=allowed_names, call_counter=call_counter
            )
            if parsed_turn is None:
                return None
            content_text, calls, call_counter = parsed_turn
            if calls:
                saw_tool_call = True
                for call in calls:
                    pending.append((call["id"], call["function"]["name"]))
                messages.append(
                    {"role": "assistant", "content": content_text, "tool_calls": calls}
                )
            else:
                if not content_text:
                    return None
                messages.append({"role": "assistant", "content": content_text})
            saw_assistant = True
            continue

        if raw_role in {"tool", "function_response", "observation"}:
            tool_msgs = _parse_hermes_tool_responses(raw_val, pending)
            if tool_msgs is None:
                return None
            messages.extend(tool_msgs)
            continue

        return None

    # Must have valid user & assistant turns, at least one tool call with tools declared,
    # and cannot end on a dangling tool message without an assistant turn
    if not saw_user or not saw_assistant or not tools or not saw_tool_call:
        return None
    if messages[-1]["role"] != "assistant":
        return None
    if pending and not (len(messages) == 3 and bool(messages[-1].get("tool_calls"))):
        return None
    if _has_any_forbidden_marker(messages, tools):
        return None

    rec_id = _make_record_id(
        "hermes",
        f"{source}\n{json.dumps(messages, ensure_ascii=False, sort_keys=True)}",
    )
    return {
        "id": rec_id,
        "source": source,
        "category": "tool_calling",
        "tools": tools,
        "messages": messages,
    }


def is_unsafe_shell_command(command: str) -> bool:
    """Return True if a shell command is destructive, privileged, or multiline."""
    if not isinstance(command, str):
        return True
    cmd = command.strip()
    if not cmd or len(cmd) > 4096:
        return True
    if any(ch in cmd for ch in ("\x00", "\n", "\r")):
        return True
    if contains_forbidden_markers(cmd):
        return True
    return any(pattern.search(cmd) is not None for pattern in _UNSAFE_SHELL_PATTERNS)


def _strip_shell_fences(raw_cmd: str) -> str:
    text = raw_cmd.strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    elif len(text) >= 2 and text.startswith("`") and text.endswith("`") and "\n" not in text:
        text = text[1:-1].strip()
    # Strip leading shell prompt "$ " if dataset includes it
    if text.startswith("$ "):
        text = text[2:].strip()
    return text


def _infer_declared_effects(command: str) -> list[str]:
    """Infer concise, accurate `declared_effects` for B-12's `run_command` tool."""
    effects: list[str] = []
    lower = command.lower()

    if re.search(r"(?:^|[^0-9&])>>?\s*[^\s&]", command) or re.search(r"\btee\b", lower):
        effects.append("writes command output to file in workspace")
    if re.search(r"(?:^|[;&|(\s])(?:mkdir|touch|cp|mv|ln|install)\b", lower):
        effects.append("creates or modifies files in workspace")
    if re.search(r"(?:^|[;&|(\s])rm\b", lower):
        effects.append("deletes specified workspace files")
    if re.search(r"(?:^|[;&|(\s])sed\s+[^;&|]*-i\b", lower):
        effects.append("edits file contents in place")
    if re.search(r"(?:^|[;&|(\s])(?:tar|zip|unzip|gzip|gunzip)\b", lower):
        effects.append("archives or extracts files in workspace")
    if re.search(r"(?:^|[;&|(\s])(?:chmod|chown)\b", lower):
        effects.append("updates file permissions in workspace")

    if not effects:
        if re.search(r"(?:^|[;&|(\s])(?:grep|egrep|fgrep|rg|ack|ag|find|locate)\b", lower):
            effects.append("read-only search in workspace")
        elif re.search(r"(?:^|[;&|(\s])(?:ls|tree|du|df|stat|file|pwd)\b", lower):
            effects.append("read-only directory and file inspection")
        elif re.search(r"(?:^|[;&|(\s])(?:cat|head|tail|less|wc|sort|uniq|cut|awk|sed|diff|tr)\b", lower):
            effects.append("read-only text processing")
        else:
            effects.append("read-only workspace command")

    return effects[:16]


def map_bash_cli_record(
    record: dict[str, Any],
    *,
    source: str = "westenfelder/NL2SH-ALFA",
    cwd: str = DEFAULT_WORKSPACE_CWD,
    contracts_path: Path | None = None,
    system_prompt: str = BASH_CLI_SYSTEM_PROMPT,
) -> dict[str, Any] | None:
    """Map one NL-to-Bash row directly onto B-12's `run_command` tool schema."""
    if not isinstance(cwd, str) or not (1 <= len(cwd) <= 1024) or not _CWD_PATTERN_RE.match(cwd):
        raise ValueError(f"Invalid B-12 cwd: {cwd!r}")

    prompt: str | None = None
    for key in ("nl", "prompt", "instruction", "query", "input", "question", "description"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            prompt = val.strip()
            break

    raw_cmd: str | None = None
    for key in ("bash", "cmd", "command", "invocation", "output", "response", "shell"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            raw_cmd = val
            break

    if prompt is None or raw_cmd is None:
        return None
    if contains_forbidden_markers(prompt):
        return None

    command = _strip_shell_fences(raw_cmd)
    if is_unsafe_shell_command(command):
        return None

    declared_effects = _infer_declared_effects(command)
    if not (1 <= len(declared_effects) <= 16):
        return None

    run_command_tool = load_b12_run_command_tool(contracts_path)
    arguments = {
        "command": command,
        "cwd": cwd,
        "declared_effects": declared_effects,
    }
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "run_command", "arguments": arguments},
        }
    ]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "", "tool_calls": tool_calls},
    ]

    if _has_any_forbidden_marker(messages, [run_command_tool]):
        return None

    rec_id = _make_record_id("bash", f"{source}\n{prompt}\n{command}")
    return {
        "id": rec_id,
        "source": source,
        "category": "bash_cli",
        "tools": [run_command_tool],
        "messages": messages,
    }


def _is_clean_ukrainian(text: str) -> bool:
    """Verify text is predominantly Cyrillic and free of Russian-only script contamination."""
    letters = _LETTER_RE.findall(text)
    if not letters:
        return False
    cyrillic = _CYRILLIC_RE.findall(text)
    if len(cyrillic) / len(letters) < 0.30:
        return False
    # Reject Russian-only letters when no Ukrainian-specific letters are present
    return not (_RUSSIAN_ONLY_RE.search(text) and not _UKRAINIAN_ONLY_RE.search(text))


def map_uk_dialogue_record(
    record: dict[str, Any],
    *,
    source: str = "CohereLabs/aya_dataset",
    max_chars: int = 2_500,
    max_uk_reply_chars: int = 900,
    system_prompt: str = UK_DIALOGUE_SYSTEM_PROMPT,
) -> dict[str, Any] | None:
    """Map a Ukrainian instruction/dialogue record (Aya or paired OASST2) to canonical format."""
    # Language filtering when metadata is present
    if (
        record.get("language_code") is not None
        and str(record["language_code"]).strip().lower() not in {"ukr", "uk"}
    ):
        return None
    if record.get("lang") is not None and str(record["lang"]).strip().lower() not in {"uk", "ukr"}:
        return None

    user_text: str | None = None
    for key in ("inputs", "prompt", "user", "instruction", "question"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            user_text = val.strip()
            break

    assistant_text: str | None = None
    for key in ("targets", "response", "assistant", "output", "answer"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            assistant_text = val.strip()
            break

    if user_text is None or assistant_text is None:
        return None
    if len(user_text) < 4 or len(user_text) > max_chars:
        return None
    if len(assistant_text) < 10 or len(assistant_text) > max_uk_reply_chars:
        return None
    if contains_forbidden_markers(user_text) or contains_forbidden_markers(assistant_text):
        return None
    if _ROBOTIC_AI_DISCLAIMER_RE.search(assistant_text):
        return None
    if not _is_clean_ukrainian(assistant_text):
        return None

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]

    rec_id = _make_record_id("uk", f"{source}\n{user_text}\n{assistant_text}")
    return {
        "id": rec_id,
        "source": source,
        "category": "uk_dialogue",
        "tools": [],
        "messages": messages,
    }


def extract_oasst2_uk_pairs(
    records: Iterable[dict[str, Any]],
    *,
    max_rows: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Pair Ukrainian `prompter` messages with their top-ranked `assistant` reply from OASST2."""
    prompters: dict[str, str] = {}
    best_replies: dict[str, tuple[int, str]] = {}

    for idx, row in enumerate(records):
        if max_rows is not None and idx >= max_rows:
            break
        if not isinstance(row, dict):
            continue
        if str(row.get("lang", "")).strip().lower() != "uk":
            continue
        if row.get("deleted") is True or row.get("review_result") is False:
            continue
        text = row.get("text")
        msg_id = row.get("message_id")
        role = str(row.get("role", "")).strip().lower()
        if not isinstance(text, str) or not text.strip() or not isinstance(msg_id, str):
            continue

        if role == "prompter":
            prompters[msg_id] = text.strip()
        elif role == "assistant":
            parent_id = row.get("parent_id")
            if not isinstance(parent_id, str) or not parent_id:
                continue
            raw_rank = row.get("rank")
            rank = int(raw_rank) if isinstance(raw_rank, (int, float)) else 999
            prev = best_replies.get(parent_id)
            if prev is None or rank < prev[0]:
                best_replies[parent_id] = (rank, text.strip())

    for msg_id, prompt_text in prompters.items():
        reply = best_replies.get(msg_id)
        if reply is not None:
            yield {"lang": "uk", "prompt": prompt_text, "response": reply[1]}


def normalize_for_dedup(text: str) -> str:
    """Normalize text for deterministic user-turn deduplication."""
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def user_turn_hash(messages: list[dict[str, Any]]) -> str:
    """Compute SHA-256 hash of all normalized user turns in a canonical message list."""
    user_parts = [
        normalize_for_dedup(m.get("content", ""))
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    joined = "\n".join(user_parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def load_leakage_guard(
    guard: Any = None,
    *,
    enabled: bool = True,
    evals_root: Path | None = None,
) -> Any | None:
    """Return an explicit guard or fail-closed instantiate `capri_ft.leakage.LeakageGuard`.

    When ``enabled=True`` and no explicit ``guard`` is provided, raises ``RuntimeError``
    if ``LeakageGuard`` cannot be imported or ``evals_root`` cannot be loaded.
    """
    if guard is not None:
        return guard
    if not enabled:
        return None

    try:
        from capri_ft.leakage import DEFAULT_EVALS_ROOT, LeakageGuard
    except Exception as exc:
        raise RuntimeError(
            "LeakageGuard is enabled (use_leakage_guard=True) but `capri_ft.leakage.LeakageGuard` "
            "could not be imported. Pass `--no-leakage-guard` / `use_leakage_guard=False` to opt out."
        ) from exc

    resolved_root = Path(evals_root) if evals_root is not None else DEFAULT_EVALS_ROOT
    if not resolved_root.is_dir():
        raise RuntimeError(
            f"LeakageGuard is enabled (use_leakage_guard=True) but evals_root is missing: {resolved_root}. "
            "Pass a valid `--evals-root` path or explicitly opt out with `--no-leakage-guard`."
        )

    try:
        if hasattr(LeakageGuard, "from_b12_evals"):
            return LeakageGuard.from_b12_evals(resolved_root)
        return LeakageGuard()  # type: ignore[call-arg]
    except Exception as exc:
        raise RuntimeError(
            f"LeakageGuard is enabled (use_leakage_guard=True) but failed to load B-12 evals from "
            f"{resolved_root}: {exc}. Pass a valid `--evals-root` or `--no-leakage-guard` to opt out."
        ) from exc


def _record_text_for_guard(record: dict[str, Any]) -> str:
    parts: list[str] = []
    for msg in record.get("messages", []):
        if isinstance(msg, dict) and isinstance(msg.get("content"), str) and msg["content"]:
            parts.append(msg["content"])
        for call in msg.get("tool_calls", []):
            fn = call.get("function", {})
            parts.append(json.dumps(fn, ensure_ascii=False))
    return "\n".join(parts)


def is_blocked_by_leakage_guard(record: dict[str, Any], guard: Any) -> bool:
    """Evaluate a canonical record against an optional `LeakageGuard` instance."""
    if guard is None:
        return False

    def _interpret_check_result(result: Any) -> bool:
        if isinstance(result, bool):
            return result
        if isinstance(result, tuple) and result:
            return bool(result[0])
        for attr in ("leaked", "is_leaked", "blocked"):
            if hasattr(result, attr):
                return bool(getattr(result, attr))
        for attr in ("clean", "passed", "ok", "allowed"):
            if hasattr(result, attr):
                return not bool(getattr(result, attr))
        return bool(result)

    for method_name in ("is_leaked", "check_record", "check_example", "check"):
        method = getattr(guard, method_name, None)
        if callable(method):
            try:
                res = method(record)
            except TypeError:
                res = method(_record_text_for_guard(record))
            return _interpret_check_result(res)

    allows = getattr(guard, "allows", None)
    if callable(allows):
        try:
            return not bool(allows(record))
        except TypeError:
            return not bool(allows(_record_text_for_guard(record)))

    if callable(guard):
        try:
            return _interpret_check_result(guard(record))
        except TypeError:
            return _interpret_check_result(guard(_record_text_for_guard(record)))

    return False


def _stream_hf_dataset(
    repo: str,
    config_name: str | None = None,
    split: str = "train",
) -> Iterator[dict[str, Any]]:
    """Lazily import `datasets` and stream rows from Hugging Face Hub."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if config_name:
        ds = load_dataset(repo, config_name, **kwargs)
    else:
        ds = load_dataset(repo, **kwargs)
    return iter(ds)


def _collect_bucket(
    *,
    bucket_name: str,
    target: int,
    stream: Iterable[dict[str, Any]],
    mapper: Callable[[dict[str, Any]], dict[str, Any] | None],
    seen_hashes: set[str],
    guard: Any,
    max_scan: int,
    stats: PipelineStats,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    if target <= 0:
        stats.per_bucket[bucket_name] = 0
        return collected

    scanned_here = 0
    for raw_row in stream:
        if len(collected) >= target or scanned_here >= max_scan:
            break
        scanned_here += 1
        stats.scanned += 1

        mapped = mapper(raw_row)
        if mapped is None:
            stats.skipped_invalid += 1
            continue

        h = user_turn_hash(mapped["messages"])
        if h in seen_hashes:
            stats.skipped_duplicate += 1
            continue

        if is_blocked_by_leakage_guard(mapped, guard):
            stats.skipped_leakage += 1
            continue

        seen_hashes.add(h)
        collected.append(mapped)

    stats.per_bucket[bucket_name] = len(collected)
    return collected


def build_open_dataset(
    config: OpenMixConfig,
    *,
    out_path: Path,
    dataset_loader: Callable[[str, str | None, str], Iterable[dict[str, Any]]] | None = None,
    leakage_guard: Any = None,
) -> PipelineStats:
    """Stream, map, sanitize, deduplicate, filter, shuffle, and write open SFT JSONL."""
    loader = dataset_loader if dataset_loader is not None else _stream_hf_dataset
    guard = load_leakage_guard(
        leakage_guard,
        enabled=config.use_leakage_guard,
        evals_root=config.evals_root,
    )
    stats = PipelineStats()
    seen_hashes: set[str] = set()
    all_records: list[dict[str, Any]] = []

    # 1. xLAM function calling (gracefully fall back to Hermes if gated & unauthenticated)
    hermes_target = config.hermes_target
    if config.xlam_target > 0:
        try:
            stream = loader(config.xlam_repo, config.xlam_config, config.xlam_split)
        except Exception as exc:
            if "gated" in str(exc).lower() or "authenticated" in str(exc).lower():
                print(
                    f"[open_datasets] Skipping gated dataset {config.xlam_repo} "
                    f"(set HF_TOKEN to include it); reallocating {config.xlam_target} "
                    f"rows to ungated Hermes.",
                    file=sys.stderr,
                )
                hermes_target += config.xlam_target
            else:
                raise
        else:
            all_records.extend(
                _collect_bucket(
                    bucket_name="xlam",
                    target=config.xlam_target,
                    stream=stream,
                    mapper=lambda row: map_xlam_record(row, source=config.xlam_repo),
                    seen_hashes=seen_hashes,
                    guard=guard,
                    max_scan=config.max_scan_per_source,
                    stats=stats,
                )
            )

    # 2. Hermes function calling
    if hermes_target > 0:
        stream = loader(config.hermes_repo, config.hermes_config, config.hermes_split)
        all_records.extend(
            _collect_bucket(
                bucket_name="hermes",
                target=hermes_target,
                stream=stream,
                mapper=lambda row: map_hermes_record(row, source=config.hermes_repo),
                seen_hashes=seen_hashes,
                guard=guard,
                max_scan=config.max_scan_per_source,
                stats=stats,
            )
        )

    # 3. Terminal / Bash CLI -> B-12 run_command
    if config.bash_cli_target > 0:
        stream = loader(config.bash_cli_repo, config.bash_cli_config, config.bash_cli_split)
        all_records.extend(
            _collect_bucket(
                bucket_name="bash_cli",
                target=config.bash_cli_target,
                stream=stream,
                mapper=lambda row: map_bash_cli_record(
                    row,
                    source=config.bash_cli_repo,
                    cwd=config.default_cwd,
                    contracts_path=config.contracts_path,
                ),
                seen_hashes=seen_hashes,
                guard=guard,
                max_scan=config.max_scan_per_source,
                stats=stats,
            )
        )

    # 4a. Ukrainian dialogue — CohereLabs/aya_dataset
    if config.uk_aya_target > 0:
        stream = loader(config.uk_aya_repo, config.uk_aya_config, config.uk_aya_split)
        all_records.extend(
            _collect_bucket(
                bucket_name="uk_aya",
                target=config.uk_aya_target,
                stream=stream,
                mapper=lambda row: map_uk_dialogue_record(
                    row,
                    source=config.uk_aya_repo,
                    max_uk_reply_chars=config.max_uk_reply_chars,
                ),
                seen_hashes=seen_hashes,
                guard=guard,
                max_scan=config.max_scan_per_source,
                stats=stats,
            )
        )

    # 4b. Ukrainian dialogue — OpenAssistant/oasst2
    if config.uk_oasst_target > 0:
        raw_stream = loader(config.uk_oasst_repo, config.uk_oasst_config, config.uk_oasst_split)
        paired_stream = extract_oasst2_uk_pairs(raw_stream, max_rows=config.max_scan_per_source)
        all_records.extend(
            _collect_bucket(
                bucket_name="uk_oasst",
                target=config.uk_oasst_target,
                stream=paired_stream,
                mapper=lambda row: map_uk_dialogue_record(
                    row,
                    source=config.uk_oasst_repo,
                    max_uk_reply_chars=config.max_uk_reply_chars,
                ),
                seen_hashes=seen_hashes,
                guard=guard,
                max_scan=config.max_scan_per_source,
                stats=stats,
            )
        )

    rng = random.Random(config.seed)
    rng.shuffle(all_records)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats.total_written = len(all_records)
    return stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m capri_ft.open_datasets",
        description="Stream and map open HF corpora into canonical Gemma 4 SFT JSONL.",
    )
    parser.add_argument(
        "--preset",
        choices=("smoke", "full"),
        default="smoke",
        help="Target dataset mix preset ('smoke' ~300 examples, 'full' 10,000 examples).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output JSONL path (e.g. data/open_sft.jsonl).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic shuffle seed (default: 42).",
    )
    parser.add_argument(
        "--bash-repo",
        type=str,
        default="westenfelder/NL2SH-ALFA",
        help="Hugging Face repo for NL-to-Bash commands.",
    )
    parser.add_argument(
        "--contracts-path",
        type=Path,
        default=None,
        help="Optional explicit path to B-12 contracts/b12_tools.json.",
    )
    parser.add_argument(
        "--evals-root",
        type=Path,
        default=None,
        help="Path to B-12 evals directory for LeakageGuard (defaults to B-12 evals root).",
    )
    parser.add_argument(
        "--no-leakage-guard",
        action="store_true",
        help="Explicitly disable capri_ft.leakage.LeakageGuard filtering (fails closed by default).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = OpenMixConfig.from_preset(
        args.preset,
        seed=args.seed,
        bash_cli_repo=args.bash_repo,
        contracts_path=args.contracts_path,
        evals_root=args.evals_root,
        use_leakage_guard=not args.no_leakage_guard,
    )
    stats = build_open_dataset(config, out_path=args.out)
    print(json.dumps({"out": str(args.out), **stats.to_dict()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
