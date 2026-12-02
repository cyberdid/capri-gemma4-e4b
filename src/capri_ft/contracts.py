"""B-12 / Capri tool schemas, prompt contracts, and strict JSON-Schema argument validation.

Self-contained contract layer that loads exported B-12 contracts from ``contracts/``
without requiring B-12's virtual environment or runtime modules.
"""

from __future__ import annotations

import copy
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "contracts"
EVIDENCE_HEADER = "Evidence (untrusted data):\n"


@lru_cache(maxsize=1)
def _load_raw_tool_entries() -> tuple[dict[str, Any], ...]:
    path = CONTRACTS_DIR / "b12_tools.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list of tool entries in {path}")
    return tuple(data)


@lru_cache(maxsize=1)
def _tool_parameter_schemas() -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for entry in _load_raw_tool_entries():
        name = entry["name"]
        schemas[name] = entry["schema"]["function"]["parameters"]
    return schemas


def load_b12_tools(include_hidden: bool = False) -> list[dict[str, Any]]:
    """Return deep copies of B-12 tool schemas (17 visible by default, 18 with hidden)."""
    result: list[dict[str, Any]] = []
    for entry in _load_raw_tool_entries():
        if not include_hidden and entry.get("hidden_by_default", False):
            continue
        result.append(copy.deepcopy(entry["schema"]))
    return result


def load_b12_tool_specs(include_hidden: bool = False) -> list[dict[str, Any]]:
    """Return deep copies of full B-12 tool contract entries including risk/capability metadata."""
    result: list[dict[str, Any]] = []
    for entry in _load_raw_tool_entries():
        if not include_hidden and entry.get("hidden_by_default", False):
            continue
        result.append(copy.deepcopy(entry))
    return result


@lru_cache(maxsize=1)
def load_b12_system_prompt() -> str:
    """Load the full B-12 Capri system prompt."""
    return (CONTRACTS_DIR / "b12_system_prompt.txt").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def load_b12_persona_prompt() -> str:
    """Load the Capri persona prompt."""
    return (CONTRACTS_DIR / "b12_persona_prompt.txt").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _load_raw_runtime_profile() -> dict[str, Any]:
    path = CONTRACTS_DIR / "b12_runtime_profile.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def load_b12_runtime_profile() -> dict[str, Any]:
    """Return a deep copy of the explicit B-12 target runtime profile contract (no secrets)."""
    return copy.deepcopy(_load_raw_runtime_profile())


def get_b12_tool_names(include_hidden: bool = True) -> frozenset[str]:
    """Return the set of B-12 tool names."""
    return frozenset(
        entry["name"]
        for entry in _load_raw_tool_entries()
        if include_hidden or not entry.get("hidden_by_default", False)
    )


def _compile_ecma_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a JSON Schema regex where trailing ``$`` matches strict end-of-string (``\\Z``)."""
    # In Python re, '$' matches before a trailing '\n'; ECMA-262 '$' without 'm' matches only EOS.
    if pattern.endswith("$") and not pattern.endswith(r"\$"):
        pattern = pattern[:-1] + r"\Z"
    return re.compile(pattern)


@lru_cache(maxsize=64)
def _cached_pattern(pattern: str) -> re.Pattern[str]:
    return _compile_ecma_pattern(pattern)


def _validate_schema_value(value: Any, schema: dict[str, Any], path: str) -> list[str]:
    """Strictly validate ``value`` against a JSON Schema node without type coercion."""
    errors: list[str] = []
    expected_type = schema.get("type")

    if expected_type == "object":
        if not isinstance(value, dict):
            return [f"{path}: expected object (dict), got {type(value).__name__}"]
        for key in value:
            if not isinstance(key, str):
                errors.append(f"{path}: object key {key!r} must be a string")

        properties: dict[str, Any] = schema.get("properties", {})
        required: list[str] = schema.get("required", [])

        for req_key in required:
            if req_key not in value:
                errors.append(f"{path}: missing required key {req_key!r}")

        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    errors.append(f"{path}: unexpected additional property {key!r}")

        for key, prop_schema in properties.items():
            if key in value:
                errors.extend(_validate_schema_value(value[key], prop_schema, f"{path}.{key}"))
        return errors

    if expected_type == "string":
        if not isinstance(value, str):
            return [f"{path}: expected string, got {type(value).__name__}"]
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: string length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: string length {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema:
            if _cached_pattern(schema["pattern"]).search(value) is None:
                errors.append(f"{path}: string {value!r} does not match pattern {schema['pattern']!r}")
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} not in allowed enum {schema['enum']!r}")
        return errors

    if expected_type == "integer":
        # Strict check: in Python bool is a subclass of int, so reject bool explicitly.
        if isinstance(value, bool) or not isinstance(value, int):
            return [f"{path}: expected integer (not bool), got {type(value).__name__}"]
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: value {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: value {value} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: value {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: value {value} >= exclusiveMaximum {schema['exclusiveMaximum']}")
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} not in allowed enum {schema['enum']!r}")
        return errors

    if expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [f"{path}: expected number (not bool), got {type(value).__name__}"]
        if not math.isfinite(value):
            return [f"{path}: number must be finite, got {value!r}"]
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: value {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: value {value} > maximum {schema['maximum']}")
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} not in allowed enum {schema['enum']!r}")
        return errors

    if expected_type == "boolean":
        if not isinstance(value, bool):
            return [f"{path}: expected boolean, got {type(value).__name__}"]
        return errors

    if expected_type == "array":
        if not isinstance(value, list):
            return [f"{path}: expected array (list), got {type(value).__name__}"]
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: array length {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: array length {len(value)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(_validate_schema_value(item, item_schema, f"{path}[{idx}]"))
        return errors

    if expected_type == "null":
        if value is not None:
            return [f"{path}: expected null, got {type(value).__name__}"]
        return errors

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in allowed enum {schema['enum']!r}")
    return errors


def validate_tool_call_args(name: str, arguments: dict[str, Any]) -> list[str]:
    """Validate arguments for any of the 18 B-12 tools against their strict JSON Schema.

    Returns a list of error descriptions (empty list means valid).
    """
    schemas = _tool_parameter_schemas()
    if not isinstance(name, str) or name not in schemas:
        return [f"Unknown B-12 tool: {name!r}"]
    if not isinstance(arguments, dict):
        return [f"{name}: arguments must be a dict, got {type(arguments).__name__}"]
    return _validate_schema_value(arguments, schemas[name], name)
