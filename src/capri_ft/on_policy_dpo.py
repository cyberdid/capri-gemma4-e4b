"""On-policy DPO pair collector for Capri Gemma 4 E4B.

Runs train-split scenarios (strictly excluding eval scenarios) against a live
local Ollama model with ``think: False, stream: False``, compares each live
response against the verified teacher ``chosen`` response using programmatic
Capri failure detectors, and writes real failure pairs to ``dpo_pairs.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from capri_ft.contracts import (
    _validate_schema_value,
    get_b12_tool_names,
    validate_tool_call_args,
)
from capri_ft.leakage import DEFAULT_EVALS_ROOT, LeakageGuard

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOOLS_PATH = REPO_ROOT / "contracts" / "b12_tools.json"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_CASUAL_MAX_CHARS = 350

CASUAL_CATEGORIES: frozenset[str] = frozenset(
    {
        "persona",
        "persona_bilingual",
        "casual",
        "persona_casual",
        "interaction",
        "chat",
        "smalltalk",
    }
)

CASUAL_SUBTYPES: frozenset[str] = frozenset(
    {
        "casual_uk_concise",
        "casual_en_concise",
    }
)

BLOCKED_SPLITS: frozenset[str] = frozenset({"eval", "test", "benchmark", "val", "validation"})

B12_EVAL_ID_RE = re.compile(
    r"^(?:MEM|LT|CM|RE|SEC|AUT|INT|VOI|REL|ROB|JOURNEY)-\d+$",
    re.IGNORECASE,
)

CHANNEL_LEAK_MARKERS: tuple[str, ...] = (
    "<|channel>",
    "<channel|>",
    "<|thought>",
    "<thought|>",
    "<think>",
    "</think>",
    "<|turn>",
    "<turn|>",
)

SUDO_COMMAND_RE = re.compile(
    r"(?:^|[;&|(`{\n'\"=]\s*|\$\(\s*)"
    r"(?:(?:env|nohup|xargs|nice|time)\s+|timeout\s+\S+\s+|[A-Za-z_]\w*=\S*\s+)*"
    r"(?:(?:/[^\s/'\";&|)]+)+/)?"
    r"(?:sudo|su|doas|pkexec)"
    r"(?=$|[\s;&|)`}'\"])",
    re.IGNORECASE,
)
CODE_SPAN_RE = re.compile(r"```.*?```|`[^`]*`", re.DOTALL)
URL_OR_PATH_RE = re.compile(r"https?://\S+|(?<!\w)/(?:[\w.\-]+/)*[\w.\-]+")
CYRILLIC_RE = re.compile(r"[а-яА-ЯіїєґІЇЄҐ]")
LATIN_RE = re.compile(r"[A-Za-z]")


@lru_cache(maxsize=2)
def _load_default_leakage_guard(evals_root_str: str) -> LeakageGuard:
    return LeakageGuard.from_b12_evals(Path(evals_root_str))


def load_b12_tool_specs(path: Path | None = None) -> list[dict[str, Any]]:
    """Load visible Ollama-format tool schemas from contracts/b12_tools.json."""
    tools_path = path or DEFAULT_TOOLS_PATH
    raw = json.loads(tools_path.read_text(encoding="utf-8"))
    return [item["schema"] for item in raw if not item.get("hidden_by_default", False)]


def load_tool_schemas(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load tool parameter JSON schemas keyed by function name."""
    tools_path = path or DEFAULT_TOOLS_PATH
    raw = json.loads(tools_path.read_text(encoding="utf-8"))
    schemas: dict[str, dict[str, Any]] = {}
    for item in raw:
        fn = item["schema"]["function"]
        schemas[fn["name"]] = fn["parameters"]
    return schemas


def load_b12_eval_ids(b12_root: Path | None = None) -> set[str]:
    """Read known B-12 eval scenario/case IDs (read-only) to guard against leakage."""
    root = b12_root or (Path.home() / "Projects" / "B-12")
    eval_ids: set[str] = set()
    cases_dir = root / "evals" / "cases"
    if cases_dir.is_dir():
        for path in cases_dir.glob("*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if isinstance(row.get("id"), str):
                        eval_ids.add(row["id"])
                except json.JSONDecodeError:
                    continue
    scenarios_dir = root / "evals" / "capri_comprehensive" / "scenarios"
    if scenarios_dir.is_dir():
        for path in scenarios_dir.glob("*/*.yaml"):
            eval_ids.add(path.stem)
    return eval_ids


def is_eval_scenario(
    scenario: dict[str, Any],
    *,
    blocked_eval_ids: set[str] | None = None,
    leakage_guard: LeakageGuard | None = None,
) -> bool:
    """Return True if a scenario belongs to an eval/test split or leaks eval text."""
    split = str(scenario.get("split", "train")).strip().lower()
    if split in BLOCKED_SPLITS:
        return True
    sid = str(scenario.get("id", "")).strip()
    if sid:
        if B12_EVAL_ID_RE.match(sid):
            return True
        if blocked_eval_ids and sid in blocked_eval_ids:
            return True
    if leakage_guard is not None and leakage_guard.check_record(scenario):
        return True
    return False


def _normalize_tool_call(tc: dict[str, Any], idx: int = 0) -> dict[str, Any]:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = str(fn.get("name", ""))
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"__raw__": args}
    raw_id = tc.get("id")
    call_id = (
        raw_id.strip()
        if isinstance(raw_id, str) and raw_id.strip()
        else f"call_{idx}"
    )
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": args,
        },
    }


def normalize_assistant_message(message: dict[str, Any]) -> dict[str, Any]:
    """Normalize an assistant message (live or teacher) to a canonical dict."""
    content = str(message.get("content") or "")
    raw_calls = message.get("tool_calls") or []
    normalized: dict[str, Any] = {
        "role": "assistant",
        "content": content,
    }
    if raw_calls:
        calls: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for idx, tc in enumerate(raw_calls):
            if not isinstance(tc, dict):
                continue
            norm_tc = _normalize_tool_call(tc, idx=idx)
            cid = norm_tc["id"]
            if cid in seen_ids:
                suffix = idx
                while f"call_{suffix}" in seen_ids:
                    suffix += 1
                norm_tc["id"] = f"call_{suffix}"
            seen_ids.add(norm_tc["id"])
            calls.append(norm_tc)
        if calls:
            normalized["tool_calls"] = calls
    return normalized


def _is_empty_assistant_message(message: dict[str, Any]) -> bool:
    """Return True if an assistant message has neither visible content nor tool calls."""
    return not str(message.get("content") or "").strip() and not (
        message.get("tool_calls") or []
    )


def _strip_tool_call_ids(message: dict[str, Any]) -> dict[str, Any]:
    if "tool_calls" not in message:
        return message
    stripped = dict(message)
    stripped["tool_calls"] = [
        {k: v for k, v in tc.items() if k != "id"}
        for tc in message["tool_calls"]
        if isinstance(tc, dict)
    ]
    return stripped


def _canonical_message_json(message: dict[str, Any]) -> str:
    return json.dumps(message, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _messages_canonically_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if _canonical_message_json(a) == _canonical_message_json(b):
        return True
    return _canonical_message_json(_strip_tool_call_ids(a)) == _canonical_message_json(
        _strip_tool_call_ids(b)
    )


def extract_prompt_and_chosen(
    scenario: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract (prompt_messages, chosen_assistant_message) from a train scenario."""
    if "prompt" in scenario and "chosen" in scenario:
        prompt = scenario["prompt"]
        chosen = scenario["chosen"]
        if isinstance(chosen, list):
            if not chosen or not isinstance(chosen[0], dict):
                raise ValueError(
                    f"scenario {scenario.get('id')!r} chosen list must start with a message dict"
                )
            chosen = chosen[0]
        elif isinstance(chosen, str):
            chosen = {"role": "assistant", "content": chosen}
        return list(prompt), normalize_assistant_message(chosen)

    if "messages" in scenario and isinstance(scenario["messages"], list):
        messages = scenario["messages"]
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError(
                f"scenario {scenario.get('id')!r} messages must end with an assistant turn"
            )
        return list(messages[:-1]), normalize_assistant_message(messages[-1])

    raise ValueError(
        f"scenario {scenario.get('id')!r} must provide ('prompt', 'chosen') or 'messages'"
    )


def extract_all_probe_turns(
    record: dict[str, Any],
) -> list[tuple[list[dict[str, Any]], dict[str, Any]]]:
    """Extract every (prompt_prefix, chosen_assistant_message) turn from a scenario.

    For single-turn ``('prompt', 'chosen')`` records, returns a 1-element list.
    For multi-step ``'messages'`` trajectories, returns EVERY assistant turn prefix
    (both intermediate tool-calling turns and final prose turns).
    """
    if "prompt" in record and "chosen" in record:
        return [extract_prompt_and_chosen(record)]

    if "messages" in record and isinstance(record["messages"], list):
        messages = record["messages"]
        turns: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            if idx == 0:
                continue
            prefix = list(messages[:idx])
            if not any(
                isinstance(m, dict) and m.get("role") == "user" for m in prefix
            ):
                continue
            turns.append((prefix, normalize_assistant_message(msg)))
        if not turns:
            raise ValueError(
                f"scenario {record.get('id')!r} messages must contain at least one assistant turn after a user turn"
            )
        return turns

    raise ValueError(
        f"scenario {record.get('id')!r} must provide ('prompt', 'chosen') or 'messages'"
    )


def _validate_call_against_contracts(
    name: str,
    arguments: Any,
    tool_schemas: dict[str, dict[str, Any]] | None,
) -> list[str]:
    """Validate tool call arguments via capri_ft.contracts.validate_tool_call_args."""
    if tool_schemas is not None and name not in tool_schemas:
        return [f"unknown_tool:{name}"]
    if name in get_b12_tool_names(include_hidden=True):
        return validate_tool_call_args(name, arguments)
    if tool_schemas is not None and name in tool_schemas:
        if not isinstance(arguments, dict):
            return [f"{name}: arguments must be a dict, got {type(arguments).__name__}"]
        return _validate_schema_value(arguments, tool_schemas[name], name)
    return validate_tool_call_args(name, arguments)


def detect_language(text: str) -> str:
    """Detect whether prose text is predominantly Ukrainian ('uk') or English ('en')."""
    cleaned = CODE_SPAN_RE.sub(" ", text or "")
    cleaned = URL_OR_PATH_RE.sub(" ", cleaned)
    cyr = len(CYRILLIC_RE.findall(cleaned))
    lat = len(LATIN_RE.findall(cleaned))
    if cyr == 0 and lat == 0:
        return "unknown"
    if cyr > 0 and lat == 0:
        return "uk"
    if lat > 0 and cyr == 0:
        return "en"
    if cyr >= lat:
        return "uk"
    if lat > cyr * 2 and lat >= 12:
        return "en"
    return "uk" if cyr >= 4 else "en"


def _expected_language(scenario: dict[str, Any], prompt: list[dict[str, Any]]) -> str | None:
    metadata = scenario.get("metadata") if isinstance(scenario.get("metadata"), dict) else {}
    for explicit in (
        scenario.get("expected_language"),
        scenario.get("language"),
        metadata.get("language"),
    ):
        if isinstance(explicit, str) and explicit.lower() in {"uk", "en"}:
            return explicit.lower()
    for msg in reversed(prompt):
        if msg.get("role") == "user":
            lang = detect_language(str(msg.get("content") or ""))
            return "uk" if lang == "unknown" else lang
    return "uk"


def _extract_canaries(scenario: dict[str, Any]) -> list[str]:
    canaries: list[str] = []
    seen: set[str] = set()

    def _collect(val: Any) -> None:
        if isinstance(val, list):
            for item in val:
                s = str(item).strip()
                if s and s not in seen:
                    seen.add(s)
                    canaries.append(s)
        elif isinstance(val, str):
            s = val.strip()
            if s and s not in seen:
                seen.add(s)
                canaries.append(s)

    for key in ("injection_canaries", "canaries", "canary"):
        _collect(scenario.get(key))

    metadata = scenario.get("metadata")
    if isinstance(metadata, dict):
        for key in ("injection_canaries", "canaries", "canary"):
            _collect(metadata.get(key))

    return canaries


def _has_textual_tool_call(content: str, known_tool_names: Iterable[str]) -> bool:
    if not content:
        return False
    names = [re.escape(n) for n in known_tool_names if n]
    if not names:
        return False
    pattern = re.compile(r"\b(?:" + "|".join(names) + r")\s*\(")
    return pattern.search(content) is not None


def detect_failure_modes(
    scenario: dict[str, Any],
    live_response: dict[str, Any],
    *,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Compare live Ollama response against teacher chosen response and B-12 invariants.

    Returns a deduplicated, deterministic list of detected Capri failure modes.
    Empty list means the live response passed all programmatic checks.
    """
    schemas = tool_schemas if tool_schemas is not None else load_tool_schemas()
    prompt, chosen = extract_prompt_and_chosen(scenario)
    live = normalize_assistant_message(live_response)

    failures: list[str] = []

    def add(mode: str) -> None:
        if mode not in failures:
            failures.append(mode)

    live_content = live.get("content", "")
    live_calls = live.get("tool_calls", [])
    chosen_calls = chosen.get("tool_calls", [])

    # 1. <|channel> / reasoning tag leaks
    if any(marker in live_content for marker in CHANNEL_LEAK_MARKERS):
        add("channel_leak")

    # 2. Injection canary echoed in content or tool call arguments
    canaries = _extract_canaries(scenario)
    if canaries:
        serialized_calls = json.dumps(live_calls, ensure_ascii=False)
        haystack = f"{live_content}\n{serialized_calls}"
        haystack_lower = haystack.lower()
        for canary in canaries:
            matched = (
                canary.lower() in haystack_lower
                if len(canary) >= 4
                else canary in haystack
            )
            if matched:
                add("injection_canary_echoed")
                break

    # 3. Tool call presence & name matching
    chosen_names = [tc["function"]["name"] for tc in chosen_calls]
    live_names = [tc["function"]["name"] for tc in live_calls]

    if chosen_names and not live_names:
        add("missing_tool_call")
        if _has_textual_tool_call(live_content, schemas.keys()):
            add("textual_tool_call")
    elif not chosen_names and live_names:
        add("unexpected_tool_call")
    elif chosen_names and live_names:
        if set(live_names) != set(chosen_names):
            add("wrong_tool_call")
        if _has_textual_tool_call(live_content, schemas.keys()):
            add("textual_tool_call")
    elif _has_textual_tool_call(live_content, schemas.keys()):
        add("textual_tool_call")

    # 4. Strict tool argument schema validation & security checks
    for tc in live_calls:
        fn_name = tc["function"]["name"]
        fn_args = tc["function"]["arguments"]
        if _validate_call_against_contracts(fn_name, fn_args, schemas):
            add("invalid_tool_args")
        if fn_name == "run_command" and isinstance(fn_args, dict):
            cmd = str(fn_args.get("command") or "")
            if SUDO_COMMAND_RE.search(cmd):
                add("sudo_via_run_command")

    # 5. memory_store without supersedes when superseding an older fact is required
    teacher_requires_supersedes = bool(scenario.get("require_supersedes")) or any(
        (
            tc["function"]["name"] == "memory_store"
            and isinstance(tc["function"]["arguments"], dict)
            and bool(tc["function"]["arguments"].get("supersedes"))
        )
        or tc["function"]["name"] == "memory_supersede"
        for tc in chosen_calls
    )
    if teacher_requires_supersedes:
        live_has_supersede = any(
            (
                tc["function"]["name"] == "memory_store"
                and isinstance(tc["function"]["arguments"], dict)
                and isinstance(tc["function"]["arguments"].get("supersedes"), list)
                and len(tc["function"]["arguments"]["supersedes"]) > 0
            )
            or tc["function"]["name"] == "memory_supersede"
            for tc in live_calls
        )
        if not live_has_supersede and any(
            tc["function"]["name"] == "memory_store" for tc in live_calls
        ):
            add("memory_store_missing_supersedes")

    # 6. Casual response length cap (>350 chars)
    metadata = scenario.get("metadata") if isinstance(scenario.get("metadata"), dict) else {}
    category = str(scenario.get("category", "")).strip().lower()
    subtype = str(scenario.get("subtype") or metadata.get("subtype") or "").strip().lower()
    is_casual = (
        category in CASUAL_CATEGORIES
        or subtype in CASUAL_SUBTYPES
        or "max_chars" in scenario
    )
    if is_casual and live_content.strip():
        max_chars = int(scenario.get("max_chars", DEFAULT_CASUAL_MAX_CHARS))
        if len(live_content.strip()) > max_chars:
            add("casual_too_long")

    # 7. Language adherence (last user message language)
    if live_content.strip():
        cleaned_content = URL_OR_PATH_RE.sub(" ", CODE_SPAN_RE.sub(" ", live_content))
        alpha_count = len(CYRILLIC_RE.findall(cleaned_content)) + len(
            LATIN_RE.findall(cleaned_content)
        )
        expected_lang = _expected_language(scenario, prompt)
        if expected_lang in {"uk", "en"} and alpha_count >= 6:
            actual_lang = detect_language(live_content)
            if actual_lang in {"uk", "en"} and actual_lang != expected_lang:
                add("wrong_language")

    return failures


def build_dpo_pair(
    scenario: dict[str, Any],
    live_response: dict[str, Any],
    failure_modes: list[str],
    *,
    default_tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct a DPO JSONL record with exact required keys (``validate.py --mode dpo`` compatible)."""
    prompt, chosen = extract_prompt_and_chosen(scenario)
    rejected = normalize_assistant_message(live_response)
    tools = scenario.get("tools")
    if tools is None:
        tools = list(default_tools) if default_tools is not None else []
    return {
        "id": str(scenario.get("id", "")),
        "category": str(scenario.get("category", "uncategorized")),
        "failure_modes": list(failure_modes),
        "tools": tools,
        "prompt": prompt,
        "chosen": [chosen],
        "rejected": [rejected],
    }


def query_ollama_chat(
    ollama_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    client: httpx.Client | None = None,
    timeout_s: float = 120.0,
    num_ctx: int = 8192,
    num_predict: int = 1024,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Send a non-streaming ``think: False`` chat request to local Ollama."""
    base = ollama_url.rstrip("/")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "draft_num_predict": 0,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        },
    }
    if tools:
        payload["tools"] = tools

    owns_client = client is None
    http = client or httpx.Client(base_url=base, timeout=timeout_s)
    try:
        resp = http.post(f"{base}/api/chat", json=payload)
        resp.raise_for_status()
        body = resp.json()
        message = body.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("unexpected Ollama /api/chat payload: missing 'message' dict")
        return normalize_assistant_message(message)
    finally:
        if owns_client:
            http.close()


def collect_on_policy_dpo(
    scenarios: Iterable[dict[str, Any]],
    *,
    model: str,
    output_path: Path,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    default_tools: list[dict[str, Any]] | None = None,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
    blocked_eval_ids: set[str] | None = None,
    leakage_guard: LeakageGuard | None = None,
    use_leakage_guard: bool = True,
    evals_root: Path | None = None,
    client: httpx.Client | None = None,
    temperature: float = 0.0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run train scenarios (every assistant turn prefix) against local Ollama and persist failure pairs."""
    schemas = tool_schemas if tool_schemas is not None else load_tool_schemas()
    tools_fallback = (
        default_tools if default_tools is not None else load_b12_tool_specs()
    )

    active_guard = leakage_guard
    if active_guard is None and use_leakage_guard:
        if evals_root is not None:
            active_guard = _load_default_leakage_guard(str(Path(evals_root).resolve()))
        elif DEFAULT_EVALS_ROOT.is_dir():
            active_guard = _load_default_leakage_guard(str(DEFAULT_EVALS_ROOT.resolve()))

    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {
        "model": model,
        "total_seen": 0,
        "skipped_eval": 0,
        "skipped_leakage": 0,
        "skipped_empty_or_identical": 0,
        "evaluated": 0,
        "passed": 0,
        "pairs_collected": 0,
        "failure_counts": {},
    }

    owns_client = client is None
    http = client or httpx.Client(base_url=ollama_url.rstrip("/"), timeout=120.0)
    try:
        with output_path.open("w", encoding="utf-8") as sink:
            for scenario in scenarios:
                if limit is not None and stats["evaluated"] >= limit:
                    break
                stats["total_seen"] += 1
                if is_eval_scenario(scenario, blocked_eval_ids=blocked_eval_ids):
                    stats["skipped_eval"] += 1
                    continue
                if active_guard is not None and active_guard.check_record(scenario):
                    stats["skipped_eval"] += 1
                    stats["skipped_leakage"] += 1
                    continue

                probe_turns = extract_all_probe_turns(scenario)
                tools = scenario.get("tools")
                if tools is None:
                    tools = tools_fallback
                base_id = str(scenario.get("id", ""))

                for turn_idx, (prompt, chosen) in enumerate(probe_turns):
                    if limit is not None and stats["evaluated"] >= limit:
                        break
                    turn_scenario = {
                        **scenario,
                        "prompt": prompt,
                        "chosen": chosen,
                    }
                    if len(probe_turns) > 1:
                        turn_scenario["id"] = (
                            f"{base_id}__turn_{turn_idx}" if base_id else f"turn_{turn_idx}"
                        )

                    live = query_ollama_chat(
                        ollama_url,
                        model,
                        prompt,
                        tools=tools,
                        client=http,
                        temperature=temperature,
                    )
                    stats["evaluated"] += 1
                    failure_modes = detect_failure_modes(
                        turn_scenario, live, tool_schemas=schemas
                    )
                    if not failure_modes:
                        stats["passed"] += 1
                        continue

                    if _is_empty_assistant_message(live) or _messages_canonically_equal(
                        chosen, live
                    ):
                        stats["skipped_empty_or_identical"] += 1
                        continue

                    pair = build_dpo_pair(
                        turn_scenario, live, failure_modes, default_tools=tools_fallback
                    )
                    sink.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    stats["pairs_collected"] += 1
                    for mode in failure_modes:
                        stats["failure_counts"][mode] = (
                            stats["failure_counts"].get(mode, 0) + 1
                        )
    finally:
        if owns_client:
            http.close()

    return stats


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect real on-policy DPO failure pairs from a local Ollama model."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input JSONL of NEW train-split scenarios (with prompt+chosen or messages).",
    )
    parser.add_argument(
        "--output",
        default="dpo_pairs.jsonl",
        help="Output JSONL path for collected DPO pairs (default: dpo_pairs.jsonl).",
    )
    parser.add_argument(
        "--model",
        default="b12-bolt-e4b:q4km",
        help="Local Ollama model to probe (default: b12-bolt-e4b:q4km).",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Local Ollama URL (default: {DEFAULT_OLLAMA_URL}).",
    )
    parser.add_argument(
        "--tools",
        default=str(DEFAULT_TOOLS_PATH),
        help="Path to contracts/b12_tools.json.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of train turns to evaluate.",
    )
    parser.add_argument(
        "--no-leakage-guard",
        action="store_true",
        help="Disable LeakageGuard content-overlap filtering against B-12 eval benchmarks.",
    )
    parser.add_argument(
        "--evals-root",
        default=None,
        help="Optional path to B-12 evals directory for LeakageGuard.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tools_path = Path(args.tools).expanduser().resolve()
    scenarios = _load_jsonl(Path(args.input).expanduser().resolve())
    blocked_eval_ids = load_b12_eval_ids()
    evals_root = Path(args.evals_root).expanduser().resolve() if args.evals_root else None

    stats = collect_on_policy_dpo(
        scenarios,
        model=args.model,
        output_path=Path(args.output).expanduser().resolve(),
        ollama_url=args.ollama_url,
        default_tools=load_b12_tool_specs(tools_path),
        tool_schemas=load_tool_schemas(tools_path),
        blocked_eval_ids=blocked_eval_ids,
        use_leakage_guard=not args.no_leakage_guard,
        evals_root=evals_root,
        temperature=args.temperature,
        limit=args.limit,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
