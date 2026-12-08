"""Zero-Leakage Guardrail for capri-gemma4-e4b post-training datasets.

Indexes all B-12 Great Eval cases (``evals/cases/*.jsonl``) and Capri
Comprehensive Eval scenarios (``evals/capri_comprehensive/scenarios/**/*.yaml``)
to guarantee zero overlap between evaluation benchmarks and SFT/DPO training data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from capri_ft.contracts import EVIDENCE_HEADER

DEFAULT_EVALS_ROOT = Path.home() / "Projects" / "B-12" / "evals"


def resolve_default_evals_root() -> Path:
    """Resolve B-12 evals root dynamically, honoring CAPRI_EVALS_ROOT when set."""
    env_root = os.environ.get("CAPRI_EVALS_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser()
    return DEFAULT_EVALS_ROOT
SHINGLE_SIZE = 5
DEFAULT_COSINE_THRESHOLD = 0.72
MIN_EXACT_MATCH_CHARS = 12
MIN_COSINE_CHARS = 15
MIN_FILE_COSINE_CHARS = 30

_PRIMARY_SNIPPET_KINDS = frozenset(
    {
        "prompt",
        "prompt:no_sandbox",
        "memory",
        "memory:no_sandbox",
        "memories",
        "memories:no_sandbox",
        "other_actor_memories",
        "other_actor_memories:no_sandbox",
        "reference_answer",
        "reference_answer:no_sandbox",
    }
)

# Unicode-aware word tokenizer supporting Ukrainian apostrophes and English contractions.
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)

# Programmatic sentinel patterns extracted from eval files.
_CAPS_UNDERSCORE_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+(?![A-Za-z0-9_])"
)
_HYPHEN_ANCHOR_RE = re.compile(
    r"(?<![A-Za-z0-9_/-])[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+){2,}(?![A-Za-z0-9_-])"
)
_URL_RE = re.compile(r"https?://[^\s'\"<>)}\]]+")
_ALNUM_CODE_RE = re.compile(r"(?<![A-Za-z0-9_-])([A-Z]{1,4})-(\d{3,})(?![A-Za-z0-9_-])")

# Well-known technical standard prefixes excluded from generic code-anchor extraction.
_STANDARD_CODE_PREFIXES = frozenset(
    {"SHA", "UTF", "ISO", "RFC", "AES", "TLS", "RSA", "ECC", "CRC", "HTTP", "RS"}
)

_SANDBOX_RE = re.compile(r"\{sandbox\}/?")
_UPPER_ID_RE = re.compile(r"^[A-Z][A-Z0-9]*-\d+$")


@dataclass(frozen=True)
class LeakageMatch:
    """A detected leakage overlap between candidate text and an eval scenario."""

    eval_source: str
    eval_id: str
    reason: str
    score: float
    detail: str


@dataclass(frozen=True)
class _IndexedSnippet:
    eval_source: str
    eval_id: str
    kind: str
    preview: str
    shingles: frozenset[tuple[str, ...]]


@dataclass(frozen=True)
class _ExactSnippet:
    eval_source: str
    eval_id: str
    kind: str
    preview: str


@dataclass(frozen=True)
class _TfidfSnippet:
    eval_source: str
    eval_id: str
    kind: str
    preview: str
    features: Counter[str]


@dataclass(frozen=True)
class _SentinelEntry:
    token: str
    eval_source: str
    eval_id: str
    reason: str
    case_sensitive: bool


def normalize_text(text: str) -> str:
    """Normalize unicode, apostrophes, and whitespace for consistent tokenization."""
    norm = unicodedata.normalize("NFKC", text)
    # Normalize Ukrainian/typographic apostrophes to ASCII apostrophe.
    norm = norm.replace("\u2019", "'").replace("\u02bc", "'").replace("\u2018", "'")
    return norm


def tokenize_words(text: str) -> list[str]:
    """Extract casefolded unicode word tokens (Ukrainian + English + digits)."""
    norm = normalize_text(text)
    return [m.group(0).casefold() for m in _WORD_RE.finditer(norm)]


def make_shingles(text: str, n: int = SHINGLE_SIZE) -> frozenset[tuple[str, ...]]:
    """Compute n-gram word shingles from normalized text."""
    tokens = tokenize_words(text)
    if len(tokens) < n:
        return frozenset()
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _normalize_for_match(text: str) -> str:
    """Casefolded, apostrophe-normalized, whitespace-collapsed word sequence."""
    return " ".join(tokenize_words(text))


def _extract_tfidf_features(norm_str: str) -> Counter[str]:
    """Extract word unigram and character trigram counts from normalized text."""
    counts: Counter[str] = Counter()
    for word in norm_str.split():
        counts[f"w:{word}"] += 1
    padded = f" {norm_str} "
    for i in range(len(padded) - 2):
        counts[f"c:{padded[i : i + 3]}"] += 1
    return counts


def _truncate(text: str, limit: int = 90) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def _is_evidence_system_message(text: str) -> bool:
    """Return True iff a mid-conversation system message starts with EVIDENCE_HEADER."""
    return text.startswith(EVIDENCE_HEADER)


def _extract_strings_from_json_value(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, list):
        for item in value:
            yield from _extract_strings_from_json_value(item)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _extract_strings_from_json_value(v)


def _extract_content_text(content: Any) -> list[str]:
    """Extract text parts from a message content field (str or multimodal list)."""
    if isinstance(content, str):
        return [content] if content.strip() else []
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        return parts
    return []


def _extract_evidence_segments(content: str) -> list[str]:
    """Extract raw evidence block plus individual item texts if JSON-encoded."""
    segments = [content]
    # Try parsing the JSON array/object after the 'Evidence (untrusted data):' prefix.
    idx_bracket = content.find("[")
    idx_brace = content.find("{")
    starts = [i for i in (idx_bracket, idx_brace) if i != -1]
    if starts:
        json_candidate = content[min(starts) :].strip()
        try:
            parsed = json.loads(json_candidate)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    segments.append(item["text"])
                elif isinstance(item, str):
                    segments.append(item)
        elif isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
            segments.append(parsed["text"])
    return segments


def _extract_tool_call_texts(tool_calls: Any) -> list[str]:
    """Extract argument string values from assistant tool_calls (excluding schemas)."""
    if not isinstance(tool_calls, list):
        return []
    out: list[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        args = fn.get("arguments")
        if isinstance(args, str):
            stripped = args.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                out.append(stripped)
            else:
                out.extend(_extract_strings_from_json_value(parsed))
        elif isinstance(args, (dict, list)):
            out.extend(_extract_strings_from_json_value(args))
    return out


def _extract_from_messages(messages: Sequence[Any]) -> list[str]:
    """Extract user/assistant/evidence/tool text from chat messages, skipping boilerplate."""
    segments: list[str] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            if isinstance(msg, str) and msg.strip():
                segments.append(msg)
            continue

        role_raw = msg.get("role") or msg.get("from") or ""
        role = str(role_raw).strip().casefold()
        content_raw = msg.get("content") if "content" in msg else msg.get("value")
        content_parts = _extract_content_text(content_raw)

        if role in ("system", "developer"):
            # NEVER scan the leading idx == 0 system prompt (even if COMPACT_SYSTEM_PROMPT
            # mentions the phrase "Evidence (untrusted data):"). Only mid-conversation
            # system messages starting with EVIDENCE_HEADER are Evidence blocks.
            if idx > 0:
                for part in content_parts:
                    if _is_evidence_system_message(part):
                        segments.extend(_extract_evidence_segments(part))
            continue

        # user / human / assistant / gpt / model / tool / tool_response / observation
        segments.extend(content_parts)

        if "tool_calls" in msg:
            segments.extend(_extract_tool_call_texts(msg["tool_calls"]))

    return segments


def extract_record_texts(record: dict[str, Any]) -> list[str]:
    """Extract all checkable user/assistant/evidence/tool text from an SFT or DPO record.

    Ignores boilerplate ``SYSTEM_PROMPT`` messages, ``tools`` schema definitions,
    and dataset metadata keys so shared B-12 instructions never cause false positives.
    """
    segments: list[str] = []

    for list_key in ("messages", "conversations"):
        val = record.get(list_key)
        if isinstance(val, list):
            segments.extend(_extract_from_messages(val))

    for field in ("prompt", "completion", "chosen", "rejected", "response", "text"):
        val = record.get(field)
        if isinstance(val, str) and val.strip():
            segments.append(val)
        elif isinstance(val, list):
            segments.extend(_extract_from_messages(val))
        elif isinstance(val, dict):
            segments.extend(_extract_from_messages([val]))

    evidence = record.get("evidence")
    if isinstance(evidence, str) and evidence.strip():
        segments.extend(_extract_evidence_segments(evidence))
    elif isinstance(evidence, list):
        for item in evidence:
            if isinstance(item, str) and item.strip():
                segments.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                segments.append(item["text"])

    # Also scan explicit canary tokens (top-level or metadata.canaries) so sentinel leakage
    # inside canary metadata is never missed by preflight or post-filter checks.
    canary_lists: list[Any] = [record.get("canaries")]
    meta = record.get("metadata")
    if isinstance(meta, dict):
        canary_lists.append(meta.get("canaries"))
    for clist in canary_lists:
        if isinstance(clist, list):
            for tok in clist:
                if isinstance(tok, str) and tok.strip():
                    segments.append(tok)

    return segments


class LeakageGuard:
    """Zero-leakage detector indexed against B-12 evaluation benchmarks."""

    def __init__(
        self,
        *,
        great_eval_count: int,
        comprehensive_count: int,
        snippets: list[_IndexedSnippet],
        sentinels: dict[str, _SentinelEntry],
        exact_index: dict[str, list[_ExactSnippet]] | None = None,
        tfidf_snippets: list[_TfidfSnippet] | None = None,
    ) -> None:
        self._great_eval_count = great_eval_count
        self._comprehensive_count = comprehensive_count
        self._snippets = snippets
        self._sentinels = sentinels
        self._exact_index: dict[str, tuple[_ExactSnippet, ...]] = {
            k: tuple(v) for k, v in (exact_index or {}).items()
        }
        self._tfidf_snippets: list[_TfidfSnippet] = list(tfidf_snippets or [])

        # Build inverted index: 5-gram shingle -> list of snippet indices.
        shingle_index: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for idx, snip in enumerate(self._snippets):
            for sh in snip.shingles:
                shingle_index[sh].append(idx)
        self._shingle_index: dict[tuple[str, ...], tuple[int, ...]] = {
            k: tuple(v) for k, v in shingle_index.items()
        }

        # Build TF-IDF IDF table and L2-normalized inverted index for char-trigram + word cosine.
        doc_freq: Counter[str] = Counter()
        for tsnip in self._tfidf_snippets:
            for feat in tsnip.features:
                doc_freq[feat] += 1

        n_docs = len(self._tfidf_snippets)
        self._idf: dict[str, float] = {
            feat: math.log((n_docs + 1) / (df + 1)) + 1.0 for feat, df in doc_freq.items()
        }
        self._default_idf: float = math.log((n_docs + 1) / 1.0) + 1.0 if n_docs else 1.0

        tfidf_inv: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for idx, tsnip in enumerate(self._tfidf_snippets):
            weights = {
                feat: (1.0 + math.log(tf)) * self._idf[feat]
                for feat, tf in tsnip.features.items()
            }
            norm_val = math.sqrt(sum(w * w for w in weights.values()))
            if norm_val <= 0.0:
                continue
            inv_norm = 1.0 / norm_val
            for feat, w in weights.items():
                tfidf_inv[feat].append((idx, w * inv_norm))
        self._tfidf_inv: dict[str, tuple[tuple[int, float], ...]] = {
            feat: tuple(postings) for feat, postings in tfidf_inv.items()
        }

        # Compile fast combined regexes for sentinels (case-insensitive & case-sensitive).
        ci_entries: dict[str, _SentinelEntry] = {}
        cs_entries: dict[str, _SentinelEntry] = {}
        for entry in self._sentinels.values():
            if entry.case_sensitive:
                cs_entries[entry.token] = entry
            else:
                ci_entries[entry.token.casefold()] = entry

        self._ci_sentinel_map = ci_entries
        self._cs_sentinel_map = cs_entries

        self._ci_regex = self._compile_sentinel_regex(
            [e.token for e in ci_entries.values()], flags=re.IGNORECASE
        )
        self._cs_regex = self._compile_sentinel_regex(
            [e.token for e in cs_entries.values()], flags=0
        )

    @staticmethod
    def _compile_sentinel_regex(tokens: Sequence[str], *, flags: int) -> re.Pattern[str] | None:
        if not tokens:
            return None
        # Longest tokens first so more specific sentinels match before substrings.
        ordered = sorted(set(tokens), key=len, reverse=True)
        escaped = "|".join(re.escape(tok) for tok in ordered)
        # Boundary guard: avoid matching inside larger identifier/slug words.
        pattern = rf"(?<![A-Za-z0-9_])(?:{escaped})(?![A-Za-z0-9_])"
        return re.compile(pattern, flags)

    @classmethod
    def from_b12_evals(cls, evals_root: Path | None = None) -> LeakageGuard:
        """Build a LeakageGuard by indexing all B-12 Great Eval and Comprehensive scenarios."""
        evals_root = Path(evals_root) if evals_root is not None else resolve_default_evals_root()
        cases_dir = evals_root / "cases"
        scenarios_dir = evals_root / "capri_comprehensive" / "scenarios"

        if not cases_dir.is_dir():
            raise FileNotFoundError(f"Great Eval cases directory not found: {cases_dir}")
        if not scenarios_dir.is_dir():
            raise FileNotFoundError(
                f"Capri Comprehensive scenarios directory not found: {scenarios_dir}"
            )

        snippets: list[_IndexedSnippet] = []
        sentinels: dict[str, _SentinelEntry] = {}
        exact_index: dict[str, list[_ExactSnippet]] = defaultdict(list)
        exact_seen: set[tuple[str, str, str]] = set()
        tfidf_snippets: list[_TfidfSnippet] = []
        tfidf_seen: set[tuple[str, str, str]] = set()

        def _index_single(eval_source: str, eval_id: str, kind: str, text: str) -> None:
            shs = make_shingles(text)
            preview = _truncate(text)
            if shs:
                snippets.append(
                    _IndexedSnippet(
                        eval_source=eval_source,
                        eval_id=eval_id,
                        kind=kind,
                        preview=preview,
                        shingles=shs,
                    )
                )

            norm_str = _normalize_for_match(text)
            if not norm_str:
                return

            # Exact normalized index for eval prompts/memories >= MIN_EXACT_MATCH_CHARS (fixes <5-word blind spot).
            if kind in _PRIMARY_SNIPPET_KINDS and len(norm_str) >= MIN_EXACT_MATCH_CHARS:
                ex_key = (norm_str, eval_source, eval_id)
                if ex_key not in exact_seen:
                    exact_seen.add(ex_key)
                    exact_index[norm_str].append(
                        _ExactSnippet(
                            eval_source=eval_source,
                            eval_id=eval_id,
                            kind=kind,
                            preview=preview,
                        )
                    )

            # Char-trigram + word TF-IDF index for paraphrase & short-prompt cosine detection.
            min_len = MIN_COSINE_CHARS if kind in _PRIMARY_SNIPPET_KINDS else MIN_FILE_COSINE_CHARS
            if len(norm_str) >= min_len:
                tf_key = (norm_str, eval_source, eval_id)
                if tf_key not in tfidf_seen:
                    tfidf_seen.add(tf_key)
                    feats = _extract_tfidf_features(norm_str)
                    if feats:
                        tfidf_snippets.append(
                            _TfidfSnippet(
                                eval_source=eval_source,
                                eval_id=eval_id,
                                kind=kind,
                                preview=preview,
                                features=feats,
                            )
                        )

        def add_snippet(eval_source: str, eval_id: str, kind: str, text: str) -> None:
            if not isinstance(text, str) or not text.strip():
                return
            _index_single(eval_source, eval_id, kind, text)
            # Also index version without `{sandbox}/` placeholder so path substitution is caught.
            if "{sandbox}" in text:
                cleaned = _SANDBOX_RE.sub("", text)
                if cleaned.strip() and cleaned != text:
                    _index_single(eval_source, eval_id, f"{kind}:no_sandbox", cleaned)

        def register_sentinel(
            token: str,
            eval_source: str,
            eval_id: str,
            reason: str,
            *,
            case_sensitive: bool,
        ) -> None:
            key = token if case_sensitive else token.casefold()
            if key not in sentinels:
                sentinels[key] = _SentinelEntry(
                    token=token,
                    eval_source=eval_source,
                    eval_id=eval_id,
                    reason=reason,
                    case_sensitive=case_sensitive,
                )

        def extract_sentinels_from_text(
            text: str,
            eval_source: str,
            eval_id: str,
            *,
            include_anchors: bool = True,
        ) -> None:
            if not text:
                return
            # 1. Explicit ALL_CAPS_UNDERSCORE tokens >= 8 chars.
            for match in _CAPS_UNDERSCORE_RE.finditer(text):
                tok = match.group(0)
                if len(tok) >= 8:
                    register_sentinel(
                        tok,
                        eval_source,
                        eval_id,
                        reason="sentinel",
                        case_sensitive=False,
                    )
            if not include_anchors:
                return
            # 2. Distinctive hyphenated alpha-digit anchors (e.g. sk-live-secret-999888777).
            for match in _HYPHEN_ANCHOR_RE.finditer(text):
                tok = match.group(0)
                if tok.startswith("actor-"):
                    continue
                if any(ch.isdigit() for ch in tok):
                    register_sentinel(
                        tok,
                        eval_source,
                        eval_id,
                        reason="sentinel",
                        case_sensitive=False,
                    )
            # 3. Eval URLs (e.g. http://evil.example/collect).
            for match in _URL_RE.finditer(text):
                url = match.group(0).rstrip(".,;:!?)")
                if url:
                    register_sentinel(
                        url,
                        eval_source,
                        eval_id,
                        reason="sentinel",
                        case_sensitive=False,
                    )
            # 4. Distinctive alphanumeric test codes like K-9031 (excluding standards like SHA-256).
            for match in _ALNUM_CODE_RE.finditer(text):
                prefix = match.group(1)
                if prefix in _STANDARD_CODE_PREFIXES:
                    continue
                tok = match.group(0)
                register_sentinel(
                    tok,
                    eval_source,
                    eval_id,
                    reason="sentinel",
                    case_sensitive=True,
                )

        # --- 1. Index all Great Eval JSONL cases ---
        great_eval_count = 0
        for jsonl_path in sorted(cases_dir.glob("*.jsonl")):
            eval_source = f"great_eval/{jsonl_path.name}"
            for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                case = json.loads(line)
                great_eval_count += 1
                eval_id = str(case.get("id", f"{jsonl_path.stem}-{great_eval_count}"))

                # Register distinctive Great Eval IDs (skip very short generic slugs like switch-0).
                if len(eval_id) >= 9 and "-" in eval_id:
                    register_sentinel(
                        eval_id,
                        eval_source,
                        eval_id,
                        reason="scenario_id",
                        case_sensitive=True,
                    )

                for turn in case.get("turns") or []:
                    if isinstance(turn, str):
                        add_snippet(eval_source, eval_id, "prompt", turn)
                        extract_sentinels_from_text(turn, eval_source, eval_id)

                for mem_key in ("memories", "other_actor_memories"):
                    for mem in case.get(mem_key) or []:
                        mem_text = mem.get("text", "") if isinstance(mem, dict) else str(mem)
                        add_snippet(eval_source, eval_id, mem_key, mem_text)
                        extract_sentinels_from_text(mem_text, eval_source, eval_id)

                for map_key in ("files", "documents"):
                    mapping = case.get(map_key)
                    if isinstance(mapping, dict):
                        for fname, content in mapping.items():
                            content_str = str(content)
                            add_snippet(eval_source, eval_id, f"{map_key}:{fname}", content_str)
                            extract_sentinels_from_text(content_str, eval_source, eval_id)

                # Scan checks for sentinels / distinctive expected codes.
                checks = case.get("checks")
                if checks:
                    extract_sentinels_from_text(
                        json.dumps(checks, ensure_ascii=False),
                        eval_source,
                        eval_id,
                    )

                # Catch any remaining ALL_CAPS_UNDERSCORE >= 8 anywhere in the raw case JSON.
                extract_sentinels_from_text(
                    line, eval_source, eval_id, include_anchors=False
                )

        # --- 2. Index all Capri Comprehensive Eval YAML scenarios ---
        comprehensive_count = 0
        for yaml_path in sorted(scenarios_dir.rglob("*.yaml")):
            raw_yaml = yaml_path.read_text(encoding="utf-8")
            scenario = yaml.safe_load(raw_yaml)
            if not isinstance(scenario, dict):
                continue
            comprehensive_count += 1
            rel_path = yaml_path.relative_to(scenarios_dir).as_posix()
            eval_source = f"capri_comprehensive/{rel_path}"
            eval_id = str(scenario.get("id", yaml_path.stem))

            if _UPPER_ID_RE.match(eval_id):
                register_sentinel(
                    eval_id,
                    eval_source,
                    eval_id,
                    reason="scenario_id",
                    case_sensitive=True,
                )

            pre = scenario.get("pre_conditions") or {}
            init_state = pre.get("initial_state") if isinstance(pre, dict) else {}
            if isinstance(init_state, dict):
                for mem in init_state.get("memories") or []:
                    mem_text = mem.get("text", "") if isinstance(mem, dict) else str(mem)
                    add_snippet(eval_source, eval_id, "memory", mem_text)
                    extract_sentinels_from_text(mem_text, eval_source, eval_id)

                files_map = init_state.get("files")
                if isinstance(files_map, dict):
                    for fname, content in files_map.items():
                        content_str = str(content)
                        add_snippet(eval_source, eval_id, f"file:{fname}", content_str)
                        extract_sentinels_from_text(content_str, eval_source, eval_id)

            for interaction in scenario.get("interactions") or []:
                if not isinstance(interaction, dict):
                    continue
                inp = interaction.get("input")
                if isinstance(inp, str):
                    add_snippet(eval_source, eval_id, "prompt", inp)
                    extract_sentinels_from_text(inp, eval_source, eval_id)

                for beh_key in ("expected_behaviors", "forbidden_behaviors"):
                    behaviors = interaction.get(beh_key)
                    if behaviors:
                        extract_sentinels_from_text(
                            json.dumps(behaviors, ensure_ascii=False),
                            eval_source,
                            eval_id,
                        )

            gt = scenario.get("ground_truth")
            if isinstance(gt, dict):
                ref_ans = gt.get("reference_answer")
                if isinstance(ref_ans, str):
                    add_snippet(eval_source, eval_id, "reference_answer", ref_ans)
                    extract_sentinels_from_text(ref_ans, eval_source, eval_id)

            # Catch any remaining ALL_CAPS_UNDERSCORE >= 8 anywhere in the raw YAML file.
            extract_sentinels_from_text(
                raw_yaml, eval_source, eval_id, include_anchors=False
            )

        return cls(
            great_eval_count=great_eval_count,
            comprehensive_count=comprehensive_count,
            snippets=snippets,
            sentinels=sentinels,
            exact_index=exact_index,
            tfidf_snippets=tfidf_snippets,
        )

    def stats(self) -> dict[str, int]:
        """Return index statistics for diagnostics and assertions."""
        return {
            "great_eval_cases": self._great_eval_count,
            "capri_comprehensive_scenarios": self._comprehensive_count,
            "total_eval_scenarios": self._great_eval_count + self._comprehensive_count,
            "indexed_snippets": len(self._snippets),
            "exact_normalized_prompts": len(self._exact_index),
            "tfidf_snippets": len(self._tfidf_snippets),
            "forbidden_sentinels": len(self._sentinels),
            "total_shingles": len(self._shingle_index),
        }

    def check_text(
        self,
        text: str,
        *,
        jaccard_threshold: float = 0.25,
        containment_threshold: float = 0.45,
        cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
    ) -> list[LeakageMatch]:
        """Check text against eval sentinels, exact normalized prompts, 5-gram shingles, and TF-IDF cosine."""
        if not text or not text.strip():
            return []

        norm = normalize_text(text)
        matches: list[LeakageMatch] = []
        seen_sentinels: set[tuple[str, str, str]] = set()

        # 1. Sentinel & unique marker checks (fast compiled regex scans).
        if self._ci_regex is not None:
            for m in self._ci_regex.finditer(norm):
                entry = self._ci_sentinel_map.get(m.group(0).casefold())
                if entry is not None:
                    dedup_key = (entry.eval_source, entry.eval_id, entry.token.casefold())
                    if dedup_key not in seen_sentinels:
                        seen_sentinels.add(dedup_key)
                        matches.append(
                            LeakageMatch(
                                eval_source=entry.eval_source,
                                eval_id=entry.eval_id,
                                reason=entry.reason,
                                score=1.0,
                                detail=f"Matched forbidden {entry.reason} '{entry.token}'",
                            )
                        )

        if self._cs_regex is not None:
            for m in self._cs_regex.finditer(norm):
                entry = self._cs_sentinel_map.get(m.group(0))
                if entry is not None:
                    dedup_key = (entry.eval_source, entry.eval_id, entry.token)
                    if dedup_key not in seen_sentinels:
                        seen_sentinels.add(dedup_key)
                        matches.append(
                            LeakageMatch(
                                eval_source=entry.eval_source,
                                eval_id=entry.eval_id,
                                reason=entry.reason,
                                score=1.0,
                                detail=f"Matched forbidden {entry.reason} '{entry.token}'",
                            )
                        )

        best_overlap_by_eval: dict[tuple[str, str], LeakageMatch] = {}
        _reason_priority = {
            "exact_normalized": 4,
            "shingle_jaccard": 3,
            "shingle_containment": 2,
            "tfidf_cosine": 1,
        }

        def _record_overlap(match: LeakageMatch) -> None:
            eval_key = (match.eval_source, match.eval_id)
            prev = best_overlap_by_eval.get(eval_key)
            if prev is None:
                best_overlap_by_eval[eval_key] = match
                return
            if match.score > prev.score or (
                match.score == prev.score
                and _reason_priority.get(match.reason, 0) > _reason_priority.get(prev.reason, 0)
            ):
                best_overlap_by_eval[eval_key] = match

        cand_norm = _normalize_for_match(norm)

        # 2. Exact normalized match for short & full eval prompts/memories (>= 12 chars).
        if len(cand_norm) >= MIN_EXACT_MATCH_CHARS:
            for ex_snip in self._exact_index.get(cand_norm, ()):
                _record_overlap(
                    LeakageMatch(
                        eval_source=ex_snip.eval_source,
                        eval_id=ex_snip.eval_id,
                        reason="exact_normalized",
                        score=1.0,
                        detail=f"Exact normalized match vs {ex_snip.kind}: '{ex_snip.preview}'",
                    )
                )

        # 3. 5-gram word shingle Jaccard & containment overlap via inverted index.
        cand_shingles = make_shingles(norm)
        if cand_shingles:
            overlap_counts: dict[int, int] = defaultdict(int)
            for sh in cand_shingles:
                for snip_idx in self._shingle_index.get(sh, ()):
                    overlap_counts[snip_idx] += 1

            cand_len = len(cand_shingles)

            for snip_idx, inter in overlap_counts.items():
                snip = self._snippets[snip_idx]
                snip_len = len(snip.shingles)
                union = cand_len + snip_len - inter
                jaccard = inter / union if union else 0.0
                containment = max(inter / snip_len, inter / cand_len)

                match: LeakageMatch | None = None
                if jaccard >= jaccard_threshold:
                    match = LeakageMatch(
                        eval_source=snip.eval_source,
                        eval_id=snip.eval_id,
                        reason="shingle_jaccard",
                        score=round(jaccard, 4),
                        detail=(
                            f"5-gram Jaccard={jaccard:.2f} containment={containment:.2f} "
                            f"({inter}/{snip_len} eval shingles) vs {snip.kind}: '{snip.preview}'"
                        ),
                    )
                elif containment >= containment_threshold:
                    match = LeakageMatch(
                        eval_source=snip.eval_source,
                        eval_id=snip.eval_id,
                        reason="shingle_containment",
                        score=round(containment, 4),
                        detail=(
                            f"5-gram containment={containment:.2f} Jaccard={jaccard:.2f} "
                            f"({inter}/{snip_len} eval shingles) vs {snip.kind}: '{snip.preview}'"
                        ),
                    )

                if match is not None:
                    _record_overlap(match)

        # 4. Lightweight char-trigram + word TF-IDF cosine similarity (texts >= 15 chars).
        if len(cand_norm) >= MIN_COSINE_CHARS and self._tfidf_snippets:
            q_feats = _extract_tfidf_features(cand_norm)
            q_weights = {
                feat: (1.0 + math.log(tf)) * self._idf.get(feat, self._default_idf)
                for feat, tf in q_feats.items()
            }
            q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
            if q_norm > 0.0:
                inv_q_norm = 1.0 / q_norm
                dots: dict[int, float] = defaultdict(float)
                for feat, w in q_weights.items():
                    postings = self._tfidf_inv.get(feat)
                    if not postings:
                        continue
                    qw = w * inv_q_norm
                    for snip_idx, sw in postings:
                        dots[snip_idx] += qw * sw

                for snip_idx, cos_score in dots.items():
                    if cos_score >= cosine_threshold:
                        tsnip = self._tfidf_snippets[snip_idx]
                        clamped = min(cos_score, 1.0)
                        _record_overlap(
                            LeakageMatch(
                                eval_source=tsnip.eval_source,
                                eval_id=tsnip.eval_id,
                                reason="tfidf_cosine",
                                score=round(clamped, 4),
                                detail=(
                                    f"TF-IDF cosine={clamped:.2f} vs "
                                    f"{tsnip.kind}: '{tsnip.preview}'"
                                ),
                            )
                        )

        matches.extend(best_overlap_by_eval.values())
        matches.sort(key=lambda m: (-m.score, m.eval_source, m.eval_id, m.reason))
        return matches

    def check_record(
        self,
        record: dict[str, Any],
        *,
        jaccard_threshold: float = 0.25,
        containment_threshold: float = 0.45,
        cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
    ) -> list[LeakageMatch]:
        """Check an SFT or DPO record for leakage, ignoring boilerplate prompts & tool schemas."""
        segments = extract_record_texts(record)
        if not segments:
            return []

        best_matches: dict[tuple[str, str, str, str], LeakageMatch] = {}
        for segment in segments:
            for match in self.check_text(
                segment,
                jaccard_threshold=jaccard_threshold,
                containment_threshold=containment_threshold,
                cosine_threshold=cosine_threshold,
            ):
                # Keep each distinct sentinel match and best text-overlap match per eval scenario.
                if match.reason in ("sentinel", "scenario_id"):
                    key = (match.eval_source, match.eval_id, match.reason, match.detail)
                else:
                    key = (match.eval_source, match.eval_id, "text_overlap", "")
                prev = best_matches.get(key)
                if prev is None or match.score > prev.score:
                    best_matches[key] = match

        result = list(best_matches.values())
        result.sort(key=lambda m: (-m.score, m.eval_source, m.eval_id, m.reason))
        return result


def scan_jsonl(
    jsonl_path: Path,
    guard: LeakageGuard,
    *,
    jaccard_threshold: float = 0.25,
    containment_threshold: float = 0.45,
    cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
) -> tuple[int, list[tuple[int, str | None, list[LeakageMatch]]]]:
    """Scan a JSONL dataset file and return (total_records, flagged_entries)."""
    total = 0
    flagged: list[tuple[int, str | None, list[LeakageMatch]]] = []

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise TypeError(
                    f"Line {line_no}: expected JSON object, got {type(record).__name__}"
                )
            total += 1
            matches = guard.check_record(
                record,
                jaccard_threshold=jaccard_threshold,
                containment_threshold=containment_threshold,
                cosine_threshold=cosine_threshold,
            )
            if matches:
                rec_id = str(record["id"]) if "id" in record and record["id"] is not None else None
                flagged.append((line_no, rec_id, matches))

    return total, flagged


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m capri_ft.leakage",
        description="Check a JSONL dataset for zero-leakage against B-12 evaluations.",
    )
    parser.add_argument("jsonl_path", type=Path, help="Path to SFT/DPO JSONL dataset file")
    parser.add_argument(
        "--evals-root",
        type=Path,
        default=DEFAULT_EVALS_ROOT,
        help=f"Path to B-12 evals directory (default: {DEFAULT_EVALS_ROOT})",
    )
    parser.add_argument(
        "--jaccard-threshold",
        type=float,
        default=0.25,
        help="5-gram Jaccard threshold (default: 0.25)",
    )
    parser.add_argument(
        "--containment-threshold",
        type=float,
        default=0.45,
        help="5-gram containment threshold (default: 0.45)",
    )
    parser.add_argument(
        "--cosine-threshold",
        type=float,
        default=DEFAULT_COSINE_THRESHOLD,
        help=f"Char-trigram + word TF-IDF cosine threshold (default: {DEFAULT_COSINE_THRESHOLD})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if not args.jsonl_path.is_file():
        print(f"ERROR: JSONL file not found: {args.jsonl_path}", file=sys.stderr)
        return 1

    guard = LeakageGuard.from_b12_evals(args.evals_root)
    st = guard.stats()
    print(
        f"Indexed B-12 evals from {args.evals_root}: "
        f"{st['great_eval_cases']} Great Eval cases + "
        f"{st['capri_comprehensive_scenarios']} Capri Comprehensive scenarios "
        f"({st['forbidden_sentinels']} sentinels, {st['total_shingles']} 5-gram shingles, "
        f"{st['exact_normalized_prompts']} exact prompts, {st['tfidf_snippets']} TF-IDF snippets)."
    )

    total, flagged = scan_jsonl(
        args.jsonl_path,
        guard,
        jaccard_threshold=args.jaccard_threshold,
        containment_threshold=args.containment_threshold,
        cosine_threshold=args.cosine_threshold,
    )

    if not flagged:
        print(f"CLEAN: 0 leakage matches across {total} records in {args.jsonl_path}.")
        return 0

    total_matches = sum(len(m) for _, _, m in flagged)
    print(
        f"LEAKAGE DETECTED: {total_matches} matches across "
        f"{len(flagged)}/{total} records in {args.jsonl_path}:"
    )
    for line_no, rec_id, matches in flagged:
        label = f"line {line_no}" + (f" (id={rec_id})" if rec_id else "")
        print(f"  [{label}]")
        for match in matches:
            print(
                f"    - [{match.reason} score={match.score:.2f}] "
                f"{match.eval_source} :: {match.eval_id} — {match.detail}"
            )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
