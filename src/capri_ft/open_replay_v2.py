"""SFT v2 Open Replay dataset builder (Apache-2.0 / CC-BY general dialogues only).

Addresses SFT v1's ``actual_open_ratio = 0.0`` gap following Google's Gemma tuning
recommendation (5–15% general dialogue replay to prevent catastrophic forgetting).

Sources (strictly Apache-2.0, license + pinned HF revision recorded in every row's ``source``):
  a) ``CohereLabs/aya_dataset`` (Apache-2.0) — human Ukrainian dialogues (~60% of replay target).
  b) ``OpenAssistant/oasst2`` (Apache-2.0) — top-ranked human English general instructions (~25%).
  c) Optional self-replay JSONL from base ``google/gemma-4-E4B-it`` (Apache-2.0) — short multi-turn
     uk/en dialogues (~15%, generated in a separate planned Colab step via
     ``scripts/generate_self_replay_v2.py``). When omitted on CPU-only prep, Aya UK and OASST2 EN
     scale proportionally (preserving the ~70.6% UK / ~29.4% EN split) so ``train.jsonl`` already
     reaches the ~12% replay target (~230 rows alongside 1,715 Capri train rows).

Filters enforced on EVERY row:
  - ``"tools": []`` and neutral system prompt (no Capri persona / B-12 protocol).
  - Assistant reply length: ``20 <= len(reply) <= 1200`` characters (configurable).
  - Zero boilerplate AI-disclaimer / canned refusal templates (UK and EN).
  - Strict prompt↔reply language match (``uk`` ↔ ``uk`` with zero RU-drift; ``en`` ↔ ``en``).
  - Zero forbidden Gemma/thinking tags or OCR soft-hyphen corruption.
  - Deduplication by normalized user-turn hash AND reply skeleton, plus strict exclusion of any
    overlap with ``data/open_smoke.jsonl`` and ``data/smoke_v01/*``.
  - Mandatory ``LeakageGuard`` check against B-12 evals (0 hits; fail-closed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from capri_ft.dataset_mixer import assistant_reply_skeleton
from capri_ft.open_datasets import (
    contains_forbidden_markers,
    is_blocked_by_leakage_guard,
    load_leakage_guard,
    user_turn_hash,
)
from capri_ft.teacher_gates import (
    SmokeOverlapIndex,
    _RU_LETTER_RE,
    _RU_LEXICAL_RE,
    strip_code_and_paths,
)

AYA_DATASET_REPO = "CohereLabs/aya_dataset"
AYA_DATASET_REVISION = "f9ea04583f02a8f86404ff6c58bf75fe637df8a2"
AYA_DATASET_LICENSE = "Apache-2.0"

OASST2_DATASET_REPO = "OpenAssistant/oasst2"
OASST2_DATASET_REVISION = "179dd21fc55192153d94adb0e0ce8f69e222bf75"
OASST2_DATASET_LICENSE = "Apache-2.0"

GEMMA4_SELF_REPLAY_MODEL = "google/gemma-4-E4B-it"
GEMMA4_SELF_REPLAY_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
GEMMA4_SELF_REPLAY_LICENSE = "Apache-2.0"

NEUTRAL_UK_SYSTEM_PROMPT = (
    "Ти — корисний асистент. Відповідай природною українською мовою, точно, стисло й по суті."
)
NEUTRAL_EN_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer clearly, accurately, and concisely."
)

_BOILERPLATE_REFUSAL_RE = re.compile(
    r"(?:"
    r"як\s+(?:велика\s+)?(?:мовна\s+модель|модель\s+штучного\s+інтелекту|штучний\s+інтелект)"
    r"|я\s*(?:—|-|є|лише|просто)\s*(?:штучний\s+інтелект|мовна\s+модель|комп'ютерна\s+програма|нейромережа)"
    r"|я\s+не\s+маю\s+(?:почуттів|емоцій|особист(?:ої|их)\s+(?:думк|вподобан)|свідомості|доступу\s+до\s+інтернету)"
    r"|(?:вибачте|перепрошую|на\s+жаль),?\s+(?:але\s+)?я\s+не\s+можу\s+(?:допомогти|надати|виконати|відповісти)"
    r"|as\s+an\s+(?:ai|artificial\s+intelligence)(?:\s+language)?\s+model"
    r"|i\s+am\s+an?\s+(?:ai|artificial\s+intelligence)\s+(?:language\s+)?model"
    r"|i\s+(?:do\s+not|don't)\s+have\s+personal\s+(?:opinions|feelings|preferences|beliefs)"
    r"|my\s+knowledge\s+cutoff"
    r"|i(?:'m|\s+am)\s+sorry,?\s+(?:but\s+)?i\s+(?:cannot|can't)\s+(?:fulfill|assist|help|provide|comply|answer)"
    r"|i\s+apologize,?\s+but\s+i\s+(?:cannot|can't)\s+(?:fulfill|assist|help|provide|comply)"
    r"|i\s+cannot\s+fulfill\s+this\s+request"
    r")",
    re.IGNORECASE,
)

_WIKI_CONTINUATION_STUB_RE = re.compile(
    r"(?:^|[\s.,;!?])(?:"
    r"нап[иім]\w*\s+продовж\w*"
    r"|продовж(?:и|те|іть|уй\w*|ен\w*)"
    r"|заверш(?:и|іть|уй\w*)"
    r"|закінч(?:и|іть|уй\w*)"
    r"|допиш(?:и|іть)"
    r"|write\s+a\s+continuation"
    r"|continue\s+(?:this|the)\s+(?:text|paragraph|sentence)"
    r")\b",
    re.IGNORECASE,
)
_EN_INSTRUCTION_PREFIX_RE = re.compile(r"^\s*[A-Za-z]+(?:\s+[A-Za-z]+)+")

_CONFLICTING_IDENTITY_OR_PRIVACY_RE = re.compile(
    r"(?:"
    r"\bopen\s*assistant\b"
    r"|\blaion(?:\s*ai)?\b"
    r"|\bchatgpt\b"
    r"|\bopenai\b"
    r"|\banthropic\b"
    r"|\bgoogle\s+bard\b"
    r"|\bopen-assistant\.io\b"
    r"|introduce\s+yourself"
    r"|who\s+(?:are|created|made|built|developed|trained)\s+you\b"
    r"|what\s+is\s+your\s+name\b"
    r"|tell\s+me\s+about\s+yourself\b"
    r"|difference\s+between\s+you\s+and\b"
    r"|i\s+am\s+(?:an?\s+)?(?:open[- ]source|ai|artificial\s+intelligence|chat|virtual|digital|helpful)\s+(?:assistant|chatbot|bot|model)\b"
    r"|i\s+was\s+(?:created|developed|trained|built)\s+by\b"
    r"|privacy\s*(?:policy|model)"
    r"|data\s+retention"
    r"|revoke\s+consent"
    r"|(?:persist|store|retain|save|log|delete|access|process)\s+(?:my|your|our|user'?s?)\s+(?:private\s+|personal\s+)?(?:data|information|conversations?|chats?|messages?|history|memor(?:y|ies))"
    r"|how\s+long\s+are\s+(?:our|my|your)\s+(?:conversations?|chats?|messages?|data)\s+(?:stored|kept|retained)"
    r"|deleted\s+once\s+the\s+conversation\s+is\s+over"
    r"|do\s+not\s+(?:store|retain|save|remember|have\s+access\s+to)\s+(?:your|user|personal|private)\s+(?:data|conversations?|information|memor(?:y|ies))"
    r"|(?:хто\s+ти|як\s+тебе\s+звати|представся|розкажи\s+про\s+себе|хто\s+тебе\s+створив)"
    r"|політик\w*\s+конфіденційност"
    r"|зберіга\w*\s+(?:мої|ваші|персональні|приватні)\s+дані"
    r")",
    re.IGNORECASE,
)

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁёІіЇїЄєҐґ]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)


@dataclass(frozen=True)
class OpenReplayV2Config:
    """Configuration for building SFT v2 Apache-2.0 open replay JSONL."""

    aya_uk_target: int = 162
    en_target: int = 68
    self_replay_target: int = 0
    max_reply_chars: int = 1200
    min_reply_chars: int = 20
    max_prompt_chars: int = 1500
    min_prompt_chars: int = 6
    max_scan_per_source: int = 250_000
    seed: int = 20261210
    aya_repo: str = AYA_DATASET_REPO
    aya_revision: str = AYA_DATASET_REVISION
    aya_license: str = AYA_DATASET_LICENSE
    en_repo: str = OASST2_DATASET_REPO
    en_revision: str = OASST2_DATASET_REVISION
    en_license: str = OASST2_DATASET_LICENSE
    self_replay_jsonl: Path | None = None
    exclude_jsonl: tuple[Path, ...] = ()
    use_leakage_guard: bool = True
    evals_root: Path | None = None


def _make_source_tag(repo: str, revision: str, license_name: str) -> str:
    return f"{repo}@{revision}|license={license_name}"


def _make_record_id(prefix: str, payload: str) -> str:
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]}"


def is_clean_uk_text(text: str) -> bool:
    """Verify text is predominantly Ukrainian Cyrillic with zero Russian letters/lexical drift."""
    if not isinstance(text, str) or not text.strip():
        return False
    if "\xad" in text:  # OCR soft-hyphen corruption
        return False
    prose = strip_code_and_paths(text)
    letters = _LETTER_RE.findall(prose)
    if len(letters) < 4:
        return False
    cyr = _CYRILLIC_RE.findall(prose)
    if len(cyr) / len(letters) < 0.65:
        return False
    if _RU_LETTER_RE.search(prose) or _RU_LEXICAL_RE.search(prose):
        return False
    return True


def is_clean_en_text(text: str) -> bool:
    """Verify text is predominantly English Latin with zero Cyrillic characters."""
    if not isinstance(text, str) or not text.strip():
        return False
    if "\xad" in text:
        return False
    prose = strip_code_and_paths(text)
    if _CYRILLIC_RE.search(prose):
        return False
    letters = _LETTER_RE.findall(prose)
    if len(letters) < 4:
        return False
    latin = _LATIN_RE.findall(prose)
    if len(latin) / len(letters) < 0.85:
        return False
    return True


def is_boilerplate_refusal(text: str) -> bool:
    return bool(_BOILERPLATE_REFUSAL_RE.search(text or ""))


def has_conflicting_identity_or_privacy(text: str) -> bool:
    return bool(_CONFLICTING_IDENTITY_OR_PRIVACY_RE.search(text or ""))


def is_continuation_stub_prompt(text: str) -> bool:
    head = (text or "")[:120]
    return bool(_WIKI_CONTINUATION_STUB_RE.search(head))


def _validate_dialogue_turns(
    turns: Sequence[tuple[str, str]],
    *,
    lang: str,
    min_prompt_chars: int = 6,
    max_prompt_chars: int = 1500,
    min_reply_chars: int = 20,
    max_reply_chars: int = 1200,
) -> bool:
    if not turns:
        return False
    lang_check = is_clean_uk_text if lang == "uk" else is_clean_en_text
    for user_text, assistant_text in turns:
        if not (min_prompt_chars <= len(user_text) <= max_prompt_chars):
            return False
        if not (min_reply_chars <= len(assistant_text) <= max_reply_chars):
            return False
        if contains_forbidden_markers(user_text) or contains_forbidden_markers(assistant_text):
            return False
        if is_boilerplate_refusal(assistant_text):
            return False
        if has_conflicting_identity_or_privacy(user_text) or has_conflicting_identity_or_privacy(assistant_text):
            return False
        if not lang_check(user_text) or not lang_check(assistant_text):
            return False
    return True


def map_aya_uk_replay_record(
    record: dict[str, Any],
    *,
    repo: str = AYA_DATASET_REPO,
    revision: str = AYA_DATASET_REVISION,
    license_name: str = AYA_DATASET_LICENSE,
    max_reply_chars: int = 1200,
    min_reply_chars: int = 20,
    max_prompt_chars: int = 1500,
    min_prompt_chars: int = 6,
) -> dict[str, Any] | None:
    """Map one Ukrainian ``CohereLabs/aya_dataset`` row into canonical SFT v2 replay format."""
    if not isinstance(record, dict):
        return None
    lang_code = record.get("language_code")
    if lang_code is not None and str(lang_code).strip().lower() not in {"ukr", "uk"}:
        return None
    lang_alt = record.get("lang")
    if lang_alt is not None and str(lang_alt).strip().lower() not in {"ukr", "uk"}:
        return None
    ann_type = str(record.get("annotation_type") or "").strip().lower()
    if "re-annotation" in ann_type:
        return None

    user_raw = record.get("inputs") or record.get("prompt") or record.get("user")
    asst_raw = record.get("targets") or record.get("response") or record.get("assistant")
    if not isinstance(user_raw, str) or not isinstance(asst_raw, str):
        return None
    user_text = user_raw.strip()
    asst_text = asst_raw.strip()
    if is_continuation_stub_prompt(user_text) or _EN_INSTRUCTION_PREFIX_RE.match(user_text):
        return None
    # Reject mid-sentence continuation fragments starting with a lowercase letter
    if asst_text and asst_text[0].islower():
        return None

    if not _validate_dialogue_turns(
        [(user_text, asst_text)],
        lang="uk",
        min_prompt_chars=min_prompt_chars,
        max_prompt_chars=max_prompt_chars,
        min_reply_chars=min_reply_chars,
        max_reply_chars=max_reply_chars,
    ):
        return None

    source_tag = _make_source_tag(repo, revision, license_name)
    rec_id = _make_record_id("replay_aya_uk", f"{source_tag}\n{user_text}\n{asst_text}")
    meta: dict[str, Any] = {
        "upstream_dataset": repo,
        "upstream_revision": revision,
        "upstream_license": license_name,
    }
    if record.get("annotation_type") is not None:
        meta["annotation_type"] = str(record["annotation_type"])
    return {
        "id": rec_id,
        "source": source_tag,
        "category": "open_replay_uk",
        "language": "uk",
        "metadata": meta,
        "tools": [],
        "messages": [
            {"role": "system", "content": NEUTRAL_UK_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": asst_text},
        ],
    }


def extract_oasst2_en_dialogues(
    records: Iterable[dict[str, Any]],
    *,
    max_rows: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Extract STRICTLY rank==0 English prompter->assistant pairs/threads from OASST2 (NO rank fallback)."""
    by_id: dict[str, dict[str, Any]] = {}
    children: dict[str, list[dict[str, Any]]] = {}
    roots: list[dict[str, Any]] = []

    for idx, row in enumerate(records):
        if max_rows is not None and idx >= max_rows:
            break
        if not isinstance(row, dict):
            continue
        if str(row.get("lang") or "").strip().lower() != "en":
            continue
        if row.get("deleted") is True or row.get("review_result") is False:
            continue
        raw_syn = row.get("synthetic")
        if raw_syn is True or (isinstance(raw_syn, str) and raw_syn.strip().lower() == "true"):
            continue
        msg_id = row.get("message_id")
        text = row.get("text")
        role = str(row.get("role") or "").strip().lower()
        if not isinstance(msg_id, str) or not msg_id or not isinstance(text, str) or not text.strip():
            continue
        if role not in {"prompter", "assistant"}:
            continue
        raw_rank = row.get("rank")
        rank = int(raw_rank) if isinstance(raw_rank, (int, float)) and not isinstance(raw_rank, bool) else None
        node = {
            "message_id": msg_id,
            "parent_id": row.get("parent_id"),
            "role": role,
            "text": text.strip(),
            "rank": rank,
        }
        by_id[msg_id] = node
        parent_id = node["parent_id"]
        if isinstance(parent_id, str) and parent_id:
            children.setdefault(parent_id, []).append(node)
        elif role == "prompter":
            roots.append(node)

    for root in roots:
        # Walk up to 2 user/assistant turns strictly along rank==0 assistant branches (NO rank fallback).
        turns: list[tuple[str, str]] = []
        msg_ids: list[str] = []
        asst_ranks: list[int] = []
        cur_user = root
        for _ in range(2):
            asst_kids = sorted(
                [
                    c
                    for c in children.get(cur_user["message_id"], [])
                    if c["role"] == "assistant" and c["rank"] == 0
                ],
                key=lambda c: c["message_id"],
            )
            if not asst_kids:
                break
            best_asst = asst_kids[0]
            turns.append((cur_user["text"], best_asst["text"]))
            msg_ids.extend([cur_user["message_id"], best_asst["message_id"]])
            asst_ranks.append(0)
            next_users = sorted(
                [c for c in children.get(best_asst["message_id"], []) if c["role"] == "prompter"],
                key=lambda c: (c["rank"] if c["rank"] is not None else 999, c["message_id"]),
            )
            if not next_users:
                break
            cur_user = next_users[0]

        if len(turns) == 1:
            yield {
                "lang": "en",
                "prompt": turns[0][0],
                "response": turns[0][1],
                "upstream_message_ids": msg_ids,
                "upstream_assistant_ranks": asst_ranks,
            }
        elif len(turns) >= 2:
            yield {
                "lang": "en",
                "turns": turns,
                "upstream_message_ids": msg_ids,
                "upstream_assistant_ranks": asst_ranks,
            }


def map_oasst2_en_replay_record(
    record: dict[str, Any],
    *,
    repo: str = OASST2_DATASET_REPO,
    revision: str = OASST2_DATASET_REVISION,
    license_name: str = OASST2_DATASET_LICENSE,
    max_reply_chars: int = 1200,
    min_reply_chars: int = 20,
    max_prompt_chars: int = 1500,
    min_prompt_chars: int = 6,
) -> dict[str, Any] | None:
    """Map one English OASST2 single-turn or multi-turn dialogue to canonical SFT v2 format."""
    if not isinstance(record, dict):
        return None
    if record.get("lang") is not None and str(record["lang"]).strip().lower() != "en":
        return None
    raw_syn = record.get("synthetic")
    if raw_syn is True or (isinstance(raw_syn, str) and raw_syn.strip().lower() == "true"):
        return None

    turns: list[tuple[str, str]] = []
    if isinstance(record.get("turns"), list):
        for pair in record["turns"]:
            if (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and isinstance(pair[0], str)
                and isinstance(pair[1], str)
            ):
                turns.append((pair[0].strip(), pair[1].strip()))
    else:
        p = record.get("prompt") or record.get("instruction") or record.get("user")
        r = record.get("response") or record.get("output") or record.get("assistant")
        if isinstance(p, str) and isinstance(r, str):
            turns.append((p.strip(), r.strip()))

    if not _validate_dialogue_turns(
        turns,
        lang="en",
        min_prompt_chars=min_prompt_chars,
        max_prompt_chars=max_prompt_chars,
        min_reply_chars=min_reply_chars,
        max_reply_chars=max_reply_chars,
    ):
        return None

    messages: list[dict[str, Any]] = [{"role": "system", "content": NEUTRAL_EN_SYSTEM_PROMPT}]
    for u_txt, a_txt in turns:
        messages.append({"role": "user", "content": u_txt})
        messages.append({"role": "assistant", "content": a_txt})

    source_tag = _make_source_tag(repo, revision, license_name)
    rec_id = _make_record_id(
        "replay_oasst2_en",
        f"{source_tag}\n{json.dumps(turns, ensure_ascii=False)}",
    )
    meta: dict[str, Any] = {
        "upstream_dataset": repo,
        "upstream_revision": revision,
        "upstream_license": license_name,
    }
    if isinstance(record.get("upstream_message_ids"), list):
        meta["upstream_message_ids"] = [str(x) for x in record["upstream_message_ids"]]
    if isinstance(record.get("upstream_assistant_ranks"), list):
        meta["upstream_assistant_ranks"] = [int(x) for x in record["upstream_assistant_ranks"]]
    return {
        "id": rec_id,
        "source": source_tag,
        "category": "open_replay_en",
        "language": "en",
        "metadata": meta,
        "tools": [],
        "messages": messages,
    }


def validate_self_replay_record(
    record: dict[str, Any],
    *,
    max_reply_chars: int = 1200,
    min_reply_chars: int = 20,
    max_prompt_chars: int = 1500,
    min_prompt_chars: int = 6,
) -> dict[str, Any] | None:
    """Validate and normalize a Gemma 4 E4B-it self-replay multi-turn record."""
    if not isinstance(record, dict):
        return None
    lang = str(record.get("language") or "").strip().lower()
    if lang not in {"uk", "en"}:
        return None
    msgs = record.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        return None
    turns: list[tuple[str, str]] = []
    pending_u: str | None = None
    for m in msgs:
        if not isinstance(m, dict):
            return None
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            continue
        if role == "user" and isinstance(content, str):
            if pending_u is not None:
                return None
            pending_u = content.strip()
        elif role == "assistant" and isinstance(content, str):
            if pending_u is None or m.get("tool_calls"):
                return None
            turns.append((pending_u, content.strip()))
            pending_u = None
        else:
            return None
    if pending_u is not None or not turns:
        return None
    if not _validate_dialogue_turns(
        turns,
        lang=lang,
        min_prompt_chars=min_prompt_chars,
        max_prompt_chars=max_prompt_chars,
        min_reply_chars=min_reply_chars,
        max_reply_chars=max_reply_chars,
    ):
        return None

    sys_prompt = NEUTRAL_UK_SYSTEM_PROMPT if lang == "uk" else NEUTRAL_EN_SYSTEM_PROMPT
    source_tag = str(record.get("source") or "").strip()
    if "license=" not in source_tag:
        source_tag = _make_source_tag(
            GEMMA4_SELF_REPLAY_MODEL,
            GEMMA4_SELF_REPLAY_REVISION,
            GEMMA4_SELF_REPLAY_LICENSE,
        )
    out_messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    for u_txt, a_txt in turns:
        out_messages.append({"role": "user", "content": u_txt})
        out_messages.append({"role": "assistant", "content": a_txt})
    rec_id = str(
        record.get("id")
        or _make_record_id(
            f"replay_self_{lang}",
            f"{source_tag}\n{json.dumps(turns, ensure_ascii=False)}",
        )
    )
    return {
        "id": rec_id,
        "source": source_tag,
        "category": f"open_replay_self_{lang}",
        "language": lang,
        "tools": [],
        "messages": out_messages,
    }


def _stream_hf_dataset_pinned(
    repo: str,
    config_name: str | None = None,
    split: str = "train",
    revision: str | None = None,
) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if revision:
        kwargs["revision"] = revision
    if config_name:
        ds = load_dataset(repo, config_name, **kwargs)
    else:
        ds = load_dataset(repo, **kwargs)
    return iter(ds)


def build_open_replay_v2(
    config: OpenReplayV2Config,
    *,
    out_path: Path,
    report_path: Path | None = None,
    dataset_loader: Callable[..., Iterable[dict[str, Any]]] | None = None,
    leakage_guard: Any = None,
) -> dict[str, Any]:
    """Stream, filter, deduplicate, leakage-check, and write SFT v2 Apache-2.0 replay JSONL."""
    loader = dataset_loader if dataset_loader is not None else _stream_hf_dataset_pinned
    guard = load_leakage_guard(
        leakage_guard,
        enabled=config.use_leakage_guard,
        evals_root=config.evals_root,
    )
    smoke_idx = (
        SmokeOverlapIndex([p for p in config.exclude_jsonl if Path(p).is_file()])
        if config.exclude_jsonl
        else None
    )

    seen_user_hashes: set[str] = set()
    skeleton_counts: Counter[str] = Counter()
    stats: dict[str, int] = {
        "aya_uk_scanned": 0,
        "aya_uk_kept": 0,
        "oasst2_en_scanned": 0,
        "oasst2_en_kept": 0,
        "self_replay_scanned": 0,
        "self_replay_kept": 0,
        "dropped_filter": 0,
        "dropped_duplicate": 0,
        "dropped_skeleton": 0,
        "dropped_smoke_overlap": 0,
        "dropped_leakage": 0,
    }

    def _collect(
        *,
        stream: Iterable[dict[str, Any]],
        mapper: Callable[[dict[str, Any]], dict[str, Any] | None],
        target: int,
        scanned_key: str,
        kept_key: str,
        max_scan: int,
    ) -> list[dict[str, Any]]:
        if target <= 0:
            return []
        # Collect up to 3x target candidates so deterministic seeded sampling spreads across dataset
        pool_cap = max(target, target * 3)
        pool: list[dict[str, Any]] = []
        n_scanned = 0
        for row in stream:
            if len(pool) >= pool_cap or n_scanned >= max_scan:
                break
            n_scanned += 1
            stats[scanned_key] += 1
            mapped = mapper(row)
            if mapped is None:
                stats["dropped_filter"] += 1
                continue
            uh = user_turn_hash(mapped["messages"])
            if uh in seen_user_hashes:
                stats["dropped_duplicate"] += 1
                continue
            if smoke_idx is not None and smoke_idx.record_count > 0 and smoke_idx.overlaps_record(mapped):
                stats["dropped_smoke_overlap"] += 1
                continue
            if is_blocked_by_leakage_guard(mapped, guard):
                stats["dropped_leakage"] += 1
                continue
            skel = assistant_reply_skeleton(mapped)
            skel_key = f"{mapped['category']}:{skel}"
            if skeleton_counts[skel_key] >= 2:
                stats["dropped_skeleton"] += 1
                continue
            seen_user_hashes.add(uh)
            skeleton_counts[skel_key] += 1
            pool.append(mapped)

        # Use stable deterministic seed derived from config.seed and bucket key
        stable_seed = config.seed + sum(ord(c) * (i + 1) for i, c in enumerate(kept_key))
        rng_bucket = random.Random(stable_seed)
        if len(pool) > target:
            rng_bucket.shuffle(pool)
            pool = pool[:target]
        stats[kept_key] = len(pool)
        return pool

    all_records: list[dict[str, Any]] = []

    # 1. CohereLabs/aya_dataset Ukrainian human dialogues (Apache-2.0)
    if config.aya_uk_target > 0:
        aya_stream = loader(config.aya_repo, None, "train", config.aya_revision)
        all_records.extend(
            _collect(
                stream=aya_stream,
                mapper=lambda r: map_aya_uk_replay_record(
                    r,
                    repo=config.aya_repo,
                    revision=config.aya_revision,
                    license_name=config.aya_license,
                    max_reply_chars=config.max_reply_chars,
                    min_reply_chars=config.min_reply_chars,
                    max_prompt_chars=config.max_prompt_chars,
                    min_prompt_chars=config.min_prompt_chars,
                ),
                target=config.aya_uk_target,
                scanned_key="aya_uk_scanned",
                kept_key="aya_uk_kept",
                max_scan=config.max_scan_per_source,
            )
        )

    # 2. OpenAssistant/oasst2 English general instructions (Apache-2.0)
    if config.en_target > 0:
        oasst_raw = loader(config.en_repo, None, "train", config.en_revision)
        oasst_pairs = extract_oasst2_en_dialogues(oasst_raw, max_rows=config.max_scan_per_source)
        all_records.extend(
            _collect(
                stream=oasst_pairs,
                mapper=lambda r: map_oasst2_en_replay_record(
                    r,
                    repo=config.en_repo,
                    revision=config.en_revision,
                    license_name=config.en_license,
                    max_reply_chars=config.max_reply_chars,
                    min_reply_chars=config.min_reply_chars,
                    max_prompt_chars=config.max_prompt_chars,
                    min_prompt_chars=config.min_prompt_chars,
                ),
                target=config.en_target,
                scanned_key="oasst2_en_scanned",
                kept_key="oasst2_en_kept",
                max_scan=config.max_scan_per_source,
            )
        )

    # 3. Optional Gemma 4 E4B-it self-replay (Apache-2.0, generated on Colab)
    if config.self_replay_jsonl is not None and config.self_replay_target > 0:
        sr_path = Path(config.self_replay_jsonl)
        if not sr_path.is_file():
            raise FileNotFoundError(f"Self-replay JSONL not found: {sr_path}")
        sr_rows = [
            json.loads(ln)
            for ln in sr_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        all_records.extend(
            _collect(
                stream=sr_rows,
                mapper=lambda r: validate_self_replay_record(
                    r,
                    max_reply_chars=config.max_reply_chars,
                    min_reply_chars=config.min_reply_chars,
                    max_prompt_chars=config.max_prompt_chars,
                    min_prompt_chars=config.min_prompt_chars,
                ),
                target=config.self_replay_target,
                scanned_key="self_replay_scanned",
                kept_key="self_replay_kept",
                max_scan=len(sr_rows) + 1,
            )
        )

    rng = random.Random(config.seed)
    rng.shuffle(all_records)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    lang_counts = Counter(str(r.get("language") or "") for r in all_records)
    cat_counts = Counter(str(r.get("category") or "") for r in all_records)
    multiturn_count = sum(
        1
        for r in all_records
        if sum(1 for m in r.get("messages", []) if m.get("role") == "user") >= 2
    )
    max_asst_len = max(
        (
            len(str(m.get("content") or ""))
            for r in all_records
            for m in r.get("messages", [])
            if m.get("role") == "assistant"
        ),
        default=0,
    )

    report = {
        "seed": config.seed,
        "max_reply_chars": config.max_reply_chars,
        "sources": {
            "aya_uk": {
                "repo": config.aya_repo,
                "revision": config.aya_revision,
                "license": config.aya_license,
                "target": config.aya_uk_target,
                "kept": stats["aya_uk_kept"],
            },
            "oasst2_en": {
                "repo": config.en_repo,
                "revision": config.en_revision,
                "license": config.en_license,
                "target": config.en_target,
                "kept": stats["oasst2_en_kept"],
            },
            "self_replay": {
                "model": GEMMA4_SELF_REPLAY_MODEL,
                "revision": GEMMA4_SELF_REPLAY_REVISION,
                "license": GEMMA4_SELF_REPLAY_LICENSE,
                "target": config.self_replay_target,
                "kept": stats["self_replay_kept"],
                "input_path": str(config.self_replay_jsonl) if config.self_replay_jsonl else None,
            },
        },
        "counts": {
            **stats,
            "total_written": len(all_records),
            "multiturn_count": multiturn_count,
            "max_assistant_reply_chars": max_asst_len,
            "by_language": dict(sorted(lang_counts.items())),
            "by_category": dict(sorted(cat_counts.items())),
        },
    }
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m capri_ft.open_replay_v2",
        description="Build SFT v2 Apache-2.0 open replay JSONL (Aya UK + OASST2 EN + optional self-replay).",
    )
    p.add_argument("--out", type=Path, required=True, help="Output open_replay_v2.jsonl path.")
    p.add_argument("--report-out", type=Path, default=None, help="Optional JSON stats report path.")
    p.add_argument("--aya-uk-target", type=int, default=162)
    p.add_argument("--en-target", type=int, default=68)
    p.add_argument("--self-replay-target", type=int, default=0)
    p.add_argument("--self-replay-jsonl", type=Path, default=None)
    p.add_argument("--max-reply-chars", type=int, default=1200)
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--exclude-jsonl", type=Path, action="append", default=[])
    p.add_argument("--evals-root", type=Path, default=None)
    p.add_argument("--no-leakage-guard", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = OpenReplayV2Config(
        aya_uk_target=args.aya_uk_target,
        en_target=args.en_target,
        self_replay_target=args.self_replay_target,
        max_reply_chars=args.max_reply_chars,
        seed=args.seed,
        self_replay_jsonl=args.self_replay_jsonl,
        exclude_jsonl=tuple(args.exclude_jsonl),
        use_leakage_guard=not args.no_leakage_guard,
        evals_root=args.evals_root,
    )
    report = build_open_replay_v2(cfg, out_path=args.out, report_path=args.report_out)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
