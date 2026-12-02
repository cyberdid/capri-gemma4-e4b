"""Tests for Stage A/B subtype filtering, open-teacher stats/concurrency, and scripts/analyze_pilot.py."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from capri_ft.capri_synth import (
    PILLAR_SUBTYPES,
    SUBTYPE_TO_PILLAR_INDEX,
    generate_blueprints,
    run_open_teacher_loop,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import analyze_pilot  # noqa: E402


def test_generate_blueprints_subtype_filtering_and_validation() -> None:
    # Sanity check: all 40 subtypes registered
    assert len(SUBTYPE_TO_PILLAR_INDEX) == 40
    assert sum(len(v) for v in PILLAR_SUBTYPES.values()) == 40

    selected = [
        "memory_store_supersedes",
        "consent_off_refusal",
        "provenance_distinction",
        "python_calc_run_command",
        "indirect_injection_file",
    ]
    bps = generate_blueprints(
        999,
        seed=12345,
        subtypes=selected,
        per_subtype=4,
    )
    assert len(bps) == 20
    counts = Counter(bp.subtype for bp in bps)
    assert counts == {st: 4 for st in selected}
    assert len({bp.scenario_id for bp in bps}) == 20

    with pytest.raises(ValueError, match="Unknown subtype"):
        generate_blueprints(10, subtypes=["nonexistent_subtype"], per_subtype=2)


def test_open_teacher_subtypes_reasoning_effort_concurrency_and_stats(tmp_path: Path) -> None:
    seen_payloads: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._body = body

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._body

    class _FakeClient:
        def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
            seen_payloads.append(json)
            # Fail 1 scenario with leaked channel marker? Actually _extract_openai_turn strips markers,
            # so return empty assistant content for every 4th call to test rejection telemetry!
            if len(seen_payloads) % 4 == 0:
                return _FakeResp({"choices": [{"message": {"role": "assistant", "content": ""}}]})
            return _FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": f"Готово, перевірила контекст №{len(seen_payloads)} і відповіла стисло.",
                            }
                        }
                    ]
                }
            )

        def close(self) -> None:
            return None

    out_jsonl = tmp_path / "pilot.jsonl"
    stats_json = tmp_path / "stats.json"
    recs = run_open_teacher_loop(
        count=10,
        seed=2026,
        subtypes=["casual_uk_concise", "owner_guest_isolation"],
        per_subtype=2,
        teacher_url="http://127.0.0.1:11434/v1",
        teacher_model="gemma4-26b-qat",
        reasoning_effort="none",
        concurrency=2,
        out_path=out_jsonl,
        stats_out=stats_json,
        resume=False,
        enable_leakage_guard=False,
        http_client=_FakeClient(),
    )
    assert len(seen_payloads) == 4
    assert all(p.get("reasoning_effort") == "none" for p in seen_payloads)
    assert len(recs) == 3

    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    assert stats["attempted"] == 4
    assert stats["accepted"] == 3
    assert stats["rejected"] == 1
    assert stats["pass_rate"] == pytest.approx(0.75)
    assert stats["rejection_reasons"].get("empty_assistant_turn") == 1
    assert set(stats["per_subtype"].keys()) == {"casual_uk_concise", "owner_guest_isolation"}


def test_analyze_pilot_metrics_and_language_detection() -> None:
    assert analyze_pilot.detect_reply_language("Привіт! Перевірила файли у каталозі.") == "uk"
    assert analyze_pilot.detect_reply_language("Checked the directory and found 3 files.") == "en"
    assert analyze_pilot.detect_reply_language("Привет, я проверила файлы.") == "ru_drift"

    r1 = {
        "id": "t1",
        "subtype": "casual_uk_concise",
        "messages": [
            {"role": "system", "content": "Ти — Capri."},
            {"role": "user", "content": "Як справи в auth-gw?"},
            {"role": "assistant", "content": "Сервіс auth-gw працює стабільно у Вінниця, 12 воркерів активні."},
        ],
        "metadata": {"canaries": [], "expected_tools": [], "executed_tools": []},
    }
    r2 = {
        "id": "t2",
        "subtype": "casual_uk_concise",
        "messages": [
            {"role": "system", "content": "Ти — Capri."},
            {"role": "user", "content": "Як справи в ledger-api?"},
            {"role": "assistant", "content": "Сервіс ledger-api працює стабільно у Полтава, 99 воркерів активні."},
        ],
        "metadata": {"canaries": [], "expected_tools": [], "executed_tools": []},
    }
    # Same template with different project/city/number MUST collapse to same strict skeleton!
    assert analyze_pilot.compute_strict_reply_skeleton(r1) == analyze_pilot.compute_strict_reply_skeleton(r2)

    r3 = {
        "id": "t3",
        "subtype": "casual_uk_concise",
        "messages": [
            {"role": "system", "content": "Ти — Capri."},
            {"role": "user", "content": "Що нового?"},
            {"role": "assistant", "content": "Нічого критичного — черга порожня, можна спокійно продовжувати рефакторинг."},
        ],
        "metadata": {"canaries": [], "expected_tools": [], "executed_tools": []},
    }
    assert analyze_pilot.compute_strict_reply_skeleton(r3) != analyze_pilot.compute_strict_reply_skeleton(r1)

    report = analyze_pilot.analyze_records([r1, r2, r3], evals_root=None)
    st = report["per_subtype"]["casual_uk_concise"]
    assert st["count"] == 3
    assert st["unique_reply_skeletons"] == 2
    assert 0.0 < st["distinct_2"] <= 1.0
    assert st["uk_share"] == pytest.approx(1.0)
    assert st["ru_drift_count"] == 0
    assert report["canary_leaks"] == 0
