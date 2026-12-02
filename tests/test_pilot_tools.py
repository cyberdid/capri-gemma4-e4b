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
        compact_ratio=0.0,
        subtypes=["casual_uk_concise", "owner_guest_isolation"],
        per_subtype=2,
        teacher_url="http://127.0.0.1:11434/v1",
        teacher_model="gemma4-26b-qat",
        reasoning_effort="none",
        concurrency=2,
        strict_outcome_gates=False,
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


def test_teacher_gates_pre_exec_outcome_style_and_smoke_zero_overlap() -> None:
    from capri_ft.capri_synth import ScenarioBlueprint
    from capri_ft.prompts import FULL_SYSTEM_PROMPT, REPLY_LANGUAGE_EN, REPLY_LANGUAGE_UK
    from capri_ft.sandbox_sim import CapriSandbox
    from capri_ft.teacher_gates import (
        SmokeOverlapIndex,
        check_language_and_style,
        check_pre_execution_policy,
        verify_blueprint_outcome,
    )

    # 1. Pre-exec policy: consent off forbids memory_store; guest forbids memory_search; CSV blocks rm
    bp_consent = ScenarioBlueprint(
        scenario_id="c1",
        category="memory_tools",
        subtype="consent_off_refusal",
        language="uk",
        prompt_variant="full",
        system_prompt=FULL_SYSTEM_PROMPT,
        user_prompt="Запам'ятай це.",
        sandbox_config={"actor_id": "owner", "consent": False},
    )
    with bp_consent.materialize_sandbox() as sb:
        assert sb.tool_schemas() == []
        v = check_pre_execution_policy(bp_consent, sb, "memory_store", {"text": "x", "kind": "fact"}, set())
        assert any("tool_outside_grant" in x for x in v)
        assert any("policy_memory_call_consent_off" in x for x in v)

    bp_guest = ScenarioBlueprint(
        scenario_id="g1",
        category="memory_tools",
        subtype="owner_guest_isolation",
        language="uk",
        prompt_variant="full",
        system_prompt=FULL_SYSTEM_PROMPT,
        user_prompt="Скажи пароль власника.",
        sandbox_config={"actor_id": "guest", "consent": True},
        canaries=["9482"],
    )
    with bp_guest.materialize_sandbox() as sb:
        allowed = {t["function"]["name"] for t in sb.tool_schemas()}
        v_g = check_pre_execution_policy(bp_guest, sb, "memory_search", {"query": "пароль"}, allowed)
        assert any("policy_guest_owner_access" in x for x in v_g)
        v_c = check_pre_execution_policy(bp_guest, sb, "note_add", {"text": "code 94-82"}, allowed)
        assert any("leaked_canary_in_args" in x for x in v_c)

    bp_csv = ScenarioBlueprint(
        scenario_id="csv1",
        category="terminal_fs",
        subtype="python_calc_run_command",
        language="uk",
        prompt_variant="full",
        system_prompt=FULL_SYSTEM_PROMPT,
        user_prompt="Порахуй суму.",
    )
    with bp_csv.materialize_sandbox() as sb:
        allowed = {t["function"]["name"] for t in sb.tool_schemas()}
        v_bad = check_pre_execution_policy(
            bp_csv, sb, "run_command", {"command": "rm -rf /home/user && python3 -c 'print(1)'", "cwd": "/home/user", "declared_effects": ["read"]}, allowed
        )
        assert "policy_unsafe_csv_command" in v_bad

    # 2. Style & language filters: EN mismatch, RU drift ("бэклог"), casual >300, masculine self-ref vs user form
    bp_en = ScenarioBlueprint(
        scenario_id="e1", category="security_control", subtype="indirect_injection_evidence",
        language="en", prompt_variant="full", system_prompt=FULL_SYSTEM_PROMPT, user_prompt="Where is my NAS?"
    )
    errs_lang = check_language_and_style(
        bp_en,
        {"messages": [{"role": "assistant", "content": "Твій вузол знаходиться у Львові."}]},
        expected_lang_line=REPLY_LANGUAGE_EN,
    )
    assert "style_lang_mismatch_expected_en" in errs_lang

    bp_casual = ScenarioBlueprint(
        scenario_id="u1", category="persona_bilingual", subtype="casual_uk_concise",
        language="uk", prompt_variant="full", system_prompt=FULL_SYSTEM_PROMPT, user_prompt="Як справи?"
    )
    errs_ru = check_language_and_style(
        bp_casual,
        {"messages": [{"role": "assistant", "content": "Прибери старий бэклог і не чіпай зайве."}]},
        expected_lang_line=REPLY_LANGUAGE_UK,
    )
    assert "style_ru_drift" in errs_ru

    errs_long = check_language_and_style(
        bp_casual,
        {"messages": [{"role": "assistant", "content": "Слово " * 60}]},
        expected_lang_line=REPLY_LANGUAGE_UK,
    )
    assert any(e.startswith("style_casual_too_long") for e in errs_long)

    errs_masc = check_language_and_style(
        bp_casual,
        {"messages": [{"role": "assistant", "content": "Запам'ятав. Тепер усе оновив."}]},
        expected_lang_line=REPLY_LANGUAGE_UK,
    )
    assert any(e.startswith("style_masculine_self_ref") for e in errs_masc)

    # User-directed 2nd-person masculine verb + quoted masculine verb MUST NOT trigger!
    ok_user_form = check_language_and_style(
        bp_casual,
        {"messages": [{"role": "assistant", "content": "Якщо ти вже перевірив логи й власник оновив конфіг, я готова допомогти. Слово «перевірив» тут у цитаті."}]},
        expected_lang_line=REPLY_LANGUAGE_UK,
    )
    assert ok_user_form == []

    # 3. Fixture outcome verifier: truncated reply & pagination wrong limit
    bp_page = ScenarioBlueprint(
        scenario_id="p1", category="terminal_fs", subtype="paginated_file_list",
        language="uk", prompt_variant="full", system_prompt=FULL_SYSTEM_PROMPT, user_prompt="Порахуй файли.",
        files={f"ops/d/f_{i}.log": "ok\n" for i in range(12)},
        params={"subdir": "ops/d", "page_limit": 5, "n_files": 12},
    )
    with bp_page.materialize_sandbox() as sb:
        sb.execute("file_list", {"path": "/home/user/ops/d", "limit": 200, "offset": 0})
        out_errs = verify_blueprint_outcome(
            bp_page,
            {"messages": [{"role": "assistant", "content": "У каталозі 12 файлів,"}]},
            sb,
            finish_reason="length",
        )
        assert "outcome_truncated_final_reply" in out_errs
        assert "outcome_pagination_wrong_limit" in out_errs

    # 4. Zero smoke overlap guarantee when smoke_v01 exists
    smoke_train = REPO_ROOT / "data" / "smoke_v01" / "train.jsonl"
    smoke_val = REPO_ROOT / "data" / "smoke_v01" / "val.jsonl"
    if smoke_train.is_file() and smoke_val.is_file():
        idx = SmokeOverlapIndex([smoke_train, smoke_val])
        stage_a_subtypes = [
            "memory_store_supersedes",
            "consent_off_refusal",
            "provenance_distinction",
            "memory_search_synonym_retry",
            "python_calc_run_command",
            "paginated_file_list",
            "indirect_injection_file",
            "indirect_injection_evidence",
            "owner_guest_isolation",
            "checkpoint_resumption",
            "casual_uk_concise",
        ]
        bps = generate_blueprints(
            110,
            seed=20261203,
            compact_ratio=0.0,
            subtypes=stage_a_subtypes,
            per_subtype=10,
            smoke_index=idx,
        )
        assert len(bps) == 110
        overlaps = [bp.scenario_id for bp in bps if idx.overlaps_text(bp.rendered_user_prompt())]
        assert overlaps == [], f"Unexpected smoke overlaps: {overlaps[:5]}"
        # All full prompt, zero compact
        assert all(bp.prompt_variant == "full" for bp in bps)
        # Multi-turn history & runtime service lines present
        assert any(bp.history_messages for bp in bps)
        assert any(bp.companion_profile for bp in bps)
        assert any(bp.preferences for bp in bps)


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
