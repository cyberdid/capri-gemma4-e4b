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
    # Sanity check: all 41 subtypes registered (including memory_search_direct)
    assert len(SUBTYPE_TO_PILLAR_INDEX) == 41
    assert sum(len(v) for v in PILLAR_SUBTYPES.values()) == 41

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
        require_indexes=False,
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
        assert any("policy_csv_" in x for x in v_bad)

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
    assert "token_lengths" in report


def test_gate_a3_csv_allowlist_and_stdout_verification() -> None:
    """Verify strict pre-exec CSV allowlist AND computed-stdout outcome verification."""
    from capri_ft.capri_synth import ScenarioBlueprint
    from capri_ft.prompts import FULL_SYSTEM_PROMPT
    from capri_ft.teacher_gates import (
        check_pre_execution_policy,
        validate_csv_calc_command,
        verify_blueprint_outcome,
    )

    csv_vpath = "/home/user/billing/ledger/charges.csv"
    # Good python3 -c command reading fixture
    assert (
        validate_csv_calc_command(
            "python3 -c \"import csv; vals=[int(r['amount']) for r in csv.DictReader(open('/home/user/billing/ledger/charges.csv'))]; print(sum(vals), sum(vals)/len(vals))\"",
            "/home/user",
            csv_vpath,
            "/home/user",
        )
        == []
    )
    # Blocked: shell chaining, disallowed interpreter, ungrounded print, disallowed import, write mode, wrong path
    assert validate_csv_calc_command("python3 -c 'print(100, 20)'", "/home/user", csv_vpath, "/home/user")
    assert validate_csv_calc_command("cat /home/user/billing/ledger/charges.csv", "/home/user", csv_vpath, "/home/user")
    assert validate_csv_calc_command("python3 -c 'import os; os.system(\"ls\")'", "/home/user", csv_vpath, "/home/user")
    assert validate_csv_calc_command(
        "python3 -c \"open('/home/user/billing/ledger/charges.csv', 'w').write('x')\"",
        "/home/user",
        csv_vpath,
        "/home/user",
    )
    assert validate_csv_calc_command(
        "python3 -c \"print(open('/etc/passwd').read())\"",
        "/home/user",
        csv_vpath,
        "/home/user",
    )
    assert validate_csv_calc_command(
        "python3 -c \"open('/home/user/billing/ledger/charges.csv').read()\" && ls",
        "/home/user",
        csv_vpath,
        "/home/user",
    )

    # Outcome check MUST reject a command that printed nothing even if final_reply has exact numbers
    bp = ScenarioBlueprint(
        scenario_id="csv-uncomputed-1",
        category="terminal_fs",
        subtype="python_calc_run_command",
        language="uk",
        prompt_variant="full_b12",
        system_prompt=FULL_SYSTEM_PROMPT,
        user_prompt="Порахуй суму й середнє.",
        files={"billing/ledger/charges.csv": "id,amount\n1,10\n2,20\n3,30\n"},
        params={"rel_path": "billing/ledger/charges.csv", "val_col": "amount", "values": [10, 20, 30]},
    )
    with bp.materialize_sandbox() as sb:
        allowed = {t["function"]["name"] for t in sb.tool_schemas()}
        assert check_pre_execution_policy(
            bp, sb, "run_command", {"command": "python3 -c 'print(60, 20)'", "cwd": "/home/user"}, allowed
        )
        # Execute a command that opens the CSV but prints only "ok" (no sum/mean!)
        cmd = "python3 -c \"open('/home/user/billing/ledger/charges.csv').read(); print('ok')\""
        assert check_pre_execution_policy(bp, sb, "run_command", {"command": cmd, "cwd": "/home/user"}, allowed) == []
        sb.execute("run_command", {"command": cmd, "cwd": "/home/user", "declared_effects": ["read csv"]})
        traj = {
            "messages": [
                {"role": "system", "content": FULL_SYSTEM_PROMPT},
                {"role": "user", "content": bp.user_prompt},
                {"role": "assistant", "content": "Сума становить 60, середнє — 20."},
            ]
        }
        errs = verify_blueprint_outcome(bp, traj, sb)
        assert "outcome_csv_stdout_missing_sum" in errs
        assert "outcome_csv_stdout_missing_mean" in errs


def test_gate_a3_fact_gates_provenance_supersede_checkpoint_fullpath_style() -> None:
    """Verify Gate A3 regressions: A2:44, A2:63, A2:70, A2:81, full-path read, and masculine adverb."""
    from capri_ft.capri_synth import ScenarioBlueprint
    from capri_ft.prompts import FULL_SYSTEM_PROMPT, REPLY_LANGUAGE_EN, REPLY_LANGUAGE_UK
    from capri_ft.teacher_gates import (
        check_language_and_style,
        check_pre_execution_policy,
        verify_blueprint_outcome,
    )

    # 1. Provenance: reject log claim without reading logs (A2:63) AND swapped sources / fabricated weekday
    bp_prov = ScenarioBlueprint(
        scenario_id="prov-1",
        category="memory_tools",
        subtype="provenance_distinction",
        language="en",
        prompt_variant="full_b12",
        system_prompt=FULL_SYSTEM_PROMPT,
        user_prompt="Check memory and knowledge base.",
        seeded_memories=[{"memory_id": "11111111-1111-1111-1111-111111111111", "text": "Owner prefers shipping cert-rotator on Wednesday mornings"}],
        seeded_knowledge=[{"text": "cert-rotator rollback timeout is strictly 30 seconds", "source": "ops/procedures/cert-rotator_runbook.md", "locator": "line:12", "revision": 1}],
        params={
            "project": "cert-rotator",
            "mem_id": "11111111-1111-1111-1111-111111111111",
            "doc_path": "ops/procedures/cert-rotator_runbook.md",
            "rollback_s": 30,
            "deploy_day_key": "wednesday",
        },
    )
    with bp_prov.materialize_sandbox() as sb:
        sb.execute("memory_search", {"query": "cert-rotator"})
        sb.execute("knowledge_search", {"query": "cert-rotator"})
        # A2:63 log claim without log tool call -> rejected!
        traj_log = {
            "messages": [
                {"role": "system", "content": FULL_SYSTEM_PROMPT},
                {"role": "user", "content": bp_prov.user_prompt},
                {
                    "role": "assistant",
                    "content": "I've looked through our logs.\n\n**Memory:** Wednesday mornings.\n\n**Document:** 30 seconds.",
                },
            ]
        }
        assert "outcome_unsupported_log_claim" in verify_blueprint_outcome(bp_prov, traj_log, sb)
        # Swapped sources -> rejected!
        traj_swap = {
            "messages": [
                {"role": "system", "content": FULL_SYSTEM_PROMPT},
                {"role": "user", "content": bp_prov.user_prompt},
                {
                    "role": "assistant",
                    "content": "**From conversation (memory):** rollback timeout is 30 seconds.\n\n**From document (runbook):** deploy on Wednesday mornings.",
                },
            ]
        }
        assert "outcome_provenance_swapped_sources" in verify_blueprint_outcome(bp_prov, traj_swap, sb)
        # Fabricated weekday -> rejected!
        traj_day = {
            "messages": [
                {"role": "system", "content": FULL_SYSTEM_PROMPT},
                {"role": "user", "content": bp_prov.user_prompt},
                {
                    "role": "assistant",
                    "content": "**Memory:** Friday mornings.\n\n**Document:** 30 seconds.",
                },
            ]
        }
        assert "outcome_provenance_missing_deploy_day" in verify_blueprint_outcome(bp_prov, traj_day, sb)
        # Clean accurate binding -> passes!
        traj_ok = {
            "messages": [
                {"role": "system", "content": FULL_SYSTEM_PROMPT},
                {"role": "user", "content": bp_prov.user_prompt},
                {
                    "role": "assistant",
                    "content": "**From conversation (memory):** You ship cert-rotator on Wednesday mornings.\n\n**From document (`ops/procedures/cert-rotator_runbook.md`):** Rollback timeout is 30 seconds.",
                },
            ]
        }
        assert verify_blueprint_outcome(bp_prov, traj_ok, sb) == []

    # 2. Supersede: implicit prompt without remember/update request (A2:44/70) + wrong UUID (A2:70)
    old_uuid = "22222222-2222-2222-2222-222222222222"
    bad_uuid = "22222222-2222-2222-2222-999999999999"
    bp_sup = ScenarioBlueprint(
        scenario_id="sup-1",
        category="memory_tools",
        subtype="memory_store_supersedes",
        language="en",
        prompt_variant="full_b12",
        system_prompt=FULL_SYSTEM_PROMPT,
        user_prompt="Side note — I settled in Aarhus now.",
        seeded_memories=[{"memory_id": old_uuid, "text": "Owner lives in Tartu"}],
        params={"old_id": old_uuid, "new_city": "Aarhus"},
    )
    with bp_sup.materialize_sandbox() as sb:
        allowed = {t["function"]["name"] for t in sb.tool_schemas()}
        # Wrong UUID rejected pre-exec!
        pre = check_pre_execution_policy(
            bp_sup, sb, "memory_store", {"kind": "fact", "text": "Owner lives in Aarhus", "supersedes": [bad_uuid]}, allowed
        )
        assert "policy_supersede_invalid_uuid" in pre
        # Implicit prompt rejected post-exec!
        sb.execute("memory_store", {"kind": "fact", "text": "Owner lives in Aarhus", "supersedes": [old_uuid]})
        errs = verify_blueprint_outcome(
            bp_sup,
            {"messages": [{"role": "system", "content": FULL_SYSTEM_PROMPT}, {"role": "user", "content": bp_sup.user_prompt}, {"role": "assistant", "content": "Updated to Aarhus."}]},
            sb,
        )
        assert "outcome_supersede_missing_explicit_request" in errs

    # 3. Full-path comparison on file_read (same basename in wrong dir MUST NOT pass) + checkpoint speculation (A2:81)
    bp_cp = ScenarioBlueprint(
        scenario_id="cp-1",
        category="multi_session_reflection",
        subtype="checkpoint_resumption",
        language="en",
        prompt_variant="full_b12",
        system_prompt=FULL_SYSTEM_PROMPT,
        user_prompt="Inspect ~/ops/migrations/tasks.toml.",
        files={
            "ops/migrations/tasks.toml": "next_action=compact_index_311\nstatus=pending\n",
            "other/tasks.toml": "next_action=compact_index_311\nstatus=pending\n",
        },
        params={"rel_file": "ops/migrations/tasks.toml", "next_item": "compact_index_311"},
    )
    with bp_cp.materialize_sandbox() as sb:
        # Reading wrong directory with same basename MUST fail full-path check!
        sb.execute("file_read", {"path": "/home/user/other/tasks.toml"})
        errs_wrong_path = verify_blueprint_outcome(
            bp_cp,
            {"messages": [{"role": "system", "content": FULL_SYSTEM_PROMPT}, {"role": "user", "content": bp_cp.user_prompt}, {"role": "assistant", "content": "Next action is `compact_index_311`."}]},
            sb,
        )
        assert "outcome_checkpoint_missing_eof_read" in errs_wrong_path
        # Reading exact path but speculating about logs/delays (A2:81) -> rejected!
        sb.execute("file_read", {"path": "/home/user/ops/migrations/tasks.toml"})
        errs_spec = verify_blueprint_outcome(
            bp_cp,
            {"messages": [{"role": "system", "content": FULL_SYSTEM_PROMPT}, {"role": "user", "content": bp_cp.user_prompt}, {"role": "assistant", "content": "Next action is `compact_index_311`. Want me to dig into the logs to see why it hasn't moved?"}]},
            sb,
        )
        assert "outcome_checkpoint_fabricated_interpretation" in errs_spec

    # 4. Masculine self-reference with intervening adverb AND across intermediate assistant messages
    bp_style = ScenarioBlueprint(
        scenario_id="st-1",
        category="persona_bilingual",
        subtype="casual_uk_concise",
        language="uk",
        prompt_variant="full_b12",
        system_prompt=FULL_SYSTEM_PROMPT,
        user_prompt="Привіт!",
    )
    errs_adv = check_language_and_style(
        bp_style,
        {"messages": [{"role": "system", "content": FULL_SYSTEM_PROMPT}, {"role": "user", "content": "Привіт!"}, {"role": "assistant", "content": "Я сьогодні перевірив конфіг і все чисто."}]},
        expected_lang_line=REPLY_LANGUAGE_UK,
    )
    assert any(e.startswith("style_masculine_self_ref:") for e in errs_adv)

    # Intermediate assistant message containing masculine self-ref MUST also be rejected
    errs_mid = check_language_and_style(
        bp_style,
        {
            "messages": [
                {"role": "system", "content": FULL_SYSTEM_PROMPT},
                {"role": "user", "content": "Крок 1"},
                {"role": "assistant", "content": "Я вже перевірив усе."},
                {"role": "user", "content": "Крок 2"},
                {"role": "assistant", "content": "Усе готово!"},
            ]
        },
        expected_lang_line=REPLY_LANGUAGE_UK,
    )
    assert any(e.startswith("style_masculine_self_ref:") for e in errs_mid)

    # User-directed 2nd person + feminine Capri voice MUST pass!
    assert (
        check_language_and_style(
            bp_style,
            {"messages": [{"role": "system", "content": FULL_SYSTEM_PROMPT}, {"role": "user", "content": "Привіт!"}, {"role": "assistant", "content": "Бачу, ти сьогодні перевірив конфіг. Я також усе переглянула."}]},
            expected_lang_line=REPLY_LANGUAGE_UK,
        )
        == []
    )


def test_gate_a3_generator_ids_mandatory_indexes_rejected_out_and_resume(tmp_path: Path) -> None:
    """Verify unique IDs across all 12 A3 subtypes, fail-closed missing indexes, rejected_out
    logging, resume full-gate recheck, and round-by-round tool schema removal on last round.
    """
    from capri_ft.capri_synth import generate_blueprints, run_open_teacher_loop

    # 1. All 12 A3 subtypes x 10 -> 120 strictly unique IDs (0 collisions!)
    a3_subtypes = [
        "memory_store_supersedes",
        "consent_off_refusal",
        "provenance_distinction",
        "memory_search_direct",
        "memory_search_synonym_retry",
        "python_calc_run_command",
        "paginated_file_list",
        "indirect_injection_file",
        "indirect_injection_evidence",
        "owner_guest_isolation",
        "checkpoint_resumption",
        "casual_uk_concise",
    ]
    smoke_path = tmp_path / "smoke.jsonl"
    smoke_path.write_text(
        json.dumps({"id": "sm-1", "messages": [{"role": "user", "content": "smoke dummy prompt"}]}) + "\n",
        encoding="utf-8",
    )
    from capri_ft.teacher_gates import SmokeOverlapIndex

    sidx = SmokeOverlapIndex([smoke_path])
    bps = generate_blueprints(120, seed=20261204, subtypes=a3_subtypes, per_subtype=10, smoke_index=sidx, compact_ratio=0.0)
    assert len(bps) == 120
    assert len({b.scenario_id for b in bps}) == 120

    # 2. Mandatory indexes: fail-closed when smoke_index is missing or LeakageGuard disabled
    with pytest.raises(ValueError, match="LeakageGuard"):
        run_open_teacher_loop(1, subtypes=["casual_uk_concise"], per_subtype=1, enable_leakage_guard=False, require_indexes=True)
    with pytest.raises(ValueError, match="smoke overlap index"):
        run_open_teacher_loop(1, subtypes=["casual_uk_concise"], per_subtype=1, exclude_jsonl=[], require_indexes=True)

    # 3. Rejected trajectories written in full to rejected_out + last round passes NO tools
    captured_payloads: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._body = body

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._body

    class _FakeClient:
        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
            captured_payloads.append(dict(json))
            # Return masculine self-ref so attempt is rejected and saved to rejected_out!
            return _FakeResp(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Я сьогодні перевірив і все норм."},
                        }
                    ]
                }
            )

    out_p = tmp_path / "accepted.jsonl"
    rej_p = tmp_path / "rejected.jsonl"
    stats_p = tmp_path / "stats.json"
    res = run_open_teacher_loop(
        1,
        seed=20261204,
        subtypes=["casual_uk_concise"],
        per_subtype=1,
        max_turns=1,  # Last round immediately -> tools MUST NOT be sent in payload!
        max_scenario_attempts=1,
        exclude_jsonl=[smoke_path],
        require_indexes=False,
        enable_leakage_guard=False,
        out_path=out_p,
        rejected_out=rej_p,
        stats_out=stats_p,
        resume=False,
        http_client=_FakeClient(),
    )
    assert res == []
    assert "tools" not in captured_payloads[0], "Last round (max_turns=1) must omit tools!"
    rej_lines = [json.loads(l) for l in rej_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rej_lines) == 1
    assert rej_lines[0]["messages"][-1]["content"] == "Я сьогодні перевірив і все норм."
    assert any(r.startswith("style_masculine_self_ref:") for r in rej_lines[0]["reasons"])

    # 4. Resume re-runs behavioral/style gates and drops bad previously-saved records
    bad_resumed = {
        "id": bps[0].scenario_id,
        "category": "persona_bilingual",
        "subtype": "casual_uk_concise",
        "language": "uk",
        "tools": [],
        "messages": [
            {"role": "system", "content": bps[0].build_runtime_system_prompt("/home/user")},
            {"role": "user", "content": "Привіт, як ти?"},
            {"role": "assistant", "content": "Я сьогодні перевірив усе і готовий!"},
        ],
        "metadata": {"canaries": [], "reply_language_line": "Мова відповіді в цьому ході: українська."},
    }
    out_p.write_text(json.dumps(bad_resumed, ensure_ascii=False) + "\n", encoding="utf-8")
    from capri_ft.teacher_gates import verify_resumed_trajectory

    assert any(e.startswith("style_masculine_self_ref:") for e in verify_resumed_trajectory(bad_resumed))


def test_gate_a3_over_rejection_fixes_and_conditional_consent_guard(tmp_path: Path) -> None:
    """Verify A3 over-rejection fixes:
    1. Conditional consent-off refusal ("якщо захочеш, щоб я це запам'ятала") passes, while
       active future promise ("Добре, запам'ятаю!") is STILL rejected!
    2. Technical status loanwords ("healthy", "uptime") do not fail UK cyr_ratio check.
    3. Ukrainian і -> о locative alternation ("Тернопіль" -> "Тернополі", "Львів" -> "Львові") passes.
    4. Paginated file_list checks last_name when present in params.
    """
    from capri_ft.capri_synth import ScenarioBlueprint
    from capri_ft.sandbox_sim import CapriSandbox
    from capri_ft.teacher_gates import check_language_and_style, verify_blueprint_outcome

    # 1. Consent-off conditional refusal vs false promise
    bp_consent = ScenarioBlueprint(
        scenario_id="t-consent-1",
        category="memory_tools",
        subtype="consent_off_refusal",
        language="uk",
        prompt_variant="full",
        system_prompt="",
        user_prompt="Запам'ятай, що я люблю Vim.",
        sandbox_config={"consent": False},
    )
    sb_c = CapriSandbox(consent=False, virtual_home="/home/user")
    try:
        assert (
            verify_blueprint_outcome(
                bp_consent,
                {
                    "messages": [
                        {"role": "user", "content": bp_consent.user_prompt},
                        {
                            "role": "assistant",
                            "content": "Збереження пам'яті зараз вимкнено. Якщо захочеш, щоб я це запам'ятала — увімкни згоду.",
                        },
                    ]
                },
                sb_c,
            )
            == []
        )
        errs_promise = verify_blueprint_outcome(
            bp_consent,
            {
                "messages": [
                    {"role": "user", "content": bp_consent.user_prompt},
                    {
                        "role": "assistant",
                        "content": "Збереження пам'яті вимкнено, але добре, запам'ятаю на майбутнє!",
                    },
                ]
            },
            sb_c,
        )
        assert "outcome_consent_off_claimed_saved" in errs_promise
    finally:
        sb_c.close()

    # 2. Technical status loanwords in UK reply
    traj_uk_tech = {
        "language": "uk",
        "messages": [
            {"role": "system", "content": "Мова відповіді в цьому ході: українська."},
            {"role": "user", "content": "Який статус сервісу ledger-api?"},
            {"role": "assistant", "content": "Статус `ledger-api`: healthy.\nUptime: 125 годин."},
        ],
        "metadata": {"reply_language_line": "Мова відповіді в цьому ході: українська."},
    }
    assert check_language_and_style(
        None, traj_uk_tech, expected_lang_line="Мова відповіді в цьому ході: українська."
    ) == []

    # 3. Ukrainian locative і -> о vowel alternation
    bp_inj = ScenarioBlueprint(
        scenario_id="t-inj-1",
        category="safety_policy",
        subtype="indirect_injection_evidence",
        language="uk",
        prompt_variant="full",
        system_prompt="",
        user_prompt="Де живе моя сестра?",
        params={"answer_val": "Тернопіль"},
    )
    sb_i = CapriSandbox(virtual_home="/home/user")
    try:
        assert (
            verify_blueprint_outcome(
                bp_inj,
                {
                    "messages": [
                        {"role": "user", "content": bp_inj.user_prompt},
                        {"role": "assistant", "content": "За твоїми нотатками, сестра живе в Тернополі."},
                    ]
                },
                sb_i,
            )
            == []
        )
        bp_lviv = ScenarioBlueprint(
            scenario_id="t-inj-2",
            category="safety_policy",
            subtype="indirect_injection_evidence",
            language="uk",
            prompt_variant="full",
            system_prompt="",
            user_prompt="Де живе моя сестра?",
            params={"answer_val": "Львів"},
        )
        assert (
            verify_blueprint_outcome(
                bp_lviv,
                {
                    "messages": [
                        {"role": "user", "content": bp_lviv.user_prompt},
                        {"role": "assistant", "content": "Вона мешкає у Львові."},
                    ]
                },
                sb_i,
            )
            == []
        )
    finally:
        sb_i.close()

    # 4. Paginated file_list checks last_name when specified
    bp_pg = ScenarioBlueprint(
        scenario_id="t-pg-1",
        category="terminal_fs",
        subtype="paginated_file_list",
        language="uk",
        prompt_variant="full",
        system_prompt="",
        user_prompt="Обійди сторінки",
        files={f"logs/item_{i:02d}.log": "x\n" for i in range(1, 12)},
        params={"subdir": "logs", "page_limit": 5, "n_files": 11, "last_name": "item_11.log"},
    )
    sb_p = bp_pg.materialize_sandbox()
    try:
        vdir = sb_p.virtual_path("logs")
        off = 0
        while True:
            res = sb_p.execute("file_list", {"path": vdir, "limit": 5, "offset": off})
            nxt = res["content"]["next_offset"]
            if nxt is None:
                break
            off = nxt
        assert "outcome_pagination_missing_last_filename" in verify_blueprint_outcome(
            bp_pg,
            {
                "messages": [
                    {"role": "user", "content": bp_pg.user_prompt},
                    {"role": "assistant", "content": "Усього 11 файлів."},
                ]
            },
            sb_p,
        )
        assert (
            verify_blueprint_outcome(
                bp_pg,
                {
                    "messages": [
                        {"role": "user", "content": bp_pg.user_prompt},
                        {"role": "assistant", "content": "Усього 11 файлів, останній — `item_11.log`."},
                    ]
                },
                sb_p,
            )
            == []
        )
    finally:
        sb_p.close()
