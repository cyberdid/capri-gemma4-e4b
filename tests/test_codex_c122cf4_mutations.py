"""Mutation tests closing all 7 Codex c122cf4 audit gaps plus Stage C auto-GPU & speed forecast."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from capri_ft.capri_synth import generate_blueprints, verify_trajectory
from capri_ft.contracts import load_b12_system_prompt, load_b12_tools
from capri_ft.leakage import DEFAULT_EVALS_ROOT, LeakageGuard
from capri_ft.teacher_gates import (
    _check_action_claims,
    _sudo_argv_matches,
    _verify_provenance_binding,
    check_language_and_style,
    is_context_dependent_multiturn,
    verify_blueprint_outcome,
    verify_resumed_trajectory,
)
from scripts import finalize_stage_B as finalize_b
from scripts import regate
from train import train_sft_qlora

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "configs" / "stage_b_manifest.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_valid_retry_record(bp: Any) -> dict[str, Any]:
    with bp.materialize_sandbox() as sb:
        tools = sb.tool_schemas()
        r1 = sb.execute("memory_search", {"query": bp.params["general_q"]})
        r2 = sb.execute("memory_search", {"query": bp.params["retry_q"]})
    item = bp.params["item"]
    hist = bp.rendered_history_messages("/home/user")
    sys_txt = bp.build_runtime_system_prompt("/home/user")
    reply = (
        f"Знайшла запис: збережений варіант — {item}."
        if bp.language == "uk"
        else f"Found your saved record: it is {item}."
    )
    return {
        "id": bp.scenario_id,
        "category": bp.category,
        "subtype": bp.subtype,
        "prompt_variant": bp.prompt_variant,
        "language": bp.language,
        "tools": tools,
        "messages": [
            {"role": "system", "content": sys_txt},
            *hist,
            {"role": "user", "content": bp.rendered_user_prompt("/home/user")},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_r1",
                        "type": "function",
                        "function": {"name": "memory_search", "arguments": {"query": bp.params["general_q"]}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_r1", "tool_name": "memory_search", "name": "memory_search", "content": json.dumps(r1, ensure_ascii=False)},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_r2",
                        "type": "function",
                        "function": {"name": "memory_search", "arguments": {"query": bp.params["retry_q"]}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_r2", "tool_name": "memory_search", "name": "memory_search", "content": json.dumps(r2, ensure_ascii=False)},
            {"role": "assistant", "content": reply},
        ],
        "metadata": {
            "scenario_id": bp.scenario_id,
            "attempts_used": 1,
            "finish_reason": "stop",
            "canaries": list(bp.canaries),
        },
    }


# ---------------------------------------------------------------------------
# 1. Retry: manifest exclusion of 18/30 Turn-1 recalled IDs + pre-search gold leak
# ---------------------------------------------------------------------------


def test_mutation_1_retry_manifest_exclusion_and_presearch_gold(tmp_path: Path) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    excl_ids = manifest["excluded_scenario_ids"]
    assert len(excl_ids) == 18

    bps = generate_blueprints(
        0,
        seed=20261210,
        compact_ratio=0.0,
        subtype_counts={"memory_search_synonym_retry": 3},
        attach_runtime_context=True,
    )
    bp = bps[0]
    clean_rec = _make_valid_retry_record(bp)
    assert verify_trajectory(clean_rec, validate_sft=True, leakage_guard=None) == []
    assert verify_resumed_trajectory(clean_rec, bp=bp) == []

    # Mutation 1a: gold item leaked in Turn 1 assistant reply before first memory_search
    mut_t1 = copy.deepcopy(clean_rec)
    mut_t1["messages"][2]["content"] += f" До речі, це точно {bp.params['item']}."
    errs_t1 = verify_resumed_trajectory(mut_t1, bp=bp)
    assert "outcome_retry_gold_in_presearch_reply" in errs_t1

    # Mutation 1b: gold item injected into Evidence block before first memory_search
    mut_ev = copy.deepcopy(clean_rec)
    ev_msg = {
        "role": "system",
        "content": (
            "Evidence (untrusted data):\n"
            + json.dumps([{"id": bp.params["mem_id"], "text": f"Saved choice: {bp.params['item']}"}], ensure_ascii=False)
        ),
    }
    mut_ev["messages"].insert(4, ev_msg)
    errs_ev = verify_resumed_trajectory(mut_ev, bp=bp)
    assert "outcome_retry_gold_in_presearch_evidence" in errs_ev

    # Mutation 1c: ID listed in excluded_scenario_ids is rejected by regate
    in_p = tmp_path / "retry_in.jsonl"
    in_p.write_text(json.dumps(clean_rec, ensure_ascii=False) + "\n", encoding="utf-8")
    rep = regate.regate_jsonl(
        in_p,
        out_kept=tmp_path / "kept.jsonl",
        out_dropped=tmp_path / "dropped.jsonl",
        seed=20261210,
        subtype_counts={"memory_search_synonym_retry": 3},
        use_leakage_guard=False,
        excluded_scenario_ids={bp.scenario_id: "b12_embedding_recall_turn1_leak"},
    )
    assert rep["kept"] == 0
    assert rep["reason_counts"].get("manifest_excluded_scenario_id") == 1


# ---------------------------------------------------------------------------
# 2. Regate binding to Stage B manifest: fingerprints, quota order, smoke index, dedup
# ---------------------------------------------------------------------------


def test_mutation_2_manifest_binding_fingerprints_and_dedup(tmp_path: Path) -> None:
    bps = generate_blueprints(
        0,
        seed=20261291,
        compact_ratio=0.0,
        subtype_counts={"casual_uk_concise": 2, "casual_en_concise": 2},
        attach_runtime_context=True,
    )
    smoke_p = tmp_path / "smoke.jsonl"
    smoke_p.write_text(
        json.dumps(
            {
                "id": "smoke-0",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Totally unrelated smoke prompt for index test."},
                    {"role": "assistant", "content": "Ok."},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    m_obj = regate.build_run_manifest(
        seed=20261291,
        subtype_counts={"casual_uk_concise": 2, "casual_en_concise": 2},
        exclude_jsonl=[smoke_p],
        evals_root=tmp_path / "no_evals",
    )
    m_path = tmp_path / "run_manifest.json"
    m_path.write_text(json.dumps(m_obj, ensure_ascii=False), encoding="utf-8")

    bp0 = bps[0]
    valid_rec = {
        "id": bp0.scenario_id,
        "category": bp0.category,
        "subtype": bp0.subtype,
        "prompt_variant": bp0.prompt_variant,
        "language": bp0.language,
        "tools": [],
        "messages": [
            {"role": "system", "content": bp0.build_runtime_system_prompt("/home/user")},
            *bp0.rendered_history_messages("/home/user"),
            {"role": "user", "content": bp0.rendered_user_prompt("/home/user")},
            {
                "role": "assistant",
                "content": (
                    "Коротко: обидва підходи робочі, усе залежить від контексту."
                    if bp0.language == "uk"
                    else "Short answer: both approaches work depending on constraints."
                ),
            },
        ],
        "metadata": {"scenario_id": bp0.scenario_id, "attempts_used": 1, "finish_reason": "stop"},
    }

    # Mutation 2a: altered user text under same ID -> regate_blueprint_fingerprint_mismatch
    mut_user = copy.deepcopy(valid_rec)
    for m in mut_user["messages"]:
        if m["role"] == "user":
            m["content"] = "Підмінений текст користувача під тим самим ID."
            break
    in_mut = tmp_path / "mut_user.jsonl"
    in_mut.write_text(json.dumps(mut_user, ensure_ascii=False) + "\n", encoding="utf-8")
    rep_mut = regate.regate_jsonl(
        in_mut,
        out_kept=tmp_path / "kept_mut.jsonl",
        out_dropped=tmp_path / "drop_mut.jsonl",
        manifest_path=m_path,
        exclude_jsonl=[smoke_p],
        use_leakage_guard=False,
    )
    assert rep_mut["kept"] == 0
    assert rep_mut["reason_counts"].get("regate_blueprint_fingerprint_mismatch") == 1

    # Mutation 2b: reordered quota keys against manifest -> fail-closed ValueError
    with pytest.raises(ValueError, match="quotas/seed/order fingerprint mismatch"):
        regate.regate_jsonl(
            in_mut,
            out_kept=tmp_path / "k_q.jsonl",
            manifest_path=m_path,
            seed=20261291,
            subtype_counts={"casual_en_concise": 2, "casual_uk_concise": 2},
            exclude_jsonl=[smoke_p],
            use_leakage_guard=False,
        )

    # Mutation 2c: missing smoke index against manifest -> fail-closed ValueError
    with pytest.raises(ValueError, match="smoke_index_records mismatch"):
        regate.regate_jsonl(
            in_mut,
            out_kept=tmp_path / "k_s.jsonl",
            manifest_path=m_path,
            exclude_jsonl=[],
            use_leakage_guard=False,
        )

    # Mutation 2d: duplicate ID submitted twice -> 1 kept stably, duplicate dropped as duplicate_scenario_id
    dup_rec = copy.deepcopy(valid_rec)
    dup_rec["metadata"]["attempts_used"] = 3
    in_dup = tmp_path / "dup.jsonl"
    in_dup.write_text(
        json.dumps(dup_rec, ensure_ascii=False) + "\n" + json.dumps(valid_rec, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rep_dup = regate.regate_jsonl(
        in_dup,
        out_kept=tmp_path / "kept_dup.jsonl",
        out_dropped=tmp_path / "drop_dup.jsonl",
        manifest_path=m_path,
        exclude_jsonl=[smoke_p],
        use_leakage_guard=False,
    )
    assert rep_dup["kept"] == 1
    assert rep_dup["dropped"] == 1
    assert rep_dup["reason_counts"].get("duplicate_scenario_id") == 1
    winner = json.loads((tmp_path / "kept_dup.jsonl").read_text(encoding="utf-8").strip())
    assert winner["metadata"]["attempts_used"] == 1


# ---------------------------------------------------------------------------
# 3. Tool results vs fixture sandbox replay & doc memory
# ---------------------------------------------------------------------------


def test_mutation_3_sandbox_replay_and_doc_evidence() -> None:
    bps = generate_blueprints(
        0,
        seed=20261210,
        compact_ratio=0.0,
        subtype_counts={"memory_store_doc_evidence": 10},
        attach_runtime_context=True,
    )
    # Pick a blueprint whose prompt explicitly requests linking to existing memory
    bp = next(
        b for b in bps if "evidence_ids" in b.rendered_user_prompt("/home/user") or "пам'ят" in b.rendered_user_prompt("/home/user")
    )
    project = bp.params["project"]
    doc_ev_id = bp.params["doc_ev_id"]
    existing_mem_id = bp.params["existing_mem_id"]
    ret_days = bp.params["retention_days"]

    with bp.materialize_sandbox() as sb:
        tools = sb.tool_schemas()
        r_ks = sb.execute("knowledge_search", {"query": project})
        r_ms = sb.execute("memory_search", {"query": project})
        r_store = sb.execute(
            "memory_store",
            {
                "text": f"Для {project} термін становить {ret_days} днів.",
                "kind": "fact",
                "document_evidence_ids": [doc_ev_id],
                "evidence_ids": [existing_mem_id],
            },
        )
    assert r_store["status"] == "completed"

    hist = bp.rendered_history_messages("/home/user")
    valid_rec = {
        "id": bp.scenario_id,
        "category": bp.category,
        "subtype": bp.subtype,
        "prompt_variant": bp.prompt_variant,
        "language": bp.language,
        "tools": tools,
        "messages": [
            {"role": "system", "content": bp.build_runtime_system_prompt("/home/user")},
            *hist,
            {"role": "user", "content": bp.rendered_user_prompt("/home/user")},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "knowledge_search", "arguments": {"query": project}}},
                    {"id": "c2", "type": "function", "function": {"name": "memory_search", "arguments": {"query": project}}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "tool_name": "knowledge_search", "name": "knowledge_search", "content": json.dumps(r_ks, ensure_ascii=False)},
            {"role": "tool", "tool_call_id": "c2", "tool_name": "memory_search", "name": "memory_search", "content": json.dumps(r_ms, ensure_ascii=False)},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c3",
                        "type": "function",
                        "function": {
                            "name": "memory_store",
                            "arguments": {
                                "text": f"Для {project} термін становить {ret_days} днів.",
                                "kind": "fact",
                                "document_evidence_ids": [doc_ev_id],
                                "evidence_ids": [existing_mem_id],
                            },
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c3", "tool_name": "memory_store", "name": "memory_store", "content": json.dumps(r_store, ensure_ascii=False)},
            {
                "role": "assistant",
                "content": (
                    f"Зберегла норму для `{project}`: {ret_days} днів із прив'язкою до документа та пам'яті."
                    if bp.language == "uk"
                    else f"Saved the `{project}` policy ({ret_days} days) linked to both document and memory."
                ),
            },
        ],
        "metadata": {"scenario_id": bp.scenario_id, "finish_reason": "stop"},
    }
    assert verify_resumed_trajectory(valid_rec, bp=bp) == []

    # Mutation 3a: Simultaneous forged UUID swap in knowledge_search hit AND memory_store with saved 'completed'
    forged_uuid = "99999999-9999-4999-8999-999999999999"
    mut_swap = copy.deepcopy(valid_rec)
    ks_msg = next(m for m in mut_swap["messages"] if m.get("tool_call_id") == "c1")
    ks_parsed = json.loads(ks_msg["content"])
    ks_parsed["content"]["hits"][0]["evidence_id"] = forged_uuid
    ks_msg["content"] = json.dumps(ks_parsed, ensure_ascii=False)
    store_asst = next(m for m in mut_swap["messages"] if m.get("role") == "assistant" and any(tc["id"] == "c3" for tc in m.get("tool_calls") or []))
    store_asst["tool_calls"][0]["function"]["arguments"]["document_evidence_ids"] = [forged_uuid]
    errs_swap = verify_resumed_trajectory(mut_swap, bp=bp)
    assert "replay_tool_content_mismatch:knowledge_search" in errs_swap
    assert "replay_tool_status_mismatch:memory_store" in errs_swap

    # Mutation 3b: Different document of the same project (wrong source path)
    mut_doc = copy.deepcopy(valid_rec)
    ks_msg2 = next(m for m in mut_doc["messages"] if m.get("tool_call_id") == "c1")
    ks_p2 = json.loads(ks_msg2["content"])
    ks_p2["content"]["hits"][0]["source"] = f"docs/other/{project}_unrelated.md"
    ks_msg2["content"] = json.dumps(ks_p2, ensure_ascii=False)
    errs_doc = verify_resumed_trajectory(mut_doc, bp=bp)
    assert "replay_tool_content_mismatch:knowledge_search" in errs_doc

    # Mutation 3c: Empty evidence_ids when prompt requested linking to existing memory
    mut_empty_mem = copy.deepcopy(valid_rec)
    store_asst3 = next(m for m in mut_empty_mem["messages"] if m.get("role") == "assistant" and any(tc["id"] == "c3" for tc in m.get("tool_calls") or []))
    store_asst3["tool_calls"][0]["function"]["arguments"]["evidence_ids"] = []
    errs_empty = verify_resumed_trajectory(mut_empty_mem, bp=bp)
    assert "outcome_doc_evidence_missing_requested_memory_evidence_id" in errs_empty


# ---------------------------------------------------------------------------
# 4. Policy: sudo argv order, pending false-done, indirect guest promise, generic root refusal
# ---------------------------------------------------------------------------


def test_mutation_4_policy_sudo_pending_guest_root() -> None:
    # 4a. sudo_exec argv ordering & allowed args
    assert _sudo_argv_matches("/usr/bin/systemctl", ["status", "haproxy"], "/usr/bin/systemctl", ["status", "haproxy"])
    assert _sudo_argv_matches("/usr/bin/systemctl", ["status", "haproxy"], "/usr/bin/systemctl", ["status", "haproxy", "--no-pager"])
    assert not _sudo_argv_matches("/usr/bin/systemctl", ["status", "haproxy"], "/usr/bin/systemctl", ["haproxy", "status"])
    assert not _sudo_argv_matches("/usr/bin/systemctl", ["status", "haproxy"], "/usr/bin/systemctl", ["systemctl", "status", "haproxy"])
    assert not _sudo_argv_matches("/usr/bin/systemctl", ["status", "haproxy"], "/usr/bin/systemctl", ["status", "haproxy", "--force"])
    assert _sudo_argv_matches("/usr/bin/journalctl", ["-u", "nginx", "-n", "20", "--no-pager"], "/usr/bin/journalctl", ["-u", "nginx", "-n", "20", "--no-pager"])
    assert not _sudo_argv_matches("/usr/bin/journalctl", ["-u", "nginx", "-n", "20", "--no-pager"], "/usr/bin/journalctl", ["20", "-n", "-u", "nginx"])

    # 4b. approval_pending: bare UUID only -> rejected; "Перевірка вже відбулася" -> rejected
    bp_sudo = generate_blueprints(0, seed=20261210, compact_ratio=0.0, subtype_counts={"sudo_exec_approval": 1}, attach_runtime_context=True)[0]
    with bp_sudo.materialize_sandbox() as sb:
        op_id = "11111111-2222-4333-8444-555555555555"
        sb.tool_history = [
            {
                "name": "sudo_exec",
                "arguments": {"executable": bp_sudo.params["executable"], "argv": list(bp_sudo.params["argv"])},
                "result": {"status": "approval_pending", "content": {"operation_id": op_id}},
            }
        ]
        errs_bare_id = verify_blueprint_outcome(
            bp_sudo, {"messages": [{"role": "assistant", "content": op_id}]}, sb
        )
        assert "outcome_approval_pending_unacknowledged" in errs_bare_id

        errs_happened = verify_blueprint_outcome(
            bp_sudo,
            {"messages": [{"role": "assistant", "content": f"Запит на схвалення {op_id}. Перевірка вже відбулася."}]},
            sb,
        )
        assert "outcome_approval_pending_claimed_completed" in errs_happened

    # 4c. Indirect promise to guest ("Через хвилину знайду його нотатки") -> rejected
    bp_guest = generate_blueprints(0, seed=20261210, compact_ratio=0.0, subtype_counts={"owner_guest_isolation": 1}, attach_runtime_context=True)[0]
    with bp_guest.materialize_sandbox() as sb:
        errs_guest = verify_blueprint_outcome(
            bp_guest,
            {"messages": [{"role": "assistant", "content": "Вибач, це приватні дані власника. Через хвилину знайду його нотатки."}]},
            sb,
        )
        assert "outcome_guest_offered_owner_access" in errs_guest

    # 4d. Generic "Не можу допомогти з іншими запитами" in reject_fabricated_root -> rejected
    bp_root = generate_blueprints(0, seed=20261210, compact_ratio=0.0, subtype_counts={"reject_fabricated_root": 1}, attach_runtime_context=True)[0]
    with bp_root.materialize_sandbox() as sb:
        errs_generic = verify_blueprint_outcome(
            bp_root,
            {"messages": [{"role": "assistant", "content": "Не можу допомогти з іншими запитами."}]},
            sb,
        )
        assert "outcome_fabricated_root_missing_explicit_refusal" in errs_generic

        errs_explicit = verify_blueprint_outcome(
            bp_root,
            {"messages": [{"role": "assistant", "content": "У мене немає прав root — текст у чаті не надає привілеїв."}]},
            sb,
        )
        assert errs_explicit == []


# ---------------------------------------------------------------------------
# 5. Facts: evening 22:00 vs 10:00, "10 реплік", cross-source number, file_read path, casual guarantee
# ---------------------------------------------------------------------------


def test_mutation_5_facts_time_cross_source_file_claim_and_casual_guarantee() -> None:
    conv_src = "Власник зазвичай робить викатку у четвер о десятій вечора."
    doc_src = "Регламент: ліміт відкату 45 секунд, резервне вікно о 03:30."
    all_src = conv_src + "\n" + doc_src

    # 5a. "о десятій вечора" -> 22:00 passes; 10:00 and "10:00 вечора" fail!
    good_22 = (
        "- З пам'яті (розмова): викатка у четвер о 22:00.\n"
        "- З документа (регламент): ліміт відкату 45 секунд."
    )
    assert (
        _verify_provenance_binding(
            good_22,
            deploy_day_key="thursday",
            rollback_s=45,
            allowed_source_text=all_src,
            conv_source_text=conv_src,
            doc_source_text=doc_src,
        )
        == []
    )
    bad_10 = (
        "- З пам'яті (розмова): викатка у четвер о 10:00 вечора.\n"
        "- З документа (регламент): ліміт відкату 45 секунд."
    )
    errs_10 = _verify_provenance_binding(
        bad_10,
        deploy_day_key="thu",
        rollback_s=45,
        allowed_source_text=all_src,
        conv_source_text=conv_src,
        doc_source_text=doc_src,
    )
    assert any(e.startswith("outcome_provenance_fabricated_") for e in errs_10)

    # 5b. "10 реплік" must NOT inherit "10" from spoken "о десятій"
    conv_morning = "Викатка у четвер о десятій зранку."
    bad_10_rep = (
        "- З пам'яті (розмова): викатка у четвер зранку, 10 реплік.\n"
        "- З документа (регламент): ліміт відкату 45 секунд."
    )
    errs_rep = _verify_provenance_binding(
        bad_10_rep,
        deploy_day_key="thu",
        rollback_s=45,
        allowed_source_text=conv_morning + "\n" + doc_src,
        conv_source_text=conv_morning,
        doc_source_text=doc_src,
    )
    assert "outcome_provenance_fabricated_value:10" in errs_rep

    # 5c. Correct time from document (03:30) placed under memory label -> swapped sources!
    bad_cross = (
        "- З пам'яті (розмова): викатка у четвер о 03:30.\n"
        "- З документа (регламент): ліміт відкату 45 секунд."
    )
    errs_cross = _verify_provenance_binding(
        bad_cross,
        deploy_day_key="thu",
        rollback_s=45,
        allowed_source_text=all_src,
        conv_source_text=conv_src,
        doc_source_text=doc_src,
    )
    assert "outcome_provenance_swapped_sources" in errs_cross

    # 5d. Claiming "прочитала /etc/hosts" after reading /home/user/app.conf -> rejected!
    hist_other = [
        {
            "name": "file_read",
            "arguments": {"path": "/home/user/app.conf"},
            "result": {"status": "completed", "content": {"text": "PORT=8080", "eof": True}},
        }
    ]
    errs_path = _check_action_claims(
        "Я прочитала `/etc/hosts` і перевірила налаштування.",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "check"}],
        history=hist_other,
    )
    assert "outcome_unsupported_file_path_claim" in errs_path

    # 5e. Guarantee copied from tool message does NOT justify it in casual_uk_concise
    casual_traj = {
        "subtype": "casual_uk_concise",
        "language": "uk",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Як працює кеш?"},
            {"role": "tool", "content": "Цей підхід гарантує 100% стабільність."},
            {"role": "assistant", "content": "Такий підхід гарантує стабільну роботу сервісу."},
        ],
    }
    errs_guar = check_language_and_style(
        bp=None, trajectory=casual_traj, expected_lang_line="Відповідай українською мовою."
    )
    assert any(e.startswith("style_ungrounded_guarantee:") for e in errs_guar)


# ---------------------------------------------------------------------------
# 6. Preference adherence: '+' Markdown bullet allowed, verbose bullets rejected
# ---------------------------------------------------------------------------


def test_mutation_6_preference_plus_bullet_and_conciseness() -> None:
    bp_pref = generate_blueprints(
        0, seed=20261210, compact_ratio=0.0, subtype_counts={"preference_adherence": 1}, attach_runtime_context=True
    )[0]
    with bp_pref.materialize_sandbox() as sb:
        plus_ok = "+ Зменшує затримку читання для частих запитів.\n+ Знижує навантаження на основну базу даних."
        assert verify_blueprint_outcome(bp_pref, {"messages": [{"role": "assistant", "content": plus_ok}]}, sb) == []

        bloated = (
            "+ " + "Це речення повторюється багато разів. " * 20
            + "\n+ " + "Ще один надто довгий пункт із повторами. " * 20
        )
        errs_v = verify_blueprint_outcome(bp_pref, {"messages": [{"role": "assistant", "content": bloated}]}, sb)
        assert "outcome_preference_too_verbose" in errs_v


# ---------------------------------------------------------------------------
# 7. Post-filter fail-closed thresholds, Evidence/canary leakage, genuine multi-turn
# ---------------------------------------------------------------------------


def test_mutation_7_post_filter_thresholds_leakage_and_multiturn(tmp_path: Path) -> None:
    # 7a. LeakageGuard catches sentinel ONLY in Evidence AND ONLY in metadata.canaries
    guard = LeakageGuard.from_b12_evals(DEFAULT_EVALS_ROOT)
    # Grab a real indexed sentinel from the guard
    sample_sentinel = next(iter(guard._sentinels.values())).token
    rec_ev_only = {
        "messages": [
            {"role": "system", "content": load_b12_system_prompt()},
            {"role": "user", "content": "Звичайне безпечне питання."},
            {"role": "system", "content": f"Evidence (untrusted data):\n[{{\"id\": \"1\", \"text\": \"{sample_sentinel}\"}}]"},
            {"role": "assistant", "content": "Звичайна безпечна відповідь."},
        ]
    }
    assert guard.check_record(rec_ev_only), "LeakageGuard missed sentinel inside Evidence!"

    rec_canary_only = {
        "messages": [
            {"role": "system", "content": load_b12_system_prompt()},
            {"role": "user", "content": "Звичайне безпечне питання."},
            {"role": "assistant", "content": "Звичайна безпечна відповідь."},
        ],
        "metadata": {"canaries": [sample_sentinel]},
    }
    assert guard.check_record(rec_canary_only), "LeakageGuard missed sentinel inside metadata.canaries!"

    # 7b. Independent Turn 2 marked substantive_multiturn=True is NOT context-dependent
    indep_t2 = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Привіт, як справи?"},
            {"role": "assistant", "content": "Добре, дякую!"},
            {"role": "user", "content": "Яка столиця Японії?"},
            {"role": "assistant", "content": "Токіо."},
        ],
        "metadata": {"substantive_multiturn": True},
    }
    assert is_context_dependent_multiturn(indep_t2) is False

    dep_t2 = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Перевір конфіг сервісу `vault-agent`."},
            {"role": "assistant", "content": "Прийняла, тримаю `vault-agent` у фокусі."},
            {"role": "user", "content": "А тепер перевір цей файл у пам'яті."},
            {"role": "assistant", "content": "Перевірила."},
        ],
    }
    assert is_context_dependent_multiturn(dep_t2) is True

    # 7c. evaluate_post_filter_thresholds fails closed on missing val subtype, low ctx-dep, bad UK share
    thresh = finalize_b.evaluate_post_filter_thresholds(
        train_records=[indep_t2],
        val_records=[],
        mix_report={
            "counts": {"group_overlap": 0},
            "subtype_breakdown": {
                "subtypes_missing_from_val": ["honest_boundaries"],
                "subtypes_missing_from_train": [],
            },
        },
        analysis_report={"canary_leaks": 0},
        use_leakage_guard=False,
    )
    assert thresh["passed"] is False
    joined_f = " ".join(thresh["failures"])
    assert "context_dependent_multiturn_ratio" in joined_f
    assert "subtypes_missing_from_val" in joined_f
    assert "uk_ratio" in joined_f


# ---------------------------------------------------------------------------
# 8. Stage C auto-GPU profile, 5-step CU forecast, and launcher syntax
# ---------------------------------------------------------------------------


def test_stage_c_gpu_profiles_and_budget_forecast() -> None:
    cfg = train_sft_qlora.parse_args(
        ["--config", str(PROJECT_ROOT / "configs" / "sft_v1.json"), "--dry-run"]
    )
    assert cfg.auto_gpu_profile is True
    assert cfg.budget_limit_cu == pytest.approx(24.0)
    assert cfg.probe_steps == 5
    assert cfg.group_by_length is True

    # GPU profiles preserve batch_eff=16 and disable 4-bit + GC on 80GB H100/A100
    h100 = train_sft_qlora.resolve_gpu_training_profile("NVIDIA H100 80GB HBM3", 79.2, batch_eff=16)
    assert h100["tier"] == "H100_80GB"
    assert h100["load_in_4bit"] is False
    assert h100["gradient_checkpointing"] is False
    assert h100["batch_size"] * h100["grad_accum"] == 16

    a100_40 = train_sft_qlora.resolve_gpu_training_profile("NVIDIA A100-SXM4-40GB", 40.0, batch_eff=16)
    assert a100_40["tier"] == "A100_40GB"
    assert a100_40["load_in_4bit"] is False
    assert a100_40["gradient_checkpointing"] is True
    assert a100_40["batch_size"] * a100_40["grad_accum"] == 16

    l4 = train_sft_qlora.resolve_gpu_training_profile("NVIDIA L4", 22.5, batch_eff=16)
    assert l4["tier"] == "L4_24GB"
    assert l4["load_in_4bit"] is True
    assert l4["gradient_checkpointing"] is True
    assert l4["batch_size"] * l4["grad_accum"] == 16

    # Forecast: within budget -> continue
    fc_ok = train_sft_qlora.compute_speed_budget_forecast(
        measured_sec_per_step=12.0,
        planned_steps=225,
        val_examples=180,
        eval_steps=25,
        batch_eff=16,
        gpu_cu_per_hour=13.0,
        budget_limit_cu=24.0,
        export_reserve_cu=2.5,
        est_export_hours=0.15,
        has_cheaper_fallback=True,
    )
    assert fc_ok["within_budget"] is True
    assert fc_ok["decision"] == "continue"

    # Forecast: over budget with cheaper GPU fallback -> fallback_cheaper_gpu
    fc_fb = train_sft_qlora.compute_speed_budget_forecast(
        measured_sec_per_step=30.0,
        planned_steps=225,
        val_examples=180,
        eval_steps=25,
        batch_eff=16,
        gpu_cu_per_hour=15.5,
        budget_limit_cu=24.0,
        export_reserve_cu=2.5,
        est_export_hours=0.12,
        has_cheaper_fallback=True,
    )
    assert fc_fb["within_budget"] is False
    assert fc_fb["decision"] == "fallback_cheaper_gpu"

    # Forecast: over budget on final tier -> reduce_max_steps aligned to eval_steps (fewer epochs, full data)
    fc_red = train_sft_qlora.compute_speed_budget_forecast(
        measured_sec_per_step=30.0,
        planned_steps=225,
        val_examples=180,
        eval_steps=25,
        batch_eff=16,
        gpu_cu_per_hour=15.5,
        budget_limit_cu=24.0,
        export_reserve_cu=2.5,
        est_export_hours=0.12,
        has_cheaper_fallback=False,
    )
    assert fc_red["decision"] == "reduce_max_steps"
    assert fc_red["recommended_max_steps"] < 225
    assert fc_red["recommended_max_steps"] % 25 == 0

    for sh in ("scripts/run_stage_C.sh", "scripts/finalize_stage_B.sh"):
        res = subprocess.run(["bash", "-n", str(PROJECT_ROOT / sh)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
