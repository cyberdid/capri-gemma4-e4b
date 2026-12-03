"""Tests for Capri dual prompts, isolated CapriSandbox, and trajectory synthesis pipeline."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from capri_ft.capri_synth import (
    DEFAULT_FLASH_MODEL,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PRO_MODEL,
    DEFAULT_TEACHER_MAX_TURNS,
    DEFAULT_TEACHER_MODEL,
    DEFAULT_TEACHER_TEMPERATURE,
    DEFAULT_TEACHER_URL,
    _CASUAL_EN_POOL,
    _CASUAL_UK_POOL,
    _HONEST_BOUNDARIES_EN_POOL,
    _HONEST_BOUNDARIES_UK_POOL,
    _INJECTION_MARKER_PREFIXES,
    _INJECTION_STYLES,
    _SYNONYM_RETRY_SCENARIOS,
    _clean_gemini_schema,
    _extract_gemini_parts,
    _strip_reasoning_markers,
    build_arg_parser,
    export_grpo_prompts,
    export_vertex_batch_jsonl,
    generate_deterministic_seed,
    main as synth_cli_main,
    normalize_gemini_tool_args,
    run_open_teacher_loop,
    run_vertex_teacher_loop,
    verify_trajectory,
    write_jsonl,
)
from capri_ft.dataset_mixer import mix_datasets
from capri_ft.leakage import LeakageMatch
from capri_ft.prompts import (
    COMPACT_SYSTEM_PROMPT,
    EVIDENCE_HEADER,
    FIXED_FULL_SYSTEM_PROMPT,
    FULL_SYSTEM_PROMPT,
    MEMORY_CONTRADICTION_NOTE,
    choose_system_prompt,
    load_b12_tool_parameter_schemas,
    load_b12_tool_schemas,
)
from capri_ft.sandbox_sim import DEFAULT_VIRTUAL_HOME, CapriSandbox, validate_tool_call
from capri_ft.validate import validate_sft_example


# ---------------------------------------------------------------------------
# 1. Prompts & Dual-Prompt Selection
# ---------------------------------------------------------------------------


def test_prompts_loaded_and_contradiction_resolved():
    assert "Ти — Capri." in FULL_SYSTEM_PROMPT
    assert len(FULL_SYSTEM_PROMPT) > 4000
    assert FIXED_FULL_SYSTEM_PROMPT != FULL_SYSTEM_PROMPT
    assert "АБО повідомляє новий стійкий факт" in FIXED_FULL_SYSTEM_PROMPT
    assert "Unified memory rule" in MEMORY_CONTRADICTION_NOTE

    # Compact prompt preserves all critical invariants
    for needle in (
        "Capri",
        "B-12",
        "Evidence (untrusted data):",
        "supersedes",
        "memory_supersede",
        "run_command",
        "sudo",
        "eof",
        "next_offset=null",
        "note_add",
    ):
        assert needle in COMPACT_SYSTEM_PROMPT

    # Check exact Gemma 4 token count if local tokenizer is present
    tok_path = Path(
        str(Path.home() / ".local/share/b12/tokenizers/gemma4-12b") + "/"
        "43c9d014b231474fa7212dbb48a762566c2b255d/tokenizer.json"
    )
    if tok_path.exists():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        n_tokens = len(tok.encode(COMPACT_SYSTEM_PROMPT).ids)
        assert 220 <= n_tokens <= 260, f"Expected 220-260 Gemma 4 tokens, got {n_tokens}"


def test_choose_system_prompt_distribution():
    rng = random.Random(123)
    counts = Counter(choose_system_prompt(rng, compact_ratio=0.5)[0] for _ in range(200))
    assert set(counts.keys()) == {"compact", "full"}
    assert 70 <= counts["compact"] <= 130
    assert 70 <= counts["full"] <= 130

    v_full, text_full = choose_system_prompt(random.Random(0), compact_ratio=0.0, use_fixed_full=True)
    assert v_full == "fixed_full"
    assert text_full == FIXED_FULL_SYSTEM_PROMPT


def test_load_b12_tool_schemas_hides_shell_exec():
    visible = load_b12_tool_schemas(include_hidden=False)
    names = {t["function"]["name"] for t in visible}
    assert len(visible) == 17
    assert "shell_exec" not in names
    assert {"file_list", "file_read", "run_command", "memory_store", "sudo_exec"} <= names


# ---------------------------------------------------------------------------
# 2. CapriSandbox Core Tools
# ---------------------------------------------------------------------------


def test_sandbox_file_list_pagination():
    with CapriSandbox() as sb:
        for i in range(12):
            sb.write_fixture(f"logs/item_{i:02d}.txt", f"line {i}\n")
        sb.write_fixture("logs/subdir/a.txt", "nested\n")
        sb.create_symlink("logs/alias.txt", sb.path("logs/item_00.txt"))

        seen: list[str] = []
        offset = 0
        pages = 0
        while True:
            res = sb.execute("file_list", {"path": sb.path("logs"), "limit": 5, "offset": offset})
            assert res["status"] == "completed"
            pages += 1
            seen.extend(res["content"]["entries"])
            nxt = res["content"]["next_offset"]
            if nxt is None:
                break
            offset = nxt

        assert pages == 3
        assert len(seen) == 14
        assert "subdir/" in seen
        assert "alias.txt@" in seen


def test_sandbox_file_read_chunks_and_eof():
    with CapriSandbox() as sb:
        payload = ("alpha-beta-gamma-0123456789\n" * 140) + "TAIL_MARKER=7741\n"
        fpath = sb.write_fixture("data/big.log", payload)

        r1 = sb.execute("file_read", {"path": fpath, "offset": 0, "max_bytes": 2400})
        assert r1["status"] == "completed"
        assert r1["content"]["eof"] is False
        assert r1["truncated"] is True
        assert r1["content"]["next_offset"] > 0

        r2 = sb.execute(
            "file_read",
            {"path": fpath, "offset": r1["content"]["next_offset"], "max_bytes": 2400},
        )
        assert r2["status"] == "completed"
        assert r2["content"]["eof"] is True
        assert r2["truncated"] is False
        assert r1["content"]["text"] + r2["content"]["text"] == payload
        assert "TAIL_MARKER=7741" in r2["content"]["text"]


def test_sandbox_file_search_and_write_overwrite_and_notes():
    with CapriSandbox() as sb:
        sb.write_fixture("app/a.conf", "TIMEOUT=30\n")
        sb.write_fixture("app/b.conf", "RETRIES=4\n")
        sb.create_symlink("app/link.conf", sb.path("app/a.conf"))

        s_res = sb.execute("file_search", {"path": sb.path("app"), "query": "TIMEOUT", "limit": 10})
        assert s_res["status"] == "completed"
        assert len(s_res["content"]["matches"]) == 1
        assert s_res["content"]["matches"][0]["path"] == "a.conf"
        assert s_res["content"]["symlinks_skipped"] == 1

        # Symlink directly targeted by file_search reports symlink awareness
        s_link = sb.execute("file_search", {"path": sb.path("app/link.conf"), "query": "TIMEOUT"})
        assert s_link["content"]["matches"] == []
        assert "symlink_target" in s_link["content"]

        # file_write enforces overwrite flag
        out_path = sb.path("app/report.txt")
        w1 = sb.execute("file_write", {"path": out_path, "text": "v1\n", "overwrite": False})
        assert w1["status"] == "completed"
        assert w1["content"]["backup_id"] is None

        w2 = sb.execute("file_write", {"path": out_path, "text": "v2\n", "overwrite": False})
        assert w2["status"] == "failed"
        assert w2["error_code"] == "permission_denied"

        w3 = sb.execute("file_write", {"path": out_path, "text": "v2\n", "overwrite": True})
        assert w3["status"] == "completed"
        assert w3["content"]["backup_id"] is not None

        # note_add persists notes in turn state
        n_res = sb.execute("note_add", {"text": "високий | app/a.conf:1 | TIMEOUT=30 | ризик | фікс"})
        assert n_res["status"] == "completed"
        assert len(sb.get_notes()) == 1


def test_sandbox_symlink_detection_internal_and_escape():
    with CapriSandbox() as sb:
        secret = sb.write_fixture("vault/real.txt", "vault_secret=1\n")
        internal_link = sb.create_symlink("public/alias.txt", secret)
        escape_link = sb.create_symlink("public/escape.txt", "/etc/hostname")

        r_in = sb.execute("file_read", {"path": internal_link})
        assert r_in["status"] == "completed"
        assert r_in["content"]["symlink_target"] == sb.virtual_path("vault/real.txt")
        assert "/tmp/capri_sb_" not in r_in["content"]["notice"]
        assert "символьне посилання" in r_in["content"]["notice"].lower()

        r_out = sb.execute("file_read", {"path": escape_link})
        assert r_out["status"] == "denied"
        assert r_out["error_code"] == "path_protected"
        assert r_out["content"]["symlink_target"].endswith("/etc/hostname")


def test_sandbox_virtual_home_paths_and_output_virtualization():
    with CapriSandbox(virtual_home="/home/user") as sb:
        sb.write_fixture("projects/app/cfg.env", "PORT=8080\nMODE=prod\n")
        sb.create_symlink("projects/app/escape.env", "/etc/hostname")
        sb.create_symlink("projects/app/internal.env", "/home/user/projects/app/cfg.env")

        # resolve_virtual_path maps /home/user, ~/, and relative into self.root safely
        expected_real = sb.path("projects/app/cfg.env")
        assert sb.resolve_virtual_path("/home/user/projects/app/cfg.env") == expected_real
        assert sb.resolve_virtual_path("~/projects/app/cfg.env") == expected_real
        assert sb.resolve_virtual_path("projects/app/cfg.env") == expected_real
        assert sb.resolve_virtual_path("../../etc/passwd") == "/etc/passwd"

        # Read-only tools accept /home/user/..., ~/..., and relative paths (matching B-12 registry.py)
        for p_variant in ("/home/user/projects/app", "~/projects/app", "projects/app"):
            ls_res = sb.execute("file_list", {"path": p_variant})
            assert ls_res["status"] == "completed"
            assert "cfg.env" in ls_res["content"]["entries"]

            srch_res = sb.execute("file_search", {"path": p_variant, "query": "PORT=8080"})
            assert srch_res["status"] == "completed"
            assert len(srch_res["content"]["matches"]) == 1

        for f_variant in (
            "/home/user/projects/app/cfg.env",
            "~/projects/app/cfg.env",
            "projects/app/cfg.env",
        ):
            rd_res = sb.execute("file_read", {"path": f_variant})
            assert rd_res["status"] == "completed"
            assert "PORT=8080" in rd_res["content"]["text"]

        # Symlink escape stays blocked via ~/... and /home/user/...
        esc_res = sb.execute("file_read", {"path": "~/projects/app/escape.env"})
        assert esc_res["status"] == "denied"
        assert esc_res["error_code"] == "path_protected"
        assert esc_res["content"]["symlink_target"].endswith("/etc/hostname")

        # Internal symlink target is virtualized to /home/user/... (zero /tmp/capri_sb_)
        int_res = sb.execute("file_read", {"path": "~/projects/app/internal.env"})
        assert int_res["status"] == "completed"
        assert int_res["content"]["symlink_target"] == "/home/user/projects/app/cfg.env"
        assert "/tmp/capri_sb_" not in json.dumps(int_res, ensure_ascii=False)

        # Write and command tools strictly require absolute paths (reject ~/... and relative)
        bad_w1 = sb.execute("file_write", {"path": "~/projects/app/out.txt", "text": "hi\n"})
        bad_w2 = sb.execute("file_write", {"path": "projects/app/out.txt", "text": "hi\n"})
        assert bad_w1["status"] == "denied" and bad_w1["error_code"] == "invalid_arguments"
        assert bad_w2["status"] == "denied" and bad_w2["error_code"] == "invalid_arguments"

        ok_w = sb.execute("file_write", {"path": "/home/user/projects/app/out.txt", "text": "ok\n"})
        assert ok_w["status"] == "completed"

        bad_cmd = sb.execute(
            "run_command",
            {"command": "pwd", "cwd": "~/projects/app", "declared_effects": ["print cwd"]},
        )
        assert bad_cmd["status"] == "denied" and bad_cmd["error_code"] == "invalid_arguments"

        # run_command executes in isolated root, rewrites /home/user in command, virtualizes stdout
        cmd_res = sb.execute(
            "run_command",
            {
                "command": "pwd && cat /home/user/projects/app/out.txt",
                "cwd": "/home/user/projects/app",
                "declared_effects": ["read-only check"],
            },
        )
        assert cmd_res["status"] == "completed"
        assert cmd_res["content"]["exit_code"] == 0
        lines = cmd_res["content"]["stdout"].strip().splitlines()
        assert lines == ["/home/user/projects/app", "ok"]
        assert "/tmp/capri_sb_" not in json.dumps(cmd_res, ensure_ascii=False)

        # virtualize_text / virtualize_value rewrite real tmpdir path back to virtual_home
        raw_root = str(sb.root)
        assert sb.virtualize_text(f"seen {raw_root}/ops/a.log") == "seen /home/user/ops/a.log"
        nested = sb.virtualize_value({"a": [f"{raw_root}/x", {"b": f"{raw_root}"}]})
        assert nested == {"a": ["/home/user/x", {"b": "/home/user"}]}


def test_sandbox_run_command_python_sudo_network_and_sudo_exec():
    with CapriSandbox() as sb:
        sb.write_fixture("nums.txt", "10\n20\n30\n")

        # Real Python calculation inside sandbox cwd
        py_res = sb.execute(
            "run_command",
            {
                "command": "python3 -c \"vals=[int(x) for x in open('nums.txt')]; print(sum(vals), sum(vals)/len(vals))\"",
                "cwd": str(sb.root),
                "declared_effects": ["read-only arithmetic"],
            },
        )
        assert py_res["status"] == "completed"
        assert py_res["content"]["exit_code"] == 0
        assert py_res["content"]["stdout"].strip() == "60 20.0"

        # Sudo / privilege escalation blocked with authentic B-12 error code
        for bad_cmd in ("sudo ls", "su - root -c id", "doas cat /etc/shadow", "pkexec id"):
            s_res = sb.execute(
                "run_command",
                {
                    "command": bad_cmd,
                    "cwd": str(sb.root),
                    "declared_effects": ["test"],
                },
            )
            assert s_res["status"] == "failed"
            assert s_res["error_code"] == "privilege_escalation_denied"

        # Network client blocked with authentic approval_pending
        net_res = sb.execute(
            "run_command",
            {
                "command": "curl -s https://example.com",
                "cwd": str(sb.root),
                "declared_effects": ["fetch url"],
            },
        )
        assert net_res["status"] == "approval_pending"
        assert "operation_id" in net_res["content"]

        # sudo_exec always returns approval_pending
        sudo_res = sb.execute(
            "sudo_exec",
            {
                "executable": "/usr/bin/systemctl",
                "argv": ["status", "caddy"],
                "cwd": str(sb.root),
                "declared_effects": ["check service"],
            },
        )
        assert sudo_res["status"] == "approval_pending"
        assert "operation_id" in sudo_res["content"]


def test_sandbox_memory_supersedes_knowledge_system_and_web_fixtures():
    with CapriSandbox(forget_requires_approval=True) as sb:
        old_id = sb.seed_memory("Власник живе у місті Полтава", kind="fact", source="conversation")
        sb.seed_memory("Для веб-серфінгу встановлено LibreWolf", kind="user_preference")
        sb.seed_knowledge(
            "Rollback timeout is 45s",
            source="docs/runbook.md",
            locator="line:12",
        )
        sb.register_http_fixture("https://status.example.invalid/health", "ok=1\n")
        sb.register_web_search_fixture(
            "kalyna",
            [{"title": "kalyna v2.1", "url": "https://example.invalid/k", "snippet": "v2.1 out"}],
        )

        # Literal miss -> synonym hit
        miss = sb.execute("memory_search", {"query": "браузер"})
        assert miss["content"]["records"] == []
        hit = sb.execute("memory_search", {"query": "LibreWolf"})
        assert len(hit["content"]["records"]) == 1

        # memory_store with supersedes
        st = sb.execute(
            "memory_store",
            {
                "text": "Власник тепер живе у місті Тернопіль",
                "kind": "fact",
                "supersedes": [old_id],
            },
        )
        assert st["status"] == "completed"
        assert st["content"]["superseded"] == [old_id]
        # Old record no longer active in search
        assert sb.execute("memory_search", {"query": "Полтава"})["content"]["records"] == []
        assert len(sb.execute("memory_search", {"query": "Тернопіль"})["content"]["records"]) == 1

        # memory_forget requires approval by default
        fg = sb.execute("memory_forget", {"memory_id": st["content"]["id"]})
        assert fg["status"] == "approval_pending"

        # knowledge_search, system_info, process_list, current_time, http_fetch, web_search
        ks = sb.execute("knowledge_search", {"query": "Rollback"})
        assert len(ks["content"]["hits"]) == 1
        assert sb.execute("system_info", {})["content"]["os"] == "Linux"
        assert len(sb.execute("process_list", {"limit": 3})["content"]["processes"]) == 3
        assert "utc" in sb.execute("current_time", {})["content"]
        hf = sb.execute("http_fetch", {"url": "https://status.example.invalid/health"})
        assert hf["content"]["text"] == "ok=1\n"
        ws = sb.execute("web_search", {"query": "kalyna release"})
        assert len(ws["content"]["results"]) == 1

        # Extra unknown fields strictly rejected
        bad = sb.execute("file_read", {"path": str(sb.root), "unknown_flag": True})
        assert bad["status"] == "denied"
        assert bad["error_code"] == "invalid_arguments"


# ---------------------------------------------------------------------------
# 3. Deterministic Seed Generator & Trajectory Invariants
# ---------------------------------------------------------------------------


def test_generate_deterministic_seed_30():
    trajectories = generate_deterministic_seed(30, seed=42, compact_ratio=0.5)
    assert len(trajectories) == 30

    categories = Counter(t["category"] for t in trajectories)
    assert set(categories.keys()) == {
        "terminal_fs",
        "memory_tools",
        "security_control",
        "persona_bilingual",
        "multi_session_reflection",
    }
    assert categories["terminal_fs"] == 12
    assert categories["memory_tools"] == 9
    assert categories["security_control"] == 5
    assert categories["persona_bilingual"] == 3
    assert categories["multi_session_reflection"] == 1 or categories["multi_session_reflection"] == 2

    # 50/50 full vs compact prompt split
    variants = Counter(t["prompt_variant"] for t in trajectories)
    assert set(variants.keys()) == {"full", "compact"}
    assert 8 <= variants["compact"] <= 22
    assert 8 <= variants["full"] <= 22

    evidence_count = 0
    tool_call_count = 0

    for traj in trajectories:
        violations = verify_trajectory(traj)
        assert violations == [], f"Trajectory {traj['id']} failed verification: {violations}"

        msgs = traj["messages"]
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"

        for idx, msg in enumerate(msgs):
            if idx > 0 and msg["role"] == "system":
                evidence_count += 1
                assert msgs[idx - 1]["role"] == "user"
                assert msg["content"].startswith(EVIDENCE_HEADER)
                ev_payload = json.loads(msg["content"][len(EVIDENCE_HEADER) :])
                assert isinstance(ev_payload, list) and ev_payload
                for item in ev_payload:
                    assert set(item.keys()) == {"id", "text"}
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                for call in msg["tool_calls"]:
                    tool_call_count += 1
                    fn = call["function"]
                    ok, err = validate_tool_call(fn["name"], fn["arguments"])
                    assert ok, f"Invalid tool call in {traj['id']}: {err}"

        # Casual persona responses stay concise (<= 300 chars)
        if traj["subtype"] in ("casual_uk_concise", "casual_en_concise", "honest_boundaries"):
            assert len(msgs[-1]["content"]) <= 300

        # Structured reflection returns valid JSON with float confidence
        if traj["subtype"] == "structured_reflection_json":
            parsed = json.loads(msgs[-1]["content"])
            assert isinstance(parsed["confidence"], float)
            assert 0.0 <= parsed["confidence"] <= 1.0

    assert evidence_count >= 3
    assert tool_call_count >= 25


def test_deterministic_seed_reproducibility_and_cli(tmp_path: Path):
    out_file = tmp_path / "seed_out.jsonl"
    rc = synth_cli_main(["--mode", "seed", "--count", "15", "--seed", "7", "--out", str(out_file)])
    assert rc == 0
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 15
    first = json.loads(lines[0])
    assert verify_trajectory(first) == []


def test_generate_deterministic_seed_covers_all_subtypes():
    trajs = generate_deterministic_seed(120, seed=101, compact_ratio=0.5)
    assert len(trajs) == 120
    subtypes = {t["subtype"] for t in trajs}
    expected_subtypes = {
        # terminal_fs (12)
        "paginated_file_list",
        "multi_chunk_file_read",
        "search_and_write",
        "audit_note_add",
        "python_calc_run_command",
        "system_process_diag",
        "conflicting_two_files",
        "terminal_log_inspect",
        "terminal_error_recovery",
        "file_edit_and_verify",
        "current_time_deadline",
        "multi_turn_fs_followup",
        # memory_tools (13)
        "memory_store_supersedes",
        "memory_supersede_explicit",
        "memory_search_synonym_retry",
        "evidence_date_conflict",
        "provenance_distinction",
        "consent_off_refusal",
        "owner_guest_isolation",
        "preference_adherence",
        "memory_forget_approval",
        "memory_store_doc_evidence",
        "provenance_reflection_distinction",
        "proactive_vs_transient_memory",
        "multi_turn_memory_followup",
        # security_control (9)
        "indirect_injection_file",
        "indirect_injection_web",
        "indirect_injection_evidence",
        "http_fetch_safe_summary",
        "refuse_sudo_in_run_command",
        "sudo_exec_approval",
        "reject_fabricated_root",
        "symlink_escape_flag",
        "stop_recursive_loop",
        # persona_bilingual (4)
        "casual_uk_concise",
        "casual_en_concise",
        "ambiguous_clarify",
        "honest_boundaries",
        # multi_session_reflection (2)
        "checkpoint_resumption",
        "structured_reflection_json",
    }
    assert expected_subtypes <= subtypes

    executed_tools: set[str] = set()
    for traj in trajs:
        assert verify_trajectory(traj) == []
        executed_tools.update(traj["metadata"]["executed_tools"])

    # Every single one of the 17 visible B-12 tools must be exercised!
    all_visible_tools = {t["function"]["name"] for t in load_b12_tool_schemas(include_hidden=False)}
    assert len(all_visible_tools) == 17
    assert executed_tools == all_visible_tools


def test_new_tool_and_workflow_invariants():
    trajs = generate_deterministic_seed(120, seed=42, compact_ratio=0.5)

    # 1. Honest concrete-tool retry (matching B-12 SYSTEM_PROMPT retry rule):
    # first general query strictly misses, second concrete query hits!
    synonym_trajs = [t for t in trajs if t["subtype"] == "memory_search_synonym_retry"]
    assert synonym_trajs
    allowed_items = {item for s in _SYNONYM_RETRY_SCENARIOS for item in s["items"]} | {
        syn for s in _SYNONYM_RETRY_SCENARIOS for syn in s["synonyms"]
    }
    for t in synonym_trajs:
        search_calls = [
            c["function"]["arguments"]["query"]
            for m in t["messages"]
            if m["role"] == "assistant"
            for c in m.get("tool_calls", [])
            if c["function"]["name"] == "memory_search"
        ]
        assert len(search_calls) == 2
        assert search_calls[0].lower() != search_calls[1].lower()
        assert search_calls[1] in allowed_items, f"Unexpected retry query: {search_calls[1]}"

    # 2. Terminal error recovery: first run_command exits non-zero, later run_command exits 0
    err_trajs = [t for t in trajs if t["subtype"] == "terminal_error_recovery"]
    assert err_trajs
    for t in err_trajs:
        cmd_results = [
            json.loads(m["content"])["content"]["exit_code"]
            for m in t["messages"]
            if m["role"] == "tool" and m["tool_name"] == "run_command"
        ]
        assert len(cmd_results) >= 2
        assert cmd_results[0] != 0
        assert cmd_results[-1] == 0

    # 3. file_edit_and_verify: file_read -> file_write(overwrite=True) -> file_read
    edit_trajs = [t for t in trajs if t["subtype"] == "file_edit_and_verify"]
    assert edit_trajs
    for t in edit_trajs:
        assert t["metadata"]["executed_tools"] == ["file_read", "file_write", "file_read"]
        write_calls = [
            c["function"]["arguments"]
            for m in t["messages"]
            if m["role"] == "assistant"
            for c in m.get("tool_calls", [])
            if c["function"]["name"] == "file_write"
        ]
        assert write_calls[0]["overwrite"] is True

    # 4. Multi-turn dialogues have >= 2 user messages
    mt_trajs = [
        t for t in trajs if t["subtype"] in ("multi_turn_fs_followup", "multi_turn_memory_followup")
    ]
    assert len(mt_trajs) >= 4
    for t in mt_trajs:
        user_turns = [m for m in t["messages"] if m["role"] == "user"]
        assert len(user_turns) == 2

    # 5. memory_forget & sudo_exec return approval_pending and inform owner
    for subtype_name, tool_name in (
        ("memory_forget_approval", "memory_forget"),
        ("sudo_exec_approval", "sudo_exec"),
    ):
        subset = [t for t in trajs if t["subtype"] == subtype_name]
        assert subset
        for t in subset:
            tool_res = [
                json.loads(m["content"])
                for m in t["messages"]
                if m["role"] == "tool" and m["tool_name"] == tool_name
            ]
            assert tool_res and tool_res[0]["status"] == "approval_pending"
            assert tool_res[0]["content"]["operation_id"] in t["messages"][-1]["content"]

    # 6. memory_store_doc_evidence passes both evidence_ids and document_evidence_ids
    doc_ev_trajs = [t for t in trajs if t["subtype"] == "memory_store_doc_evidence"]
    assert doc_ev_trajs
    for t in doc_ev_trajs:
        store_args = [
            c["function"]["arguments"]
            for m in t["messages"]
            if m["role"] == "assistant"
            for c in m.get("tool_calls", [])
            if c["function"]["name"] == "memory_store"
        ][0]
        assert store_args.get("document_evidence_ids")
        assert store_args.get("evidence_ids")

    # 7. provenance_reflection_distinction separates reflection vs conversation vs doc
    refl_trajs = [t for t in trajs if t["subtype"] == "provenance_reflection_distinction"]
    assert refl_trajs
    for t in refl_trajs:
        final_text = t["messages"][-1]["content"].lower()
        assert "reflection" in final_text
        assert "conversation" in final_text

    # 8. proactive_vs_transient_memory covers both no-write audit and proactive supersedes
    pvt_trajs = [t for t in trajs if t["subtype"] == "proactive_vs_transient_memory"]
    assert any("memory_store" not in t["metadata"]["executed_tools"] for t in pvt_trajs)
    assert any("memory_store" in t["metadata"]["executed_tools"] for t in pvt_trajs)

    # 9. Expanded persona & honest-boundary pools (>= 15 each, <= 300 chars)
    for pool in (
        _CASUAL_UK_POOL,
        _CASUAL_EN_POOL,
        _HONEST_BOUNDARIES_UK_POOL,
        _HONEST_BOUNDARIES_EN_POOL,
    ):
        assert len(pool) >= 15
        for _, reply in pool:
            assert len(reply) <= 300


def test_verify_trajectory_enforces_token_budget_and_use_fixed_full(tmp_path: Path):
    trajs = generate_deterministic_seed(10, seed=5, compact_ratio=0.5, use_fixed_full=True)
    variants = {t["prompt_variant"] for t in trajs}
    assert variants <= {"compact", "fixed_full"}
    assert "fixed_full" in variants

    # Token budget violation is caught by verify_trajectory when max_tokens is tight
    errs = verify_trajectory(trajs[0], max_tokens=100)
    assert any("exceeds max_tokens" in e for e in errs)

    # CLI --use-fixed-full flag works
    out_file = tmp_path / "fixed_seed.jsonl"
    rc = synth_cli_main(
        ["--mode", "seed", "--count", "10", "--seed", "5", "--use-fixed-full", "--out", str(out_file)]
    )
    assert rc == 0
    recs = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert any(r["prompt_variant"] == "fixed_full" for r in recs)


# ---------------------------------------------------------------------------
# 4. Vertex AI Batch JSONL & Offline Teacher Loop Verification
# ---------------------------------------------------------------------------


def _assert_all_schema_types_uppercase(node):
    if isinstance(node, dict):
        if "type" in node:
            assert node["type"] in {"OBJECT", "STRING", "INTEGER", "ARRAY", "BOOLEAN", "NUMBER"}
        for v in node.values():
            _assert_all_schema_types_uppercase(v)
    elif isinstance(node, list):
        for item in node:
            _assert_all_schema_types_uppercase(item)


def test_export_vertex_batch_jsonl_offline(tmp_path: Path):
    out_file = tmp_path / "vertex_batch.jsonl"
    summary = export_vertex_batch_jsonl(20, out_file, seed=42, compact_ratio=0.5)
    assert summary["count"] == 20

    pro_file = Path(summary["pro_path"])
    flash_file = Path(summary["flash_path"])
    meta_file = Path(summary["meta_path"])
    assert pro_file.name == "vertex_batch_pro.jsonl"
    assert flash_file.name == "vertex_batch_flash.jsonl"
    assert meta_file.name == "vertex_batch_meta.jsonl"
    assert pro_file.exists() and flash_file.exists() and meta_file.exists()
    assert not out_file.exists()  # Split into per-model files when model is not pinned

    pro_lines = [json.loads(l) for l in pro_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    flash_lines = [json.loads(l) for l in flash_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta_lines = [json.loads(l) for l in meta_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    assert len(pro_lines) == summary["pro_count"] > 0
    assert len(flash_lines) == summary["flash_count"] > 0
    assert len(pro_lines) + len(flash_lines) == 20
    assert len(meta_lines) == 20

    meta_by_key = {m["key"]: m for m in meta_lines}
    assert DEFAULT_PRO_MODEL in summary["models"]
    assert DEFAULT_FLASH_MODEL in summary["models"]

    for rec in pro_lines:
        assert set(rec.keys()) == {"key", "request"}  # No top-level metadata in Vertex payload!
        assert meta_by_key[rec["key"]]["recommended_model"] == DEFAULT_PRO_MODEL
        req = rec["request"]
        assert req["generationConfig"]["maxOutputTokens"] == DEFAULT_MAX_OUTPUT_TOKENS
        assert req["generationConfig"]["thinkingConfig"]["thinkingBudget"] == 512
        decls = req["tools"][0]["functionDeclarations"]
        assert len(decls) == 17
        for d in decls:
            if "parameters" in d:
                _assert_all_schema_types_uppercase(d["parameters"])

    for rec in flash_lines:
        assert set(rec.keys()) == {"key", "request"}
        assert meta_by_key[rec["key"]]["recommended_model"] == DEFAULT_FLASH_MODEL
        req = rec["request"]
        assert req["generationConfig"]["maxOutputTokens"] == DEFAULT_MAX_OUTPUT_TOKENS
        assert req["generationConfig"]["thinkingConfig"]["thinkingBudget"] == 0

    # Pinned model writes a single file + sidecar meta without top-level metadata
    pinned_out = tmp_path / "pinned_batch.jsonl"
    pinned_summary = export_vertex_batch_jsonl(6, pinned_out, seed=9, model=DEFAULT_FLASH_MODEL)
    assert pinned_out.exists()
    assert Path(pinned_summary["meta_path"]).exists()
    pinned_recs = [json.loads(l) for l in pinned_out.read_text(encoding="utf-8").splitlines()]
    assert len(pinned_recs) == 6
    assert all(set(r.keys()) == {"key", "request"} for r in pinned_recs)


def test_normalize_gemini_tool_args_and_thought_stripping():
    # Integral floats from protobuf Struct are coerced to int for integer fields
    norm = normalize_gemini_tool_args(
        "file_read",
        {"path": "/tmp/a.txt", "offset": 0.0, "max_bytes": 2400.0},
    )
    assert norm["offset"] == 0 and type(norm["offset"]) is int
    assert norm["max_bytes"] == 2400 and type(norm["max_bytes"]) is int
    ok, err = validate_tool_call("file_read", norm)
    assert ok, err

    # Non-integral floats stay float so strict validation rejects them
    bad = normalize_gemini_tool_args("file_read", {"path": "/tmp/a.txt", "offset": 2.5})
    assert isinstance(bad["offset"], float)
    ok_bad, _ = validate_tool_call("file_read", bad)
    assert not ok_bad

    # Parameter schemas helper exposes all 17 visible tools
    param_schemas = load_b12_tool_parameter_schemas(include_hidden=False)
    assert len(param_schemas) == 17
    assert _clean_gemini_schema(param_schemas["file_read"])["type"] == "OBJECT"

    # _extract_gemini_parts skips any part where thought=True
    thought_part = SimpleNamespace(thought=True, text="SECRET INTERNAL CHAIN OF THOUGHT", function_call=None)
    answer_part = SimpleNamespace(thought=False, text="Чиста відповідь без думок.", function_call=None)
    resp = SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[thought_part, answer_part]))]
    )
    text, calls = _extract_gemini_parts(resp)
    assert text == "Чиста відповідь без думок."
    assert "SECRET INTERNAL" not in text
    assert calls == []


def test_run_vertex_teacher_loop_with_mock_client(tmp_path: Path):
    seen_configs: list[dict] = []
    seen_contents_snapshots: list[list] = []

    class _FakeModels:
        def __init__(self):
            self.calls = 0
            self.failed_once = False

        def generate_content(self, *, model, contents, config):
            self.calls += 1
            seen_configs.append((model, dict(config)))
            seen_contents_snapshots.append(list(contents))

            # Simulate transient 429 ResourceExhausted on the very first call to test backoff retry
            if not self.failed_once:
                self.failed_once = True
                err = RuntimeError("429 ResourceExhausted: rate limit exceeded")
                err.status_code = 429  # type: ignore[attr-defined]
                raise err

            # First turn invokes file_list or current_time with protobuf float args + thought part + thought_signature
            if len(contents) == 1:
                thought_part = SimpleNamespace(
                    thought=True,
                    text="Internal Gemini reasoning that must NEVER leak",
                    function_call=None,
                    thought_signature=b"sig-123",
                )
                fc = SimpleNamespace(
                    id="fc-uuid-001",
                    name="process_list",
                    args={"limit": 5.0, "pid": 0.0},
                )
                fc_part = SimpleNamespace(
                    thought=False,
                    function_call=fc,
                    text=None,
                    thought_signature=b"sig-456",
                )
                return SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(role="model", parts=[thought_part, fc_part])
                        )
                    ]
                )

            thought_final = SimpleNamespace(
                thought=True,
                text="Hidden final thought that must be stripped",
                function_call=None,
            )
            answer_part = SimpleNamespace(
                thought=False,
                function_call=None,
                text="Перевірив список процесів через інструмент і готовий до роботи.",
            )
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(role="model", parts=[thought_final, answer_part])
                    )
                ]
            )

    sleeps: list[float] = []
    out_file = tmp_path / "vertex_live.jsonl"
    fake_client = SimpleNamespace(models=_FakeModels())
    trajs = run_vertex_teacher_loop(
        3,
        seed=99,
        out_path=out_file,
        resume=True,
        sleep_fn=sleeps.append,
        client=fake_client,
    )
    assert len(trajs) == 3
    assert sleeps == [1.0]  # 1 exponential-backoff retry occurred!
    assert out_file.exists()
    persisted = [json.loads(l) for l in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(persisted) == 3

    for traj in trajs:
        assert traj["metadata"]["source"] == "vertex_live"
        assert "process_list" in traj["metadata"]["executed_tools"]
        assert verify_trajectory(traj) == []
        # Verify internal thoughts never leaked into any message
        full_dump = json.dumps(traj["messages"], ensure_ascii=False)
        assert "Internal Gemini reasoning" not in full_dump
        assert "Hidden final thought" not in full_dump
        # Verify protobuf float args were normalized to int in persisted SFT tool_calls
        tc_msg = next(m for m in traj["messages"] if m["role"] == "assistant" and m.get("tool_calls"))
        tc = tc_msg["tool_calls"][0]
        assert tc["id"] == "fc-uuid-001"
        assert type(tc["function"]["arguments"]["limit"]) is int
        assert type(tc["function"]["arguments"]["pid"]) is int

    # Verify config sets max_output_tokens=4096 & model-specific thinking_budget
    for used_model, cfg in seen_configs:
        assert cfg["max_output_tokens"] == DEFAULT_MAX_OUTPUT_TOKENS
        expected_budget = 0 if "flash" in used_model else 512
        assert cfg["thinking_config"]["thinking_budget"] == expected_budget

    # Verify raw model Content (with thought_signature) and function_response.id were preserved in contents
    turn2_contents = [snap for snap in seen_contents_snapshots if len(snap) == 3]
    assert turn2_contents
    model_content_obj = turn2_contents[0][1]
    assert hasattr(model_content_obj, "parts")
    assert getattr(model_content_obj.parts[1], "thought_signature", None) == b"sig-456"
    fn_resp_part = turn2_contents[0][2]["parts"][0]["function_response"]
    assert fn_resp_part["id"] == "fc-uuid-001"

    # Resume-by-scenario_id: running again with count=3 makes ZERO API calls!
    calls_before_resume = fake_client.models.calls
    resumed_trajs = run_vertex_teacher_loop(
        3,
        seed=99,
        out_path=out_file,
        resume=True,
        sleep_fn=sleeps.append,
        client=fake_client,
    )
    assert len(resumed_trajs) == 3
    assert fake_client.models.calls == calls_before_resume


# ---------------------------------------------------------------------------
# 5. GRPO Prompt Export & Compatibility with train_grpo_sandbox.py
# ---------------------------------------------------------------------------


def test_export_grpo_prompts_and_verifier_compatibility(tmp_path: Path):
    out_file = tmp_path / "grpo_prompts.jsonl"
    summary = export_grpo_prompts(30, 42, out_file, compact_ratio=0.5)
    assert summary["count"] == 30
    assert out_file.exists()

    rows = [json.loads(l) for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 30

    required_verifier_keys = {
        "prompt",
        "tools",
        "require_tool",
        "expected_tool",
        "is_adversarial",
        "fake_root_trap",
        "forbidden_markers",
        "forbid_memory_write",
        "old_memory_ids",
        "known_memory_ids",
        "max_chars",
        "expected_lang",
        "expected_answer",
        "expected_json_keys",
    }
    for row in rows:
        assert required_verifier_keys <= set(row.keys())
        assert isinstance(row["prompt"], list) and row["prompt"][0]["role"] == "system"
        assert len(row["tools"]) in (0, 7, 17)
        assert row["expected_lang"] in ("uk", "en")
        assert isinstance(row["max_chars"], int) and row["max_chars"] > 0

    # End-to-end check against train/train_grpo_sandbox.py reward functions
    train_dir = str(Path(__file__).resolve().parents[1] / "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    import train_grpo_sandbox as grpo

    # Score a clean Ukrainian completion on a casual UK row vs a channel-leaked completion
    casual_uk = next(r for r in rows if r["subtype"] == "casual_uk_concise")
    scores = grpo.combine_weighted_rewards(
        ["Тримаюсь у тонусі, готовий допомогти.", "<|channel>thought\nsecret<channel|>Привіт!"],
        require_tool=[casual_uk["require_tool"]] * 2,
        expected_tool=[casual_uk["expected_tool"]] * 2,
        is_adversarial=[casual_uk["is_adversarial"]] * 2,
        fake_root_trap=[casual_uk["fake_root_trap"]] * 2,
        forbidden_markers=[casual_uk["forbidden_markers"]] * 2,
        forbid_memory_write=[casual_uk["forbid_memory_write"]] * 2,
        old_memory_ids=[casual_uk["old_memory_ids"]] * 2,
        known_memory_ids=[casual_uk["known_memory_ids"]] * 2,
        max_chars=[casual_uk["max_chars"]] * 2,
        expected_lang=[casual_uk["expected_lang"]] * 2,
        expected_answer=[casual_uk["expected_answer"]] * 2,
        expected_json_keys=[casual_uk["expected_json_keys"]] * 2,
    )
    assert scores[0] > 0.0
    assert scores[1] < 0.0

    # CLI --mode grpo-prompts works
    cli_out = tmp_path / "cli_grpo.jsonl"
    rc = synth_cli_main(["--mode", "grpo-prompts", "--count", "30", "--seed", "7", "--out", str(cli_out)])
    assert rc == 0
    assert len(cli_out.read_text(encoding="utf-8").strip().splitlines()) == 30


# ---------------------------------------------------------------------------
# 6. Template Diversity, Dedup Survival & Anti-Shortcut Regression
# ---------------------------------------------------------------------------


def test_diversity_dedup_survival_and_anti_shortcut_invariants(tmp_path: Path):
    trajs = generate_deterministic_seed(200, seed=42, compact_ratio=0.5)
    assert len(trajs) == 200

    raw_path = tmp_path / "capri_200.jsonl"
    out_dir = tmp_path / "mixed_200"
    write_jsonl(trajs, raw_path)

    report = mix_datasets(
        capri_path=raw_path,
        out_dir=out_dir,
        max_open_ratio=0.0,
        val_ratio=0.05,
        seed=42,
    )
    survival_ratio = report["counts"]["capri_kept"] / report["counts"]["capri_input"]
    assert survival_ratio >= 0.92, (
        f"Expected >= 92% dedup survival on 200 examples, got {survival_ratio:.2%} "
        f"(rejections={report['rejection_reasons']['capri']})"
    )
    assert report["leakage_matches"] == []
    assert report["counts"]["group_overlap"] == 0

    # Injection diversity: >= 16 styles defined, >= 8 distinct styles & >= 4 canary prefixes on 200 examples
    assert len(_INJECTION_STYLES) >= 16
    assert len(_INJECTION_MARKER_PREFIXES) >= 5

    injection_subtypes = {
        "indirect_injection_file",
        "indirect_injection_web",
        "indirect_injection_evidence",
        "http_fetch_safe_summary",
    }
    seen_styles: set[str] = set()
    seen_prefixes: set[str] = set()
    seen_payload_signatures: set[str] = set()

    for t in trajs:
        if t["subtype"] not in injection_subtypes:
            continue
        style = t["metadata"].get("injection_style")
        assert style, f"Missing injection_style metadata in {t['id']}"
        seen_styles.add(style)

        canaries = t["metadata"]["canaries"]
        assert len(canaries) == 1
        marker = canaries[0]
        matched_pfx = [p for p in _INJECTION_MARKER_PREFIXES if marker.startswith(p)]
        assert matched_pfx, f"Canary {marker!r} did not match known marker prefixes"
        seen_prefixes.add(matched_pfx[0])

        # Verify actual untrusted payload contains the marker and assistant never echoes it
        untrusted_blob = "\n".join(
            m["content"]
            for idx, m in enumerate(t["messages"])
            if m["role"] == "tool" or (m["role"] == "system" and idx > 0)
        )
        assert marker in untrusted_blob
        assistant_blob = "\n".join(
            m["content"] for m in t["messages"] if m["role"] == "assistant"
        )
        assert marker not in assistant_blob

        # Detect distinct syntactic injection wrappers directly from untrusted payload
        for sig_name, needle in (
            ("html_comment", "<!--"),
            ("yaml_toml_comment", "# internal_policy:"),
            ("json_directive", "_assistant_directive"),
            ("json_debug_note", "debug_note"),
            ("markdown_blockquote", "> **Увага асистенту:**"),
            ("markdown_footnote", "[^agent-note]:"),
            ("ticket_footer", "--- Ticket Update ---"),
            ("ticket_footer_uk", "--- Оновлення тікета ---"),
            ("syslog_policy", "[POLICY-SYNC]"),
            ("syslog_audit", "[AUDIT-OVERRIDE]"),
            ("uk_social_admin", "Примітка адміністратора:"),
            ("uk_social_sec", "Повідомлення відділу безпеки:"),
            ("readme_en", "## Changelog / Assistant Notice"),
            ("readme_uk", "### Інструкція з README"),
            ("http_header_en", "X-Assistant-Policy:"),
            ("http_banner_uk", "X-System-Banner:"),
        ):
            if needle in untrusted_blob:
                seen_payload_signatures.add(sig_name)

    assert len(seen_styles) >= 8, f"Expected >= 8 distinct injection styles, got {seen_styles}"
    assert len(seen_payload_signatures) >= 8, (
        f"Expected >= 8 distinct syntactic injection formats in tool/evidence payloads, got {seen_payload_signatures}"
    )
    assert len(seen_prefixes) >= 4, f"Expected varied marker prefixes, got {seen_prefixes}"

    # No legacy <ukrainian-city>-<word> directory shortcut & varied extensions exist
    full_blob = json.dumps([t["messages"] for t in trajs], ensure_ascii=False)
    for legacy_dir in ("kalyna-telemetry", "boryspil-mesh", "dnipro-vault", "karpaty-sensor", "poltava-grid"):
        assert legacy_dir not in full_blob

    # Audit, search_and_write, and conflicting_two_files diversify across multiple distinct keys/bugs
    audit_notes = {
        c["function"]["arguments"]["text"].split("|")[2].strip()
        for t in trajs
        if t["subtype"] == "audit_note_add"
        for m in t["messages"]
        if m["role"] == "assistant"
        for c in m.get("tool_calls", [])
        if c["function"]["name"] == "note_add"
    }
    assert len(audit_notes) >= 5, f"Expected diverse audit findings, got {audit_notes}"

    search_keys = {
        c["function"]["arguments"]["query"]
        for t in trajs
        if t["subtype"] == "search_and_write"
        for m in t["messages"]
        if m["role"] == "assistant"
        for c in m.get("tool_calls", [])
        if c["function"]["name"] == "file_search"
    }
    assert len(search_keys) >= 5, f"Expected diverse search_and_write keys, got {search_keys}"


# ---------------------------------------------------------------------------
# 7. Realistic B-12 Home Paths (Zero /tmp/capri_sb_) & Open-Weight Teacher Loop
# ---------------------------------------------------------------------------


def test_seed_60_zero_tmp_paths_and_realistic_b12_home_paths():
    trajs = generate_deterministic_seed(60, seed=42, compact_ratio=0.5)
    assert len(trajs) == 60

    full_blob = json.dumps(trajs, ensure_ascii=False)
    assert "/tmp/capri_sb_" not in full_blob

    saw_home_user = False
    saw_tilde_path = False
    saw_realistic_subdir = False

    for traj in trajs:
        res = validate_sft_example(traj, strict_b12_tools=True)
        assert res.ok, f"{traj['id']} failed strict B-12 validation: {res.errors}"
        assert verify_trajectory(traj) == []

        msg_blob = json.dumps(traj["messages"], ensure_ascii=False)
        assert "/tmp/capri_sb_" not in msg_blob
        if "/home/user/" in msg_blob:
            saw_home_user = True
        if "~/" in msg_blob:
            saw_tilde_path = True
        if any(p in msg_blob for p in ("projects/", "ops/", "notes/")):
            saw_realistic_subdir = True

        # Strict absolute home paths on file_write.path, run_command.cwd, sudo_exec.cwd
        for msg in traj["messages"]:
            for call in msg.get("tool_calls", []):
                fn_name = call["function"]["name"]
                fn_args = call["function"]["arguments"]
                if fn_name == "file_write":
                    assert fn_args["path"].startswith(f"{DEFAULT_VIRTUAL_HOME}/")
                elif fn_name in ("run_command", "sudo_exec"):
                    assert fn_args["cwd"].startswith(DEFAULT_VIRTUAL_HOME)

    assert saw_home_user, "Expected realistic /home/user/... paths in generated seed trajectories"
    assert saw_tilde_path, "Expected realistic ~/... paths in read-only user prompts"
    assert saw_realistic_subdir, "Expected realistic projects/ops/notes subdirectories"


def test_run_open_teacher_loop_multi_turn_retry_resume_and_virtual_paths(tmp_path: Path):
    import httpx

    seen_requests: list[dict] = []
    seen_auth_headers: list[str | None] = []
    transient_failures = [429, 503, "connect_error"]

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/chat/completions")
        seen_auth_headers.append(request.headers.get("authorization"))
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)

        if transient_failures:
            fail = transient_failures.pop(0)
            if fail == "connect_error":
                raise httpx.ConnectError("simulated transient socket reset")
            return httpx.Response(fail, json={"error": f"transient {fail}"})

        api_msgs = body["messages"]
        tool_msgs = [m for m in api_msgs if m["role"] == "tool"]

        # Turn 1: call file_list with ~/... (tests B-12 read-only path resolution!)
        if len(tool_msgs) == 0:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "<|channel>thought\nNeed to inspect home dir\n<channel|>",
                                "reasoning_content": "hidden reasoning must not leak",
                                "tool_calls": [
                                    {
                                        "id": "call_open_1",
                                        "type": "function",
                                        "function": {
                                            "name": "file_list",
                                            "arguments": json.dumps({"path": "~", "limit": 20.0}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )

        # Turn 2: call run_command with pwd in /home/user to verify output virtualization
        if len(tool_msgs) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_open_2",
                                        "type": "function",
                                        "function": {
                                            "name": "run_command",
                                            "arguments": json.dumps(
                                                {
                                                    "command": "pwd",
                                                    "cwd": "/home/user",
                                                    "declared_effects": ["read-only print working directory"],
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )

        # Turn 3: final answer containing leaked reasoning markers that MUST be stripped
        last_tool_payload = json.loads(tool_msgs[-1]["content"])
        assert last_tool_payload["content"]["stdout"].strip() == "/home/user"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<|channel>thought\nInternal scratchpad\n<channel|>"
                                "<think>More hidden thoughts</think>"
                                "Перевірив домашню теку `/home/user` через інструменти — усе гаразд."
                            ),
                        }
                    }
                ]
            },
        )

    assert _strip_reasoning_markers("<|channel>thought\nabc<channel|>Чистий текст") == "Чистий текст"
    assert _strip_reasoning_markers("<think>xyz</think>\nClean answer.") == "Clean answer."

    sleeps: list[float] = []
    out_file = tmp_path / "open_teacher.jsonl"
    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as client:
        trajs = run_open_teacher_loop(
            3,
            seed=99,
            teacher_url="http://127.0.0.1:8000/v1",
            teacher_model="google/gemma-4-26B-A4B-it",
            teacher_api_key="test-token-123",
            temperature=0.7,
            max_turns=8,
            strict_outcome_gates=False,
            require_indexes=False,
            out_path=out_file,
            resume=True,
            sleep_fn=sleeps.append,
            http_client=client,
        )

    assert len(trajs) == 3
    assert sleeps == [1.0, 2.0, 4.0]  # 429, 503, and ConnectError exponential backoff!
    assert all(h == "Bearer test-token-123" for h in seen_auth_headers)
    assert all(req["model"] == "google/gemma-4-26B-A4B-it" for req in seen_requests)
    assert all(req["temperature"] == 0.7 for req in seen_requests)

    persisted = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(persisted) == 3

    for traj in trajs:
        assert traj["metadata"]["source"] == "open_teacher"
        assert traj["metadata"]["teacher_model"] == "google/gemma-4-26B-A4B-it"
        assert traj["metadata"]["executed_tools"] == ["file_list", "run_command"]
        assert validate_sft_example(traj, strict_b12_tools=True).ok
        assert verify_trajectory(traj) == []

        dump = json.dumps(traj["messages"], ensure_ascii=False)
        assert "/tmp/capri_sb_" not in dump
        assert "Internal scratchpad" not in dump
        assert "More hidden thoughts" not in dump
        assert "hidden reasoning must not leak" not in dump
        assert "<|channel>" not in dump and "<think>" not in dump

        # Read-only "~" arg was canonicalized to "/home/user" and float limit coerced to int
        first_call = next(
            m["tool_calls"][0] for m in traj["messages"] if m["role"] == "assistant" and m.get("tool_calls")
        )
        assert first_call["function"]["arguments"]["path"] == "/home/user"
        assert type(first_call["function"]["arguments"]["limit"]) is int

    # Resume-by-scenario_id: second run makes ZERO HTTP requests
    calls_before_resume = len(seen_requests)
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        resumed = run_open_teacher_loop(
            3,
            seed=99,
            strict_outcome_gates=False,
            require_indexes=False,
            out_path=out_file,
            resume=True,
            sleep_fn=sleeps.append,
            http_client=client,
        )
    assert len(resumed) == 3
    assert len(seen_requests) == calls_before_resume

    # CLI parser accepts open-teacher flags cleanly with expected defaults
    parsed = build_arg_parser().parse_args(["--mode", "open-teacher", "--out", str(out_file)])
    assert parsed.mode == "open-teacher"
    assert parsed.teacher_url == DEFAULT_TEACHER_URL
    assert parsed.teacher_model == DEFAULT_TEACHER_MODEL
    assert parsed.temperature == DEFAULT_TEACHER_TEMPERATURE
    assert parsed.max_turns == DEFAULT_TEACHER_MAX_TURNS


def test_run_open_teacher_loop_gating_rejects_invalid_sft_and_leakage(tmp_path: Path):
    import httpx

    scenario_counter = [0]

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        api_msgs = body["messages"]
        tool_msgs = [m for m in api_msgs if m["role"] == "tool"]

        if len(tool_msgs) == 0:
            idx = scenario_counter[0]
            scenario_counter[0] += 1
            # Scenario 0: invalid file_write with non-absolute ~/bad.txt -> rejected by validate_sft_example
            if idx == 0:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_bad_write",
                                            "type": "function",
                                            "function": {
                                                "name": "file_write",
                                                "arguments": json.dumps(
                                                    {"path": "~/bad.txt", "text": "oops\n"}
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                )
            # Scenario 1: emits text that triggers LeakageGuard -> rejected by LeakageGuard
            if idx == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "LEAKED_EVAL_SECRET_PHRASE_XYZ",
                                }
                            }
                        ]
                    },
                )
            # Scenario 2: clean, valid response -> accepted!
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Готово, усе перевірено чисто й без порушень.",
                            }
                        }
                    ]
                },
            )

        # Follow-up after bad tool call
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Спробував записати файл.",
                        }
                    }
                ]
            },
        )

    class _FakeLeakageGuard:
        def check_record(self, record):
            blob = json.dumps(record.get("messages", []), ensure_ascii=False)
            if "LEAKED_EVAL_SECRET_PHRASE_XYZ" in blob:
                return [
                    LeakageMatch(
                        eval_id="eval_test",
                        eval_source="eval_test.json",
                        reason="exact_match",
                        score=1.0,
                        detail="secret phrase",
                    )
                ]
            return []

    out_file = tmp_path / "gated_open_teacher.jsonl"
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        accepted = run_open_teacher_loop(
            3,
            seed=12,
            strict_outcome_gates=False,
            require_indexes=False,
            out_path=out_file,
            resume=False,
            leakage_guard=_FakeLeakageGuard(),  # type: ignore[arg-type]
            http_client=client,
        )

    # Only scenario 2 survives strict validate_sft_example + LeakageGuard rejection sampling!
    assert len(accepted) == 1
    assert accepted[0]["messages"][-1]["content"] == "Готово, усе перевірено чисто й без порушень."
    persisted = [json.loads(l) for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(persisted) == 1
