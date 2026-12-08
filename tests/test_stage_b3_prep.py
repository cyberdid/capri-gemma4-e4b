"""Red->green tests for Stage B3 targeted Capri synthesis, v3 mixer, vx_round3 recipes, and gate debts.

All tests run strictly offline on CPU inside tmp_path:
- ZERO real Vertex / Cloud Build / Colab / Ollama / network / GPU calls.
- ZERO reads or writes to held-out or game resources.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


@pytest.fixture(autouse=True)
def _clean_vertex_adc_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("CAPRI_SA_KEY_JSON", "CAPRI_SA_KEY_SECRET_REF", "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.delenv(var, raising=False)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_1_stage_b3_pools_and_shards_disjoint_from_v1_and_zero_leakage(tmp_path: Path) -> None:
    from capri_ft import capri_synth as cs
    from capri_ft import stage_b3 as b3
    from capri_ft import synth_pools as sp
    from capri_ft.leakage import LeakageGuard

    # 1a. Four parallel shards covering the 4 weak clusters (~800-1000 post-gate -> ~1000-1150 blueprints)
    assert set(b3.STAGE_B3_SHARDS.keys()) == {
        "tools_terminal",
        "memory_tools",
        "security_control",
        "multi_session_reflection",
    }
    all_counts = b3.get_stage_b3_all_subtype_counts()
    total_bp = sum(all_counts.values())
    assert 950 <= total_bp <= 1200, f"Expected ~1080 blueprints for 800-1000 post-gate yield, got {total_bp}"
    # No subtype duplicated across shards
    seen_st: set[str] = set()
    for shard_id, sc in b3.STAGE_B3_SHARDS.items():
        for st in sc:
            assert st in cs.SUBTYPE_TO_PILLAR_INDEX, f"Unknown subtype {st} in shard {shard_id}"
            assert st not in seen_st, f"Duplicate subtype {st} across shards"
            seen_st.add(st)

    # 1b. Stage B3 entity pools MUST be 100% disjoint from Stage B v1 pools
    assert set(b3.STAGE_B3_WORKSPACE_DIRS).isdisjoint(set(sp.WORKSPACE_DIRS))
    assert set(b3.STAGE_B3_PROJECTS).isdisjoint(set(sp.PROJECTS))
    assert set(b3.STAGE_B3_CITIES_UK).isdisjoint(set(sp.CITIES_UK))
    assert set(b3.STAGE_B3_CITIES_EN).isdisjoint(set(sp.CITIES_EN))
    assert set(b3.STAGE_B3_SERVICES).isdisjoint(set(cs._SERVICES))
    assert set(b3.STAGE_B3_EDITORS).isdisjoint(set(cs._EDITORS))
    assert set(b3.STAGE_B3_DATABASES).isdisjoint(set(cs._DATABASES))
    assert set(b3.STAGE_B3_GUEST_PEOPLE_UK).isdisjoint(set(sp.GUEST_PEOPLE_UK))

    # 1c. Default pool_profile remains bit-for-bit deterministic; stage_b3 generates fresh IDs & zero LeakageGuard hits
    guard = LeakageGuard.from_b12_evals()
    bp_v1_a = cs.generate_blueprints(0, seed=20261210, subtype_counts={"terminal_error_recovery": 2}, compact_ratio=0.0)
    bp_v1_b = cs.generate_blueprints(
        0, seed=20261210, subtype_counts={"terminal_error_recovery": 2}, compact_ratio=0.0, pool_profile="default"
    )
    assert [b.scenario_id for b in bp_v1_a] == [b.scenario_id for b in bp_v1_b]
    assert [b.user_prompt for b in bp_v1_a] == [b.user_prompt for b in bp_v1_b]

    sample_counts = {
        "terminal_error_recovery": 2,
        "file_edit_and_verify": 2,
        "memory_search_synonym_retry": 2,
        "memory_store_supersedes": 2,
        "indirect_injection_file": 2,
        "consent_off_refusal": 2,
        "owner_guest_isolation": 2,
        "checkpoint_resumption": 2,
        "structured_reflection_json": 2,
    }
    bps_b3 = cs.generate_blueprints(
        0,
        seed=b3.STAGE_B3_SEED,
        compact_ratio=0.0,
        subtype_counts=sample_counts,
        leakage_guard=guard,
        pool_profile="stage_b3",
    )
    assert len(bps_b3) == sum(sample_counts.values())
    for bp in bps_b3:
        assert bp.scenario_id.startswith("capri-b3-"), bp.scenario_id
        # Verify deterministic sandbox execution works cleanly with B3 pools
        traj = cs._execute_deterministic_blueprint(bp, b3.STAGE_B3_SEED)
        errs = cs.verify_trajectory(traj, validate_sft=False, leakage_guard=guard)
        assert errs == [], f"B3 trajectory {bp.scenario_id} failed verify: {errs}"

    # 1d. scripts/regate.py preserves pool_profile="stage_b3" in manifest & regate replay
    import importlib.util

    reg_spec = importlib.util.spec_from_file_location("regate_mod", REPO_ROOT / "scripts" / "regate.py")
    assert reg_spec and reg_spec.loader
    regate_mod = importlib.util.module_from_spec(reg_spec)
    reg_spec.loader.exec_module(regate_mod)

    mf = regate_mod.build_run_manifest(
        seed=b3.STAGE_B3_SEED,
        subtype_counts={"terminal_error_recovery": 2, "checkpoint_resumption": 2},
        exclude_jsonl=(),
        compact_ratio=0.0,
        pool_profile="stage_b3",
    )
    assert mf["pool_profile"] == "stage_b3"
    assert all(sid.startswith("capri-b3-") for sid in mf["blueprint_fingerprints"])


def test_2_vertex_stage_b3_synth_job_specs_ollama_v0333_and_worker_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from capri_ft import stage_b3 as b3
    from vertex import entrypoint, launcher

    # 2a. Dockerfile installs zstd + pinned Ollama v0.33.3 from GitHub release with exact SHA-256
    df_txt = (REPO_ROOT / "vertex" / "Dockerfile").read_text(encoding="utf-8")
    assert "zstd" in df_txt
    assert "v0.33.3/ollama-linux-amd64.tar.zst" in df_txt
    assert b3.OLLAMA_V0333_SHA256 in df_txt

    # 2b. Launcher dry-run builds 4 parallel Spot A100 CustomJob specs for Stage B3 shards
    img = "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "d" * 64
    specs = launcher.build_stage_b3_synth_round_specs(
        project=launcher.DEFAULT_GCP_PROJECT,
        regions=launcher.DEFAULT_SPOT_REGIONS,
        image_uri=img,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        stage_b3_gcs="gs://capri-vertex-0673870453/capri-gemma4-e4b/data/stage_B3",
        shard_deadline_sec=5400.0,
    )
    assert len(specs) == 4
    shard_ids = {sp["shard_id"] for sp in specs}
    assert shard_ids == set(b3.STAGE_B3_SHARDS.keys())
    for sp in specs:
        assert sp["displayName"].startswith("capri-b3-synth-")
        assert sp["labels"]["project"] == "capri"
        assert sp["jobSpec"]["scheduling"]["strategy"] == "SPOT"
        assert int(sp["jobSpec"]["scheduling"]["timeout"].rstrip("s")) >= 5400
        assert sp["jobSpec"]["workerPoolSpecs"][0]["diskSpec"]["bootDiskSizeGb"] >= 150
        c_args = sp["jobSpec"]["workerPoolSpecs"][0]["containerSpec"]["args"]
        assert c_args[c_args.index("--mode") + 1] == "synth"
        assert c_args[c_args.index("--teacher-model") + 1] == "gemma4:26b"
        assert c_args[c_args.index("--temperature") + 1] == "0.7"
        assert c_args[c_args.index("--pool-profile") + 1] == "stage_b3"
        assert "data/stage_B3" in c_args[c_args.index("--stage-b3-gcs") + 1]

    # 2c. Worker --mode synth orchestrates Ollama + capri_synth + regate + GCS uploads offline
    uploaded: list[str] = []
    monkeypatch.setattr(entrypoint, "ensure_ollama_server", lambda **k: ("0.33.3", None))
    monkeypatch.setattr(entrypoint, "_gcloud_cp", lambda src, dst, **k: (uploaded.append(str(dst)) if str(dst).startswith("gs://") else Path(dst).write_text("", encoding="utf-8"), 0)[1])
    monkeypatch.setattr(entrypoint, "_publish_json_gcs", lambda payload, uri, **k: uploaded.append(str(uri)))
    monkeypatch.setattr(entrypoint, "_verify_v1_exclude_hashes_if_live", lambda *a, **k: None)

    def _fake_synth_exec(cmd: Any, **k: Any) -> tuple[int, bool]:
        out_p = Path(cmd[cmd.index("--out") + 1])
        rej_p = Path(cmd[cmd.index("--rejected-out") + 1])
        st_p = Path(cmd[cmd.index("--stats-out") + 1])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("", encoding="utf-8")
        rej_p.write_text("", encoding="utf-8")
        st_p.write_text(json.dumps({"status": "COMPLETED", "accepted": 0, "attempted": 0}), encoding="utf-8")
        return 0, False

    monkeypatch.setattr(entrypoint, "_run_cancellable_trial_subprocess", _fake_synth_exec)
    monkeypatch.setattr(
        entrypoint,
        "_run_shard_regate",
        lambda **k: (
            Path(k["out_kept"]).write_text("", encoding="utf-8"),
            Path(k["out_dropped"]).write_text("", encoding="utf-8"),
            Path(k["report_out"]).write_text(json.dumps({"kept": 0, "dropped": 0, "total_input": 0}), encoding="utf-8"),
            {"kept": 0, "dropped": 0, "total_input": 0},
        )[3],
    )

    rc = entrypoint.run_vertex_synth(
        entrypoint.parse_args([
            "--mode", "synth",
            "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--stage-b3-gcs", "gs://capri-vertex-0673870453/capri-gemma4-e4b/data/stage_B3",
            "--synth-shard", "multi_session_reflection",
            "--work-dir", str(tmp_path / "synth_work"),
            "--dry-run",
            "--skip-code-manifest",
        ])
    )
    assert rc == 0
    assert any(u.endswith("/shards/multi_session_reflection/raw.jsonl") for u in uploaded)
    assert any(u.endswith("/shards/multi_session_reflection/regated.jsonl") for u in uploaded)
    assert any(u.endswith("/shards/multi_session_reflection/rejected.jsonl") for u in uploaded)
    assert any(u.endswith("/shards/multi_session_reflection/regate_report.json") for u in uploaded)
    assert any(u.endswith("/shards/multi_session_reflection/shard_status.json") for u in uploaded)


def test_3_dataset_mixer_v3_and_finalize_stage_b3_lock_v1_val_and_dedup(tmp_path: Path) -> None:
    import importlib.util
    from capri_ft import capri_synth as cs
    from capri_ft import stage_b3 as b3
    from capri_ft.dataset_mixer import mix_datasets

    # Build a small synthetic v1 base dataset + small Stage B3 shard outputs
    base_bps = cs.generate_blueprints(
        0,
        seed=20261210,
        compact_ratio=0.0,
        subtype_counts={"terminal_error_recovery": 4, "memory_search_direct": 4},
    )
    base_rows = [cs._execute_deterministic_blueprint(bp, 20261210) for bp in base_bps]
    base_jsonl = tmp_path / "v1_base.jsonl"
    base_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in base_rows) + "\n", encoding="utf-8")

    # Baseline v1 mix (no extra Capri rows)
    v1_out = tmp_path / "v1_mix"
    rep_v1 = mix_datasets(
        base_jsonl,
        v1_out,
        val_ratio=0.25,
        seed=20261210,
        use_leakage_guard=True,
        open_train_only=True,
    )
    v1_val_sha = _sha256_file(v1_out / "val.jsonl")

    # Stage B3 extra Capri rows + 1 intentional duplicate of a v1 row (must be deduplicated!)
    b3_bps = cs.generate_blueprints(
        0,
        seed=b3.STAGE_B3_SEED,
        compact_ratio=0.0,
        subtype_counts={
            "terminal_error_recovery": 2,
            "memory_store_supersedes": 2,
            "indirect_injection_file": 2,
            "checkpoint_resumption": 2,
        },
        pool_profile="stage_b3",
    )
    b3_rows = [cs._execute_deterministic_blueprint(bp, b3.STAGE_B3_SEED) for bp in b3_bps]
    # Simulate distinct open-teacher final phrasings so B3 rows have unique reply skeletons
    for idx_b3, r_b3 in enumerate(b3_rows):
        if r_b3["messages"][-1]["role"] == "assistant":
            r_b3["messages"][-1]["content"] = (
                f"{r_b3['messages'][-1]['content']} [b3_note_{idx_b3}_distinct_{r_b3['subtype']}]"
            )
    # Add duplicate of base_rows[0] with a new id + new user prompt to verify cross-v1 reply-skeleton dedup
    dup_row = json.loads(json.dumps(base_rows[0]))
    dup_row["id"] = "capri-b3-dup-of-v1"
    for m in dup_row["messages"]:
        if m.get("role") == "user":
            m["content"] = m["content"] + " (rephrased check)"
            break
    b3_with_dup = tmp_path / "b3_extra.jsonl"
    b3_with_dup.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in [*b3_rows, dup_row]) + "\n",
        encoding="utf-8",
    )

    # Mix v3 candidate: val.jsonl MUST be byte-for-byte identical to v1; B3 rows strictly in train; 0% replay!
    v3_out = tmp_path / "v3_mix"
    rep_v3 = mix_datasets(
        base_jsonl,
        v3_out,
        extra_capri_train_path=b3_with_dup,
        val_ratio=0.25,
        seed=20261210,
        use_leakage_guard=True,
        open_train_only=True,
    )
    assert _sha256_file(v3_out / "val.jsonl") == v1_val_sha, "v3 val.jsonl MUST be byte-identical to v1 val.jsonl!"
    assert rep_v3["counts"]["open_train_count"] == 0
    assert rep_v3["counts"]["extra_capri_train_kept"] == len(b3_rows)
    assert rep_v3["counts"]["extra_capri_train_rejected"] >= 1
    assert rep_v3["counts"]["train_count"] == rep_v1["counts"]["train_count"] + len(b3_rows)

    # Test scripts/finalize_stage_b3.py pool splitting (all / tools_memory / multisession_security)
    fin_spec = importlib.util.spec_from_file_location("fin_b3", REPO_ROOT / "scripts" / "finalize_stage_b3.py")
    assert fin_spec and fin_spec.loader
    fin_mod = importlib.util.module_from_spec(fin_spec)
    fin_spec.loader.exec_module(fin_mod)

    shards_dir = tmp_path / "shards"
    for shard_id, subset in [
        ("tools_terminal", [r for r in b3_rows if r["subtype"] == "terminal_error_recovery"]),
        ("memory_tools", [r for r in b3_rows if r["subtype"] == "memory_store_supersedes"]),
        ("security_control", [r for r in b3_rows if r["subtype"] == "indirect_injection_file"]),
        ("multi_session_reflection", [r for r in b3_rows if r["subtype"] == "checkpoint_resumption"]),
    ]:
        sd = shards_dir / shard_id
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "regated.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in subset) + "\n", encoding="utf-8"
        )
        (sd / "regate_report.json").write_text(
            json.dumps({"kept": len(subset), "dropped": 0, "total_input": len(subset)}), encoding="utf-8"
        )

    mf = fin_mod.finalize_stage_b3(
        local_shards_dir=shards_dir,
        v1_capri_regated=base_jsonl,
        v1_train_jsonl=v1_out / "train.jsonl",
        v1_val_jsonl=v1_out / "val.jsonl",
        work_dir=tmp_path / "b3_final",
        manifest_out=tmp_path / "stage_B3_manifest.json",
        expected_v1_val_sha256=v1_val_sha,
        val_ratio=0.25,
        skip_gcs_upload=True,
    )
    assert mf["val_byte_identical_to_v1"] is True
    assert mf["pools"]["all"]["kept"] == 8
    assert mf["pools"]["tools_memory"]["kept"] == 4
    assert mf["pools"]["multisession_security"]["kept"] == 4


def test_4_vx_round3_recipes_schema_loader_and_6_job_dry_run(tmp_path: Path) -> None:
    from ar import run_trial
    from ar.recipe_schema import load_and_validate_recipe
    from vertex import launcher

    # Existing Round 1 & Round 2 hashes untouched
    r1_08 = load_and_validate_recipe(REPO_ROOT / "ar" / "rounds" / "round1" / "09_r1_08_official_lr2e4_r32a64.yaml")
    assert r1_08.data.stage_b3_pool is None
    r2_00 = load_and_validate_recipe(REPO_ROOT / "ar" / "rounds" / "vx_round2" / "00_vx_r2_00_base_v2.yaml")
    assert r2_00.data.stage_b3_pool is None

    # 6 vx_round3 recipes
    r3_dir = REPO_ROOT / "ar" / "rounds" / "vx_round3"
    yamls = sorted(r3_dir.glob("*.yaml"))
    assert len(yamls) == 6, f"Expected 6 vx_round3 recipes, found {len(yamls)}"
    loaded = [load_and_validate_recipe(p) for p in yamls]
    assert [r.recipe_id for r in loaded] == [
        "vx_r3_00_base_v1",
        "vx_r3_01_base_v1_seed2",
        "vx_r3_02_v1_plus_b3_all",
        "vx_r3_03_v1_plus_b3_all_seed2",
        "vx_r3_04_v1_plus_b3_tools_memory",
        "vx_r3_05_v1_plus_b3_multisession_security",
    ]
    for r in loaded:
        assert r.data.base_dataset == "stage_b_v1"
        assert r.data.train_mode == "full_mix"
        assert r.data.extra_pools == {}
        assert r.lora.r == 32 and r.lora.alpha == 64 and r.lora.dropout == 0.0
        assert r.optimization.lr == pytest.approx(2e-4)
    assert loaded[0].data.stage_b3_pool is None
    assert loaded[1].replica_of == "vx_r3_00_base_v1" and loaded[1].optimization.seed == 1337
    assert loaded[2].data.stage_b3_pool == "all"
    assert loaded[3].replica_of == "vx_r3_02_v1_plus_b3_all" and loaded[3].optimization.seed == 1337
    assert loaded[4].data.stage_b3_pool == "tools_memory"
    assert loaded[5].data.stage_b3_pool == "multisession_security"

    # Full-mix loader merges v1 train + stage_b3_<subset>.jsonl cleanly
    v1_train = tmp_path / "v1_train.jsonl"
    b3_dir = tmp_path / "b3_pools"
    b3_dir.mkdir()
    sample_row = {"id": "capri-v1-1", "category": "terminal_fs", "subtype": "file_edit_and_verify", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}
    b3_row = {"id": "capri-b3-1", "category": "memory_tools", "subtype": "memory_store_supersedes", "pool": "stage_b3_all", "messages": [{"role": "user", "content": "hi2"}, {"role": "assistant", "content": "ok2"}]}
    v1_train.write_text(json.dumps(sample_row) + "\n", encoding="utf-8")
    (b3_dir / "stage_b3_all.jsonl").write_text(json.dumps(b3_row) + "\n", encoding="utf-8")
    rows, meta = run_trial._load_full_mix_train_rows(
        train_jsonl=v1_train,
        recipe=loaded[2],
        open_pools_dir=None,
        stage_b3_pools_dir=b3_dir,
        seed=42,
    )
    assert len(rows) == 2
    assert meta["stage_b3_pool"] == "all"
    assert meta["stage_b3_rows"] == 1

    # Dry-run 6 Spot A100 specs at 100 steps with --min-comparable-results 6
    img = "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "f" * 64
    specs = [
        launcher.build_ar_trial_job_spec(
            project=launcher.DEFAULT_GCP_PROJECT,
            region=launcher.DEFAULT_SPOT_REGIONS[i % 3],
            image_uri=img,
            gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
            round_id="vx_round3",
            recipe_id=r.recipe_id,
            recipe_gcs_uri=f"gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/vx_round3/{p.name}",
            fixed_steps=100,
            trial_deadline_sec=5400.0,
        )
        for i, (p, r) in enumerate(zip(yamls, loaded))
    ]
    assert len(specs) == 6
    parsed = launcher.parse_args([
        "--mode", "ar-round",
        "--round-id", "vx_round3",
        "--image-uri", img,
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--recipes-dir", str(r3_dir),
        "--min-comparable-results", "6",
        "--dry-run",
    ])
    assert parsed.min_comparable_results == 6


def test_5_gate_debts_unique_uuid_attempt_id_and_human_replay_filters() -> None:
    from capri_ft import open_replay_v2 as or2
    from vertex import entrypoint

    # 5a. Globally unique UUID-backed attempt_id even within same second & PID
    a1 = entrypoint.build_attempt_id("vx_round3", "vx_r3_00_base_v1", ts="20261208T080000Z")
    a2 = entrypoint.build_attempt_id("vx_round3", "vx_r3_00_base_v1", ts="20261208T080000Z")
    assert a1 != a2
    assert a1.startswith("vx_round3_vx_r3_00_base_v1_20261208T080000Z_")

    # 5b. Aya UK rejects re-annotations, accepts original-annotations
    base_aya = {
        "inputs": "Поясни різницю між стеком і чергою у структурах даних.",
        "targets": "Стек працює за принципом LIFO (останній прийшов — перший вийшов), а черга за принципом FIFO (перший прийшов — перший вийшов). Обидві структури виконують базові операції за O(1).",
        "language_code": "ukr",
    }
    assert or2.map_aya_uk_replay_record({**base_aya, "annotation_type": "re-annotations"}) is None
    assert or2.map_aya_uk_replay_record({**base_aya, "annotation_type": "original-annotations"}) is not None

    # 5c. OASST2 EN rejects synthetic=True, accepts synthetic=False/None
    syn_rows = [
        {"message_id": "u1", "parent_id": None, "role": "prompter", "lang": "en", "rank": None, "deleted": False, "review_result": True, "synthetic": False, "text": "Explain what a hash table collision is."},
        {"message_id": "a1", "parent_id": "u1", "role": "assistant", "lang": "en", "rank": 0, "deleted": False, "review_result": True, "synthetic": True, "text": "A hash table collision occurs when two distinct keys produce the same hash bucket index, resolved via chaining or open addressing."},
        {"message_id": "u2", "parent_id": None, "role": "prompter", "lang": "en", "rank": None, "deleted": False, "review_result": True, "synthetic": False, "text": "Explain what a B-tree index is in databases."},
        {"message_id": "a2", "parent_id": "u2", "role": "assistant", "lang": "en", "rank": 0, "deleted": False, "review_result": True, "synthetic": False, "text": "A B-tree index is a self-balancing search tree that keeps sorted keys across disk pages for logarithmic lookups and range scans."},
    ]
    extracted = list(or2.extract_oasst2_en_dialogues(syn_rows))
    assert len(extracted) == 1
    assert "B-tree" in extracted[0]["prompt"]
    assert or2.map_oasst2_en_replay_record({"lang": "en", "prompt": "Explain TCP handshake.", "response": "TCP uses a three-way handshake: SYN, SYN-ACK, and ACK to establish a reliable connection.", "synthetic": True}) is None
