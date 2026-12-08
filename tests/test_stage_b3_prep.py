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
    summary_shards_3: dict[str, Any] = {}
    for shard_id, subset in [
        ("tools_terminal", [r for r in b3_rows if r["subtype"] == "terminal_error_recovery"]),
        ("memory_tools", [r for r in b3_rows if r["subtype"] == "memory_store_supersedes"]),
        ("security_control", [r for r in b3_rows if r["subtype"] == "indirect_injection_file"]),
        ("multi_session_reflection", [r for r in b3_rows if r["subtype"] == "checkpoint_resumption"]),
    ]:
        att_id = f"att_{shard_id}"
        sd = shards_dir / shard_id / "attempts" / att_id
        sd.mkdir(parents=True, exist_ok=True)
        rp = sd / "regated.jsonl"
        rp.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in subset) + "\n", encoding="utf-8"
        )
        reg_sha = _sha256_file(rp)
        (sd / "regate_report.json").write_text(
            json.dumps({"kept": len(subset), "dropped": 0, "total_input": len(subset)}), encoding="utf-8"
        )
        sh_st_3 = {
            "status": "OK",
            "shard_id": shard_id,
            "run_id": "run_test_3",
            "request_id": f"req_{shard_id}",
            "attempt_id": att_id,
            "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
            "regated_sha256": reg_sha,
            "regate_kept": len(subset),
        }
        (sd / "shard_status.json").write_text(json.dumps(sh_st_3), encoding="utf-8")
        summary_shards_3[shard_id] = sh_st_3
    (shards_dir / "run_summary.json").write_text(
        json.dumps({
            "status": "DONE",
            "run_id": "run_test_3",
            "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
            "shards": summary_shards_3,
        }),
        encoding="utf-8",
    )

    v1_mf_3 = tmp_path / "v1_mf_3.json"
    v1_mf_3.write_text(
        json.dumps({
            "files": {
                "stage_B_regated.jsonl": {"sha256": _sha256_file(base_jsonl)},
                "train.jsonl": {"sha256": _sha256_file(v1_out / "train.jsonl")},
                "val.jsonl": {"sha256": _sha256_file(v1_out / "val.jsonl")},
            }
        }),
        encoding="utf-8",
    )

    mf = fin_mod.finalize_stage_b3(
        local_shards_dir=shards_dir,
        v1_manifest_path=v1_mf_3,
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
            recipe_gcs_uri=f"gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/{p.name}",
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


# ---------------------------------------------------------------------------
# Codex Gate B3 Fix Tests (Findings 1-7)
# ---------------------------------------------------------------------------


def test_6_finding1_synth_provisions_and_verifies_b12_evals_smoke_and_tokenizer_before_ollama(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ar.build_code_manifest import PINNED_TOKENIZER_SHA256
    from capri_ft import stage_b3 as b3
    from capri_ft.validate import validate_sft_example
    from vertex import entrypoint

    # 1a. Pinned asset manifest covers B-12 evals 36d557d, smoke exclusions, and E4B tokenizer 4ecc2ba
    assert b3.B12_EVALS_COMMIT.startswith("36d557d")
    assert len(b3.B12_EVALS_ARCHIVE_SHA256) == 64
    assert b3.B12_EVALS_EXPECTED_SNIPPETS == 472
    assert set(b3.STAGE_B3_SMOKE_EXCLUDE_SHA256.keys()) == {
        "open_smoke.jsonl",
        "smoke_v01_train.jsonl",
        "smoke_v01_val.jsonl",
    }
    assert all(len(v) == 64 for v in b3.STAGE_B3_SMOKE_EXCLUDE_SHA256.values())
    assert b3.STAGE_B3_TOKENIZER_SHA256 == PINNED_TOKENIZER_SHA256

    # 1b. validate_sft_example MUST fail closed when tokenizer is required & missing (NO silent skip!)
    sample_rec = {
        "id": "tok-req-test",
        "category": "persona_bilingual",
        "tools": [],
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ],
    }
    monkeypatch.setenv("CAPRI_REQUIRE_TOKENIZER", "1")
    monkeypatch.setenv("CAPRI_TOKENIZER_DIR", str(tmp_path / "missing_tok"))
    vr = validate_sft_example(sample_rec, tokenizer_dir=tmp_path / "missing_tok", require_tokenizer=True)
    assert vr.ok is False and any("tokenizer" in e.lower() for e in vr.errors)
    monkeypatch.delenv("CAPRI_REQUIRE_TOKENIZER", raising=False)
    monkeypatch.delenv("CAPRI_TOKENIZER_DIR", raising=False)

    # 1c. run_vertex_synth MUST verify assets BEFORE starting Ollama; failure aborts before Ollama!
    call_order: list[str] = []

    def _fail_assets(**k: Any) -> Any:
        call_order.append("provision_assets")
        raise RuntimeError("missing_b12_evals_index")

    def _never_ollama(**k: Any) -> Any:
        call_order.append("ollama")
        raise AssertionError("Ollama must NOT start when asset verification fails!")

    monkeypatch.setattr(entrypoint, "provision_and_verify_synth_assets", _fail_assets)
    monkeypatch.setattr(entrypoint, "ensure_ollama_server", _never_ollama)
    with pytest.raises(RuntimeError, match="missing_b12_evals_index"):
        entrypoint.run_vertex_synth(
            entrypoint.parse_args([
                "--mode", "synth",
                "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
                "--stage-b3-gcs", "gs://capri-vertex-0673870453/capri-gemma4-e4b/data/stage_B3",
                "--synth-shard", "multi_session_reflection",
                "--work-dir", str(tmp_path / "w_f1"),
                "--dry-run",
                "--skip-code-manifest",
            ])
        )
    assert call_order == ["provision_assets"]

    # 1d. Real provision_and_verify_synth_assets(dry_run=False) fails closed on mismatched B-12 archive SHA-256
    monkeypatch.undo()
    monkeypatch.setattr(entrypoint, "_verify_v1_exclude_hashes_if_live", lambda *a, **k: None)
    monkeypatch.setattr(
        entrypoint,
        "_gcloud_cp",
        lambda src, dst, **k: (Path(dst).write_bytes(b"corrupted-archive"), 0)[1],
    )
    with pytest.raises(RuntimeError, match="B-12 evals archive SHA-256 mismatch"):
        entrypoint.provision_and_verify_synth_assets(
            work_dir=tmp_path / "w_f1_live",
            data_gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
            stage_b3_gcs="gs://capri-vertex-0673870453/capri-gemma4-e4b/data/stage_B3",
            stage_b_manifest=REPO_ROOT / "manifests" / "stage_B_manifest.json",
            dry_run=False,
        )


def test_7_finding2_cloudbuild_source_sha_and_vx_round3_queue_staging_contract() -> None:
    from ar.recipe_schema import load_and_validate_recipe

    cb_txt = (REPO_ROOT / "vertex" / "cloudbuild.yaml").read_text(encoding="utf-8")
    assert "_SOURCE_SHA:" in cb_txt
    assert "_SOURCE_GIT_SHA" not in cb_txt

    # All 6 vx_round3 recipes have valid deterministic SHA-256s ready for autoresearch/queue/vx_round3/
    yamls = sorted((REPO_ROOT / "ar" / "rounds" / "vx_round3").glob("*.yaml"))
    assert len(yamls) == 6
    shas = [hashlib.sha256(p.read_bytes()).hexdigest() for p in yamls]
    assert len(set(shas)) == 6
    for p in yamls:
        rec = load_and_validate_recipe(p)
        assert rec.recipe_file_sha256 == hashlib.sha256(p.read_bytes()).hexdigest()


def test_8_finding3_ollama_digest_num_ctx_8192_kv_q8_0_and_yield_thresholds_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    from capri_ft import stage_b3 as b3
    from vertex import entrypoint

    assert b3.STAGE_B3_TEACHER_DIGEST == "sha256:001e5dafc3c77684c2307ebc6ab8e336e10c9b18eca52acf547d72fc83c3ca8c"
    assert b3.STAGE_B3_OLLAMA_NUM_CTX == 8192
    assert b3.STAGE_B3_OLLAMA_KV_CACHE_TYPE == "q8_0"

    # Mock Ollama binary + HTTP /api/tags, /api/generate, /api/ps to verify digest, num_ctx=8192, kv_cache=q8_0
    captured_env: dict[str, str] = {}

    class _DummyProc:
        returncode = None
        def poll(self) -> None:
            return None
        def terminate(self) -> None:
            pass
        def wait(self, timeout: float = 1.0) -> int:
            return 0

    def _fake_popen(cmd: Any, env: dict[str, str] | None = None, **k: Any) -> _DummyProc:
        captured_env.update(env or {})
        return _DummyProc()

    def _fake_run(cmd: Any, **k: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "ollama version is 0.33.3\n", "")
        if "pull" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "success\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.status = 200
            self._raw = json.dumps(payload).encode("utf-8")
        def read(self) -> bytes:
            return self._raw
        def __enter__(self) -> "_FakeResp":
            return self
        def __exit__(self, *a: Any) -> None:
            pass

    state = {"digest": b3.STAGE_B3_TEACHER_DIGEST.split(":", 1)[1], "ctx": 8192}

    def _fake_urlopen(req: Any, timeout: float = 5.0) -> _FakeResp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("/api/tags"):
            return _FakeResp({"models": [{"name": "gemma4:26b", "digest": state["digest"]}]})
        if url.endswith("/api/generate"):
            return _FakeResp({"response": "ok", "done": True})
        if url.endswith("/api/ps"):
            return _FakeResp({"models": [{"name": "gemma4:26b", "digest": state["digest"], "context_length": state["ctx"]}]})
        raise AssertionError(f"Unexpected URL {url}")

    fake_bin = tmp_path / "ollama"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(entrypoint.shutil, "which", lambda name: str(fake_bin) if name == "ollama" else None)
    monkeypatch.setattr(entrypoint.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(entrypoint.subprocess, "run", _fake_run)
    monkeypatch.setattr(entrypoint.urllib.request, "urlopen", _fake_urlopen)

    info, _proc = entrypoint.ensure_ollama_server(tmp_path / "ol_ok", teacher_model="gemma4:26b")
    assert captured_env["OLLAMA_CONTEXT_LENGTH"] == "8192"
    assert captured_env["OLLAMA_KV_CACHE_TYPE"] == "q8_0"
    assert info["teacher_digest"] == b3.STAGE_B3_TEACHER_DIGEST
    assert info["num_ctx"] == 8192
    assert info["kv_cache_type"] == "q8_0"

    # Mismatched digest MUST fail closed!
    state["digest"] = "f" * 64
    with pytest.raises(RuntimeError, match="digest mismatch"):
        entrypoint.ensure_ollama_server(tmp_path / "ol_bad_dig", teacher_model="gemma4:26b")

    # Wrong context_length (!= 8192) MUST fail closed!
    state["digest"] = b3.STAGE_B3_TEACHER_DIGEST.split(":", 1)[1]
    state["ctx"] = 4096
    with pytest.raises(RuntimeError, match="context|8192"):
        entrypoint.ensure_ollama_server(tmp_path / "ol_bad_ctx", teacher_model="gemma4:26b")


def test_9_finding4_spot_checkpoint_preemption_retry_and_attempt_bound_shard_status(
    tmp_path: Path,
) -> None:
    from capri_ft import stage_b3 as b3
    from vertex import entrypoint, launcher

    # 4a. Checkpoint merge preserves unique scenario_id rows cleanly across Spot resumes
    p_old = tmp_path / "old.jsonl"
    p_cur = tmp_path / "cur.jsonl"
    p_old.write_text('{"id":"capri-b3-1","v":1}\n{"id":"capri-b3-2","v":1}\n', encoding="utf-8")
    p_cur.write_text('{"id":"capri-b3-2","v":2}\n{"id":"capri-b3-3","v":2}\n', encoding="utf-8")
    merged = entrypoint._merge_jsonl_by_scenario_id([p_old, p_cur], tmp_path / "merged.jsonl")
    assert merged == 3

    # 4b. Orchestrator retries preempted shards, rejects stale shard_status from old run/request, and binds hashes!
    reg = launcher.SubmissionRegistry(local_path=tmp_path / "reg_b3.jsonl")
    img_dig = "sha256:" + "d" * 64
    img = f"us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@{img_dig}"
    created: list[dict[str, Any]] = []
    states: dict[str, list[str]] = {}
    shard_statuses: dict[str, dict[str, Any]] = {
        # Pre-existing STALE OK from an old run — MUST NOT be inherited!
        "tools_terminal": {
            "status": "OK",
            "shard_id": "tools_terminal",
            "run_id": "stale_old_run",
            "request_id": "req-stale",
            "attempt_id": "stale_att",
            "image_digest": img_dig,
            "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
            "regated_sha256": "1" * 64,
            "regate_kept": 300,
        }
    }

    def _fake_create(spec: dict[str, Any]) -> launcher.VertexJobHandle:
        idx = len(created) + 1
        sid = spec["shard_id"]
        rn = f"projects/249916677093/locations/{spec['region']}/customJobs/{idx}"
        created.append(dict(spec))
        # Preempt tools_terminal on attempt 1!
        if sid == "tools_terminal" and spec["attempt_num"] == 1:
            states[rn] = ["JOB_STATE_RUNNING", "JOB_STATE_FAILED"]
        else:
            states[rn] = ["JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED"]
            shard_statuses[sid] = {
                "status": "OK",
                "shard_id": sid,
                "run_id": spec["run_id"],
                "request_id": spec["request_id"],
                "attempt_id": f"att_{sid}_{idx}",
                "image_digest": img_dig,
                "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
                "num_ctx": 8192,
                "kv_cache_type": "q8_0",
                "regated_sha256": f"{idx:064x}",
                "regate_kept": 100,
            }
        reg.record_intent(
            request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region=spec["region"],
            display_name=spec["displayName"], labels=spec["labels"], mode="stage-b3-synth",
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
            round_id=spec["run_id"], recipe_id=sid,
        )
        reg.record_submission(
            resource_name=rn, request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region=spec["region"],
            display_name=spec["displayName"], labels=spec["labels"], mode="stage-b3-synth",
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
            round_id=spec["run_id"], recipe_id=sid,
        )
        return launcher.VertexJobHandle(rn, spec["displayName"], spec["region"], spec["labels"])

    def _fake_describe(h: launcher.VertexJobHandle) -> dict[str, Any]:
        seq = states[h.resource_name]
        st = seq.pop(0) if len(seq) > 1 else seq[0]
        return {"name": h.resource_name, "displayName": h.display_name, "labels": h.labels, "state": st}

    summary = launcher.run_stage_b3_synth_orchestrator(
        project=launcher.DEFAULT_GCP_PROJECT,
        regions=["us-central1", "europe-west4", "asia-southeast1"],
        image_uri=img,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        stage_b3_gcs="gs://capri-vertex-0673870453/capri-gemma4-e4b/data/stage_B3",
        run_id="b3_run_test_1",
        poll_interval_sec=0.01,
        max_preemptions=2,
        registry=reg,
        verify_smoke_fn=lambda **k: {"status": "OK"},
        create_fn=_fake_create,
        describe_fn=_fake_describe,
        cancel_fn=lambda h: None,
        read_shard_status_fn=lambda sid: shard_statuses.get(sid),
        write_summary_fn=lambda uri, payload: None,
    )
    assert summary["status"] == "DONE"
    tt_attempts = [c for c in created if c["shard_id"] == "tools_terminal"]
    assert len(tt_attempts) == 2, "Preempted tools_terminal shard MUST be retried!"
    assert tt_attempts[0]["region"] != tt_attempts[1]["region"], "Retry MUST rotate Spot region!"
    assert summary["shards"]["tools_terminal"]["request_id"] == tt_attempts[1]["request_id"]


def test_10_finding5_finalizer_requires_4_verified_shards_v1_hashes_and_global_dedup(tmp_path: Path) -> None:
    import importlib.util
    from capri_ft import capri_synth as cs
    from capri_ft import stage_b3 as b3

    fin_spec = importlib.util.spec_from_file_location("fin_b3_f5", REPO_ROOT / "scripts" / "finalize_stage_b3.py")
    assert fin_spec and fin_spec.loader
    fin_mod = importlib.util.module_from_spec(fin_spec)
    fin_spec.loader.exec_module(fin_mod)

    base_bps = cs.generate_blueprints(0, seed=20261210, compact_ratio=0.0, subtype_counts={"terminal_error_recovery": 4, "memory_search_direct": 4})
    base_rows = [cs._execute_deterministic_blueprint(bp, 20261210) for bp in base_bps]
    v1_reg = tmp_path / "stage_B_regated.jsonl"
    v1_reg.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in base_rows) + "\n", encoding="utf-8")
    from capri_ft.dataset_mixer import mix_datasets
    v1_mix_dir = tmp_path / "v1_mix_f5"
    mix_datasets(
        v1_reg,
        v1_mix_dir,
        val_ratio=0.25,
        seed=20261210,
        use_leakage_guard=True,
        max_per_reply_skeleton=1,
        open_train_only=True,
    )
    v1_tr = v1_mix_dir / "train.jsonl"
    v1_va = v1_mix_dir / "val.jsonl"

    v1_mf = tmp_path / "v1_mf.json"
    v1_mf.write_text(json.dumps({
        "files": {
            "stage_B_regated.jsonl": {"sha256": _sha256_file(v1_reg)},
            "train.jsonl": {"sha256": _sha256_file(v1_tr)},
            "val.jsonl": {"sha256": _sha256_file(v1_va)},
        }
    }), encoding="utf-8")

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
    for i, r in enumerate(b3_rows):
        r["messages"][-1]["content"] += f" [distinct_reply_f5_{i}]"

    # Build 4 immutable attempt shard dirs + launcher DONE run_summary.json
    shards_dir = tmp_path / "shards_f5"
    shard_map = {
        "tools_terminal": [r for r in b3_rows if r["subtype"] == "terminal_error_recovery"],
        "memory_tools": [r for r in b3_rows if r["subtype"] == "memory_store_supersedes"],
        "security_control": [r for r in b3_rows if r["subtype"] == "indirect_injection_file"],
        "multi_session_reflection": [r for r in b3_rows if r["subtype"] == "checkpoint_resumption"],
    }
    summary_shards_5: dict[str, Any] = {}
    for sid, rows in shard_map.items():
        att_id = f"att_{sid}"
        sd = shards_dir / sid / "attempts" / att_id
        sd.mkdir(parents=True, exist_ok=True)
        rp = sd / "regated.jsonl"
        rp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        st_obj = {
            "status": "OK",
            "shard_id": sid,
            "run_id": "run_sync_1",
            "request_id": f"req_{sid}",
            "attempt_id": att_id,
            "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
            "regated_sha256": _sha256_file(rp),
            "regate_kept": len(rows),
        }
        (sd / "shard_status.json").write_text(json.dumps(st_obj), encoding="utf-8")
        summary_shards_5[sid] = dict(st_obj)
    (shards_dir / "run_summary.json").write_text(
        json.dumps({
            "status": "DONE",
            "run_id": "run_sync_1",
            "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
            "shards": summary_shards_5,
        }),
        encoding="utf-8",
    )

    # 5a. Missing v1 file MUST fail closed!
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        fin_mod.finalize_stage_b3(
            local_shards_dir=shards_dir,
            v1_manifest_path=v1_mf,
            v1_capri_regated=v1_reg,
            v1_train_jsonl=tmp_path / "missing_v1_train.jsonl",
            v1_val_jsonl=v1_va,
            work_dir=tmp_path / "out_miss_v1",
            manifest_out=tmp_path / "mf_miss.json",
            expected_v1_val_sha256=_sha256_file(v1_va),
            val_ratio=0.25,
            skip_gcs_upload=True,
        )

    # 5b. Mismatched run_id across shards MUST fail closed!
    sec_st_path = shards_dir / "security_control" / "attempts" / "att_security_control" / "shard_status.json"
    bad_st = json.loads(sec_st_path.read_text())
    bad_st["run_id"] = "different_run_2"
    sec_st_path.write_text(json.dumps(bad_st))
    with pytest.raises(ValueError, match="run_id"):
        fin_mod.finalize_stage_b3(
            local_shards_dir=shards_dir,
            v1_manifest_path=v1_mf,
            v1_capri_regated=v1_reg,
            v1_train_jsonl=v1_tr,
            v1_val_jsonl=v1_va,
            work_dir=tmp_path / "out_bad_run",
            manifest_out=tmp_path / "mf_bad_run.json",
            expected_v1_val_sha256=_sha256_file(v1_va),
            val_ratio=0.25,
            skip_gcs_upload=True,
        )

    # Restore run_id & tamper regated_sha256 -> MUST fail closed!
    bad_st["run_id"] = "run_sync_1"
    bad_st["regated_sha256"] = "0" * 64
    sec_st_path.write_text(json.dumps(bad_st))
    with pytest.raises(ValueError, match="SHA-256|sha256"):
        fin_mod.finalize_stage_b3(
            local_shards_dir=shards_dir,
            v1_manifest_path=v1_mf,
            v1_capri_regated=v1_reg,
            v1_train_jsonl=v1_tr,
            v1_val_jsonl=v1_va,
            work_dir=tmp_path / "out_bad_sha",
            manifest_out=tmp_path / "mf_bad_sha.json",
            expected_v1_val_sha256=_sha256_file(v1_va),
            val_ratio=0.25,
            skip_gcs_upload=True,
        )

    # 5c. Global reply-skeleton dedup across DIFFERENT shards/subtypes (max_per_reply_skeleton=1):
    #     Each shard keeps 1 unique row, while the 2nd row in all 4 shards shares an identical reply skeleton -> 3 dropped globally!
    shared_reply = "Перевірку виконано успішно, розбіжностей не виявлено."
    summary_shards_glob: dict[str, Any] = {}
    for sid, rows in shard_map.items():
        att_id = f"att_{sid}"
        sd = shards_dir / sid / "attempts" / att_id
        rp = sd / "regated.jsonl"
        mod_rows = [json.loads(json.dumps(rows[0])), json.loads(json.dumps(rows[1]))]
        mod_rows[1]["messages"][-1]["content"] = shared_reply
        rp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mod_rows) + "\n", encoding="utf-8")
        st_g = {
            "status": "OK",
            "shard_id": sid,
            "run_id": "run_sync_1",
            "request_id": f"req_{sid}",
            "attempt_id": att_id,
            "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
            "regated_sha256": _sha256_file(rp),
            "regate_kept": len(mod_rows),
        }
        (sd / "shard_status.json").write_text(json.dumps(st_g), encoding="utf-8")
        summary_shards_glob[sid] = st_g
    (shards_dir / "run_summary.json").write_text(
        json.dumps({
            "status": "DONE",
            "run_id": "run_sync_1",
            "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
            "shards": summary_shards_glob,
        }),
        encoding="utf-8",
    )
    mf_glob = fin_mod.finalize_stage_b3(
        local_shards_dir=shards_dir,
        v1_manifest_path=v1_mf,
        v1_capri_regated=v1_reg,
        v1_train_jsonl=v1_tr,
        v1_val_jsonl=v1_va,
        work_dir=tmp_path / "out_global_dedup",
        manifest_out=tmp_path / "mf_global_dedup.json",
        expected_v1_val_sha256=_sha256_file(v1_va),
        val_ratio=0.25,
        max_per_reply_skeleton=1,
        skip_gcs_upload=True,
    )
    assert mf_glob["pools"]["all"]["kept"] == 5
    assert mf_glob["dedup_drops"].get("duplicate_b3_reply_skeleton", 0) == 3


def test_11_finding6_pre_prefix_v1_dedup_fresh_retry_entities_and_zero_bare_overlap() -> None:
    from capri_ft import capri_synth as cs
    from capri_ft import stage_b3 as b3
    from capri_ft import synth_pools as sp
    from capri_ft.leakage import LeakageGuard, normalize_text
    from capri_ft.teacher_gates import SmokeOverlapIndex

    # 6a. Retry entities MUST have 0 overlap with Stage B v1 retry fixtures
    v1_retry_items = {it.casefold() for s in sp.SYNONYM_RETRY_SCENARIOS for it in s["items"]}
    b3_retry_items = {it.casefold() for s in b3.STAGE_B3_SYNONYM_RETRY_SCENARIOS for it in s["items"]}
    assert b3_retry_items.isdisjoint(v1_retry_items), f"Retry item overlap: {b3_retry_items & v1_retry_items}"
    assert set(b3.STAGE_B3_RETRY_ANAPHORIC_TURN2_UK).isdisjoint(set(sp.RETRY_ANAPHORIC_TURN2_UK))
    assert set(b3.STAGE_B3_RETRY_ANAPHORIC_TURN2_EN).isdisjoint(set(sp.RETRY_ANAPHORIC_TURN2_EN))

    # 6b. Across ALL 1,080 Stage B3 blueprints: 0 bare last-user prompt overlaps with Stage B v1 (train+val)!
    v1_tr = REPO_ROOT / "work" / "stage_B_final" / "mixed" / "train.jsonl"
    v1_va = REPO_ROOT / "work" / "stage_B_final" / "mixed" / "val.jsonl"
    if not (v1_tr.is_file() and v1_va.is_file()):
        pytest.skip("Local Stage B v1 train/val not present")

    v1_bare_last: set[str] = set()
    for p in (v1_tr, v1_va):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            u_msgs = [m["content"] for m in r["messages"] if m.get("role") == "user"]
            if u_msgs:
                v1_bare_last.add(" ".join(normalize_text(u_msgs[-1]).casefold().split()))

    guard = LeakageGuard.from_b12_evals()
    si = SmokeOverlapIndex([p for p in (v1_tr, v1_va, REPO_ROOT / "data" / "open_smoke.jsonl") if p.is_file()])
    bare_hits = 0
    for sid, sc in b3.STAGE_B3_SHARDS.items():
        bps = cs.generate_blueprints(
            0,
            seed=b3.get_stage_b3_shard_seed(sid),
            compact_ratio=0.0,
            subtype_counts=sc,
            smoke_index=si,
            leakage_guard=guard,
            max_per_last_user_prompt=2,
            pool_profile="stage_b3",
        )
        assert len(bps) == sum(sc.values())
        for bp in bps:
            u = bp.rendered_followup_prompt("/home/user") or bp.rendered_user_prompt("/home/user")
            bare = u
            for pref in (*b3.STAGE_B3_FRAME_PREFIXES_UK, *b3.STAGE_B3_FRAME_PREFIXES_EN):
                if bare.startswith(pref):
                    bare = bare[len(pref):]
                    break
            norm = " ".join(normalize_text(bare).casefold().split())
            if norm in v1_bare_last:
                bare_hits += 1
    assert bare_hits == 0, f"Found {bare_hits} bare last-user prompt overlaps with Stage B v1!"


def test_12_finding7_worker_uploads_worker_synth_and_ollama_logs_per_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from capri_ft import stage_b3 as b3
    from vertex import entrypoint

    uploaded: list[str] = []

    def _fake_provision(**k: Any) -> dict[str, Any]:
        wd = Path(k["work_dir"])
        ex = wd / "excl.jsonl"
        ex.write_text("", encoding="utf-8")
        ev = wd / "evals"
        (ev / "cases").mkdir(parents=True, exist_ok=True)
        (ev / "capri_comprehensive" / "scenarios").mkdir(parents=True, exist_ok=True)
        tk = wd / "tok"
        tk.mkdir(parents=True, exist_ok=True)
        return {"evals_dir": ev, "tokenizer_dir": tk, "exclude_paths": [ex]}

    def _fake_ollama(work_dir: Path, **k: Any) -> tuple[dict[str, Any], Any]:
        (work_dir / "ollama_serve.log").write_text("ollama serve started\n", encoding="utf-8")
        return {
            "ollama_version": "0.33.3",
            "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
            "num_ctx": 8192,
            "kv_cache_type": "q8_0",
        }, None

    def _fake_sub(cmd: Any, trial_log_path: Path, **k: Any) -> tuple[int, bool]:
        trial_log_path.write_text("synth log line\n", encoding="utf-8")
        Path(cmd[cmd.index("--out") + 1]).write_text("", encoding="utf-8")
        Path(cmd[cmd.index("--rejected-out") + 1]).write_text("", encoding="utf-8")
        Path(cmd[cmd.index("--stats-out") + 1]).write_text(json.dumps({"status": "COMPLETED"}), encoding="utf-8")
        return 0, False

    monkeypatch.setattr(entrypoint, "provision_and_verify_synth_assets", _fake_provision)
    monkeypatch.setattr(entrypoint, "ensure_ollama_server", _fake_ollama)
    monkeypatch.setattr(entrypoint, "_run_cancellable_trial_subprocess", _fake_sub)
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
    monkeypatch.setattr(entrypoint, "_gcloud_cp", lambda src, dst, **k: (uploaded.append(str(dst)) if str(dst).startswith("gs://") else None, 0)[1])
    monkeypatch.setattr(entrypoint, "_publish_json_gcs", lambda payload, uri, **k: uploaded.append(str(uri)))
    monkeypatch.setattr(entrypoint, "_upload_worker_log_gcs", lambda p, uri: uploaded.append(str(uri)))

    rc = entrypoint.main([
        "--mode", "synth",
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--stage-b3-gcs", "gs://capri-vertex-0673870453/capri-gemma4-e4b/data/stage_B3",
        "--synth-shard", "multi_session_reflection",
        "--synth-run-id", "run_log_test",
        "--vertex-request-id", "req-log-1",
        "--work-dir", str(tmp_path / "w_f7"),
        "--dry-run",
        "--skip-code-manifest",
    ])
    assert rc == 0
    assert any("/attempts/" in u and u.endswith("/logs/synth_subproc.log") for u in uploaded), uploaded
    assert any("/attempts/" in u and u.endswith("/logs/ollama_serve.log") for u in uploaded), uploaded
    assert any("/attempts/" in u and u.endswith("/logs/worker.log") for u in uploaded), uploaded


# ---------------------------------------------------------------------------
# Codex Gate B3b Fix Tests (Findings 1-6)
# ---------------------------------------------------------------------------


def test_13_b3b_finding1_recipes_dir_resolves_flat_queue_path_with_sha256() -> None:
    from vertex import launcher

    r3_dir = REPO_ROOT / "ar" / "rounds" / "vx_round3"
    yamls = sorted(r3_dir.glob("*.yaml"))
    assert len(yamls) == 6

    gcs_root = "gs://capri-vertex-0673870453/capri-gemma4-e4b"
    # Populate mocked GCS ONLY at the exact flat queue path launcher resolves: autoresearch/queue/<file>
    remote_map = {
        f"{gcs_root}/autoresearch/queue/{p.name}": p.read_text(encoding="utf-8")
        for p in yamls
    }

    def _fake_read_gcs(uri: str) -> str:
        if uri not in remote_map:
            raise FileNotFoundError(f"GCS object not found: {uri}")
        return remote_map[uri]

    args = launcher.parse_args([
        "--mode", "ar-round",
        "--round-id", "vx_round3",
        "--recipes-dir", str(r3_dir),
        "--min-comparable-results", "6",
        "--image-uri", "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        "--gcs-root", gcs_root,
    ])
    specs = launcher._collect_ar_recipe_specs(
        args,
        read_gcs_text_fn=_fake_read_gcs,
        get_gcs_generation_fn=lambda uri: "12345",
    )
    assert len(specs) == 6
    for sp, yp in zip(specs, yamls):
        assert sp["recipe_gcs_uri"] == f"{gcs_root}/autoresearch/queue/{yp.name}"
        assert sp["recipe_sha256"] == _sha256_file(yp)


def test_14_b3b_finding2_pre_framing_dedup_zero_v1_overlap_and_finalizer_strips_framing(tmp_path: Path) -> None:
    import importlib.util
    from capri_ft import capri_synth as cs
    from capri_ft import stage_b3 as b3
    from capri_ft.leakage import LeakageGuard, normalize_text
    from capri_ft.teacher_gates import SmokeOverlapIndex

    # 2a. strip_stage_b3_framing removes BOTH prefixes AND closing directives
    sample_base = "Check that directory for ERROR log lines; start by looking at `runtime.log`."
    with_closer = f"{sample_base} Keep the reply concise and grounded strictly in verified facts."
    with_prefix = f"{b3.STAGE_B3_FRAME_PREFIXES_EN[0]}{sample_base}"
    assert b3.strip_stage_b3_framing(with_closer) == sample_base
    assert b3.strip_stage_b3_framing(with_prefix) == sample_base

    # 2b. Across ALL Stage B3 blueprints with ALL 5 exclusion files: ZERO overlap on ORIGINAL pre-framing prompts!
    excl = [
        REPO_ROOT / "work" / "stage_B_final" / "mixed" / "train.jsonl",
        REPO_ROOT / "work" / "stage_B_final" / "mixed" / "val.jsonl",
        REPO_ROOT / "data" / "open_smoke.jsonl",
        REPO_ROOT / "data" / "smoke_v01" / "train.jsonl",
        REPO_ROOT / "data" / "smoke_v01" / "val.jsonl",
    ]
    if not all(p.is_file() for p in excl):
        pytest.skip("Local exclusion files not present")

    v1_last_set: set[str] = set()
    for p in excl:
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            us = [m["content"] for m in r["messages"] if m.get("role") == "user"]
            if us:
                v1_last_set.add(" ".join(normalize_text(b3.strip_stage_b3_framing(us[-1])).casefold().split()))

    guard = LeakageGuard.from_b12_evals()
    si = SmokeOverlapIndex(excl)
    pre_framing_hits = 0
    total_bps = 0
    for sid, sc in b3.STAGE_B3_SHARDS.items():
        bps = cs.generate_blueprints(
            0,
            seed=b3.get_stage_b3_shard_seed(sid),
            compact_ratio=0.0,
            subtype_counts=sc,
            smoke_index=si,
            leakage_guard=guard,
            max_per_last_user_prompt=2,
            pool_profile="stage_b3",
        )
        assert len(bps) == sum(sc.values())
        total_bps += len(bps)
        for bp in bps:
            u = bp.rendered_followup_prompt("/home/user") or bp.rendered_user_prompt("/home/user")
            bare = b3.strip_stage_b3_framing(u)
            norm = " ".join(normalize_text(bare).casefold().split())
            if norm in v1_last_set:
                pre_framing_hits += 1
    assert pre_framing_hits == 0, f"Found {pre_framing_hits} pre-framing v1 overlaps across {total_bps} blueprints!"

    # 2c. Finalizer applies the SAME unframed comparison (catches v1 duplicate masked by closer or prefix!)
    fin_spec = importlib.util.spec_from_file_location("fin_b3_f2", REPO_ROOT / "scripts" / "finalize_stage_b3.py")
    assert fin_spec and fin_spec.loader
    fin_mod = importlib.util.module_from_spec(fin_spec)
    fin_spec.loader.exec_module(fin_mod)
    r_v1 = {"messages": [{"role": "user", "content": sample_base}, {"role": "assistant", "content": "ok"}]}
    r_framed = {"messages": [{"role": "user", "content": with_closer}, {"role": "assistant", "content": "ok2"}]}
    assert fin_mod.compute_unframed_last_user_hash(r_v1) == fin_mod.compute_unframed_last_user_hash(r_framed)


def test_15_b3b_finding3_pending_timeout_cancels_with_registry_and_waits_terminal_before_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from capri_ft import stage_b3 as b3
    from vertex import launcher

    reg = launcher.SubmissionRegistry(local_path=tmp_path / "reg_f3.jsonl")
    img_dig = "sha256:" + "e" * 64
    img = f"us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@{img_dig}"
    created: list[dict[str, Any]] = []
    cancel_calls: list[tuple[str, bool]] = []
    states: dict[str, list[str]] = {}
    shard_statuses: dict[str, dict[str, Any]] = {}

    def _fake_create(spec: dict[str, Any]) -> launcher.VertexJobHandle:
        idx = len(created) + 1
        sid = spec["shard_id"]
        rn = f"projects/249916677093/locations/{spec['region']}/customJobs/{idx}"
        created.append(dict(spec))
        if idx == 1:
            # Stuck PENDING until cancelled; once cancelled, transitions CANCELLING -> CANCELLED
            states[rn] = ["JOB_STATE_PENDING", "JOB_STATE_PENDING"]
        else:
            # Replacement MUST NOT be created until job 1 reached CANCELLED!
            assert any(rn1.endswith("/1") for rn1, _ in cancel_calls), "Replacement created before cancel!"
            assert states["projects/249916677093/locations/" + created[0]["region"] + "/customJobs/1"][0] == "JOB_STATE_CANCELLED"
            states[rn] = ["JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED"]
            shard_statuses[sid] = {
                "status": "OK",
                "shard_id": sid,
                "run_id": spec["run_id"],
                "request_id": spec["request_id"],
                "attempt_id": f"att_{sid}_{idx}",
                "image_digest": img_dig,
                "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
                "regated_sha256": f"{idx:064x}",
                "regate_kept": 10,
            }
        reg.record_intent(
            request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region=spec["region"],
            display_name=spec["displayName"], labels=spec["labels"], mode="stage-b3-synth",
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
            round_id=spec["run_id"], recipe_id=sid,
        )
        reg.record_submission(
            resource_name=rn, request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region=spec["region"],
            display_name=spec["displayName"], labels=spec["labels"], mode="stage-b3-synth",
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
            round_id=spec["run_id"], recipe_id=sid,
        )
        return launcher.VertexJobHandle(rn, spec["displayName"], spec["region"], spec["labels"])

    def _fake_describe(h: launcher.VertexJobHandle) -> dict[str, Any]:
        seq = states[h.resource_name]
        st = seq.pop(0) if len(seq) > 1 else seq[0]
        return {"name": h.resource_name, "displayName": h.display_name, "labels": h.labels, "state": st}

    # Spy on the REAL default gcloud_cancel_custom_job binding (proves registry=reg is passed, NOT omitted!)
    def _spy_gcloud_cancel(handle: launcher.VertexJobHandle, *, project: str, registry: launcher.SubmissionRegistry, **k: Any) -> None:
        assert registry is reg, "gcloud_cancel_custom_job must receive registry=reg!"
        cancel_calls.append((handle.resource_name, registry is reg))
        # Simulate async cancellation: first CANCELLING, then CANCELLED
        states[handle.resource_name] = ["JOB_STATE_CANCELLING", "JOB_STATE_CANCELLED"]

    monkeypatch.setattr(launcher, "gcloud_cancel_custom_job", _spy_gcloud_cancel)

    summary = launcher.run_stage_b3_synth_orchestrator(
        project=launcher.DEFAULT_GCP_PROJECT,
        regions=["us-central1", "europe-west4", "asia-southeast1"],
        image_uri=img,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        stage_b3_gcs="gs://capri-vertex-0673870453/capri-gemma4-e4b/data/stage_B3",
        shards=["multi_session_reflection"],
        run_id="b3_pending_cancel_test",
        pending_timeout_sec=0.001,
        poll_interval_sec=0.005,
        max_preemptions=2,
        registry=reg,
        verify_smoke_fn=lambda **k: {"status": "OK"},
        create_fn=_fake_create,
        describe_fn=_fake_describe,
        read_shard_status_fn=lambda sid: shard_statuses.get(sid),
        write_summary_fn=lambda uri, payload: None,
    )
    assert summary["status"] == "DONE"
    assert len(cancel_calls) == 1, f"Expected exactly 1 cancel, got {cancel_calls}"
    assert len(created) == 2, f"Expected 1 initial + 1 replacement job, got {len(created)}"
    assert created[0]["region"] != created[1]["region"]


def test_16_b3b_finding4_spot_resume_restores_attempt_counts_and_yield_gates(tmp_path: Path) -> None:
    from capri_ft import capri_synth as cs

    out_p = tmp_path / "raw.jsonl"
    rej_p = tmp_path / "rejected.jsonl"
    stats_p = tmp_path / "stats.json"

    class _AlwaysInvalidHTTP:
        def __init__(self) -> None:
            self.calls = 0

        def post(self, url: str, headers: Any = None, json: Any = None) -> Any:
            self.calls += 1

            class _R:
                def raise_for_status(self) -> None:
                    pass

                def json(self) -> dict[str, Any]:
                    # Invalid empty/channel-leaking response that always fails gates
                    return {
                        "choices": [{"message": {"role": "assistant", "content": "<think>bad</think>"}, "finish_reason": "stop"}]
                    }

            return _R()

    # Run 1: 2 scenarios, max_scenario_attempts=2, subtype_zero_stop_attempts=3 -> runs 3 attempts and stops subtype!
    c1 = _AlwaysInvalidHTTP()
    cs.run_open_teacher_loop(
        0,
        seed=20261208,
        compact_ratio=0.0,
        subtype_counts={"checkpoint_resumption": 2},
        max_scenario_attempts=2,
        subtype_zero_stop_attempts=3,
        require_indexes=False,
        enable_leakage_guard=False,
        out_path=out_p,
        rejected_out=rej_p,
        stats_out=stats_p,
        resume=True,
        http_client=c1,
        pool_profile="stage_b3",
    )
    st1 = json.loads(stats_p.read_text(encoding="utf-8"))
    assert "checkpoint_resumption" in st1["stopped_subtypes"]
    assert c1.calls == 3

    # Run 2 (Spot resume from same checkpoint): MUST restore attempt counts & stopped_subtypes -> 0 new HTTP calls!
    c2 = _AlwaysInvalidHTTP()
    cs.run_open_teacher_loop(
        0,
        seed=20261208,
        compact_ratio=0.0,
        subtype_counts={"checkpoint_resumption": 2},
        max_scenario_attempts=2,
        subtype_zero_stop_attempts=3,
        require_indexes=False,
        enable_leakage_guard=False,
        out_path=out_p,
        rejected_out=rej_p,
        stats_out=stats_p,
        resume=True,
        http_client=c2,
        pool_profile="stage_b3",
    )
    assert c2.calls == 0, f"Resumed run must NOT retry stopped subtype / exhausted scenarios; got {c2.calls} calls!"

    # Also test per-scenario attempt cap restoration WITHOUT subtype_zero_stop:
    # Run 3 on fresh files with max_scenario_attempts=2, 1 scenario -> 2 calls; resume -> 0 calls!
    out_p2 = tmp_path / "raw2.jsonl"
    rej_p2 = tmp_path / "rej2.jsonl"
    stats_p2 = tmp_path / "stats2.json"
    c3 = _AlwaysInvalidHTTP()
    cs.run_open_teacher_loop(
        0, seed=20261208, compact_ratio=0.0, subtype_counts={"checkpoint_resumption": 1},
        max_scenario_attempts=2, subtype_zero_stop_attempts=0, require_indexes=False,
        enable_leakage_guard=False, out_path=out_p2, rejected_out=rej_p2, stats_out=stats_p2,
        resume=True, http_client=c3, pool_profile="stage_b3",
    )
    assert c3.calls == 2
    c4 = _AlwaysInvalidHTTP()
    cs.run_open_teacher_loop(
        0, seed=20261208, compact_ratio=0.0, subtype_counts={"checkpoint_resumption": 1},
        max_scenario_attempts=2, subtype_zero_stop_attempts=0, require_indexes=False,
        enable_leakage_guard=False, out_path=out_p2, rejected_out=rej_p2, stats_out=stats_p2,
        resume=True, http_client=c4, pool_profile="stage_b3",
    )
    assert c4.calls == 0, f"Exhausted scenario must NOT receive another retry budget on Spot resume; got {c4.calls} calls!"


def test_17_b3b_finding5_finalizer_requires_done_summary_immutable_attempts_and_nonzero_shards(
    tmp_path: Path,
) -> None:
    import importlib.util
    from capri_ft import capri_synth as cs
    from capri_ft import stage_b3 as b3
    from capri_ft.dataset_mixer import mix_datasets

    fin_spec = importlib.util.spec_from_file_location("fin_b3_b3b", REPO_ROOT / "scripts" / "finalize_stage_b3.py")
    assert fin_spec and fin_spec.loader
    fin_mod = importlib.util.module_from_spec(fin_spec)
    fin_spec.loader.exec_module(fin_mod)

    base_bps = cs.generate_blueprints(0, seed=20261210, compact_ratio=0.0, subtype_counts={"terminal_error_recovery": 4, "memory_search_direct": 4})
    base_rows = [cs._execute_deterministic_blueprint(bp, 20261210) for bp in base_bps]
    v1_reg = tmp_path / "stage_B_regated.jsonl"
    v1_reg.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in base_rows) + "\n", encoding="utf-8")
    v1_mix = tmp_path / "v1_mix"
    mix_datasets(v1_reg, v1_mix, val_ratio=0.25, seed=20261210, use_leakage_guard=True, open_train_only=True)
    v1_tr, v1_va = v1_mix / "train.jsonl", v1_mix / "val.jsonl"
    v1_mf = tmp_path / "v1_mf.json"
    v1_mf.write_text(json.dumps({
        "files": {
            "stage_B_regated.jsonl": {"sha256": _sha256_file(v1_reg)},
            "train.jsonl": {"sha256": _sha256_file(v1_tr)},
            "val.jsonl": {"sha256": _sha256_file(v1_va)},
        }
    }), encoding="utf-8")

    b3_bps = cs.generate_blueprints(
        0, seed=b3.STAGE_B3_SEED, compact_ratio=0.0,
        subtype_counts={"terminal_error_recovery": 1, "memory_store_supersedes": 1, "indirect_injection_file": 1, "checkpoint_resumption": 1},
        pool_profile="stage_b3",
    )
    b3_rows = [cs._execute_deterministic_blueprint(bp, b3.STAGE_B3_SEED) for bp in b3_bps]
    for i, r in enumerate(b3_rows):
        r["messages"][-1]["content"] += f" [unique_b3b_f5_{i}]"
    by_st = {r["subtype"]: r for r in b3_rows}
    shard_map = {
        "tools_terminal": [by_st["terminal_error_recovery"]],
        "memory_tools": [by_st["memory_store_supersedes"]],
        "security_control": [by_st["indirect_injection_file"]],
        "multi_session_reflection": [by_st["checkpoint_resumption"]],
    }

    shards_dir = tmp_path / "shards_imm"
    summary_shards: dict[str, Any] = {}
    for sid, rows in shard_map.items():
        att_id = f"att_good_{sid}"
        # Put immutable attempt outputs under attempts/<att_id>/
        att_dir = shards_dir / sid / "attempts" / att_id
        att_dir.mkdir(parents=True, exist_ok=True)
        rp = att_dir / "regated.jsonl"
        rp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        reg_sha = _sha256_file(rp)
        (att_dir / "shard_status.json").write_text(json.dumps({
            "status": "OK",
            "shard_id": sid,
            "run_id": "run_imm_1",
            "request_id": f"req_{sid}",
            "attempt_id": att_id,
            "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
            "regated_sha256": reg_sha,
            "regate_kept": len(rows),
        }), encoding="utf-8")
        # Poison mutable top-level path to prove finalizer NEVER reads mutable shard path!
        (shards_dir / sid / "regated.jsonl").write_text("CORRUPTED_MUTABLE\n", encoding="utf-8")
        summary_shards[sid] = {
            "status": "OK",
            "shard_id": sid,
            "run_id": "run_imm_1",
            "request_id": f"req_{sid}",
            "attempt_id": att_id,
            "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST,
            "regated_sha256": reg_sha,
            "regate_kept": len(rows),
        }

    run_summary_p = tmp_path / "run_summary.json"
    # 5a. Non-DONE run_summary MUST fail closed!
    run_summary_p.write_text(json.dumps({
        "status": "INCOMPLETE", "run_id": "run_imm_1",
        "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST, "shards": summary_shards,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="DONE"):
        fin_mod.finalize_stage_b3(
            local_shards_dir=shards_dir, run_summary_path=run_summary_p, expected_run_id="run_imm_1",
            v1_manifest_path=v1_mf, v1_capri_regated=v1_reg, v1_train_jsonl=v1_tr, v1_val_jsonl=v1_va,
            work_dir=tmp_path / "out_not_done", manifest_out=tmp_path / "mf_nd.json",
            expected_v1_val_sha256=_sha256_file(v1_va), val_ratio=0.25, skip_gcs_upload=True,
        )

    # 5b. Valid DONE run_summary reads immutable attempt outputs (ignoring poisoned mutable path) and succeeds!
    run_summary_p.write_text(json.dumps({
        "status": "DONE", "run_id": "run_imm_1",
        "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST, "shards": summary_shards,
    }), encoding="utf-8")
    mf = fin_mod.finalize_stage_b3(
        local_shards_dir=shards_dir, run_summary_path=run_summary_p, expected_run_id="run_imm_1",
        v1_manifest_path=v1_mf, v1_capri_regated=v1_reg, v1_train_jsonl=v1_tr, v1_val_jsonl=v1_va,
        work_dir=tmp_path / "out_ok", manifest_out=tmp_path / "mf_ok.json",
        expected_v1_val_sha256=_sha256_file(v1_va), val_ratio=0.25, skip_gcs_upload=True,
    )
    assert mf["pools"]["all"]["kept"] == 4

    # 5c. If a shard drops to 0 surviving rows after filtering -> MUST fail closed!
    dup_of_v1 = json.loads(json.dumps(base_rows[0]))
    dup_of_v1["id"] = "capri-b3-dup-zero-shard"
    dup_of_v1["subtype"] = "checkpoint_resumption"
    att_zero = shards_dir / "multi_session_reflection" / "attempts" / "att_good_multi_session_reflection"
    rp_z = att_zero / "regated.jsonl"
    rp_z.write_text(json.dumps(dup_of_v1, ensure_ascii=False) + "\n", encoding="utf-8")
    z_sha = _sha256_file(rp_z)
    st_z = json.loads((att_zero / "shard_status.json").read_text())
    st_z["regated_sha256"] = z_sha
    (att_zero / "shard_status.json").write_text(json.dumps(st_z))
    summary_shards["multi_session_reflection"]["regated_sha256"] = z_sha
    run_summary_p.write_text(json.dumps({
        "status": "DONE", "run_id": "run_imm_1",
        "teacher_digest": b3.STAGE_B3_TEACHER_DIGEST, "shards": summary_shards,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="0 surviving|surviving rows"):
        fin_mod.finalize_stage_b3(
            local_shards_dir=shards_dir, run_summary_path=run_summary_p, expected_run_id="run_imm_1",
            v1_manifest_path=v1_mf, v1_capri_regated=v1_reg, v1_train_jsonl=v1_tr, v1_val_jsonl=v1_va,
            work_dir=tmp_path / "out_zero", manifest_out=tmp_path / "mf_z.json",
            expected_v1_val_sha256=_sha256_file(v1_va), val_ratio=0.25, skip_gcs_upload=True,
        )


def test_18_b3b_finding6_ollama_startup_failure_uploads_log_and_independent_worker_log_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import entrypoint

    uploaded: list[str] = []

    def _fake_provision(**k: Any) -> dict[str, Any]:
        wd = Path(k["work_dir"])
        ex = wd / "excl.jsonl"
        ex.write_text("", encoding="utf-8")
        ev = wd / "evals"
        (ev / "cases").mkdir(parents=True, exist_ok=True)
        (ev / "capri_comprehensive" / "scenarios").mkdir(parents=True, exist_ok=True)
        tk = wd / "tok"
        tk.mkdir(parents=True, exist_ok=True)
        return {"evals_dir": ev, "tokenizer_dir": tk, "exclude_paths": [ex]}

    # Ollama fails during pull/digest/probe AFTER writing ollama_serve.log!
    def _fail_ollama(work_dir: Path, **k: Any) -> Any:
        (work_dir / "ollama_serve.log").write_text("pull/digest failure log\n", encoding="utf-8")
        raise RuntimeError("Teacher model digest mismatch during startup")

    # Simulate first worker.log upload failing — later upload destinations MUST still be attempted!
    worker_upload_attempts: list[str] = []

    def _flaky_worker_upload(p: Path, uri: str) -> None:
        worker_upload_attempts.append(uri)
        if len(worker_upload_attempts) == 1:
            raise RuntimeError("transient_first_upload_fail")
        uploaded.append(uri)

    monkeypatch.setattr(entrypoint, "provision_and_verify_synth_assets", _fake_provision)
    monkeypatch.setattr(entrypoint, "ensure_ollama_server", _fail_ollama)
    monkeypatch.setattr(entrypoint, "_gcloud_cp", lambda src, dst, **k: (uploaded.append(str(dst)) if str(dst).startswith("gs://") else None, 0)[1])
    monkeypatch.setattr(entrypoint, "_upload_worker_log_gcs", _flaky_worker_upload)
    monkeypatch.setattr(entrypoint.stage_c_driver, "run_cuda_preflight", lambda **k: {"gpu_name": "NVIDIA A100-SXM4-40GB"})

    with pytest.raises(RuntimeError, match="digest mismatch"):
        entrypoint.main([
            "--mode", "synth",
            "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--stage-b3-gcs", "gs://capri-vertex-0673870453/capri-gemma4-e4b/data/stage_B3",
            "--synth-shard", "multi_session_reflection",
            "--synth-run-id", "run_fail_log_test",
            "--vertex-request-id", "req-fail-1",
            "--work-dir", str(tmp_path / "w_f6"),
            "--skip-code-manifest",
        ])

    assert any("/attempts/" in u and u.endswith("/logs/ollama_serve.log") for u in uploaded), uploaded
    assert len(worker_upload_attempts) == 3, f"Expected all 3 worker.log destinations attempted independently, got {worker_upload_attempts}"
    assert any("/attempts/" in u and u.endswith("/logs/worker.log") for u in uploaded), uploaded


def test_gcloud_write_json_uri_exists_and_delegates(monkeypatch):
    """Regression: run_stage_b3_synth_orchestrator defaulted to an undefined gcloud_write_json_uri (NameError live)."""
    import vertex.launcher as L
    calls = []
    monkeypatch.setattr(L, "_write_heartbeat_json", lambda uri, payload: calls.append((uri, payload)))
    L.gcloud_write_json_uri("gs://capri-vertex-0673870453/capri-gemma4-e4b/data/stage_B3/runs/x/run_summary.json", {"status": "DONE"})
    assert calls and calls[0][1] == {"status": "DONE"}


def test_ollama_probe_timeout_covers_cold_load():
    """Regression: live A100 cold load of gemma4:26b takes ~105 s; a 180 s probe timed out on every shard."""
    import vertex.entrypoint as E
    assert E.OLLAMA_PROBE_TIMEOUT_SEC >= 600


def test_image_pins_httpx_for_open_teacher():
    """Regression: live synth failed with ModuleNotFoundError: httpx (capri_synth open-teacher client)."""
    from pathlib import Path
    df = (Path(__file__).resolve().parents[1] / "vertex" / "Dockerfile").read_text()
    assert '"httpx==0.29.0"' in df
