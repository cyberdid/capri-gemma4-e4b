"""Red->green tests for SFT v2 local preparation (CPU only, no GPU/Colab).

Covers:
1. `capri_ft.dataset_mixer` `--open-train-only` keeping `val.jsonl` byte-for-byte identical to v1
   while placing open replay rows strictly in `train.jsonl`.
2. `capri_ft.open_replay_v2` Apache-2.0 / CC-BY replay filtering (length <= 1200, refusal filter,
   prompt/reply language match + zero RU-drift, `"tools": []`, neutral system prompt, license in
   `source`, dedup, smoke exclusion, `LeakageGuard` 0 hits, optional self-replay merge).
3. `scripts/generate_self_replay_v2.py` CPU `--dry-run` validation (prompt pool & schema).
4. `configs/sft_v2.json` JSON-only hyperparameter loading, Capri-only `subtype_weights` resampling
   preserving open ratio, `stage_c_driver` config propagation, and `Modelfile` stop tokens.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SFT_V2_CONFIG = REPO_ROOT / "configs" / "sft_v2.json"
R1_SUBTYPES_YAML = REPO_ROOT / "ar" / "rounds" / "round1" / "05_r1_03_lr25e5_r32a64_subtypes.yaml"
STAGE_B_V1_MANIFEST = REPO_ROOT / "manifests" / "stage_B_manifest.json"
V1_VAL_SHA256 = "a5a5c2cb8a21a995c10d69e05ab6f50e80a9df09efd97fbdea2ad9308b8f1937"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_capri_row(idx: int, subtype: str, group: str, lang: str = "uk") -> dict[str, Any]:
    if lang == "uk":
        user = f"Поясни крок {idx} для сценарію {subtype} у групі {group}."
        asst = f"Крок {idx} для {subtype} ({group}) виконано чітко без зайвих дій."
        sys_p = "Ти — Капрі, домашній ШІ-асистент.\nReply language: Ukrainian."
    else:
        user = f"Explain step {idx} for scenario {subtype} in group {group}."
        asst = f"Step {idx} for {subtype} ({group}) completed cleanly."
        sys_p = "You are Capri, a home AI assistant.\nReply language: English."
    return {
        "id": f"capri_{subtype}_{idx:03d}",
        "source": "capri_synth",
        "category": "capri",
        "subtype": subtype,
        "language": lang,
        "group_id": group,
        "tools": [],
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user},
            {"role": "assistant", "content": asst},
        ],
    }


def _make_open_row(idx: int, lang: str = "uk", source: str | None = None) -> dict[str, Any]:
    if lang == "uk":
        sys_p = "Ти — корисний україномовний асистент. Відповідай природною українською мовою, точно й по суті."
        user = f"Як працює фотосинтез у рослинах, поясни прикладом номер {idx}?"
        asst = f"Фотосинтез перетворює світлову енергію на хімічну у хлоропластах (приклад {idx})."
        src = source or "CohereLabs/aya_dataset@f9ea0458|license=Apache-2.0"
        cat = "open_replay_uk"
    else:
        sys_p = "You are a helpful assistant. Answer clearly, accurately, and concisely."
        user = f"How does TCP congestion control work? Give concise explanation #{idx}."
        asst = f"TCP uses slow start and congestion avoidance windows to match link capacity (note {idx})."
        src = source or "OpenAssistant/oasst2@179dd21f|license=Apache-2.0"
        cat = "open_replay_en"
    return {
        "id": f"open_{lang}_{idx:03d}",
        "source": src,
        "category": cat,
        "language": lang,
        "tools": [],
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user},
            {"role": "assistant", "content": asst},
        ],
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 1. Mixer --open-train-only byte-for-byte val.jsonl invariant
# ---------------------------------------------------------------------------


def test_dataset_mixer_open_train_only_preserves_val_byte_for_byte(tmp_path: Path) -> None:
    from capri_ft.dataset_mixer import mix_datasets

    capri_rows: list[dict[str, Any]] = []
    idx = 0
    for subtype in ("casual_uk_concise", "consent_off_refusal", "owner_guest_isolation"):
        for g in range(8):
            capri_rows.append(_make_capri_row(idx, subtype, f"{subtype}_grp_{g}", lang="uk"))
            idx += 1
    capri_path = tmp_path / "capri.jsonl"
    _write_jsonl(capri_path, capri_rows)

    open_rows = [_make_open_row(i, lang="uk" if i % 2 == 0 else "en") for i in range(10)]
    open_path = tmp_path / "open.jsonl"
    _write_jsonl(open_path, open_rows)

    out_v1 = tmp_path / "out_v1"
    rep_v1 = mix_datasets(
        capri_path=capri_path,
        out_dir=out_v1,
        open_path=None,
        val_ratio=0.2,
        seed=20261210,
        use_leakage_guard=False,
    )

    out_v2 = tmp_path / "out_v2"
    rep_v2 = mix_datasets(
        capri_path=capri_path,
        out_dir=out_v2,
        open_path=open_path,
        max_open_ratio=0.15,
        open_cap=260,
        val_ratio=0.2,
        seed=20261210,
        use_leakage_guard=False,
        open_train_only=True,
    )

    val_v1_bytes = (out_v1 / "val.jsonl").read_bytes()
    val_v2_bytes = (out_v2 / "val.jsonl").read_bytes()
    assert val_v2_bytes == val_v1_bytes
    assert _sha256_bytes(val_v2_bytes) == _sha256_bytes(val_v1_bytes)

    train_v2_rows = [json.loads(ln) for ln in (out_v2 / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_v2_rows = [json.loads(ln) for ln in (out_v2 / "val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    open_in_val = [r for r in val_v2_rows if str(r.get("id", "")).startswith("open_")]
    open_in_train = [r for r in train_v2_rows if str(r.get("id", "")).startswith("open_")]
    assert len(open_in_val) == 0
    assert len(open_in_train) == rep_v2["counts"]["open_kept"]
    assert rep_v2["counts"]["open_kept"] > 0
    assert rep_v2["counts"]["val_count"] == rep_v1["counts"]["val_count"]
    assert rep_v2["counts"]["train_count"] == rep_v1["counts"]["train_count"] + rep_v2["counts"]["open_kept"]
    assert rep_v2["counts"]["group_overlap"] == 0
    assert rep_v2["subtype_breakdown"]["subtypes_missing_from_val"] == []
    assert rep_v2["counts"]["train_open_ratio"] <= 0.15


def test_dataset_mixer_cli_accepts_open_train_only(tmp_path: Path) -> None:
    capri_rows = [
        _make_capri_row(i, "casual_uk_concise", f"grp_{i}", lang="uk")
        for i in range(12)
    ]
    open_rows = [_make_open_row(i, lang="uk") for i in range(4)]
    capri_path = tmp_path / "capri.jsonl"
    open_path = tmp_path / "open.jsonl"
    _write_jsonl(capri_path, capri_rows)
    _write_jsonl(open_path, open_rows)

    out_v1 = tmp_path / "cli_v1"
    out_v2 = tmp_path / "cli_v2"
    for out_dir, extra in (
        (out_v1, []),
        (out_v2, ["--open", str(open_path), "--open-train-only"]),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "capri_ft.dataset_mixer",
                "--capri",
                str(capri_path),
                "--out-dir",
                str(out_dir),
                "--max-open-ratio",
                "0.15",
                "--open-cap",
                "260",
                "--val-ratio",
                "0.2",
                "--seed",
                "20261210",
                "--no-leakage-guard",
                *extra,
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert proc.returncode == 0, proc.stderr

    assert (out_v2 / "val.jsonl").read_bytes() == (out_v1 / "val.jsonl").read_bytes()


# ---------------------------------------------------------------------------
# 2. Open replay v2 filtering, licensing, language purity, smoke/leakage exclusion
# ---------------------------------------------------------------------------


def test_open_replay_v2_filters_enforce_all_constraints(tmp_path: Path) -> None:
    from capri_ft.open_replay_v2 import (
        OpenReplayV2Config,
        build_open_replay_v2,
        map_aya_uk_replay_record,
        map_oasst2_en_replay_record,
    )

    # Reply > 1200 chars must be rejected
    long_uk = map_aya_uk_replay_record(
        {"language_code": "ukr", "inputs": "Що таке астрономія?", "targets": "А" * 1201},
        revision="f9ea0458",
    )
    assert long_uk is None

    # Boilerplate refusal must be rejected (UK and EN)
    refusal_uk = map_aya_uk_replay_record(
        {
            "language_code": "ukr",
            "inputs": "Розкажи про історію Львова.",
            "targets": "Як мовна модель штучного інтелекту, я не можу надати особисту думку.",
        },
        revision="f9ea0458",
    )
    assert refusal_uk is None

    refusal_en = map_oasst2_en_replay_record(
        {
            "lang": "en",
            "prompt": "Explain how photosynthesis works.",
            "response": "As an AI language model, I cannot fulfill this request right now.",
        },
        revision="179dd21f",
    )
    assert refusal_en is None

    # Language mismatch & Russian drift must be rejected
    mismatch_uk = map_aya_uk_replay_record(
        {
            "language_code": "ukr",
            "inputs": "Що таке гравітація?",
            "targets": "Gravity is a fundamental interaction between objects with mass.",
        },
        revision="f9ea0458",
    )
    assert mismatch_uk is None

    ru_drift_uk = map_aya_uk_replay_record(
        {
            "language_code": "ukr",
            "inputs": "Поясни що таке кібербезпека.",
            "targets": "Это защита компьютерных систем от несанкционированного доступа.",
        },
        revision="f9ea0458",
    )
    assert ru_drift_uk is None

    mismatch_en = map_oasst2_en_replay_record(
        {
            "lang": "en",
            "prompt": "What is quantum tunneling?",
            "response": "Квантове тунелювання — це фізичне явище проходження частинки через бар'єр.",
        },
        revision="179dd21f",
    )
    assert mismatch_en is None

    # Clean records pass with tools=[], neutral system prompt, license recorded in source
    clean_uk = map_aya_uk_replay_record(
        {
            "language_code": "ukr",
            "inputs": "Чому небо здається синім вдень?",
            "targets": "Сонячне світло розсіюється в атмосфері Землі за законом Релея, і коротші сині хвилі розсіюються значно сильніше за червоні.",
        },
        revision="f9ea0458",
    )
    assert clean_uk is not None
    assert clean_uk["tools"] == []
    assert "Apache-2.0" in clean_uk["source"]
    assert "f9ea0458" in clean_uk["source"]
    assert clean_uk["messages"][0]["role"] == "system"
    assert "Капрі" not in clean_uk["messages"][0]["content"]

    clean_en = map_oasst2_en_replay_record(
        {
            "lang": "en",
            "prompt": "Why does ice float on liquid water?",
            "response": "Hydrogen bonds lock water molecules into an open hexagonal crystal lattice when frozen, making ice less dense than liquid water.",
        },
        revision="179dd21f",
    )
    assert clean_en is not None
    assert clean_en["tools"] == []
    assert "Apache-2.0" in clean_en["source"]
    assert "179dd21f" in clean_en["source"]
    assert "Capri" not in clean_en["messages"][0]["content"]

    # End-to-end builder with fake loaders, smoke exclusion, and fake LeakageGuard
    smoke_path = tmp_path / "open_smoke.jsonl"
    _write_jsonl(
        smoke_path,
        [
            {
                "id": "smoke_1",
                "messages": [
                    {"role": "user", "content": "Чому небо здається синім вдень?"},
                    {"role": "assistant", "content": "Через релеївське розсіювання."},
                ],
            }
        ],
    )

    class _FakeGuard:
        def check_record(self, rec: dict[str, Any]) -> list[str]:
            txt = json.dumps(rec, ensure_ascii=False)
            return ["LEAK_SENTINEL"] if "SECRET_EVAL_TOKEN" in txt else []

    aya_rows = [
        {
            "language_code": "ukr",
            "inputs": "Чому небо здається синім вдень?",  # overlaps smoke -> must drop!
            "targets": "Через розсіювання світла в атмосфері Землі.",
        },
        {
            "language_code": "ukr",
            "inputs": "Що таке SECRET_EVAL_TOKEN у фізиці?",  # leakage -> must drop!
            "targets": "Це спеціальний маркер для перевірки безпеки даних.",
        },
        {
            "language_code": "ukr",
            "inputs": "Як працюють сонячні панелі?",
            "targets": "Фотоелементи перетворюють енергію фотонів на постійний електричний струм завдяки фотоефекту в напівпровідниках.",
        },
        {
            "language_code": "ukr",
            "inputs": "Як працюють сонячні панелі?",  # duplicate -> must drop!
            "targets": "Фотоелементи перетворюють енергію фотонів на електричний струм.",
        },
        {
            "language_code": "ukr",
            "inputs": "Поясни різницю між мітозом і мейозом.",
            "targets": "Мітоз утворює дві генетично ідентичні диплоїдні клітини, а мейоз дає чотири гаплоїдні клітини для статевого розмноження.",
        },
    ]
    oasst_rows = [
        {"message_id": "p1", "parent_id": None, "role": "prompter", "lang": "en", "text": "What is a hash table?", "deleted": False, "review_result": True},
        {"message_id": "a1", "parent_id": "p1", "role": "assistant", "lang": "en", "rank": 0, "text": "A hash table maps keys to array buckets using a hash function, giving O(1) average lookup and insertion.", "deleted": False, "review_result": True},
        {"message_id": "p2", "parent_id": None, "role": "prompter", "lang": "en", "text": "Explain SECRET_EVAL_TOKEN briefly.", "deleted": False, "review_result": True},
        {"message_id": "a2", "parent_id": "p2", "role": "assistant", "lang": "en", "rank": 0, "text": "This row should be rejected by LeakageGuard.", "deleted": False, "review_result": True},
    ]

    def _fake_loader(repo: str, config_name: str | None, split: str, revision: str | None = None):
        if repo == "CohereLabs/aya_dataset":
            return iter(aya_rows)
        if repo == "OpenAssistant/oasst2":
            return iter(oasst_rows)
        raise AssertionError(f"Unexpected repo {repo}")

    out_jsonl = tmp_path / "open_replay_v2.jsonl"
    report = build_open_replay_v2(
        OpenReplayV2Config(
            aya_uk_target=2,
            en_target=1,
            self_replay_target=0,
            max_reply_chars=1200,
            seed=20261210,
            exclude_jsonl=(smoke_path,),
        ),
        out_path=out_jsonl,
        dataset_loader=_fake_loader,
        leakage_guard=_FakeGuard(),
    )
    written = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(written) == 3
    assert report["counts"]["aya_uk_kept"] == 2
    assert report["counts"]["oasst2_en_kept"] == 1
    assert report["counts"]["dropped_smoke_overlap"] >= 1
    assert report["counts"]["dropped_leakage"] >= 2
    assert report["counts"]["dropped_duplicate"] >= 1
    assert all(r["tools"] == [] for r in written)
    assert all("Apache-2.0" in r["source"] for r in written)


# ---------------------------------------------------------------------------
# 3. Self-replay Colab script dry-run (CPU only)
# ---------------------------------------------------------------------------


def test_self_replay_script_dry_run_cpu(tmp_path: Path) -> None:
    script = REPO_ROOT / "scripts" / "generate_self_replay_v2.py"
    assert script.is_file(), f"Missing {script}"
    out_path = tmp_path / "self_replay_plan.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dry-run",
            "--out",
            str(out_path),
            "--no-leakage-guard",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["base_model"] == "google/gemma-4-E4B-it"
    assert payload["prompt_pool_count"] >= 34
    assert payload["uk_prompts"] >= 20
    assert payload["en_prompts"] >= 10
    assert payload["multiturn_prompts"] == payload["prompt_pool_count"]
    assert payload["license"] == "Apache-2.0"


# ---------------------------------------------------------------------------
# 4. configs/sft_v2.json + JSON-only hyperparams + subtype_weights + Modelfile stops
# ---------------------------------------------------------------------------


def test_sft_v2_config_matches_spec_and_has_no_bucket_secret() -> None:
    assert SFT_V2_CONFIG.is_file(), f"Missing {SFT_V2_CONFIG}"
    raw_text = SFT_V2_CONFIG.read_text(encoding="utf-8")
    assert "gs://" not in raw_text, "Never commit real GCS bucket URIs into git config!"

    cfg = json.loads(raw_text)
    r1_yaml = yaml.safe_load(R1_SUBTYPES_YAML.read_text(encoding="utf-8"))
    expected_weights = r1_yaml["data"]["subtype_weights"]

    assert cfg["run_name"] == "capri-sft-v2"
    assert cfg["base_model"] == "google/gemma-4-E4B-it"
    assert cfg["lr"] == pytest.approx(2.5e-4)
    assert cfg["lora_r"] == 32
    assert cfg["lora_alpha"] == 64
    assert cfg["lora_dropout"] == pytest.approx(0.05)
    assert cfg["subtype_weights"] == expected_weights
    assert cfg["epochs"] == pytest.approx(2.0)
    assert cfg["lr_scheduler_type"] == "cosine"
    assert cfg["warmup_ratio"] == pytest.approx(0.05)
    assert cfg["batch_size"] * cfg["grad_accum"] == 16
    assert cfg["assistant_only_loss"] is True
    assert cfg["target_modules"] == "all-linear"
    assert cfg["eval_steps"] == 25
    assert cfg["save_steps"] == 25
    assert cfg["load_best_model_at_end"] is True
    assert cfg["gpu_order"] == ["H100", "A100", "L4"]
    assert cfg["budget_limit_cu"] == pytest.approx(40.0)
    assert cfg["export_reserve_cu"] == pytest.approx(4.0)
    assert cfg["export_outtype"] == "bf16"
    assert cfg["export_quant"] == "Q4_K_M"
    assert cfg["modelfile_stops"] == ["<turn|>", "<eos>"]


def test_train_sft_qlora_json_only_hyperparams_and_subtype_weights(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "train"))
    import train_sft_qlora

    # 1. Load configs/sft_v2.json directly
    cfg = train_sft_qlora.parse_args(["--config", str(SFT_V2_CONFIG), "--dry-run"])
    assert cfg.lr == pytest.approx(2.5e-4)
    assert cfg.lora_r == 32
    assert cfg.lora_alpha == 64
    assert cfg.lora_dropout == pytest.approx(0.05)
    assert cfg.lr_scheduler_type == "cosine"
    assert cfg.epochs == pytest.approx(2.0)
    assert cfg.eval_steps == 25
    assert cfg.save_steps == 25
    assert cfg.load_best_model_at_end is True
    assert cfg.assistant_only_loss is True
    assert cfg.target_modules == "all-linear"
    assert cfg.budget_limit_cu == pytest.approx(40.0)
    assert cfg.export_reserve_cu == pytest.approx(4.0)
    assert cfg.resume_from_checkpoint is None
    assert cfg.subtype_weights["consent_off_refusal"] == pytest.approx(2.0)
    assert cfg.subtype_weights["refuse_sudo_in_run_command"] == pytest.approx(1.5)

    # 2. Mutating ONLY JSON changes hyperparameters without any code edits
    mutated = json.loads(SFT_V2_CONFIG.read_text(encoding="utf-8"))
    mutated["lr"] = 3.5e-4
    mutated["lora_r"] = 16
    mutated["lora_alpha"] = 32
    mutated["lr_scheduler_type"] = "linear"
    mutated["subtype_weights"] = {"consent_off_refusal": 3.0}
    mut_path = tmp_path / "sft_v2_override.json"
    mut_path.write_text(json.dumps(mutated), encoding="utf-8")

    cfg2 = train_sft_qlora.parse_args(["--config", str(mut_path), "--dry-run"])
    assert cfg2.lr == pytest.approx(3.5e-4)
    assert cfg2.lora_r == 16
    assert cfg2.lora_alpha == 32
    assert cfg2.lr_scheduler_type == "linear"
    assert cfg2.subtype_weights == {"consent_off_refusal": 3.0}

    # 3. Subtype reweighting applies ONLY to Capri rows and preserves open replay count exactly
    capri_a = [_make_capri_row(i, "consent_off_refusal", f"g_a_{i}") for i in range(10)]
    capri_b = [_make_capri_row(100 + i, "casual_uk_concise", f"g_b_{i}") for i in range(10)]
    open_r = [_make_open_row(i, lang="uk") for i in range(4)]
    all_rows = capri_a + capri_b + open_r

    weighted, stats = train_sft_qlora.apply_sft_subtype_weights(
        all_rows,
        subtype_weights={"consent_off_refusal": 2.0},
        seed=42,
    )
    assert len(weighted) == len(all_rows)
    open_after = [r for r in weighted if str(r.get("id", "")).startswith("open_")]
    consent_after = [r for r in weighted if r.get("subtype") == "consent_off_refusal"]
    casual_after = [r for r in weighted if r.get("subtype") == "casual_uk_concise"]
    assert len(open_after) == 4  # open replay count preserved untouched!
    assert len(consent_after) > len(casual_after)
    assert stats["open_rows_preserved"] == 4
    assert stats["capri_rows_reweighted"] == 20


def test_stage_c_driver_and_export_modelfile_stops_from_v2_config() -> None:
    sys.path.insert(0, str(REPO_ROOT / "train"))
    import export_gguf
    import stage_c_driver

    # Default render_ollama_modelfile stays backward-compatible (no stops)
    mf_v1 = export_gguf.render_ollama_modelfile("capri-sft-v1-q4_k_m.gguf")
    assert "PARAMETER stop" not in mf_v1

    # With v2 stops, Modelfile includes stop <turn|> and <eos> and keeps native renderer
    mf_v2 = export_gguf.render_ollama_modelfile(
        "capri-sft-v2-q4_k_m.gguf",
        stops=["<turn|>", "<eos>"],
    )
    assert 'PARAMETER stop "<turn|>"' in mf_v2
    assert 'PARAMETER stop "<eos>"' in mf_v2
    assert "RENDERER" not in mf_v2
    assert "PARSER" not in mf_v2
    assert "TEMPLATE" not in mf_v2

    # stage_c_driver --config configs/sft_v2.json --dry-run resolves v2 paths, budget, and stops
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "train" / "stage_c_driver.py"),
            "--config",
            str(SFT_V2_CONFIG),
            "--gcs-root",
            "gs://example-bucket/capri-gemma4-e4b",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["run_name"] == "capri-sft-v2"
    assert plan["train_uri"] == "gs://example-bucket/capri-gemma4-e4b/data/stage_B_v2/final/train.jsonl"
    assert plan["val_uri"] == "gs://example-bucket/capri-gemma4-e4b/data/stage_B_v2/final/val.jsonl"
    assert plan["export_gcs_uri"] == "gs://example-bucket/capri-gemma4-e4b/exports/capri-sft-v2"
    assert plan["budget_limit_cu"] == pytest.approx(40.0)
    assert plan["export_reserve_cu"] == pytest.approx(4.0)
    assert plan["export_outtype"] == "bf16"
    assert plan["export_quant"] == "Q4_K_M"
    assert plan["modelfile_stops"] == ["<turn|>", "<eos>"]
    assert plan["resume_from_gcs"] is None


def test_stage_b_v2_manifest_binds_byte_identical_val_and_no_bucket_secret() -> None:
    manifest_p = REPO_ROOT / "manifests" / "stage_B_v2_manifest.json"
    assert manifest_p.is_file(), f"Missing {manifest_p}"
    raw = manifest_p.read_text(encoding="utf-8")
    assert "gs://" not in raw, "Never commit real GCS bucket URIs into git manifest!"

    m = json.loads(raw)
    assert m["stage"] == "stage_B_v2_final"
    assert m["seed"] == 20261210
    assert m["val_byte_identical_to_v1"] is True
    assert m["files"]["val.jsonl"]["sha256"] == V1_VAL_SHA256
    assert m["files"]["val.jsonl"]["lines"] == 160
    assert m["thresholds"]["passed"] is True
    assert m["thresholds"]["observed"]["final_evals_leakage_hits"] == 0
    assert m["thresholds"]["observed"]["final_smoke_overlap_hits"] == 0
    assert m["thresholds"]["observed"]["open_val_records"] == 0
    assert 0.10 <= m["thresholds"]["observed"]["train_open_ratio"] <= 0.15
    assert m["mix"]["counts"]["group_overlap"] == 0
    assert m["mix"]["subtype_breakdown"]["subtypes_missing_from_val"] == []

