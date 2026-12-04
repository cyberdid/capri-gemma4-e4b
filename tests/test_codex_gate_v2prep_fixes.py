"""Red->green regression tests for all 7 Codex NO-GO items in codex_gate_V2prep.md.

Covers:
1. Launcher (`scripts/run_stage_C.sh`) with ONLY `CAPRI_CONFIG=configs/sft_v2.json` resolves v2
   run_name, data_subdir, manifest, gpu_order, 40 CU cap, 4 CU reserve floor, export path,
   and measured L4 wall timeout BEFORE preflight (while keeping explicit env overrides).
2. Driver (`train/stage_c_driver.py`) in a simulated fresh Colab (config ONLY inside repo tar,
   not on disk) loads & validates v2 config from the uploaded bundle BEFORE resolving paths/settings,
   respects `export_subdir`, keeps non-empty `modelfile_stops`, and fails closed if config missing.
3. No resume for v2 (rejected in launcher, driver, and trainer); budget stop / <2 epochs reports
   `INCOMPLETE` (non-zero) instead of `DONE` and skips export; L4 timeout sized from measured
   throughput (>= 244 * 127s + export).
4. Pinned NF4 QLoRA + `paged_adamw_8bit` on H100/A100/L4 when `pin_qlora_profile=True`, plus
   pinned HF revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` propagated to training & export.
5. Replay quality filters reject Open Assistant / rival AI identity, privacy/data-retention claims,
   broadened Aya continuation prompts (incl. lines 3/84/98/127/197 classes), enforce strict OASST2
   `rank == 0` with no fallback, and preserve upstream `message_id` / `rank` metadata.
6. Ollama importer (`scripts/import_to_ollama.py`) preserves both `<turn|>` and `<eos>` stops via
   `--config configs/sft_v2.json`, `--modelfile <exported>`, or sibling `Modelfile` on CLI `--dry-run`.
7. `dataset_mixer` computes `train_open_ratio` strictly from open rows inside `train_items` even in
   legacy split mode (`open_train_only=False`).
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SFT_V2_CONFIG = REPO_ROOT / "configs" / "sft_v2.json"
RUN_STAGE_C = REPO_ROOT / "scripts" / "run_stage_C.sh"
PINNED_REV = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"


def _make_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _create_repo_tar(tar_path: Path, files: dict[str, str]) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel, content in files.items():
            tmp = tar_path.parent / "_tar_tmp" / rel
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(content, encoding="utf-8")
            tf.add(tmp, arcname=rel)


# ---------------------------------------------------------------------------
# Item 1: Launcher resolves CAPRI_CONFIG=configs/sft_v2.json before preflight
# ---------------------------------------------------------------------------


def test_item1_launcher_resolves_v2_config_before_preflight_and_honors_overrides(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    job_dir = tmp_path / "jobs"
    job_dir.mkdir()

    # Fake repo tar + stage_c_driver + SA key
    _create_repo_tar(job_dir / "capri_repo_C.tar.gz", {"configs/sft_v2.json": SFT_V2_CONFIG.read_text(encoding="utf-8")})
    (job_dir / "stage_c_driver.py").write_text("# stub\n", encoding="utf-8")
    sa_key = tmp_path / "sa-key.json"
    sa_key.write_text("{}", encoding="utf-8")

    # Fake gcloud that records which URIs preflight fetches and returns matching bytes
    manifest_v2 = json.loads((REPO_ROOT / "manifests" / "stage_B_v2_manifest.json").read_text(encoding="utf-8"))
    gcloud_log = tmp_path / "gcloud.log"
    _make_executable(
        bin_dir / "gcloud",
        f"""#!/usr/bin/env bash
echo "$@" >> "{gcloud_log}"
# Fail intentionally after recording preflight URI so we never touch colab
exit 9
""",
    )
    _make_executable(
        bin_dir / "colab",
        """#!/usr/bin/env bash
echo "Current balance: 100.00"
echo "Active assignments: 0"
""",
    )

    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "COLAB_BIN": str(bin_dir / "colab"),
        "CAPRI_SA_KEY": str(sa_key),
        "CAPRI_JOB_DIR": str(job_dir),
        "CAPRI_GCS_ROOT": "gs://example-bucket/capri-gemma4-e4b",
        "CAPRI_CONFIG": "configs/sft_v2.json",
        "CAPRI_PRINT_RESOLVED_CONFIG": "1",
    }
    proc = subprocess.run(
        ["bash", str(RUN_STAGE_C)],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    resolved = json.loads(proc.stdout)
    assert resolved["run_name"] == "capri-sft-v2"
    assert resolved["data_subdir"] == "data/stage_B_v2/final"
    assert resolved["train_gcs_uri"] == "gs://example-bucket/capri-gemma4-e4b/data/stage_B_v2/final/train.jsonl"
    assert resolved["val_gcs_uri"] == "gs://example-bucket/capri-gemma4-e4b/data/stage_B_v2/final/val.jsonl"
    assert resolved["export_gcs_uri"] == "gs://example-bucket/capri-gemma4-e4b/exports/capri-sft-v2"
    assert resolved["stage_b_manifest"].endswith("manifests/stage_B_v2_manifest.json")
    assert resolved["gpu_order"] == ["H100", "A100", "L4"]
    assert resolved["budget_limit_cu"] == pytest.approx(40.0)
    assert resolved["export_reserve_floor_cu"] == pytest.approx(4.0)
    assert resolved["export_reserve_by_gpu"]["H100"] >= 4.0
    assert resolved["export_reserve_by_gpu"]["A100"] >= 4.0
    assert resolved["export_reserve_by_gpu"]["L4"] >= 4.0
    assert resolved["allow_resume"] is False
    # Item 3: L4 timeout must exceed 244 steps * 127 s/step + export (~31,888s)
    assert resolved["wall_timeout_by_gpu"]["L4"] >= 244 * 127 + 900

    # Real preflight (without CAPRI_PRINT_RESOLVED_CONFIG) must query v2 GCS train URI, NEVER v1!
    env_real = {k: v for k, v in env.items() if k != "CAPRI_PRINT_RESOLVED_CONFIG"}
    proc_preflight = subprocess.run(
        ["bash", str(RUN_STAGE_C)],
        env=env_real,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc_preflight.returncode != 0  # fake gcloud exits 9 intentionally
    gcloud_calls = gcloud_log.read_text(encoding="utf-8")
    assert "data/stage_B_v2/final/train.jsonl" in gcloud_calls
    assert "data/stage_B/final/train.jsonl" not in gcloud_calls

    # Explicit env override still wins
    env_override = {**env, "CAPRI_RUN_NAME": "capri-sft-v2-custom", "CAPRI_BUDGET_LIMIT_CU": "50.0"}
    proc2 = subprocess.run(
        ["bash", str(RUN_STAGE_C)],
        env=env_override,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc2.returncode == 0, proc2.stderr
    resolved2 = json.loads(proc2.stdout)
    assert resolved2["run_name"] == "capri-sft-v2-custom"
    assert resolved2["budget_limit_cu"] == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Item 2: Fresh Colab driver loads config from uploaded bundle before any paths
# ---------------------------------------------------------------------------


def test_item2_fresh_colab_driver_loads_v2_config_from_bundle_and_fails_closed(tmp_path: Path) -> None:
    # Simulate fresh Colab: stage_c_driver.py copied standalone into /tmp/.../colab_root
    # with NO repo directory extracted yet — ONLY capri_repo_C.tar.gz exists!
    fresh_dir = tmp_path / "fresh_colab"
    fresh_dir.mkdir()
    driver_copy = fresh_dir / "stage_c_driver.py"
    driver_copy.write_text((REPO_ROOT / "train" / "stage_c_driver.py").read_text(encoding="utf-8"), encoding="utf-8")

    v2_cfg = json.loads(SFT_V2_CONFIG.read_text(encoding="utf-8"))
    v2_cfg["export_subdir"] = "exports/custom-sft-v2-path"
    bundle_tar = fresh_dir / "capri_repo_C.tar.gz"
    _create_repo_tar(bundle_tar, {"configs/sft_v2.json": json.dumps(v2_cfg)})

    proc = subprocess.run(
        [
            sys.executable,
            str(driver_copy),
            "--config",
            "configs/sft_v2.json",
            "--repo-tar",
            str(bundle_tar),
            "--gcs-root",
            "gs://example-bucket/capri-gemma4-e4b",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(fresh_dir),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["run_name"] == "capri-sft-v2"
    assert plan["train_uri"] == "gs://example-bucket/capri-gemma4-e4b/data/stage_B_v2/final/train.jsonl"
    assert plan["val_uri"] == "gs://example-bucket/capri-gemma4-e4b/data/stage_B_v2/final/val.jsonl"
    assert plan["export_gcs_uri"] == "gs://example-bucket/capri-gemma4-e4b/exports/custom-sft-v2-path"
    assert plan["budget_limit_cu"] == pytest.approx(40.0)
    assert plan["export_reserve_cu"] == pytest.approx(4.0)
    assert plan["modelfile_stops"] == ["<turn|>", "<eos>"]
    assert plan["model_revision"] == PINNED_REV
    assert plan["allow_resume"] is False
    assert plan["require_full_epochs_for_export"] is True

    # Missing config must FAIL CLOSED (never silently fall back to v1!)
    proc_missing = subprocess.run(
        [
            sys.executable,
            str(driver_copy),
            "--config",
            "configs/does_not_exist.json",
            "--repo-tar",
            str(bundle_tar),
            "--gcs-root",
            "gs://example-bucket/capri-gemma4-e4b",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(fresh_dir),
    )
    assert proc_missing.returncode != 0


# ---------------------------------------------------------------------------
# Item 3: Reject resume for v2; require 2 full epochs before export success
# ---------------------------------------------------------------------------


def test_item3_reject_resume_and_require_full_epochs_for_v2_export(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "train"))
    import stage_c_driver
    import train_sft_qlora

    # 3a. Launcher rejects resume with configs/sft_v2.json
    job_dir = tmp_path / "jobs"
    job_dir.mkdir()
    (job_dir / "capri_repo_C.tar.gz").write_bytes(b"stub")
    (job_dir / "stage_c_driver.py").write_text("# stub\n", encoding="utf-8")
    sa_key = tmp_path / "sa.json"
    sa_key.write_text("{}", encoding="utf-8")
    proc_launcher = subprocess.run(
        ["bash", str(RUN_STAGE_C)],
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "CAPRI_SA_KEY": str(sa_key),
            "CAPRI_JOB_DIR": str(job_dir),
            "CAPRI_GCS_ROOT": "gs://example-bucket/capri-gemma4-e4b",
            "CAPRI_CONFIG": "configs/sft_v2.json",
            "CAPRI_RESUME_FROM_GCS": "gs://example-bucket/capri-gemma4-e4b/runs/capri-sft-v1/checkpoints/checkpoint-110",
        },
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc_launcher.returncode != 0
    assert "resume" in (proc_launcher.stderr + proc_launcher.stdout).lower()

    # 3b. Driver rejects resume with configs/sft_v2.json
    proc_drv = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "train" / "stage_c_driver.py"),
            "--config",
            str(SFT_V2_CONFIG),
            "--gcs-root",
            "gs://example-bucket/capri-gemma4-e4b",
            "--resume-from-gcs",
            "gs://example-bucket/capri-gemma4-e4b/runs/capri-sft-v1/checkpoints/checkpoint-110",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc_drv.returncode != 0
    assert "resume" in (proc_drv.stderr + proc_drv.stdout).lower()

    # 3c. Trainer rejects resume with configs/sft_v2.json
    with pytest.raises(ValueError, match="resume"):
        train_sft_qlora.parse_args(
            [
                "--config",
                str(SFT_V2_CONFIG),
                "--resume-from-checkpoint",
                "/tmp/checkpoint-110",
                "--dry-run",
            ]
        )

    # 3d. Full-epoch gate marks budget-stopped or <2-epoch run as INCOMPLETE (not DONE)
    ok_incomplete, reason_budget = stage_c_driver.check_full_epochs_completed(
        {
            "graceful_budget_stop_triggered": True,
            "completed_full_epochs": False,
            "completed_epochs": 1.45,
            "global_steps": 177,
            "planned_total_steps": 244,
        },
        required_epochs=2.0,
    )
    assert ok_incomplete is False
    assert "budget" in reason_budget or "incomplete" in reason_budget

    ok_short, reason_short = stage_c_driver.check_full_epochs_completed(
        {
            "graceful_budget_stop_triggered": False,
            "completed_full_epochs": False,
            "completed_epochs": 1.80,
            "global_steps": 220,
            "planned_total_steps": 244,
        },
        required_epochs=2.0,
    )
    assert ok_short is False
    assert reason_short

    ok_full, _ = stage_c_driver.check_full_epochs_completed(
        {
            "graceful_budget_stop_triggered": False,
            "completed_full_epochs": True,
            "completed_epochs": 2.0,
            "global_steps": 244,
            "planned_total_steps": 244,
        },
        required_epochs=2.0,
    )
    assert ok_full is True


# ---------------------------------------------------------------------------
# Item 4: Pinned NF4 QLoRA + paged_adamw_8bit on any GPU + pinned HF revision
# ---------------------------------------------------------------------------


def test_item4_pinned_qlora_profile_on_h100_a100_l4_and_pinned_revision() -> None:
    sys.path.insert(0, str(REPO_ROOT / "train"))
    import export_gguf
    import train_sft_qlora

    cfg = train_sft_qlora.parse_args(["--config", str(SFT_V2_CONFIG), "--dry-run"])
    assert cfg.pin_qlora_profile is True
    assert cfg.model_revision == PINNED_REV
    assert cfg.export_reserve_cu == pytest.approx(4.0)

    for gpu_name, vram in (
        ("NVIDIA H100 80GB HBM3", 80.0),
        ("NVIDIA A100-SXM4-80GB", 80.0),
        ("NVIDIA A100-SXM4-40GB", 40.0),
        ("NVIDIA L4", 22.5),
    ):
        prof = train_sft_qlora.resolve_gpu_training_profile(
            gpu_name,
            vram,
            batch_eff=16,
            pin_qlora_profile=True,
        )
        assert prof["load_in_4bit"] is True, f"{gpu_name} switched off 4-bit!"
        assert prof["optim"] == "paged_adamw_8bit", f"{gpu_name} switched off paged_adamw_8bit!"
        assert prof["batch_size"] * prof["grad_accum"] == 16

    exp_cfg = export_gguf.parse_args(
        [
            "--base-model",
            "google/gemma-4-E4B-it",
            "--model-revision",
            PINNED_REV,
            "--run-name",
            "capri-sft-v2",
            "--modelfile-stop",
            "<turn|>",
            "--modelfile-stop",
            "<eos>",
            "--dry-run",
        ]
    )
    assert exp_cfg.model_revision == PINNED_REV
    assert exp_cfg.modelfile_stops == ("<turn|>", "<eos>")


# ---------------------------------------------------------------------------
# Item 5: Broadened replay quality filters + OASST2 rank=0 only + metadata
# ---------------------------------------------------------------------------


def test_item5_replay_filters_reject_identity_privacy_continuations_and_oasst2_rank_fallback() -> None:
    from capri_ft.open_replay_v2 import (
        extract_oasst2_en_dialogues,
        map_aya_uk_replay_record,
        map_oasst2_en_replay_record,
    )

    # Flagged Aya continuation classes (line 3, line 84, typos, English prefix, lowercase fragment)
    for bad_aya in (
        {
            "language_code": "ukr",
            "inputs": "Продовжи абзац: В 1931 році дебютував у складі збірної Австрії.",
            "targets": "Протягом кар'єри у національній команді провів 31 матч.",
        },
        {
            "language_code": "ukr",
            "inputs": "Завершіть наступне речення: Полковник-лейтенант був засуджений",
            "targets": "до 25 років в'язниці за злочини проти людства.",
        },
        {
            "language_code": "ukr",
            "inputs": "Напмши продовження тексту: Нур Ісса Мір Абдулрахман — футболіст.",
            "targets": "Він виступав на позиції захисника за клуб у чемпіонаті.",
        },
        {
            "language_code": "ukr",
            "inputs": "Write a continuation for this paragraph - «Славія» стала другою.",
            "targets": "Наступного сезону команда повернула чемпіонський титул.",
        },
    ):
        assert map_aya_uk_replay_record(bad_aya) is None, f"Should reject Aya continuation: {bad_aya['inputs']}"

    # Flagged OASST2 identity & privacy/retention classes (lines 98, 127, 190, 197)
    for bad_oasst in (
        {
            "lang": "en",
            "prompt": "introduce yourself",
            "response": "Hello, I am Open Assistant, the open-source artificial intelligence chat assistant.",
        },
        {
            "lang": "en",
            "prompt": "What is the difference between you and Open AI's ChatGPT?",
            "response": "I am Open Assistant developed by Laion AI together with an open source community.",
        },
        {
            "lang": "en",
            "prompt": "As my personal AI assistant, how do you persist my private data?",
            "response": "I do not have access to your private data as it is deleted once the conversation is over.",
        },
        {
            "lang": "en",
            "prompt": "Hi Open Assistant! What is the UTF-8 code point for sharp S?",
            "response": "Yes, the UTF-8 code point for capital sharp S is U+1E9E.",
        },
    ):
        assert map_oasst2_en_replay_record(bad_oasst) is None, f"Should reject OASST2 conflict: {bad_oasst['prompt']}"

    # OASST2 must strictly require rank == 0 (NO fallback to rank=1) and retain message_id & rank
    raw_oasst = [
        {"message_id": "p_only_rank1", "parent_id": None, "role": "prompter", "lang": "en", "text": "Explain what DNS does in one paragraph.", "deleted": False, "review_result": True},
        {"message_id": "a_rank1", "parent_id": "p_only_rank1", "role": "assistant", "lang": "en", "rank": 1, "text": "DNS translates human-readable domain names into IP addresses so browsers can connect to servers.", "deleted": False, "review_result": True},
        {"message_id": "p_good", "parent_id": None, "role": "prompter", "lang": "en", "text": "How does a hash table achieve O(1) lookup?", "deleted": False, "review_result": True},
        {"message_id": "a_rank0", "parent_id": "p_good", "role": "assistant", "lang": "en", "rank": 0, "text": "A hash table computes an array index from each key using a hash function, enabling constant-time average lookup.", "deleted": False, "review_result": True},
    ]
    extracted = list(extract_oasst2_en_dialogues(raw_oasst))
    assert len(extracted) == 1
    assert extracted[0]["upstream_message_ids"] == ["p_good", "a_rank0"]
    assert extracted[0]["upstream_assistant_ranks"] == [0]

    mapped = map_oasst2_en_replay_record(extracted[0])
    assert mapped is not None
    assert mapped["metadata"]["upstream_message_ids"] == ["p_good", "a_rank0"]
    assert mapped["metadata"]["upstream_assistant_ranks"] == [0]


# ---------------------------------------------------------------------------
# Item 6: Ollama import CLI preserves <turn|> and <eos> stops on --dry-run
# ---------------------------------------------------------------------------


def test_item6_ollama_import_cli_preserves_stops_from_config_and_exported_modelfile(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text('{"bos_token":"<bos>","eos_token":"<eos>"}', encoding="utf-8")
    (tok_dir / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")

    # 6a. Via --config configs/sft_v2.json
    proc_cfg = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "import_to_ollama.py"),
            "--gguf",
            str(tmp_path / "capri-sft-v2-q4_k_m.gguf"),
            "--tokenizer-dir",
            str(tok_dir),
            "--tag",
            "sft-v2-q4km",
            "--config",
            str(SFT_V2_CONFIG),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc_cfg.returncode == 0, proc_cfg.stderr
    assert 'PARAMETER stop "<turn|>"' in proc_cfg.stdout
    assert 'PARAMETER stop "<eos>"' in proc_cfg.stdout

    # 6b. Via exported --modelfile
    exported_mf = tmp_path / "Modelfile"
    exported_mf.write_text(
        'FROM ./capri-sft-v2-q4_k_m.gguf\n'
        'PARAMETER num_ctx 8192\n'
        'PARAMETER stop "<turn|>"\n'
        'PARAMETER stop "<eos>"\n',
        encoding="utf-8",
    )
    proc_mf = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "import_to_ollama.py"),
            "--gguf",
            str(tmp_path / "capri-sft-v2-q4_k_m.gguf"),
            "--tokenizer-dir",
            str(tok_dir),
            "--tag",
            "sft-v2-q4km",
            "--modelfile",
            str(exported_mf),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc_mf.returncode == 0, proc_mf.stderr
    assert 'PARAMETER stop "<turn|>"' in proc_mf.stdout
    assert 'PARAMETER stop "<eos>"' in proc_mf.stdout


# ---------------------------------------------------------------------------
# Item 7: dataset_mixer train_open_ratio counts ONLY open rows in train_items
# ---------------------------------------------------------------------------


def test_item7_dataset_mixer_legacy_train_open_ratio_counts_only_train_items(tmp_path: Path) -> None:
    from capri_ft.dataset_mixer import mix_datasets
    from tests.test_sft_v2_prep import _make_capri_row, _make_open_row, _write_jsonl

    capri_rows = [_make_capri_row(i, "casual_uk_concise", f"cg_{i}", lang="uk") for i in range(20)]
    open_rows = [{**_make_open_row(i, lang="uk"), "group_id": f"og_{i}"} for i in range(10)]
    capri_p = tmp_path / "capri.jsonl"
    open_p = tmp_path / "open.jsonl"
    _write_jsonl(capri_p, capri_rows)
    _write_jsonl(open_p, open_rows)

    out_dir = tmp_path / "legacy_mix"
    rep = mix_datasets(
        capri_path=capri_p,
        out_dir=out_dir,
        open_path=open_p,
        max_open_ratio=0.4,
        val_ratio=0.25,
        seed=20261210,
        use_leakage_guard=False,
        open_train_only=False,
    )
    train_rows = [json.loads(ln) for ln in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    open_in_train = sum(1 for r in train_rows if str(r.get("id", "")).startswith("open_"))
    open_in_val = sum(1 for r in val_rows if str(r.get("id", "")).startswith("open_"))
    assert open_in_val > 0, "Test precondition: legacy mode splits some open rows into val"
    expected_train_ratio = round(open_in_train / len(train_rows), 4)
    expected_total_ratio = round((open_in_train + open_in_val) / (len(train_rows) + len(val_rows)), 4)
    assert rep["counts"]["train_open_ratio"] == pytest.approx(expected_train_ratio)
    assert rep["counts"]["actual_open_ratio"] == pytest.approx(expected_total_ratio)
    assert rep["counts"]["open_train_count"] == open_in_train
    assert rep["counts"]["open_val_count"] == open_in_val
