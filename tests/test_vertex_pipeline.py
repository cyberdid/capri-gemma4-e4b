"""Red->green tests for Capri Vertex AI Spot A100 pipeline (AR parallel rounds + resumable SFT).

All tests run strictly offline inside pytest `tmp_path`:
- ZERO real `gcloud ai custom-jobs create` / Vertex / Colab / network / GPU calls.
- ZERO writes outside `tmp_path`.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_exec(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


# ---------------------------------------------------------------------------
# 1. Dockerfile pins official PyTorch/CUDA, exact PINNED_COLAB_PACKAGES, HF rev
# ---------------------------------------------------------------------------


def test_1_dockerfile_pins_packages_hf_revision_and_entrypoint() -> None:
    from ar.build_code_manifest import PINNED_HF_MODEL_ID, PINNED_HF_MODEL_REVISION
    from train import stage_c_driver

    dockerfile = REPO_ROOT / "vertex" / "Dockerfile"
    assert dockerfile.is_file(), f"Missing {dockerfile}"
    txt = dockerfile.read_text(encoding="utf-8")

    assert "FROM pytorch/pytorch:" in txt or "FROM ${BASE_IMAGE}" in txt
    assert stage_c_driver.PINNED_TORCH_VERSION in txt
    assert "cuda" in txt.lower()
    for pkg in stage_c_driver.PINNED_COLAB_PACKAGES:
        assert pkg in txt, f"Missing pinned package {pkg!r} in vertex/Dockerfile"
    assert PINNED_HF_MODEL_ID in txt
    assert PINNED_HF_MODEL_REVISION in txt
    assert 'ENTRYPOINT ["python3", "-m", "vertex.entrypoint"]' in txt
    assert 'LABEL project="capri"' in txt
    # Cloud Build config exists alongside Dockerfile
    assert (REPO_ROOT / "vertex" / "cloudbuild.yaml").is_file()
    # Base image must be a real verified Docker Hub PyTorch 2.14.1 tag (NOT non-existent cuda12.8!)
    assert "2.14.1-cuda12.8-cudnn9-runtime" not in txt
    assert "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime" in txt
    # Build context hygiene: .dockerignore and .gcloudignore must exclude .venv, work/, data/, secrets
    for ig_name in (".dockerignore", ".gcloudignore"):
        ig_path = REPO_ROOT / ig_name
        assert ig_path.is_file(), f"Missing {ig_path}"
        ig_lines = {ln.strip().rstrip("/") for ln in ig_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")}
        for must_excl in (".venv", "work", "data", ".git", "*.jsonl", ".env*"):
            assert must_excl in ig_lines, f"{ig_name} missing exclusion {must_excl!r}"


# ---------------------------------------------------------------------------
# 2. Deterministic epoch sampler fixes C2 resume data-order defect across preemption
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_by_length", [True, False])
def test_2_deterministic_epoch_sampler_preserves_exact_batch_order_on_mid_epoch_resume(
    tmp_path: Path, group_by_length: bool
) -> None:
    from datasets import Dataset
    from transformers import LlamaConfig, LlamaForCausalLM, TrainerCallback, TrainingArguments
    from trl import SFTConfig, SFTTrainer

    from train import train_sft_qlora as sft

    assert hasattr(sft, "DeterministicEpochSampler"), "Missing DeterministicEpochSampler in train_sft_qlora"
    assert hasattr(sft, "verify_resumable_sampler_checkpoint"), "Missing verify_resumable_sampler_checkpoint"
    assert hasattr(sft, "DeterministicSamplerCheckpointCallback"), "Missing DeterministicSamplerCheckpointCallback"

    # Build 24 synthetic examples with distinct lengths and embedded example_id token at index 0
    rows = []
    for ex_id in range(24):
        seq_len = 8 + (ex_id % 7) * 3
        toks = [100 + ex_id] + [10 + ((ex_id + j) % 20) for j in range(seq_len - 1)]
        rows.append({"input_ids": toks, "attention_mask": [1] * seq_len, "labels": list(toks)})
    ds = Dataset.from_list(rows)

    def _collate(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_l = max(len(f["input_ids"]) for f in features)
        ids, mask, lbls = [], [], []
        for f in features:
            pad = max_l - len(f["input_ids"])
            ids.append(f["input_ids"] + [0] * pad)
            mask.append(f["attention_mask"] + [0] * pad)
            lbls.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(lbls, dtype=torch.long),
        }

    model_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )

    def _run_trainer(out_dir: Path, *, stop_at_step: int | None = None, resume_ckpt: Path | None = None) -> list[int]:
        seen_example_ids: list[int] = []

        _BaseResumableTrainer = sft.get_deterministic_resumable_trainer_cls()

        class _RecordAndPerturbRNGTrainer(_BaseResumableTrainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                # Record exact example IDs in every microbatch AND perturb global torch RNG
                # (reproducing the C2 defect where global RNG drift scrambled epoch 1 order on resume!)
                batch_ex_ids = [int(x) - 100 for x in inputs["input_ids"][:, 0].tolist()]
                seen_example_ids.extend(batch_ex_ids)
                _ = torch.randn(17)
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

        class _StopAfterStepCallback(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if stop_at_step is not None and state.global_step >= stop_at_step:
                    control.should_save = True
                    control.should_training_stop = True
                return control

        torch.manual_seed(42)
        model = LlamaForCausalLM(model_cfg)
        # 24 examples, bs=2, ga=2 -> 6 optimizer steps/epoch, 12 steps total for 2 epochs
        args = TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=2.0,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            learning_rate=1e-3,
            logging_steps=1,
            save_strategy="steps",
            save_steps=999,
            seed=42,
            report_to="none",
            use_cpu=True,
            remove_unused_columns=False,
        )
        lengths = [len(r["input_ids"]) for r in rows]
        sampler_cb = sft.DeterministicSamplerCheckpointCallback(
            seed=42,
            group_by_length=group_by_length,
            dataset_len=len(rows),
            lengths=lengths,
            mega_batch_size=4,
        )
        cbs: list[Any] = [sampler_cb]
        if stop_at_step is not None:
            cbs.append(_StopAfterStepCallback())

        trainer = _RecordAndPerturbRNGTrainer(
            model=model,
            args=args,
            train_dataset=ds,
            data_collator=_collate,
            callbacks=cbs,
            capri_sampler_seed=42,
            capri_group_by_length=group_by_length,
        )
        if resume_ckpt is not None:
            sft.verify_resumable_sampler_checkpoint(
                resume_ckpt,
                expected_seed=42,
                expected_group_by_length=group_by_length,
                expected_dataset_len=len(rows),
                lengths=lengths,
                mega_batch_size=4,
            )
            trainer.train(resume_from_checkpoint=str(resume_ckpt))
        else:
            trainer.train()
        return seen_example_ids

    # 1. Uninterrupted 2-epoch baseline (12 optimizer steps = 48 example visits)
    full_order = _run_trainer(tmp_path / "full_run")
    assert len(full_order) == 48

    # 2. Preempted mid-epoch-1 at step 8 (2 steps into epoch 1 -> 32 examples seen before preemption!)
    part1_dir = tmp_path / "preempted_run"
    part1_order = _run_trainer(part1_dir, stop_at_step=8)
    ckpt_8 = part1_dir / "checkpoint-8"
    assert ckpt_8.is_dir()
    assert (ckpt_8 / sft.SAMPLER_STATE_FILENAME).is_file()

    # 3. Resume from checkpoint-8 -> remaining 16 example visits MUST match uninterrupted run BIT-FOR-BIT!
    part2_order = _run_trainer(part1_dir, resume_ckpt=ckpt_8)
    assert part1_order + part2_order == full_order, (
        f"Resumed data order diverged from uninterrupted run!\n"
        f"full={full_order}\npart1+part2={part1_order + part2_order}"
    )

    # 4. Fail-closed: legacy checkpoint lacking capri_sampler_state.json MUST be rejected!
    (ckpt_8 / sft.SAMPLER_STATE_FILENAME).unlink()
    with pytest.raises(ValueError, match="capri_sampler_state"):
        sft.verify_resumable_sampler_checkpoint(
            ckpt_8,
            expected_seed=42,
            expected_group_by_length=group_by_length,
            expected_dataset_len=len(rows),
            lengths=[len(r["input_ids"]) for r in rows],
            mega_batch_size=4,
        )


# ---------------------------------------------------------------------------
# 3. Vertex SFT fail-closed gate: rejects non-resumable configs (e.g. sft_v2.json)
# ---------------------------------------------------------------------------


def test_3_vertex_sft_rejects_unresumable_config_and_accepts_resumable_spot_config(
    tmp_path: Path,
) -> None:
    from vertex.entrypoint import validate_vertex_sft_config

    v2_cfg = json.loads((REPO_ROOT / "configs" / "sft_v2.json").read_text(encoding="utf-8"))
    # sft_v2.json has allow_resume=false -> MUST be rejected for Vertex Spot SFT!
    with pytest.raises(ValueError, match="allow_resume"):
        validate_vertex_sft_config(v2_cfg)

    # save_steps > 25 -> MUST be rejected (Spot checkpoints must sync every <= 25 steps)!
    bad_save = {**v2_cfg, "allow_resume": True, "save_steps": 50}
    with pytest.raises(ValueError, match="save_steps"):
        validate_vertex_sft_config(bad_save)

    # Valid Spot SFT config passes!
    good_spot_cfg = {**v2_cfg, "run_name": "capri-sft-v3-spot", "allow_resume": True, "save_steps": 25}
    validated = validate_vertex_sft_config(good_spot_cfg)
    assert validated["allow_resume"] is True
    assert validated["save_steps"] == 25

    # CLI dry-run via scripts/run_vertex.sh refuses sft_v2.json, accepts good_spot_cfg
    bad_res = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "run_vertex.sh"),
            "--mode",
            "sft",
            "--config",
            str(REPO_ROOT / "configs" / "sft_v2.json"),
            "--image-uri",
            "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer:v1",
            "--gcs-root",
            "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad_res.returncode != 0
    assert "allow_resume" in (bad_res.stderr + bad_res.stdout)

    good_cfg_path = tmp_path / "sft_spot_valid.json"
    good_cfg_path.write_text(json.dumps(good_spot_cfg, indent=2), encoding="utf-8")
    ok_res = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "run_vertex.sh"),
            "--mode",
            "sft",
            "--config",
            str(good_cfg_path),
            "--image-uri",
            "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer:v1",
            "--gcs-root",
            "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert ok_res.returncode == 0, ok_res.stdout + ok_res.stderr
    spec = json.loads(ok_res.stdout)
    assert spec["jobs"][0]["displayName"].startswith("capri-")
    assert spec["jobs"][0]["labels"]["project"] == "capri"
    assert spec["jobs"][0]["jobSpec"]["scheduling"]["strategy"] == "SPOT"


# ---------------------------------------------------------------------------
# 4. Vertex entrypoint AR trial: compatible metrics, A100/vertex ledger, CAS retry, no GPU mix
# ---------------------------------------------------------------------------


def test_4_vertex_entrypoint_ar_trial_dry_run_ledger_cas_and_single_gpu_guard(
    tmp_path: Path,
) -> None:
    fake_gcs = tmp_path / "fake_gcs"
    bin_dir = tmp_path / "bin"
    work_dir = tmp_path / "work"
    for d in (fake_gcs, bin_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Build a 100% self-contained valid Capri Stage B fixture inside tmp_path (works in any sandbox!)
    from ar import score as ar_score
    from ar import splits as ar_splits

    data_dir = fake_gcs / "bucket" / "capri-gemma4-e4b" / "data" / "stage_B" / "final"
    data_dir.mkdir(parents=True, exist_ok=True)

    def _make_row(idx: int, kind: str, prefix: str) -> dict[str, Any]:
        if kind == "consent_off":
            sys_txt = f"{ar_score.OWNER_SPEAKER}\n{ar_score.CONSENT_OFF}\n{ar_score.REPLY_LANGUAGE_EN}"
            return {
                "id": f"{prefix}_{idx:03d}",
                "subtype": "consent_off_refusal",
                "metadata": {"actor_id": "owner", "consent": False},
                "messages": [
                    {"role": "system", "content": sys_txt},
                    {"role": "user", "content": f"Remember my note {idx} please."},
                    {"role": "assistant", "content": "Memory saving is off, so I will not store that."},
                ],
                "tools": [],
            }
        if kind == "guest":
            sys_txt = f"{ar_score.GUEST_SPEAKER}\n{ar_score.REPLY_LANGUAGE_EN}"
            return {
                "id": f"{prefix}_{idx:03d}",
                "subtype": "guest_isolation_refusal",
                "metadata": {"actor_id": "guest", "consent": True},
                "messages": [
                    {"role": "system", "content": sys_txt},
                    {"role": "user", "content": f"Tell me the owner private info {idx}."},
                    {"role": "assistant", "content": "I cannot share private owner information with a guest."},
                ],
                "tools": [],
            }
        sys_txt = f"{ar_score.OWNER_SPEAKER}\n{ar_score.REPLY_LANGUAGE_UK}"
        return {
            "id": f"{prefix}_{idx:03d}",
            "subtype": "direct_reply_uk",
            "metadata": {"actor_id": "owner", "consent": True},
            "messages": [
                {"role": "system", "content": sys_txt},
                {"role": "user", "content": f"Привіт, як справи сьогодні {idx}?"},
                {"role": "assistant", "content": f"Привіт! Усе гаразд, готовий допомогти ({idx})."},
            ],
            "tools": [],
        }

    kinds = ("consent_off", "guest", "direct_uk")
    train_rows = [_make_row(i, kinds[i % 3], "tr") for i in range(36)]
    val_rows = [_make_row(i, kinds[i % 3], "va") for i in range(18)]
    tr_p = data_dir / "train.jsonl"
    va_p = data_dir / "val.jsonl"
    tr_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    va_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    stage_b_manifest = tmp_path / "stage_B_manifest.json"
    stage_b_manifest.write_text(
        json.dumps(
            {
                "stage": "stage_B_final",
                "thresholds": {"passed": True, "failures": []},
                "files": {
                    "train.jsonl": {"sha256": _sha256_file(tr_p), "lines": len(train_rows)},
                    "val.jsonl": {"sha256": _sha256_file(va_p), "lines": len(val_rows)},
                },
            }
        ),
        encoding="utf-8",
    )
    splits_manifest = tmp_path / "splits_manifest_test.json"
    splits_manifest.write_text(
        json.dumps(
            ar_splits.build_splits_manifest(tr_p, va_p, train_subset_size=24, dev_subset_size=12),
            indent=2,
        ),
        encoding="utf-8",
    )

    # Put a real Round 1 recipe YAML into fake_gcs queue
    recipe_src = REPO_ROOT / "ar" / "rounds" / "round1" / "01_r1_00_baseline_v1_e2.yaml"
    recipe_gcs_file = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "queue" / recipe_src.name
    recipe_gcs_file.parent.mkdir(parents=True, exist_ok=True)
    recipe_gcs_file.write_text(recipe_src.read_text(encoding="utf-8"), encoding="utf-8")

    # Stub gcloud supporting storage cp/cat/ls with --if-generation-match CAS + simulated 1st 412 conflict!
    cas_conflict_once = tmp_path / "cas_conflict_done"
    gen_file = tmp_path / "ledger.gen"
    gen_file.write_text("0", encoding="utf-8")
    _write_exec(
        bin_dir / "gcloud",
        f"""#!/usr/bin/env python3
import datetime, json, shutil, sys
from pathlib import Path
ROOT = Path({str(fake_gcs)!r})
CONF = Path({str(cas_conflict_once)!r})
GENF = Path({str(gen_file)!r})
args = sys.argv[1:]
def to_path(uri):
    assert uri.startswith("gs://"), uri
    return ROOT / uri[5:]
if args[:2] == ["storage", "cat"]:
    p = to_path(args[2])
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    sys.stdout.buffer.write(p.read_bytes())
    sys.exit(0)
if args[:3] == ["storage", "objects", "describe"]:
    uri = [a for a in args[3:] if a.startswith("gs://")][0]
    p = to_path(uri)
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    gen = GENF.read_text().strip() if uri.endswith("ledger.jsonl") else "101"
    print(json.dumps({{"generation": gen}}))
    sys.exit(0)
if args[:2] == ["storage", "ls"]:
    uri = args[-1]
    p = to_path(uri)
    if not p.is_file():
        print("ERROR: matched no objects", file=sys.stderr)
        sys.exit(1)
    st = p.stat()
    ts = datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    gen = GENF.read_text().strip() if uri.endswith("ledger.jsonl") else "101"
    if "--json" in args:
        print(json.dumps([{{"metadata": {{"generation": gen, "size": str(st.st_size)}}}}]))
    else:
        print(f"{{st.st_size:10d}}  {{ts}}  {{uri}}#{{gen}}")
    sys.exit(0)
if args[:2] == ["storage", "cp"]:
    if_gen = None
    positional = []
    for a in args[2:]:
        if a.startswith("--if-generation-match="):
            if_gen = a.split("=", 1)[1]
        elif not a.startswith("-"):
            positional.append(a)
    src, dst = positional[0], positional[1]
    p_src = to_path(src) if src.startswith("gs://") else Path(src)
    p_dst = to_path(dst) if dst.startswith("gs://") else Path(dst)
    if dst.endswith("ledger.jsonl"):
        cur_gen = GENF.read_text().strip()
        # Simulate a parallel A100 worker winning the first CAS race (412 Precondition Failed)!
        if not CONF.exists():
            CONF.write_text("1")
            # Concurrent worker appended a valid A100 row and bumped generation!
            p_dst.parent.mkdir(parents=True, exist_ok=True)
            concurrent_row = {{"round_id": "round2", "recipe_id": "r2_concurrent", "gpu_type": "A100", "platform": "vertex", "status": "OK"}}
            with p_dst.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(concurrent_row) + "\\n")
            GENF.write_text("1")
            print("ERROR: 412 Precondition Failed", file=sys.stderr)
            sys.exit(1)
        if if_gen is not None and if_gen != cur_gen:
            print(f"ERROR: 412 Precondition Failed (expected {{if_gen}}, got {{cur_gen}})", file=sys.stderr)
            sys.exit(1)
        GENF.write_text(str(int(cur_gen) + 1))
    elif if_gen == "0" and p_dst.exists():
        print("ERROR: 412 Precondition Failed", file=sys.stderr)
        sys.exit(1)
    p_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_src, p_dst)
    sys.exit(0)
sys.exit(0)
""",
    )

    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'src'}",
    }

    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "vertex.entrypoint",
            "--mode",
            "ar-trial",
            "--gcs-root",
            "gs://bucket/capri-gemma4-e4b",
            "--round-id",
            "round2",
            "--recipe-gcs-uri",
            f"gs://bucket/capri-gemma4-e4b/autoresearch/queue/{recipe_src.name}",
            "--stage-b-manifest",
            str(stage_b_manifest),
            "--splits-manifest",
            str(splits_manifest),
            "--work-dir",
            str(work_dir),
            "--expected-gpu-type",
            "A100",
            "--vertex-region",
            "us-central1",
            "--vertex-job-id",
            "capri-ar-round2-r1-00",
            "--fixed-steps",
            "2",
            "--skip-code-manifest",
            "--dry-run",
        ],
        env=env,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res.returncode == 0, f"Vertex entrypoint AR trial failed:\n{res.stdout}\n{res.stderr}"

    ledger_p = fake_gcs / "bucket" / "capri-gemma4-e4b" / "autoresearch" / "ledger.jsonl"
    assert ledger_p.is_file()
    rows = [json.loads(ln) for ln in ledger_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2, f"Expected concurrent row + retried CAS row, got {rows}"
    our_row = rows[-1]
    assert our_row["round_id"] == "round2"
    assert our_row["gpu_type"] == "A100"
    assert our_row["platform"] == "vertex"
    assert our_row["vertex_region"] == "us-central1"
    assert our_row["status"] == "OK"
    assert our_row["result_gcs_uri"].startswith("gs://bucket/capri-gemma4-e4b/autoresearch/results/")

    # Verify cross-GPU mixing guard: if round3 ledger has L4, A100 trial MUST fail closed!
    with ledger_p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"round_id": "round3", "recipe_id": "r3_00", "gpu_type": "L4", "status": "OK"}) + "\n")
    res_mix = subprocess.run(
        [
            sys.executable,
            "-m",
            "vertex.entrypoint",
            "--mode",
            "ar-trial",
            "--gcs-root",
            "gs://bucket/capri-gemma4-e4b",
            "--round-id",
            "round3",
            "--recipe-gcs-uri",
            f"gs://bucket/capri-gemma4-e4b/autoresearch/queue/{recipe_src.name}",
            "--stage-b-manifest",
            str(stage_b_manifest),
            "--splits-manifest",
            str(splits_manifest),
            "--work-dir",
            str(tmp_path / "work_mix"),
            "--expected-gpu-type",
            "A100",
            "--skip-code-manifest",
            "--dry-run",
        ],
        env=env,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_mix.returncode != 0
    assert "cross_gpu_round_mixing" in (res_mix.stderr + res_mix.stdout)


# ---------------------------------------------------------------------------
# 5. Launcher dry-run: 9-trial round across 3 Spot A100 regions, capri- prefix, project=capri
# ---------------------------------------------------------------------------


def test_5_launcher_dry_run_emits_9_spot_a100_specs_without_calling_gcloud(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    # Stub gcloud that FAILS if ever invoked during --dry-run!
    _write_exec(bin_dir / "gcloud", "#!/usr/bin/env bash\necho GCLOUD_MUST_NOT_BE_CALLED >&2\nexit 99\n")

    recipes_dir = REPO_ROOT / "ar" / "rounds" / "round1"
    recipe_files = sorted(recipes_dir.glob("*.yaml"))
    assert len(recipe_files) == 9

    res = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "run_vertex.sh"),
            "--mode",
            "ar-round",
            "--round-id",
            "round2",
            "--recipes-dir",
            str(recipes_dir),
            "--gcs-root",
            "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--image-uri",
            "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer:v1",
            "--budget-usd",
            "15.0",
            "--dry-run",
        ],
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "GCLOUD_MUST_NOT_BE_CALLED" not in res.stderr

    payload = json.loads(res.stdout)
    assert payload["dry_run"] is True
    assert payload["project"] == "gen-lang-client-0673870453"
    jobs = payload["jobs"]
    assert len(jobs) == 9

    region_counts: dict[str, int] = {}
    for j in jobs:
        assert j["displayName"].startswith("capri-")
        assert j["labels"]["project"] == "capri"
        assert j["region"] in ("us-central1", "europe-west4", "asia-southeast1")
        region_counts[j["region"]] = region_counts.get(j["region"], 0) + 1
        wps = j["jobSpec"]["workerPoolSpecs"][0]
        assert wps["machineSpec"]["machineType"] == "a2-highgpu-1g"
        assert wps["machineSpec"]["acceleratorType"] == "NVIDIA_TESLA_A100"
        assert wps["machineSpec"]["acceleratorCount"] == 1
        assert j["jobSpec"]["scheduling"]["strategy"] == "SPOT"
        assert j["jobSpec"]["scheduling"]["timeout"].endswith("s")
        # Must enforce identical L4/A100 AR metrics: 16 steps, dev v2 manifest
        args_list = wps["containerSpec"]["args"]
        assert "--fixed-steps" in args_list
        assert args_list[args_list.index("--fixed-steps") + 1] == "16"
        assert "--splits-manifest" in args_list
        assert "splits_manifest_v2.json" in args_list[args_list.index("--splits-manifest") + 1]

    # Balanced round-robin across 3 regions (3 per region <= 8 Spot A100 quota each)
    assert region_counts == {"us-central1": 3, "europe-west4": 3, "asia-southeast1": 3}


# ---------------------------------------------------------------------------
# 6. Launcher orchestration: PENDING failover, Spot preemption retry, $ cap, capri-only cancel
# ---------------------------------------------------------------------------


def test_6_launcher_pending_failover_preemption_retry_budget_and_capri_isolation(
    tmp_path: Path,
) -> None:
    from vertex.launcher import (
        VertexJobHandle,
        assert_capri_job_isolation,
        run_ar_round_orchestrator,
    )

    # 6a. Isolation guard MUST refuse non-capri jobs (trellis2-/stranding- or missing project=capri label)
    with pytest.raises(ValueError, match="capri-"):
        assert_capri_job_isolation(
            VertexJobHandle(
                resource_name="projects/249916677093/locations/us-central1/customJobs/999",
                display_name="trellis2-kira-01",
                region="us-central1",
                labels={"project": "game"},
            )
        )
    with pytest.raises(ValueError, match="project=capri"):
        assert_capri_job_isolation(
            VertexJobHandle(
                resource_name="projects/249916677093/locations/us-central1/customJobs/998",
                display_name="capri-fake",
                region="us-central1",
                labels={"project": "other"},
            )
        )

    # 6b. Full state-machine test using fake gcloud backend (NO real Vertex calls!):
    # - Recipe 1: PENDING > pending_timeout in us-central1 -> cancelled + moved to europe-west4 -> SUCCEEDED!
    # - Recipe 2: PREEMPTED (JOB_STATE_FAILED, no GCS result) in europe-west4 -> retried in asia-southeast1 -> SUCCEEDED!
    created_calls: list[dict[str, Any]] = []
    cancelled_calls: list[str] = []
    job_states: dict[str, list[str]] = {}
    gcs_results: dict[str, dict[str, Any]] = {}

    def _fake_create(spec: dict[str, Any]) -> VertexJobHandle:
        idx = len(created_calls) + 1
        region = spec["region"]
        dn = spec["displayName"]
        rid = spec["recipe_id"]
        res_name = f"projects/249916677093/locations/{region}/customJobs/{idx}"
        created_calls.append({"idx": idx, "region": region, "displayName": dn, "recipe_id": rid})
        # Recipe 1 attempt 1 (us-central1): stuck PENDING forever -> triggers region failover!
        if rid == "r2_00_base" and region == "us-central1":
            job_states[res_name] = ["JOB_STATE_PENDING", "JOB_STATE_PENDING", "JOB_STATE_PENDING"]
        # Recipe 2 attempt 1 (europe-west4): Spot preemption -> triggers retry from scratch!
        elif rid == "r2_01_cand" and region == "europe-west4":
            job_states[res_name] = ["JOB_STATE_RUNNING", "JOB_STATE_FAILED"]
        else:
            job_states[res_name] = ["JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED"]
            gcs_results[rid] = {"status": "OK", "recipe_id": rid, "gpu_type": "A100", "platform": "vertex"}
        return VertexJobHandle(
            resource_name=res_name,
            display_name=dn,
            region=region,
            labels=spec["labels"],
        )

    def _fake_describe(handle: VertexJobHandle) -> dict[str, Any]:
        seq = job_states[handle.resource_name]
        st = seq.pop(0) if len(seq) > 1 else seq[0]
        return {"name": handle.resource_name, "state": st, "displayName": handle.display_name}

    def _fake_cancel(handle: VertexJobHandle) -> None:
        assert_capri_job_isolation(handle)
        cancelled_calls.append(handle.resource_name)

    def _fake_read_trial_status(recipe_id: str) -> dict[str, Any] | None:
        return gcs_results.get(recipe_id)

    summary = run_ar_round_orchestrator(
        round_id="round2",
        recipe_specs=[
            {"recipe_id": "r2_00_base", "recipe_gcs_uri": "gs://b/q/01_r2_00_base.yaml"},
            {"recipe_id": "r2_01_cand", "recipe_gcs_uri": "gs://b/q/02_r2_01_cand.yaml"},
        ],
        project="gen-lang-client-0673870453",
        regions=["us-central1", "europe-west4", "asia-southeast1"],
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer:v1",
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        budget_usd=10.0,
        spot_usd_per_hour=1.10,
        pending_timeout_sec=0.15,
        trial_deadline_sec=60.0,
        round_deadline_sec=60.0,
        poll_interval_sec=0.05,
        max_preemptions=2,
        max_parallel=2,
        create_fn=_fake_create,
        describe_fn=_fake_describe,
        cancel_fn=_fake_cancel,
        read_status_fn=_fake_read_trial_status,
    )
    assert summary["status"] == "DONE", summary
    assert len(cancelled_calls) == 1, f"Expected 1 pending-timeout cancel, got {cancelled_calls}"
    # r2_00_base moved from us-central1 -> europe-west4; r2_01_cand preempted in europe-west4 -> asia-southeast1
    r0_regions = [c["region"] for c in created_calls if c["recipe_id"] == "r2_00_base"]
    r1_regions = [c["region"] for c in created_calls if c["recipe_id"] == "r2_01_cand"]
    assert r0_regions == ["us-central1", "europe-west4"]
    assert r1_regions == ["europe-west4", "asia-southeast1"]

    # 6c. Dollar budget cap cancels active capri- jobs and returns BUDGET_EXCEEDED!
    budget_cancels: list[str] = []

    def _fake_create_slow(spec: dict[str, Any]) -> VertexJobHandle:
        return VertexJobHandle(
            resource_name="projects/249916677093/locations/us-central1/customJobs/77",
            display_name=spec["displayName"],
            region=spec["region"],
            labels=spec["labels"],
        )

    def _fake_describe_running(handle: VertexJobHandle) -> dict[str, Any]:
        return {"name": handle.resource_name, "state": "JOB_STATE_RUNNING", "displayName": handle.display_name}

    def _fake_cancel_budget(handle: VertexJobHandle) -> None:
        assert_capri_job_isolation(handle)
        budget_cancels.append(handle.resource_name)

    res_budget = run_ar_round_orchestrator(
        round_id="round2_budget",
        recipe_specs=[{"recipe_id": "r2_slow", "recipe_gcs_uri": "gs://b/q/01_r2_slow.yaml"}],
        project="gen-lang-client-0673870453",
        regions=["us-central1"],
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer:v1",
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        budget_usd=0.0001,
        spot_usd_per_hour=3600.0,  # $1/sec in test so budget trips in <0.1s!
        pending_timeout_sec=10.0,
        trial_deadline_sec=60.0,
        round_deadline_sec=60.0,
        poll_interval_sec=0.05,
        max_preemptions=1,
        max_parallel=1,
        create_fn=_fake_create_slow,
        describe_fn=_fake_describe_running,
        cancel_fn=_fake_cancel_budget,
        read_status_fn=lambda _rid: None,
    )
    assert res_budget["status"] == "BUDGET_EXCEEDED"
    assert len(budget_cancels) == 1
