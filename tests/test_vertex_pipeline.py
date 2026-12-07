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


@pytest.fixture(autouse=True)
def _clean_vertex_adc_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate Vertex tests from unrelated Colab driver tests that mutate os.environ."""
    for var in ("CAPRI_SA_KEY_JSON", "CAPRI_SA_KEY_SECRET_REF", "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.delenv(var, raising=False)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_exec(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _mock_valid_trial_status(
    recipe_id: str,
    *,
    status: str = "OK",
    round_id: str = "vx_round2",
    fixed_steps: int = 16,
    recipe_sha256: str = "0" * 64,
    image_digest: str = "sha256:" + "a" * 64,
    **extra: Any,
) -> dict[str, Any]:
    from vertex import launcher as _launcher

    val_sha, dev_sha = _launcher._load_locked_eval_hashes()
    payload: dict[str, Any] = {
        "status": status,
        "round_id": round_id,
        "recipe_id": recipe_id,
        "recipe_file_sha256": recipe_sha256,
        "image_digest": image_digest,
        "fixed_steps": fixed_steps,
        "steps": fixed_steps,
        "scheduler_horizon_matched": True,
        "val_sha256": val_sha,
        "dev_subset_sha256": dev_sha,
        "score_formula_version": "v3",
        "score": 0.78,
        "eval_loss": 0.42,
        "behavior_score": 0.88,
        "gpu_type": "A100",
        "platform": "vertex",
    }
    payload.update(extra)
    return payload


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
    assert 'ENTRYPOINT ["/opt/capri-venv/bin/python", "-m", "vertex.entrypoint"]' in txt
    assert "--system-site-packages /opt/capri-venv" in txt
    assert "/opt/capri-venv/bin/python -m pip install" in txt
    assert "--break-system-packages" not in txt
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
    sa = "capri-vertex-worker@gen-lang-client-0673870453.iam.gserviceaccount.com"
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
            "--service-account",
            sa,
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
            "--service-account",
            sa,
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

    data_dir = fake_gcs / "capri-vertex-0673870453" / "capri-gemma4-e4b" / "data" / "stage_B" / "final"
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
    recipe_gcs_file = fake_gcs / "capri-vertex-0673870453" / "capri-gemma4-e4b" / "autoresearch" / "queue" / recipe_src.name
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
    gen = GENF.read_text().strip() if uri.endswith("vertex_ledger.jsonl") else "101"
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
    gen = GENF.read_text().strip() if uri.endswith("vertex_ledger.jsonl") else "101"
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
    if dst.endswith("vertex_ledger.jsonl"):
        cur_gen = GENF.read_text().strip()
        # Simulate a parallel A100 worker winning the first CAS race (412 Precondition Failed)!
        if not CONF.exists():
            CONF.write_text("1")
            # Concurrent worker appended a valid A100 row and bumped generation!
            p_dst.parent.mkdir(parents=True, exist_ok=True)
            concurrent_row = {{"round_id": "vx_round2", "recipe_id": "r2_concurrent", "gpu_type": "A100", "platform": "vertex", "status": "OK"}}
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
            "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--round-id",
            "vx_round2",
            "--recipe-gcs-uri",
            f"gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/{recipe_src.name}",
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
            "capri-ar-vx_round2-r1-00",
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

    ledger_p = fake_gcs / "capri-vertex-0673870453" / "capri-gemma4-e4b" / "autoresearch" / "vertex_ledger.jsonl"
    assert ledger_p.is_file()
    rows = [json.loads(ln) for ln in ledger_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2, f"Expected concurrent row + retried CAS row, got {rows}"
    our_row = rows[-1]
    assert our_row["round_id"] == "vx_round2"
    assert our_row["gpu_type"] == "A100"
    assert our_row["platform"] == "vertex"
    assert our_row["vertex_region"] == "us-central1"
    assert our_row["status"] == "OK"
    assert our_row["result_gcs_uri"].startswith("gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/results/")

    # Verify cross-GPU mixing guard: if vx_round3 ledger has L4, A100 trial MUST fail closed!
    with ledger_p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"round_id": "vx_round3", "recipe_id": "r3_00", "gpu_type": "L4", "status": "OK"}) + "\n")
    res_mix = subprocess.run(
        [
            sys.executable,
            "-m",
            "vertex.entrypoint",
            "--mode",
            "ar-trial",
            "--gcs-root",
            "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--round-id",
            "vx_round3",
            "--recipe-gcs-uri",
            f"gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/{recipe_src.name}",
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
            "vx_round2",
            "--recipes-dir",
            str(recipes_dir),
            "--gcs-root",
            "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--image-uri",
            "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer:v1",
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
    assert payload["budget_usd"] is None
    assert payload["budget_limit_enforced"] is False
    jobs = payload["jobs"]
    assert len(jobs) == 9

    region_counts: dict[str, int] = {}
    for j in jobs:
        assert j["displayName"].startswith("capri-")
        assert j["labels"]["project"] == "capri"
        assert "serviceAccount" not in j["jobSpec"]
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
        SubmissionRegistry,
        VertexJobHandle,
        assert_capri_job_isolation,
        run_ar_round_orchestrator,
    )

    # 6a. Isolation guard MUST refuse non-capri jobs (trellis2-/stranding- or missing project=capri label)
    with pytest.raises(ValueError, match="capri-|trellis2"):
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
    # - Recipe 1: PENDING > pending_timeout in us-central1 -> cancelled + confirmed terminal -> moved to europe-west4 -> SUCCEEDED!
    # - Recipe 2: PREEMPTED (JOB_STATE_FAILED, no GCS result) in europe-west4 -> retried in asia-southeast1 -> SUCCEEDED!
    reg_6b = SubmissionRegistry(local_path=tmp_path / "reg_6b.jsonl")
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
        if rid == "r2_00_base" and region == "us-central1":
            job_states[res_name] = ["JOB_STATE_PENDING", "JOB_STATE_PENDING", "JOB_STATE_PENDING"]
        elif rid == "r2_01_cand" and region == "europe-west4":
            job_states[res_name] = ["JOB_STATE_RUNNING", "JOB_STATE_FAILED"]
        else:
            job_states[res_name] = ["JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED"]
            gcs_results[rid] = _mock_valid_trial_status(rid, round_id="vx_round2")
        reg_6b.record_intent(
            request_id=spec["request_id"],
            project="gen-lang-client-0673870453",
            region=region,
            display_name=dn,
            labels=spec["labels"],
            mode="ar-trial",
            service_account=spec["jobSpec"].get("serviceAccount", ""),
            reserved_usd=spec["estimated_max_cost_usd"],
            max_runtime_sec=spec["sched_timeout_sec"],
        )
        reg_6b.record_submission(
            resource_name=res_name,
            request_id=spec["request_id"],
            project="gen-lang-client-0673870453",
            region=region,
            display_name=dn,
            labels=spec["labels"],
            mode="ar-trial",
            service_account=spec["jobSpec"].get("serviceAccount", ""),
            reserved_usd=spec["estimated_max_cost_usd"],
            max_runtime_sec=spec["sched_timeout_sec"],
        )
        return VertexJobHandle(
            resource_name=res_name,
            display_name=dn,
            region=region,
            labels=spec["labels"],
        )

    def _fake_describe(handle: VertexJobHandle) -> dict[str, Any]:
        seq = job_states[handle.resource_name]
        st = seq.pop(0) if len(seq) > 1 else seq[0]
        return {"name": handle.resource_name, "state": st, "displayName": handle.display_name, "labels": handle.labels}

    def _fake_cancel(handle: VertexJobHandle) -> None:
        assert_capri_job_isolation(handle)
        cancelled_calls.append(handle.resource_name)
        job_states[handle.resource_name] = ["JOB_STATE_CANCELLED"]

    def _fake_read_trial_status(recipe_id: str) -> dict[str, Any] | None:
        return gcs_results.get(recipe_id)

    summary = run_ar_round_orchestrator(
        round_id="vx_round2",
        recipe_specs=[
            {"recipe_id": "r2_00_base", "recipe_gcs_uri": "gs://capri-vertex-0673870453/capri-gemma4-e4b/q/01_r2_00_base.yaml"},
            {"recipe_id": "r2_01_cand", "recipe_gcs_uri": "gs://capri-vertex-0673870453/capri-gemma4-e4b/q/02_r2_01_cand.yaml"},
        ],
        project="gen-lang-client-0673870453",
        regions=["us-central1", "europe-west4", "asia-southeast1"],
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        budget_usd=10.0,
        spot_usd_per_hour=2.50,
        pending_timeout_sec=0.15,
        trial_deadline_sec=60.0,
        round_deadline_sec=60.0,
        poll_interval_sec=0.05,
        max_preemptions=2,
        max_parallel=2,
        min_comparable_results=2,
        registry=reg_6b,
        colab_ledger_gcs="",
        reserve_round_gpu_fn=lambda **k: None,
        verify_smoke_fn=lambda **k: {"status": "OK"},
        create_fn=_fake_create,
        describe_fn=_fake_describe,
        cancel_fn=_fake_cancel,
        read_status_fn=_fake_read_trial_status,
    )
    assert summary["status"] == "DONE", summary
    assert len(cancelled_calls) == 1, f"Expected 1 pending-timeout cancel, got {cancelled_calls}"
    r0_regions = [c["region"] for c in created_calls if c["recipe_id"] == "r2_00_base"]
    r1_regions = [c["region"] for c in created_calls if c["recipe_id"] == "r2_01_cand"]
    assert r0_regions == ["us-central1", "europe-west4"]
    assert r1_regions == ["europe-west4", "asia-southeast1"]

    # 6c. No $ budget cap stops or blocks jobs (even with tiny advisory budget_usd or omitted budget_usd);
    # API startTime/endTime spend is still computed and reported, and ROUND_TERMINAL is recorded.
    reg_6c = SubmissionRegistry(local_path=tmp_path / "reg_6c.jsonl")
    budget_creates: list[str] = []

    def _create_6c(spec: dict[str, Any]) -> VertexJobHandle:
        rn = f"projects/249916677093/locations/us-central1/customJobs/{len(budget_creates) + 1}"
        budget_creates.append(spec["displayName"])
        reg_6c.record_intent(
            request_id=spec["request_id"], project="gen-lang-client-0673870453", region="us-central1",
            display_name=spec["displayName"], labels=spec["labels"], mode="ar-trial",
            service_account=spec["jobSpec"].get("serviceAccount", ""),
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
        )
        reg_6c.record_submission(
            resource_name=rn, request_id=spec["request_id"], project="gen-lang-client-0673870453", region="us-central1",
            display_name=spec["displayName"], labels=spec["labels"], mode="ar-trial",
            service_account=spec["jobSpec"].get("serviceAccount", ""),
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
        )
        return VertexJobHandle(rn, spec["displayName"], "us-central1", spec["labels"])

    res_budget = run_ar_round_orchestrator(
        round_id="vx_round2_nolimit",
        recipe_specs=[{"recipe_id": "r2_slow", "recipe_gcs_uri": "gs://capri-vertex-0673870453/capri-gemma4-e4b/q/01_r2_slow.yaml"}],
        project="gen-lang-client-0673870453",
        regions=["us-central1"],
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        budget_usd=0.0001,
        spot_usd_per_hour=2.50,
        pending_timeout_sec=10.0,
        trial_deadline_sec=60.0,
        round_deadline_sec=60.0,
        poll_interval_sec=0.02,
        max_preemptions=1,
        max_parallel=1,
        min_comparable_results=1,
        registry=reg_6c,
        colab_ledger_gcs="",
        reserve_round_gpu_fn=lambda **k: None,
        verify_smoke_fn=lambda **k: {"status": "OK"},
        create_fn=_create_6c,
        describe_fn=lambda h: {
            "name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
            "state": "JOB_STATE_SUCCEEDED",
            "startTime": "2026-12-07T08:00:00Z", "endTime": "2026-12-07T08:24:00Z",  # 1440s -> $1.00
        },
        read_status_fn=lambda _rid: _mock_valid_trial_status("r2_slow", round_id="vx_round2_nolimit"),
    )
    assert res_budget["status"] == "DONE"
    assert res_budget["budget_limit_enforced"] is False
    assert res_budget["actual_spent_usd"] == pytest.approx(1.0, abs=1e-4)
    assert len(budget_creates) == 1
    assert "vx_round2_nolimit" in reg_6c.terminal_rounds


# ---------------------------------------------------------------------------
# 7. Fix 1: Live preflight passes require_4bit_override=True (not require_4bit)
# ---------------------------------------------------------------------------


def test_7_live_preflight_calls_use_require_4bit_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect
    from train import stage_c_driver
    from vertex import entrypoint

    real_sig = inspect.signature(stage_c_driver.run_cuda_preflight)
    preflight_calls: list[dict[str, Any]] = []

    def _strict_mock_preflight(*args: Any, **kwargs: Any) -> dict[str, Any]:
        bound = real_sig.bind(*args, **kwargs)
        preflight_calls.append(dict(bound.arguments))
        return {"passed": True, "gpu_name": "NVIDIA A100-SXM4-40GB", "vram_gib": 39.5}

    y_bytes = (REPO_ROOT / "ar" / "rounds" / "round1" / "01_r1_00_baseline_v1_e2.yaml").read_bytes()
    y_sha = hashlib.sha256(y_bytes).hexdigest()

    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", _strict_mock_preflight)
    monkeypatch.setattr(stage_c_driver, "verify_stage_b_dataset_hashes", lambda *a, **k: {})
    monkeypatch.setattr(stage_c_driver, "verify_export_bundle_checksums", lambda *a, **k: {"verified": True})
    monkeypatch.setattr(entrypoint, "verify_full_pinned_snapshot_local", lambda *a, **k: None)
    monkeypatch.setattr(
        entrypoint,
        "_gcloud_cp",
        lambda src, dst, **k: (Path(dst).write_bytes(y_bytes) if str(dst).endswith(".yaml") else Path(dst).write_text("{}\n")) if not str(dst).startswith("gs://") else 0,
    )
    monkeypatch.setattr(entrypoint, "_upload_immutable_artifact", lambda p, u, **k: {"sha256": "0" * 64})
    monkeypatch.setattr(entrypoint, "load_existing_ledger", lambda *a, **k: [])
    monkeypatch.setattr(entrypoint, "append_ledger_entry_cas", lambda entry, **k: {**entry, "trial_index": 1})
    monkeypatch.setattr(entrypoint, "_publish_json_gcs", lambda *a, **k: None)
    monkeypatch.setattr(entrypoint, "load_and_validate_recipe", lambda *a, **k: type("R", (), {
        "recipe_id": "r2_00_base",
        "recipe_hash": "h" * 64,
        "replica_of": None,
        "optimization": type("O", (), {"seed": 42})(),
        "hyperparams_hash_ignoring_seed": lambda self: "b" * 64,
    })())

    fake_model_dir = tmp_path / "hf_snap"
    fake_model_dir.mkdir(parents=True)

    monkeypatch.setattr(entrypoint, "_run_gcloud", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "not found"))

    ar_work = tmp_path / "ar_work"

    # Mock ar subprocess creating trial_result.json in cmd --out-dir
    def _fake_ar_exec(cmd: list[str], **kwargs: Any) -> tuple[int, bool]:
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "trial_result.json").write_text(
            json.dumps({
                "status": "OK",
                "training": {"steps": 16, "fixed_steps": 16, "scheduler_horizon_matched": True},
                "metrics": {"score": 0.77, "disqualified": False, "effective_score": 0.77},
            }),
            encoding="utf-8",
        )
        return 0, False

    monkeypatch.setattr(entrypoint, "_run_cancellable_trial_subprocess", _fake_ar_exec)

    y_bytes = (REPO_ROOT / "ar" / "rounds" / "round1" / "01_r1_00_baseline_v1_e2.yaml").read_bytes()
    y_sha = hashlib.sha256(y_bytes).hexdigest()
    monkeypatch.setattr(entrypoint, "get_gcs_object_generation", lambda *a, **k: "101")

    ar_args = entrypoint.parse_args([
        "--mode", "ar-trial",
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--round-id", "vx_round2",
        "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml",
        "--recipe-sha256", y_sha,
        "--recipe-generation", "101",
        "--splits-manifest", "ar/splits_manifest_v2.json",
        "--fixed-steps", "16",
        "--base-model", str(fake_model_dir),
        "--work-dir", str(ar_work),
        "--skip-code-manifest",
    ])
    assert entrypoint.run_vertex_ar_trial(ar_args) == 0
    assert preflight_calls[-1].get("require_4bit_override") is True

    # SFT live branch
    sft_work = tmp_path / "sft_work"
    v2_cfg = json.loads((REPO_ROOT / "configs" / "sft_v2.json").read_text(encoding="utf-8"))
    spot_cfg_p = tmp_path / "spot_sft.json"
    spot_cfg_p.write_text(json.dumps({**v2_cfg, "run_name": "capri-sft-v3", "allow_resume": True, "save_steps": 25, "eval_steps": 25}), encoding="utf-8")
    monkeypatch.setattr(entrypoint, "restore_latest_complete_sft_checkpoint", lambda *a, **k: (None, None))
    monkeypatch.setattr(stage_c_driver, "verify_best_checkpoint_for_export", lambda *a, **k: None)

    def _fake_subproc_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "train_sft_qlora.py" in " ".join(cmd):
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            final_dir = out_dir / "final_adapter"
            final_dir.mkdir(parents=True, exist_ok=True)
            best_dir = out_dir / "checkpoint-25"
            best_dir.mkdir(parents=True, exist_ok=True)
            (final_dir / "training_manifest.json").write_text(
                json.dumps({
                    "base_model": "google/gemma-4-E4B-it",
                    "completed_full_epochs": True,
                    "completed_epochs": 2.0,
                    "best_model_checkpoint": str(best_dir),
                    "best_eval_loss": 0.38,
                }),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_subproc_run)
    sft_args = entrypoint.parse_args([
        "--mode", "sft",
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--config", str(spot_cfg_p),
        "--base-model", str(fake_model_dir),
        "--work-dir", str(sft_work),
        "--skip-code-manifest",
    ])
    assert entrypoint.run_vertex_sft(sft_args) == 0
    assert preflight_calls[-1].get("require_4bit_override") is True


# ---------------------------------------------------------------------------
# 8. Fix 2: Strict workload isolation, registry-bound RPC, Variant A allowlist
# ---------------------------------------------------------------------------


def test_8_workload_isolation_registry_api_recheck_and_variant_a_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import entrypoint, launcher

    reg = launcher.SubmissionRegistry(local_path=tmp_path / "reg.jsonl")
    spoofed_unregistered_handle = launcher.VertexJobHandle(
        resource_name="projects/249916677093/locations/us-central1/customJobs/9999999",
        display_name="capri-spoofed-game-job",
        region="us-central1",
        labels={"project": "capri"},
    )
    called_subproc: list[list[str]] = []
    monkeypatch.setattr(launcher.subprocess, "run", lambda cmd, **k: (called_subproc.append(cmd), subprocess.CompletedProcess(cmd, 0, "{}", ""))[1])

    # Unregistered job ID MUST be rejected BEFORE any gcloud subprocess runs!
    with pytest.raises(ValueError, match="SubmissionRegistry|registry"):
        launcher.gcloud_describe_custom_job(spoofed_unregistered_handle, project=launcher.DEFAULT_GCP_PROJECT, registry=reg)
    with pytest.raises(ValueError, match="SubmissionRegistry|registry"):
        launcher.gcloud_cancel_custom_job(spoofed_unregistered_handle, project=launcher.DEFAULT_GCP_PROJECT, registry=reg)
    assert called_subproc == []

    # Even if an ID was in registry, live API describe returning trellis2- or missing project=capri MUST block cancel!
    owned_handle = launcher.VertexJobHandle(
        resource_name="projects/249916677093/locations/us-central1/customJobs/12345",
        display_name="capri-ar-vx_round2-r1-a1",
        region="us-central1",
        labels={"project": "capri"},
    )
    reg.record_intent(
        request_id="req-t8",
        project=launcher.DEFAULT_GCP_PROJECT,
        region="us-central1",
        display_name=owned_handle.display_name,
        labels=owned_handle.labels,
        mode="ar-trial",
        service_account=launcher.DEFAULT_WORKER_SERVICE_ACCOUNT,
        reserved_usd=2.5,
        max_runtime_sec=3600,
    )
    reg.record_submission(
        resource_name=owned_handle.resource_name,
        request_id="req-t8",
        project=launcher.DEFAULT_GCP_PROJECT,
        region="us-central1",
        display_name=owned_handle.display_name,
        labels=owned_handle.labels,
        mode="ar-trial",
        service_account=launcher.DEFAULT_WORKER_SERVICE_ACCOUNT,
    )

    cancel_rpc_called = {"hit": False}

    def _mock_gcloud_live_tampered(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "list" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps([{
                    "name": owned_handle.resource_name,
                    "displayName": "trellis2-hijacked",
                    "labels": {"project": "game", "capri_request_id": "req-t8"},
                    "state": "JOB_STATE_RUNNING",
                }]),
                "",
            )
        if "describe" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps({
                    "name": owned_handle.resource_name,
                    "displayName": "trellis2-hijacked",
                    "labels": {"project": "game"},
                    "state": "JOB_STATE_RUNNING",
                }),
                "",
            )
        if "cancel" in cmd:
            cancel_rpc_called["hit"] = True
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(launcher, "_get_gcp_access_token", lambda: "tok-t8")
    import io as _io_t8

    class _RespT8(_io_t8.BytesIO):
        def __enter__(self) -> "_RespT8":
            return self
        def __exit__(self, *a: Any) -> None:
            return None

    monkeypatch.setattr(
        launcher.urllib.request,
        "urlopen",
        lambda req, **_k: _RespT8(
            json.dumps({
                "customJobs": [{
                    "name": owned_handle.resource_name,
                    "displayName": "trellis2-hijacked",
                    "labels": {"project": "game", "capri_request_id": "req-t8"},
                    "state": "JOB_STATE_RUNNING",
                }]
            }).encode("utf-8")
        ),
    )
    monkeypatch.setattr(launcher.subprocess, "run", _mock_gcloud_live_tampered)
    with pytest.raises(ValueError, match="capri-|trellis2"):
        launcher.gcloud_cancel_custom_job(owned_handle, project=launcher.DEFAULT_GCP_PROJECT, registry=reg)
    assert cancel_rpc_called["hit"] is False

    # Variant A: --sa-key-secret removed from launcher, --sa-key-file removed from entrypoint
    with pytest.raises(SystemExit):
        launcher.parse_args(["--mode", "sft", "--image-uri", "img", "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b", "--sa-key-secret", "sec"])
    with pytest.raises(SystemExit):
        entrypoint.parse_args(["--mode", "sft", "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b", "--sa-key-file", "/tmp/k.json"])

    # Arbitrary storage bucket MUST be rejected (both launcher & entrypoint)
    for bad_uri in (
        "gs://oe-colab-scale-0903767759/capri-gemma4-e4b",
        "gs://trellis2-assets/foo",
        "gs://random-bucket/capri",
    ):
        with pytest.raises(ValueError, match="allowlist|capri-vertex-0673870453|trellis2"):
            launcher.validate_capri_gcs_uri(bad_uri)
        with pytest.raises(ValueError, match="allowlist|capri-vertex-0673870453|trellis2"):
            entrypoint.validate_capri_gcs_uri(bad_uri)
    with pytest.raises(ValueError, match="gen-lang-client-0673870453"):
        launcher.assert_approved_project("other-gcp-project")
    monkeypatch.setenv("CAPRI_SA_KEY_JSON", "{}")
    with pytest.raises(RuntimeError, match="keyless ADC"):
        entrypoint.assert_keyless_adc_env()
    monkeypatch.delenv("CAPRI_SA_KEY_JSON", raising=False)


# ---------------------------------------------------------------------------
# 9. Fix 3: Worst-case budget reservation, terminal-state wait before failover, cleanup
# ---------------------------------------------------------------------------


def test_9_budget_reservation_terminal_before_failover_and_cleanup(tmp_path: Path) -> None:
    from vertex import launcher

    assert launcher.DEFAULT_SPOT_A100_USD_PER_HOUR >= 2.50

    # 9a. Even when worst-case cost exceeds advisory budget_usd (or budget_usd=None), submission proceeds ("no $ limit")!
    reg_9a = launcher.SubmissionRegistry(local_path=tmp_path / "reg1.jsonl")
    creates_no_budget_block: list[Any] = []

    def _create_9a(spec: dict[str, Any]) -> launcher.VertexJobHandle:
        rn = f"projects/249916677093/locations/us-central1/customJobs/{len(creates_no_budget_block) + 10}"
        creates_no_budget_block.append(spec)
        reg_9a.record_intent(
            request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=spec["displayName"], labels=spec["labels"], mode="ar-trial",
            service_account=spec["jobSpec"].get("serviceAccount", ""),
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
        )
        reg_9a.record_submission(
            resource_name=rn, request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=spec["displayName"], labels=spec["labels"], mode="ar-trial",
            service_account=spec["jobSpec"].get("serviceAccount", ""),
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
        )
        return launcher.VertexJobHandle(rn, spec["displayName"], "us-central1", spec["labels"])

    res_no_block = launcher.run_ar_round_orchestrator(
        round_id="vx_round2",
        recipe_specs=[{"recipe_id": "r2_00", "recipe_gcs_uri": "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml"}],
        project=launcher.DEFAULT_GCP_PROJECT,
        regions=["us-central1"],
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        budget_usd=None,
        spot_usd_per_hour=2.50,
        trial_deadline_sec=3600.0,
        poll_interval_sec=0.01,
        min_comparable_results=1,
        registry=reg_9a,
        colab_ledger_gcs="",
        reserve_round_gpu_fn=lambda **k: None,
        verify_smoke_fn=lambda **k: {"status": "OK"},
        create_fn=_create_9a,
        describe_fn=lambda h: {
            "name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
            "state": "JOB_STATE_SUCCEEDED", "startTime": "2026-12-07T08:00:00Z", "endTime": "2026-12-07T09:00:00Z",
        },
        read_status_fn=lambda _rid: _mock_valid_trial_status("r2_00", round_id="vx_round2"),
    )
    assert res_no_block["status"] == "DONE"
    assert res_no_block["actual_spent_usd"] == pytest.approx(2.50, abs=1e-4)
    assert len(creates_no_budget_block) == 1

    # Also test live AR fixed_steps lock
    from vertex import entrypoint as _ep
    with pytest.raises(ValueError, match="fixed_steps=16"):
        _ep.run_vertex_ar_trial(
            _ep.parse_args([
                "--mode", "ar-trial",
                "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
                "--round-id", "vx_round2",
                "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml",
                "--fixed-steps", "4",
                "--skip-code-manifest",
            ])
        )

    # 9b. Failover MUST NOT submit attempt 2 until cancelled attempt 1 reaches terminal state!
    events: list[tuple[str, str]] = []
    states: dict[str, list[str]] = {}
    reg = launcher.SubmissionRegistry(local_path=tmp_path / "reg2.jsonl")

    def _create(spec: dict[str, Any]) -> launcher.VertexJobHandle:
        idx = len([e for e in events if e[0] == "CREATE"]) + 1
        rn = f"projects/249916677093/locations/{spec['region']}/customJobs/{idx}"
        events.append(("CREATE", f"{spec['region']}:{rn}"))
        if idx == 1:
            states[rn] = ["JOB_STATE_PENDING", "JOB_STATE_PENDING"]
        else:
            states[rn] = ["JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED"]
        h = launcher.VertexJobHandle(rn, spec["displayName"], spec["region"], spec["labels"])
        reg.record_intent(
            request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region=spec["region"],
            display_name=spec["displayName"], labels=spec["labels"], mode="ar-trial",
            service_account=spec["jobSpec"].get("serviceAccount", ""),
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
        )
        reg.record_submission(
            resource_name=rn, request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region=spec["region"],
            display_name=spec["displayName"], labels=spec["labels"], mode="ar-trial",
            service_account=spec["jobSpec"].get("serviceAccount", ""),
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
        )
        return h

    def _describe(h: launcher.VertexJobHandle) -> dict[str, Any]:
        seq = states[h.resource_name]
        st = seq.pop(0) if len(seq) > 1 else seq[0]
        events.append(("DESCRIBE", f"{h.resource_name}:{st}"))
        return {"name": h.resource_name, "displayName": h.display_name, "labels": h.labels, "state": st}

    def _cancel(h: launcher.VertexJobHandle) -> None:
        events.append(("CANCEL", h.resource_name))
        states[h.resource_name] = ["JOB_STATE_CANCELLING", "JOB_STATE_CANCELLING", "JOB_STATE_CANCELLED"]

    summary = launcher.run_ar_round_orchestrator(
        round_id="vx_round2",
        recipe_specs=[{"recipe_id": "r2_00", "recipe_gcs_uri": "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml"}],
        project=launcher.DEFAULT_GCP_PROJECT,
        regions=["us-central1", "europe-west4"],
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        budget_usd=10.0,
        spot_usd_per_hour=2.50,
        pending_timeout_sec=0.05,
        trial_deadline_sec=60.0,
        round_deadline_sec=20.0,
        poll_interval_sec=0.02,
        max_preemptions=2,
        min_comparable_results=1,
        registry=reg,
        colab_ledger_gcs="",
        reserve_round_gpu_fn=lambda **k: None,
        verify_smoke_fn=lambda **k: {"status": "OK"},
        create_fn=_create,
        describe_fn=_describe,
        cancel_fn=_cancel,
        read_status_fn=lambda _rid: _mock_valid_trial_status("r2_00", round_id="vx_round2"),
    )
    assert summary["status"] == "DONE"
    idx_cancelled = next(i for i, e in enumerate(events) if e == ("DESCRIBE", "projects/249916677093/locations/us-central1/customJobs/1:JOB_STATE_CANCELLED"))
    idx_create2 = next(i for i, e in enumerate(events) if e[0] == "CREATE" and "europe-west4" in e[1])
    assert idx_cancelled < idx_create2

    # 9c. --cleanup cancels lingering non-terminal owned jobs and ignores already-terminal ones
    reg_clean = launcher.SubmissionRegistry(local_path=tmp_path / "reg_clean.jsonl")
    live_rn = "projects/249916677093/locations/us-central1/customJobs/888"
    reg_clean.record_intent(
        request_id="req-clean", project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name="capri-ar-vx_round2-r1-a1", labels={"project": "capri", "capri_request_id": "req-clean"},
        mode="ar-trial", service_account=launcher.DEFAULT_WORKER_SERVICE_ACCOUNT, reserved_usd=2.5, max_runtime_sec=3600,
    )
    reg_clean.record_submission(
        resource_name=live_rn, request_id="req-clean", project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name="capri-ar-vx_round2-r1-a1", labels={"project": "capri", "capri_request_id": "req-clean"},
        mode="ar-trial", service_account=launcher.DEFAULT_WORKER_SERVICE_ACCOUNT,
    )
    cleaned: list[str] = []
    clean_states = {live_rn: ["JOB_STATE_RUNNING", "JOB_STATE_CANCELLED"]}
    clean_out = launcher.run_cleanup(
        project=launcher.DEFAULT_GCP_PROJECT,
        registry=reg_clean,
        describe_fn=lambda h: {"name": h.resource_name, "displayName": h.display_name, "labels": h.labels, "state": clean_states[h.resource_name].pop(0) if len(clean_states[h.resource_name]) > 1 else clean_states[h.resource_name][0]},
        cancel_fn=lambda h: cleaned.append(h.resource_name),
        poll_interval_sec=0.01,
    )
    assert cleaned == [live_rn]
    assert clean_out["cancelled_count"] == 1


# ---------------------------------------------------------------------------
# 10. Fix 4: Idempotent trial_key CAS ledger, YAML-only recipe IDs, SIGTERM PG kill
# ---------------------------------------------------------------------------


def test_10_idempotent_trial_key_yaml_recipe_ids_and_sigterm_pg_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import entrypoint, launcher

    # 10a. Lost ACK on first CAS commit MUST NOT append duplicate row on retry!
    remote_ledger: list[dict[str, Any]] = []
    gen = {"v": 0}
    lost_ack = {"triggered": False}

    def _get_gen(uri: str, **k: Any) -> str:
        return str(gen["v"])

    def _load_ledger(uri: str, local_p: Path) -> list[dict[str, Any]]:
        return [dict(r) for r in remote_ledger]

    def _gcloud_cp(src: str, dst: str, if_generation_match: str | None = None, **k: Any) -> int:
        if dst.endswith("vertex_ledger.jsonl"):
            assert if_generation_match == str(gen["v"])
            rows = [json.loads(ln) for ln in Path(src).read_text(encoding="utf-8").splitlines() if ln.strip()]
            remote_ledger[:] = rows
            gen["v"] += 1
            if not lost_ack["triggered"]:
                lost_ack["triggered"] = True
                raise entrypoint.GCSRPCError("412 Precondition Failed (simulated lost ACK after commit)")
        return 0

    monkeypatch.setattr(entrypoint, "get_gcs_object_generation", _get_gen)
    monkeypatch.setattr(entrypoint, "load_existing_ledger", _load_ledger)
    monkeypatch.setattr(entrypoint, "_gcloud_cp", _gcloud_cp)

    row = entrypoint.append_ledger_entry_cas(
        {"round_id": "vx_round2", "recipe_id": "r2_00", "trial_key": "vx_round2:r2_00:a1", "gpu_type": "A100", "status": "OK"},
        local_ledger=tmp_path / "vertex_ledger.jsonl",
        ledger_gcs="gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/vertex_ledger.jsonl",
        round_id="vx_round2",
        gpu_type="A100",
    )
    assert row["trial_key"] == "vx_round2:r2_00:a1"
    assert len(remote_ledger) == 1, f"Duplicate ledger append on lost ACK: {remote_ledger}"

    # Pre-run crash reconciliation: if ledger already committed vx_round2/r1_00_baseline_v1_e2 OK
    # with matching provenance/horizon/eval hashes/image digest, worker reconciles status.json
    # and exits 0 WITHOUT launching ar.run_trial subprocess!
    from ar.recipe_schema import load_and_validate_recipe
    y1_path = REPO_ROOT / "ar" / "rounds" / "round1" / "01_r1_00_baseline_v1_e2.yaml"
    y1_txt = y1_path.read_text(encoding="utf-8")
    y1_sha = hashlib.sha256(y1_txt.encode("utf-8")).hexdigest()
    y1_recipe = load_and_validate_recipe(y1_path)
    val_sha_10, dev_sha_10 = launcher._load_locked_eval_hashes()
    img_dig_10 = "sha256:" + "a" * 64
    published_rec: list[dict[str, Any]] = []
    with monkeypatch.context() as mp:
        mp.setenv("CAPRI_IMAGE_DIGEST", img_dig_10)
        mp.setattr(
            entrypoint,
            "load_existing_ledger",
            lambda *a, **k: [{
                "round_id": "vx_round2",
                "recipe_id": "r1_00_baseline_v1_e2",
                "recipe_file_sha256": y1_sha,
                "recipe_hash": y1_recipe.recipe_hash,
                "image_digest": img_dig_10,
                "fixed_steps": 16,
                "steps": 16,
                "scheduler_horizon_matched": True,
                "val_sha256": val_sha_10,
                "dev_subset_sha256": dev_sha_10,
                "score_formula_version": "v3",
                "trial_key": "vx_round2:r1_00_baseline_v1_e2:a1",
                "trial_index": 3,
                "attempt_id": "prev_attempt",
                "gpu_type": "A100",
                "status": "OK",
                "score": 0.76,
                "eval_loss": 0.44,
                "behavior_score": 0.85,
                "result_gcs_uri": "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/results/prev/trial_result.json",
            }],
        )
        mp.setattr(entrypoint, "_run_gcloud", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "not found"))
        mp.setattr(entrypoint, "_gcloud_cp", lambda src, dst, **k: Path(dst).write_text(y1_txt, encoding="utf-8") if not str(dst).startswith("gs://") else 0)
        mp.setattr(entrypoint, "_publish_json_gcs", lambda payload, uri, **k: published_rec.append(payload))
        mp.setattr(
            entrypoint,
            "_run_cancellable_trial_subprocess",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("Must NOT run trial when already committed in ledger!")),
        )
        rc_reconcile = entrypoint.run_vertex_ar_trial(
            entrypoint.parse_args([
                "--mode", "ar-trial",
                "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
                "--round-id", "vx_round2",
                "--attempt-num", "2",
                "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml",
                "--work-dir", str(tmp_path / "reconcile_work"),
                "--dry-run",
                "--skip-code-manifest",
            ])
        )
    assert rc_reconcile == 0
    assert len(published_rec) == 1 and published_rec[0]["reconciled"] is True and published_rec[0]["trial_index"] == 3

    # 10b. Launcher derives recipe_id ONLY from YAML and rejects duplicates!
    y1 = (REPO_ROOT / "ar" / "rounds" / "round1" / "01_r1_00_baseline_v1_e2.yaml").read_text(encoding="utf-8")
    specs = launcher._collect_ar_recipe_specs(
        launcher.parse_args([
            "--mode", "ar-round",
            "--image-uri", "img",
            "--service-account", launcher.DEFAULT_WORKER_SERVICE_ACCOUNT,
            "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/99_wrong_stem.yaml",
        ]),
        read_gcs_text_fn=lambda _u: y1,
    )
    assert specs[0]["recipe_id"] == "r1_00_baseline_v1_e2"  # from YAML, NOT "99_wrong_stem"!

    dup_dir = tmp_path / "dup_recipes"
    dup_dir.mkdir()
    (dup_dir / "01_a.yaml").write_text(y1, encoding="utf-8")
    (dup_dir / "02_b.yaml").write_text(y1, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate recipe_id"):
        launcher._collect_ar_recipe_specs(
            launcher.parse_args([
                "--mode", "ar-round",
                "--image-uri", "img",
                "--service-account", launcher.DEFAULT_WORKER_SERVICE_ACCOUNT,
                "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
                "--recipes-dir", str(dup_dir),
            ])
        )

    # 10c. SIGTERM abort kills BOTH child AND grandchild process group promptly!
    import threading

    child_pid_file = tmp_path / "child.pid"
    grand_pid_file = tmp_path / "grand.pid"
    abort_ev = threading.Event()
    child_code = f"""
import os, subprocess, sys, time
from pathlib import Path
Path({str(child_pid_file)!r}).write_text(str(os.getpid()))
g = subprocess.Popen([sys.executable, "-c", "import os, time; from pathlib import Path; Path({str(grand_pid_file)!r}).write_text(str(os.getpid())); time.sleep(60)"])
time.sleep(60)
"""
    t = threading.Timer(0.6, abort_ev.set)
    t.start()
    t0 = time.monotonic()
    rc, killed = entrypoint._run_cancellable_trial_subprocess(
        [sys.executable, "-c", child_code],
        cwd=tmp_path,
        env=os.environ.copy(),
        trial_log_path=tmp_path / "trial.log",
        timeout_sec=30.0,
        abort_event=abort_ev,
    )
    dt = time.monotonic() - t0
    t.cancel()
    assert dt < 4.0, f"Process group kill took too long: {dt:.2f}s"
    assert rc != 0
    time.sleep(0.2)
    for pid_f in (child_pid_file, grand_pid_file):
        if pid_f.is_file():
            pid = int(pid_f.read_text())
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)


# ---------------------------------------------------------------------------
# 11. Fix 5: AR profile lock (no CLI overrides) + cross-ledger GPU reservation
# ---------------------------------------------------------------------------


def test_11_ar_profile_locked_and_cross_ledger_gpu_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import entrypoint, launcher

    # CLI must refuse --fixed-steps and --splits-manifest overrides on launcher
    for flag in (["--fixed-steps", "4"], ["--splits-manifest", "custom.json"]):
        with pytest.raises(SystemExit):
            launcher.parse_args([
                "--mode", "ar-round",
                "--image-uri", "img",
                "--service-account", launcher.DEFAULT_WORKER_SERVICE_ACCOUNT,
                "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
                "--recipes-dir", str(REPO_ROOT / "ar" / "rounds" / "round1"),
                *flag,
            ])

    # Cross-ledger guard: Colab ledger has L4 for vx_round2 -> Vertex launcher MUST refuse BEFORE submit!
    created: list[Any] = []
    with pytest.raises(RuntimeError, match="cross_gpu_round_mixing"):
        launcher.run_ar_round_orchestrator(
            round_id="vx_round2",
            recipe_specs=[{"recipe_id": "r2_00", "recipe_gcs_uri": "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml"}],
            project=launcher.DEFAULT_GCP_PROJECT,
            regions=["us-central1"],
            image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
            gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
            colab_ledger_gcs="gs://oe-colab-scale-0903767759/capri-gemma4-e4b/autoresearch/ledger.jsonl",
            load_ledger_fn=lambda uri, _p: [{"round_id": "vx_round2", "gpu_type": "L4", "status": "OK"}] if "oe-colab-scale" in uri else [],
            verify_smoke_fn=lambda **k: {"status": "OK"},
            registry=launcher.SubmissionRegistry(local_path=tmp_path / "reg.jsonl"),
            create_fn=lambda s: created.append(s),  # type: ignore[arg-type]
        )
    assert created == []


# ---------------------------------------------------------------------------
# 12. Fix 6: Opt-in deterministic sampler keeps Colab sft_v2 sample order identical
# ---------------------------------------------------------------------------


def test_12_sft_v2_sample_order_identical_to_origin_v2_unless_opt_in() -> None:
    from transformers import Trainer, TrainingArguments
    from transformers.trainer_pt_utils import LengthGroupedSampler
    from train import train_sft_qlora as sft

    v2_cfg_data = json.loads((REPO_ROOT / "configs" / "sft_v2.json").read_text(encoding="utf-8"))
    v2_cfg = sft.parse_args(["--config", str(REPO_ROOT / "configs" / "sft_v2.json"), "--train-file", "t.jsonl"])
    assert v2_cfg.allow_resume is False
    assert v2_cfg.require_deterministic_resume is False

    trainer_cls_v2, enable_cb_v2 = sft.select_sft_trainer_cls_and_sampler_opt_in(
        base_trainer_cls=Trainer,
        cfg=v2_cfg,
        use_custom_length_sampler=True,
    )
    assert enable_cb_v2 is False

    # Compare epoch 0 + epoch 1 sampler index order byte-for-byte vs origin/v2 LengthGroupedSampler!
    lengths = [12, 45, 19, 88, 33, 27, 64, 15, 51, 39, 73, 22]
    ds = [{"input_ids": [1] * L} for L in lengths]
    args = TrainingArguments(output_dir="/tmp/noop", per_device_train_batch_size=2, gradient_accumulation_steps=2, seed=42, use_cpu=True)

    torch.manual_seed(42)
    origin_s = LengthGroupedSampler(4, dataset=ds, lengths=lengths)
    origin_ep0 = list(iter(origin_s))
    origin_ep1 = list(iter(origin_s))

    torch.manual_seed(42)
    v2_trainer = trainer_cls_v2(model=torch.nn.Linear(2, 2), args=args, train_dataset=ds)
    got_s = v2_trainer._get_train_sampler(ds)
    got_ep0 = list(iter(got_s))
    got_ep1 = list(iter(got_s))

    assert got_ep0 == origin_ep0
    assert got_ep1 == origin_ep1

    # Opt-in Spot SFT DOES enable deterministic sampler + callback
    spot_cfg = sft.SFTTrainConfig(**{**v2_cfg.__dict__, "allow_resume": True, "require_deterministic_resume": True})
    trainer_cls_spot, enable_cb_spot = sft.select_sft_trainer_cls_and_sampler_opt_in(
        base_trainer_cls=Trainer,
        cfg=spot_cfg,
        use_custom_length_sampler=True,
    )
    assert enable_cb_spot is True
    assert trainer_cls_spot is not trainer_cls_v2


# ---------------------------------------------------------------------------
# 13. Fix 7: Effective save_steps <= 25, completion marker last, complete + best restore
# ---------------------------------------------------------------------------


def test_13_sft_spot_effective_save_steps_marker_and_best_ckpt_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from train import stage_c_driver
    from train import train_sft_qlora as sft
    from vertex import entrypoint

    v2_cfg = json.loads((REPO_ROOT / "configs" / "sft_v2.json").read_text(encoding="utf-8"))
    # save_steps=25 + eval_steps=50 + load_best_model_at_end=True -> effective save interval becomes 50 (>25)! Must FAIL!
    aligned_bad = {**v2_cfg, "run_name": "capri-sft-spot", "allow_resume": True, "save_steps": 25, "eval_steps": 50, "load_best_model_at_end": True}
    with pytest.raises(ValueError, match="effective.*save_steps|eval_steps"):
        entrypoint.validate_vertex_sft_config(aligned_bad)

    # Completion marker MUST be uploaded STRICTLY LAST when syncing checkpoint
    ckpt_dir = tmp_path / "checkpoint-25"
    ckpt_dir.mkdir()
    for fname in stage_c_driver.REQUIRED_RESUME_CHECKPOINT_FILES:
        (ckpt_dir / fname).write_text("{}", encoding="utf-8")
    (ckpt_dir / sft.SAMPLER_STATE_FILENAME).write_text("{}", encoding="utf-8")

    uploads: list[str] = []
    monkeypatch.setattr(sft, "gcs_cp", lambda src, dst, recursive=False: uploads.append(str(dst)))
    sft.upload_spot_checkpoint_with_marker(
        ckpt_dir,
        "gs://capri-vertex-0673870453/capri-gemma4-e4b/runs/capri-sft-spot/checkpoints/checkpoint-25",
        global_step=25,
        require_sampler_state=True,
    )
    assert uploads[-1].endswith(f"/{sft.CHECKPOINT_COMPLETE_FILENAME}")
    assert len(uploads) == len(stage_c_driver.REQUIRED_RESUME_CHECKPOINT_FILES) + 2  # +sampler_state +complete_marker

    # Interrupted checkpoint-75 (missing marker) is SKIPPED; complete checkpoint-50 + referenced best checkpoint-25 restored to out_dir!
    fake_gcs = tmp_path / "gcs"
    ckpts_root = fake_gcs / "capri-vertex-0673870453" / "capri-gemma4-e4b" / "runs" / "capri-sft-spot" / "checkpoints"
    work_dir = tmp_path / "work"
    expected_out_dir = work_dir / "outputs" / "capri-sft-spot"

    def _populate_ckpt(step: int, *, complete: bool, best_step: int) -> None:
        d = ckpts_root / f"checkpoint-{step}"
        d.mkdir(parents=True, exist_ok=True)
        for fname in stage_c_driver.REQUIRED_RESUME_CHECKPOINT_FILES:
            (d / fname).write_text("{}", encoding="utf-8")
        (d / "trainer_state.json").write_text(
            json.dumps({
                "global_step": step,
                "best_metric": 0.42,
                "best_model_checkpoint": str(expected_out_dir / f"checkpoint-{best_step}"),
            }),
            encoding="utf-8",
        )
        (d / sft.SAMPLER_STATE_FILENAME).write_text("{}", encoding="utf-8")
        if complete:
            files_sha = {
                p.name: _sha256_file(p)
                for p in sorted(d.iterdir())
                if p.is_file() and p.name != entrypoint.CHECKPOINT_COMPLETE_FILENAME
            }
            (d / entrypoint.CHECKPOINT_COMPLETE_FILENAME).write_text(
                json.dumps({"global_step": step, "complete": True, "files_sha256": files_sha}),
                encoding="utf-8",
            )

    _populate_ckpt(25, complete=True, best_step=25)
    _populate_ckpt(50, complete=True, best_step=25)
    _populate_ckpt(75, complete=False, best_step=25)  # interrupted upload!

    def _fake_run_gcloud(args: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
        if args[:2] == ["storage", "ls"]:
            prefix = args[2].rstrip("/")
            if prefix.endswith("/checkpoints"):
                lines = "\n".join(f"{prefix}/{d.name}/" for d in sorted(ckpts_root.iterdir()))
                return subprocess.CompletedProcess(args, 0, lines + "\n", "")
        if args[:2] == ["storage", "cat"]:
            rel = args[2][5:]
            p = fake_gcs / rel
            if not p.is_file():
                return subprocess.CompletedProcess(args, 1, "", "not found")
            return subprocess.CompletedProcess(args, 0, p.read_text(encoding="utf-8"), "")
        if args[:2] == ["storage", "cp"]:
            src_glob, dst = args[-2], args[-1]
            src_dir = fake_gcs / src_glob[5:].removesuffix("/*")
            dst_p = Path(dst)
            dst_p.mkdir(parents=True, exist_ok=True)
            for item in src_dir.iterdir():
                if item.is_file():
                    (dst_p / item.name).write_bytes(item.read_bytes())
            return subprocess.CompletedProcess(args, 0, "", "")
        raise AssertionError(f"Unexpected gcloud args: {args}")

    monkeypatch.setattr(entrypoint, "_run_gcloud", _fake_run_gcloud)
    resumed, restored_best = entrypoint.restore_latest_complete_sft_checkpoint(
        run_gcs_uri="gs://capri-vertex-0673870453/capri-gemma4-e4b/runs/capri-sft-spot",
        out_dir=expected_out_dir,
    )
    assert resumed == expected_out_dir / "checkpoint-50"
    assert resumed.is_dir()
    assert restored_best == expected_out_dir / "checkpoint-25"
    assert restored_best.is_dir()


# ---------------------------------------------------------------------------
# 14. Fix 8: Container digest + exact CUDA torch pin + pip check + A100 smoke mode
# ---------------------------------------------------------------------------


def test_14_container_digest_cuda_pin_pip_check_and_smoke_mode(tmp_path: Path) -> None:
    dockerfile_txt = (REPO_ROOT / "vertex" / "Dockerfile").read_text(encoding="utf-8")
    cloudbuild_txt = (REPO_ROOT / "vertex" / "cloudbuild.yaml").read_text(encoding="utf-8")
    digest = "sha256:1262abc856a428933c0477b4be87079173a0b087b7691c47fcb396b7b5775c56"
    assert f"pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime@{digest}" in dockerfile_txt
    assert f"pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime@{digest}" in cloudbuild_txt
    assert "pip check" in dockerfile_txt
    assert "2.14.1+cu126" in dockerfile_txt

    # Prepared A100 smoke job dry-run: 20 min runtime limit (1200s), no $ cap, project-default SA by default, Spot A100
    res = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "run_vertex.sh"),
            "--mode", "smoke",
            "--image-uri", "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer:v1",
            "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    spec = json.loads(res.stdout)
    assert spec["mode"] == "smoke"
    assert spec["budget_usd"] is None
    assert spec["budget_limit_enforced"] is False
    j = spec["jobs"][0]
    assert j["displayName"].startswith("capri-smoke-")
    assert j["labels"]["project"] == "capri"
    assert "serviceAccount" not in j["jobSpec"]
    assert j["jobSpec"]["scheduling"]["strategy"] == "SPOT"
    assert int(j["jobSpec"]["scheduling"]["timeout"].rstrip("s")) <= 1200
    assert j["estimated_max_cost_usd"] <= 1.0


# ---------------------------------------------------------------------------
# 15. Optional SA (default compute agent vs explicit SA), append-only registry, API re-read on describe/cancel
# ---------------------------------------------------------------------------


def test_15_dedicated_worker_sa_append_only_registry_and_api_reread_on_describe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import launcher

    assert launcher.DEFAULT_WORKER_SERVICE_ACCOUNT == ""

    # All modes (ar-round, sft, smoke) MUST succeed WITHOUT --service-account (using project default agent)
    ar_args = launcher.parse_args([
        "--mode", "ar-round", "--round-id", "vx_r2",
        "--recipes-dir", str(REPO_ROOT / "ar" / "rounds" / "round1"),
        "--image-uri", "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--dry-run",
    ])
    sft_args = launcher.parse_args([
        "--mode", "sft", "--config", "configs/sft_v2_vertex_spot.json",
        "--image-uri", "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--dry-run",
    ])
    smoke_args = launcher.parse_args([
        "--mode", "smoke",
        "--image-uri", "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--dry-run",
    ])
    assert ar_args.service_account == ""
    assert sft_args.service_account == ""
    assert smoke_args.service_account == ""
    assert ar_args.budget_usd is None
    assert sft_args.budget_usd is None
    assert smoke_args.budget_usd is None

    # Empty SA omits jobSpec.serviceAccount (uses default project compute SA); explicit SA attaches it
    ar_spec_default = launcher.build_ar_trial_job_spec(
        project=launcher.DEFAULT_GCP_PROJECT,
        region="us-central1",
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        round_id="vx_round2",
        recipe_id="r2_00",
        recipe_gcs_uri="gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml",
    )
    assert "serviceAccount" not in ar_spec_default["jobSpec"]

    explicit_sa = "capri-custom@gen-lang-client-0673870453.iam.gserviceaccount.com"
    ar_spec_explicit = launcher.build_ar_trial_job_spec(
        project=launcher.DEFAULT_GCP_PROJECT,
        region="us-central1",
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        round_id="vx_round2",
        recipe_id="r2_00",
        recipe_gcs_uri="gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml",
        service_account=explicit_sa,
    )
    assert ar_spec_explicit["jobSpec"]["serviceAccount"] == explicit_sa

    # Default compute SA is allowed by validation, whereas forbidden game tokens are still rejected
    assert (
        launcher.validate_worker_service_account("249916677093-compute@developer.gserviceaccount.com")
        == "249916677093-compute@developer.gserviceaccount.com"
    )
    with pytest.raises(ValueError, match="trellis2"):
        launcher.validate_worker_service_account("trellis2-worker@gen-lang-client-0673870453.iam.gserviceaccount.com")

    # Append-only registry & describe allows default compute SA when submitted with default SA (""),
    # while still failing closed on API displayName/labels.project mismatch
    reg = launcher.SubmissionRegistry(local_path=tmp_path / "reg.jsonl")
    rn = "projects/249916677093/locations/us-central1/customJobs/555"
    reg.record_intent(
        request_id="req-abc123",
        project=launcher.DEFAULT_GCP_PROJECT,
        region="us-central1",
        display_name="capri-ar-vx_round2-r2_00-a1",
        labels={"project": "capri", "capri_request_id": "req-abc123"},
        mode="ar-trial",
        service_account="",
        reserved_usd=2.7,
        max_runtime_sec=3900,
    )
    reg.record_submission(
        request_id="req-abc123",
        resource_name=rn,
        project=launcher.DEFAULT_GCP_PROJECT,
        region="us-central1",
        display_name="capri-ar-vx_round2-r2_00-a1",
        labels={"project": "capri", "capri_request_id": "req-abc123"},
        mode="ar-trial",
        service_account="",
        reserved_usd=2.7,
        max_runtime_sec=3900,
    )
    lines = [json.loads(ln) for ln in (tmp_path / "reg.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [ln["event_type"] for ln in lines] == ["INTENT", "CREATED"]

    h = launcher.VertexJobHandle(rn, "capri-ar-vx_round2-r2_00-a1", "us-central1", {"project": "capri"})
    import io as _io_t15

    class _RespT15(_io_t15.BytesIO):
        def __enter__(self) -> "_RespT15":
            return self
        def __exit__(self, *a: Any) -> None:
            return None

    monkeypatch.setattr(launcher, "_get_gcp_access_token", lambda: "tok-t15")
    monkeypatch.setattr(
        launcher.urllib.request,
        "urlopen",
        lambda req, **_k: _RespT15(
            json.dumps({
                "customJobs": [{
                    "name": rn,
                    "displayName": "capri-ar-vx_round2-r2_00-a1",
                    "labels": {"project": "capri", "capri_request_id": "req-abc123"},
                    "state": "JOB_STATE_RUNNING",
                    "jobSpec": {"serviceAccount": "249916677093-compute@developer.gserviceaccount.com"},
                }]
            }).encode("utf-8")
        ),
    )
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda cmd, **k: subprocess.CompletedProcess(
            cmd,
            0,
            json.dumps({
                "name": rn,
                "displayName": "capri-ar-vx_round2-r2_00-a1",
                "labels": {"project": "capri", "capri_request_id": "req-abc123"},
                "state": "JOB_STATE_RUNNING",
                "jobSpec": {"serviceAccount": "249916677093-compute@developer.gserviceaccount.com"},
            }),
            "",
        ),
    )
    ok_payload = launcher.gcloud_describe_custom_job(h, project=launcher.DEFAULT_GCP_PROJECT, registry=reg)
    assert ok_payload["state"] == "JOB_STATE_RUNNING"

    monkeypatch.setattr(
        launcher.urllib.request,
        "urlopen",
        lambda req, **_k: _RespT15(
            json.dumps({
                "customJobs": [{
                    "name": rn,
                    "displayName": "capri-ar-vx_round2-r2_00-a1",
                    "labels": {"project": "wrong", "capri_request_id": "req-abc123"},
                    "state": "JOB_STATE_RUNNING",
                }]
            }).encode("utf-8")
        ),
    )
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda cmd, **k: subprocess.CompletedProcess(
            cmd,
            0,
            json.dumps({
                "name": rn, "displayName": "capri-ar-vx_round2-r2_00-a1", "labels": {"project": "wrong"}, "state": "JOB_STATE_RUNNING"
            }),
            "",
        ),
    )
    with pytest.raises(ValueError, match="project=capri"):
        launcher.gcloud_describe_custom_job(h, project=launcher.DEFAULT_GCP_PROJECT, registry=reg)


# ---------------------------------------------------------------------------
# 16. No $ budget limit + API start/endTime cost reporting + watchdog (stuck PENDING, runtime, orphaned)
# ---------------------------------------------------------------------------


def test_16_rate_floor_precreate_intent_api_timestamps_cost_and_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import launcher

    assert launcher.DEFAULT_SPOT_A100_USD_PER_HOUR >= 2.50
    with pytest.raises(ValueError, match="2.50|allow-lower-spot-rate"):
        launcher.validate_spot_rate(1.60, allow_lower_spot_rate=False)
    assert launcher.validate_spot_rate(1.60, allow_lower_spot_rate=True) == 1.60

    # API startTime/endTime spend ($1.80 for 2592s) is computed accurately and reported WITHOUT blocking attempt 2!
    reg = launcher.SubmissionRegistry(local_path=tmp_path / "reg_16.jsonl")
    creates: list[str] = []
    attempt_calls = {"n": 0}

    def _create_fast(spec: dict[str, Any]) -> launcher.VertexJobHandle:
        idx = len(creates) + 1
        rn = f"projects/249916677093/locations/us-central1/customJobs/{idx}"
        creates.append(rn)
        reg.record_intent(
            request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=spec["displayName"], labels=spec["labels"], mode="ar-trial",
            service_account=spec["jobSpec"].get("serviceAccount", ""),
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
            round_id="vx_round2", recipe_id="r2_00",
        )
        reg.record_submission(
            request_id=spec["request_id"], resource_name=rn, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=spec["displayName"], labels=spec["labels"], mode="ar-trial",
            service_account=spec["jobSpec"].get("serviceAccount", ""),
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
            round_id="vx_round2", recipe_id="r2_00",
        )
        return launcher.VertexJobHandle(rn, spec["displayName"], "us-central1", spec["labels"])

    def _describe_between_polls(h: launcher.VertexJobHandle) -> dict[str, Any]:
        attempt_calls["n"] += 1
        st = "JOB_STATE_FAILED" if h.resource_name.endswith("/1") else "JOB_STATE_SUCCEEDED"
        return {
            "name": h.resource_name,
            "displayName": h.display_name,
            "labels": h.labels,
            "state": st,
            "startTime": "2026-12-07T08:00:00Z",
            "endTime": "2026-12-07T08:43:12Z",  # 2592s -> $1.80 each at $2.50/hr
        }

    out = launcher.run_ar_round_orchestrator(
        round_id="vx_round2",
        recipe_specs=[{
            "recipe_id": "r2_00",
            "recipe_gcs_uri": "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml",
            "recipe_sha256": "0" * 64,
            "recipe_generation": "1",
        }],
        project=launcher.DEFAULT_GCP_PROJECT,
        regions=["us-central1"],
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        budget_usd=None,
        spot_usd_per_hour=2.50,
        trial_deadline_sec=600.0,
        poll_interval_sec=0.02,
        max_preemptions=2,
        min_comparable_results=1,
        registry=reg,
        colab_ledger_gcs="",
        reserve_round_gpu_fn=lambda **k: None,
        verify_smoke_fn=lambda **k: {"status": "OK"},
        create_fn=_create_fast,
        describe_fn=_describe_between_polls,
        cancel_fn=lambda _h: None,
        read_status_fn=lambda _rid: _mock_valid_trial_status("r2_00", round_id="vx_round2") if len(creates) >= 2 else None,
    )
    assert len(creates) == 2
    assert out["status"] == "DONE"
    assert out["budget_limit_enforced"] is False
    assert out["actual_spent_usd"] == pytest.approx(3.60, abs=1e-4)

    # Independent watchdog MUST NOT cancel active running job just because spend > $1.00,
    # and MUST cancel:
    # (1) stuck PENDING > pending_timeout_sec,
    # (2) runtime > max_runtime_sec,
    # (3) orphaned job after round reached terminal state without live launcher!
    wd_reg = launcher.SubmissionRegistry(local_path=tmp_path / "wd_reg.jsonl")
    rn_ok_expensive = "projects/249916677093/locations/us-central1/customJobs/901"
    rn_pending_stuck = "projects/249916677093/locations/us-central1/customJobs/902"
    rn_runtime_hung = "projects/249916677093/locations/us-central1/customJobs/903"
    rn_orphaned_term = "projects/249916677093/locations/us-central1/customJobs/904"

    for rn, rid, req_id, max_rt in [
        (rn_ok_expensive, "vx_live", "req-wd-ok", 7200),
        (rn_pending_stuck, "vx_live", "req-wd-pend", 3600),
        (rn_runtime_hung, "vx_live", "req-wd-hung", 60),
        (rn_orphaned_term, "vx_finished", "req-wd-orph", 3600),
    ]:
        wd_reg.record_intent(
            request_id=req_id, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=f"capri-ar-{rid}-r1-a1", labels={"project": "capri", "capri_request_id": req_id},
            mode="ar-trial", service_account="", reserved_usd=2.5, max_runtime_sec=max_rt, round_id=rid,
        )
        wd_reg.record_submission(
            request_id=req_id, resource_name=rn, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=f"capri-ar-{rid}-r1-a1", labels={"project": "capri", "capri_request_id": req_id},
            mode="ar-trial", service_account="", reserved_usd=2.5, max_runtime_sec=max_rt, round_id=rid,
        )
    wd_reg.record_round_terminal(round_id="vx_finished", status="DONE", mode="ar-round", launcher_exited=True)

    # Watchdog CLI works without --budget-usd or --service-account
    wd_cli = launcher.parse_args([
        "--watchdog", "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b", "--once",
    ])
    assert wd_cli.mode == "watchdog"
    assert wd_cli.budget_usd is None
    assert wd_cli.pending_timeout_sec == 600.0

    # Set reference time = 2026-12-07T10:00:00Z
    from datetime import datetime, timezone
    now_ref = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc).timestamp()

    def _wd_describe(h: launcher.VertexJobHandle) -> dict[str, Any]:
        if h.resource_name == rn_ok_expensive:
            # Running 1h ($2.50 > advisory budget_usd=1.0) within 7200s max_runtime_sec -> MUST NOT cancel!
            return {"name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
                    "state": "JOB_STATE_RUNNING", "createTime": "2026-12-07T08:55:00Z", "startTime": "2026-12-07T09:00:00Z"}
        if h.resource_name == rn_pending_stuck:
            # PENDING 20 min (> 600s pending_timeout_sec) -> MUST cancel!
            return {"name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
                    "state": "JOB_STATE_PENDING", "createTime": "2026-12-07T09:40:00Z"}
        if h.resource_name == rn_runtime_hung:
            # RUNNING 10 min (> 60s max_runtime_sec) -> MUST cancel!
            return {"name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
                    "state": "JOB_STATE_RUNNING", "createTime": "2026-12-07T09:49:00Z", "startTime": "2026-12-07T09:50:00Z"}
        # Active job in terminal round vx_finished without live launcher -> MUST cancel!
        return {"name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
                "state": "JOB_STATE_RUNNING", "createTime": "2026-12-07T09:58:00Z", "startTime": "2026-12-07T09:58:30Z"}

    wd_cancelled: list[str] = []
    wd_res = launcher.run_watchdog(
        project=launcher.DEFAULT_GCP_PROJECT,
        registry=wd_reg,
        budget_usd=1.0,
        spot_usd_per_hour=2.50,
        pending_timeout_sec=600.0,
        once=True,
        describe_fn=_wd_describe,
        cancel_fn=lambda h: wd_cancelled.append(h.resource_name),
        now_utc_fn=lambda: now_ref,
    )
    assert rn_ok_expensive not in wd_cancelled
    assert set(wd_cancelled) == {rn_pending_stuck, rn_runtime_hung, rn_orphaned_term}
    assert wd_res["cancelled_count"] == 3
    assert wd_res["budget_limit_enforced"] is False
    assert wd_res["cancel_reasons"][rn_pending_stuck] == "pending_timeout"
    assert wd_res["cancel_reasons"][rn_runtime_hung] == "max_runtime_exceeded"
    assert wd_res["cancel_reasons"][rn_orphaned_term] == "orphaned_after_round_terminal"


# ---------------------------------------------------------------------------
# 17. VERTEX2 Fix 4: Remote recipe pin, status from committed row, PG SIGKILL after leader exits
# ---------------------------------------------------------------------------


def test_17_ar_recipe_pin_status_from_committed_row_and_sigkill_after_leader_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from vertex import entrypoint

    # 17a. Worker MUST reject mismatched recipe SHA-256
    args = entrypoint.parse_args([
        "--mode", "ar-trial",
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--round-id", "vx_round2",
        "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml",
        "--recipe-sha256", "f" * 64,
        "--recipe-generation", "12",
        "--work-dir", str(tmp_path / "w_pin"),
        "--skip-code-manifest",
    ])
    from train import stage_c_driver
    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", lambda **k: {"gpu_name": "NVIDIA A100"})
    monkeypatch.setattr(entrypoint, "_run_gcloud", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "not found"))
    monkeypatch.setattr(entrypoint, "load_existing_ledger", lambda *a, **k: [])
    monkeypatch.setattr(entrypoint, "get_gcs_object_generation", lambda *a, **k: "12")
    monkeypatch.setattr(entrypoint, "_gcloud_cp", lambda src, dst, **k: Path(dst).write_text("recipe_id: bad\n", encoding="utf-8") if not str(dst).startswith("gs://") else 0)
    with pytest.raises(ValueError, match="recipe_sha256|sha256"):
        entrypoint.run_vertex_ar_trial(args)

    # 17c. Losing concurrent worker (CAS returns winner's committed row) MUST NOT overwrite status.json!
    y1_bytes = (REPO_ROOT / "ar" / "rounds" / "round1" / "01_r1_00_baseline_v1_e2.yaml").read_bytes()
    y1_sha = hashlib.sha256(y1_bytes).hexdigest()
    status_publishes: list[dict[str, Any]] = []
    with monkeypatch.context() as mp:
        mp.setattr(stage_c_driver, "verify_stage_b_dataset_hashes", lambda *a, **k: {})
        mp.setattr(entrypoint, "verify_full_pinned_snapshot_local", lambda *a, **k: None)
        mp.setattr(entrypoint, "_upload_immutable_artifact", lambda p, u, **k: {"sha256": "0" * 64})
        mp.setattr(
            entrypoint,
            "_gcloud_cp",
            lambda src, dst, **k: (Path(dst).write_bytes(y1_bytes) if str(dst).endswith(".yaml") else Path(dst).write_text("{}\n")) if not str(dst).startswith("gs://") else 0,
        )
        mp.setattr(
            entrypoint,
            "_run_cancellable_trial_subprocess",
            lambda cmd, **k: (
                Path(cmd[cmd.index("--out-dir") + 1]).mkdir(parents=True, exist_ok=True),
                (Path(cmd[cmd.index("--out-dir") + 1]) / "trial_result.json").write_text(
                    json.dumps({"status": "OK", "training": {"steps": 16, "fixed_steps": 16, "scheduler_horizon_matched": True}, "metrics": {"score": 0.11, "disqualified": False}}),
                    encoding="utf-8",
                ),
                (0, False),
            )[-1],
        )
        mp.setattr(
            entrypoint,
            "append_ledger_entry_cas",
            lambda entry, **k: {
                **entry,
                "attempt_id": "WINNER_ATTEMPT_NOT_US",
                "score": 0.99,
                "trial_index": 1,
            },
        )
        mp.setattr(entrypoint, "_publish_json_gcs", lambda p, *a, **k: status_publishes.append(p))
        fake_snap = tmp_path / "snap_17c"
        fake_snap.mkdir()
        assert (
            entrypoint.run_vertex_ar_trial(
                entrypoint.parse_args([
                    "--mode", "ar-trial",
                    "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
                    "--round-id", "vx_round2",
                    "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01_r1_00_baseline_v1_e2.yaml",
                    "--recipe-sha256", y1_sha,
                    "--recipe-generation", "12",
                    "--base-model", str(fake_snap),
                    "--work-dir", str(tmp_path / "w_loser"),
                    "--skip-code-manifest",
                ])
            )
            == 0
        )
    assert status_publishes == [], f"Losing attempt must NOT overwrite status.json: {status_publishes}"

    # 17b. Leader handles SIGTERM and exits 0 immediately while grandchild ignores SIGTERM;
    # SIGKILL MUST still kill the process group!
    grand_pid_f = tmp_path / "grand_sig.pid"
    leader_code = f"""
import signal, subprocess, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
subprocess.Popen([sys.executable, "-c", "import os, signal, time; from pathlib import Path; signal.signal(signal.SIGTERM, signal.SIG_IGN); Path({str(grand_pid_f)!r}).write_text(str(os.getpid())); time.sleep(60)"])
time.sleep(60)
"""
    ev = threading.Event()
    t = threading.Timer(0.6, ev.set)
    t.start()
    rc, killed = entrypoint._run_cancellable_trial_subprocess(
        [sys.executable, "-c", leader_code],
        cwd=tmp_path,
        env=os.environ.copy(),
        trial_log_path=tmp_path / "pg.log",
        timeout_sec=30.0,
        abort_event=ev,
        grace_sec=0.4,
    )
    t.cancel()
    assert killed is True
    time.sleep(0.2)
    if grand_pid_f.is_file():
        gpid = int(grand_pid_f.read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(gpid, 0)


# ---------------------------------------------------------------------------
# 18. VERTEX2 Fix 5: Disjoint vx_ round ID, vertex_ledger.jsonl, dev-v2 path+sha256 check
# ---------------------------------------------------------------------------


def test_18_disjoint_vx_round_id_vertex_ledger_and_dev_v2_manifest_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from train import stage_c_driver
    from vertex import entrypoint, launcher

    with pytest.raises(ValueError, match="vx_"):
        launcher.validate_vertex_round_id("round2")
    with pytest.raises(ValueError, match="vx_"):
        entrypoint.validate_vertex_round_id("round2")
    assert launcher.validate_vertex_round_id("vx_round2") == "vx_round2"
    assert entrypoint.VERTEX_LEDGER_REL == "autoresearch/vertex_ledger.jsonl"

    # Tampered dev-v2 splits manifest copy outside repo MUST fail closed in live AR worker!
    fake_splits = tmp_path / "splits_manifest_v2.json"
    fake_splits.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", lambda **k: {"gpu_name": "NVIDIA A100"})
    bad_args = entrypoint.parse_args([
        "--mode", "ar-trial",
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--round-id", "vx_round2",
        "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml",
        "--splits-manifest", str(fake_splits),
        "--work-dir", str(tmp_path / "w_v2"),
        "--skip-code-manifest",
    ])
    with pytest.raises(ValueError, match="splits_manifest_v2|sha256"):
        entrypoint.run_vertex_ar_trial(bad_args)


# ---------------------------------------------------------------------------
# 19. VERTEX2 Fix 7: SFT final_adapter/training_manifest.json, export-only recovery, complete hash manifest
# ---------------------------------------------------------------------------


def test_19_sft_final_adapter_manifest_export_only_recovery_and_strict_hash_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from train import stage_c_driver
    from train import train_sft_qlora as sft
    from vertex import entrypoint

    # 19a. Missing/empty files_sha256 in _CAPRI_CKPT_COMPLETE.json MUST fail closed!
    fake_gcs = tmp_path / "gcs"
    ckpt_uri = "gs://capri-vertex-0673870453/capri-gemma4-e4b/runs/r/checkpoints/checkpoint-25"
    ckpt_dir = fake_gcs / "capri-vertex-0673870453" / "capri-gemma4-e4b" / "runs" / "r" / "checkpoints" / "checkpoint-25"
    ckpt_dir.mkdir(parents=True)
    for fn in list(stage_c_driver.REQUIRED_RESUME_CHECKPOINT_FILES) + [sft.SAMPLER_STATE_FILENAME]:
        (ckpt_dir / fn).write_text("{}", encoding="utf-8")
    (ckpt_dir / sft.CHECKPOINT_COMPLETE_FILENAME).write_text(json.dumps({"global_step": 25, "files_sha256": {}}), encoding="utf-8")

    monkeypatch.setattr(
        entrypoint,
        "_run_gcloud",
        lambda args, **k: subprocess.CompletedProcess(
            args, 0, (ckpt_dir / sft.CHECKPOINT_COMPLETE_FILENAME).read_text(encoding="utf-8"), ""
        ) if args[:2] == ["storage", "cat"] else subprocess.CompletedProcess(args, 0, "", ""),
    )
    with pytest.raises(ValueError, match="files_sha256|hash"):
        entrypoint._download_and_verify_complete_checkpoint(ckpt_gcs_uri=ckpt_uri, target_dir=tmp_path / "out_ckpt")

    # 19b. Export-only recovery when adapter/training_manifest.json is already completed in GCS:
    # MUST run export_gguf.py WITHOUT running train_sft_qlora.py!
    v2_cfg = json.loads((REPO_ROOT / "configs" / "sft_v2.json").read_text(encoding="utf-8"))
    spot_cfg = tmp_path / "spot.json"
    spot_cfg.write_text(json.dumps({**v2_cfg, "run_name": "capri-sft-v3", "allow_resume": True, "save_steps": 25, "eval_steps": 25}), encoding="utf-8")

    work_dir = tmp_path / "w_export_rec"
    adapter_gcs_src = tmp_path / "adapter_gcs"
    adapter_gcs_src.mkdir()
    (adapter_gcs_src / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter_gcs_src / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter_gcs_src / "training_manifest.json").write_text(
        json.dumps({
            "base_model": "google/gemma-4-E4B-it",
            "completed_full_epochs": True,
            "completed_epochs": 2.0,
            "best_model_checkpoint": str(work_dir / "outputs" / "capri-sft-v3" / "checkpoint-244"),
            "best_eval_loss": 0.38,
            "lm_only_lora_verified": True,
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", lambda **k: {"gpu_name": "NVIDIA A100"})
    monkeypatch.setattr(stage_c_driver, "verify_stage_b_dataset_hashes", lambda *a, **k: {})
    monkeypatch.setattr(stage_c_driver, "verify_export_bundle_checksums", lambda *a, **k: {"verified": True})
    monkeypatch.setattr(entrypoint, "verify_full_pinned_snapshot_local", lambda *a, **k: None)
    monkeypatch.setattr(entrypoint, "_publish_json_gcs", lambda *a, **k: None)
    monkeypatch.setattr(entrypoint, "_gcloud_cp", lambda src, dst, **k: Path(dst).write_text("{}\n") if not str(dst).startswith("gs://") else 0)

    def _fake_gcloud_export_rec(args: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
        if args[:2] == ["storage", "cat"] and args[2].endswith("/adapter/training_manifest.json"):
            return subprocess.CompletedProcess(args, 0, (adapter_gcs_src / "training_manifest.json").read_text(), "")
        if args[:2] == ["storage", "cat"] and "/checkpoints/checkpoint-244/" in args[2]:
            files_sha = {fn: hashlib.sha256(b"{}").hexdigest() for fn in list(stage_c_driver.REQUIRED_RESUME_CHECKPOINT_FILES) + [sft.SAMPLER_STATE_FILENAME]}
            return subprocess.CompletedProcess(args, 0, json.dumps({"global_step": 244, "files_sha256": files_sha}), "")
        if args[:2] == ["storage", "cp"] and "/checkpoints/checkpoint-244/*" in args[-2]:
            dst = Path(args[-1])
            dst.mkdir(parents=True, exist_ok=True)
            for fn in list(stage_c_driver.REQUIRED_RESUME_CHECKPOINT_FILES) + [sft.SAMPLER_STATE_FILENAME]:
                (dst / fn).write_text("{}", encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[:2] == ["storage", "cp"] and "/adapter/*" in args[-2]:
            dst = Path(args[-1])
            dst.mkdir(parents=True, exist_ok=True)
            for item in adapter_gcs_src.iterdir():
                (dst / item.name).write_bytes(item.read_bytes())
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, 1, "", "not found")

    monkeypatch.setattr(entrypoint, "_run_gcloud", _fake_gcloud_export_rec)

    ran_cmds: list[str] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **k: (ran_cmds.append(" ".join(cmd)), subprocess.CompletedProcess(cmd, 0, "", ""))[1],
    )
    snap_dir = tmp_path / "hf_snap"
    snap_dir.mkdir()
    sft_args = entrypoint.parse_args([
        "--mode", "sft",
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--config", str(spot_cfg),
        "--base-model", str(snap_dir),
        "--work-dir", str(work_dir),
        "--skip-code-manifest",
    ])
    assert entrypoint.run_vertex_sft(sft_args) == 0
    assert any("export_gguf.py" in c for c in ran_cmds)
    assert not any("train_sft_qlora.py" in c for c in ran_cmds)


# ---------------------------------------------------------------------------
# 20. VERTEX2 Fix 8: SFT verifies tokenizer/template hashes & launcher enforces verified smoke for digest
# ---------------------------------------------------------------------------


def test_20_sft_verifies_tokenizer_hashes_and_launcher_requires_verified_smoke_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from train import stage_c_driver
    from vertex import entrypoint, launcher

    # 20a. SFT live mode MUST verify pinned snapshot & tokenizer/template SHA-256 hashes
    v2_cfg = json.loads((REPO_ROOT / "configs" / "sft_v2.json").read_text(encoding="utf-8"))
    spot_cfg = tmp_path / "spot_hash.json"
    spot_cfg.write_text(json.dumps({**v2_cfg, "run_name": "capri-sft-v3", "allow_resume": True, "save_steps": 25, "eval_steps": 25}), encoding="utf-8")
    bad_snap = tmp_path / "bad_snap"
    bad_snap.mkdir()
    (bad_snap / "tokenizer.json").write_text("tampered", encoding="utf-8")

    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", lambda **k: {"gpu_name": "NVIDIA A100"})
    with pytest.raises(RuntimeError, match="SHA-256|tokenizer|Pinned HF snapshot"):
        entrypoint.run_vertex_sft(
            entrypoint.parse_args([
                "--mode", "sft",
                "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
                "--config", str(spot_cfg),
                "--base-model", str(bad_snap),
                "--work-dir", str(tmp_path / "w_tok"),
                "--skip-code-manifest",
            ])
        )

    # 20b. Launcher refuses AR or SFT live training if verified smoke record for exact image digest is missing!
    digest_hex = "b" * 64
    img_with_digest = f"us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:{digest_hex}"
    with pytest.raises(RuntimeError, match="smoke"):
        launcher.verify_smoke_passed_for_image(
            image_uri=img_with_digest,
            gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
            read_json_fn=lambda _u: None,
        )
    ok_smoke = launcher.verify_smoke_passed_for_image(
        image_uri=img_with_digest,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        read_json_fn=lambda u: {
            "status": "OK",
            "gpu_type": "A100",
            "quant": "nf4",
            "optimizer": "paged_adamw_8bit",
            "losses": [2.2, 1.9],
            "weights_updated": True,
            "max_weight_delta": 0.05,
            "image_digest": f"sha256:{digest_hex}",
        } if u.endswith(f"/smoke/verified/{digest_hex}.json") else None,
    )
    assert ok_smoke["status"] == "OK"




# ---------------------------------------------------------------------------
# 21. VERTEX3 Fix 1: Server-filtered match (project=capri & capri_request_id) before describe/cancel
# ---------------------------------------------------------------------------


def test_21_server_filtered_match_before_describe_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import launcher

    reg = launcher.SubmissionRegistry(local_path=tmp_path / "reg_21.jsonl")
    rn = "projects/249916677093/locations/us-central1/customJobs/701"
    dn = "capri-ar-vx_round2-r1-a1"
    req_id = "req-real-701"
    labels = {"project": "capri", "capri_request_id": req_id}
    reg.record_intent(
        request_id=req_id, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name=dn, labels=labels, mode="ar-trial", reserved_usd=2.5, max_runtime_sec=3600,
    )
    reg.record_submission(
        request_id=req_id, resource_name=rn, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name=dn, labels=labels, mode="ar-trial", reserved_usd=2.5, max_runtime_sec=3600,
    )
    h = launcher.VertexJobHandle(rn, dn, "us-central1", labels)

    rpc_calls: list[list[str]] = []
    rest_urls: list[str] = []
    import io as _io_t21

    class _RespT21(_io_t21.BytesIO):
        def __enter__(self) -> "_RespT21":
            return self
        def __exit__(self, *a: Any) -> None:
            return None

    def _mock_rest_mismatch(req_obj: Any, timeout: float = 0.0) -> _RespT21:
        rest_urls.append(req_obj.full_url)
        return _RespT21(
            json.dumps({
                "customJobs": [{"name": rn, "displayName": dn, "labels": {"project": "capri", "capri_request_id": "req-WRONG"}}]
            }).encode("utf-8")
        )

    def _forbid_describe_cancel(cmd: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
        rpc_calls.append(cmd)
        raise AssertionError(f"describe/cancel MUST NOT execute after server-filtered mismatch: {cmd}")

    monkeypatch.setattr(launcher, "_get_gcp_access_token", lambda: "tok-t21")
    monkeypatch.setattr(launcher.urllib.request, "urlopen", _mock_rest_mismatch)
    monkeypatch.setattr(launcher.subprocess, "run", _forbid_describe_cancel)
    with pytest.raises(ValueError, match="capri_request_id|server-filtered"):
        launcher.gcloud_describe_custom_job(h, project=launcher.DEFAULT_GCP_PROJECT, registry=reg)
    assert rest_urls and "filter=" in rest_urls[0] and "labels.capri_request_id" in rest_urls[0]
    assert rpc_calls == []

    with pytest.raises(ValueError, match="capri_request_id|server-filtered"):
        launcher.gcloud_cancel_custom_job(h, project=launcher.DEFAULT_GCP_PROJECT, registry=reg)
    assert rpc_calls == []

    # Even if list matches AND describe mock returns mismatched capri_request_id, cancel MUST NOT run!
    cancel_hit = {"hit": False}

    def _mock_list_ok_cancel_guard(cmd: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
        if "cancel" in cmd:
            cancel_hit["hit"] = True
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(launcher.subprocess, "run", _mock_list_ok_cancel_guard)
    with pytest.raises(ValueError, match="capri_request_id"):
        launcher.gcloud_cancel_custom_job(
            h,
            project=launcher.DEFAULT_GCP_PROJECT,
            registry=reg,
            list_by_request_id_fn=lambda **_k: [{
                "name": rn, "displayName": dn, "labels": {"project": "capri", "capri_request_id": req_id}, "state": "JOB_STATE_RUNNING",
            }],
            describe_fn=lambda _h: {
                "name": rn, "displayName": dn, "labels": {"project": "capri", "capri_request_id": "req-TAMPERED"}, "state": "JOB_STATE_RUNNING",
            },
        )
    assert cancel_hit["hit"] is False


# ---------------------------------------------------------------------------
# 22. VERTEX3 Fix 2: GCS CAS registry, open ambiguous intents, persistent idle/transient watchdog
# ---------------------------------------------------------------------------


def test_22_cas_registry_open_ambiguous_intent_and_persistent_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from vertex import launcher

    # 22a. Concurrent writer CAS merge on GCS registry (if_generation_match + retry on 412)
    remote_blob = {"text": json.dumps({
        "schema_version": 2, "event_id": "ev-remote-1", "event_type": "ROUND_TERMINAL",
        "round_id": "vx_other", "status": "DONE", "launcher_exited": True, "timestamp_utc": "2026-12-07T08:00:00Z",
    }) + "\n", "gen": 1}
    cas_attempts = {"n": 0}

    def _fake_get_gen(_uri: str) -> str:
        return str(remote_blob["gen"])

    def _fake_cat(_uri: str) -> str:
        return remote_blob["text"]

    def _fake_cp_cas(src: str, dst: str, *, if_generation_match: str | None = None, **_k: Any) -> int:
        assert if_generation_match is not None
        cas_attempts["n"] += 1
        if cas_attempts["n"] == 1:
            # Simulate concurrent writer bumping generation from 1 -> 2 right before our upload!
            remote_blob["text"] += json.dumps({
                "schema_version": 2, "event_id": "ev-concurrent-2", "event_type": "CREATE_NOT_FOUND",
                "request_id": "req-concurrent", "timestamp_utc": "2026-12-07T08:00:01Z",
            }) + "\n"
            remote_blob["gen"] = 2
            raise launcher.GCSRPCError("412 PreconditionFailed")
        assert if_generation_match == "2"
        remote_blob["text"] = Path(src).read_text(encoding="utf-8")
        remote_blob["gen"] += 1
        return 0

    reg_cas = launcher.SubmissionRegistry(
        local_path=tmp_path / "reg_cas.jsonl",
        gcs_uri="gs://capri-vertex-0673870453/capri-gemma4-e4b/vertex_registry/submissions.jsonl",
        get_gcs_gen_fn=_fake_get_gen,
        read_gcs_text_fn=_fake_cat,
        upload_gcs_cas_fn=_fake_cp_cas,
    )
    reg_cas.record_intent(
        request_id="req-cas-1", project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name="capri-ar-vx_round2-r1-a1", labels={"project": "capri", "capri_request_id": "req-cas-1"},
        mode="ar-trial", reserved_usd=2.5, max_runtime_sec=3600, round_id="vx_round2",
    )
    assert cas_attempts["n"] == 2
    saved_ids = {json.loads(ln)["event_id"] for ln in remote_blob["text"].splitlines() if ln.strip()}
    assert {"ev-remote-1", "ev-concurrent-2"}.issubset(saved_ids)
    assert "req-cas-1" in reg_cas.intents

    # If GCS CAS intent persistence fails before create, gcloud_create_custom_job MUST fail BEFORE create!
    create_called = {"hit": False}
    reg_fail_cas = launcher.SubmissionRegistry(
        local_path=tmp_path / "reg_fail.jsonl",
        gcs_uri="gs://capri-vertex-0673870453/capri-gemma4-e4b/vertex_registry/fail.jsonl",
        get_gcs_gen_fn=lambda _u: "0",
        read_gcs_text_fn=lambda _u: None,
        upload_gcs_cas_fn=lambda *a, **k: (_ for _ in ()).throw(launcher.GCSRPCError("503 unavailable")),
    )
    spec_fail = launcher.build_ar_trial_job_spec(
        project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        round_id="vx_round2", recipe_id="r2_00",
        recipe_gcs_uri="gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01.yaml",
    )
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: (create_called.update(hit=True), subprocess.CompletedProcess([], 0, "", ""))[1])
    with pytest.raises(launcher.GCSRPCError):
        launcher.gcloud_create_custom_job(spec_fail, registry=reg_fail_cas)
    assert create_called["hit"] is False

    # 22b. Ambiguous INTENT stays OPEN across empty lookups before max_runtime_sec + grace!
    reg_amb = launcher.SubmissionRegistry(local_path=tmp_path / "reg_amb.jsonl")
    reg_amb.record_intent(
        request_id="req-amb-1", project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name="capri-ar-vx_round2-r1-a1", labels={"project": "capri", "capri_request_id": "req-amb-1"},
        mode="ar-trial", reserved_usd=2.5, max_runtime_sec=600, round_id="vx_round2",
    )
    created_t = launcher._parse_iso_utc(reg_amb.intents["req-amb-1"]["created_utc"])
    assert created_t is not None
    # Before timeout + grace (created + 30s): empty list keeps intent open!
    r1 = launcher.reconcile_pending_intents(
        registry=reg_amb, list_by_request_id_fn=lambda **_k: [],
        now_utc_fn=lambda: created_t + 30.0, intent_expiry_grace_sec=600.0,
    )
    assert r1["still_pending"] == 1 and r1["not_found"] == 0
    assert len(reg_amb.list_pending_intents()) == 1
    # Past timeout + grace (created + 1300s): clean empty list closes intent!
    r2 = launcher.reconcile_pending_intents(
        registry=reg_amb, list_by_request_id_fn=lambda **_k: [],
        now_utc_fn=lambda: created_t + 1300.0, intent_expiry_grace_sec=600.0,
    )
    assert r2["not_found"] == 1 and len(reg_amb.list_pending_intents()) == 0

    # 22c. Watchdog persists through idle iterations AND transient errors until explicit stop!
    reg_idle = launcher.SubmissionRegistry(local_path=tmp_path / "reg_idle.jsonl")
    stop_ev = threading.Event()
    polls = {"n": 0}

    def _lister_flaky(**_k: Any) -> list[dict[str, Any]]:
        polls["n"] += 1
        if polls["n"] == 2:
            raise RuntimeError("transient RPC timeout")
        if polls["n"] >= 3:
            stop_ev.set()
        return []

    # Add an ambiguous intent so lister is invoked cleanly across idle loops, then check 3+ iterations!
    reg_idle.record_intent(
        request_id="req-idle-1", project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name="capri-ar-vx_round2-r1-a1", labels={"project": "capri", "capri_request_id": "req-idle-1"},
        mode="ar-trial", reserved_usd=2.5, max_runtime_sec=600, round_id="vx_round2",
    )
    # Also test pure idle (0 active, 0 intents) stays running until stop_ev!
    idle_empty = launcher.SubmissionRegistry(local_path=tmp_path / "reg_idle_empty.jsonl")
    stop_idle = threading.Event()
    sleep_calls = {"n": 0}

    def _sleep_idle(_s: float) -> None:
        sleep_calls["n"] += 1
        if sleep_calls["n"] >= 3:
            stop_idle.set()

    wd_idle_res = launcher.run_watchdog(
        project=launcher.DEFAULT_GCP_PROJECT,
        registry=idle_empty,
        once=False,
        stop_event=stop_idle,
        sleep_fn=_sleep_idle,
    )
    assert wd_idle_res["iterations"] == 3  # 3 idle passes + 3 sleeps -> stops on stop_event!

    # Test watchdog surviving outer transient RPC/GCS exception (e.g. during sync_from_gcs) without exiting!
    sync_calls = {"n": 0}
    orig_sync = reg_idle.sync_from_gcs

    def _flaky_sync(**k: Any) -> None:
        sync_calls["n"] += 1
        if sync_calls["n"] == 1:
            raise RuntimeError("transient GCS error")
        orig_sync(**k)
        if sync_calls["n"] >= 3:
            stop_ev.set()

    with monkeypatch.context() as mp:
        mp.setattr(reg_idle, "sync_from_gcs", _flaky_sync)
        wd_err_res = launcher.run_watchdog(
            project=launcher.DEFAULT_GCP_PROJECT,
            registry=reg_idle,
            once=False,
            stop_event=stop_ev,
            list_by_request_id_fn=_lister_flaky,
            sleep_fn=lambda _s: None,
        )
    assert wd_err_res["transient_errors"] >= 1 and wd_err_res["iterations"] >= 3


# ---------------------------------------------------------------------------
# 23. VERTEX3 Fix 4: Attempt-local failed status (never clobber winner) & versioned #generation recipe download
# ---------------------------------------------------------------------------


def test_23_ar_failed_attempt_status_attempt_local_and_versioned_recipe_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from train import stage_c_driver
    from vertex import entrypoint

    y1_bytes = (REPO_ROOT / "ar" / "rounds" / "round1" / "01_r1_00_baseline_v1_e2.yaml").read_bytes()
    y1_sha = hashlib.sha256(y1_bytes).hexdigest()
    copied_srcs: list[str] = []
    published_uris: list[str] = []

    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", lambda **k: {"gpu_name": "NVIDIA A100"})
    monkeypatch.setattr(stage_c_driver, "verify_stage_b_dataset_hashes", lambda *a, **k: {})
    monkeypatch.setattr(entrypoint, "verify_full_pinned_snapshot_local", lambda *a, **k: None)
    monkeypatch.setattr(entrypoint, "_run_gcloud", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "not found"))
    monkeypatch.setattr(entrypoint, "load_existing_ledger", lambda *a, **k: [])
    monkeypatch.setattr(entrypoint, "_upload_immutable_artifact", lambda *a, **k: {"sha256": "0" * 64})
    monkeypatch.setattr(
        entrypoint,
        "_gcloud_cp",
        lambda src, dst, **k: (
            copied_srcs.append(str(src)),
            (Path(dst).write_bytes(y1_bytes) if str(dst).endswith(".yaml") else Path(dst).write_text("{}\n")) if not str(dst).startswith("gs://") else 0,
        )[-1],
    )
    monkeypatch.setattr(entrypoint, "_publish_json_gcs", lambda payload, uri, **k: published_uris.append(uri))
    monkeypatch.setattr(entrypoint, "_run_cancellable_trial_subprocess", lambda *a, **k: (1, False))

    snap = tmp_path / "snap_23"
    snap.mkdir()
    rc = entrypoint.run_vertex_ar_trial(
        entrypoint.parse_args([
            "--mode", "ar-trial",
            "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--round-id", "vx_round2",
            "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01_r1_00_baseline_v1_e2.yaml",
            "--recipe-sha256", y1_sha,
            "--recipe-generation", "777",
            "--base-model", str(snap),
            "--work-dir", str(tmp_path / "w_23"),
            "--skip-code-manifest",
        ])
    )
    assert rc == 1
    assert any(s.endswith(".yaml#777") for s in copied_srcs), f"Must fetch versioned #generation recipe URI: {copied_srcs}"
    assert published_uris, "Expected attempt-local failed status publish"
    assert all("/vertex_trials/" not in u and "/autoresearch/results/" in u for u in published_uris), (
        f"Failed attempt MUST NOT overwrite shared vertex_trials/.../status.json: {published_uris}"
    )

    # Live worker MUST require --recipe-generation
    with pytest.raises(ValueError, match="recipe-generation|recipe_generation"):
        entrypoint.run_vertex_ar_trial(
            entrypoint.parse_args([
                "--mode", "ar-trial",
                "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
                "--round-id", "vx_round2",
                "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01_r1_00_baseline_v1_e2.yaml",
                "--recipe-sha256", y1_sha,
                "--base-model", str(snap),
                "--work-dir", str(tmp_path / "w_23_nogen"),
                "--skip-code-manifest",
            ])
        )


# ---------------------------------------------------------------------------
# 24. VERTEX3 Fix 5: AR round DONE requires 9 comparable OK/DQ results; INCOMPLETE -> round INCOMPLETE
# ---------------------------------------------------------------------------


def test_24_ar_round_requires_9_comparable_ok_dq_and_flags_incomplete(tmp_path: Path) -> None:
    from vertex import launcher

    def _run_round_with_statuses(statuses: dict[str, str], **kwargs: Any) -> dict[str, Any]:
        reg = launcher.SubmissionRegistry(local_path=tmp_path / f"reg_{len(statuses)}_{len(kwargs)}.jsonl")
        cnt = {"n": 0}
        specs = [
            {
                "recipe_id": rid,
                "recipe_gcs_uri": f"gs://capri-vertex-0673870453/capri-gemma4-e4b/q/{rid}.yaml",
            }
            for rid in statuses
        ]

        def _create(spec: dict[str, Any]) -> launcher.VertexJobHandle:
            cnt["n"] += 1
            reg_name = spec["region"]
            rn = f"projects/249916677093/locations/{reg_name}/customJobs/{cnt['n']}"
            reg.record_intent(
                request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region=reg_name,
                display_name=spec["displayName"], labels=spec["labels"], mode="ar-trial",
                reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
                round_id="vx_round2", recipe_id=spec["recipe_id"],
            )
            reg.record_submission(
                request_id=spec["request_id"], resource_name=rn, project=launcher.DEFAULT_GCP_PROJECT, region=reg_name,
                display_name=spec["displayName"], labels=spec["labels"], mode="ar-trial",
                reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"],
                round_id="vx_round2", recipe_id=spec["recipe_id"],
            )
            return launcher.VertexJobHandle(rn, spec["displayName"], reg_name, spec["labels"])

        return launcher.run_ar_round_orchestrator(
            round_id="vx_round2",
            recipe_specs=specs,
            project=launcher.DEFAULT_GCP_PROJECT,
            regions=["us-central1", "europe-west4", "asia-southeast1"],
            image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
            gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
            poll_interval_sec=0.01,
            max_preemptions=0,
            registry=reg,
            colab_ledger_gcs="",
            reserve_round_gpu_fn=lambda **k: None,
            verify_smoke_fn=lambda **k: {"status": "OK"},
            create_fn=_create,
            describe_fn=lambda h: {"name": h.resource_name, "displayName": h.display_name, "labels": h.labels, "state": "JOB_STATE_SUCCEEDED"},
            read_status_fn=lambda rid: _mock_valid_trial_status(rid, status=statuses[rid], round_id="vx_round2"),
            **kwargs,
        )

    # Fewer than 9 comparable results -> INCOMPLETE by default (even if all 2 succeeded OK!)
    few = _run_round_with_statuses({"r1": "OK", "r2": "OK"})
    assert few["status"] == "INCOMPLETE"
    assert few["comparable_count"] == 2 and few["required_comparable_count"] == 9

    # 8 OK/DQ + 1 INCOMPLETE -> round status MUST be INCOMPLETE (not DONE!)
    with_inc = _run_round_with_statuses({f"r{i}": ("INCOMPLETE" if i == 9 else "OK") for i in range(1, 10)})
    assert with_inc["status"] == "INCOMPLETE"
    assert "r9" in with_inc["incomplete"] and "r9" not in with_inc["completed"]
    assert with_inc["comparable_count"] == 8

    # Exactly 9 comparable OK/DISQUALIFIED results -> DONE!
    nine_ok = _run_round_with_statuses({f"r{i}": ("DISQUALIFIED" if i == 9 else "OK") for i in range(1, 10)})
    assert nine_ok["status"] == "DONE"
    assert nine_ok["comparable_count"] == 9


# ---------------------------------------------------------------------------
# 25. VERTEX3 Fix 6: Export-only recovery restores and verifies best checkpoint into expected path before export
# ---------------------------------------------------------------------------


def test_25_export_only_recovery_restores_and_verifies_best_checkpoint_before_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from train import stage_c_driver
    from train import train_sft_qlora as sft
    from vertex import entrypoint

    v2_cfg = json.loads((REPO_ROOT / "configs" / "sft_v2.json").read_text(encoding="utf-8"))
    spot_cfg = tmp_path / "spot_25.json"
    spot_cfg.write_text(json.dumps({**v2_cfg, "run_name": "capri-sft-v3", "allow_resume": True, "save_steps": 25, "eval_steps": 25}), encoding="utf-8")

    work_dir = tmp_path / "new_vm_work"
    stale_best_ckpt = "/old_preempted_vm/outputs/capri-sft-v3/checkpoint-244"
    adapter_gcs_src = tmp_path / "adapter_25"
    adapter_gcs_src.mkdir()
    (adapter_gcs_src / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter_gcs_src / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter_gcs_src / "training_manifest.json").write_text(
        json.dumps({
            "base_model": "google/gemma-4-E4B-it",
            "completed_full_epochs": True,
            "completed_epochs": 2.0,
            "best_model_checkpoint": stale_best_ckpt,
            "best_eval_loss": 0.35,
            "lm_only_lora_verified": True,
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", lambda **k: {"gpu_name": "NVIDIA A100"})
    monkeypatch.setattr(stage_c_driver, "verify_stage_b_dataset_hashes", lambda *a, **k: {})
    monkeypatch.setattr(stage_c_driver, "verify_export_bundle_checksums", lambda *a, **k: {"verified": True})
    monkeypatch.setattr(entrypoint, "verify_full_pinned_snapshot_local", lambda *a, **k: None)
    monkeypatch.setattr(entrypoint, "_publish_json_gcs", lambda *a, **k: None)
    monkeypatch.setattr(entrypoint, "_gcloud_cp", lambda src, dst, **k: Path(dst).write_text("{}\n") if not str(dst).startswith("gs://") else 0)

    snap_dir = tmp_path / "hf_snap_25"
    snap_dir.mkdir()
    sft_args = entrypoint.parse_args([
        "--mode", "sft",
        "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        "--config", str(spot_cfg),
        "--base-model", str(snap_dir),
        "--work-dir", str(work_dir),
        "--skip-code-manifest",
    ])

    # 25a. If best checkpoint is missing in GCS checkpoints/, MUST fail closed BEFORE calling export_gguf.py!
    def _fake_gcloud_missing_ckpt(args: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
        if args[:2] == ["storage", "cat"] and args[2].endswith("/adapter/training_manifest.json"):
            return subprocess.CompletedProcess(args, 0, (adapter_gcs_src / "training_manifest.json").read_text(), "")
        if args[:2] == ["storage", "cp"] and "/adapter/*" in args[-2]:
            dst = Path(args[-1])
            dst.mkdir(parents=True, exist_ok=True)
            for item in adapter_gcs_src.iterdir():
                (dst / item.name).write_bytes(item.read_bytes())
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, 1, "", "not found")

    export_cmds: list[list[str]] = []
    monkeypatch.setattr(entrypoint, "_run_gcloud", _fake_gcloud_missing_ckpt)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: (export_cmds.append(list(cmd)), subprocess.CompletedProcess(cmd, 0, "", ""))[1])
    with pytest.raises((FileNotFoundError, RuntimeError, ValueError)):
        entrypoint.run_vertex_sft(sft_args)
    assert export_cmds == []

    # 25b. When checkpoints/checkpoint-244 exists with valid hash manifest, worker restores & verifies it into
    # new_vm_work/outputs/capri-sft-v3/checkpoint-244 AND updates final_adapter/training_manifest.json so export_gguf passes!
    files_sha = {fn: hashlib.sha256(b"{}").hexdigest() for fn in list(stage_c_driver.REQUIRED_RESUME_CHECKPOINT_FILES) + [sft.SAMPLER_STATE_FILENAME]}

    def _fake_gcloud_with_ckpt(args: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
        if args[:2] == ["storage", "cat"] and "/checkpoints/checkpoint-244/" in args[2]:
            return subprocess.CompletedProcess(args, 0, json.dumps({"global_step": 244, "files_sha256": files_sha}), "")
        if args[:2] == ["storage", "cp"] and "/checkpoints/checkpoint-244/*" in args[-2]:
            dst = Path(args[-1])
            dst.mkdir(parents=True, exist_ok=True)
            for fn in list(stage_c_driver.REQUIRED_RESUME_CHECKPOINT_FILES) + [sft.SAMPLER_STATE_FILENAME]:
                (dst / fn).write_text("{}", encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        return _fake_gcloud_missing_ckpt(args, **k)

    monkeypatch.setattr(entrypoint, "_run_gcloud", _fake_gcloud_with_ckpt)
    assert entrypoint.run_vertex_sft(sft_args) == 0
    expected_best = work_dir / "outputs" / "capri-sft-v3" / "checkpoint-244"
    assert expected_best.is_dir()
    local_manifest = json.loads((work_dir / "outputs" / "capri-sft-v3" / "final_adapter" / "training_manifest.json").read_text())
    assert local_manifest["best_model_checkpoint"] == str(expected_best)
    assert any("export_gguf.py" in " ".join(c) for c in export_cmds)


# ---------------------------------------------------------------------------
# 26. VERTEX3 Fix 7: Smoke retries=0 and rejects NaN / Inf / non-positive metrics
# ---------------------------------------------------------------------------


def test_26_smoke_zero_retries_and_rejects_nan_or_nonfinite_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import entrypoint, launcher

    # 26a. _validate_smoke_metrics rejects NaN/Inf/non-positive deltas and non-finite losses
    with pytest.raises(RuntimeError, match="non-finite|NaN"):
        entrypoint._validate_smoke_metrics([2.0, float("nan")], 0.05)
    with pytest.raises(RuntimeError, match="non-finite|inf"):
        entrypoint._validate_smoke_metrics([float("inf"), 1.0], 0.05)
    with pytest.raises(RuntimeError, match="finite positive|weight delta"):
        entrypoint._validate_smoke_metrics([2.0, 1.5], float("nan"))
    with pytest.raises(RuntimeError, match="finite positive|weight delta"):
        entrypoint._validate_smoke_metrics([2.0, 1.5], float("inf"))
    with pytest.raises(RuntimeError, match="finite positive|weight delta"):
        entrypoint._validate_smoke_metrics([2.0, 1.5], 0.0)
    entrypoint._validate_smoke_metrics([2.1, 1.9], 0.01)

    # 26b. Launcher --mode smoke sets max_preemptions=0 (at most 1 attempt total, retries=0)
    assert launcher.DEFAULT_SMOKE_MAX_PREEMPTIONS == 0
    reg = launcher.SubmissionRegistry(local_path=tmp_path / "reg_smoke_0.jsonl")
    smoke_attempts: list[str] = []

    def _fake_smoke_create(spec: dict[str, Any]) -> launcher.VertexJobHandle:
        rn = f"projects/249916677093/locations/us-central1/customJobs/{len(smoke_attempts) + 1}"
        smoke_attempts.append(rn)
        reg.record_intent(
            request_id=spec["request_id"], project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=spec["displayName"], labels=spec["labels"], mode="smoke",
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"], round_id="smoke",
        )
        reg.record_submission(
            request_id=spec["request_id"], resource_name=rn, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=spec["displayName"], labels=spec["labels"], mode="smoke",
            reserved_usd=spec["estimated_max_cost_usd"], max_runtime_sec=spec["sched_timeout_sec"], round_id="smoke",
        )
        return launcher.VertexJobHandle(rn, spec["displayName"], "us-central1", spec["labels"])

    res_smoke = launcher.run_single_job_orchestrator(
        mode="smoke",
        build_spec_fn=lambda r, _att: launcher.build_smoke_job_spec(
            project=launcher.DEFAULT_GCP_PROJECT,
            region=r,
            image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
            gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        ),
        project=launcher.DEFAULT_GCP_PROJECT,
        regions=["us-central1", "europe-west4"],
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        poll_interval_sec=0.01,
        max_preemptions=launcher.DEFAULT_SMOKE_MAX_PREEMPTIONS,
        registry=reg,
        create_fn=_fake_smoke_create,
        describe_fn=lambda h: {"name": h.resource_name, "displayName": h.display_name, "labels": h.labels, "state": "JOB_STATE_FAILED"},
    )
    assert res_smoke["status"] == "FAILED"
    assert len(smoke_attempts) == 1

    # Also verify launcher.main(..., --mode smoke) passes max_preemptions=0!
    captured_mp: list[int] = []
    with monkeypatch.context() as mp:
        mp.setattr(launcher, "SubmissionRegistry", lambda **k: reg)
        mp.setattr(
            launcher,
            "run_single_job_orchestrator",
            lambda **k: (captured_mp.append(int(k["max_preemptions"])), {"status": "DONE"})[1],
        )
        rc = launcher.main([
            "--mode", "smoke",
            "--image-uri", "us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
            "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
        ])
    assert rc == 0 and captured_mp == [0]


# ---------------------------------------------------------------------------
# 27. VERTEX4 Fix 1: Server-side REST filter on Vertex List API + exact intent DN match
# ---------------------------------------------------------------------------


def test_27_rest_list_api_server_filter_exact_intent_match_and_reconcile_dn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import urllib.parse
    from vertex import launcher

    seen_urls: list[str] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> "_FakeResp":
            return self
        def __exit__(self, *a: Any) -> None:
            return None

    rn = "projects/249916677093/locations/us-central1/customJobs/771"
    dn = "capri-ar-vx_round2-r1-a1"
    req_id = "req-rest-771"

    def _fake_urlopen(req_obj: Any, timeout: float = 0.0) -> _FakeResp:
        url = req_obj.full_url if hasattr(req_obj, "full_url") else str(req_obj)
        seen_urls.append(url)
        return _FakeResp(json.dumps({
            "customJobs": [{
                "name": rn,
                "displayName": dn,
                "labels": {"project": "capri", "capri_request_id": req_id},
                "state": "JOB_STATE_RUNNING",
            }]
        }).encode("utf-8"))

    monkeypatch.setattr(launcher, "_get_gcp_access_token", lambda: "fake-token")
    monkeypatch.setattr(launcher.urllib.request, "urlopen", _fake_urlopen)
    # gcloud ai custom-jobs list MUST NOT be used (SDK filters client-side)!
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Must use Vertex REST List API, not gcloud list!")),
    )

    found = launcher._list_capri_jobs_by_request_id(
        project=launcher.DEFAULT_GCP_PROJECT, region="us-central1", request_id=req_id
    )
    assert len(found) == 1 and found[0]["name"] == rn
    assert len(seen_urls) == 1
    parsed = urllib.parse.urlparse(seen_urls[0])
    assert parsed.netloc == "us-central1-aiplatform.googleapis.com"
    qs = urllib.parse.parse_qs(parsed.query)
    assert "filter" in qs
    assert 'labels.project="capri"' in qs["filter"][0]
    assert f'labels.capri_request_id="{req_id}"' in qs["filter"][0]

    # Reconcile MUST NOT adopt a mismatched displayName returned by API!
    reg_rec = launcher.SubmissionRegistry(local_path=tmp_path / "reg_rec_dn.jsonl")
    reg_rec.record_intent(
        request_id="req-mismatch-dn", project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name="capri-ar-vx_round2-expected", labels={"project": "capri", "capri_request_id": "req-mismatch-dn"},
        mode="ar-trial", reserved_usd=2.5, max_runtime_sec=600, round_id="vx_round2",
    )
    rec_out = launcher.reconcile_pending_intents(
        registry=reg_rec,
        list_by_request_id_fn=lambda **_k: [{
            "name": "projects/249916677093/locations/us-central1/customJobs/9999",
            "displayName": "capri-ar-vx_round2-HIJACKED",
            "labels": {"project": "capri", "capri_request_id": "req-mismatch-dn"},
        }],
        now_utc_fn=lambda: 0.0,
    )
    assert rec_out["reconciled_created"] == 0 and reg_rec.entries == {}


# ---------------------------------------------------------------------------
# 28. VERTEX4 Fix 2: Atomic GCS generation read, ordered replay (INTENT before CREATED, terminal STATE kept)
# ---------------------------------------------------------------------------


def test_28_registry_cas_replay_preserves_intent_created_order_and_terminal_state(tmp_path: Path) -> None:
    from vertex import launcher

    rn1 = "projects/249916677093/locations/us-central1/customJobs/101"
    rn2 = "projects/249916677093/locations/us-central1/customJobs/102"
    ev_intent1 = {
        "schema_version": 2, "event_id": "e1", "timestamp_utc": "2026-12-07T08:00:00Z",
        "event_type": "INTENT", "request_id": "req-1", "project": launcher.DEFAULT_GCP_PROJECT,
        "region": "us-central1", "display_name": "capri-ar-vx_r2-r1-a1",
        "labels": {"project": "capri", "capri_request_id": "req-1"}, "mode": "ar-trial",
        "round_id": "vx_r2", "reserved_usd": 2.5, "max_runtime_sec": 3600,
    }
    ev_created1 = {
        "schema_version": 2, "event_id": "e2", "timestamp_utc": "2026-12-07T08:00:05Z",
        "event_type": "CREATED", "request_id": "req-1", "resource_name": rn1,
        "project": launcher.DEFAULT_GCP_PROJECT, "region": "us-central1",
        "display_name": "capri-ar-vx_r2-r1-a1",
        "labels": {"project": "capri", "capri_request_id": "req-1"}, "mode": "ar-trial",
        "round_id": "vx_r2", "reserved_usd": 2.5, "max_runtime_sec": 3600,
    }
    ev_state1_done = {
        "schema_version": 2, "event_id": "e3", "timestamp_utc": "2026-12-07T08:10:00Z",
        "event_type": "STATE", "resource_name": rn1, "state": "JOB_STATE_SUCCEEDED", "billed_usd": 0.42,
    }
    ev_intent2 = {
        **ev_intent1, "event_id": "e4", "request_id": "req-2", "display_name": "capri-ar-vx_r2-r2-a1",
        "labels": {"project": "capri", "capri_request_id": "req-2"},
    }
    ev_created2 = {
        **ev_created1, "event_id": "e5", "request_id": "req-2", "resource_name": rn2,
        "display_name": "capri-ar-vx_r2-r2-a1", "labels": {"project": "capri", "capri_request_id": "req-2"},
    }
    ev_state2_fail = {
        "schema_version": 2, "event_id": "e6", "timestamp_utc": "2026-12-07T08:11:00Z",
        "event_type": "STATE", "resource_name": rn2, "state": "JOB_STATE_FAILED", "billed_usd": 0.30,
    }

    # Local initially had e1, e2 (INTENT1, CREATED1). Remote has e1..e6 (including e3 SUCCEEDED & e4..e6 FAILED)!
    local_p = tmp_path / "reg_replay.jsonl"
    local_p.write_text("".join(json.dumps(x) + "\n" for x in [ev_intent1, ev_created1]), encoding="utf-8")

    remote_state = {"gen": "6", "text": "".join(json.dumps(x) + "\n" for x in [ev_intent1, ev_created1, ev_state1_done, ev_intent2, ev_created2, ev_state2_fail])}

    def _read_with_gen(_uri: str) -> tuple[str, str | None]:
        return str(remote_state["gen"]), str(remote_state["text"])

    def _cas_upload(src: str, _dst: str, *, if_generation_match: str | None = None, **_k: Any) -> int:
        assert if_generation_match == "6"
        remote_state["text"] = Path(src).read_text(encoding="utf-8")
        remote_state["gen"] = "7"
        return 0

    reg = launcher.SubmissionRegistry(
        local_path=local_p,
        gcs_uri="gs://capri-vertex-0673870453/capri-gemma4-e4b/vertex_registry/submissions.jsonl",
        read_gcs_with_gen_fn=_read_with_gen,
        upload_gcs_cas_fn=_cas_upload,
    )
    reg.record_intent(
        request_id="req-3", project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name="capri-ar-vx_r2-r3-a1", labels={"project": "capri", "capri_request_id": "req-3"},
        mode="ar-trial", round_id="vx_r2", reserved_usd=2.5, max_runtime_sec=3600,
    )

    replayed_types = [(e.get("request_id") or e.get("resource_name"), e["event_type"]) for e in reg.events]
    # INTENT must ALWAYS precede CREATED, and terminal STATEs must NEVER be dropped!
    idx_i1 = next(i for i, e in enumerate(reg.events) if e["event_id"] == "e1")
    idx_c1 = next(i for i, e in enumerate(reg.events) if e["event_id"] == "e2")
    idx_s1 = next(i for i, e in enumerate(reg.events) if e["event_id"] == "e3")
    assert idx_i1 < idx_c1 < idx_s1, f"Causal order broken: {replayed_types}"
    assert reg.entries[rn1]["terminal"] is True and reg.entries[rn1]["state"] == "JOB_STATE_SUCCEEDED"
    assert reg.entries[rn2]["terminal"] is True and reg.entries[rn2]["state"] == "JOB_STATE_FAILED"
    assert "req-3" in reg.intents


# ---------------------------------------------------------------------------
# 29. VERTEX4 Fix 3: Independent launcher heartbeat liveness & non-CLEAN cleanup on pending
# ---------------------------------------------------------------------------


def test_29_watchdog_independent_heartbeat_and_cleanup_pending_on_unresolved_intents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import launcher

    # 29a. Watchdog detects stale/dead launcher heartbeat WITHOUT any ROUND_TERMINAL event!
    reg = launcher.SubmissionRegistry(local_path=tmp_path / "reg_hb.jsonl")
    rn_live = "projects/249916677093/locations/us-central1/customJobs/201"
    rn_dead = "projects/249916677093/locations/us-central1/customJobs/202"
    hb_live_uri = "gs://capri-vertex-0673870453/capri-gemma4-e4b/vertex_registry/heartbeats/hb_live.json"
    hb_dead_uri = "gs://capri-vertex-0673870453/capri-gemma4-e4b/vertex_registry/heartbeats/hb_dead.json"

    for rn, req_id, hb_uri in [(rn_live, "req-hb-live", hb_live_uri), (rn_dead, "req-hb-dead", hb_dead_uri)]:
        reg.record_intent(
            request_id=req_id, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=f"capri-ar-vx_hb-{req_id}-a1", labels={"project": "capri", "capri_request_id": req_id},
            mode="ar-trial", reserved_usd=2.5, max_runtime_sec=7200, round_id="vx_hb",
            heartbeat_gcs_uri=hb_uri, heartbeat_ttl_sec=120.0,
        )
        reg.record_submission(
            request_id=req_id, resource_name=rn, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=f"capri-ar-vx_hb-{req_id}-a1", labels={"project": "capri", "capri_request_id": req_id},
            mode="ar-trial", reserved_usd=2.5, max_runtime_sec=7200, round_id="vx_hb",
            heartbeat_gcs_uri=hb_uri, heartbeat_ttl_sec=120.0,
        )
    assert reg.terminal_rounds == {}  # NO ROUND_TERMINAL exists (SIGKILL'd launcher!)

    from datetime import datetime, timezone
    now_ref = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc).timestamp()

    def _read_hb(uri: str) -> dict[str, Any] | None:
        if uri == hb_live_uri:
            return {"status": "ALIVE", "timestamp_utc": "2026-12-07T09:59:30Z", "heartbeat_ttl_sec": 120.0}
        if uri == hb_dead_uri:
            return {"status": "ALIVE", "timestamp_utc": "2026-12-07T09:50:00Z", "heartbeat_ttl_sec": 120.0}
        return None

    wd_cancelled: list[str] = []
    wd_out = launcher.run_watchdog(
        project=launcher.DEFAULT_GCP_PROJECT,
        registry=reg,
        once=True,
        describe_fn=lambda h: {
            "name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
            "state": "JOB_STATE_RUNNING", "createTime": "2026-12-07T09:49:00Z", "startTime": "2026-12-07T09:50:00Z",
        },
        cancel_fn=lambda h: wd_cancelled.append(h.resource_name),
        read_heartbeat_fn=_read_hb,
        now_utc_fn=lambda: now_ref,
    )
    assert rn_dead in wd_cancelled and rn_live not in wd_cancelled
    assert wd_out["cancel_reasons"][rn_dead] == "dead_launcher_heartbeat"

    # 29b. Cleanup MUST NOT return CLEAN while an unresolved INTENT remains!
    reg_clean = launcher.SubmissionRegistry(local_path=tmp_path / "reg_clean_pend.jsonl")
    reg_clean.record_intent(
        request_id="req-unres-1", project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name="capri-ar-vx_r2-r1-a1", labels={"project": "capri", "capri_request_id": "req-unres-1"},
        mode="ar-trial", reserved_usd=2.5, max_runtime_sec=600, round_id="vx_r2",
    )
    created_t = launcher._parse_iso_utc(reg_clean.intents["req-unres-1"]["created_utc"])
    assert created_t is not None
    clean_res = launcher.run_cleanup(
        project=launcher.DEFAULT_GCP_PROJECT,
        registry=reg_clean,
        list_by_request_id_fn=lambda **_k: [],
        now_utc_fn=lambda: created_t + 10.0,
    )
    assert clean_res["status"] != "CLEAN" and clean_res["status"] == "PENDING_CLEANUP"
    assert clean_res["unresolved_intents"] == ["req-unres-1"]


# ---------------------------------------------------------------------------
# 30. VERTEX4 Fix 4: INCOMPLETE rows attempt-scoped so retry attempt 2 runs and succeeds
# ---------------------------------------------------------------------------


def test_30_ar_incomplete_rows_attempt_scoped_so_retry_can_produce_comparable_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from train import stage_c_driver
    from vertex import entrypoint

    y1_bytes = (REPO_ROOT / "ar" / "rounds" / "round1" / "01_r1_00_baseline_v1_e2.yaml").read_bytes()
    y1_sha = hashlib.sha256(y1_bytes).hexdigest()

    # Attempt 1 committed INCOMPLETE for r1_00_baseline_v1_e2
    prior_entries = [{
        "round_id": "vx_round2",
        "trial_key": "vx_round2:r1_00_baseline_v1_e2:a1",
        "attempt_num": 1,
        "attempt_id": "attempt_1_incomplete",
        "recipe_id": "r1_00_baseline_v1_e2",
        "gpu_type": "A100",
        "status": "INCOMPLETE",
        "trial_index": 1,
    }]
    # Direct _find_committed_trial_row lookup for :a2 MUST ignore :a1's INCOMPLETE row!
    assert (
        entrypoint._find_committed_trial_row(
            prior_entries,
            round_id="vx_round2",
            recipe_id="r1_00_baseline_v1_e2",
            trial_key="vx_round2:r1_00_baseline_v1_e2:a2",
        )
        is None
    )

    subprocess_called = {"hit": False}
    remote_ledger = list(prior_entries)
    gen = {"v": 1}

    monkeypatch.setattr(stage_c_driver, "run_cuda_preflight", lambda **k: {"gpu_name": "NVIDIA A100"})
    monkeypatch.setattr(stage_c_driver, "verify_stage_b_dataset_hashes", lambda *a, **k: {})
    monkeypatch.setattr(entrypoint, "verify_full_pinned_snapshot_local", lambda *a, **k: None)
    monkeypatch.setattr(entrypoint, "_run_gcloud", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "not found"))
    monkeypatch.setattr(entrypoint, "get_gcs_object_generation", lambda *a, **k: str(gen["v"]))
    monkeypatch.setattr(entrypoint, "load_existing_ledger", lambda *a, **k: [dict(r) for r in remote_ledger])
    monkeypatch.setattr(entrypoint, "_upload_immutable_artifact", lambda *a, **k: {"sha256": "0" * 64})
    monkeypatch.setattr(entrypoint, "_publish_json_gcs", lambda *a, **k: None)

    def _cp(src: str, dst: str, if_generation_match: str | None = None, **k: Any) -> int:
        if str(dst).endswith("vertex_ledger.jsonl"):
            assert if_generation_match == str(gen["v"])
            remote_ledger[:] = [json.loads(ln) for ln in Path(src).read_text().splitlines() if ln.strip()]
            gen["v"] += 1
        elif not str(dst).startswith("gs://"):
            Path(dst).write_bytes(y1_bytes) if str(dst).endswith(".yaml") else Path(dst).write_text("{}\n")
        return 0

    monkeypatch.setattr(entrypoint, "_gcloud_cp", _cp)
    monkeypatch.setattr(
        entrypoint,
        "_run_cancellable_trial_subprocess",
        lambda cmd, **k: (
            subprocess_called.update(hit=True),
            Path(cmd[cmd.index("--out-dir") + 1]).mkdir(parents=True, exist_ok=True),
            (Path(cmd[cmd.index("--out-dir") + 1]) / "trial_result.json").write_text(
                json.dumps({"status": "OK", "training": {"steps": 16, "fixed_steps": 16, "scheduler_horizon_matched": True}, "metrics": {"score": 0.81, "disqualified": False}}),
                encoding="utf-8",
            ),
            (0, False),
        )[-1],
    )

    snap = tmp_path / "snap_30"
    snap.mkdir()
    rc = entrypoint.run_vertex_ar_trial(
        entrypoint.parse_args([
            "--mode", "ar-trial",
            "--gcs-root", "gs://capri-vertex-0673870453/capri-gemma4-e4b",
            "--round-id", "vx_round2",
            "--attempt-num", "2",
            "--recipe-gcs-uri", "gs://capri-vertex-0673870453/capri-gemma4-e4b/autoresearch/queue/01_r1_00_baseline_v1_e2.yaml",
            "--recipe-sha256", y1_sha,
            "--recipe-generation", "15",
            "--base-model", str(snap),
            "--work-dir", str(tmp_path / "w_30"),
            "--skip-code-manifest",
        ])
    )
    assert rc == 0 and subprocess_called["hit"] is True
    assert len(remote_ledger) == 2
    assert remote_ledger[1]["trial_key"] == "vx_round2:r1_00_baseline_v1_e2:a2"
    assert remote_ledger[1]["status"] == "OK"


# ---------------------------------------------------------------------------
# 31. VERTEX4 Fix 5: Smoke digest verifier requires >=2 finite losses and finite positive delta
# ---------------------------------------------------------------------------


def test_31_smoke_digest_verifier_requires_two_finite_losses_and_positive_weight_delta() -> None:
    from vertex import launcher

    d_hex = "c" * 64
    img = f"us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:{d_hex}"
    base_ok = {
        "status": "OK",
        "gpu_type": "A100",
        "quant": "nf4",
        "optimizer": "paged_adamw_8bit",
        "weights_updated": True,
        "image_digest": f"sha256:{d_hex}",
    }

    # Missing both metrics -> MUST FAIL
    with pytest.raises(RuntimeError, match="losses|missing|2"):
        launcher.verify_smoke_passed_for_image(
            image_uri=img, gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
            read_json_fn=lambda _u: dict(base_ok),
        )
    # Only 1 loss -> MUST FAIL
    with pytest.raises(RuntimeError, match="losses|2"):
        launcher.verify_smoke_passed_for_image(
            image_uri=img, gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
            read_json_fn=lambda _u: {**base_ok, "losses": [2.0], "max_weight_delta": 0.05},
        )
    # Missing weight delta -> MUST FAIL
    with pytest.raises(RuntimeError, match="max_weight_delta|weight delta"):
        launcher.verify_smoke_passed_for_image(
            image_uri=img, gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
            read_json_fn=lambda _u: {**base_ok, "losses": [2.0, 1.8]},
        )
    # Valid 2 finite losses + positive delta -> PASS
    ok = launcher.verify_smoke_passed_for_image(
        image_uri=img, gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        read_json_fn=lambda _u: {**base_ok, "losses": [2.0, 1.8], "max_weight_delta": 0.05},
    )
    assert ok["status"] == "OK"


# ---------------------------------------------------------------------------
# 32. VERTEX4 Fix 6: Dockerfile without heredoc + GCS_ONLY Cloud Build logging
# ---------------------------------------------------------------------------


def test_32_dockerfile_no_heredoc_uses_verify_image_and_cloudbuild_gcs_logging() -> None:
    dockerfile_txt = (REPO_ROOT / "vertex" / "Dockerfile").read_text(encoding="utf-8")
    cloudbuild_txt = (REPO_ROOT / "vertex" / "cloudbuild.yaml").read_text(encoding="utf-8")
    verify_py = REPO_ROOT / "vertex" / "verify_image.py"

    assert verify_py.is_file(), f"Missing {verify_py}"
    assert "<<" not in dockerfile_txt, "Dockerfile must NOT contain heredoc syntax (Docker 20.10 Cloud Build incompatibility)"
    assert "vertex/verify_image.py" in dockerfile_txt
    assert "GCS_ONLY" in cloudbuild_txt
    assert "gs://capri-vertex-0673870453/cloudbuild-logs" in cloudbuild_txt
    assert "_SOURCE_SHA" in cloudbuild_txt
    assert "SOURCE_GIT_SHA" in dockerfile_txt


# ---------------------------------------------------------------------------
# 33. VERTEX4 Fix 7: Source SHA stamped into image manifest and observed by AR audit
# ---------------------------------------------------------------------------


def test_33_cloudbuild_source_sha_stamped_into_manifest_and_used_by_ar_audit(tmp_path: Path) -> None:
    from ar import build_code_manifest, run_trial

    # Copy tracked files (WITHOUT .git/) to simulate container filesystem
    fake_repo = tmp_path / "container_repo"
    for rel in build_code_manifest.TRACKED_CODE_FILES:
        src = REPO_ROOT / rel
        dst = fake_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())

    stamped_sha = "1234567890abcdef1234567890abcdef12345678"
    manifest = build_code_manifest.build_code_manifest_dict(fake_repo, git_commit=stamped_sha)
    mf_path = fake_repo / "ar" / "code_manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Test --stamp-git-commit updates git_commit cleanly and verifies!
    new_sha = "fedcba0987654321fedcba0987654321fedcba09"
    rc = build_code_manifest.main(["--manifest-out", str(mf_path), "--repo-root", str(fake_repo), "--stamp-git-commit", new_sha])
    assert rc == 0
    verified = build_code_manifest.verify_code_manifest(fake_repo, manifest_path=mf_path)
    assert verified["git_commit"] == new_sha

    # AR trial audit in .git-less container sees exact stamped_sha!
    prov = run_trial._resolve_audit_info(repo_root=fake_repo, code_manifest_path=mf_path, skip_code_manifest=False)
    assert prov["git_commit"] == new_sha
    assert prov["code_manifest_verified"] is True


# ---------------------------------------------------------------------------
# 34. VERTEX6 Fix A: Explicit venv interpreter in Dockerfile (no PEP 668 error) & verify_image.py check
# ---------------------------------------------------------------------------


def test_34_dockerfile_uses_explicit_venv_interpreter_and_verify_image_checks_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import verify_image

    dockerfile_txt = (REPO_ROOT / "vertex" / "Dockerfile").read_text(encoding="utf-8")
    assert "python3-venv" in dockerfile_txt
    assert "/usr/bin/python3 -m venv --system-site-packages /opt/capri-venv" in dockerfile_txt
    assert "/opt/capri-venv/bin/python -m pip install" in dockerfile_txt
    assert "/opt/capri-venv/bin/python -m pip check" in dockerfile_txt
    assert "/opt/capri-venv/bin/python /tmp/verify_image.py" in dockerfile_txt
    assert "/opt/capri-venv/bin/python -m ar.build_code_manifest" in dockerfile_txt
    assert 'ENTRYPOINT ["/opt/capri-venv/bin/python", "-m", "vertex.entrypoint"]' in dockerfile_txt
    assert "--break-system-packages" not in dockerfile_txt
    # Post-apt base python torch check ensures google-cloud-cli didn't hijack /usr/bin/python3
    assert '/usr/bin/python3 -c "import sys, torch' in dockerfile_txt

    # verify_image.verify_environment() must print sys.executable and fail on interpreter mismatch
    assert hasattr(verify_image, "verify_environment")
    monkeypatch.setenv("EXPECTED_PYTHON_EXECUTABLE", "/nonexistent/wrong/python")
    with pytest.raises(RuntimeError, match="sys.executable|interpreter|EXPECTED_PYTHON_EXECUTABLE"):
        verify_image.verify_environment()


# ---------------------------------------------------------------------------
# 35. VERTEX6 Fix B: Validate create/lost-create API candidates against INTENT
# ---------------------------------------------------------------------------


def test_35_lost_create_and_direct_create_validate_candidate_against_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import launcher

    spec = launcher.build_smoke_job_spec(
        project=launcher.DEFAULT_GCP_PROJECT,
        region="us-central1",
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "a" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
    )
    req_id = spec["request_id"]
    bad_rn = "projects/249916677093/locations/us-central1/customJobs/555001"

    # 35a. Lost-create response: list API returns mismatched displayName/extra labels -> MUST NOT bind INTENT!
    reg_lost = launcher.SubmissionRegistry(local_path=tmp_path / "reg_35a.jsonl")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "rpc timeout"))
    monkeypatch.setattr(
        launcher,
        "_list_capri_jobs_by_request_id",
        lambda **_k: [
            {
                "name": bad_rn,
                "displayName": "capri-other-unrelated-job",
                "labels": dict(spec["labels"]),
                "jobSpec": {},
            }
        ],
    )
    with pytest.raises(RuntimeError):
        launcher.gcloud_create_custom_job(spec, registry=reg_lost)
    assert reg_lost.entries == {}
    assert reg_lost.intents[req_id]["terminal"] is False

    # 35b. Lost-create response: mismatched intent labels (tampered mode) -> MUST NOT bind INTENT!
    bad_labels = dict(spec["labels"])
    bad_labels["mode"] = "tampered-mode"
    monkeypatch.setattr(
        launcher,
        "_list_capri_jobs_by_request_id",
        lambda **_k: [
            {
                "name": bad_rn,
                "displayName": spec["displayName"],
                "labels": bad_labels,
                "jobSpec": {},
            }
        ],
    )
    with pytest.raises(RuntimeError):
        launcher.gcloud_create_custom_job(spec, registry=reg_lost)
    assert reg_lost.entries == {}
    assert reg_lost.intents[req_id]["terminal"] is False

    # 35c. Direct create response missing displayName / wrong labels MUST NOT fall back to spec["displayName"]
    reg_direct = launcher.SubmissionRegistry(local_path=tmp_path / "reg_35c.jsonl")
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            a[0],
            0,
            json.dumps({"name": bad_rn, "displayName": "capri-wrong-dn", "labels": dict(spec["labels"])}),
            "",
        ),
    )
    with pytest.raises(ValueError, match="displayName|mismatch"):
        launcher.gcloud_create_custom_job(spec, registry=reg_direct)
    assert reg_direct.entries == {}
    assert reg_direct.intents[spec["request_id"]]["terminal"] is False


# ---------------------------------------------------------------------------
# 36. VERTEX6 Fix C: Terminal states are irreversible on registry replay
# ---------------------------------------------------------------------------


def test_36_terminal_state_irreversible_across_stale_running_replay(tmp_path: Path) -> None:
    from vertex import launcher

    rn = "projects/249916677093/locations/us-central1/customJobs/666001"
    ev_i = {
        "schema_version": 2, "event_id": "ei", "timestamp_utc": "2026-12-07T09:00:00Z",
        "event_type": "INTENT", "request_id": "req-term-1",
        "project": launcher.DEFAULT_GCP_PROJECT, "region": "us-central1",
        "display_name": "capri-smoke-v6c-a1", "labels": {"project": "capri", "capri_request_id": "req-term-1"},
        "mode": "smoke", "round_id": "v6c", "reserved_usd": 1.0, "max_runtime_sec": 600,
    }
    ev_c = {
        "schema_version": 2, "event_id": "ec", "timestamp_utc": "2026-12-07T09:00:05Z",
        "event_type": "CREATED", "request_id": "req-term-1", "resource_name": rn,
        "project": launcher.DEFAULT_GCP_PROJECT, "region": "us-central1",
        "display_name": "capri-smoke-v6c-a1", "labels": {"project": "capri", "capri_request_id": "req-term-1"},
        "mode": "smoke", "round_id": "v6c", "reserved_usd": 1.0, "max_runtime_sec": 600,
    }
    ev_done = {
        "schema_version": 2, "event_id": "es_done", "timestamp_utc": "2026-12-07T09:05:00Z",
        "event_type": "STATE", "resource_name": rn, "state": "JOB_STATE_SUCCEEDED", "billed_usd": 0.42,
    }
    ev_stale_run = {
        "schema_version": 2, "event_id": "es_stale", "timestamp_utc": "2026-12-07T09:05:30Z",
        "event_type": "STATE", "resource_name": rn, "state": "JOB_STATE_RUNNING", "billed_usd": None,
    }

    reg_path = tmp_path / "reg_36.jsonl"
    reg_path.write_text("".join(json.dumps(x) + "\n" for x in [ev_i, ev_c, ev_done, ev_stale_run]), encoding="utf-8")
    reg = launcher.SubmissionRegistry(local_path=reg_path)
    assert reg.entries[rn]["terminal"] is True
    assert reg.entries[rn]["state"] == "JOB_STATE_SUCCEEDED"
    assert reg.entries[rn]["billed_usd"] == pytest.approx(0.42)
    assert reg.list_active_entries() == []


# ---------------------------------------------------------------------------
# 37. VERTEX6 Fix D: Background heartbeat thread, instance-scoped EXITED, cleanup post-reconcile active check
# ---------------------------------------------------------------------------


def test_37_background_heartbeat_thread_instance_scoping_and_cleanup_post_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import launcher

    # 37a. Background heartbeat thread emits ALIVE during a slow RPC and EXITED shares exact launcher_instance_id
    hb_events: list[dict[str, Any]] = []
    reg_hb = launcher.SubmissionRegistry(local_path=tmp_path / "reg_37a.jsonl")
    rn_hb = "projects/249916677093/locations/us-central1/customJobs/777001"
    monkeypatch.setattr(launcher, "verify_smoke_passed_for_image", lambda **_k: {"status": "OK"})

    def _slow_describe(h: launcher.VertexJobHandle) -> dict[str, Any]:
        time.sleep(0.18)
        return {
            "name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
            "state": "JOB_STATE_SUCCEEDED", "createTime": "2026-12-07T09:00:00Z",
            "startTime": "2026-12-07T09:00:10Z", "endTime": "2026-12-07T09:01:10Z",
        }

    def _create_hb(spec: dict[str, Any]) -> launcher.VertexJobHandle:
        h = launcher.VertexJobHandle(
            resource_name=rn_hb, display_name=spec["displayName"], region=spec["region"], labels=dict(spec["labels"])
        )
        reg_hb.record_intent(
            request_id=spec["request_id"], project=spec["project"], region=spec["region"],
            display_name=spec["displayName"], labels=dict(spec["labels"]), mode="smoke",
            reserved_usd=1.0, max_runtime_sec=600, round_id="smoke_v6d",
            heartbeat_gcs_uri=spec.get("heartbeat_gcs_uri", ""), heartbeat_ttl_sec=spec.get("heartbeat_ttl_sec", 60.0),
            launcher_instance_id=str(spec.get("launcher_instance_id") or ""),
        )
        reg_hb.record_submission(
            resource_name=rn_hb, request_id=spec["request_id"], project=spec["project"], region=spec["region"],
            display_name=spec["displayName"], labels=dict(spec["labels"]), mode="smoke",
            reserved_usd=1.0, max_runtime_sec=600, round_id="smoke_v6d",
            heartbeat_gcs_uri=spec.get("heartbeat_gcs_uri", ""), heartbeat_ttl_sec=spec.get("heartbeat_ttl_sec", 60.0),
            launcher_instance_id=str(spec.get("launcher_instance_id") or ""),
        )
        return h

    out_s = launcher.run_single_job_orchestrator(
        mode="smoke",
        build_spec_fn=lambda r, _att: launcher.build_smoke_job_spec(
            project=launcher.DEFAULT_GCP_PROJECT, region=r,
            image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "b" * 64,
            gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        ),
        project=launcher.DEFAULT_GCP_PROJECT,
        regions=["us-central1"],
        image_uri="us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer@sha256:" + "b" * 64,
        gcs_root="gs://capri-vertex-0673870453/capri-gemma4-e4b",
        round_id="smoke_v6d",
        poll_interval_sec=0.01,
        heartbeat_ttl_sec=0.09,
        registry=reg_hb,
        create_fn=_create_hb,
        describe_fn=_slow_describe,
        cancel_fn=lambda _h: None,
        write_heartbeat_fn=lambda _u, payload: hb_events.append(dict(payload)),
    )
    assert out_s["status"] == "DONE"
    alive_events = [e for e in hb_events if e.get("status") == "ALIVE"]
    exited_events = [e for e in hb_events if e.get("status") == "EXITED"]
    # With ~0.18s slow describe and ~0.03s daemon interval, >=3 ALIVE events must occur in background!
    assert len(alive_events) >= 3, f"Expected background heartbeat thread to fire multiple ALIVE events, got {hb_events}"
    assert len(exited_events) == 1
    inst_ids = {e.get("launcher_instance_id") for e in hb_events}
    assert len(inst_ids) == 1 and bool(next(iter(inst_ids)))

    # 37b. EXITED heartbeat from a DIFFERENT launcher_instance_id must NOT trigger dead_launcher_heartbeat
    reg_inst = launcher.SubmissionRegistry(local_path=tmp_path / "reg_37b.jsonl")
    rn_mine = "projects/249916677093/locations/us-central1/customJobs/777002"
    rn_other = "projects/249916677093/locations/us-central1/customJobs/777003"
    shared_hb = "gs://capri-vertex-0673870453/capri-gemma4-e4b/vertex_registry/heartbeats/shared.json"
    for rn, req_id, inst in [(rn_mine, "req-inst-mine", "inst-A"), (rn_other, "req-inst-other", "inst-B")]:
        reg_inst.record_intent(
            request_id=req_id, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=f"capri-ar-inst-{req_id}-a1", labels={"project": "capri", "capri_request_id": req_id},
            mode="ar-trial", reserved_usd=2.0, max_runtime_sec=7200, round_id="inst_r",
            heartbeat_gcs_uri=shared_hb, heartbeat_ttl_sec=120.0, launcher_instance_id=inst,
        )
        reg_inst.record_submission(
            resource_name=rn, request_id=req_id, project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
            display_name=f"capri-ar-inst-{req_id}-a1", labels={"project": "capri", "capri_request_id": req_id},
            mode="ar-trial", reserved_usd=2.0, max_runtime_sec=7200, round_id="inst_r",
            heartbeat_gcs_uri=shared_hb, heartbeat_ttl_sec=120.0, launcher_instance_id=inst,
        )
    from datetime import datetime, timezone
    now_ref = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc).timestamp()
    wd_cancelled: list[str] = []
    launcher.run_watchdog(
        project=launcher.DEFAULT_GCP_PROJECT,
        registry=reg_inst,
        once=True,
        describe_fn=lambda h: {
            "name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
            "state": "JOB_STATE_RUNNING", "createTime": "2026-12-07T09:58:00Z", "startTime": "2026-12-07T09:58:30Z",
        },
        cancel_fn=lambda h: wd_cancelled.append(h.resource_name),
        read_heartbeat_fn=lambda _u: {
            "status": "EXITED",
            "launcher_instance_id": "inst-A",
            "timestamp_utc": "2026-12-07T09:59:50Z",
            "heartbeat_ttl_sec": 120.0,
        },
        now_utc_fn=lambda: now_ref,
    )
    assert rn_mine in wd_cancelled
    assert rn_other not in wd_cancelled

    # 37c. run_cleanup MUST NOT return CLEAN if final reconcile_pending_intents promotes a newly active job!
    reg_late = launcher.SubmissionRegistry(local_path=tmp_path / "reg_37c.jsonl")
    rn_late = "projects/249916677093/locations/us-central1/customJobs/777004"
    late_labels = {"project": "capri", "capri_request_id": "req-late-1"}
    reg_late.record_intent(
        request_id="req-late-1", project=launcher.DEFAULT_GCP_PROJECT, region="us-central1",
        display_name="capri-ar-late-r1-a1", labels=late_labels,
        mode="ar-trial", reserved_usd=2.0, max_runtime_sec=600, round_id="late_r",
    )
    list_calls = {"n": 0}

    def _lister_late(**_k: Any) -> list[dict[str, Any]]:
        list_calls["n"] += 1
        # Call 1 (start of run_cleanup): not visible yet; Call 2 (final reconcile): appears as active!
        if list_calls["n"] < 2:
            return []
        return [{
            "name": rn_late, "displayName": "capri-ar-late-r1-a1", "labels": late_labels, "jobSpec": {},
        }]

    res_clean = launcher.run_cleanup(
        project=launcher.DEFAULT_GCP_PROJECT,
        registry=reg_late,
        list_by_request_id_fn=_lister_late,
        describe_fn=lambda h: {
            "name": h.resource_name, "displayName": h.display_name, "labels": h.labels,
            "state": "JOB_STATE_PENDING",
        },
        cancel_fn=lambda _h: None,
    )
    assert res_clean["status"] == "PENDING_CLEANUP"
    assert rn_late in res_clean["remaining_active"]


# ---------------------------------------------------------------------------
# 38. VERTEX7 Fix: pip check allowlists ONLY the exact unused base-image `spin 0.18` conflict
# ---------------------------------------------------------------------------


def test_38_pip_check_allowlists_only_exact_spin_base_image_conflict() -> None:
    from vertex import verify_image

    exact_spin_line = "spin 0.18 has requirement click!=8.3.0,<8.4,>=8, but you have click 8.5.1."
    assert verify_image.ALLOWED_PIP_CHECK_CONFLICTS == frozenset({exact_spin_line})

    # Clean pip check (rc=0) passes
    res_ok = verify_image.verify_pip_check_output("No broken requirements found.\n", "", returncode=0)
    assert res_ok["ignored_conflicts"] == []

    # Exact allowlisted base-image spin conflict alone passes
    res_spin = verify_image.verify_pip_check_output(exact_spin_line + "\n", "", returncode=1)
    assert res_spin["ignored_conflicts"] == [exact_spin_line]

    # Exact spin conflict + harmless pip [notice] on stderr passes
    res_notice = verify_image.verify_pip_check_output(
        exact_spin_line + "\n",
        "\n[notice] A new release of pip is available: 24.0 -> 25.0\n[notice] To update, run: pip install --upgrade pip\n",
        returncode=1,
    )
    assert res_notice["ignored_conflicts"] == [exact_spin_line]

    # Exact spin conflict PLUS any other conflict MUST fail
    with pytest.raises(AssertionError, match="transformers"):
        verify_image.verify_pip_check_output(
            exact_spin_line + "\ntransformers 5.19.0 has requirement tokenizers<0.24, but you have tokenizers 0.99.0.\n",
            "",
            returncode=1,
        )

    # Any other spin conflict (different version/requirement) MUST fail
    with pytest.raises(AssertionError, match="spin 0.19"):
        verify_image.verify_pip_check_output(
            "spin 0.19 has requirement click<8.4, but you have click 8.5.1.\n",
            "",
            returncode=1,
        )

    # Non-zero rc with empty stdout MUST fail closed
    with pytest.raises(AssertionError, match="empty|failed"):
        verify_image.verify_pip_check_output("", "", returncode=1)

    # Non-zero rc with real stderr error MUST fail closed
    with pytest.raises(AssertionError, match="stderr"):
        verify_image.verify_pip_check_output(exact_spin_line + "\n", "ERROR: pip crashed\n", returncode=1)

    # Dockerfile wires pip check output/rc into verify_image.py without heredoc and documents the spin allowlist
    dockerfile_txt = (REPO_ROOT / "vertex" / "Dockerfile").read_text(encoding="utf-8")
    assert "/opt/capri-venv/bin/python -m pip check" in dockerfile_txt
    assert "--pip-check-stdout" in dockerfile_txt
    assert "--pip-check-stderr" in dockerfile_txt
    assert "--pip-check-rc" in dockerfile_txt
    assert "spin 0.18" in dockerfile_txt
    assert "<<" not in dockerfile_txt


# ---------------------------------------------------------------------------
# 39. VERTEX8 Fix 1: Smoke uses trainer's build_lora_config_dict & excludes Gemma4ClippableLinear vision/audio
# ---------------------------------------------------------------------------


def test_39_smoke_uses_trainer_lora_config_and_excludes_clippable_vision_modules() -> None:
    from types import SimpleNamespace
    import torch
    import torch.nn as nn
    from peft import LoraConfig, get_peft_model
    from transformers import PretrainedConfig, PreTrainedModel

    from train import train_sft_qlora as sft
    from vertex import entrypoint

    # 39a. Smoke LoRA config MUST equal trainer's build_lora_config_dict (same function, exact regex)
    smoke_lora_dict = entrypoint.build_vertex_smoke_lora_config_dict()
    trainer_default_cfg = SimpleNamespace(
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
    )
    trainer_lora_dict = sft.build_lora_config_dict(trainer_default_cfg)  # type: ignore[arg-type]
    assert smoke_lora_dict == trainer_lora_dict
    assert smoke_lora_dict["target_modules"] == "all-linear"
    assert smoke_lora_dict["exclude_modules"] == sft.DEFAULT_MULTIMODAL_EXCLUDE_REGEX

    # 39b. Mock multimodal Gemma 4 PreTrainedModel with vision/audio Gemma4ClippableLinear + LM linear & PLE modules
    class Gemma4ClippableLinear(nn.Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            self.linear = nn.Linear(in_f, out_f)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    class _MockGemma4Multimodal(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self) -> None:
            super().__init__(PretrainedConfig(model_type="gemma4", tie_word_embeddings=False, use_cache=False))
            self.model = nn.Module()
            # Vision & audio towers using Gemma4ClippableLinear (exact failure trigger on live A100)
            self.model.vision_tower = nn.Module()
            self.model.vision_tower.q_proj = Gemma4ClippableLinear(16, 16)
            self.model.vision_tower.v_proj = Gemma4ClippableLinear(16, 16)
            self.model.audio_tower = nn.Module()
            self.model.audio_tower.q_proj = Gemma4ClippableLinear(16, 16)
            self.model.audio_tower.v_proj = Gemma4ClippableLinear(16, 16)
            # Language model standard Linear modules (including PLE)
            self.model.language_model = nn.Module()
            self.model.language_model.q_proj = nn.Linear(16, 16)
            self.model.language_model.k_proj = nn.Linear(16, 16)
            self.model.language_model.v_proj = nn.Linear(16, 16)
            self.model.language_model.o_proj = nn.Linear(16, 16)
            self.model.language_model.gate_proj = nn.Linear(16, 32)
            self.model.language_model.up_proj = nn.Linear(16, 32)
            self.model.language_model.down_proj = nn.Linear(32, 16)
            self.model.language_model.per_layer_input_gate = nn.Linear(16, 16)
            self.model.language_model.per_layer_projection = nn.Linear(16, 16)
            self.lm_head = nn.Linear(16, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.model.language_model.q_proj(x))

        def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **_kwargs: Any) -> dict[str, Any]:
            return {"input_ids": input_ids}

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

    # Sanity: old broken config (target_modules=["q_proj", "v_proj"] without exclude_modules) reproduces live crash!
    broken_model = _MockGemma4Multimodal()
    with pytest.raises(ValueError, match="Gemma4ClippableLinear"):
        get_peft_model(broken_model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], bias="none"))

    # Fixed smoke config attaches LoRA ONLY to LM linear modules and cleanly excludes vision/audio Gemma4ClippableLinear
    ok_model = _MockGemma4Multimodal()
    peft_model = get_peft_model(ok_model, LoraConfig(**smoke_lora_dict))
    attached_paths = sorted(
        {
            name.rsplit(".lora_A", 1)[0]
            for name, _ in peft_model.named_modules()
            if name.endswith(".lora_A")
        }
    )
    assert len(attached_paths) == 9
    assert all("language_model" in p for p in attached_paths)
    assert not any("vision_tower" in p or "audio_tower" in p or "lm_head" in p for p in attached_paths)
    sft.validate_lm_only_lora_module_paths(attached_paths)


# ---------------------------------------------------------------------------
# 40. VERTEX8 Fix 2: Entrypoint tees stdout/stderr + traceback to vertex_logs/<job>/worker.log
# ---------------------------------------------------------------------------


def test_40_entrypoint_main_uploads_worker_log_for_smoke_ar_and_sft_including_tracebacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vertex import entrypoint

    gcs_root = "gs://capri-vertex-0673870453/capri-gemma4-e4b"

    # Test across all 3 modes (smoke crash with traceback, ar-trial success, sft crash with traceback)
    for mode, extra_args, job_id, should_fail in [
        ("smoke", [], "capri-smoke-a100-test40", True),
        (
            "ar-trial",
            ["--recipe-gcs-uri", f"{gcs_root}/autoresearch/queue/01.yaml"],
            "capri-ar-vx_round2-r1-a1",
            False,
        ),
        ("sft", ["--config", "configs/sft_v2_vertex_a100.json"], "capri-sft-v3-a1", True),
    ]:
        uploaded: list[tuple[str, str]] = []

        def _fake_upload(local_p: Path, dst_uri: str) -> None:
            uploaded.append((dst_uri, local_p.read_text(encoding="utf-8")))

        monkeypatch.setattr(entrypoint, "_upload_worker_log_gcs", _fake_upload)

        def _make_handler(m: str, fail: bool):
            def _handler(_args: Any) -> int:
                print(f"STDOUT_MARKER_{m}")
                print(f"STDERR_MARKER_{m}", file=sys.stderr)
                if fail:
                    raise ValueError(f"BOOM_MARKER_{m}")
                return 0
            return _handler

        monkeypatch.setattr(entrypoint, "run_vertex_smoke", _make_handler("smoke", should_fail))
        monkeypatch.setattr(entrypoint, "run_vertex_ar_trial", _make_handler("ar-trial", should_fail))
        monkeypatch.setattr(entrypoint, "run_vertex_sft", _make_handler("sft", should_fail))

        argv = [
            "--mode", mode,
            "--gcs-root", gcs_root,
            "--vertex-job-id", job_id,
            "--work-dir", str(tmp_path / f"w_{mode}"),
            *extra_args,
        ]
        if should_fail:
            with pytest.raises(ValueError, match=f"BOOM_MARKER_{mode}"):
                entrypoint.main(argv)
        else:
            assert entrypoint.main(argv) == 0

        assert len(uploaded) == 1
        dst_uri, log_text = uploaded[0]
        assert dst_uri == f"{gcs_root}/vertex_logs/{job_id}/worker.log"
        assert f"STDOUT_MARKER_{mode}" in log_text
        assert f"STDERR_MARKER_{mode}" in log_text
        if should_fail:
            assert "Traceback (most recent call last):" in log_text
            assert f"ValueError: BOOM_MARKER_{mode}" in log_text
