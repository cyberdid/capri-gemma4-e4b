#!/usr/bin/env python3
"""Vertex AI Custom Jobs (Spot A100 40GB) launcher & orchestrator for Capri Gemma 4 E4B.

Safety & isolation invariants:
- Default GCP project: ``gen-lang-client-0673870453`` (Spot A100 quota: 8 each in
  ``us-central1``, ``europe-west4``, ``asia-southeast1``; on-demand A100/H100/L4 = 0).
- STRICTLY Spot scheduling (``scheduling.strategy == "SPOT"``).
- Every job MUST carry displayName prefix ``capri-`` and label ``project=capri``.
- NEVER touches, lists, describes, or cancels ``trellis2-`` / ``stranding-`` jobs or buckets.
- ``--dry-run`` prints complete JSON job specifications without invoking ``gcloud``.
- Enforces hard dollar budget cap (``--budget-usd``, default Spot A100 ~$1.10/hr),
  PENDING timeout with automatic region failover, Spot preemption retries, and hard
  per-trial / per-round monotonic deadlines.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / "src").is_dir() and str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ar.recipe_schema import load_and_validate_recipe
from vertex.entrypoint import validate_vertex_sft_config

DEFAULT_GCP_PROJECT = "gen-lang-client-0673870453"
DEFAULT_SPOT_REGIONS: tuple[str, ...] = ("us-central1", "europe-west4", "asia-southeast1")
MAX_SPOT_A100_PER_REGION = 8
DEFAULT_SPOT_A100_USD_PER_HOUR = 1.10
DEFAULT_MACHINE_TYPE = "a2-highgpu-1g"
DEFAULT_ACCELERATOR_TYPE = "NVIDIA_TESLA_A100"
DEFAULT_BOOT_DISK_GB = 200
DEFAULT_GCLOUD_TIMEOUT_SEC = 45.0

_FORBIDDEN_NAME_TOKENS = ("trellis2", "stranding")
_LABEL_SANITIZE_RE = re.compile(r"[^a-z0-9_-]+")
_DISPLAY_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]+")

_TERMINAL_STATES = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
        "JOB_STATE_PAUSED",
    }
)
_PENDING_STATES = frozenset({"JOB_STATE_QUEUED", "JOB_STATE_PENDING", "JOB_STATE_UNSPECIFIED"})


def sanitize_label_value(raw: str) -> str:
    cleaned = _LABEL_SANITIZE_RE.sub("-", str(raw or "").strip().lower()).strip("-_")
    return (cleaned or "unknown")[:63]


def sanitize_capri_display_name(raw: str) -> str:
    cleaned = _DISPLAY_SANITIZE_RE.sub("-", str(raw or "").strip()).strip("-")
    if not cleaned.startswith("capri-"):
        cleaned = f"capri-{cleaned}"
    low = cleaned.lower()
    for bad in _FORBIDDEN_NAME_TOKENS:
        if bad in low:
            raise ValueError(f"Forbidden display name containing {bad!r}: {cleaned!r}")
    return cleaned[:128]


@dataclass(frozen=True)
class VertexJobHandle:
    resource_name: str
    display_name: str
    region: str
    labels: dict[str, str] = field(default_factory=dict)


def assert_capri_job_isolation(handle: VertexJobHandle) -> None:
    """Fail-closed guard ensuring we ONLY ever inspect/cancel Capri-owned Vertex jobs."""
    dn = str(handle.display_name or "")
    low = dn.lower()
    if not dn.startswith("capri-"):
        raise ValueError(
            f"Refusing Vertex operation on non-capri job {dn!r} (displayName must start with 'capri-')."
        )
    for bad in _FORBIDDEN_NAME_TOKENS:
        if bad in low or bad in str(handle.resource_name or "").lower():
            raise ValueError(f"Refusing Vertex operation on forbidden job {dn!r} / {handle.resource_name!r}")
    if handle.labels.get("project") != "capri":
        raise ValueError(
            f"Refusing Vertex operation on job {dn!r} without label project=capri (got {handle.labels!r})."
        )


def _validate_positive_float(name: str, val: float) -> float:
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return f


def _validate_regions(regions: Sequence[str]) -> list[str]:
    out: list[str] = []
    for r in regions:
        tok = str(r).strip()
        if tok and tok not in out:
            out.append(tok)
    if not out:
        raise ValueError("At least one GCP region with Spot A100 quota must be specified")
    return out


# ---------------------------------------------------------------------------
# CustomJob Specification Builders
# ---------------------------------------------------------------------------


def build_ar_trial_job_spec(
    *,
    project: str,
    region: str,
    image_uri: str,
    gcs_root: str,
    round_id: str,
    recipe_id: str,
    recipe_gcs_uri: str,
    attempt_num: int = 1,
    fixed_steps: int = 16,
    splits_manifest: str = "ar/splits_manifest_v2.json",
    trial_deadline_sec: float = 3600.0,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    data_gcs_root: str = "",
    private_gcs_prefix: str = "",
    baseline_recipe_id: str = "",
    baseline_replica_recipe_id: str = "",
    noise_replica_pairs: str = "",
    sa_key_secret: str = "",
    boot_disk_gb: int = DEFAULT_BOOT_DISK_GB,
) -> dict[str, Any]:
    _validate_positive_float("trial_deadline_sec", trial_deadline_sec)
    _validate_positive_float("spot_usd_per_hour", spot_usd_per_hour)
    if fixed_steps < 1:
        raise ValueError(f"fixed_steps must be >= 1, got {fixed_steps}")

    display_name = sanitize_capri_display_name(f"capri-ar-{round_id}-{recipe_id}-a{attempt_num}")
    labels = {
        "project": "capri",
        "mode": "ar-trial",
        "round_id": sanitize_label_value(round_id),
        "recipe_id": sanitize_label_value(recipe_id),
        "gpu": "a100-spot",
    }
    container_args = [
        "--mode",
        "ar-trial",
        "--gcs-root",
        gcs_root.rstrip("/"),
        "--round-id",
        round_id,
        "--recipe-gcs-uri",
        recipe_gcs_uri,
        "--splits-manifest",
        splits_manifest,
        "--fixed-steps",
        str(int(fixed_steps)),
        "--trial-deadline-sec",
        str(int(math.ceil(trial_deadline_sec))),
        "--expected-gpu-type",
        "A100",
        "--vertex-region",
        region,
        "--vertex-job-id",
        display_name,
    ]
    if data_gcs_root:
        container_args.extend(["--data-gcs-root", data_gcs_root.rstrip("/")])
    if private_gcs_prefix:
        container_args.extend(["--private-gcs-prefix", private_gcs_prefix.rstrip("/")])
    if baseline_recipe_id:
        container_args.extend(["--baseline-recipe-id", baseline_recipe_id])
    if baseline_replica_recipe_id:
        container_args.extend(["--baseline-replica-recipe-id", baseline_replica_recipe_id])
    if noise_replica_pairs:
        container_args.extend(["--noise-replica-pairs", noise_replica_pairs])

    env_vars: list[dict[str, Any]] = [
        {"name": "CAPRI_GCS_ROOT", "value": gcs_root.rstrip("/")},
        {"name": "CAPRI_VERTEX_REGION", "value": region},
    ]
    if sa_key_secret:
        env_vars.append({"name": "CAPRI_SA_KEY_SECRET_REF", "value": sa_key_secret})

    sched_timeout = f"{int(math.ceil(trial_deadline_sec)) + 300}s"
    spec = {
        "project": project,
        "region": region,
        "displayName": display_name,
        "recipe_id": recipe_id,
        "recipe_gcs_uri": recipe_gcs_uri,
        "labels": labels,
        "estimated_max_cost_usd": round((trial_deadline_sec / 3600.0) * spot_usd_per_hour, 4),
        "jobSpec": {
            "workerPoolSpecs": [
                {
                    "machineSpec": {
                        "machineType": DEFAULT_MACHINE_TYPE,
                        "acceleratorType": DEFAULT_ACCELERATOR_TYPE,
                        "acceleratorCount": 1,
                    },
                    "replicaCount": 1,
                    "diskSpec": {
                        "bootDiskType": "pd-ssd",
                        "bootDiskSizeGb": int(boot_disk_gb),
                    },
                    "containerSpec": {
                        "imageUri": image_uri,
                        "args": container_args,
                        "env": env_vars,
                    },
                }
            ],
            "scheduling": {
                "timeout": sched_timeout,
                "strategy": "SPOT",
            },
        },
    }
    return spec


def build_sft_job_spec(
    *,
    project: str,
    region: str,
    image_uri: str,
    gcs_root: str,
    config_path: str,
    attempt_num: int = 1,
    sft_deadline_sec: float = 21600.0,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    data_gcs_root: str = "",
    sa_key_secret: str = "",
    boot_disk_gb: int = DEFAULT_BOOT_DISK_GB,
) -> dict[str, Any]:
    _validate_positive_float("sft_deadline_sec", sft_deadline_sec)
    _validate_positive_float("spot_usd_per_hour", spot_usd_per_hour)

    cfg_p = Path(config_path)
    if not cfg_p.is_file():
        cfg_p = REPO_ROOT / config_path
    if not cfg_p.is_file():
        raise FileNotFoundError(f"SFT config not found: {config_path}")
    cfg_data = validate_vertex_sft_config(json.loads(cfg_p.read_text(encoding="utf-8")))
    run_name = str(cfg_data["run_name"]).strip()

    try:
        cfg_arg = cfg_p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        cfg_arg = str(cfg_p)

    display_name = sanitize_capri_display_name(f"capri-sft-{run_name}-a{attempt_num}")
    labels = {
        "project": "capri",
        "mode": "sft",
        "run_name": sanitize_label_value(run_name),
        "gpu": "a100-spot",
    }
    container_args = [
        "--mode",
        "sft",
        "--config",
        cfg_arg,
        "--gcs-root",
        gcs_root.rstrip("/"),
        "--expected-gpu-type",
        "A100",
        "--vertex-region",
        region,
        "--vertex-job-id",
        display_name,
    ]
    if data_gcs_root:
        container_args.extend(["--data-gcs-root", data_gcs_root.rstrip("/")])

    env_vars: list[dict[str, Any]] = [
        {"name": "CAPRI_GCS_ROOT", "value": gcs_root.rstrip("/")},
        {"name": "CAPRI_VERTEX_REGION", "value": region},
    ]
    if sa_key_secret:
        env_vars.append({"name": "CAPRI_SA_KEY_SECRET_REF", "value": sa_key_secret})

    return {
        "project": project,
        "region": region,
        "displayName": display_name,
        "run_name": run_name,
        "labels": labels,
        "estimated_max_cost_usd": round((sft_deadline_sec / 3600.0) * spot_usd_per_hour, 4),
        "jobSpec": {
            "workerPoolSpecs": [
                {
                    "machineSpec": {
                        "machineType": DEFAULT_MACHINE_TYPE,
                        "acceleratorType": DEFAULT_ACCELERATOR_TYPE,
                        "acceleratorCount": 1,
                    },
                    "replicaCount": 1,
                    "diskSpec": {
                        "bootDiskType": "pd-ssd",
                        "bootDiskSizeGb": int(boot_disk_gb),
                    },
                    "containerSpec": {
                        "imageUri": image_uri,
                        "args": container_args,
                        "env": env_vars,
                    },
                }
            ],
            "scheduling": {
                "timeout": f"{int(math.ceil(sft_deadline_sec))}s",
                "strategy": "SPOT",
            },
        },
    }


# ---------------------------------------------------------------------------
# GCloud Vertex AI RPC Wrappers (NEVER called during --dry-run!)
# ---------------------------------------------------------------------------


def gcloud_create_custom_job(spec: dict[str, Any]) -> VertexJobHandle:
    handle_pre = VertexJobHandle(
        resource_name="",
        display_name=spec["displayName"],
        region=spec["region"],
        labels=dict(spec["labels"]),
    )
    assert_capri_job_isolation(handle_pre)
    if spec["jobSpec"]["scheduling"].get("strategy") != "SPOT":
        raise ValueError("Refusing non-SPOT scheduling strategy (on-demand A100/H100/L4 quota is 0)")

    labels_arg = ",".join(f"{k}={v}" for k, v in sorted(spec["labels"].items()))
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(spec["jobSpec"], tf, indent=2)
        spec_file = tf.name
    try:
        res = subprocess.run(
            [
                "gcloud",
                "ai",
                "custom-jobs",
                "create",
                f"--project={spec['project']}",
                f"--region={spec['region']}",
                f"--display-name={spec['displayName']}",
                f"--labels={labels_arg}",
                f"--config={spec_file}",
                "--format=json",
            ],
            capture_output=True,
            text=True,
            timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
        )
    finally:
        try:
            os.unlink(spec_file)
        except OSError:
            pass
    if res.returncode != 0:
        raise RuntimeError(f"gcloud ai custom-jobs create failed (rc={res.returncode}): {res.stderr.strip()}")
    created = json.loads(res.stdout)
    return VertexJobHandle(
        resource_name=str(created["name"]),
        display_name=str(created.get("displayName") or spec["displayName"]),
        region=spec["region"],
        labels=dict(spec["labels"]),
    )


def gcloud_describe_custom_job(handle: VertexJobHandle, *, project: str) -> dict[str, Any]:
    assert_capri_job_isolation(handle)
    res = subprocess.run(
        [
            "gcloud",
            "ai",
            "custom-jobs",
            "describe",
            handle.resource_name,
            f"--project={project}",
            f"--region={handle.region}",
            "--format=json",
        ],
        capture_output=True,
        text=True,
        timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
    )
    if res.returncode != 0:
        raise RuntimeError(f"gcloud ai custom-jobs describe failed: {res.stderr.strip()}")
    return json.loads(res.stdout)


def gcloud_cancel_custom_job(handle: VertexJobHandle, *, project: str) -> None:
    assert_capri_job_isolation(handle)
    res = subprocess.run(
        [
            "gcloud",
            "ai",
            "custom-jobs",
            "cancel",
            handle.resource_name,
            f"--project={project}",
            f"--region={handle.region}",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
    )
    if res.returncode != 0:
        print(f"[WARN] gcloud cancel {handle.resource_name} rc={res.returncode}: {res.stderr.strip()}", file=sys.stderr)


def gcloud_read_json_uri(uri: str) -> dict[str, Any] | None:
    try:
        res = subprocess.run(
            ["gcloud", "storage", "cat", uri],
            capture_output=True,
            text=True,
            timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return None
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        obj = json.loads(res.stdout)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Parallel AR Round Orchestrator (region failover, preemption retry, $ budget)
# ---------------------------------------------------------------------------


@dataclass
class _ActiveTrial:
    recipe_id: str
    recipe_gcs_uri: str
    handle: VertexJobHandle
    region_idx: int
    attempt_num: int
    submitted_mono: float
    running_since_mono: float | None = None
    last_state: str = "JOB_STATE_QUEUED"


def run_ar_round_orchestrator(
    *,
    round_id: str,
    recipe_specs: Sequence[dict[str, str]],
    project: str,
    regions: Sequence[str],
    image_uri: str,
    gcs_root: str,
    budget_usd: float = 15.0,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    pending_timeout_sec: float = 600.0,
    trial_deadline_sec: float = 3600.0,
    round_deadline_sec: float = 10800.0,
    poll_interval_sec: float = 30.0,
    max_preemptions: int = 3,
    max_parallel: int = 9,
    fixed_steps: int = 16,
    splits_manifest: str = "ar/splits_manifest_v2.json",
    data_gcs_root: str = "",
    private_gcs_prefix: str = "",
    baseline_recipe_id: str = "",
    baseline_replica_recipe_id: str = "",
    noise_replica_pairs: str = "",
    sa_key_secret: str = "",
    create_fn: Callable[[dict[str, Any]], VertexJobHandle] | None = None,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
    cancel_fn: Callable[[VertexJobHandle], None] | None = None,
    read_status_fn: Callable[[str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    _validate_positive_float("budget_usd", budget_usd)
    _validate_positive_float("spot_usd_per_hour", spot_usd_per_hour)
    _validate_positive_float("pending_timeout_sec", pending_timeout_sec)
    _validate_positive_float("trial_deadline_sec", trial_deadline_sec)
    _validate_positive_float("round_deadline_sec", round_deadline_sec)
    _validate_positive_float("poll_interval_sec", poll_interval_sec)
    region_list = _validate_regions(regions)
    cap_parallel = max(1, min(int(max_parallel), len(region_list) * MAX_SPOT_A100_PER_REGION))

    _create = create_fn or gcloud_create_custom_job
    _describe = describe_fn or (lambda h: gcloud_describe_custom_job(h, project=project))
    _cancel = cancel_fn or (lambda h: gcloud_cancel_custom_job(h, project=project))
    _read_status = read_status_fn or (
        lambda rid: gcloud_read_json_uri(f"{gcs_root.rstrip('/')}/autoresearch/vertex_trials/{round_id}/{rid}/status.json")
    )

    pending_queue: list[dict[str, Any]] = [
        {
            "recipe_id": r["recipe_id"],
            "recipe_gcs_uri": r["recipe_gcs_uri"],
            "next_region_idx": idx % len(region_list),
            "attempts": 0,
        }
        for idx, r in enumerate(recipe_specs)
    ]
    active: dict[str, _ActiveTrial] = {}
    completed: dict[str, dict[str, Any]] = {}
    failed: dict[str, dict[str, Any]] = {}
    closed_running_sec = 0.0
    t_round_start = time.monotonic()

    def _current_spent_usd(now_m: float) -> float:
        running_sec = closed_running_sec
        for tr in active.values():
            start_ref = tr.running_since_mono if tr.running_since_mono is not None else tr.submitted_mono
            running_sec += max(0.0, now_m - start_ref)
        return (running_sec / 3600.0) * spot_usd_per_hour

    def _cancel_all_active() -> None:
        for tr in list(active.values()):
            assert_capri_job_isolation(tr.handle)
            _cancel(tr.handle)
        active.clear()

    def _region_active_count(region_name: str) -> int:
        return sum(1 for tr in active.values() if tr.handle.region == region_name)

    final_status = "DONE"
    while pending_queue or active:
        now_m = time.monotonic()
        if (now_m - t_round_start) >= round_deadline_sec:
            _cancel_all_active()
            final_status = "ROUND_DEADLINE_EXCEEDED"
            break

        if _current_spent_usd(now_m) >= budget_usd:
            _cancel_all_active()
            final_status = "BUDGET_EXCEEDED"
            break

        # Launch pending trials up to max_parallel & per-region Spot quota (<= 8)
        still_waiting: list[dict[str, Any]] = []
        for item in pending_queue:
            if len(active) >= cap_parallel:
                still_waiting.append(item)
                continue
            chosen_idx: int | None = None
            for offset in range(len(region_list)):
                cand_idx = (item["next_region_idx"] + offset) % len(region_list)
                if _region_active_count(region_list[cand_idx]) < MAX_SPOT_A100_PER_REGION:
                    chosen_idx = cand_idx
                    break
            if chosen_idx is None:
                still_waiting.append(item)
                continue
            item["attempts"] += 1
            reg_name = region_list[chosen_idx]
            spec = build_ar_trial_job_spec(
                project=project,
                region=reg_name,
                image_uri=image_uri,
                gcs_root=gcs_root,
                round_id=round_id,
                recipe_id=item["recipe_id"],
                recipe_gcs_uri=item["recipe_gcs_uri"],
                attempt_num=item["attempts"],
                fixed_steps=fixed_steps,
                splits_manifest=splits_manifest,
                trial_deadline_sec=trial_deadline_sec,
                spot_usd_per_hour=spot_usd_per_hour,
                data_gcs_root=data_gcs_root,
                private_gcs_prefix=private_gcs_prefix,
                baseline_recipe_id=baseline_recipe_id,
                baseline_replica_recipe_id=baseline_replica_recipe_id,
                noise_replica_pairs=noise_replica_pairs,
                sa_key_secret=sa_key_secret,
            )
            handle = _create(spec)
            assert_capri_job_isolation(handle)
            active[item["recipe_id"]] = _ActiveTrial(
                recipe_id=item["recipe_id"],
                recipe_gcs_uri=item["recipe_gcs_uri"],
                handle=handle,
                region_idx=chosen_idx,
                attempt_num=item["attempts"],
                submitted_mono=time.monotonic(),
            )
        pending_queue = still_waiting

        if not active:
            break

        time.sleep(min(poll_interval_sec, max(0.01, round_deadline_sec - (time.monotonic() - t_round_start))))
        now_m = time.monotonic()

        for rid, tr in list(active.items()):
            info = _describe(tr.handle)
            state = str(info.get("state") or "JOB_STATE_UNSPECIFIED")
            tr.last_state = state
            if state == "JOB_STATE_RUNNING" and tr.running_since_mono is None:
                tr.running_since_mono = now_m

            # 1. PENDING timeout -> cancel ONLY our capri- job and fail over to next region!
            if state in _PENDING_STATES and (now_m - tr.submitted_mono) >= pending_timeout_sec:
                assert_capri_job_isolation(tr.handle)
                _cancel(tr.handle)
                del active[rid]
                if tr.attempt_num <= max_preemptions:
                    pending_queue.append(
                        {
                            "recipe_id": rid,
                            "recipe_gcs_uri": tr.recipe_gcs_uri,
                            "next_region_idx": (tr.region_idx + 1) % len(region_list),
                            "attempts": tr.attempt_num,
                        }
                    )
                else:
                    failed[rid] = {"status": "FAILED", "reason": "pending_timeout_exhausted"}
                continue

            # 2. Running hang / trial deadline -> cancel ONLY our capri- job!
            if state == "JOB_STATE_RUNNING" and tr.running_since_mono is not None:
                if (now_m - tr.running_since_mono) >= trial_deadline_sec:
                    closed_running_sec += max(0.0, now_m - tr.running_since_mono)
                    assert_capri_job_isolation(tr.handle)
                    _cancel(tr.handle)
                    del active[rid]
                    failed[rid] = {"status": "FAILED", "reason": "trial_deadline_exceeded"}
                    continue

            # 3. Terminal Vertex job state
            if state in _TERMINAL_STATES:
                if tr.running_since_mono is not None:
                    closed_running_sec += max(0.0, now_m - tr.running_since_mono)
                del active[rid]
                gcs_st = _read_status(rid)
                if state == "JOB_STATE_SUCCEEDED" and gcs_st and gcs_st.get("status") in ("OK", "DISQUALIFIED", "INCOMPLETE"):
                    completed[rid] = gcs_st
                elif tr.attempt_num <= max_preemptions and (gcs_st is None or gcs_st.get("status") != "OK"):
                    # Spot preemption or transient infra failure before completion -> restart 16-step trial from scratch!
                    pending_queue.append(
                        {
                            "recipe_id": rid,
                            "recipe_gcs_uri": tr.recipe_gcs_uri,
                            "next_region_idx": (tr.region_idx + 1) % len(region_list),
                            "attempts": tr.attempt_num,
                        }
                    )
                else:
                    failed[rid] = gcs_st or {"status": "FAILED", "reason": f"vertex_state:{state}"}

    if final_status == "DONE" and failed:
        final_status = "PARTIAL_FAILED"

    return {
        "status": final_status,
        "round_id": round_id,
        "completed": completed,
        "failed": failed,
        "estimated_spent_usd": round(_current_spent_usd(time.monotonic()), 4),
        "budget_usd": budget_usd,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint (wrapped by scripts/run_vertex.sh)
# ---------------------------------------------------------------------------


def _collect_ar_recipe_specs(args: argparse.Namespace) -> list[dict[str, str]]:
    specs: list[dict[str, str]] = []
    gcs_queue_prefix = f"{args.gcs_root.rstrip('/')}/autoresearch/queue"
    if args.recipes_dir:
        rdir = Path(args.recipes_dir)
        for yp in sorted(rdir.glob("*.yaml")):
            rec = load_and_validate_recipe(yp)
            specs.append({"recipe_id": rec.recipe_id, "recipe_gcs_uri": f"{gcs_queue_prefix}/{yp.name}"})
    for uri in args.recipe_gcs_uri or []:
        stem = uri.rstrip("/").rsplit("/", 1)[-1].removesuffix(".yaml")
        specs.append({"recipe_id": stem, "recipe_gcs_uri": uri})
    if not specs:
        raise ValueError("Provide --recipes-dir or at least one --recipe-gcs-uri for --mode ar-round")
    return specs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capri Vertex AI Spot A100 Custom Jobs launcher.")
    p.add_argument("--mode", required=True, choices=("ar-round", "sft"))
    p.add_argument("--project", default=DEFAULT_GCP_PROJECT)
    p.add_argument("--regions", default=",".join(DEFAULT_SPOT_REGIONS))
    p.add_argument("--image-uri", required=True, help="Artifact Registry container image URI.")
    p.add_argument("--gcs-root", required=True, help="GCS root prefix for artifacts/ledger/runs.")
    p.add_argument("--data-gcs-root", default="", help="Optional separate GCS root for Stage B train/val.")
    p.add_argument("--private-gcs-prefix", default="")
    p.add_argument("--sa-key-secret", default="", help="Optional Secret Manager ref for cross-project SA key.")
    p.add_argument("--budget-usd", type=float, default=15.0)
    p.add_argument("--spot-usd-per-hour", type=float, default=DEFAULT_SPOT_A100_USD_PER_HOUR)
    p.add_argument("--pending-timeout-sec", type=float, default=600.0)
    p.add_argument("--trial-deadline-sec", type=float, default=3600.0)
    p.add_argument("--round-deadline-sec", type=float, default=10800.0)
    p.add_argument("--poll-interval-sec", type=float, default=30.0)
    p.add_argument("--max-preemptions", type=int, default=3)
    p.add_argument("--max-parallel", type=int, default=9)
    p.add_argument("--dry-run", action="store_true", help="Print JSON job specs without calling gcloud.")
    # AR round args
    p.add_argument("--round-id", default="round2")
    p.add_argument("--recipes-dir", default="")
    p.add_argument("--recipe-gcs-uri", action="append", default=[])
    p.add_argument("--fixed-steps", type=int, default=16)
    p.add_argument("--splits-manifest", default="ar/splits_manifest_v2.json")
    p.add_argument("--baseline-recipe-id", default="")
    p.add_argument("--baseline-replica-recipe-id", default="")
    p.add_argument("--noise-replica-pairs", default="")
    # SFT args
    p.add_argument("--config", default="")
    p.add_argument("--sft-deadline-sec", type=float, default=21600.0)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    regions = _validate_regions(args.regions.split(","))
    _validate_positive_float("budget_usd", args.budget_usd)
    _validate_positive_float("spot_usd_per_hour", args.spot_usd_per_hour)

    if args.mode == "ar-round":
        recipe_specs = _collect_ar_recipe_specs(args)
        jobs = [
            build_ar_trial_job_spec(
                project=args.project,
                region=regions[idx % len(regions)],
                image_uri=args.image_uri,
                gcs_root=args.gcs_root,
                round_id=args.round_id,
                recipe_id=r["recipe_id"],
                recipe_gcs_uri=r["recipe_gcs_uri"],
                attempt_num=1,
                fixed_steps=args.fixed_steps,
                splits_manifest=args.splits_manifest,
                trial_deadline_sec=args.trial_deadline_sec,
                spot_usd_per_hour=args.spot_usd_per_hour,
                data_gcs_root=args.data_gcs_root,
                private_gcs_prefix=args.private_gcs_prefix,
                baseline_recipe_id=args.baseline_recipe_id,
                baseline_replica_recipe_id=args.baseline_replica_recipe_id,
                noise_replica_pairs=args.noise_replica_pairs,
                sa_key_secret=args.sa_key_secret,
            )
            for idx, r in enumerate(recipe_specs)
        ]
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "mode": "ar-round",
                        "project": args.project,
                        "regions": regions,
                        "spot_usd_per_hour": args.spot_usd_per_hour,
                        "budget_usd": args.budget_usd,
                        "estimated_max_total_usd": round(sum(j["estimated_max_cost_usd"] for j in jobs), 4),
                        "jobs": jobs,
                    },
                    indent=2,
                )
            )
            return 0
        summary = run_ar_round_orchestrator(
            round_id=args.round_id,
            recipe_specs=recipe_specs,
            project=args.project,
            regions=regions,
            image_uri=args.image_uri,
            gcs_root=args.gcs_root,
            budget_usd=args.budget_usd,
            spot_usd_per_hour=args.spot_usd_per_hour,
            pending_timeout_sec=args.pending_timeout_sec,
            trial_deadline_sec=args.trial_deadline_sec,
            round_deadline_sec=args.round_deadline_sec,
            poll_interval_sec=args.poll_interval_sec,
            max_preemptions=args.max_preemptions,
            max_parallel=args.max_parallel,
            fixed_steps=args.fixed_steps,
            splits_manifest=args.splits_manifest,
            data_gcs_root=args.data_gcs_root,
            private_gcs_prefix=args.private_gcs_prefix,
            baseline_recipe_id=args.baseline_recipe_id,
            baseline_replica_recipe_id=args.baseline_replica_recipe_id,
            noise_replica_pairs=args.noise_replica_pairs,
            sa_key_secret=args.sa_key_secret,
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] == "DONE" else 1

    # Mode: sft
    if not args.config:
        raise ValueError("--config is required for --mode sft")
    job_spec = build_sft_job_spec(
        project=args.project,
        region=regions[0],
        image_uri=args.image_uri,
        gcs_root=args.gcs_root,
        config_path=args.config,
        attempt_num=1,
        sft_deadline_sec=args.sft_deadline_sec,
        spot_usd_per_hour=args.spot_usd_per_hour,
        data_gcs_root=args.data_gcs_root,
        sa_key_secret=args.sa_key_secret,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "mode": "sft",
                    "project": args.project,
                    "regions": regions,
                    "spot_usd_per_hour": args.spot_usd_per_hour,
                    "budget_usd": args.budget_usd,
                    "estimated_max_total_usd": job_spec["estimated_max_cost_usd"],
                    "jobs": [job_spec],
                },
                indent=2,
            )
        )
        return 0

    # Live SFT Spot preemption loop (NEVER runs in --dry-run!)
    t_start = time.monotonic()
    closed_sec = 0.0
    reg_idx = 0
    for attempt in range(1, args.max_preemptions + 2):
        if (time.monotonic() - t_start) >= args.round_deadline_sec:
            print("ERROR: SFT round deadline exceeded", file=sys.stderr)
            return 1
        if (closed_sec / 3600.0) * args.spot_usd_per_hour >= args.budget_usd:
            print("ERROR: SFT dollar budget exceeded", file=sys.stderr)
            return 1
        spec = build_sft_job_spec(
            project=args.project,
            region=regions[reg_idx % len(regions)],
            image_uri=args.image_uri,
            gcs_root=args.gcs_root,
            config_path=args.config,
            attempt_num=attempt,
            sft_deadline_sec=args.sft_deadline_sec,
            spot_usd_per_hour=args.spot_usd_per_hour,
            data_gcs_root=args.data_gcs_root,
            sa_key_secret=args.sa_key_secret,
        )
        handle = gcloud_create_custom_job(spec)
        sub_m = time.monotonic()
        run_m: float | None = None
        while True:
            time.sleep(args.poll_interval_sec)
            now_m = time.monotonic()
            info = gcloud_describe_custom_job(handle, project=args.project)
            state = str(info.get("state") or "JOB_STATE_UNSPECIFIED")
            if state == "JOB_STATE_RUNNING" and run_m is None:
                run_m = now_m
            cur_spent = ((closed_sec + (max(0.0, now_m - (run_m or sub_m)))) / 3600.0) * args.spot_usd_per_hour
            if cur_spent >= args.budget_usd or (now_m - t_start) >= args.round_deadline_sec:
                gcloud_cancel_custom_job(handle, project=args.project)
                print("ERROR: SFT budget or deadline exceeded; cancelled Capri job.", file=sys.stderr)
                return 1
            if state in _PENDING_STATES and (now_m - sub_m) >= args.pending_timeout_sec:
                gcloud_cancel_custom_job(handle, project=args.project)
                reg_idx += 1
                break
            if state in _TERMINAL_STATES:
                if run_m is not None:
                    closed_sec += max(0.0, now_m - run_m)
                if state == "JOB_STATE_SUCCEEDED":
                    print(json.dumps({"status": "DONE", "attempt": attempt, "job": handle.resource_name}, indent=2))
                    return 0
                reg_idx += 1
                break
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
