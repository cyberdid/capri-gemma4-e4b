#!/usr/bin/env python3
"""Vertex AI Custom Jobs (Spot A100 40GB) launcher & orchestrator for Capri Gemma 4 E4B.

Safety, isolation, and cost invariants:
- Approved GCP project ONLY: ``gen-lang-client-0673870453`` (project number ``249916677093``).
- Variant A storage ONLY: dedicated Capri bucket (``capri-vertex-0673870453``), keyless ADC only.
- STRICTLY Spot scheduling (``scheduling.strategy == "SPOT"``) with server-side ``scheduling.timeout``.
- Every job carries displayName prefix ``capri-`` and label ``project=capri``.
- Describe/cancel RPCs are bound to our persistent ``SubmissionRegistry`` (local + Capri GCS copy)
  and re-read the live Vertex job via API BEFORE issuing any ``cancel`` call.
- NEVER touches, lists, describes, or cancels ``trellis2-`` / ``stranding-`` jobs or buckets.
- Reserves worst-case exposure (``scheduling.timeout * spot_usd_per_hour``) BEFORE EVERY submit
  at a conservative all-in Spot A100 rate (``$1.60/hr`` default).
- Failover waits for confirmed TERMINAL state on any cancelled job before submitting next attempt.
- Dedicated ``--cleanup`` command cancels any remaining non-terminal owned Capri jobs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / "src").is_dir() and str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ar.colab_queue_driver import (
    DEFAULT_FIXED_STEPS,
    GCSRPCError,
    _gcloud_cat,
    _gcloud_cp,
    _is_gcs_precondition_failed,
    assert_single_gpu_type_for_round,
    get_gcs_object_generation,
    load_existing_ledger,
)
from ar.recipe_schema import AutoresearchRecipe, load_and_validate_recipe
from ar.splits import DEFAULT_SPLITS_MANIFEST_V2
from vertex.entrypoint import (
    ALLOWED_CAPRI_GCS_BUCKETS,
    assert_keyless_adc_env,
    validate_capri_gcs_uri,
    validate_vertex_sft_config,
)

APPROVED_GCP_PROJECT = "gen-lang-client-0673870453"
APPROVED_GCP_PROJECT_NUMBER = "249916677093"
DEFAULT_GCP_PROJECT = APPROVED_GCP_PROJECT
DEFAULT_SPOT_REGIONS: tuple[str, ...] = ("us-central1", "europe-west4", "asia-southeast1")
MAX_SPOT_A100_PER_REGION = 8
DEFAULT_SPOT_A100_USD_PER_HOUR = 1.60
DEFAULT_MACHINE_TYPE = "a2-highgpu-1g"
DEFAULT_ACCELERATOR_TYPE = "NVIDIA_TESLA_A100"
DEFAULT_BOOT_DISK_GB = 200
DEFAULT_GCLOUD_TIMEOUT_SEC = 45.0
DEFAULT_AR_TRIAL_STARTUP_BUFFER_SEC = 300
DEFAULT_SMOKE_DEADLINE_SEC = 1200.0
DEFAULT_SMOKE_BUDGET_USD = 1.0
DEFAULT_COLAB_LEDGER_GCS = "gs://oe-colab-scale-0903767759/capri-gemma4-e4b/autoresearch/ledger.jsonl"
DEFAULT_REGISTRY_PATH = REPO_ROOT / "work" / "vertex_submissions.json"

LOCKED_AR_FIXED_STEPS = 16
LOCKED_AR_SPLITS_MANIFEST = "ar/splits_manifest_v2.json"
LOCKED_AR_GPU_TYPE = "A100"

_FORBIDDEN_NAME_TOKENS = ("trellis2", "stranding")
_LABEL_SANITIZE_RE = re.compile(r"[^a-z0-9_-]+")
_DISPLAY_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_CUSTOM_JOB_RESOURCE_RE = re.compile(
    r"^projects/(gen-lang-client-0673870453|249916677093)/locations/([a-z0-9-]+)/customJobs/([A-Za-z0-9_-]+)$"
)

_TERMINAL_STATES = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
        "JOB_STATE_PAUSED",
    }
)
_PENDING_STATES = frozenset(
    {"JOB_STATE_QUEUED", "JOB_STATE_PENDING", "JOB_STATE_UNSPECIFIED", "JOB_STATE_UPDATING"}
)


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


def assert_approved_project(project: str) -> str:
    proj = str(project or "").strip()
    if proj != APPROVED_GCP_PROJECT:
        raise ValueError(
            f"Refusing Vertex operation outside approved project {APPROVED_GCP_PROJECT!r} (got {proj!r})."
        )
    return proj


def _assert_no_forbidden_tokens(*values: str) -> None:
    for val in values:
        low = str(val or "").lower()
        for bad in _FORBIDDEN_NAME_TOKENS:
            if bad in low:
                raise ValueError(f"Refusing Vertex operation referencing forbidden workload token {bad!r}: {val!r}")


def _validate_resource_name(resource_name: str, *, region: str) -> str:
    rn = str(resource_name or "").strip()
    _assert_no_forbidden_tokens(rn)
    m = _CUSTOM_JOB_RESOURCE_RE.match(rn)
    if not m:
        raise ValueError(
            f"Invalid or unapproved Vertex CustomJob resource name {rn!r} "
            f"(must be under project {APPROVED_GCP_PROJECT}/{APPROVED_GCP_PROJECT_NUMBER})."
        )
    loc = m.group(2)
    if loc != region:
        raise ValueError(f"Vertex job resource region {loc!r} mismatches handle region {region!r}")
    return rn


def assert_capri_job_isolation(handle: VertexJobHandle) -> None:
    """Fail-closed guard ensuring we ONLY ever inspect/cancel Capri-owned Vertex jobs."""
    dn = str(handle.display_name or "")
    _assert_no_forbidden_tokens(dn, handle.resource_name)
    if not dn.startswith("capri-"):
        raise ValueError(
            f"Refusing Vertex operation on non-capri job {dn!r} (displayName must start with 'capri-')."
        )
    if handle.labels.get("project") != "capri":
        raise ValueError(
            f"Refusing Vertex operation on job {dn!r} without label project=capri (got {handle.labels!r})."
        )
    if handle.resource_name:
        _validate_resource_name(handle.resource_name, region=handle.region)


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
# Persistent Submission Registry (local file + optional Capri GCS mirror)
# ---------------------------------------------------------------------------


class SubmissionRegistry:
    """Persistent registry of launcher-created Capri Vertex AI CustomJobs."""

    def __init__(self, *, local_path: Path, gcs_uri: str = "") -> None:
        self.local_path = Path(local_path)
        self.gcs_uri = gcs_uri.strip()
        if self.gcs_uri:
            validate_capri_gcs_uri(self.gcs_uri)
        self.entries: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if self.local_path.is_file():
            raw = json.loads(self.local_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
                self.entries = {str(k): dict(v) for k, v in raw["entries"].items() if isinstance(v, dict)}

    def sync_from_gcs(self, *, read_json_fn: Callable[[str], dict[str, Any] | None] | None = None) -> None:
        if not self.gcs_uri:
            return
        reader = read_json_fn or gcloud_read_json_uri
        remote = reader(self.gcs_uri)
        if not isinstance(remote, dict) or not isinstance(remote.get("entries"), dict):
            return
        changed = False
        for rn, ent in remote["entries"].items():
            if not isinstance(ent, dict):
                continue
            if rn not in self.entries:
                self.entries[rn] = dict(ent)
                changed = True
            elif ent.get("terminal") and not self.entries[rn].get("terminal"):
                self.entries[rn] = dict(ent)
                changed = True
        if changed:
            self.save(mirror_gcs=False)

    def save(self, *, mirror_gcs: bool = True) -> None:
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "project": APPROVED_GCP_PROJECT,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "entries": self.entries,
        }
        tmp_p = self.local_path.with_suffix(".tmp")
        tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_p, self.local_path)
        if mirror_gcs and self.gcs_uri:
            try:
                _gcloud_cp(str(self.local_path), self.gcs_uri, timeout=DEFAULT_GCLOUD_TIMEOUT_SEC)
            except Exception as exc:
                print(f"[WARN] Failed mirroring registry to {self.gcs_uri}: {exc}", file=sys.stderr)

    def record_submission(
        self,
        *,
        resource_name: str,
        project: str,
        region: str,
        display_name: str,
        labels: dict[str, str],
        mode: str,
        round_id: str = "",
        recipe_id: str = "",
        trial_key: str = "",
        attempt_num: int = 1,
        reserved_usd: float = 0.0,
        max_runtime_sec: int = 0,
        spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    ) -> None:
        assert_approved_project(project)
        handle = VertexJobHandle(
            resource_name=resource_name,
            display_name=display_name,
            region=region,
            labels=dict(labels),
        )
        assert_capri_job_isolation(handle)
        self.entries[resource_name] = {
            "resource_name": resource_name,
            "project": project,
            "region": region,
            "display_name": display_name,
            "labels": dict(labels),
            "mode": mode,
            "round_id": round_id,
            "recipe_id": recipe_id,
            "trial_key": trial_key,
            "attempt_num": int(attempt_num),
            "reserved_usd": round(float(reserved_usd), 6),
            "max_runtime_sec": int(max_runtime_sec),
            "spot_usd_per_hour": float(spot_usd_per_hour),
            "state": "JOB_STATE_QUEUED",
            "terminal": False,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.save()

    def update_state(self, resource_name: str, state: str) -> None:
        ent = self.entries.get(resource_name)
        if ent is None:
            return
        ent["state"] = str(state)
        ent["terminal"] = str(state) in _TERMINAL_STATES
        ent["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.save()

    def require_owned_job(self, resource_name: str, *, project: str, region: str) -> dict[str, Any]:
        assert_approved_project(project)
        ent = self.entries.get(resource_name)
        if ent is None:
            raise ValueError(
                f"Refusing Vertex RPC on job {resource_name!r}: not present in Capri SubmissionRegistry."
            )
        if ent.get("project") != APPROVED_GCP_PROJECT:
            raise ValueError(
                f"Refusing Vertex RPC on job {resource_name!r}: registry project mismatch ({ent.get('project')!r})."
            )
        if ent.get("region") != region:
            raise ValueError(
                f"Refusing Vertex RPC on job {resource_name!r}: registry region {ent.get('region')!r} != {region!r}."
            )
        assert_capri_job_isolation(
            VertexJobHandle(
                resource_name=str(ent["resource_name"]),
                display_name=str(ent["display_name"]),
                region=str(ent["region"]),
                labels=dict(ent.get("labels") or {}),
            )
        )
        return ent

    def list_active_entries(self) -> list[dict[str, Any]]:
        return [dict(ent) for ent in self.entries.values() if not ent.get("terminal")]


# ---------------------------------------------------------------------------
# CustomJob Specification Builders
# ---------------------------------------------------------------------------


def _worst_case_cost_usd(sched_timeout_sec: float, spot_usd_per_hour: float) -> float:
    return (float(sched_timeout_sec) / 3600.0) * float(spot_usd_per_hour)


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
    trial_deadline_sec: float = 3600.0,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    data_gcs_root: str = "",
    private_gcs_prefix: str = "",
    baseline_recipe_id: str = "",
    baseline_replica_recipe_id: str = "",
    noise_replica_pairs: str = "",
    boot_disk_gb: int = DEFAULT_BOOT_DISK_GB,
) -> dict[str, Any]:
    assert_approved_project(project)
    validate_capri_gcs_uri(gcs_root)
    validate_capri_gcs_uri(recipe_gcs_uri)
    if data_gcs_root:
        validate_capri_gcs_uri(data_gcs_root)
    if private_gcs_prefix:
        validate_capri_gcs_uri(private_gcs_prefix)
    _validate_positive_float("trial_deadline_sec", trial_deadline_sec)
    _validate_positive_float("spot_usd_per_hour", spot_usd_per_hour)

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
        "--attempt-num",
        str(int(attempt_num)),
        "--recipe-gcs-uri",
        recipe_gcs_uri,
        "--splits-manifest",
        LOCKED_AR_SPLITS_MANIFEST,
        "--fixed-steps",
        str(LOCKED_AR_FIXED_STEPS),
        "--trial-deadline-sec",
        str(int(math.ceil(trial_deadline_sec))),
        "--expected-gpu-type",
        LOCKED_AR_GPU_TYPE,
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

    sched_timeout_sec = int(math.ceil(trial_deadline_sec)) + DEFAULT_AR_TRIAL_STARTUP_BUFFER_SEC
    max_cost = _worst_case_cost_usd(sched_timeout_sec, spot_usd_per_hour)
    return {
        "project": project,
        "region": region,
        "displayName": display_name,
        "mode": "ar-trial",
        "round_id": round_id,
        "recipe_id": recipe_id,
        "recipe_gcs_uri": recipe_gcs_uri,
        "attempt_num": int(attempt_num),
        "trial_key": f"{round_id}:{recipe_id}:a{int(attempt_num)}",
        "labels": labels,
        "sched_timeout_sec": sched_timeout_sec,
        "estimated_max_cost_usd": round(max_cost, 4),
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
                "timeout": f"{sched_timeout_sec}s",
                "strategy": "SPOT",
            },
        },
    }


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
    boot_disk_gb: int = DEFAULT_BOOT_DISK_GB,
) -> dict[str, Any]:
    assert_approved_project(project)
    validate_capri_gcs_uri(gcs_root)
    if data_gcs_root:
        validate_capri_gcs_uri(data_gcs_root)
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
        LOCKED_AR_GPU_TYPE,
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

    sched_timeout_sec = int(math.ceil(sft_deadline_sec))
    max_cost = _worst_case_cost_usd(sched_timeout_sec, spot_usd_per_hour)
    return {
        "project": project,
        "region": region,
        "displayName": display_name,
        "mode": "sft",
        "run_name": run_name,
        "attempt_num": int(attempt_num),
        "labels": labels,
        "sched_timeout_sec": sched_timeout_sec,
        "estimated_max_cost_usd": round(max_cost, 4),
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
                "timeout": f"{sched_timeout_sec}s",
                "strategy": "SPOT",
            },
        },
    }


def build_smoke_job_spec(
    *,
    project: str,
    region: str,
    image_uri: str,
    gcs_root: str,
    smoke_deadline_sec: float = DEFAULT_SMOKE_DEADLINE_SEC,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    boot_disk_gb: int = DEFAULT_BOOT_DISK_GB,
) -> dict[str, Any]:
    assert_approved_project(project)
    validate_capri_gcs_uri(gcs_root)
    _validate_positive_float("smoke_deadline_sec", smoke_deadline_sec)
    if float(smoke_deadline_sec) > DEFAULT_SMOKE_DEADLINE_SEC:
        raise ValueError(
            f"A100 smoke deadline capped at {DEFAULT_SMOKE_DEADLINE_SEC:.0f}s (20 min), got {smoke_deadline_sec}"
        )
    _validate_positive_float("spot_usd_per_hour", spot_usd_per_hour)

    ts_tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    display_name = sanitize_capri_display_name(f"capri-smoke-a100-{ts_tag}")
    labels = {
        "project": "capri",
        "mode": "smoke",
        "gpu": "a100-spot",
    }
    container_args = [
        "--mode",
        "smoke",
        "--gcs-root",
        gcs_root.rstrip("/"),
        "--expected-gpu-type",
        LOCKED_AR_GPU_TYPE,
        "--vertex-region",
        region,
        "--vertex-job-id",
        display_name,
    ]
    env_vars: list[dict[str, Any]] = [
        {"name": "CAPRI_GCS_ROOT", "value": gcs_root.rstrip("/")},
        {"name": "CAPRI_VERTEX_REGION", "value": region},
    ]
    sched_timeout_sec = int(math.ceil(smoke_deadline_sec))
    max_cost = _worst_case_cost_usd(sched_timeout_sec, spot_usd_per_hour)
    return {
        "project": project,
        "region": region,
        "displayName": display_name,
        "mode": "smoke",
        "labels": labels,
        "sched_timeout_sec": sched_timeout_sec,
        "estimated_max_cost_usd": round(max_cost, 4),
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
                "timeout": f"{sched_timeout_sec}s",
                "strategy": "SPOT",
            },
        },
    }


# ---------------------------------------------------------------------------
# GCloud Vertex AI RPC Wrappers (Registry-bound + API-verified!)
# ---------------------------------------------------------------------------


def _verify_api_payload_is_capri(payload: dict[str, Any], *, expected_resource_name: str, region: str) -> None:
    if not isinstance(payload, dict):
        raise ValueError("Invalid Vertex API response payload")
    name = str(payload.get("name") or "")
    if expected_resource_name and name != expected_resource_name:
        raise ValueError(f"Vertex API resource name mismatch: expected {expected_resource_name!r}, got {name!r}")
    dn = str(payload.get("displayName") or "")
    labels = payload.get("labels") or {}
    if not isinstance(labels, dict):
        labels = {}
    assert_capri_job_isolation(
        VertexJobHandle(
            resource_name=name,
            display_name=dn,
            region=region,
            labels={str(k): str(v) for k, v in labels.items()},
        )
    )


def gcloud_create_custom_job(spec: dict[str, Any], *, registry: SubmissionRegistry) -> VertexJobHandle:
    project = assert_approved_project(spec["project"])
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
                f"--project={project}",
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
    res_name = _validate_resource_name(str(created["name"]), region=spec["region"])
    api_dn = str(created.get("displayName") or spec["displayName"])
    api_labels = dict(created.get("labels") or spec["labels"])
    api_handle = VertexJobHandle(
        resource_name=res_name,
        display_name=api_dn,
        region=spec["region"],
        labels={str(k): str(v) for k, v in api_labels.items()},
    )
    assert_capri_job_isolation(api_handle)

    sched_timeout_sec = int(spec.get("sched_timeout_sec") or 0)
    registry.record_submission(
        resource_name=res_name,
        project=project,
        region=spec["region"],
        display_name=api_handle.display_name,
        labels=api_handle.labels,
        mode=str(spec.get("mode") or "ar-trial"),
        round_id=str(spec.get("round_id") or ""),
        recipe_id=str(spec.get("recipe_id") or ""),
        trial_key=str(spec.get("trial_key") or ""),
        attempt_num=int(spec.get("attempt_num") or 1),
        reserved_usd=float(spec.get("estimated_max_cost_usd") or 0.0),
        max_runtime_sec=sched_timeout_sec,
    )
    return api_handle


def gcloud_describe_custom_job(
    handle: VertexJobHandle,
    *,
    project: str,
    registry: SubmissionRegistry,
) -> dict[str, Any]:
    assert_approved_project(project)
    assert_capri_job_isolation(handle)
    registry.require_owned_job(handle.resource_name, project=project, region=handle.region)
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
    payload = json.loads(res.stdout)
    _verify_api_payload_is_capri(payload, expected_resource_name=handle.resource_name, region=handle.region)
    state = str(payload.get("state") or "JOB_STATE_UNSPECIFIED")
    registry.update_state(handle.resource_name, state)
    return payload


def gcloud_cancel_custom_job(
    handle: VertexJobHandle,
    *,
    project: str,
    registry: SubmissionRegistry,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
) -> None:
    """Strictly verified cancel: checks registry ownership AND re-reads live API job before cancelling."""
    assert_approved_project(project)
    assert_capri_job_isolation(handle)
    registry.require_owned_job(handle.resource_name, project=project, region=handle.region)

    live = (
        describe_fn(handle)
        if describe_fn is not None
        else gcloud_describe_custom_job(handle, project=project, registry=registry)
    )
    _verify_api_payload_is_capri(live, expected_resource_name=handle.resource_name, region=handle.region)
    if str(live.get("state") or "") in _TERMINAL_STATES:
        registry.update_state(handle.resource_name, str(live["state"]))
        return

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
        raise RuntimeError(f"gcloud ai custom-jobs cancel failed (rc={res.returncode}): {res.stderr.strip()}")
    registry.update_state(handle.resource_name, "JOB_STATE_CANCELLING")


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


def _default_read_gcs_text(uri: str) -> str:
    validate_capri_gcs_uri(uri)
    raw = _gcloud_cat(uri, timeout=DEFAULT_GCLOUD_TIMEOUT_SEC)
    if raw is None:
        raise FileNotFoundError(f"GCS object not found: {uri}")
    return raw


# ---------------------------------------------------------------------------
# Cross-Ledger Single-GPU-Type Guard + Pre-Launch Round Reservation
# ---------------------------------------------------------------------------


def reserve_round_gpu_type(
    *,
    gcs_root: str,
    round_id: str,
    expected_gpu_type: str = LOCKED_AR_GPU_TYPE,
    colab_ledger_gcs: str = DEFAULT_COLAB_LEDGER_GCS,
    load_ledger_fn: Callable[[str, Path], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Check BOTH Colab and Vertex ledgers for round GPU mixing, then lock ``round_id`` to A100 before launch."""
    validate_capri_gcs_uri(gcs_root)
    loader = load_ledger_fn or load_existing_ledger
    vertex_ledger_uri = f"{gcs_root.rstrip('/')}/autoresearch/ledger.jsonl"

    with tempfile.TemporaryDirectory(prefix="capri_gpu_lock_") as tmpd:
        tmp_dir = Path(tmpd)
        combined_entries: list[dict[str, Any]] = []
        combined_entries.extend(loader(vertex_ledger_uri, tmp_dir / "vertex_ledger.jsonl"))
        if colab_ledger_gcs:
            combined_entries.extend(loader(colab_ledger_gcs, tmp_dir / "colab_ledger.jsonl"))
        assert_single_gpu_type_for_round(
            combined_entries,
            round_id=round_id,
            current_gpu_type=expected_gpu_type,
        )

        lock_uri = f"{gcs_root.rstrip('/')}/autoresearch/round_locks/{round_id}.json"
        validate_capri_gcs_uri(lock_uri)
        lock_payload = {
            "round_id": round_id,
            "gpu_type": expected_gpu_type,
            "platform": "vertex",
            "project": APPROVED_GCP_PROJECT,
            "reserved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        for _attempt in range(3):
            gen = get_gcs_object_generation(lock_uri)
            if gen != "0":
                existing = gcloud_read_json_uri(lock_uri)
                if not existing:
                    raise GCSRPCError(f"Round lock exists at {lock_uri} but could not be read")
                locked_gpu = str(existing.get("gpu_type") or "")
                if locked_gpu != expected_gpu_type:
                    raise RuntimeError(
                        f"cross_gpu_round_mixing: round {round_id!r} already locked to {locked_gpu!r}"
                    )
                return existing
            lock_file = tmp_dir / "round_lock.json"
            lock_file.write_text(json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8")
            try:
                _gcloud_cp(str(lock_file), lock_uri, if_generation_match="0", timeout=DEFAULT_GCLOUD_TIMEOUT_SEC)
                return lock_payload
            except GCSRPCError as exc:
                if _is_gcs_precondition_failed(str(exc)):
                    continue
                raise
    raise GCSRPCError(f"Failed to acquire round GPU lock for {round_id}")


# ---------------------------------------------------------------------------
# Cleanup Command (cancels lingering owned Capri jobs in approved project)
# ---------------------------------------------------------------------------


def run_cleanup(
    *,
    project: str,
    registry: SubmissionRegistry,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
    cancel_fn: Callable[[VertexJobHandle], None] | None = None,
    poll_interval_sec: float = 5.0,
    wait_timeout_sec: float = 60.0,
) -> dict[str, Any]:
    assert_approved_project(project)
    registry.sync_from_gcs()
    _describe = describe_fn or (lambda h: gcloud_describe_custom_job(h, project=project, registry=registry))
    _cancel = cancel_fn or (lambda h: gcloud_cancel_custom_job(h, project=project, registry=registry, describe_fn=_describe))

    active_entries = registry.list_active_entries()
    pending_handles: list[VertexJobHandle] = []
    already_terminal: list[str] = []
    cancelled: list[str] = []

    for ent in active_entries:
        rn = str(ent["resource_name"])
        reg = str(ent["region"])
        registry.require_owned_job(rn, project=project, region=reg)
        handle = VertexJobHandle(
            resource_name=rn,
            display_name=str(ent["display_name"]),
            region=reg,
            labels={str(k): str(v) for k, v in (ent.get("labels") or {}).items()},
        )
        live = _describe(handle)
        _verify_api_payload_is_capri(live, expected_resource_name=rn, region=reg)
        st = str(live.get("state") or "JOB_STATE_UNSPECIFIED")
        if st in _TERMINAL_STATES:
            registry.update_state(rn, st)
            already_terminal.append(rn)
            continue
        _cancel(handle)
        cancelled.append(rn)
        pending_handles.append(handle)

    t_wait = time.monotonic()
    while pending_handles and (time.monotonic() - t_wait) < wait_timeout_sec:
        time.sleep(min(poll_interval_sec, max(0.01, wait_timeout_sec - (time.monotonic() - t_wait))))
        still_running: list[VertexJobHandle] = []
        for h in pending_handles:
            live = _describe(h)
            st = str(live.get("state") or "JOB_STATE_UNSPECIFIED")
            registry.update_state(h.resource_name, st)
            if st not in _TERMINAL_STATES:
                still_running.append(h)
        pending_handles = still_running

    return {
        "status": "CLEAN",
        "cancelled_count": len(cancelled),
        "cancelled": cancelled,
        "already_terminal": already_terminal,
        "still_non_terminal": [h.resource_name for h in pending_handles],
    }


# ---------------------------------------------------------------------------
# Parallel AR Round Orchestrator (worst-case $ reservation, terminal failover)
# ---------------------------------------------------------------------------


@dataclass
class _ActiveTrial:
    recipe_id: str
    recipe_gcs_uri: str
    handle: VertexJobHandle
    region_idx: int
    attempt_num: int
    submitted_mono: float
    reserved_usd: float
    running_since_mono: float | None = None
    last_state: str = "JOB_STATE_QUEUED"
    cancelling: bool = False
    cancel_reason: str = ""


def _wait_all_cancelled_terminal(
    active_handles: Sequence[VertexJobHandle],
    *,
    project: str,
    registry: SubmissionRegistry,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]],
    cancel_fn: Callable[[VertexJobHandle], None],
    wait_sec: float = 30.0,
) -> None:
    pending: list[VertexJobHandle] = []
    for h in active_handles:
        try:
            assert_capri_job_isolation(h)
            registry.require_owned_job(h.resource_name, project=project, region=h.region)
            cancel_fn(h)
            pending.append(h)
        except Exception as exc:
            print(f"[WARN] Cancel failed for {h.resource_name}: {exc}", file=sys.stderr)
    t0 = time.monotonic()
    while pending and (time.monotonic() - t0) < wait_sec:
        time.sleep(min(0.25, max(0.01, wait_sec - (time.monotonic() - t0))))
        still: list[VertexJobHandle] = []
        for h in pending:
            try:
                info = describe_fn(h)
                st = str(info.get("state") or "JOB_STATE_UNSPECIFIED")
                registry.update_state(h.resource_name, st)
                if st not in _TERMINAL_STATES:
                    still.append(h)
            except Exception:
                still.append(h)
        pending = still


def _validate_unique_recipe_specs(recipe_specs: Sequence[dict[str, str]]) -> None:
    seen_ids: set[str] = set()
    seen_uris: set[str] = set()
    for spec in recipe_specs:
        rid = str(spec.get("recipe_id") or "").strip()
        uri = str(spec.get("recipe_gcs_uri") or "").strip()
        if not rid:
            raise ValueError(f"Empty recipe_id in recipe spec: {spec!r}")
        validate_capri_gcs_uri(uri)
        if rid in seen_ids:
            raise ValueError(f"Duplicate recipe_id before submit: {rid!r}")
        if uri in seen_uris:
            raise ValueError(f"Duplicate recipe_gcs_uri before submit: {uri!r}")
        seen_ids.add(rid)
        seen_uris.add(uri)


def run_ar_round_orchestrator(
    *,
    round_id: str,
    recipe_specs: Sequence[dict[str, str]],
    project: str,
    regions: Sequence[str],
    image_uri: str,
    gcs_root: str,
    budget_usd: float = 20.0,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    pending_timeout_sec: float = 600.0,
    trial_deadline_sec: float = 3600.0,
    round_deadline_sec: float = 10800.0,
    poll_interval_sec: float = 30.0,
    max_preemptions: int = 3,
    max_parallel: int = 9,
    data_gcs_root: str = "",
    private_gcs_prefix: str = "",
    baseline_recipe_id: str = "",
    baseline_replica_recipe_id: str = "",
    noise_replica_pairs: str = "",
    colab_ledger_gcs: str = DEFAULT_COLAB_LEDGER_GCS,
    registry: SubmissionRegistry | None = None,
    load_ledger_fn: Callable[[str, Path], list[dict[str, Any]]] | None = None,
    reserve_round_gpu_fn: Callable[..., Any] | None = None,
    create_fn: Callable[[dict[str, Any]], VertexJobHandle] | None = None,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
    cancel_fn: Callable[[VertexJobHandle], None] | None = None,
    read_status_fn: Callable[[str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    assert_approved_project(project)
    validate_capri_gcs_uri(gcs_root)
    if data_gcs_root:
        validate_capri_gcs_uri(data_gcs_root)
    if private_gcs_prefix:
        validate_capri_gcs_uri(private_gcs_prefix)
    _validate_unique_recipe_specs(recipe_specs)

    _validate_positive_float("budget_usd", budget_usd)
    _validate_positive_float("spot_usd_per_hour", spot_usd_per_hour)
    _validate_positive_float("pending_timeout_sec", pending_timeout_sec)
    _validate_positive_float("trial_deadline_sec", trial_deadline_sec)
    _validate_positive_float("round_deadline_sec", round_deadline_sec)
    _validate_positive_float("poll_interval_sec", poll_interval_sec)
    region_list = _validate_regions(regions)
    cap_parallel = max(1, min(int(max_parallel), len(region_list) * MAX_SPOT_A100_PER_REGION))

    reg = registry or SubmissionRegistry(
        local_path=DEFAULT_REGISTRY_PATH,
        gcs_uri=f"{gcs_root.rstrip('/')}/vertex_registry/submissions.json",
    )

    # Reserve GPU type=A100 across BOTH Colab and Vertex ledgers BEFORE launching any job!
    if reserve_round_gpu_fn is not None:
        reserve_round_gpu_fn(
            gcs_root=gcs_root,
            round_id=round_id,
            expected_gpu_type=LOCKED_AR_GPU_TYPE,
            colab_ledger_gcs=colab_ledger_gcs,
            load_ledger_fn=load_ledger_fn,
        )
    else:
        reserve_round_gpu_type(
            gcs_root=gcs_root,
            round_id=round_id,
            expected_gpu_type=LOCKED_AR_GPU_TYPE,
            colab_ledger_gcs=colab_ledger_gcs,
            load_ledger_fn=load_ledger_fn,
        )

    _create = create_fn or (lambda spec: gcloud_create_custom_job(spec, registry=reg))
    _describe = describe_fn or (lambda h: gcloud_describe_custom_job(h, project=project, registry=reg))
    _cancel = cancel_fn or (lambda h: gcloud_cancel_custom_job(h, project=project, registry=reg, describe_fn=_describe))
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
    closed_actual_usd = 0.0
    t_round_start = time.monotonic()

    def _reserved_active_usd() -> float:
        return sum(tr.reserved_usd for tr in active.values())

    def _current_elapsed_usd(now_m: float) -> float:
        running_sec = 0.0
        for tr in active.values():
            start_ref = tr.running_since_mono if tr.running_since_mono is not None else tr.submitted_mono
            running_sec += max(0.0, now_m - start_ref)
        return closed_actual_usd + (running_sec / 3600.0) * spot_usd_per_hour

    def _region_active_count(region_name: str) -> int:
        return sum(1 for tr in active.values() if tr.handle.region == region_name)

    def _abort_active(wait_sec: float = 30.0) -> None:
        if not active:
            return
        _wait_all_cancelled_terminal(
            [tr.handle for tr in active.values()],
            project=project,
            registry=reg,
            describe_fn=_describe,
            cancel_fn=_cancel,
            wait_sec=wait_sec,
        )
        active.clear()

    interrupted = {"flag": False}

    def _on_signal(_signum: int, _frame: Any) -> None:
        interrupted["flag"] = True

    prev_int = signal.signal(signal.SIGINT, _on_signal)
    prev_term = signal.signal(signal.SIGTERM, _on_signal)

    final_status = "DONE"
    try:
        while pending_queue or active:
            if interrupted["flag"]:
                _abort_active()
                final_status = "INTERRUPTED"
                break

            now_m = time.monotonic()
            if (now_m - t_round_start) >= round_deadline_sec:
                _abort_active()
                final_status = "ROUND_DEADLINE_EXCEEDED"
                break

            if _current_elapsed_usd(now_m) >= budget_usd:
                _abort_active()
                final_status = "BUDGET_EXCEEDED"
                break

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

                reg_name = region_list[chosen_idx]
                spec = build_ar_trial_job_spec(
                    project=project,
                    region=reg_name,
                    image_uri=image_uri,
                    gcs_root=gcs_root,
                    round_id=round_id,
                    recipe_id=item["recipe_id"],
                    recipe_gcs_uri=item["recipe_gcs_uri"],
                    attempt_num=item["attempts"] + 1,
                    trial_deadline_sec=trial_deadline_sec,
                    spot_usd_per_hour=spot_usd_per_hour,
                    data_gcs_root=data_gcs_root,
                    private_gcs_prefix=private_gcs_prefix,
                    baseline_recipe_id=baseline_recipe_id,
                    baseline_replica_recipe_id=baseline_replica_recipe_id,
                    noise_replica_pairs=noise_replica_pairs,
                )
                worst_case_usd = _worst_case_cost_usd(spec["sched_timeout_sec"], spot_usd_per_hour)

                # Hard pre-submit worst-case budget reservation gate!
                if (closed_actual_usd + _reserved_active_usd() + worst_case_usd) > budget_usd:
                    still_waiting.append(item)
                    continue

                item["attempts"] += 1
                handle = _create(spec)
                assert_capri_job_isolation(handle)
                reg.require_owned_job(handle.resource_name, project=project, region=reg_name)
                active[item["recipe_id"]] = _ActiveTrial(
                    recipe_id=item["recipe_id"],
                    recipe_gcs_uri=item["recipe_gcs_uri"],
                    handle=handle,
                    region_idx=chosen_idx,
                    attempt_num=item["attempts"],
                    submitted_mono=time.monotonic(),
                    reserved_usd=worst_case_usd,
                )
            pending_queue = still_waiting

            if not active:
                if pending_queue:
                    # Nothing active can release reservation -> single attempt exceeds remaining budget!
                    final_status = "BUDGET_EXCEEDED"
                break

            time.sleep(min(poll_interval_sec, max(0.01, round_deadline_sec - (time.monotonic() - t_round_start))))
            now_m = time.monotonic()

            for rid, tr in list(active.items()):
                info = _describe(tr.handle)
                _verify_api_payload_is_capri(info, expected_resource_name=tr.handle.resource_name, region=tr.handle.region)
                state = str(info.get("state") or "JOB_STATE_UNSPECIFIED")
                tr.last_state = state
                reg.update_state(tr.handle.resource_name, state)

                if state == "JOB_STATE_RUNNING" and tr.running_since_mono is None:
                    tr.running_since_mono = now_m

                # 1. Terminal state reached (only NOW release reservation / trigger failover!)
                if state in _TERMINAL_STATES:
                    run_sec = max(0.0, now_m - tr.running_since_mono) if tr.running_since_mono is not None else 0.0
                    closed_actual_usd += (run_sec / 3600.0) * spot_usd_per_hour
                    del active[rid]

                    if tr.cancelling:
                        if tr.cancel_reason == "trial_deadline":
                            failed[rid] = {"status": "FAILED", "reason": "trial_deadline_exceeded"}
                        elif tr.attempt_num <= max_preemptions:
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

                    gcs_st = _read_status(rid)
                    if state == "JOB_STATE_SUCCEEDED" and gcs_st and gcs_st.get("status") in ("OK", "DISQUALIFIED", "INCOMPLETE"):
                        completed[rid] = gcs_st
                    elif tr.attempt_num <= max_preemptions and (gcs_st is None or gcs_st.get("status") != "OK"):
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
                    continue

                if tr.cancelling:
                    # Wait until terminal state before doing anything else with this slot!
                    continue

                # 2. PENDING timeout -> verified cancel ONLY; wait for TERMINAL before region failover!
                if state in _PENDING_STATES and (now_m - tr.submitted_mono) >= pending_timeout_sec:
                    assert_capri_job_isolation(tr.handle)
                    _cancel(tr.handle)
                    tr.cancelling = True
                    tr.cancel_reason = "pending_timeout"
                    continue

                # 3. Running hang / trial deadline -> verified cancel ONLY
                if state == "JOB_STATE_RUNNING" and tr.running_since_mono is not None:
                    if (now_m - tr.running_since_mono) >= trial_deadline_sec:
                        assert_capri_job_isolation(tr.handle)
                        _cancel(tr.handle)
                        tr.cancelling = True
                        tr.cancel_reason = "trial_deadline"
                        continue
    except BaseException:
        _abort_active()
        raise
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)

    if final_status == "DONE" and failed:
        final_status = "PARTIAL_FAILED"

    return {
        "status": final_status,
        "round_id": round_id,
        "completed": completed,
        "failed": failed,
        "estimated_spent_usd": round(_current_elapsed_usd(time.monotonic()), 4),
        "budget_usd": budget_usd,
    }


# ---------------------------------------------------------------------------
# SFT & Smoke Orchestrators (same worst-case budget + registry + cleanup safety)
# ---------------------------------------------------------------------------


def run_single_job_orchestrator(
    *,
    mode: str,
    build_spec_fn: Callable[[str, int], dict[str, Any]],
    project: str,
    regions: Sequence[str],
    gcs_root: str,
    budget_usd: float,
    spot_usd_per_hour: float,
    pending_timeout_sec: float,
    round_deadline_sec: float,
    poll_interval_sec: float,
    max_preemptions: int,
    registry: SubmissionRegistry | None = None,
    create_fn: Callable[[dict[str, Any]], VertexJobHandle] | None = None,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
    cancel_fn: Callable[[VertexJobHandle], None] | None = None,
) -> dict[str, Any]:
    assert_approved_project(project)
    validate_capri_gcs_uri(gcs_root)
    region_list = _validate_regions(regions)
    _validate_positive_float("budget_usd", budget_usd)
    _validate_positive_float("spot_usd_per_hour", spot_usd_per_hour)

    reg = registry or SubmissionRegistry(
        local_path=DEFAULT_REGISTRY_PATH,
        gcs_uri=f"{gcs_root.rstrip('/')}/vertex_registry/submissions.json",
    )
    _create = create_fn or (lambda spec: gcloud_create_custom_job(spec, registry=reg))
    _describe = describe_fn or (lambda h: gcloud_describe_custom_job(h, project=project, registry=reg))
    _cancel = cancel_fn or (lambda h: gcloud_cancel_custom_job(h, project=project, registry=reg, describe_fn=_describe))

    t_start = time.monotonic()
    closed_actual_usd = 0.0
    reg_idx = 0

    for attempt in range(1, max_preemptions + 2):
        if (time.monotonic() - t_start) >= round_deadline_sec:
            return {"status": "ROUND_DEADLINE_EXCEEDED", "mode": mode, "spent_usd": round(closed_actual_usd, 4)}
        spec = build_spec_fn(region_list[reg_idx % len(region_list)], attempt)
        worst_case_usd = _worst_case_cost_usd(spec["sched_timeout_sec"], spot_usd_per_hour)
        if (closed_actual_usd + worst_case_usd) > budget_usd:
            return {
                "status": "BUDGET_EXCEEDED",
                "mode": mode,
                "spent_usd": round(closed_actual_usd, 4),
                "next_worst_case_usd": round(worst_case_usd, 4),
                "budget_usd": budget_usd,
            }

        handle = _create(spec)
        sub_m = time.monotonic()
        run_m: float | None = None
        cancelling = False
        try:
            while True:
                time.sleep(poll_interval_sec)
                now_m = time.monotonic()
                info = _describe(handle)
                _verify_api_payload_is_capri(info, expected_resource_name=handle.resource_name, region=handle.region)
                state = str(info.get("state") or "JOB_STATE_UNSPECIFIED")
                reg.update_state(handle.resource_name, state)
                if state == "JOB_STATE_RUNNING" and run_m is None:
                    run_m = now_m

                if state in _TERMINAL_STATES:
                    if run_m is not None:
                        closed_actual_usd += ((max(0.0, now_m - run_m)) / 3600.0) * spot_usd_per_hour
                    if state == "JOB_STATE_SUCCEEDED":
                        return {
                            "status": "DONE",
                            "mode": mode,
                            "attempt": attempt,
                            "job": handle.resource_name,
                            "spent_usd": round(closed_actual_usd, 4),
                        }
                    reg_idx += 1
                    break

                if cancelling:
                    continue

                cur_spent = closed_actual_usd + (
                    ((max(0.0, now_m - (run_m or sub_m))) / 3600.0) * spot_usd_per_hour
                )
                if cur_spent >= budget_usd or (now_m - t_start) >= round_deadline_sec:
                    _wait_all_cancelled_terminal(
                        [handle], project=project, registry=reg, describe_fn=_describe, cancel_fn=_cancel
                    )
                    return {"status": "BUDGET_EXCEEDED", "mode": mode, "spent_usd": round(cur_spent, 4)}

                if state in _PENDING_STATES and (now_m - sub_m) >= pending_timeout_sec:
                    _cancel(handle)
                    cancelling = True
        except BaseException:
            _wait_all_cancelled_terminal(
                [handle], project=project, registry=reg, describe_fn=_describe, cancel_fn=_cancel
            )
            raise

    return {"status": "FAILED", "mode": mode, "spent_usd": round(closed_actual_usd, 4)}


# ---------------------------------------------------------------------------
# CLI Entrypoint (wrapped by scripts/run_vertex.sh)
# ---------------------------------------------------------------------------


def _collect_ar_recipe_specs(
    args: argparse.Namespace,
    *,
    read_gcs_text_fn: Callable[[str], str] | None = None,
) -> list[dict[str, str]]:
    """Resolve AR recipes using YAML ``recipe_id`` ONLY (never filenames) and reject duplicates."""
    specs: list[dict[str, str]] = []
    gcs_queue_prefix = f"{args.gcs_root.rstrip('/')}/autoresearch/queue"
    local_yaml_by_name: dict[str, AutoresearchRecipe] = {}

    if args.recipes_dir:
        rdir = Path(args.recipes_dir)
        for yp in sorted(rdir.glob("*.yaml")):
            rec = load_and_validate_recipe(yp)
            local_yaml_by_name[yp.name] = rec
            if not args.recipe_gcs_uri:
                specs.append({"recipe_id": rec.recipe_id, "recipe_gcs_uri": f"{gcs_queue_prefix}/{yp.name}"})

    reader = read_gcs_text_fn or _default_read_gcs_text
    for uri in args.recipe_gcs_uri or []:
        validate_capri_gcs_uri(uri)
        fname = uri.rstrip("/").rsplit("/", 1)[-1]
        if fname in local_yaml_by_name:
            rec = local_yaml_by_name[fname]
        elif args.dry_run and read_gcs_text_fn is None:
            raise ValueError(
                "--dry-run with --recipe-gcs-uri cannot derive recipe_id from filename without calling gcloud; "
                "also pass --recipes-dir containing the local YAML files."
            )
        else:
            yaml_txt = reader(uri)
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=True, encoding="utf-8") as tf:
                tf.write(yaml_txt)
                tf.flush()
                rec = load_and_validate_recipe(Path(tf.name))
        specs.append({"recipe_id": rec.recipe_id, "recipe_gcs_uri": uri})

    if not specs:
        raise ValueError("Provide --recipes-dir or at least one --recipe-gcs-uri for --mode ar-round")
    _validate_unique_recipe_specs(specs)
    return specs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capri Vertex AI Spot A100 Custom Jobs launcher.")
    p.add_argument("--mode", default="", choices=("", "ar-round", "sft", "smoke", "cleanup"))
    p.add_argument("--cleanup", action="store_true", help="Cancel all unfinished launcher-created Capri jobs.")
    p.add_argument("--project", default=DEFAULT_GCP_PROJECT)
    p.add_argument("--regions", default=",".join(DEFAULT_SPOT_REGIONS))
    p.add_argument("--image-uri", default="", help="Artifact Registry container image URI.")
    p.add_argument("--gcs-root", required=True, help="GCS root prefix inside dedicated Capri bucket.")
    p.add_argument("--data-gcs-root", default="", help="Optional separate GCS prefix inside Capri bucket.")
    p.add_argument("--private-gcs-prefix", default="")
    p.add_argument("--colab-ledger-gcs", default=DEFAULT_COLAB_LEDGER_GCS)
    p.add_argument("--registry-file", type=Path, default=DEFAULT_REGISTRY_PATH)
    p.add_argument("--budget-usd", type=float, default=20.0)
    p.add_argument("--spot-usd-per-hour", type=float, default=DEFAULT_SPOT_A100_USD_PER_HOUR)
    p.add_argument("--pending-timeout-sec", type=float, default=600.0)
    p.add_argument("--trial-deadline-sec", type=float, default=3600.0)
    p.add_argument("--round-deadline-sec", type=float, default=10800.0)
    p.add_argument("--poll-interval-sec", type=float, default=30.0)
    p.add_argument("--max-preemptions", type=int, default=3)
    p.add_argument("--max-parallel", type=int, default=9)
    p.add_argument("--dry-run", action="store_true", help="Print JSON job specs without calling gcloud.")
    # AR round args (fixed_steps=16 & splits=v2 are LOCKED for comparability — NO CLI overrides!)
    p.add_argument("--round-id", default="round2")
    p.add_argument("--recipes-dir", default="")
    p.add_argument("--recipe-gcs-uri", action="append", default=[])
    p.add_argument("--baseline-recipe-id", default="")
    p.add_argument("--baseline-replica-recipe-id", default="")
    p.add_argument("--noise-replica-pairs", default="")
    # SFT / Smoke args
    p.add_argument("--config", default="")
    p.add_argument("--sft-deadline-sec", type=float, default=21600.0)
    p.add_argument("--smoke-deadline-sec", type=float, default=DEFAULT_SMOKE_DEADLINE_SEC)
    args = p.parse_args(argv)
    if args.cleanup:
        args.mode = "cleanup"
    if not args.mode:
        p.error("--mode is required unless --cleanup is set")
    if args.mode != "cleanup" and not args.image_uri:
        p.error("--image-uri is required for --mode " + args.mode)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    assert_keyless_adc_env()
    assert_approved_project(args.project)
    validate_capri_gcs_uri(args.gcs_root)
    if args.data_gcs_root:
        validate_capri_gcs_uri(args.data_gcs_root)
    if args.private_gcs_prefix:
        validate_capri_gcs_uri(args.private_gcs_prefix)

    reg = SubmissionRegistry(
        local_path=args.registry_file,
        gcs_uri=f"{args.gcs_root.rstrip('/')}/vertex_registry/submissions.json",
    )

    if args.mode == "cleanup":
        if args.dry_run:
            reg.sync_from_gcs()
            print(json.dumps({"dry_run": True, "mode": "cleanup", "candidates": reg.list_active_entries()}, indent=2))
            return 0
        out = run_cleanup(project=args.project, registry=reg)
        print(json.dumps(out, indent=2))
        return 0 if not out["still_non_terminal"] else 1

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
                trial_deadline_sec=args.trial_deadline_sec,
                spot_usd_per_hour=args.spot_usd_per_hour,
                data_gcs_root=args.data_gcs_root,
                private_gcs_prefix=args.private_gcs_prefix,
                baseline_recipe_id=args.baseline_recipe_id,
                baseline_replica_recipe_id=args.baseline_replica_recipe_id,
                noise_replica_pairs=args.noise_replica_pairs,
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
            data_gcs_root=args.data_gcs_root,
            private_gcs_prefix=args.private_gcs_prefix,
            baseline_recipe_id=args.baseline_recipe_id,
            baseline_replica_recipe_id=args.baseline_replica_recipe_id,
            noise_replica_pairs=args.noise_replica_pairs,
            colab_ledger_gcs=args.colab_ledger_gcs,
            registry=reg,
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] == "DONE" else 1

    if args.mode == "smoke":
        eff_budget = min(float(args.budget_usd), DEFAULT_SMOKE_BUDGET_USD)
        eff_deadline = min(float(args.smoke_deadline_sec), DEFAULT_SMOKE_DEADLINE_SEC)
        job_spec = build_smoke_job_spec(
            project=args.project,
            region=regions[0],
            image_uri=args.image_uri,
            gcs_root=args.gcs_root,
            smoke_deadline_sec=eff_deadline,
            spot_usd_per_hour=args.spot_usd_per_hour,
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "mode": "smoke",
                        "project": args.project,
                        "regions": regions,
                        "spot_usd_per_hour": args.spot_usd_per_hour,
                        "budget_usd": eff_budget,
                        "estimated_max_total_usd": job_spec["estimated_max_cost_usd"],
                        "jobs": [job_spec],
                    },
                    indent=2,
                )
            )
            return 0
        summary = run_single_job_orchestrator(
            mode="smoke",
            build_spec_fn=lambda r, _att: build_smoke_job_spec(
                project=args.project,
                region=r,
                image_uri=args.image_uri,
                gcs_root=args.gcs_root,
                smoke_deadline_sec=eff_deadline,
                spot_usd_per_hour=args.spot_usd_per_hour,
            ),
            project=args.project,
            regions=regions,
            gcs_root=args.gcs_root,
            budget_usd=eff_budget,
            spot_usd_per_hour=args.spot_usd_per_hour,
            pending_timeout_sec=args.pending_timeout_sec,
            round_deadline_sec=eff_deadline + 300.0,
            poll_interval_sec=args.poll_interval_sec,
            max_preemptions=1,
            registry=reg,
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

    summary = run_single_job_orchestrator(
        mode="sft",
        build_spec_fn=lambda r, att: build_sft_job_spec(
            project=args.project,
            region=r,
            image_uri=args.image_uri,
            gcs_root=args.gcs_root,
            config_path=args.config,
            attempt_num=att,
            sft_deadline_sec=args.sft_deadline_sec,
            spot_usd_per_hour=args.spot_usd_per_hour,
            data_gcs_root=args.data_gcs_root,
        ),
        project=args.project,
        regions=regions,
        gcs_root=args.gcs_root,
        budget_usd=args.budget_usd,
        spot_usd_per_hour=args.spot_usd_per_hour,
        pending_timeout_sec=args.pending_timeout_sec,
        round_deadline_sec=args.round_deadline_sec,
        poll_interval_sec=args.poll_interval_sec,
        max_preemptions=args.max_preemptions,
        registry=reg,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "DONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
