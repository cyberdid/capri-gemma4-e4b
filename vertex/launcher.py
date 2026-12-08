#!/usr/bin/env python3
"""Vertex AI Custom Jobs (Spot A100 40GB) launcher, watchdog & orchestrator for Capri Gemma 4 E4B.

Safety, isolation, and cost invariants:
- Approved GCP project ONLY: ``gen-lang-client-0673870453`` (project number ``249916677093``).
- Optional ``serviceAccount`` (omitted by default so Vertex uses the project's default service account;
  when provided, validated and attached via ``jobSpec.serviceAccount``).
- Variant A storage ONLY: dedicated Capri bucket (``capri-vertex-0673870453``), keyless ADC only.
- STRICTLY Spot scheduling (``scheduling.strategy == "SPOT"``) with server-side ``scheduling.timeout``.
- Every job carries displayName prefix ``capri-``, label ``project=capri``, and client ``capri_request_id``.
- Append-only ``SubmissionRegistry`` (``submissions.jsonl`` + Capri GCS mirror) records ``INTENT`` BEFORE
  create, reconciles lost-response creates by label filter, tracks ``ROUND_TERMINAL`` events, and
  ``describe``/``cancel`` verify live API metadata + registry ownership before acting.
- No ``$`` budget limits stop or block jobs (``--budget-usd`` is optional/advisory only, disabled by default).
- Default conservative all-in Spot A100 rate ``$2.50/hr`` (lower rates rejected without ``--allow-lower-spot-rate``).
- Actual spend computed from Vertex API ``startTime``/``endTime`` and always reported in summaries.
- Independent ``--watchdog`` loop checks live Capri jobs every 2 minutes and cancels stuck ``PENDING``
  (> N min), max-runtime hang violators, and orphaned jobs left after terminal round state without a live launcher.
- Disjoint Vertex AR rounds (``vx_*``) + dedicated ``autoresearch/vertex_ledger.jsonl`` + verified A100 smoke gate
  per image digest before launching any training job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / "src").is_dir() and str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ar.colab_queue_driver import (
    GCSRPCError,
    _gcloud_cat,
    _gcloud_cp,
    _is_gcs_precondition_failed,
    assert_single_gpu_type_for_round,
    get_gcs_object_generation,
    load_existing_ledger,
)
from ar.recipe_schema import AutoresearchRecipe, load_and_validate_recipe
from vertex.entrypoint import (
    VERTEX_LEDGER_REL,
    assert_keyless_adc_env,
    validate_capri_gcs_uri,
    validate_vertex_round_id,
    validate_vertex_sft_config,
)

APPROVED_GCP_PROJECT = "gen-lang-client-0673870453"
APPROVED_GCP_PROJECT_NUMBER = "249916677093"
DEFAULT_GCP_PROJECT = APPROVED_GCP_PROJECT
DEFAULT_WORKER_SERVICE_ACCOUNT = ""
DEFAULT_SPOT_REGIONS: tuple[str, ...] = ("us-central1", "europe-west4", "asia-southeast1")
MAX_SPOT_A100_PER_REGION = 8
DEFAULT_SPOT_A100_USD_PER_HOUR = 2.50
MIN_CONSERVATIVE_SPOT_USD_PER_HOUR = 2.50
DEFAULT_MACHINE_TYPE = "a2-highgpu-1g"
DEFAULT_ACCELERATOR_TYPE = "NVIDIA_TESLA_A100"
DEFAULT_BOOT_DISK_GB = 200
DEFAULT_GCLOUD_TIMEOUT_SEC = 45.0
DEFAULT_AR_TRIAL_STARTUP_BUFFER_SEC = 300
DEFAULT_PENDING_TIMEOUT_SEC = 600.0
DEFAULT_INTENT_EXPIRY_GRACE_SEC = 600.0
DEFAULT_HEARTBEAT_TTL_SEC = 180.0
MAX_REGISTRY_CAS_RETRIES = 12
DEFAULT_SMOKE_DEADLINE_SEC = 1200.0
DEFAULT_SMOKE_MAX_PREEMPTIONS = 0
DEFAULT_WATCHDOG_INTERVAL_SEC = 120.0
DEFAULT_COLAB_LEDGER_GCS = "gs://oe-colab-scale-0903767759/capri-gemma4-e4b/autoresearch/ledger.jsonl"
DEFAULT_REGISTRY_PATH = REPO_ROOT / "work" / "vertex_submissions.jsonl"

LOCKED_AR_FIXED_STEPS = 16
LOCKED_AR_SPLITS_MANIFEST = "ar/splits_manifest_v2.json"
LOCKED_AR_GPU_TYPE = "A100"
LOCKED_AR_MIN_COMPARABLE_RESULTS = 9

_FORBIDDEN_NAME_TOKENS = ("trellis2", "stranding")
_LABEL_SANITIZE_RE = re.compile(r"[^a-z0-9_-]+")
_DISPLAY_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_WORKER_SA_RE = re.compile(
    r"^[a-z0-9][a-z0-9._-]*@[a-z0-9.-]+\.gserviceaccount\.com$"
)
_CUSTOM_JOB_RESOURCE_RE = re.compile(
    r"^projects/(gen-lang-client-0673870453|249916677093)/locations/([a-z0-9-]+)/customJobs/([A-Za-z0-9_-]+)$"
)
_IMAGE_DIGEST_RE = re.compile(r"@sha256:([0-9a-f]{64})$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

_TERMINAL_STATES = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
        "JOB_STATE_PAUSED",
        "CREATE_NOT_FOUND",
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


def validate_worker_service_account(sa: str) -> str:
    """Validate optional GCP serviceAccount (empty string means project default agent)."""
    cleaned = str(sa or "").strip()
    if not cleaned:
        return ""
    _assert_no_forbidden_tokens(cleaned)
    if not _WORKER_SA_RE.match(cleaned.lower()):
        raise ValueError(
            f"Invalid worker serviceAccount {cleaned!r}: must be empty (project default) "
            "or a valid '*.gserviceaccount.com' email."
        )
    return cleaned


def _is_local_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def validate_spot_rate(spot_usd_per_hour: float, *, allow_lower_spot_rate: bool = False) -> float:
    rate = _validate_positive_float("spot_usd_per_hour", spot_usd_per_hour)
    if rate < MIN_CONSERVATIVE_SPOT_USD_PER_HOUR and not allow_lower_spot_rate:
        raise ValueError(
            f"Conservative Spot A100 rate floor is ${MIN_CONSERVATIVE_SPOT_USD_PER_HOUR:.2f}/hr all-in "
            f"(got ${rate:.2f}/hr). Pass --allow-lower-spot-rate to override explicitly."
        )
    return rate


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
# Timestamp & API Spend Helpers (startTime / endTime from Vertex API)
# ---------------------------------------------------------------------------


def _parse_iso_utc(raw: Any) -> float | None:
    s = str(raw or "").strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def compute_job_actual_cost_usd(
    info: dict[str, Any],
    *,
    reserved_usd: float,
    spot_usd_per_hour: float,
    was_observed_running: bool = False,
) -> float:
    """Compute actual billed spend from Vertex API ``startTime``/``endTime``; retain reservation if uncertain."""
    start_ts = _parse_iso_utc(info.get("startTime"))
    end_ts = _parse_iso_utc(info.get("endTime"))
    state = str(info.get("state") or "")
    if start_ts is not None and end_ts is not None and end_ts >= start_ts:
        return round(((end_ts - start_ts) / 3600.0) * float(spot_usd_per_hour), 6)
    if state in ("JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED", "CREATE_NOT_FOUND") and not was_observed_running and start_ts is None:
        return 0.0
    # Billing timestamps unavailable/ambiguous on an executed/terminal job -> retain conservative worst-case reserve!
    return float(reserved_usd)


# ---------------------------------------------------------------------------
# Append-Only Submission Registry (local .jsonl + Capri GCS bucket copy)
# ---------------------------------------------------------------------------


def _default_read_gcs_with_gen(uri: str) -> tuple[str, str | None]:
    gen = str(get_gcs_object_generation(uri, timeout=DEFAULT_GCLOUD_TIMEOUT_SEC))
    if gen == "0":
        return "0", None
    raw = _gcloud_cat(f"{uri}#{gen}", timeout=DEFAULT_GCLOUD_TIMEOUT_SEC)
    return gen, raw


def _write_heartbeat_json(uri: str, payload: dict[str, Any]) -> None:
    validate_capri_gcs_uri(uri)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(payload, tf, indent=2)
        tmp_path = tf.name
    try:
        _gcloud_cp(tmp_path, uri, timeout=DEFAULT_GCLOUD_TIMEOUT_SEC)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


class SubmissionRegistry:
    """Append-only event log of Capri Vertex AI CustomJob intents, creations, and terminal states."""

    def __init__(
        self,
        *,
        local_path: Path,
        gcs_uri: str = "",
        get_gcs_gen_fn: Callable[[str], str] | None = None,
        read_gcs_text_fn: Callable[[str], str | None] | None = None,
        read_gcs_with_gen_fn: Callable[[str], tuple[str, str | None]] | None = None,
        upload_gcs_cas_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.local_path = Path(local_path)
        self.gcs_uri = gcs_uri.strip()
        if self.gcs_uri:
            validate_capri_gcs_uri(self.gcs_uri)
        self._get_gcs_gen = get_gcs_gen_fn or (lambda u: get_gcs_object_generation(u, timeout=DEFAULT_GCLOUD_TIMEOUT_SEC))
        self._read_gcs_text = read_gcs_text_fn or (lambda u: _gcloud_cat(u, timeout=DEFAULT_GCLOUD_TIMEOUT_SEC))
        if read_gcs_with_gen_fn is not None:
            self._read_gcs_with_gen = read_gcs_with_gen_fn
        elif get_gcs_gen_fn is not None or read_gcs_text_fn is not None:
            self._read_gcs_with_gen = lambda u: (
                str(self._get_gcs_gen(u)),
                self._read_gcs_text(u),
            )
        else:
            self._read_gcs_with_gen = _default_read_gcs_with_gen
        self._upload_gcs_cas = upload_gcs_cas_fn or _gcloud_cp
        self.events: list[dict[str, Any]] = []
        self.intents: dict[str, dict[str, Any]] = {}
        self.entries: dict[str, dict[str, Any]] = {}
        self.terminal_rounds: dict[str, dict[str, Any]] = {}
        self.terminal_rounds_by_instance: dict[tuple[str, str], dict[str, Any]] = {}
        self._pending_states_by_rn: dict[str, list[dict[str, Any]]] = {}
        self.load()

    def _apply_event(self, ev: dict[str, Any]) -> None:
        ev_type = str(ev.get("event_type") or "")
        req_id = str(ev.get("request_id") or "")
        rn = str(ev.get("resource_name") or "")
        if ev_type == "INTENT" and req_id:
            prev_it = self.intents.get(req_id) or {}
            self.intents[req_id] = {
                "request_id": req_id,
                "project": ev["project"],
                "region": ev["region"],
                "display_name": ev["display_name"],
                "labels": dict(ev.get("labels") or {}),
                "mode": ev.get("mode", ""),
                "round_id": ev.get("round_id", ""),
                "recipe_id": ev.get("recipe_id", ""),
                "trial_key": ev.get("trial_key", ""),
                "attempt_num": int(ev.get("attempt_num") or 1),
                "service_account": ev.get("service_account", ""),
                "reserved_usd": float(ev.get("reserved_usd") or 0.0),
                "max_runtime_sec": int(ev.get("max_runtime_sec") or 0),
                "spot_usd_per_hour": float(ev.get("spot_usd_per_hour") or DEFAULT_SPOT_A100_USD_PER_HOUR),
                "launcher_pid": int(ev.get("launcher_pid") or 0),
                "launcher_host": str(ev.get("launcher_host") or ""),
                "launcher_instance_id": str(ev.get("launcher_instance_id") or ""),
                "heartbeat_gcs_uri": str(ev.get("heartbeat_gcs_uri") or ""),
                "heartbeat_ttl_sec": float(ev.get("heartbeat_ttl_sec") or DEFAULT_HEARTBEAT_TTL_SEC),
                "resolved_resource_name": prev_it.get("resolved_resource_name"),
                "terminal": bool(prev_it.get("terminal", False)),
                "created_utc": ev.get("timestamp_utc", ""),
            }
        elif ev_type == "CREATED" and rn:
            if req_id and req_id in self.intents:
                self.intents[req_id]["resolved_resource_name"] = rn
                self.intents[req_id]["terminal"] = True
            prev_ent = self.entries.get(rn) or {}
            self.entries[rn] = {
                "resource_name": rn,
                "request_id": req_id,
                "project": ev["project"],
                "region": ev["region"],
                "display_name": ev["display_name"],
                "labels": dict(ev.get("labels") or {}),
                "mode": ev.get("mode", ""),
                "round_id": ev.get("round_id", ""),
                "recipe_id": ev.get("recipe_id", ""),
                "trial_key": ev.get("trial_key", ""),
                "attempt_num": int(ev.get("attempt_num") or 1),
                "service_account": ev.get("service_account", ""),
                "reserved_usd": float(ev.get("reserved_usd") or 0.0),
                "max_runtime_sec": int(ev.get("max_runtime_sec") or 0),
                "spot_usd_per_hour": float(ev.get("spot_usd_per_hour") or DEFAULT_SPOT_A100_USD_PER_HOUR),
                "launcher_pid": int(ev.get("launcher_pid") or 0),
                "launcher_host": str(ev.get("launcher_host") or ""),
                "launcher_instance_id": str(ev.get("launcher_instance_id") or ""),
                "heartbeat_gcs_uri": str(ev.get("heartbeat_gcs_uri") or ""),
                "heartbeat_ttl_sec": float(ev.get("heartbeat_ttl_sec") or DEFAULT_HEARTBEAT_TTL_SEC),
                "state": prev_ent.get("state", "JOB_STATE_QUEUED"),
                "terminal": bool(prev_ent.get("terminal", False)),
                "billed_usd": prev_ent.get("billed_usd"),
                "created_utc": ev.get("timestamp_utc", ""),
            }
            if prev_ent.get("start_time"):
                self.entries[rn]["start_time"] = prev_ent["start_time"]
            if prev_ent.get("end_time"):
                self.entries[rn]["end_time"] = prev_ent["end_time"]
            for pending_st in self._pending_states_by_rn.pop(rn, ()):
                self._apply_event(pending_st)
        elif ev_type == "CREATE_NOT_FOUND" and req_id and req_id in self.intents:
            self.intents[req_id]["terminal"] = True
            self.intents[req_id]["resolved_resource_name"] = "NOT_FOUND"
        elif ev_type == "STATE" and rn:
            if rn not in self.entries:
                self._pending_states_by_rn.setdefault(rn, []).append(ev)
                return
            ent = self.entries[rn]
            st = str(ev.get("state") or ent["state"])
            if ent.get("terminal") or ent.get("state") in _TERMINAL_STATES:
                # Terminal job states are irreversible across stale or replayed non-terminal events.
                if st not in _TERMINAL_STATES:
                    return
                if ent.get("billed_usd") is None and ev.get("billed_usd") is not None:
                    ent["billed_usd"] = float(ev["billed_usd"])
                if not ent.get("start_time") and ev.get("start_time"):
                    ent["start_time"] = ev["start_time"]
                if not ent.get("end_time") and ev.get("end_time"):
                    ent["end_time"] = ev["end_time"]
                return
            ent["state"] = st
            ent["terminal"] = st in _TERMINAL_STATES
            if ev.get("billed_usd") is not None:
                ent["billed_usd"] = float(ev["billed_usd"])
            if ev.get("start_time"):
                ent["start_time"] = ev["start_time"]
            if ev.get("end_time"):
                ent["end_time"] = ev["end_time"]
        elif ev_type == "ROUND_TERMINAL":
            rid = str(ev.get("round_id") or "")
            if rid:
                inst_id = str(ev.get("launcher_instance_id") or "").strip()
                rec = {
                    "round_id": rid,
                    "status": str(ev.get("status") or "DONE"),
                    "mode": str(ev.get("mode") or ""),
                    "launcher_pid": int(ev.get("launcher_pid") or 0),
                    "launcher_host": str(ev.get("launcher_host") or ""),
                    "launcher_instance_id": inst_id,
                    "launcher_exited": bool(ev.get("launcher_exited", True)),
                    "timestamp_utc": ev.get("timestamp_utc", ""),
                }
                self.terminal_rounds[rid] = rec
                if inst_id:
                    self.terminal_rounds_by_instance[(rid, inst_id)] = rec

    def _replay_events_list(self, ordered_events: Sequence[dict[str, Any]]) -> None:
        self.events = []
        self.intents.clear()
        self.entries.clear()
        self.terminal_rounds.clear()
        self.terminal_rounds_by_instance.clear()
        self._pending_states_by_rn.clear()
        seen: set[str] = set()
        for ev in ordered_events:
            if not isinstance(ev, dict):
                continue
            eid = str(ev.get("event_id") or "")
            if eid:
                if eid in seen:
                    continue
                seen.add(eid)
            self.events.append(ev)
            self._apply_event(ev)

    def load(self) -> None:
        parsed: list[dict[str, Any]] = []
        if self.local_path.is_file():
            for raw in self.local_path.read_text(encoding="utf-8").splitlines():
                s = raw.strip()
                if not s:
                    continue
                ev = json.loads(s)
                if isinstance(ev, dict):
                    parsed.append(ev)
        self._replay_events_list(parsed)

    def _merge_remote_events_text(self, raw: str) -> bool:
        if not raw or not raw.strip():
            return False
        remote_events: list[dict[str, Any]] = []
        remote_ids: set[str] = set()
        for line in raw.splitlines():
            s = line.strip()
            if not s:
                continue
            ev = json.loads(s)
            if isinstance(ev, dict):
                remote_events.append(ev)
                eid = str(ev.get("event_id") or "")
                if eid:
                    remote_ids.add(eid)
        if not remote_events:
            return False
        local_unseen = [
            e for e in self.events
            if str(e.get("event_id") or "") not in remote_ids
        ]
        merged = remote_events + local_unseen
        changed = [e.get("event_id") for e in merged] != [e.get("event_id") for e in self.events]
        if not changed:
            return False
        self._replay_events_list(merged)
        return True

    def sync_from_gcs(self, *, read_text_fn: Callable[[str], str | None] | None = None) -> None:
        if not self.gcs_uri:
            return
        if read_text_fn is not None:
            raw = read_text_fn(self.gcs_uri)
        else:
            _gen, raw = self._read_gcs_with_gen(self.gcs_uri)
        if not raw or not raw.strip():
            return
        if self._merge_remote_events_text(raw):
            self._write_all_events_local()

    def _write_all_events_local(self) -> None:
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = self.local_path.with_suffix(".tmp")
        tmp_p.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.events), encoding="utf-8")
        os.replace(tmp_p, self.local_path)

    def _push_cas_to_gcs(self) -> None:
        if not self.gcs_uri:
            return
        last_exc: Exception | None = None
        for attempt in range(MAX_REGISTRY_CAS_RETRIES):
            try:
                gen_raw, raw = self._read_gcs_with_gen(self.gcs_uri)
                gen = str(gen_raw)
                if gen != "0" and raw:
                    if self._merge_remote_events_text(raw):
                        self._write_all_events_local()
                with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
                    tf.write("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.events))
                    tmp_path = tf.name
                try:
                    self._upload_gcs_cas(
                        tmp_path,
                        self.gcs_uri,
                        if_generation_match=gen,
                        timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
                    )
                    return
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            except Exception as exc:
                last_exc = exc
                if _is_gcs_precondition_failed(str(exc)):
                    time.sleep(min(0.25, 0.03 * (attempt + 1)))
                    continue
                raise
        raise GCSRPCError(f"Exceeded {MAX_REGISTRY_CAS_RETRIES} CAS retries updating {self.gcs_uri}: {last_exc}")

    def _append_event(
        self,
        ev: dict[str, Any],
        *,
        mirror_gcs: bool = True,
        require_gcs_sync: bool = False,
    ) -> None:
        ev_full = {
            "schema_version": 2,
            "event_id": uuid.uuid4().hex,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **ev,
        }
        self.events.append(ev_full)
        self._apply_event(ev_full)
        self._write_all_events_local()
        if mirror_gcs and self.gcs_uri:
            try:
                self._push_cas_to_gcs()
            except Exception as exc:
                if require_gcs_sync:
                    raise
                print(f"[WARN] Failed CAS mirroring append-only registry to {self.gcs_uri}: {exc}", file=sys.stderr)

    def record_intent(
        self,
        *,
        request_id: str,
        project: str,
        region: str,
        display_name: str,
        labels: dict[str, str],
        mode: str,
        service_account: str = "",
        reserved_usd: float,
        max_runtime_sec: int,
        spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
        round_id: str = "",
        recipe_id: str = "",
        trial_key: str = "",
        attempt_num: int = 1,
        launcher_pid: int | None = None,
        launcher_host: str | None = None,
        launcher_instance_id: str = "",
        heartbeat_gcs_uri: str = "",
        heartbeat_ttl_sec: float = DEFAULT_HEARTBEAT_TTL_SEC,
    ) -> None:
        assert_approved_project(project)
        sa = validate_worker_service_account(service_account)
        assert_capri_job_isolation(
            VertexJobHandle(resource_name="", display_name=display_name, region=region, labels=dict(labels))
        )
        self._append_event(
            {
                "event_type": "INTENT",
                "request_id": request_id,
                "project": project,
                "region": region,
                "display_name": display_name,
                "labels": dict(labels),
                "mode": mode,
                "round_id": round_id,
                "recipe_id": recipe_id,
                "trial_key": trial_key,
                "attempt_num": int(attempt_num),
                "service_account": sa,
                "reserved_usd": round(float(reserved_usd), 6),
                "max_runtime_sec": int(max_runtime_sec),
                "spot_usd_per_hour": float(spot_usd_per_hour),
                "launcher_pid": os.getpid() if launcher_pid is None else int(launcher_pid),
                "launcher_host": socket.gethostname() if launcher_host is None else str(launcher_host),
                "launcher_instance_id": str(launcher_instance_id or ""),
                "heartbeat_gcs_uri": str(heartbeat_gcs_uri or ""),
                "heartbeat_ttl_sec": float(heartbeat_ttl_sec),
            },
            require_gcs_sync=bool(self.gcs_uri),
        )

    def record_submission(
        self,
        *,
        resource_name: str,
        project: str,
        region: str,
        display_name: str,
        labels: dict[str, str],
        mode: str,
        service_account: str = "",
        request_id: str = "",
        round_id: str = "",
        recipe_id: str = "",
        trial_key: str = "",
        attempt_num: int = 1,
        reserved_usd: float = 0.0,
        max_runtime_sec: int = 0,
        spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
        launcher_pid: int | None = None,
        launcher_host: str | None = None,
        launcher_instance_id: str = "",
        heartbeat_gcs_uri: str = "",
        heartbeat_ttl_sec: float = DEFAULT_HEARTBEAT_TTL_SEC,
    ) -> None:
        assert_approved_project(project)
        sa = validate_worker_service_account(service_account)
        handle = VertexJobHandle(
            resource_name=resource_name,
            display_name=display_name,
            region=region,
            labels=dict(labels),
        )
        assert_capri_job_isolation(handle)
        self._append_event(
            {
                "event_type": "CREATED",
                "request_id": request_id or str(labels.get("capri_request_id") or ""),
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
                "service_account": sa,
                "reserved_usd": round(float(reserved_usd), 6),
                "max_runtime_sec": int(max_runtime_sec),
                "spot_usd_per_hour": float(spot_usd_per_hour),
                "launcher_pid": os.getpid() if launcher_pid is None else int(launcher_pid),
                "launcher_host": socket.gethostname() if launcher_host is None else str(launcher_host),
                "launcher_instance_id": str(launcher_instance_id or ""),
                "heartbeat_gcs_uri": str(heartbeat_gcs_uri or ""),
                "heartbeat_ttl_sec": float(heartbeat_ttl_sec),
            },
            require_gcs_sync=bool(self.gcs_uri),
        )

    def record_round_terminal(
        self,
        *,
        round_id: str,
        status: str,
        mode: str = "",
        launcher_exited: bool = True,
        launcher_pid: int | None = None,
        launcher_host: str | None = None,
        launcher_instance_id: str = "",
    ) -> None:
        if not round_id:
            return
        self._append_event(
            {
                "event_type": "ROUND_TERMINAL",
                "round_id": str(round_id),
                "status": str(status),
                "mode": str(mode),
                "launcher_exited": bool(launcher_exited),
                "launcher_pid": os.getpid() if launcher_pid is None else int(launcher_pid),
                "launcher_host": socket.gethostname() if launcher_host is None else str(launcher_host),
                "launcher_instance_id": str(launcher_instance_id or ""),
            },
            require_gcs_sync=bool(self.gcs_uri),
        )

    def mark_intent_not_found(self, request_id: str) -> None:
        self._append_event({"event_type": "CREATE_NOT_FOUND", "request_id": request_id})

    def update_state(
        self,
        resource_name: str,
        state: str,
        *,
        billed_usd: float | None = None,
        start_time: str = "",
        end_time: str = "",
    ) -> None:
        ent = self.entries.get(resource_name)
        if ent is None:
            return
        st = str(state)
        if (ent.get("terminal") or ent.get("state") in _TERMINAL_STATES) and st not in _TERMINAL_STATES:
            return
        self._append_event(
            {
                "event_type": "STATE",
                "resource_name": resource_name,
                "state": st,
                "billed_usd": round(float(billed_usd), 6) if billed_usd is not None else None,
                "start_time": start_time,
                "end_time": end_time,
            }
        )

    def require_owned_job(self, resource_name: str, *, project: str, region: str) -> dict[str, Any]:
        assert_approved_project(project)
        ent = self.entries.get(resource_name)
        if ent is None:
            raise ValueError(
                f"Refusing Vertex RPC on job {resource_name!r}: not present in Capri append-only SubmissionRegistry."
            )
        if ent.get("project") != APPROVED_GCP_PROJECT:
            raise ValueError(
                f"Refusing Vertex RPC on job {resource_name!r}: registry project mismatch ({ent.get('project')!r})."
            )
        if ent.get("region") != region:
            raise ValueError(
                f"Refusing Vertex RPC on job {resource_name!r}: registry region {ent.get('region')!r} != {region!r}."
            )
        validate_worker_service_account(str(ent.get("service_account") or ""))
        assert_capri_job_isolation(
            VertexJobHandle(
                resource_name=str(ent["resource_name"]),
                display_name=str(ent["display_name"]),
                region=str(ent["region"]),
                labels=dict(ent.get("labels") or {}),
            )
        )
        req_id = str(ent.get("request_id") or "")
        if req_id and req_id in self.intents:
            if str(self.intents[req_id].get("display_name") or "") != str(ent.get("display_name") or ""):
                raise ValueError(
                    f"Refusing Vertex RPC on job {resource_name!r}: displayName {ent.get('display_name')!r} "
                    f"mismatches registered INTENT {self.intents[req_id].get('display_name')!r}."
                )
        return ent

    def list_active_entries(self) -> list[dict[str, Any]]:
        return [dict(ent) for ent in self.entries.values() if not ent.get("terminal")]

    def list_pending_intents(self) -> list[dict[str, Any]]:
        return [dict(it) for it in self.intents.values() if not it.get("terminal")]

    def unresolved_intent_reserved_usd(self) -> float:
        return sum(float(it.get("reserved_usd") or 0.0) for it in self.intents.values() if not it.get("terminal"))

    def total_exposure_usd(self) -> float:
        total = self.unresolved_intent_reserved_usd()
        for ent in self.entries.values():
            if ent.get("terminal"):
                billed = ent.get("billed_usd")
                total += float(billed) if billed is not None else float(ent.get("reserved_usd") or 0.0)
            else:
                total += float(ent.get("reserved_usd") or 0.0)
        return total


# ---------------------------------------------------------------------------
# Image Digest & Verified A100 Smoke Gate Helpers
# ---------------------------------------------------------------------------


def resolve_image_digest(
    image_uri: str,
    *,
    resolve_digest_fn: Callable[[str], str] | None = None,
) -> tuple[str, str]:
    """Ensure training image resolves to an immutable ``@sha256:<64-hex>`` digest."""
    cleaned = str(image_uri or "").strip()
    m = _IMAGE_DIGEST_RE.search(cleaned)
    if m:
        digest_hex = m.group(1)
        return cleaned, f"sha256:{digest_hex}"
    if resolve_digest_fn is not None:
        raw_dig = str(resolve_digest_fn(cleaned) or "").strip()
    else:
        res = subprocess.run(
            ["gcloud", "artifacts", "docker", "images", "describe", cleaned, "--format=json"],
            capture_output=True,
            text=True,
            timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed resolving Artifact Registry digest for {cleaned!r}: {res.stderr.strip()}"
            )
        info = json.loads(res.stdout)
        raw_dig = str(((info.get("image_summary") or {}).get("digest")) or "").strip()
    if not raw_dig.startswith("sha256:") or not _SHA256_HEX_RE.match(raw_dig[7:]):
        raise ValueError(f"Invalid resolved image digest {raw_dig!r} for {cleaned!r}")
    base_no_tag = cleaned.split("@", 1)[0]
    if ":" in base_no_tag.rsplit("/", 1)[-1]:
        base_no_tag = base_no_tag.rsplit(":", 1)[0]
    return f"{base_no_tag}@{raw_dig}", raw_dig


def verify_smoke_passed_for_image(
    *,
    image_uri: str,
    gcs_root: str,
    read_json_fn: Callable[[str], dict[str, Any] | None] | None = None,
    resolve_digest_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Fail-closed gate requiring verified A100 NF4 + PagedAdamW8bit smoke record for exact image digest."""
    validate_capri_gcs_uri(gcs_root)
    pinned_uri, full_digest = resolve_image_digest(image_uri, resolve_digest_fn=resolve_digest_fn)
    digest_hex = full_digest[7:]
    smoke_uri = f"{gcs_root.rstrip('/')}/smoke/verified/{digest_hex}.json"
    reader = read_json_fn or gcloud_read_json_uri
    rec = reader(smoke_uri)
    if not isinstance(rec, dict):
        raise RuntimeError(
            f"Refusing training launch without verified A100 smoke test at {smoke_uri} "
            f"for image {pinned_uri!r}."
        )
    if (
        rec.get("status") != "OK"
        or rec.get("gpu_type") != "A100"
        or rec.get("quant") != "nf4"
        or rec.get("optimizer") != "paged_adamw_8bit"
        or rec.get("weights_updated") is not True
        or str(rec.get("image_digest") or "") != full_digest
    ):
        raise RuntimeError(
            f"Invalid/incomplete A100 smoke verification record at {smoke_uri}: {rec!r}"
        )
    losses = rec.get("losses")
    if not isinstance(losses, list) or len(losses) < 2 or any(
        not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(float(x))
        for x in losses
    ):
        raise RuntimeError(
            f"Smoke verification record requires >=2 finite training losses at {smoke_uri}: {rec!r}"
        )
    wd = rec.get("max_weight_delta")
    if not isinstance(wd, (int, float)) or isinstance(wd, bool) or not math.isfinite(float(wd)) or float(wd) <= 0.0:
        raise RuntimeError(
            f"Smoke verification record requires finite positive max_weight_delta at {smoke_uri}: {rec!r}"
        )
    return rec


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
    service_account: str = "",
    recipe_sha256: str = "",
    recipe_generation: str = "",
    attempt_num: int = 1,
    fixed_steps: int = LOCKED_AR_FIXED_STEPS,
    trial_deadline_sec: float = 3600.0,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    allow_lower_spot_rate: bool = False,
    data_gcs_root: str = "",
    private_gcs_prefix: str = "",
    baseline_recipe_id: str = "",
    baseline_replica_recipe_id: str = "",
    noise_replica_pairs: str = "",
    boot_disk_gb: int = DEFAULT_BOOT_DISK_GB,
) -> dict[str, Any]:
    assert_approved_project(project)
    sa = validate_worker_service_account(service_account)
    validate_vertex_round_id(round_id)
    validate_capri_gcs_uri(gcs_root)
    validate_capri_gcs_uri(recipe_gcs_uri)
    if data_gcs_root:
        validate_capri_gcs_uri(data_gcs_root)
    if private_gcs_prefix:
        validate_capri_gcs_uri(private_gcs_prefix)
    _validate_positive_float("trial_deadline_sec", trial_deadline_sec)
    if int(fixed_steps) not in (16, 100):
        raise ValueError(f"Unsupported Vertex AR fixed_steps={fixed_steps} (allowed: 16 or 100)")
    rate = validate_spot_rate(spot_usd_per_hour, allow_lower_spot_rate=allow_lower_spot_rate)

    request_id = f"req-{uuid.uuid4().hex[:16]}"
    display_name = sanitize_capri_display_name(f"capri-ar-{round_id}-{recipe_id}-a{attempt_num}")
    labels = {
        "project": "capri",
        "mode": "ar-trial",
        "round_id": sanitize_label_value(round_id),
        "recipe_id": sanitize_label_value(recipe_id),
        "gpu": "a100-spot",
        "capri_request_id": request_id,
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
        str(int(fixed_steps)),
        "--trial-deadline-sec",
        str(int(math.ceil(trial_deadline_sec))),
        "--expected-gpu-type",
        LOCKED_AR_GPU_TYPE,
        "--vertex-region",
        region,
        "--vertex-job-id",
        display_name,
    ]
    if recipe_sha256:
        container_args.extend(["--recipe-sha256", recipe_sha256])
    if recipe_generation:
        container_args.extend(["--recipe-generation", str(recipe_generation)])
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

    m_dig = _IMAGE_DIGEST_RE.search(str(image_uri or "").strip())
    dig_val = f"sha256:{m_dig.group(1)}" if m_dig else ""
    env_vars: list[dict[str, Any]] = [
        {"name": "CAPRI_GCS_ROOT", "value": gcs_root.rstrip("/")},
        {"name": "CAPRI_VERTEX_REGION", "value": region},
        {"name": "CAPRI_IMAGE_URI", "value": str(image_uri).strip()},
        {"name": "CAPRI_IMAGE_DIGEST", "value": dig_val},
    ]

    sched_timeout_sec = int(math.ceil(trial_deadline_sec)) + DEFAULT_AR_TRIAL_STARTUP_BUFFER_SEC
    max_cost = _worst_case_cost_usd(sched_timeout_sec, rate)
    job_spec_body: dict[str, Any] = {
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
    }
    if sa:
        job_spec_body["serviceAccount"] = sa
    return {
        "project": project,
        "region": region,
        "displayName": display_name,
        "request_id": request_id,
        "mode": "ar-trial",
        "round_id": round_id,
        "recipe_id": recipe_id,
        "recipe_gcs_uri": recipe_gcs_uri,
        "service_account": sa,
        "attempt_num": int(attempt_num),
        "trial_key": f"{round_id}:{recipe_id}:a{int(attempt_num)}",
        "labels": labels,
        "sched_timeout_sec": sched_timeout_sec,
        "estimated_max_cost_usd": round(max_cost, 4),
        "jobSpec": job_spec_body,
    }


def build_sft_job_spec(
    *,
    project: str,
    region: str,
    image_uri: str,
    gcs_root: str,
    config_path: str,
    service_account: str = "",
    attempt_num: int = 1,
    sft_deadline_sec: float = 21600.0,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    allow_lower_spot_rate: bool = False,
    data_gcs_root: str = "",
    boot_disk_gb: int = DEFAULT_BOOT_DISK_GB,
) -> dict[str, Any]:
    assert_approved_project(project)
    sa = validate_worker_service_account(service_account)
    validate_capri_gcs_uri(gcs_root)
    if data_gcs_root:
        validate_capri_gcs_uri(data_gcs_root)
    _validate_positive_float("sft_deadline_sec", sft_deadline_sec)
    rate = validate_spot_rate(spot_usd_per_hour, allow_lower_spot_rate=allow_lower_spot_rate)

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

    request_id = f"req-{uuid.uuid4().hex[:16]}"
    display_name = sanitize_capri_display_name(f"capri-sft-{run_name}-a{attempt_num}")
    labels = {
        "project": "capri",
        "mode": "sft",
        "run_name": sanitize_label_value(run_name),
        "gpu": "a100-spot",
        "capri_request_id": request_id,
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

    m_dig = _IMAGE_DIGEST_RE.search(str(image_uri or "").strip())
    dig_val = f"sha256:{m_dig.group(1)}" if m_dig else ""
    env_vars: list[dict[str, Any]] = [
        {"name": "CAPRI_GCS_ROOT", "value": gcs_root.rstrip("/")},
        {"name": "CAPRI_VERTEX_REGION", "value": region},
        {"name": "CAPRI_IMAGE_URI", "value": str(image_uri).strip()},
        {"name": "CAPRI_IMAGE_DIGEST", "value": dig_val},
    ]

    sched_timeout_sec = int(math.ceil(sft_deadline_sec))
    max_cost = _worst_case_cost_usd(sched_timeout_sec, rate)
    job_spec_body: dict[str, Any] = {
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
    }
    if sa:
        job_spec_body["serviceAccount"] = sa
    return {
        "project": project,
        "region": region,
        "displayName": display_name,
        "request_id": request_id,
        "mode": "sft",
        "round_id": f"sft:{run_name}",
        "run_name": run_name,
        "service_account": sa,
        "attempt_num": int(attempt_num),
        "labels": labels,
        "sched_timeout_sec": sched_timeout_sec,
        "estimated_max_cost_usd": round(max_cost, 4),
        "jobSpec": job_spec_body,
    }


def build_stage_b3_synth_job_spec(
    *,
    project: str,
    region: str,
    image_uri: str,
    gcs_root: str,
    shard_id: str,
    stage_b3_gcs: str = "",
    run_id: str = "",
    service_account: str = "",
    attempt_num: int = 1,
    teacher_model: str = "gemma4:26b",
    temperature: float = 0.7,
    reasoning_effort: str = "none",
    concurrency: int = 4,
    max_scenario_attempts: int = 3,
    pool_profile: str = "stage_b3",
    synth_seed: int = 0,
    shard_deadline_sec: float = 5400.0,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    allow_lower_spot_rate: bool = False,
    data_gcs_root: str = "",
    boot_disk_gb: int = 150,
) -> dict[str, Any]:
    """Build one Vertex AI Spot A100 CustomJob spec for a Stage B3 Ollama/gemma4:26b synthesis shard."""
    from capri_ft.stage_b3 import STAGE_B3_SHARDS

    assert_approved_project(project)
    sa = validate_worker_service_account(service_account)
    validate_capri_gcs_uri(gcs_root)
    b3_gcs = (stage_b3_gcs or f"{gcs_root.rstrip('/')}/data/stage_B3").rstrip("/")
    validate_capri_gcs_uri(b3_gcs)
    if data_gcs_root:
        validate_capri_gcs_uri(data_gcs_root)
    if shard_id not in STAGE_B3_SHARDS:
        raise ValueError(f"Unknown Stage B3 shard {shard_id!r}; expected one of {sorted(STAGE_B3_SHARDS)}")
    _validate_positive_float("shard_deadline_sec", shard_deadline_sec)
    rate = validate_spot_rate(spot_usd_per_hour, allow_lower_spot_rate=allow_lower_spot_rate)

    eff_run_id = str(run_id or "").strip() or f"b3_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    request_id = f"req-{uuid.uuid4().hex[:16]}"
    shard_slug = sanitize_label_value(shard_id)
    display_name = sanitize_capri_display_name(f"capri-b3-synth-{shard_slug}-a{int(attempt_num)}")
    labels = {
        "project": "capri",
        "mode": "stage-b3-synth",
        "capri_shard": shard_slug,
        "capri_run_id": sanitize_label_value(eff_run_id),
        "gpu": "a100-spot",
        "capri_attempt": str(int(attempt_num)),
        "capri_request_id": request_id,
    }

    container_args: list[str] = [
        "--mode",
        "synth",
        "--gcs-root",
        gcs_root.rstrip("/"),
        "--stage-b3-gcs",
        b3_gcs,
        "--synth-shard",
        shard_id,
        "--synth-run-id",
        eff_run_id,
        "--vertex-request-id",
        request_id,
        "--teacher-model",
        str(teacher_model),
        "--temperature",
        str(temperature),
        "--reasoning-effort",
        str(reasoning_effort),
        "--concurrency",
        str(int(concurrency)),
        "--max-scenario-attempts",
        str(int(max_scenario_attempts)),
        "--pool-profile",
        str(pool_profile),
        "--shard-deadline-sec",
        str(int(shard_deadline_sec)),
        "--vertex-region",
        region,
        "--vertex-job-id",
        display_name,
    ]
    if synth_seed:
        container_args.extend(["--synth-seed", str(int(synth_seed))])
    if data_gcs_root:
        container_args.extend(["--data-gcs-root", data_gcs_root.rstrip("/")])

    m_dig = _IMAGE_DIGEST_RE.search(str(image_uri or "").strip())
    dig_val = f"sha256:{m_dig.group(1)}" if m_dig else ""
    env_vars: list[dict[str, Any]] = [
        {"name": "CAPRI_GCS_ROOT", "value": gcs_root.rstrip("/")},
        {"name": "CAPRI_VERTEX_REGION", "value": region},
        {"name": "CAPRI_IMAGE_URI", "value": str(image_uri).strip()},
        {"name": "CAPRI_IMAGE_DIGEST", "value": dig_val},
        {"name": "CAPRI_SYNTH_RUN_ID", "value": eff_run_id},
        {"name": "CAPRI_VERTEX_REQUEST_ID", "value": request_id},
    ]

    sched_timeout_sec = int(math.ceil(float(shard_deadline_sec) + 300.0))
    max_cost = _worst_case_cost_usd(sched_timeout_sec, rate)
    job_spec_body: dict[str, Any] = {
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
                    "bootDiskSizeGb": max(150, int(boot_disk_gb)),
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
    }
    if sa:
        job_spec_body["serviceAccount"] = sa
    return {
        "project": project,
        "region": region,
        "displayName": display_name,
        "request_id": request_id,
        "mode": "stage-b3-synth",
        "round_id": eff_run_id,
        "run_id": eff_run_id,
        "shard_id": shard_id,
        "image_digest": dig_val,
        "service_account": sa,
        "attempt_num": int(attempt_num),
        "labels": labels,
        "sched_timeout_sec": sched_timeout_sec,
        "estimated_max_cost_usd": round(max_cost, 4),
        "jobSpec": job_spec_body,
    }


def build_stage_b3_synth_round_specs(
    *,
    project: str,
    regions: Sequence[str],
    image_uri: str,
    gcs_root: str,
    stage_b3_gcs: str = "",
    run_id: str = "",
    shards: Sequence[str] | None = None,
    service_account: str = "",
    teacher_model: str = "gemma4:26b",
    temperature: float = 0.7,
    reasoning_effort: str = "none",
    concurrency: int = 4,
    max_scenario_attempts: int = 3,
    pool_profile: str = "stage_b3",
    shard_deadline_sec: float = 5400.0,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    allow_lower_spot_rate: bool = False,
    data_gcs_root: str = "",
) -> list[dict[str, Any]]:
    """Build parallel Spot A100 CustomJob specs for all selected Stage B3 synthesis shards."""
    from capri_ft.stage_b3 import STAGE_B3_SHARDS

    region_list = _validate_regions(regions)
    shard_ids = list(shards) if shards else list(STAGE_B3_SHARDS.keys())
    eff_run_id = str(run_id or "").strip() or f"b3_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    return [
        build_stage_b3_synth_job_spec(
            project=project,
            region=region_list[idx % len(region_list)],
            image_uri=image_uri,
            gcs_root=gcs_root,
            shard_id=sid,
            stage_b3_gcs=stage_b3_gcs,
            run_id=eff_run_id,
            service_account=service_account,
            attempt_num=1,
            teacher_model=teacher_model,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            concurrency=concurrency,
            max_scenario_attempts=max_scenario_attempts,
            pool_profile=pool_profile,
            shard_deadline_sec=shard_deadline_sec,
            spot_usd_per_hour=spot_usd_per_hour,
            allow_lower_spot_rate=allow_lower_spot_rate,
            data_gcs_root=data_gcs_root,
        )
        for idx, sid in enumerate(shard_ids)
    ]


def _validate_completed_synth_shard_status(
    shard_status: dict[str, Any] | None,
    *,
    shard_id: str,
    run_id: str,
    expected_request_id: str,
    expected_image_digest: str,
    expected_teacher_digest: str,
) -> tuple[bool, str]:
    """Fail-closed validation preventing a terminal synth job from inheriting stale/unverified shard_status."""
    if not isinstance(shard_status, dict):
        return False, "missing_shard_status"
    if str(shard_status.get("status") or "") != "OK":
        return False, f"status={shard_status.get('status')!r}"
    if str(shard_status.get("shard_id") or "") != shard_id:
        return False, f"shard_id_mismatch={shard_status.get('shard_id')!r}"
    if str(shard_status.get("run_id") or "") != run_id:
        return False, f"stale_run_id={shard_status.get('run_id')!r}!=expected={run_id!r}"
    if expected_request_id and str(shard_status.get("request_id") or "") != expected_request_id:
        return False, f"stale_request_id={shard_status.get('request_id')!r}!=expected={expected_request_id!r}"
    if not str(shard_status.get("attempt_id") or "").strip():
        return False, "missing_attempt_id"
    if expected_image_digest and str(shard_status.get("image_digest") or "") != expected_image_digest:
        return False, f"image_digest_mismatch={shard_status.get('image_digest')!r}"
    if expected_teacher_digest and str(shard_status.get("teacher_digest") or "") != expected_teacher_digest:
        return False, f"teacher_digest_mismatch={shard_status.get('teacher_digest')!r}"
    reg_sha = str(shard_status.get("regated_sha256") or "").strip().lower()
    if len(reg_sha) != 64 or any(c not in "0123456789abcdef" for c in reg_sha):
        return False, f"invalid_regated_sha256={reg_sha!r}"
    kept = shard_status.get("regate_kept")
    if not isinstance(kept, int) or isinstance(kept, bool) or kept <= 0:
        return False, f"invalid_regate_kept={kept!r}"
    return True, "OK"


def run_stage_b3_synth_orchestrator(
    *,
    project: str,
    regions: Sequence[str],
    image_uri: str,
    gcs_root: str,
    stage_b3_gcs: str = "",
    shards: Sequence[str] | None = None,
    run_id: str = "",
    service_account: str = "",
    teacher_model: str = "gemma4:26b",
    temperature: float = 0.7,
    reasoning_effort: str = "none",
    concurrency: int = 4,
    max_scenario_attempts: int = 3,
    pool_profile: str = "stage_b3",
    shard_deadline_sec: float = 5400.0,
    round_deadline_sec: float = 14400.0,
    pending_timeout_sec: float = DEFAULT_PENDING_TIMEOUT_SEC,
    poll_interval_sec: float = 30.0,
    max_preemptions: int = 3,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    allow_lower_spot_rate: bool = False,
    data_gcs_root: str = "",
    registry: SubmissionRegistry | None = None,
    verify_smoke_fn: Callable[..., dict[str, Any]] | None = None,
    create_fn: Callable[[dict[str, Any]], VertexJobHandle] | None = None,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
    cancel_fn: Callable[[VertexJobHandle], None] | None = None,
    read_shard_status_fn: Callable[[str], dict[str, Any] | None] | None = None,
    write_summary_fn: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Orchestrate 4 parallel Stage B3 synth shards with multi-region Spot failover & attempt-bound completion."""
    from capri_ft.stage_b3 import STAGE_B3_SHARDS, STAGE_B3_TEACHER_DIGEST

    assert_approved_project(project)
    region_list = _validate_regions(regions)
    validate_capri_gcs_uri(gcs_root)
    b3_gcs = (stage_b3_gcs or f"{gcs_root.rstrip('/')}/data/stage_B3").rstrip("/")
    validate_capri_gcs_uri(b3_gcs)

    smoke_checker = verify_smoke_fn or verify_smoke_passed_for_image
    smoke_checker(image_uri=image_uri, gcs_root=gcs_root)

    m_dig = _IMAGE_DIGEST_RE.search(str(image_uri or "").strip())
    expected_image_digest = f"sha256:{m_dig.group(1)}" if m_dig else ""
    eff_run_id = str(run_id or "").strip() or f"b3_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    shard_ids = list(shards) if shards else list(STAGE_B3_SHARDS.keys())
    for sid in shard_ids:
        if sid not in STAGE_B3_SHARDS:
            raise ValueError(f"Unknown Stage B3 shard {sid!r}")

    reg = registry or SubmissionRegistry()
    creator = create_fn or (lambda spec: gcloud_create_custom_job(spec, registry=reg))
    describer = describe_fn or (lambda h: gcloud_describe_custom_job(h, project=project, registry=reg))
    canceller = cancel_fn or (
        lambda h: gcloud_cancel_custom_job(h, project=project, registry=reg, describe_fn=describer)
    )
    status_reader = read_shard_status_fn or (lambda sid: gcloud_read_json_uri(f"{b3_gcs}/shards/{sid}/shard_status.json"))
    summary_writer = write_summary_fn or gcloud_write_json_uri

    round_start = time.monotonic()
    shard_state: dict[str, dict[str, Any]] = {}
    attempts_history: list[dict[str, Any]] = []

    def _submit_shard(sid: str, *, attempt_num: int, region_idx: int) -> None:
        spec = build_stage_b3_synth_job_spec(
            project=project,
            region=region_list[region_idx % len(region_list)],
            image_uri=image_uri,
            gcs_root=gcs_root,
            shard_id=sid,
            stage_b3_gcs=b3_gcs,
            run_id=eff_run_id,
            service_account=service_account,
            attempt_num=attempt_num,
            teacher_model=teacher_model,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            concurrency=concurrency,
            max_scenario_attempts=max_scenario_attempts,
            pool_profile=pool_profile,
            shard_deadline_sec=shard_deadline_sec,
            spot_usd_per_hour=spot_usd_per_hour,
            allow_lower_spot_rate=allow_lower_spot_rate,
            data_gcs_root=data_gcs_root,
        )
        handle = creator(spec)
        now = time.monotonic()
        shard_state[sid] = {
            "status": "ACTIVE",
            "attempt_num": attempt_num,
            "region_idx": region_idx % len(region_list),
            "spec": spec,
            "handle": handle,
            "submitted_at": now,
            "running_seen": False,
            "cancelling": False,
        }
        attempts_history.append(
            {
                "shard_id": sid,
                "attempt_num": attempt_num,
                "region": spec["region"],
                "request_id": spec["request_id"],
                "resource_name": handle.resource_name,
            }
        )

    for idx, sid in enumerate(shard_ids):
        _submit_shard(sid, attempt_num=1, region_idx=idx % len(region_list))

    final_shards: dict[str, dict[str, Any]] = {}
    while True:
        active_sids = [sid for sid, st in shard_state.items() if st["status"] == "ACTIVE"]
        if not active_sids:
            break

        now = time.monotonic()
        if (now - round_start) > float(round_deadline_sec):
            _wait_all_cancelled_terminal(
                [shard_state[sid]["handle"] for sid in active_sids],
                project=project,
                registry=reg,
                describe_fn=describer,
                cancel_fn=canceller,
            )
            for sid in active_sids:
                shard_state[sid]["status"] = "FAILED"
                final_shards[sid] = {
                    "status": "TIMEOUT",
                    "shard_id": sid,
                    "run_id": eff_run_id,
                    "request_id": shard_state[sid]["spec"]["request_id"],
                    "attempts": shard_state[sid]["attempt_num"],
                }
            break

        for sid in active_sids:
            entry = shard_state[sid]
            handle = entry["handle"]
            spec = entry["spec"]
            desc = describer(handle)
            vstate = str(desc.get("state") or "")

            if vstate == "JOB_STATE_RUNNING":
                entry["running_seen"] = True
                continue

            if vstate in _PENDING_STATES or vstate == "JOB_STATE_CANCELLING":
                if entry["cancelling"]:
                    # Wait until old job is confirmed terminal before launching any replacement!
                    continue
                if vstate in _PENDING_STATES and (now - float(entry["submitted_at"])) >= float(pending_timeout_sec):
                    # Fail-loudly if cancel fails (never swallow TypeError/API errors or start duplicate jobs!)
                    canceller(handle)
                    entry["cancelling"] = True
                continue

            if vstate in _TERMINAL_STATES:
                sh_st = None if entry["cancelling"] else status_reader(sid)
                ok_st, reason_st = (
                    (False, "pending_timeout_cancelled")
                    if entry["cancelling"]
                    else _validate_completed_synth_shard_status(
                        sh_st,
                        shard_id=sid,
                        run_id=eff_run_id,
                        expected_request_id=spec["request_id"],
                        expected_image_digest=expected_image_digest,
                        expected_teacher_digest=STAGE_B3_TEACHER_DIGEST,
                    )
                )
                if vstate == "JOB_STATE_SUCCEEDED" and not entry["cancelling"] and ok_st and isinstance(sh_st, dict):
                    entry["status"] = "DONE"
                    final_shards[sid] = {
                        "status": "OK",
                        "vertex_state": vstate,
                        "shard_id": sid,
                        "run_id": eff_run_id,
                        "request_id": spec["request_id"],
                        "attempt_id": sh_st.get("attempt_id"),
                        "attempts": int(entry["attempt_num"]),
                        "region": spec["region"],
                        "teacher_digest": sh_st.get("teacher_digest"),
                        "regated_sha256": sh_st.get("regated_sha256"),
                        "regate_kept": sh_st.get("regate_kept"),
                        "shard_status": sh_st,
                    }
                else:
                    retries_used = int(entry["attempt_num"]) - 1
                    if retries_used < int(max_preemptions):
                        _submit_shard(
                            sid,
                            attempt_num=int(entry["attempt_num"]) + 1,
                            region_idx=int(entry["region_idx"]) + 1,
                        )
                    else:
                        entry["status"] = "FAILED"
                        final_shards[sid] = {
                            "status": "FAILED",
                            "vertex_state": vstate,
                            "reason": reason_st,
                            "shard_id": sid,
                            "run_id": eff_run_id,
                            "request_id": spec["request_id"],
                            "attempts": int(entry["attempt_num"]),
                            "shard_status": sh_st,
                        }

        if any(st["status"] == "ACTIVE" for st in shard_state.values()):
            time.sleep(max(0.005, float(poll_interval_sec)))

    all_ok = len(final_shards) == len(shard_ids) and all(
        final_shards[sid].get("status") == "OK" for sid in shard_ids
    )
    summary: dict[str, Any] = {
        "status": "DONE" if all_ok else "INCOMPLETE",
        "run_id": eff_run_id,
        "image_uri": image_uri,
        "image_digest": expected_image_digest,
        "teacher_model": teacher_model,
        "teacher_digest": STAGE_B3_TEACHER_DIGEST,
        "shards": final_shards,
        "attempts_history": attempts_history,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    summary_writer(f"{b3_gcs}/runs/{eff_run_id}/run_summary.json", summary)
    return summary


def build_smoke_job_spec(
    *,
    project: str,
    region: str,
    image_uri: str,
    gcs_root: str,
    service_account: str = "",
    smoke_deadline_sec: float = DEFAULT_SMOKE_DEADLINE_SEC,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    allow_lower_spot_rate: bool = False,
    boot_disk_gb: int = DEFAULT_BOOT_DISK_GB,
) -> dict[str, Any]:
    assert_approved_project(project)
    sa = validate_worker_service_account(service_account)
    validate_capri_gcs_uri(gcs_root)
    _validate_positive_float("smoke_deadline_sec", smoke_deadline_sec)
    if float(smoke_deadline_sec) > DEFAULT_SMOKE_DEADLINE_SEC:
        raise ValueError(
            f"A100 smoke deadline capped at {DEFAULT_SMOKE_DEADLINE_SEC:.0f}s (20 min), got {smoke_deadline_sec}"
        )
    rate = validate_spot_rate(spot_usd_per_hour, allow_lower_spot_rate=allow_lower_spot_rate)

    m_dig = _IMAGE_DIGEST_RE.search(str(image_uri or "").strip())
    dig_val = f"sha256:{m_dig.group(1)}" if m_dig else ""

    request_id = f"req-{uuid.uuid4().hex[:16]}"
    ts_tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    display_name = sanitize_capri_display_name(f"capri-smoke-a100-{ts_tag}")
    labels = {
        "project": "capri",
        "mode": "smoke",
        "gpu": "a100-spot",
        "capri_request_id": request_id,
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
        {"name": "CAPRI_IMAGE_URI", "value": str(image_uri).strip()},
        {"name": "CAPRI_IMAGE_DIGEST", "value": dig_val},
    ]
    sched_timeout_sec = int(math.ceil(smoke_deadline_sec))
    max_cost = _worst_case_cost_usd(sched_timeout_sec, rate)
    job_spec_body: dict[str, Any] = {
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
    }
    if sa:
        job_spec_body["serviceAccount"] = sa
    return {
        "project": project,
        "region": region,
        "displayName": display_name,
        "request_id": request_id,
        "mode": "smoke",
        "round_id": "smoke",
        "service_account": sa,
        "labels": labels,
        "sched_timeout_sec": sched_timeout_sec,
        "estimated_max_cost_usd": round(max_cost, 4),
        "jobSpec": job_spec_body,
    }


# ---------------------------------------------------------------------------
# GCloud Vertex AI RPC Wrappers (Pre-Intent + API-verified Describe/Cancel!)
# ---------------------------------------------------------------------------


def _verify_api_payload_is_capri(
    payload: dict[str, Any],
    *,
    expected_resource_name: str,
    region: str,
    expected_display_name: str = "",
    expected_request_id: str = "",
    expected_service_account: str = "",
) -> None:
    if not isinstance(payload, dict):
        raise ValueError("Invalid Vertex API response payload")
    name = str(payload.get("name") or "")
    if expected_resource_name and name != expected_resource_name:
        raise ValueError(f"Vertex API resource name mismatch: expected {expected_resource_name!r}, got {name!r}")
    dn = str(payload.get("displayName") or "")
    if expected_display_name and dn != expected_display_name:
        raise ValueError(
            f"Vertex API displayName {dn!r} mismatches Capri registry {expected_display_name!r}; refusing operation."
        )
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
    if expected_request_id:
        got_rid = str(labels.get("capri_request_id") or "")
        if got_rid != expected_request_id:
            raise ValueError(
                f"Vertex API labels.capri_request_id {got_rid!r} mismatches Capri registry {expected_request_id!r}"
            )
    api_sa = str((payload.get("jobSpec") or {}).get("serviceAccount") or "")
    if api_sa:
        validate_worker_service_account(api_sa)
        if expected_service_account and api_sa != expected_service_account:
            raise ValueError(
                f"Vertex API serviceAccount {api_sa!r} mismatches registry {expected_service_account!r}"
            )


def _validate_api_candidate_for_intent(
    candidate: dict[str, Any],
    *,
    region: str,
    expected_display_name: str,
    expected_request_id: str,
    expected_labels: dict[str, str] | None = None,
    expected_service_account: str = "",
) -> str:
    """Validate that a Vertex API create/list candidate matches every recorded INTENT attribute."""
    rn = _validate_resource_name(str(candidate.get("name") or ""), region=region)
    _verify_api_payload_is_capri(
        candidate,
        expected_resource_name=rn,
        region=region,
        expected_display_name=expected_display_name,
        expected_request_id=expected_request_id,
        expected_service_account=expected_service_account,
    )
    api_dn = str(candidate.get("displayName") or "")
    if not expected_display_name or api_dn != expected_display_name:
        raise ValueError(
            f"Vertex API displayName {api_dn!r} mismatches INTENT displayName {expected_display_name!r}"
        )
    raw_labels = candidate.get("labels")
    if not isinstance(raw_labels, dict):
        raise ValueError("Vertex API candidate missing labels dictionary")
    api_labels = {str(k): str(v) for k, v in raw_labels.items()}
    for k, exp_v in (expected_labels or {}).items():
        if api_labels.get(str(k)) != str(exp_v):
            raise ValueError(
                f"Vertex API label {k!r}={api_labels.get(str(k))!r} mismatches INTENT {str(exp_v)!r}"
            )
    if expected_service_account and isinstance(candidate.get("jobSpec"), dict):
        api_sa = str(candidate["jobSpec"].get("serviceAccount") or "")
        if api_sa != expected_service_account:
            raise ValueError(
                f"Vertex API serviceAccount {api_sa!r} mismatches INTENT {expected_service_account!r}"
            )
    return rn


def _require_server_filtered_capri_match(
    *,
    handle: VertexJobHandle,
    project: str,
    reg_ent: dict[str, Any],
    registry: SubmissionRegistry | None = None,
    list_by_request_id_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Query Vertex List API with server-side filter (labels.project=capri & capri_request_id) and require exact match."""
    req_id = str(reg_ent.get("request_id") or "").strip()
    if not req_id:
        raise ValueError(
            f"Refusing Vertex RPC on {handle.resource_name!r}: missing registered capri_request_id."
        )
    expected_dn = str(reg_ent["display_name"])
    if registry is not None and req_id in registry.intents:
        intent_dn = str(registry.intents[req_id].get("display_name") or "")
        if not intent_dn or intent_dn != expected_dn:
            raise ValueError(
                f"Refusing Vertex RPC on {handle.resource_name!r}: entry displayName {expected_dn!r} "
                f"mismatches INTENT displayName {intent_dn!r}."
            )
    lister = list_by_request_id_fn or _list_capri_jobs_by_request_id
    matches = lister(project=project, region=handle.region, request_id=req_id)
    for item in matches:
        if str(item.get("name") or "") != handle.resource_name:
            continue
        _verify_api_payload_is_capri(
            item,
            expected_resource_name=handle.resource_name,
            region=handle.region,
            expected_display_name=expected_dn,
            expected_request_id=req_id,
            expected_service_account=str(reg_ent.get("service_account") or ""),
        )
        return item
    raise ValueError(
        f"Refusing Vertex RPC on {handle.resource_name!r}: no server-filtered match for "
        f"labels.project=capri AND labels.capri_request_id={req_id!r} with matching INTENT displayName."
    )


def _get_gcp_access_token() -> str:
    try:
        import google.auth
        import google.auth.transport.requests

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        creds.refresh(google.auth.transport.requests.Request())
        if getattr(creds, "token", None):
            return str(creds.token)
    except Exception:
        pass
    res = subprocess.run(
        ["gcloud", "auth", "print-access-token"],
        capture_output=True,
        text=True,
        timeout=DEFAULT_GCLOUD_TIMEOUT_SEC,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"Failed obtaining keyless GCP access token: {res.stderr.strip()}")
    return res.stdout.strip()


def _list_capri_jobs_by_request_id(
    *,
    project: str,
    region: str,
    request_id: str,
) -> list[dict[str, Any]]:
    """Query Vertex AI List REST API directly with server-side ``filter`` on both Capri labels."""
    assert_approved_project(project)
    filt = f'labels.project="capri" AND labels.capri_request_id="{request_id}"'
    token = _get_gcp_access_token()
    verified: list[dict[str, Any]] = []
    page_token = ""
    while True:
        params = {"filter": filt, "pageSize": "50"}
        if page_token:
            params["pageToken"] = page_token
        qs = urllib.parse.urlencode(params)
        url = f"https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}/customJobs?{qs}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}, method="GET")
        with urllib.request.urlopen(req, timeout=DEFAULT_GCLOUD_TIMEOUT_SEC) as resp:
            payload = json.loads(resp.read().decode("utf-8") or "{}")
        if not isinstance(payload, dict):
            break
        for item in payload.get("customJobs") or []:
            if isinstance(item, dict) and str((item.get("labels") or {}).get("capri_request_id") or "") == request_id:
                _verify_api_payload_is_capri(
                    item,
                    expected_resource_name=str(item.get("name") or ""),
                    region=region,
                    expected_request_id=request_id,
                )
                verified.append(item)
        page_token = str(payload.get("nextPageToken") or "").strip()
        if not page_token:
            break
    return verified


def reconcile_pending_intents(
    *,
    registry: SubmissionRegistry,
    list_by_request_id_fn: Callable[..., list[dict[str, Any]]] | None = None,
    now_utc_fn: Callable[[], float] | None = None,
    intent_expiry_grace_sec: float = DEFAULT_INTENT_EXPIRY_GRACE_SEC,
) -> dict[str, int]:
    """Reconcile ambiguous ``INTENT`` records without adopting mismatched displayName; keep unresolved intents open."""
    lister = list_by_request_id_fn or _list_capri_jobs_by_request_id
    now_ts = (now_utc_fn or time.time)()
    reconciled_created = 0
    not_found = 0
    still_pending = 0
    for it in registry.list_pending_intents():
        req_id = str(it["request_id"])
        proj = str(it["project"])
        reg_name = str(it["region"])
        intent_dn = str(it["display_name"])
        try:
            matches = lister(project=proj, region=reg_name, request_id=req_id)
        except Exception:
            still_pending += 1
            continue

        matched_obj: dict[str, Any] | None = None
        expected_labels = {str(k): str(v) for k, v in (it.get("labels") or {}).items()}
        for obj in matches:
            try:
                _validate_api_candidate_for_intent(
                    obj,
                    region=reg_name,
                    expected_display_name=intent_dn,
                    expected_request_id=req_id,
                    expected_labels=expected_labels,
                    expected_service_account=str(it.get("service_account") or ""),
                )
                matched_obj = obj
                break
            except Exception:
                continue

        if matched_obj is not None:
            rn = _validate_resource_name(str(matched_obj["name"]), region=reg_name)
            registry.record_submission(
                resource_name=rn,
                project=proj,
                region=reg_name,
                display_name=intent_dn,
                labels={str(k): str(v) for k, v in matched_obj["labels"].items()},
                mode=str(it.get("mode") or ""),
                service_account=str(it.get("service_account") or ""),
                request_id=req_id,
                round_id=str(it.get("round_id") or ""),
                recipe_id=str(it.get("recipe_id") or ""),
                trial_key=str(it.get("trial_key") or ""),
                attempt_num=int(it.get("attempt_num") or 1),
                reserved_usd=float(it.get("reserved_usd") or 0.0),
                max_runtime_sec=int(it.get("max_runtime_sec") or 0),
                spot_usd_per_hour=float(it.get("spot_usd_per_hour") or DEFAULT_SPOT_A100_USD_PER_HOUR),
                launcher_instance_id=str(it.get("launcher_instance_id") or ""),
                heartbeat_gcs_uri=str(it.get("heartbeat_gcs_uri") or ""),
                heartbeat_ttl_sec=float(it.get("heartbeat_ttl_sec") or DEFAULT_HEARTBEAT_TTL_SEC),
            )
            reconciled_created += 1
        elif matches:
            # Matches returned, none matched intent displayName/attributes -> keep open / reject adoption!
            still_pending += 1
        else:
            created_ts = _parse_iso_utc(it.get("created_utc"))
            max_rt = max(0, int(it.get("max_runtime_sec") or 0))
            if created_ts is not None and now_ts >= (created_ts + float(max_rt) + float(intent_expiry_grace_sec)):
                registry.mark_intent_not_found(req_id)
                not_found += 1
            else:
                still_pending += 1
    return {
        "reconciled_created": reconciled_created,
        "not_found": not_found,
        "still_pending": still_pending,
    }


def gcloud_create_custom_job(spec: dict[str, Any], *, registry: SubmissionRegistry) -> VertexJobHandle:
    project = assert_approved_project(spec["project"])
    sa = validate_worker_service_account(str(spec["jobSpec"].get("serviceAccount") or ""))
    handle_pre = VertexJobHandle(
        resource_name="",
        display_name=spec["displayName"],
        region=spec["region"],
        labels=dict(spec["labels"]),
    )
    assert_capri_job_isolation(handle_pre)
    if spec["jobSpec"]["scheduling"].get("strategy") != "SPOT":
        raise ValueError("Refusing non-SPOT scheduling strategy (on-demand A100/H100/L4 quota is 0)")

    request_id = str(spec.get("request_id") or spec["labels"].get("capri_request_id") or "").strip()
    if not request_id:
        raise ValueError("Job spec missing capri_request_id")

    sched_timeout_sec = int(spec.get("sched_timeout_sec") or 0)
    hb_uri = str(spec.get("heartbeat_gcs_uri") or "")
    hb_ttl = float(spec.get("heartbeat_ttl_sec") or DEFAULT_HEARTBEAT_TTL_SEC)
    launcher_instance_id = str(spec.get("launcher_instance_id") or "")
    # 1. Persist INTENT BEFORE calling gcloud create!
    registry.record_intent(
        request_id=request_id,
        project=project,
        region=spec["region"],
        display_name=spec["displayName"],
        labels=dict(spec["labels"]),
        mode=str(spec.get("mode") or "ar-trial"),
        service_account=sa,
        reserved_usd=float(spec.get("estimated_max_cost_usd") or 0.0),
        max_runtime_sec=sched_timeout_sec,
        round_id=str(spec.get("round_id") or spec.get("run_name") or spec.get("mode") or ""),
        recipe_id=str(spec.get("recipe_id") or ""),
        trial_key=str(spec.get("trial_key") or ""),
        attempt_num=int(spec.get("attempt_num") or 1),
        launcher_instance_id=launcher_instance_id,
        heartbeat_gcs_uri=hb_uri,
        heartbeat_ttl_sec=hb_ttl,
    )

    labels_arg = ",".join(f"{k}={v}" for k, v in sorted(spec["labels"].items()))
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(spec["jobSpec"], tf, indent=2)
        spec_file = tf.name
    created: dict[str, Any] | None = None
    create_err: str | None = None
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
        if res.returncode == 0 and res.stdout.strip():
            created = json.loads(res.stdout)
        else:
            create_err = f"rc={res.returncode}: {res.stderr.strip()}"
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        create_err = str(exc)
    finally:
        try:
            os.unlink(spec_file)
        except OSError:
            pass

    if created is None:
        # Lost/ambiguous create response: reconcile by unique capri_request_id label;
        # validate candidate against INTENT before committing CREATED so mismatched candidates keep INTENT open!
        try:
            matches = _list_capri_jobs_by_request_id(project=project, region=spec["region"], request_id=request_id)
        except Exception:
            matches = []
        validated_match: dict[str, Any] | None = None
        for cand in matches:
            try:
                _validate_api_candidate_for_intent(
                    cand,
                    region=spec["region"],
                    expected_display_name=spec["displayName"],
                    expected_request_id=request_id,
                    expected_labels=dict(spec["labels"]),
                    expected_service_account=sa,
                )
                validated_match = cand
                break
            except Exception:
                continue
        if validated_match is not None:
            created = validated_match
        else:
            raise RuntimeError(f"gcloud ai custom-jobs create failed or ambiguous (INTENT retained open): {create_err}")

    res_name = _validate_api_candidate_for_intent(
        created,
        region=spec["region"],
        expected_display_name=spec["displayName"],
        expected_request_id=request_id,
        expected_labels=dict(spec["labels"]),
        expected_service_account=sa,
    )
    api_dn = str(created["displayName"])
    api_labels = {str(k): str(v) for k, v in created["labels"].items()}
    api_handle = VertexJobHandle(
        resource_name=res_name,
        display_name=api_dn,
        region=spec["region"],
        labels=api_labels,
    )

    # 2. Confirm CREATED linking request_id -> resource_name
    registry.record_submission(
        resource_name=res_name,
        project=project,
        region=spec["region"],
        display_name=api_handle.display_name,
        labels=api_handle.labels,
        mode=str(spec.get("mode") or "ar-trial"),
        service_account=sa,
        request_id=request_id,
        round_id=str(spec.get("round_id") or spec.get("run_name") or spec.get("mode") or ""),
        recipe_id=str(spec.get("recipe_id") or ""),
        trial_key=str(spec.get("trial_key") or ""),
        attempt_num=int(spec.get("attempt_num") or 1),
        reserved_usd=float(spec.get("estimated_max_cost_usd") or 0.0),
        max_runtime_sec=sched_timeout_sec,
        launcher_instance_id=launcher_instance_id,
        heartbeat_gcs_uri=hb_uri,
        heartbeat_ttl_sec=hb_ttl,
    )
    return api_handle


def gcloud_describe_custom_job(
    handle: VertexJobHandle,
    *,
    project: str,
    registry: SubmissionRegistry,
    list_by_request_id_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    assert_approved_project(project)
    assert_capri_job_isolation(handle)
    reg_ent = registry.require_owned_job(handle.resource_name, project=project, region=handle.region)
    _require_server_filtered_capri_match(
        handle=handle,
        project=project,
        reg_ent=reg_ent,
        registry=registry,
        list_by_request_id_fn=list_by_request_id_fn,
    )
    res = None
    for _attempt in range(3):
        try:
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
                timeout=DEFAULT_GCLOUD_TIMEOUT_SEC * (_attempt + 1),
            )
            break
        except subprocess.TimeoutExpired:
            # Live 2026-12-08: a single slow describe crashed the synth orchestrator; retry, then fail as RuntimeError.
            if _attempt == 2:
                raise RuntimeError(f"gcloud ai custom-jobs describe timed out 3x for {handle.resource_name}")
    if res.returncode != 0:
        raise RuntimeError(f"gcloud ai custom-jobs describe failed: {res.stderr.strip()}")
    payload = json.loads(res.stdout)
    _verify_api_payload_is_capri(
        payload,
        expected_resource_name=handle.resource_name,
        region=handle.region,
        expected_display_name=str(reg_ent["display_name"]),
        expected_request_id=str(reg_ent.get("request_id") or ""),
        expected_service_account=str(reg_ent.get("service_account") or ""),
    )
    state = str(payload.get("state") or "JOB_STATE_UNSPECIFIED")
    billed: float | None = None
    if state in _TERMINAL_STATES:
        billed = compute_job_actual_cost_usd(
            payload,
            reserved_usd=float(reg_ent.get("reserved_usd") or 0.0),
            spot_usd_per_hour=float(reg_ent.get("spot_usd_per_hour") or DEFAULT_SPOT_A100_USD_PER_HOUR),
        )
    registry.update_state(
        handle.resource_name,
        state,
        billed_usd=billed,
        start_time=str(payload.get("startTime") or ""),
        end_time=str(payload.get("endTime") or ""),
    )
    return payload


def gcloud_cancel_custom_job(
    handle: VertexJobHandle,
    *,
    project: str,
    registry: SubmissionRegistry,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
    list_by_request_id_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> None:
    """Strictly verified cancel: server-filtered label match + registry ownership + live API re-read."""
    assert_approved_project(project)
    assert_capri_job_isolation(handle)
    reg_ent = registry.require_owned_job(handle.resource_name, project=project, region=handle.region)
    _require_server_filtered_capri_match(
        handle=handle,
        project=project,
        reg_ent=reg_ent,
        registry=registry,
        list_by_request_id_fn=list_by_request_id_fn,
    )

    live = (
        describe_fn(handle)
        if describe_fn is not None
        else gcloud_describe_custom_job(
            handle,
            project=project,
            registry=registry,
            list_by_request_id_fn=list_by_request_id_fn,
        )
    )
    _verify_api_payload_is_capri(
        live,
        expected_resource_name=handle.resource_name,
        region=handle.region,
        expected_display_name=str(reg_ent["display_name"]),
        expected_request_id=str(reg_ent.get("request_id") or ""),
        expected_service_account=str(reg_ent.get("service_account") or ""),
    )
    if str(live.get("state") or "") in _TERMINAL_STATES:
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


def gcloud_write_json_uri(uri: str, payload: dict[str, Any]) -> None:
    """Write a JSON object to a Capri-bucket GCS URI (same allowlist + upload path as heartbeats)."""
    _write_heartbeat_json(uri, payload)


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
    fixed_steps: int = LOCKED_AR_FIXED_STEPS,
    colab_ledger_gcs: str = DEFAULT_COLAB_LEDGER_GCS,
    load_ledger_fn: Callable[[str, Path], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Validate disjoint ``vx_`` round ID, check Vertex+Colab ledgers, and lock round to A100 before launch."""
    validate_vertex_round_id(round_id)
    validate_capri_gcs_uri(gcs_root)
    loader = load_ledger_fn or load_existing_ledger
    vertex_ledger_uri = f"{gcs_root.rstrip('/')}/{VERTEX_LEDGER_REL}"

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
            "fixed_steps": int(fixed_steps),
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
                if existing.get("fixed_steps") is not None and int(existing["fixed_steps"]) != int(fixed_steps):
                    raise RuntimeError(
                        f"round_fixed_steps_mismatch: round {round_id!r} already locked to fixed_steps={existing['fixed_steps']}"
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
# Cleanup & Independent Watchdog (budget/timeout/reconcile enforcement)
# ---------------------------------------------------------------------------


def run_cleanup(
    *,
    project: str,
    registry: SubmissionRegistry,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
    cancel_fn: Callable[[VertexJobHandle], None] | None = None,
    list_by_request_id_fn: Callable[..., list[dict[str, Any]]] | None = None,
    now_utc_fn: Callable[[], float] | None = None,
    intent_expiry_grace_sec: float = DEFAULT_INTENT_EXPIRY_GRACE_SEC,
    poll_interval_sec: float = 5.0,
    wait_timeout_sec: float = 60.0,
) -> dict[str, Any]:
    assert_approved_project(project)
    registry.sync_from_gcs()
    reconcile_pending_intents(
        registry=registry,
        list_by_request_id_fn=list_by_request_id_fn,
        now_utc_fn=now_utc_fn,
        intent_expiry_grace_sec=intent_expiry_grace_sec,
    )

    _describe = describe_fn or (
        lambda h: gcloud_describe_custom_job(
            h, project=project, registry=registry, list_by_request_id_fn=list_by_request_id_fn
        )
    )
    _cancel = cancel_fn or (
        lambda h: gcloud_cancel_custom_job(
            h,
            project=project,
            registry=registry,
            describe_fn=_describe,
            list_by_request_id_fn=list_by_request_id_fn,
        )
    )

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
        _verify_api_payload_is_capri(
            live,
            expected_resource_name=rn,
            region=reg,
            expected_display_name=str(ent["display_name"]),
            expected_service_account=str(ent.get("service_account") or ""),
        )
        st = str(live.get("state") or "JOB_STATE_UNSPECIFIED")
        if st in _TERMINAL_STATES:
            billed = compute_job_actual_cost_usd(
                live,
                reserved_usd=float(ent.get("reserved_usd") or 0.0),
                spot_usd_per_hour=float(ent.get("spot_usd_per_hour") or DEFAULT_SPOT_A100_USD_PER_HOUR),
            )
            registry.update_state(rn, st, billed_usd=billed)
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
            ent = registry.entries[h.resource_name]
            billed = (
                compute_job_actual_cost_usd(
                    live,
                    reserved_usd=float(ent.get("reserved_usd") or 0.0),
                    spot_usd_per_hour=float(ent.get("spot_usd_per_hour") or DEFAULT_SPOT_A100_USD_PER_HOUR),
                )
                if st in _TERMINAL_STATES
                else None
            )
            registry.update_state(h.resource_name, st, billed_usd=billed)
            if st not in _TERMINAL_STATES:
                still_running.append(h)
        pending_handles = still_running

    reconcile_pending_intents(
        registry=registry,
        list_by_request_id_fn=list_by_request_id_fn,
        now_utc_fn=now_utc_fn,
        intent_expiry_grace_sec=intent_expiry_grace_sec,
    )
    still_non_terminal = [h.resource_name for h in pending_handles]
    unresolved_intents = [str(it["request_id"]) for it in registry.list_pending_intents()]
    remaining_active = [str(e["resource_name"]) for e in registry.list_active_entries()]
    clean_status = (
        "CLEAN"
        if (not still_non_terminal and not unresolved_intents and not remaining_active)
        else "PENDING_CLEANUP"
    )
    return {
        "status": clean_status,
        "cancelled_count": len(cancelled),
        "cancelled": cancelled,
        "already_terminal": already_terminal,
        "still_non_terminal": still_non_terminal,
        "unresolved_intents": unresolved_intents,
        "remaining_active": remaining_active,
    }


def run_watchdog(
    *,
    project: str,
    registry: SubmissionRegistry,
    budget_usd: float | None = None,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    allow_lower_spot_rate: bool = False,
    pending_timeout_sec: float = DEFAULT_PENDING_TIMEOUT_SEC,
    intent_expiry_grace_sec: float = DEFAULT_INTENT_EXPIRY_GRACE_SEC,
    heartbeat_ttl_sec: float = DEFAULT_HEARTBEAT_TTL_SEC,
    watchdog_interval_sec: float = DEFAULT_WATCHDOG_INTERVAL_SEC,
    max_runtime_sec_override: float = 0.0,
    max_iterations: int = 0,
    watch_round_id: str = "",
    once: bool = False,
    stop_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
    cancel_fn: Callable[[VertexJobHandle], None] | None = None,
    list_by_request_id_fn: Callable[..., list[dict[str, Any]]] | None = None,
    now_utc_fn: Callable[[], float] | None = None,
    is_launcher_alive_fn: Callable[[dict[str, Any]], bool] | None = None,
    read_heartbeat_fn: Callable[[str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Independent watchdog daemon polling Capri jobs and cancelling stuck PENDING, runtime-hung, and orphaned jobs.

    Remains running across idle intervals and transient RPC/GCS errors until explicit stop (``SIGINT``/``SIGTERM``,
    ``stop_event``, ``once``, ``max_iterations``) or confirmed terminal round completion.
    """
    assert_approved_project(project)
    rate = validate_spot_rate(spot_usd_per_hour, allow_lower_spot_rate=allow_lower_spot_rate)
    if budget_usd is not None:
        _validate_positive_float("budget_usd", budget_usd)
    _validate_positive_float("pending_timeout_sec", pending_timeout_sec)
    _validate_positive_float("watchdog_interval_sec", watchdog_interval_sec)

    _describe = describe_fn or (
        lambda h: gcloud_describe_custom_job(
            h, project=project, registry=registry, list_by_request_id_fn=list_by_request_id_fn
        )
    )
    _cancel = cancel_fn or (
        lambda h: gcloud_cancel_custom_job(
            h,
            project=project,
            registry=registry,
            describe_fn=_describe,
            list_by_request_id_fn=list_by_request_id_fn,
        )
    )
    _now_utc = now_utc_fn or time.time
    _sleep = sleep_fn or time.sleep
    _read_hb = read_heartbeat_fn or gcloud_read_json_uri

    cancelled_total: list[str] = []
    cancel_reasons: dict[str, str] = {}
    last_closed_spend = 0.0
    iterations = 0
    transient_errors = 0
    local_host = socket.gethostname()

    stop_flag = {"hit": False}
    prev_int = prev_term = None
    on_main_thread = threading.current_thread() is threading.main_thread()
    if on_main_thread:
        def _on_stop_sig(_sig: int, _frame: Any) -> None:
            stop_flag["hit"] = True
        prev_int = signal.signal(signal.SIGINT, _on_stop_sig)
        prev_term = signal.signal(signal.SIGTERM, _on_stop_sig)

    def _dead_launcher_reason(
        ent: dict[str, Any], term_rec: dict[str, Any] | None, now_ts: float
    ) -> str | None:
        if is_launcher_alive_fn is not None:
            return None if bool(is_launcher_alive_fn(ent)) else "orphaned_after_round_terminal"
        ent_inst = str(ent.get("launcher_instance_id") or "").strip()
        hb_uri = str(ent.get("heartbeat_gcs_uri") or "").strip()

        # Check live heartbeat first so a stale ROUND_TERMINAL from a prior launcher instance
        # NEVER cancels a healthy restarted launcher instance!
        hb: dict[str, Any] | None = None
        hb_is_live = False
        if hb_uri:
            hb_ttl = float(ent.get("heartbeat_ttl_sec") or heartbeat_ttl_sec)
            raw_hb = _read_hb(hb_uri)
            if isinstance(raw_hb, dict):
                hb = raw_hb
                hb_status = str(hb.get("status") or "").upper()
                hb_inst = str(hb.get("launcher_instance_id") or "").strip()
                hb_ts = _parse_iso_utc(hb.get("timestamp_utc"))
                if hb_status in ("EXITED", "DEAD", "TERMINAL"):
                    if not ent_inst or (hb_inst and hb_inst == ent_inst):
                        return "dead_launcher_heartbeat"
                elif hb_ts is not None and (now_ts - hb_ts) > hb_ttl:
                    return "dead_launcher_heartbeat"
                elif hb_status == "ALIVE" and (not ent_inst or not hb_inst or hb_inst == ent_inst):
                    hb_is_live = True
            else:
                created_ts = _parse_iso_utc(ent.get("created_utc"))
                if created_ts is not None and (now_ts - created_ts) > hb_ttl:
                    return "dead_launcher_heartbeat"

        # Scope ROUND_TERMINAL strictly to the owning launcher_instance_id when known.
        if term_rec is not None and term_rec.get("launcher_exited", True):
            term_inst = str(term_rec.get("launcher_instance_id") or "").strip()
            if ent_inst:
                if term_inst == ent_inst:
                    return "orphaned_after_round_terminal"
            else:
                # Legacy job without instance_id: ignore prior ROUND_TERMINAL if a fresh ALIVE heartbeat exists
                if not hb_is_live and not term_inst:
                    return "orphaned_after_round_terminal"

        if hb_uri:
            return None
        pid = int(ent.get("launcher_pid") or (term_rec.get("launcher_pid") if term_rec else 0) or 0)
        host = str(ent.get("launcher_host") or (term_rec.get("launcher_host") if term_rec else "") or "")
        created_ts = _parse_iso_utc(ent.get("created_utc"))
        if pid > 0 and host == local_host and created_ts is not None and (now_ts - created_ts) > heartbeat_ttl_sec:
            if not _is_local_pid_alive(pid):
                return "dead_launcher_pid"
        return None

    def _round_finished_cleanly() -> bool:
        if registry.list_active_entries() or registry.list_pending_intents():
            return False
        if watch_round_id:
            return watch_round_id in registry.terminal_rounds
        return False

    try:
        while True:
            if stop_flag["hit"] or (stop_event is not None and stop_event.is_set()):
                break
            iterations += 1
            try:
                registry.sync_from_gcs()
                reconcile_pending_intents(
                    registry=registry,
                    list_by_request_id_fn=list_by_request_id_fn,
                    now_utc_fn=_now_utc,
                    intent_expiry_grace_sec=intent_expiry_grace_sec,
                )

                now_ts = _now_utc()
                closed_spend = 0.0
                for ent in registry.entries.values():
                    if ent.get("terminal"):
                        billed = ent.get("billed_usd")
                        closed_spend += float(billed) if billed is not None else float(ent.get("reserved_usd") or 0.0)

                active_entries = registry.list_active_entries()
                to_cancel: list[tuple[VertexJobHandle, str]] = []

                for ent in active_entries:
                    rn = str(ent["resource_name"])
                    reg_name = str(ent["region"])
                    registry.require_owned_job(rn, project=project, region=reg_name)
                    h = VertexJobHandle(
                        resource_name=rn,
                        display_name=str(ent["display_name"]),
                        region=reg_name,
                        labels={str(k): str(v) for k, v in (ent.get("labels") or {}).items()},
                    )
                    live = _describe(h)
                    _verify_api_payload_is_capri(
                        live,
                        expected_resource_name=rn,
                        region=reg_name,
                        expected_display_name=str(ent["display_name"]),
                        expected_request_id=str(ent.get("request_id") or ""),
                        expected_service_account=str(ent.get("service_account") or ""),
                    )
                    st = str(live.get("state") or "JOB_STATE_UNSPECIFIED")
                    if st in _TERMINAL_STATES:
                        billed = compute_job_actual_cost_usd(
                            live,
                            reserved_usd=float(ent.get("reserved_usd") or 0.0),
                            spot_usd_per_hour=rate,
                        )
                        registry.update_state(
                            rn,
                            st,
                            billed_usd=billed,
                            start_time=str(live.get("startTime") or ""),
                            end_time=str(live.get("endTime") or ""),
                        )
                        closed_spend += billed
                        continue

                    cancel_reason: str | None = None
                    # 1. Stuck in PENDING > N min
                    if st in _PENDING_STATES:
                        pend_ts = _parse_iso_utc(live.get("createTime")) or _parse_iso_utc(ent.get("created_utc"))
                        pend_elapsed = max(0.0, now_ts - pend_ts) if pend_ts is not None else 0.0
                        if pend_elapsed >= pending_timeout_sec:
                            cancel_reason = "pending_timeout"

                    # 2. Exceeded server-side/registry max_runtime_sec
                    if cancel_reason is None:
                        start_ts = (
                            _parse_iso_utc(live.get("startTime"))
                            or _parse_iso_utc(live.get("createTime"))
                            or _parse_iso_utc(ent.get("created_utc"))
                        )
                        elapsed_sec = max(0.0, now_ts - start_ts) if start_ts is not None else 0.0
                        limit_sec = (
                            float(max_runtime_sec_override)
                            if max_runtime_sec_override > 0.0
                            else float(ent.get("max_runtime_sec") or 0)
                        )
                        if limit_sec > 0.0 and elapsed_sec >= limit_sec:
                            cancel_reason = "max_runtime_exceeded"

                    # 3. Orphaned / dead launcher (scoped to launcher_instance_id + live heartbeat check!)
                    if cancel_reason is None:
                        rid = str(ent.get("round_id") or "")
                        ent_inst = str(ent.get("launcher_instance_id") or "").strip()
                        if rid and ent_inst:
                            term_rec = registry.terminal_rounds_by_instance.get((rid, ent_inst))
                        else:
                            term_rec = registry.terminal_rounds.get(rid) if rid else None
                        cancel_reason = _dead_launcher_reason(ent, term_rec, now_ts)

                    if cancel_reason is not None:
                        to_cancel.append((h, cancel_reason))

                for h, reason in to_cancel:
                    _cancel(h)
                    if h.resource_name not in cancelled_total:
                        cancelled_total.append(h.resource_name)
                        cancel_reasons[h.resource_name] = reason

                last_closed_spend = closed_spend
            except Exception as exc:
                transient_errors += 1
                print(f"[WATCHDOG WARN] Transient watchdog error (continuing): {exc}", file=sys.stderr)

            if once or (max_iterations > 0 and iterations >= max_iterations):
                break
            if stop_flag["hit"] or (stop_event is not None and stop_event.is_set()):
                break
            if _round_finished_cleanly():
                break
            _sleep(watchdog_interval_sec)
    finally:
        if on_main_thread and prev_int is not None and prev_term is not None:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

    return {
        "status": "WATCHDOG_DONE",
        "iterations": iterations,
        "transient_errors": transient_errors,
        "cancelled_count": len(cancelled_total),
        "cancelled": cancelled_total,
        "cancel_reasons": cancel_reasons,
        "actual_closed_spend_usd": round(last_closed_spend, 4),
        "total_exposure_usd": round(registry.total_exposure_usd(), 4),
        "budget_usd": budget_usd,
        "budget_limit_enforced": False,
    }


# ---------------------------------------------------------------------------
# Parallel AR Round Orchestrator (pre-intent, API billing, terminal failover)
# ---------------------------------------------------------------------------


@dataclass
class _ActiveTrial:
    recipe_id: str
    recipe_gcs_uri: str
    recipe_sha256: str
    recipe_generation: str
    handle: VertexJobHandle
    region_idx: int
    attempt_num: int
    submitted_mono: float
    reserved_usd: float
    running_since_mono: float | None = None
    last_state: str = "JOB_STATE_QUEUED"
    cancelling: bool = False
    cancel_reason: str = ""


class _HeartbeatLoop:
    """Background daemon thread keeping launcher heartbeat fresh across blocking RPCs."""

    def __init__(self, write_fn: Callable[[str], None] | None, *, interval_sec: float) -> None:
        self._write_fn = write_fn
        self._interval_sec = max(0.01, float(interval_sec))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._write_fn is None:
            return
        self._write_fn("ALIVE")
        self._thread = threading.Thread(target=self._run, name="capri-heartbeat", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        assert self._write_fn is not None
        while not self._stop.wait(self._interval_sec):
            self._write_fn("ALIVE")

    def stop(self, final_status: str = "EXITED") -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._write_fn is not None:
            self._write_fn(final_status)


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
                if st in _TERMINAL_STATES:
                    ent = registry.entries.get(h.resource_name) or {}
                    billed = compute_job_actual_cost_usd(
                        info,
                        reserved_usd=float(ent.get("reserved_usd") or 0.0),
                        spot_usd_per_hour=float(ent.get("spot_usd_per_hour") or DEFAULT_SPOT_A100_USD_PER_HOUR),
                    )
                    registry.update_state(h.resource_name, st, billed_usd=billed)
                else:
                    registry.update_state(h.resource_name, st)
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


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_float(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _load_locked_eval_hashes() -> tuple[str, str]:
    mf_path = REPO_ROOT / LOCKED_AR_SPLITS_MANIFEST
    if not mf_path.is_file():
        return "", ""
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    val_sha = str(((mf.get("source") or {}).get("val.jsonl") or {}).get("sha256") or "")
    dev_key = "dev_subset_v2" if "dev_subset_v2" in mf else "dev_subset"
    dev_sha = str((mf.get(dev_key) or {}).get("sha256") or "")
    return val_sha, dev_sha


def _validate_completed_trial_status(
    gcs_st: Any,
    *,
    expected_round_id: str,
    expected_recipe_id: str,
    expected_recipe_sha256: str,
    expected_image_digest: str,
    expected_fixed_steps: int,
    expected_val_sha256: str,
    expected_dev_sha256: str,
    expected_score_formula: str = "v3",
) -> tuple[bool, str]:
    """Verify a trial's status payload is finite, fully evaluated, and bound to exact round/recipe/image/eval inputs."""
    if not isinstance(gcs_st, dict):
        return False, "missing_status_payload"
    st_val = str(gcs_st.get("status") or "")
    if st_val not in ("OK", "DISQUALIFIED"):
        return False, f"non_comparable_status:{st_val}"
    if str(gcs_st.get("recipe_id") or "") != expected_recipe_id:
        return False, f"recipe_id_mismatch:{gcs_st.get('recipe_id')!r}"
    if gcs_st.get("round_id") and str(gcs_st.get("round_id")) != expected_round_id:
        return False, f"round_id_mismatch:{gcs_st.get('round_id')!r}"
    if not (
        _is_finite_float(gcs_st.get("score"))
        and _is_finite_float(gcs_st.get("eval_loss"))
        and _is_finite_float(gcs_st.get("behavior_score"))
    ):
        return False, "missing_or_nonfinite_eval_metrics"
    raw_fixed_steps = gcs_st.get("fixed_steps")
    if not _is_exact_int(raw_fixed_steps) or raw_fixed_steps != int(expected_fixed_steps):
        return False, f"fixed_steps_mismatch:{raw_fixed_steps!r}!={expected_fixed_steps}"
    raw_steps = gcs_st.get("steps")
    if not _is_exact_int(raw_steps) or raw_steps != int(expected_fixed_steps):
        return False, f"steps_mismatch:{raw_steps!r}!={expected_fixed_steps}"
    if gcs_st.get("scheduler_horizon_matched") is not True:
        return False, "scheduler_horizon_not_matched"
    if str(gcs_st.get("score_formula_version") or "") != expected_score_formula:
        return False, f"score_formula_mismatch:{gcs_st.get('score_formula_version')!r}"
    recipe_file_sha = str(gcs_st.get("recipe_file_sha256") or "").strip()
    if not recipe_file_sha or (expected_recipe_sha256 and recipe_file_sha != expected_recipe_sha256):
        return False, "recipe_file_sha256_mismatch"
    if not expected_image_digest or str(gcs_st.get("image_digest") or "") != expected_image_digest:
        return False, "image_digest_mismatch"
    if not expected_val_sha256 or str(gcs_st.get("val_sha256") or "") != expected_val_sha256:
        return False, "val_sha256_mismatch"
    if not expected_dev_sha256 or str(gcs_st.get("dev_subset_sha256") or "") != expected_dev_sha256:
        return False, "dev_subset_sha256_mismatch"
    return True, "ok"


def run_ar_round_orchestrator(
    *,
    round_id: str,
    recipe_specs: Sequence[dict[str, str]],
    project: str,
    regions: Sequence[str],
    image_uri: str,
    gcs_root: str,
    service_account: str = "",
    budget_usd: float | None = None,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    allow_lower_spot_rate: bool = False,
    pending_timeout_sec: float = DEFAULT_PENDING_TIMEOUT_SEC,
    fixed_steps: int = LOCKED_AR_FIXED_STEPS,
    trial_deadline_sec: float = 3600.0,
    round_deadline_sec: float = 10800.0,
    poll_interval_sec: float = 30.0,
    max_preemptions: int = 3,
    max_parallel: int = 9,
    min_comparable_results: int = LOCKED_AR_MIN_COMPARABLE_RESULTS,
    data_gcs_root: str = "",
    private_gcs_prefix: str = "",
    baseline_recipe_id: str = "",
    baseline_replica_recipe_id: str = "",
    noise_replica_pairs: str = "",
    colab_ledger_gcs: str = DEFAULT_COLAB_LEDGER_GCS,
    registry: SubmissionRegistry | None = None,
    load_ledger_fn: Callable[[str, Path], list[dict[str, Any]]] | None = None,
    reserve_round_gpu_fn: Callable[..., Any] | None = None,
    verify_smoke_fn: Callable[..., dict[str, Any]] | None = None,
    create_fn: Callable[[dict[str, Any]], VertexJobHandle] | None = None,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
    cancel_fn: Callable[[VertexJobHandle], None] | None = None,
    read_status_fn: Callable[[str], dict[str, Any] | None] | None = None,
    write_heartbeat_fn: Callable[[str, dict[str, Any]], None] | None = None,
    heartbeat_ttl_sec: float = DEFAULT_HEARTBEAT_TTL_SEC,
) -> dict[str, Any]:
    assert_approved_project(project)
    sa = validate_worker_service_account(service_account)
    validate_vertex_round_id(round_id)
    validate_capri_gcs_uri(gcs_root)
    if data_gcs_root:
        validate_capri_gcs_uri(data_gcs_root)
    if private_gcs_prefix:
        validate_capri_gcs_uri(private_gcs_prefix)
    _validate_unique_recipe_specs(recipe_specs)

    if budget_usd is not None:
        _validate_positive_float("budget_usd", budget_usd)
    rate = validate_spot_rate(spot_usd_per_hour, allow_lower_spot_rate=allow_lower_spot_rate)
    _validate_positive_float("pending_timeout_sec", pending_timeout_sec)
    _validate_positive_float("trial_deadline_sec", trial_deadline_sec)
    _validate_positive_float("round_deadline_sec", round_deadline_sec)
    _validate_positive_float("poll_interval_sec", poll_interval_sec)
    region_list = _validate_regions(regions)
    cap_parallel = max(1, min(int(max_parallel), len(region_list) * MAX_SPOT_A100_PER_REGION))

    # Require verified A100 smoke pass for the exact image digest BEFORE launching any training!
    if verify_smoke_fn is not None:
        verify_smoke_fn(image_uri=image_uri, gcs_root=gcs_root)
    else:
        verify_smoke_passed_for_image(image_uri=image_uri, gcs_root=gcs_root)

    reg = registry or SubmissionRegistry(
        local_path=DEFAULT_REGISTRY_PATH,
        gcs_uri=f"{gcs_root.rstrip('/')}/vertex_registry/submissions.jsonl",
    )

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
            fixed_steps=fixed_steps,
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
            "recipe_sha256": str(r.get("recipe_sha256") or ""),
            "recipe_generation": str(r.get("recipe_generation") or ""),
            "next_region_idx": idx % len(region_list),
            "attempts": 0,
        }
        for idx, r in enumerate(recipe_specs)
    ]
    active: dict[str, _ActiveTrial] = {}
    completed: dict[str, dict[str, Any]] = {}
    incomplete: dict[str, dict[str, Any]] = {}
    failed: dict[str, dict[str, Any]] = {}
    planned_recipe_ids = [r["recipe_id"] for r in recipe_specs]
    m_img_dig = _IMAGE_DIGEST_RE.search(str(image_uri or "").strip())
    expected_image_digest = f"sha256:{m_img_dig.group(1)}" if m_img_dig else ""
    expected_val_sha, expected_dev_sha = _load_locked_eval_hashes()
    closed_actual_usd = 0.0
    t_round_start = time.monotonic()

    def _current_elapsed_usd(now_m: float) -> float:
        running_sec = 0.0
        for tr in active.values():
            start_ref = tr.running_since_mono if tr.running_since_mono is not None else tr.submitted_mono
            running_sec += max(0.0, now_m - start_ref)
        return closed_actual_usd + (running_sec / 3600.0) * rate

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
    launcher_instance_id = f"{round_id}_{socket.gethostname()}_{os.getpid()}_{uuid.uuid4().hex[:10]}"
    hb_uri = f"{gcs_root.rstrip('/')}/vertex_registry/heartbeats/{round_id}_{os.getpid()}_{uuid.uuid4().hex[:8]}.json"
    eff_hb_ttl = max(float(heartbeat_ttl_sec), float(poll_interval_sec) * 3.0)
    hb_interval = min(15.0, max(0.01, eff_hb_ttl / 3.0))
    _hb_writer = write_heartbeat_fn or (_write_heartbeat_json if create_fn is None else None)

    def _emit_hb(hb_status: str) -> None:
        if _hb_writer is None:
            return
        try:
            _hb_writer(
                hb_uri,
                {
                    "round_id": round_id,
                    "mode": "ar-round",
                    "status": hb_status,
                    "launcher_instance_id": launcher_instance_id,
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "heartbeat_ttl_sec": eff_hb_ttl,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
        except Exception:
            pass

    hb_loop = _HeartbeatLoop(_emit_hb if _hb_writer is not None else None, interval_sec=hb_interval)
    hb_loop.start()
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
                    service_account=sa,
                    recipe_sha256=item.get("recipe_sha256", ""),
                    recipe_generation=item.get("recipe_generation", ""),
                    attempt_num=item["attempts"] + 1,
                    fixed_steps=fixed_steps,
                    trial_deadline_sec=trial_deadline_sec,
                    spot_usd_per_hour=rate,
                    allow_lower_spot_rate=allow_lower_spot_rate,
                    data_gcs_root=data_gcs_root,
                    private_gcs_prefix=private_gcs_prefix,
                    baseline_recipe_id=baseline_recipe_id,
                    baseline_replica_recipe_id=baseline_replica_recipe_id,
                    noise_replica_pairs=noise_replica_pairs,
                )
                spec["launcher_instance_id"] = launcher_instance_id
                spec["heartbeat_gcs_uri"] = hb_uri if _hb_writer is not None else ""
                spec["heartbeat_ttl_sec"] = eff_hb_ttl
                worst_case_usd = _worst_case_cost_usd(spec["sched_timeout_sec"], rate)

                item["attempts"] += 1
                handle = _create(spec)
                assert_capri_job_isolation(handle)
                reg.require_owned_job(handle.resource_name, project=project, region=reg_name)
                active[item["recipe_id"]] = _ActiveTrial(
                    recipe_id=item["recipe_id"],
                    recipe_gcs_uri=item["recipe_gcs_uri"],
                    recipe_sha256=item.get("recipe_sha256", ""),
                    recipe_generation=item.get("recipe_generation", ""),
                    handle=handle,
                    region_idx=chosen_idx,
                    attempt_num=item["attempts"],
                    submitted_mono=time.monotonic(),
                    reserved_usd=worst_case_usd,
                )
            pending_queue = still_waiting

            if not active:
                break

            time.sleep(min(poll_interval_sec, max(0.01, round_deadline_sec - (time.monotonic() - t_round_start))))
            now_m = time.monotonic()

            for rid, tr in list(active.items()):
                info = _describe(tr.handle)
                reg_ent = reg.require_owned_job(tr.handle.resource_name, project=project, region=tr.handle.region)
                _verify_api_payload_is_capri(
                    info,
                    expected_resource_name=tr.handle.resource_name,
                    region=tr.handle.region,
                    expected_display_name=str(reg_ent["display_name"]),
                    expected_service_account=str(reg_ent.get("service_account") or ""),
                )
                state = str(info.get("state") or "JOB_STATE_UNSPECIFIED")
                tr.last_state = state

                if state == "JOB_STATE_RUNNING" and tr.running_since_mono is None:
                    tr.running_since_mono = now_m

                if state in _TERMINAL_STATES:
                    # Compute ACTUAL spend from API startTime/endTime (or retain reserved_usd if uncertain!)
                    actual_cost = compute_job_actual_cost_usd(
                        info,
                        reserved_usd=tr.reserved_usd,
                        spot_usd_per_hour=rate,
                        was_observed_running=(tr.running_since_mono is not None),
                    )
                    closed_actual_usd += actual_cost
                    reg.update_state(
                        tr.handle.resource_name,
                        state,
                        billed_usd=actual_cost,
                        start_time=str(info.get("startTime") or ""),
                        end_time=str(info.get("endTime") or ""),
                    )
                    del active[rid]

                    if tr.cancelling:
                        if tr.cancel_reason == "trial_deadline":
                            failed[rid] = {"status": "FAILED", "reason": "trial_deadline_exceeded"}
                        elif tr.attempt_num <= max_preemptions:
                            pending_queue.append(
                                {
                                    "recipe_id": rid,
                                    "recipe_gcs_uri": tr.recipe_gcs_uri,
                                    "recipe_sha256": tr.recipe_sha256,
                                    "recipe_generation": tr.recipe_generation,
                                    "next_region_idx": (tr.region_idx + 1) % len(region_list),
                                    "attempts": tr.attempt_num,
                                }
                            )
                        else:
                            failed[rid] = {"status": "FAILED", "reason": "pending_timeout_exhausted"}
                        continue

                    gcs_st = _read_status(rid)
                    st_val = str(gcs_st.get("status") or "") if isinstance(gcs_st, dict) else ""
                    if state == "JOB_STATE_SUCCEEDED" and st_val in ("OK", "DISQUALIFIED"):
                        valid_ok, valid_reason = _validate_completed_trial_status(
                            gcs_st,
                            expected_round_id=round_id,
                            expected_recipe_id=rid,
                            expected_recipe_sha256=tr.recipe_sha256,
                            expected_image_digest=expected_image_digest,
                            expected_fixed_steps=int(fixed_steps),
                            expected_val_sha256=expected_val_sha,
                            expected_dev_sha256=expected_dev_sha,
                        )
                        if valid_ok:
                            completed[rid] = gcs_st
                        else:
                            incomplete[rid] = {
                                "status": "INCOMPLETE",
                                "recipe_id": rid,
                                "reason": f"invalid_completed_status:{valid_reason}",
                                "raw_status": gcs_st,
                            }
                    elif st_val == "INCOMPLETE":
                        if tr.attempt_num <= max_preemptions:
                            pending_queue.append(
                                {
                                    "recipe_id": rid,
                                    "recipe_gcs_uri": tr.recipe_gcs_uri,
                                    "recipe_sha256": tr.recipe_sha256,
                                    "recipe_generation": tr.recipe_generation,
                                    "next_region_idx": (tr.region_idx + 1) % len(region_list),
                                    "attempts": tr.attempt_num,
                                }
                            )
                        else:
                            incomplete[rid] = gcs_st
                    elif tr.attempt_num <= max_preemptions:
                        pending_queue.append(
                            {
                                "recipe_id": rid,
                                "recipe_gcs_uri": tr.recipe_gcs_uri,
                                "recipe_sha256": tr.recipe_sha256,
                                "recipe_generation": tr.recipe_generation,
                                "next_region_idx": (tr.region_idx + 1) % len(region_list),
                                "attempts": tr.attempt_num,
                            }
                        )
                    else:
                        failed[rid] = gcs_st or {"status": "FAILED", "reason": f"vertex_state:{state}"}
                    continue

                reg.update_state(tr.handle.resource_name, state)
                if tr.cancelling:
                    continue

                if state in _PENDING_STATES and (now_m - tr.submitted_mono) >= pending_timeout_sec:
                    assert_capri_job_isolation(tr.handle)
                    _cancel(tr.handle)
                    tr.cancelling = True
                    tr.cancel_reason = "pending_timeout"
                    continue

                if state == "JOB_STATE_RUNNING" and tr.running_since_mono is not None:
                    if (now_m - tr.running_since_mono) >= trial_deadline_sec:
                        assert_capri_job_isolation(tr.handle)
                        _cancel(tr.handle)
                        tr.cancelling = True
                        tr.cancel_reason = "trial_deadline"
                        continue
    except BaseException:
        final_status = "ABORTED"
        _abort_active()
        raise
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        if final_status == "DONE":
            if incomplete:
                final_status = "INCOMPLETE"
            elif failed:
                final_status = "PARTIAL_FAILED"
            elif len(completed) < min_comparable_results or set(completed.keys()) != set(planned_recipe_ids):
                final_status = "INCOMPLETE"
        try:
            reg.record_round_terminal(
                round_id=round_id,
                status=final_status,
                mode="ar-round",
                launcher_exited=True,
                launcher_instance_id=launcher_instance_id,
            )
        except Exception:
            pass
        hb_loop.stop("EXITED")

    return {
        "status": final_status,
        "round_id": round_id,
        "completed": completed,
        "incomplete": incomplete,
        "failed": failed,
        "comparable_count": len(completed),
        "required_comparable_count": min_comparable_results,
        "actual_spent_usd": round(closed_actual_usd, 4),
        "estimated_spent_usd": round(_current_elapsed_usd(time.monotonic()), 4),
        "budget_usd": budget_usd,
        "budget_limit_enforced": False,
    }


# ---------------------------------------------------------------------------
# SFT & Smoke Orchestrators
# ---------------------------------------------------------------------------


def run_single_job_orchestrator(
    *,
    mode: str,
    build_spec_fn: Callable[[str, int], dict[str, Any]],
    project: str,
    regions: Sequence[str],
    image_uri: str,
    gcs_root: str,
    service_account: str = "",
    budget_usd: float | None = None,
    spot_usd_per_hour: float = DEFAULT_SPOT_A100_USD_PER_HOUR,
    allow_lower_spot_rate: bool = False,
    pending_timeout_sec: float = DEFAULT_PENDING_TIMEOUT_SEC,
    round_deadline_sec: float = 21600.0,
    poll_interval_sec: float = 30.0,
    max_preemptions: int = 3,
    round_id: str = "",
    registry: SubmissionRegistry | None = None,
    verify_smoke_fn: Callable[..., dict[str, Any]] | None = None,
    create_fn: Callable[[dict[str, Any]], VertexJobHandle] | None = None,
    describe_fn: Callable[[VertexJobHandle], dict[str, Any]] | None = None,
    cancel_fn: Callable[[VertexJobHandle], None] | None = None,
    write_heartbeat_fn: Callable[[str, dict[str, Any]], None] | None = None,
    heartbeat_ttl_sec: float = DEFAULT_HEARTBEAT_TTL_SEC,
) -> dict[str, Any]:
    assert_approved_project(project)
    validate_worker_service_account(service_account)
    validate_capri_gcs_uri(gcs_root)
    region_list = _validate_regions(regions)
    if budget_usd is not None:
        _validate_positive_float("budget_usd", budget_usd)
    rate = validate_spot_rate(spot_usd_per_hour, allow_lower_spot_rate=allow_lower_spot_rate)

    if mode != "smoke":
        if verify_smoke_fn is not None:
            verify_smoke_fn(image_uri=image_uri, gcs_root=gcs_root)
        else:
            verify_smoke_passed_for_image(image_uri=image_uri, gcs_root=gcs_root)

    reg = registry or SubmissionRegistry(
        local_path=DEFAULT_REGISTRY_PATH,
        gcs_uri=f"{gcs_root.rstrip('/')}/vertex_registry/submissions.jsonl",
    )
    _create = create_fn or (lambda spec: gcloud_create_custom_job(spec, registry=reg))
    _describe = describe_fn or (lambda h: gcloud_describe_custom_job(h, project=project, registry=reg))
    _cancel = cancel_fn or (lambda h: gcloud_cancel_custom_job(h, project=project, registry=reg, describe_fn=_describe))

    t_start = time.monotonic()
    closed_actual_usd = 0.0
    reg_idx = 0
    eff_round_id = round_id or mode
    final_status = "FAILED"
    launcher_instance_id = f"{eff_round_id}_{socket.gethostname()}_{os.getpid()}_{uuid.uuid4().hex[:10]}"
    hb_uri = f"{gcs_root.rstrip('/')}/vertex_registry/heartbeats/{eff_round_id}_{os.getpid()}_{uuid.uuid4().hex[:8]}.json"
    eff_hb_ttl = max(float(heartbeat_ttl_sec), float(poll_interval_sec) * 3.0)
    hb_interval = min(15.0, max(0.01, eff_hb_ttl / 3.0))
    _hb_writer = write_heartbeat_fn or (_write_heartbeat_json if create_fn is None else None)

    def _emit_single_hb(hb_status: str) -> None:
        if _hb_writer is None:
            return
        try:
            _hb_writer(
                hb_uri,
                {
                    "round_id": eff_round_id,
                    "mode": mode,
                    "status": hb_status,
                    "launcher_instance_id": launcher_instance_id,
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "heartbeat_ttl_sec": eff_hb_ttl,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
        except Exception:
            pass

    hb_loop = _HeartbeatLoop(_emit_single_hb if _hb_writer is not None else None, interval_sec=hb_interval)
    hb_loop.start()
    try:
        for attempt in range(1, max_preemptions + 2):
            if (time.monotonic() - t_start) >= round_deadline_sec:
                final_status = "ROUND_DEADLINE_EXCEEDED"
                return {
                    "status": "ROUND_DEADLINE_EXCEEDED",
                    "mode": mode,
                    "spent_usd": round(closed_actual_usd, 4),
                    "actual_spent_usd": round(closed_actual_usd, 4),
                    "budget_usd": budget_usd,
                    "budget_limit_enforced": False,
                }
            spec = build_spec_fn(region_list[reg_idx % len(region_list)], attempt)
            eff_round_id = round_id or str(spec.get("round_id") or spec.get("run_name") or mode)
            spec["launcher_instance_id"] = launcher_instance_id
            spec["heartbeat_gcs_uri"] = hb_uri if _hb_writer is not None else ""
            spec["heartbeat_ttl_sec"] = eff_hb_ttl
            worst_case_usd = _worst_case_cost_usd(spec["sched_timeout_sec"], rate)

            handle = _create(spec)
            sub_m = time.monotonic()
            run_m: float | None = None
            cancelling = False
            try:
                while True:
                    time.sleep(poll_interval_sec)
                    now_m = time.monotonic()
                    info = _describe(handle)
                    reg_ent = reg.require_owned_job(handle.resource_name, project=project, region=handle.region)
                    _verify_api_payload_is_capri(
                        info,
                        expected_resource_name=handle.resource_name,
                        region=handle.region,
                        expected_display_name=str(reg_ent["display_name"]),
                        expected_service_account=str(reg_ent.get("service_account") or ""),
                    )
                    state = str(info.get("state") or "JOB_STATE_UNSPECIFIED")
                    if state == "JOB_STATE_RUNNING" and run_m is None:
                        run_m = now_m

                    if state in _TERMINAL_STATES:
                        actual_cost = compute_job_actual_cost_usd(
                            info,
                            reserved_usd=worst_case_usd,
                            spot_usd_per_hour=rate,
                            was_observed_running=(run_m is not None),
                        )
                        closed_actual_usd += actual_cost
                        reg.update_state(
                            handle.resource_name,
                            state,
                            billed_usd=actual_cost,
                            start_time=str(info.get("startTime") or ""),
                            end_time=str(info.get("endTime") or ""),
                        )
                        if state == "JOB_STATE_SUCCEEDED":
                            final_status = "DONE"
                            return {
                                "status": "DONE",
                                "mode": mode,
                                "attempt": attempt,
                                "job": handle.resource_name,
                                "spent_usd": round(closed_actual_usd, 4),
                                "actual_spent_usd": round(closed_actual_usd, 4),
                                "budget_usd": budget_usd,
                                "budget_limit_enforced": False,
                            }
                        reg_idx += 1
                        break

                    reg.update_state(handle.resource_name, state)
                    if cancelling:
                        continue

                    cur_spent = closed_actual_usd + (
                        ((max(0.0, now_m - (run_m or sub_m))) / 3600.0) * rate
                    )
                    if (now_m - t_start) >= round_deadline_sec:
                        _wait_all_cancelled_terminal(
                            [handle], project=project, registry=reg, describe_fn=_describe, cancel_fn=_cancel
                        )
                        final_status = "ROUND_DEADLINE_EXCEEDED"
                        return {
                            "status": "ROUND_DEADLINE_EXCEEDED",
                            "mode": mode,
                            "spent_usd": round(cur_spent, 4),
                            "actual_spent_usd": round(closed_actual_usd, 4),
                            "budget_usd": budget_usd,
                            "budget_limit_enforced": False,
                        }

                    if state in _PENDING_STATES and (now_m - sub_m) >= pending_timeout_sec:
                        _cancel(handle)
                        cancelling = True
            except BaseException:
                final_status = "ABORTED"
                _wait_all_cancelled_terminal(
                    [handle], project=project, registry=reg, describe_fn=_describe, cancel_fn=_cancel
                )
                raise

        return {
            "status": "FAILED",
            "mode": mode,
            "spent_usd": round(closed_actual_usd, 4),
            "actual_spent_usd": round(closed_actual_usd, 4),
            "budget_usd": budget_usd,
            "budget_limit_enforced": False,
        }
    finally:
        try:
            reg.record_round_terminal(
                round_id=eff_round_id,
                status=final_status,
                mode=mode,
                launcher_exited=True,
                launcher_instance_id=launcher_instance_id,
            )
        except Exception:
            pass
        hb_loop.stop("EXITED")


# ---------------------------------------------------------------------------
# CLI Entrypoint (wrapped by scripts/run_vertex.sh)
# ---------------------------------------------------------------------------


def _collect_ar_recipe_specs(
    args: argparse.Namespace,
    *,
    read_gcs_text_fn: Callable[[str], str] | None = None,
    get_gcs_generation_fn: Callable[[str], str] | None = None,
) -> list[dict[str, str]]:
    """Resolve AR recipes from YAML ONLY, pin GCS generation + SHA-256, and reject duplicates."""
    specs: list[dict[str, str]] = []
    gcs_queue_prefix = f"{args.gcs_root.rstrip('/')}/autoresearch/queue"
    local_yaml_by_name: dict[str, tuple[AutoresearchRecipe, str]] = {}

    if args.recipes_dir:
        rdir = Path(args.recipes_dir)
        for yp in sorted(rdir.glob("*.yaml")):
            rec = load_and_validate_recipe(yp)
            local_sha = hashlib.sha256(yp.read_bytes()).hexdigest()
            local_yaml_by_name[yp.name] = (rec, local_sha)
            if not args.recipe_gcs_uri:
                specs.append(
                    {
                        "recipe_id": rec.recipe_id,
                        "recipe_gcs_uri": f"{gcs_queue_prefix}/{yp.name}",
                        "recipe_sha256": local_sha,
                        "recipe_generation": "",
                        "train_mode": rec.data.train_mode,
                    }
                )

    if not specs and not args.recipe_gcs_uri:
        raise ValueError("Provide --recipes-dir or at least one --recipe-gcs-uri for --mode ar-round")
    if specs and not args.recipe_gcs_uri:
        _validate_unique_recipe_specs(specs)

    reader = read_gcs_text_fn or _default_read_gcs_text
    gen_fn = get_gcs_generation_fn or get_gcs_object_generation

    if not args.recipe_gcs_uri and not args.dry_run:
        # Live launch: verify & pin remote GCS generation + SHA-256 against local YAML!
        for sp in specs:
            uri = sp["recipe_gcs_uri"]
            gen = str(gen_fn(uri))
            if not gen or gen == "0":
                raise FileNotFoundError(f"Remote recipe object missing on GCS: {uri}")
            remote_txt = reader(uri)
            remote_sha = hashlib.sha256(remote_txt.encode("utf-8")).hexdigest()
            if remote_sha != sp["recipe_sha256"]:
                raise ValueError(
                    f"Local YAML {uri.rsplit('/', 1)[-1]} SHA-256 ({sp['recipe_sha256'][:12]}) "
                    f"differs from GCS {uri} ({remote_sha[:12]})!"
                )
            sp["recipe_generation"] = gen
    else:
        for uri in args.recipe_gcs_uri or []:
            validate_capri_gcs_uri(uri)
            fname = uri.rstrip("/").rsplit("/", 1)[-1]
            if args.dry_run and read_gcs_text_fn is None:
                if fname in local_yaml_by_name:
                    rec, local_sha = local_yaml_by_name[fname]
                    specs.append(
                        {
                            "recipe_id": rec.recipe_id,
                            "recipe_gcs_uri": uri,
                            "recipe_sha256": local_sha,
                            "recipe_generation": "",
                            "train_mode": rec.data.train_mode,
                        }
                    )
                    continue
                raise ValueError(
                    "--dry-run with --recipe-gcs-uri cannot derive recipe_id from filename without calling gcloud; "
                    "also pass --recipes-dir containing the local YAML files."
                )
            yaml_txt = reader(uri)
            remote_sha = hashlib.sha256(yaml_txt.encode("utf-8")).hexdigest()
            gen = "" if args.dry_run else str(gen_fn(uri))
            if fname in local_yaml_by_name:
                _loc_rec, loc_sha = local_yaml_by_name[fname]
                if loc_sha != remote_sha:
                    raise ValueError(f"Local YAML {fname} mismatches remote GCS {uri} SHA-256")
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=True, encoding="utf-8") as tf:
                tf.write(yaml_txt)
                tf.flush()
                rec = load_and_validate_recipe(Path(tf.name))
            specs.append(
                {
                    "recipe_id": rec.recipe_id,
                    "recipe_gcs_uri": uri,
                    "recipe_sha256": remote_sha,
                    "recipe_generation": gen,
                    "train_mode": rec.data.train_mode,
                }
            )

    if not specs:
        raise ValueError("Provide --recipes-dir or at least one --recipe-gcs-uri for --mode ar-round")
    _validate_unique_recipe_specs(specs)
    return specs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capri Vertex AI Spot A100 Custom Jobs launcher.")
    p.add_argument("--mode", default="", choices=("", "ar-round", "sft", "smoke", "stage-b3-synth", "cleanup", "watchdog"))
    p.add_argument("--cleanup", action="store_true", help="Cancel all unfinished launcher-created Capri jobs.")
    p.add_argument("--watchdog", action="store_true", help="Run independent watchdog over stuck PENDING, runtime-hung, and orphaned Capri jobs.")
    p.add_argument("--project", default=DEFAULT_GCP_PROJECT)
    p.add_argument("--regions", default=",".join(DEFAULT_SPOT_REGIONS))
    p.add_argument("--image-uri", default="", help="Artifact Registry container image URI (with or resolving @sha256:...).")
    p.add_argument(
        "--service-account",
        default="",
        help="Optional GCP serviceAccount email (omitted by default so Vertex uses the project's default service account).",
    )
    p.add_argument("--gcs-root", required=True, help="GCS root prefix inside dedicated Capri bucket.")
    p.add_argument("--data-gcs-root", default="", help="Optional separate GCS prefix inside Capri bucket.")
    p.add_argument("--private-gcs-prefix", default="")
    p.add_argument("--colab-ledger-gcs", default=DEFAULT_COLAB_LEDGER_GCS)
    p.add_argument("--registry-file", type=Path, default=DEFAULT_REGISTRY_PATH)
    p.add_argument(
        "--budget-usd",
        type=float,
        default=None,
        help="Optional advisory USD figure (disabled by default; spend never blocks or cancels jobs, while API startTime/endTime cost is reported).",
    )
    p.add_argument("--spot-usd-per-hour", type=float, default=DEFAULT_SPOT_A100_USD_PER_HOUR)
    p.add_argument("--allow-lower-spot-rate", action="store_true", help="Explicit opt-in for Spot rate < $2.50/hr.")
    p.add_argument("--pending-timeout-sec", type=float, default=DEFAULT_PENDING_TIMEOUT_SEC)
    p.add_argument("--trial-deadline-sec", type=float, default=3600.0)
    p.add_argument("--round-deadline-sec", type=float, default=10800.0)
    p.add_argument("--poll-interval-sec", type=float, default=30.0)
    p.add_argument("--watchdog-interval-sec", type=float, default=DEFAULT_WATCHDOG_INTERVAL_SEC)
    p.add_argument("--once", action="store_true", help="Run a single watchdog pass and exit.")
    p.add_argument("--max-preemptions", type=int, default=3)
    p.add_argument("--max-parallel", type=int, default=9)
    p.add_argument("--dry-run", action="store_true", help="Print JSON job specs without calling gcloud.")
    # AR round args (disjoint vx_* round_id, fixed_steps=16 & splits=v2 LOCKED)
    p.add_argument("--round-id", default="vx_round2")
    p.add_argument("--recipes-dir", default="")
    p.add_argument("--recipe-gcs-uri", action="append", default=[])
    p.add_argument("--baseline-recipe-id", default="")
    p.add_argument("--baseline-replica-recipe-id", default="")
    p.add_argument("--noise-replica-pairs", default="")
    p.add_argument(
        "--min-comparable-results",
        type=int,
        default=LOCKED_AR_MIN_COMPARABLE_RESULTS,
        help=f"Minimum comparable OK/DISQUALIFIED results required for round DONE (default {LOCKED_AR_MIN_COMPARABLE_RESULTS}).",
    )
    # Stage B3 Synth args
    p.add_argument("--stage-b3-gcs", default="")
    p.add_argument("--synth-shards", default="", help="Optional comma-separated Stage B3 shard IDs (default: all 4).")
    p.add_argument("--synth-run-id", default="", help="Optional explicit run_id binding all 4 Stage B3 synth shards.")
    p.add_argument("--teacher-model", default="gemma4:26b")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--shard-deadline-sec", type=float, default=5400.0)
    p.add_argument("--pool-profile", choices=("default", "stage_b3"), default="stage_b3")
    # SFT / Smoke args
    p.add_argument("--config", default="")
    p.add_argument("--sft-deadline-sec", type=float, default=21600.0)
    p.add_argument("--smoke-deadline-sec", type=float, default=DEFAULT_SMOKE_DEADLINE_SEC)
    args = p.parse_args(argv)
    if args.cleanup:
        args.mode = "cleanup"
    elif args.watchdog:
        args.mode = "watchdog"
    if not args.mode:
        p.error("--mode is required unless --cleanup or --watchdog is set")
    if args.mode in ("ar-round", "sft", "smoke", "stage-b3-synth"):
        if not args.image_uri:
            p.error("--image-uri is required for --mode " + args.mode)
        args.service_account = validate_worker_service_account(args.service_account)
    if args.min_comparable_results < 1:
        p.error("--min-comparable-results must be >= 1")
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
        gcs_uri=f"{args.gcs_root.rstrip('/')}/vertex_registry/submissions.jsonl",
    )

    if args.mode == "cleanup":
        if args.dry_run:
            reg.sync_from_gcs()
            print(json.dumps({"dry_run": True, "mode": "cleanup", "candidates": reg.list_active_entries()}, indent=2))
            return 0
        out = run_cleanup(project=args.project, registry=reg)
        print(json.dumps(out, indent=2))
        return 0 if out.get("status") == "CLEAN" else 1

    rate = validate_spot_rate(args.spot_usd_per_hour, allow_lower_spot_rate=args.allow_lower_spot_rate)
    if args.budget_usd is not None:
        _validate_positive_float("budget_usd", args.budget_usd)

    if args.mode == "watchdog":
        if args.dry_run:
            reg.sync_from_gcs()
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "mode": "watchdog",
                        "active": reg.list_active_entries(),
                        "pending_intents": reg.list_pending_intents(),
                        "terminal_rounds": list(reg.terminal_rounds.values()),
                        "pending_timeout_sec": args.pending_timeout_sec,
                        "total_exposure_usd": round(reg.total_exposure_usd(), 4),
                        "budget_usd": args.budget_usd,
                        "budget_limit_enforced": False,
                    },
                    indent=2,
                )
            )
            return 0
        out = run_watchdog(
            project=args.project,
            registry=reg,
            budget_usd=args.budget_usd,
            spot_usd_per_hour=rate,
            allow_lower_spot_rate=args.allow_lower_spot_rate,
            pending_timeout_sec=args.pending_timeout_sec,
            watchdog_interval_sec=args.watchdog_interval_sec,
            once=bool(args.once),
        )
        print(json.dumps(out, indent=2))
        return 0

    regions = _validate_regions(args.regions.split(","))

    if args.mode == "ar-round":
        validate_vertex_round_id(args.round_id)
        recipe_specs = _collect_ar_recipe_specs(args)
        round_train_modes = {str(r.get("train_mode") or "subset_512") for r in recipe_specs}
        if len(round_train_modes) != 1:
            raise ValueError(
                f"All recipes in round {args.round_id!r} must share identical data.train_mode, got {sorted(round_train_modes)}"
            )
        round_fixed_steps = 100 if next(iter(round_train_modes)) == "full_mix" else LOCKED_AR_FIXED_STEPS
        jobs = [
            build_ar_trial_job_spec(
                project=args.project,
                region=regions[idx % len(regions)],
                image_uri=args.image_uri,
                gcs_root=args.gcs_root,
                round_id=args.round_id,
                recipe_id=r["recipe_id"],
                recipe_gcs_uri=r["recipe_gcs_uri"],
                service_account=args.service_account,
                recipe_sha256=r.get("recipe_sha256", ""),
                recipe_generation=r.get("recipe_generation", ""),
                attempt_num=1,
                fixed_steps=round_fixed_steps,
                trial_deadline_sec=args.trial_deadline_sec,
                spot_usd_per_hour=rate,
                allow_lower_spot_rate=args.allow_lower_spot_rate,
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
                        "service_account": args.service_account or "(project-default)",
                        "regions": regions,
                        "fixed_steps": round_fixed_steps,
                        "spot_usd_per_hour": rate,
                        "budget_usd": args.budget_usd,
                        "budget_limit_enforced": False,
                        "estimated_max_total_usd": round(sum(j["estimated_max_cost_usd"] for j in jobs), 4),
                        "jobs": jobs,
                    },
                    indent=2,
                )
            )
            return 0
        pinned_image_uri, _ = resolve_image_digest(args.image_uri)
        summary = run_ar_round_orchestrator(
            round_id=args.round_id,
            recipe_specs=recipe_specs,
            project=args.project,
            regions=regions,
            image_uri=pinned_image_uri,
            gcs_root=args.gcs_root,
            service_account=args.service_account,
            budget_usd=args.budget_usd,
            spot_usd_per_hour=rate,
            allow_lower_spot_rate=args.allow_lower_spot_rate,
            pending_timeout_sec=args.pending_timeout_sec,
            fixed_steps=round_fixed_steps,
            trial_deadline_sec=args.trial_deadline_sec,
            round_deadline_sec=args.round_deadline_sec,
            poll_interval_sec=args.poll_interval_sec,
            max_preemptions=args.max_preemptions,
            max_parallel=args.max_parallel,
            min_comparable_results=args.min_comparable_results,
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

    if args.mode == "stage-b3-synth":
        eff_image_uri = args.image_uri if args.dry_run else resolve_image_digest(args.image_uri)[0]
        shard_list = [s.strip() for s in str(args.synth_shards or "").split(",") if s.strip()] or None
        eff_run_id = str(getattr(args, "synth_run_id", "") or "").strip() or f"b3_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        jobs = build_stage_b3_synth_round_specs(
            project=args.project,
            regions=regions,
            image_uri=eff_image_uri,
            gcs_root=args.gcs_root,
            stage_b3_gcs=args.stage_b3_gcs,
            run_id=eff_run_id,
            shards=shard_list,
            service_account=args.service_account,
            teacher_model=args.teacher_model,
            temperature=args.temperature,
            pool_profile=args.pool_profile,
            shard_deadline_sec=args.shard_deadline_sec,
            spot_usd_per_hour=rate,
            allow_lower_spot_rate=args.allow_lower_spot_rate,
            data_gcs_root=args.data_gcs_root,
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "mode": "stage-b3-synth",
                        "run_id": eff_run_id,
                        "project": args.project,
                        "service_account": args.service_account or "(project-default)",
                        "regions": regions,
                        "spot_usd_per_hour": rate,
                        "estimated_max_total_usd": round(sum(j["estimated_max_cost_usd"] for j in jobs), 4),
                        "jobs": jobs,
                    },
                    indent=2,
                )
            )
            return 0
        summary = run_stage_b3_synth_orchestrator(
            project=args.project,
            regions=regions,
            image_uri=eff_image_uri,
            gcs_root=args.gcs_root,
            stage_b3_gcs=args.stage_b3_gcs,
            shards=shard_list,
            run_id=eff_run_id,
            service_account=args.service_account,
            teacher_model=args.teacher_model,
            temperature=args.temperature,
            pool_profile=args.pool_profile,
            shard_deadline_sec=args.shard_deadline_sec,
            round_deadline_sec=max(float(args.round_deadline_sec), float(args.shard_deadline_sec) * 2.5),
            pending_timeout_sec=args.pending_timeout_sec,
            poll_interval_sec=args.poll_interval_sec,
            max_preemptions=args.max_preemptions,
            spot_usd_per_hour=rate,
            allow_lower_spot_rate=args.allow_lower_spot_rate,
            data_gcs_root=args.data_gcs_root,
            registry=reg,
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] == "DONE" else 1

    if args.mode == "smoke":
        eff_deadline = min(float(args.smoke_deadline_sec), DEFAULT_SMOKE_DEADLINE_SEC)
        eff_image_uri = args.image_uri if args.dry_run else resolve_image_digest(args.image_uri)[0]
        job_spec = build_smoke_job_spec(
            project=args.project,
            region=regions[0],
            image_uri=eff_image_uri,
            gcs_root=args.gcs_root,
            service_account=args.service_account,
            smoke_deadline_sec=eff_deadline,
            spot_usd_per_hour=rate,
            allow_lower_spot_rate=args.allow_lower_spot_rate,
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "mode": "smoke",
                        "project": args.project,
                        "service_account": args.service_account or "(project-default)",
                        "regions": regions,
                        "spot_usd_per_hour": rate,
                        "budget_usd": args.budget_usd,
                        "budget_limit_enforced": False,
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
                image_uri=eff_image_uri,
                gcs_root=args.gcs_root,
                service_account=args.service_account,
                smoke_deadline_sec=eff_deadline,
                spot_usd_per_hour=rate,
                allow_lower_spot_rate=args.allow_lower_spot_rate,
            ),
            project=args.project,
            regions=regions,
            image_uri=eff_image_uri,
            gcs_root=args.gcs_root,
            service_account=args.service_account,
            budget_usd=args.budget_usd,
            spot_usd_per_hour=rate,
            allow_lower_spot_rate=args.allow_lower_spot_rate,
            pending_timeout_sec=args.pending_timeout_sec,
            round_deadline_sec=eff_deadline + 300.0,
            poll_interval_sec=args.poll_interval_sec,
            max_preemptions=DEFAULT_SMOKE_MAX_PREEMPTIONS,
            round_id="smoke",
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
        service_account=args.service_account,
        attempt_num=1,
        sft_deadline_sec=args.sft_deadline_sec,
        spot_usd_per_hour=rate,
        allow_lower_spot_rate=args.allow_lower_spot_rate,
        data_gcs_root=args.data_gcs_root,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "mode": "sft",
                    "project": args.project,
                    "service_account": args.service_account or "(project-default)",
                    "regions": regions,
                    "spot_usd_per_hour": rate,
                    "budget_usd": args.budget_usd,
                    "budget_limit_enforced": False,
                    "estimated_max_total_usd": job_spec["estimated_max_cost_usd"],
                    "jobs": [job_spec],
                },
                indent=2,
            )
        )
        return 0

    pinned_image_uri, _ = resolve_image_digest(args.image_uri)
    summary = run_single_job_orchestrator(
        mode="sft",
        build_spec_fn=lambda r, att: build_sft_job_spec(
            project=args.project,
            region=r,
            image_uri=pinned_image_uri,
            gcs_root=args.gcs_root,
            config_path=args.config,
            service_account=args.service_account,
            attempt_num=att,
            sft_deadline_sec=args.sft_deadline_sec,
            spot_usd_per_hour=rate,
            allow_lower_spot_rate=args.allow_lower_spot_rate,
            data_gcs_root=args.data_gcs_root,
        ),
        project=args.project,
        regions=regions,
        image_uri=pinned_image_uri,
        gcs_root=args.gcs_root,
        service_account=args.service_account,
        budget_usd=args.budget_usd,
        spot_usd_per_hour=rate,
        allow_lower_spot_rate=args.allow_lower_spot_rate,
        pending_timeout_sec=args.pending_timeout_sec,
        round_deadline_sec=args.round_deadline_sec,
        poll_interval_sec=args.poll_interval_sec,
        max_preemptions=args.max_preemptions,
        round_id=str(job_spec.get("round_id") or "sft"),
        registry=reg,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "DONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
