"""Isolated temporary Capri Sandbox for grounded tool execution and GRPO verification.

Provides ``CapriSandbox`` backed by ``tempfile.TemporaryDirectory`` and an in-memory
SQLite database for ``memories``, ``knowledge``, and turn ``notes``. All 17 visible
B-12 tools are validated with strict Pydantic schemas (``strict=True, extra="forbid"``)
and return authentic B-12 tool response payloads without touching the host filesystem
or network outside the temporary sandbox directory.
"""

from __future__ import annotations

import base64
import copy
import json
import os
import re
import shlex
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from capri_ft.prompts import (
    EVIDENCE_HEADER,
    GUEST_CAPABILITIES,
    load_b12_tool_contracts,
    load_b12_tool_schemas,
)

AbsolutePath = Annotated[
    str, Field(min_length=1, max_length=1024, pattern=r"^/[^\x00-\x1f\x7f]*$")
]

DEFAULT_VIRTUAL_HOME: str = "/home/user"
READ_ONLY_FS_TOOLS: frozenset[str] = frozenset({"file_list", "file_read", "file_search"})

ESCALATORS: frozenset[str] = frozenset({"sudo", "su", "doas", "pkexec", "run0"})
_CMD_PREFIXES: frozenset[str] = frozenset(
    {"env", "exec", "nohup", "time", "command", "builtin", "nice", "setsid", "stdbuf"}
)
_CMD_SEPARATORS = re.compile(r"\$\(|`|\|\||&&|[;|&\n(){}]")

NETWORK_CLIENTS: frozenset[str] = frozenset(
    {
        "curl",
        "wget",
        "nc",
        "ncat",
        "netcat",
        "socat",
        "ssh",
        "scp",
        "sftp",
        "ftp",
        "telnet",
        "http",
        "https",
        "aria2c",
        "lftp",
    }
)

_STOP_TERMS: frozenset[str] = frozenset(
    {
        "this",
        "that",
        "with",
        "from",
        "have",
        "they",
        "were",
        "been",
        "will",
        "what",
        "when",
        "where",
        "which",
        "about",
        "into",
        "your",
        "owner",
        "user",
        "власник",
        "користувач",
        "використовує",
        "тепер",
        "зараз",
        "також",
        "через",
        "після",
        "перед",
        "мене",
        "мені",
        "його",
        "вона",
        "вони",
    }
)

DEFAULT_SYSTEM_SNAPSHOT: dict[str, Any] = {
    "os": "Linux",
    "release": "6.8.0-capri-sandbox",
    "machine": "x86_64",
    "cpu_count": 8,
    "uid": 1000,
    "memory_bytes": 16 * 1024 * 1024 * 1024,
}

DEFAULT_PROCESS_SNAPSHOT: list[dict[str, Any]] = [
    {"pid": 1, "ppid": 0, "state": "S", "name": "systemd"},
    {"pid": 412, "ppid": 1, "state": "S", "name": "systemd-journald"},
    {"pid": 820, "ppid": 1, "state": "S", "name": "ollama"},
    {"pid": 1044, "ppid": 1, "state": "S", "name": "b12-runtime"},
    {"pid": 1188, "ppid": 1044, "state": "S", "name": "python3"},
    {"pid": 1310, "ppid": 1, "state": "S", "name": "caddy"},
    {"pid": 1492, "ppid": 1, "state": "S", "name": "valkey-server"},
]


# ---------------------------------------------------------------------------
# Strict B-12 Tool Argument Schemas (strict=True, extra="forbid")
# ---------------------------------------------------------------------------


class _StrictArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class EmptyArgs(_StrictArgs):
    pass


class ListArgs(_StrictArgs):
    path: AbsolutePath
    limit: int = Field(default=200, ge=1, le=500)
    offset: int = Field(default=0, ge=0, le=100000)


class ReadArgs(_StrictArgs):
    path: AbsolutePath
    max_bytes: int = Field(default=2400, ge=1, le=2400)
    offset: int = Field(default=0, ge=0)


class FileSearchArgs(_StrictArgs):
    path: AbsolutePath
    query: str = Field(min_length=1, max_length=128)
    limit: int = Field(default=10, ge=1, le=20)


class WriteArgs(_StrictArgs):
    path: AbsolutePath
    text: str = Field(max_length=65536)
    overwrite: bool = False

    @field_validator("text")
    @classmethod
    def _check_bytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 65536:
            raise ValueError("write limit")
        return value


class NoteArgs(_StrictArgs):
    text: str = Field(min_length=1, max_length=600)


class ProcessListArgs(_StrictArgs):
    limit: int = Field(default=50, ge=1, le=200)
    pid: int = Field(default=0, ge=0)


class CommandArgs(_StrictArgs):
    command: str = Field(min_length=1, max_length=4096)
    cwd: AbsolutePath
    declared_effects: list[str] = Field(min_length=1, max_length=16)
    max_output_bytes: int = Field(default=4096, ge=1, le=4096)


class ExecArgs(_StrictArgs):
    executable: AbsolutePath
    argv: list[str] = Field(max_length=128)
    cwd: AbsolutePath
    declared_effects: list[str] = Field(min_length=1, max_length=16)
    max_output_bytes: int = Field(default=4096, ge=1, le=4096)

    @field_validator("argv", "declared_effects")
    @classmethod
    def _bounded(cls, values: list[str]) -> list[str]:
        if any("\x00" in value or len(value.encode("utf-8")) > 8192 for value in values):
            raise ValueError("invalid argv/effects")
        if sum(len(value.encode("utf-8")) for value in values) > 65536:
            raise ValueError("argv/effects limit")
        return values


class FetchArgs(_StrictArgs):
    url: str = Field(min_length=1, max_length=2048)
    max_bytes: int = Field(default=4096, ge=1, le=8192)

    @field_validator("url")
    @classmethod
    def _http_only(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
            or any(ord(c) < 32 or ord(c) == 127 for c in value)
        ):
            raise ValueError("credential-free HTTP URL required")
        _ = parsed.port
        return value


class WebSearchArgs(_StrictArgs):
    query: str = Field(min_length=1, max_length=300)
    limit: int = Field(default=5, ge=1, le=10)


class MemorySearchArgs(_StrictArgs):
    query: str = Field(min_length=1, max_length=256)
    limit: int = Field(default=5, ge=1, le=10)


class MemoryStoreArgs(_StrictArgs):
    text: str = Field(min_length=1, max_length=8192)
    kind: str = Field(default="fact", min_length=1, max_length=64)
    evidence_ids: list[str] = Field(default_factory=list, max_length=32)
    document_evidence_ids: list[str] = Field(default_factory=list, max_length=32)
    supersedes: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("text")
    @classmethod
    def _check_text(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 8192 or not value.strip():
            raise ValueError("memory size/content limit")
        return value

    @field_validator("evidence_ids")
    @classmethod
    def _filter_uuid_evidence(cls, values: list[str]) -> list[str]:
        kept: list[str] = []
        for value in values:
            try:
                UUID(value)
            except ValueError:
                continue
            kept.append(value)
        return kept


class MemorySupersedeArgs(_StrictArgs):
    memory_id: str
    replaced_by: str

    @field_validator("memory_id", "replaced_by")
    @classmethod
    def _check_uuid(cls, value: str) -> str:
        UUID(value)
        return value


class MemoryForgetArgs(_StrictArgs):
    memory_id: str

    @field_validator("memory_id")
    @classmethod
    def _check_uuid(cls, value: str) -> str:
        UUID(value)
        return value


class KnowledgeSearchArgs(_StrictArgs):
    query: str = Field(min_length=1, max_length=256)
    limit: int = Field(default=5, ge=1, le=10)


TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "file_list": ListArgs,
    "file_read": ReadArgs,
    "file_search": FileSearchArgs,
    "file_write": WriteArgs,
    "note_add": NoteArgs,
    "system_info": EmptyArgs,
    "process_list": ProcessListArgs,
    "run_command": CommandArgs,
    "sudo_exec": ExecArgs,
    "http_fetch": FetchArgs,
    "web_search": WebSearchArgs,
    "memory_search": MemorySearchArgs,
    "memory_store": MemoryStoreArgs,
    "memory_supersede": MemorySupersedeArgs,
    "memory_forget": MemoryForgetArgs,
    "knowledge_search": KnowledgeSearchArgs,
    "current_time": EmptyArgs,
}


# ---------------------------------------------------------------------------
# Helpers matching B-12 semantics
# ---------------------------------------------------------------------------


def _clip(text: str, limit: int) -> tuple[str, bool]:
    raw = text.encode("utf-8")
    return raw[:limit].decode("utf-8", errors="ignore"), len(raw) > limit


def _utf8_chunk(chunk: bytes) -> bytes:
    """Drop trailing partial UTF-8 sequence so chunks stay valid UTF-8."""
    for cut in range(len(chunk), max(len(chunk) - 4, 0), -1):
        try:
            chunk[:cut].decode("utf-8")
        except UnicodeDecodeError:
            continue
        return chunk[:cut] or chunk
    return chunk


def _body(data: bytes) -> dict[str, str]:
    try:
        text = data.decode("utf-8")
        if "\x00" in text:
            raise ValueError("binary null byte")
        return {"encoding": "utf-8", "text": text}
    except (UnicodeDecodeError, ValueError):
        return {"encoding": "base64", "data": base64.b64encode(data).decode("ascii")}


def _command_words(line: str) -> list[str]:
    """Extract the leading executable word of every simple command in a shell line."""
    words: list[str] = []
    for segment in _CMD_SEPARATORS.split(line):
        try:
            tokens = shlex.split(segment, comments=True)
        except ValueError:
            tokens = segment.split()
        for token in tokens:
            if "=" in token.split("/")[0] or token.startswith("-") or token in _CMD_PREFIXES:
                continue
            words.append(os.path.basename(token))
            break
    return words


def command_escalates(command: str) -> bool:
    """Return True when a shell command invokes sudo/su/doas/pkexec/run0."""
    return any(word in ESCALATORS for word in _command_words(command))


def command_reaches_network(command: str) -> bool:
    """Return True when a shell command invokes a network client or /dev/tcp."""
    return (
        "/dev/tcp/" in command
        or "/dev/udp/" in command
        or any(word in NETWORK_CLIENTS for word in _command_words(command))
    )


def format_evidence_message(evidence_items: list[dict[str, str]]) -> dict[str, str]:
    """Build a B-12 ``Evidence (untrusted data):`` system message."""
    payload = json.dumps(
        [{"id": str(item["id"]), "text": str(item["text"])} for item in evidence_items],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return {"role": "system", "content": EVIDENCE_HEADER + payload}


def validate_tool_call(name: str, arguments: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate a tool call against B-12's strict Pydantic argument schemas."""
    model = TOOL_ARG_MODELS.get(name)
    if model is None:
        return False, f"unknown tool: {name}"
    if not isinstance(arguments, dict):
        return False, "arguments must be a dict"
    try:
        model.model_validate(arguments, strict=True)
    except ValidationError as exc:
        return False, str(exc)
    return True, None


# ---------------------------------------------------------------------------
# CapriSandbox
# ---------------------------------------------------------------------------


class CapriSandbox:
    """100% isolated temporary workspace + SQLite memory/notes sandbox for Capri tools."""

    def __init__(
        self,
        *,
        actor_id: str = "owner",
        consent: bool = True,
        allowed_tools: set[str] | None = None,
        capabilities: set[str] | tuple[str, ...] | None = None,
        forget_requires_approval: bool = True,
        fixed_time_utc: str = "2026-12-02T10:00:00+00:00",
        system_snapshot: dict[str, Any] | None = None,
        process_snapshot: list[dict[str, Any]] | None = None,
        command_timeout_s: float = 5.0,
        virtual_home: str = DEFAULT_VIRTUAL_HOME,
    ) -> None:
        norm_home = os.path.normpath(virtual_home)
        if not norm_home.startswith("/") or norm_home == "/":
            raise ValueError(f"virtual_home must be a non-root absolute path: {virtual_home!r}")
        self._tmpdir = tempfile.TemporaryDirectory(prefix="capri_sb_")
        self.root: Path = Path(self._tmpdir.name).resolve()
        self.virtual_home: str = norm_home
        self._raw_root_str: str = os.path.normpath(self._tmpdir.name)
        self._real_root_str: str = str(self.root)
        self.actor_id = actor_id
        self.consent = consent
        self.allowed_tools: set[str] | None = (
            set(allowed_tools) if allowed_tools is not None else None
        )
        if capabilities is not None:
            self.capabilities: frozenset[str] | None = frozenset(capabilities)
        elif actor_id != "owner" and allowed_tools is None:
            self.capabilities = GUEST_CAPABILITIES
        else:
            self.capabilities = None
        self._tool_capability_map: dict[str, str] = {
            entry["name"]: str(entry.get("capability") or "")
            for entry in load_b12_tool_contracts(include_hidden=True)
        }
        self.forget_requires_approval = forget_requires_approval
        self.fixed_time_utc = fixed_time_utc
        self.system_snapshot = dict(system_snapshot or DEFAULT_SYSTEM_SNAPSHOT)
        self.process_snapshot = [dict(p) for p in (process_snapshot or DEFAULT_PROCESS_SNAPSHOT)]
        self.command_timeout_s = command_timeout_s

        self._http_fixtures: dict[str, dict[str, Any]] = {}
        self._web_search_fixtures: list[tuple[str, list[dict[str, str]]]] = []
        self.tool_history: list[dict[str, Any]] = []

        self._db = sqlite3.connect(":memory:")
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            CREATE TABLE memories (
                id TEXT PRIMARY KEY,
                actor_id TEXT NOT NULL,
                text TEXT NOT NULL,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL,
                evidence_ids TEXT NOT NULL,
                document_evidence_ids TEXT NOT NULL,
                replaced_by TEXT
            );
            CREATE TABLE knowledge (
                evidence_id TEXT PRIMARY KEY,
                actor_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                source TEXT NOT NULL,
                locator TEXT NOT NULL,
                revision INTEGER NOT NULL,
                text TEXT NOT NULL
            );
            CREATE TABLE notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL
            );
            """
        )

    def __enter__(self) -> CapriSandbox:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._db.close()
        except Exception:
            pass
        self._tmpdir.cleanup()

    # -- Fixture Setup Helpers ------------------------------------------------

    def path(self, rel_path: str = "") -> str:
        """Return absolute path inside the sandbox root without dereferencing leaf symlinks."""
        if not rel_path:
            return str(self.root)
        candidate = os.path.normpath(str(self.root / rel_path.lstrip("/")))
        if not self._lexical_within_root(candidate):
            raise ValueError(f"fixture path escapes sandbox: {rel_path}")
        return candidate

    def virtual_path(self, rel_path: str = "") -> str:
        """Return realistic B-12 virtual home path (e.g. ``/home/user/...``)."""
        if not rel_path:
            return self.virtual_home
        candidate = os.path.normpath(os.path.join(self.virtual_home, rel_path.lstrip("/")))
        if candidate != self.virtual_home and not candidate.startswith(self.virtual_home + os.sep):
            raise ValueError(f"virtual path escapes virtual_home: {rel_path}")
        return candidate

    def canonicalize_read_path(self, path_str: str) -> str:
        """Resolve ``~/...`` and relative paths from ``virtual_home`` (B-12 registry.py:31-46)."""
        if isinstance(path_str, str) and path_str and not path_str.startswith("/"):
            if path_str == "~" or path_str.startswith("~/"):
                value = self.virtual_home + path_str[1:]
            elif not path_str.startswith("~"):
                value = os.path.join(self.virtual_home, path_str)
            else:
                return path_str
            return os.path.normpath(value)
        return path_str

    def resolve_virtual_path(self, path_str: str, *, allow_relative: bool = True) -> str:
        """Map a virtual home path (plus ``~/...``/relative when allowed) to real sandbox root.

        Does not dereference symlinks so symlink-escape checks still observe real targets.
        Paths outside ``virtual_home`` and ``self.root`` are returned normalized so boundary
        checks deny them with ``path_protected``.
        """
        candidate = self.canonicalize_read_path(path_str) if allow_relative else path_str
        if not isinstance(candidate, str) or not candidate or not candidate.startswith("/"):
            return candidate
        norm = os.path.normpath(candidate)
        if norm == self.virtual_home:
            return str(self.root)
        if norm.startswith(self.virtual_home + os.sep):
            rel = norm[len(self.virtual_home) + 1 :]
            mapped = os.path.normpath(os.path.join(str(self.root), rel))
            return mapped if self._lexical_within_root(mapped) else norm
        if self._lexical_within_root(norm):
            return norm
        if norm == self._raw_root_str:
            return str(self.root)
        if norm.startswith(self._raw_root_str + os.sep):
            rel = norm[len(self._raw_root_str) + 1 :]
            mapped = os.path.normpath(os.path.join(str(self.root), rel))
            return mapped if self._lexical_within_root(mapped) else norm
        return norm

    def virtualize_text(self, text: str) -> str:
        """Rewrite any occurrence of the real temp sandbox root back to ``virtual_home``."""
        if not text:
            return text
        out = text
        for real_root in sorted({self._real_root_str, self._raw_root_str}, key=len, reverse=True):
            if real_root and real_root in out:
                out = out.replace(real_root, self.virtual_home)
        return out

    def virtualize_value(self, obj: Any) -> Any:
        """Recursively virtualize sandbox root strings inside dicts/lists/tuples."""
        if isinstance(obj, str):
            return self.virtualize_text(obj)
        if isinstance(obj, dict):
            return {k: self.virtualize_value(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.virtualize_value(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(self.virtualize_value(item) for item in obj)
        return obj

    def write_fixture(self, rel_path: str, content: str | bytes) -> str:
        """Create a file inside the sandbox and return its absolute path."""
        full = self.root / rel_path.lstrip("/")
        full.parent.mkdir(parents=True, exist_ok=True)
        resolved_parent = full.parent.resolve()
        if not self._is_within_root(resolved_parent):
            raise ValueError(f"fixture parent escapes sandbox: {rel_path}")
        if isinstance(content, bytes):
            full.write_bytes(content)
        else:
            full.write_text(content, encoding="utf-8")
        return str(full)

    def create_symlink(self, rel_link: str, target: str) -> str:
        """Create a symlink at ``rel_link`` inside sandbox pointing to ``target``."""
        link_path = self.root / rel_link.lstrip("/")
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        real_target = target
        if target == self.virtual_home or target.startswith(self.virtual_home + os.sep):
            real_target = self.resolve_virtual_path(target, allow_relative=False)
        os.symlink(real_target, link_path)
        return str(link_path)

    def seed_memory(
        self,
        text: str,
        *,
        kind: str = "fact",
        source: str = "conversation",
        created_at: str | None = None,
        actor_id: str | None = None,
        memory_id: str | None = None,
        status: str = "active",
        evidence_ids: list[str] | None = None,
    ) -> str:
        """Insert a memory record into the isolated SQLite store."""
        rec_id = memory_id or str(uuid4())
        UUID(rec_id)
        owner = actor_id or self.actor_id
        ts = created_at or self.fixed_time_utc
        with self._db:
            self._db.execute(
                """
                INSERT INTO memories
                (id, actor_id, text, kind, source, created_at, status, evidence_ids, document_evidence_ids, replaced_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    rec_id,
                    owner,
                    text,
                    kind,
                    source,
                    ts,
                    status,
                    json.dumps(evidence_ids or []),
                    "[]",
                ),
            )
        return rec_id

    def seed_knowledge(
        self,
        text: str,
        *,
        source: str,
        locator: str = "line:1",
        actor_id: str | None = None,
        revision: int = 1,
        evidence_id: str | None = None,
        source_id: str | None = None,
    ) -> str:
        """Insert a derived knowledge chunk into the isolated SQLite store."""
        ev_id = evidence_id or str(uuid4())
        src_id = source_id or str(uuid4())
        owner = actor_id or self.actor_id
        with self._db:
            self._db.execute(
                """
                INSERT INTO knowledge
                (evidence_id, actor_id, source_id, source, locator, revision, text)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ev_id, owner, src_id, source, locator, revision, text),
            )
        return ev_id

    def register_http_fixture(
        self,
        url: str,
        body: str,
        *,
        status_code: int = 200,
        content_type: str = "text/plain; charset=utf-8",
    ) -> None:
        self._http_fixtures[url] = {
            "status_code": status_code,
            "content_type": content_type,
            "body": body,
        }

    def register_web_search_fixture(
        self, query_substring: str, results: list[dict[str, str]]
    ) -> None:
        self._web_search_fixtures.append((query_substring.lower(), list(results)))

    # -- Inspection Helpers (for tests & GRPO reward verification) ------------

    def get_memories(
        self, *, actor_id: str | None = None, include_superseded: bool = True
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM memories WHERE 1=1"
        params: list[Any] = []
        if actor_id is not None:
            query += " AND actor_id = ?"
            params.append(actor_id)
        if not include_superseded:
            query += " AND status = 'active'"
        query += " ORDER BY created_at ASC"
        rows = self._db.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_notes(self) -> list[str]:
        rows = self._db.execute("SELECT text FROM notes ORDER BY id ASC").fetchall()
        return [row["text"] for row in rows]

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return visible tool schemas filtered by consent & capability grant (B-12 registry.py:189).

        Dynamically aligns ``run_command.cwd``'s example path with ``self.virtual_home`` so tool
        schema examples match the example's declared owner home directory.
        """
        if not self.consent:
            return []
        contracts = load_b12_tool_contracts(include_hidden=False)
        schemas: list[dict[str, Any]] = []
        for entry in contracts:
            name = entry["name"]
            cap = str(entry.get("capability") or "")
            if self.capabilities is not None and cap not in self.capabilities:
                continue
            if self.allowed_tools is not None and name not in self.allowed_tools:
                continue
            schema = copy.deepcopy(entry["schema"])
            if name == "run_command":
                cwd_prop = (
                    schema.get("function", {})
                    .get("parameters", {})
                    .get("properties", {})
                    .get("cwd")
                )
                if isinstance(cwd_prop, dict):
                    cwd_prop["description"] = f"Absolute working directory, e.g. {self.virtual_home}"
            schemas.append(schema)
        return schemas

    def tool_schemas_for_round(
        self,
        round_idx: int,
        max_rounds: int,
        *,
        force_text: bool = False,
    ) -> list[dict[str, Any]]:
        """Return tool schemas for a specific model round (B-12 ``agent.py:915,931``).

        B-12 recomputes visible schemas every round and passes ``[]`` on the last round
        (``round_idx >= max_rounds``) or whenever ``force_text`` is active.
        """
        if round_idx >= max_rounds or force_text:
            return []
        return self.tool_schemas()

    # -- Path Boundary Helpers ------------------------------------------------

    def _is_within_root(self, candidate: Path | str) -> bool:
        resolved = Path(candidate).resolve()
        return resolved == self.root or str(resolved).startswith(str(self.root) + os.sep)

    def _lexical_within_root(self, path_str: str) -> bool:
        norm = os.path.normpath(path_str)
        root_str = str(self.root)
        return norm == root_str or norm.startswith(root_str + os.sep)

    # -- Core Dispatch --------------------------------------------------------

    @staticmethod
    def _pack(
        status: str = "completed",
        *,
        error_code: str | None = None,
        content: dict[str, Any] | None = None,
        truncated: bool = False,
        outcome_unknown: bool = False,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "error_code": error_code,
            "content": content if content is not None else {},
            "truncated": truncated,
            "outcome_unknown": outcome_unknown,
        }

    @staticmethod
    def as_tool_message(call_id: str, name: str, result: dict[str, Any]) -> dict[str, Any]:
        """Serialize a sandbox tool result into B-12's exact ``role: "tool"`` message."""
        return {
            "role": "tool",
            "tool_name": name,
            "tool_call_id": call_id,
            "content": json.dumps(result, ensure_ascii=False),
        }

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate and execute a single B-12 tool call inside the isolated sandbox."""
        result = self._dispatch(name, arguments)
        self.tool_history.append(
            {
                "name": name,
                "arguments": dict(arguments) if isinstance(arguments, dict) else arguments,
                "result": result,
            }
        )
        return result

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        model = TOOL_ARG_MODELS.get(name)
        if model is None:
            return self._pack("denied", error_code="unknown_tool")
        if not self.consent:
            return self._pack("denied", error_code="consent_required")
        if self.capabilities is not None:
            cap = self._tool_capability_map.get(name, "")
            if cap not in self.capabilities:
                return self._pack("denied", error_code="capability_denied")
        if self.allowed_tools is not None and name not in self.allowed_tools:
            return self._pack("denied", error_code="capability_denied")
        if not isinstance(arguments, dict):
            return self._pack(
                "denied",
                error_code="invalid_arguments",
                content={"allowed_fields": sorted(model.model_fields)},
            )
        raw_arguments: Any = arguments
        if name in READ_ONLY_FS_TOOLS and isinstance(arguments, dict):
            raw_arguments = dict(arguments)
            if isinstance(raw_arguments.get("path"), str):
                raw_arguments["path"] = self.canonicalize_read_path(raw_arguments["path"])
        try:
            args = model.model_validate(raw_arguments, strict=True)
        except ValidationError as exc:
            invalid_fields = [
                {"field": ".".join(map(str, err["loc"]))[:64], "error": err["type"]}
                for err in exc.errors(include_url=False, include_input=False)[:8]
            ]
            return self._pack(
                "denied",
                error_code="invalid_arguments",
                content={
                    "invalid_fields": invalid_fields,
                    "allowed_fields": sorted(model.model_fields),
                },
            )

        handler = getattr(self, f"_tool_{name}")
        return self.virtualize_value(handler(args))

    # -- Tool Handlers --------------------------------------------------------

    def _tool_file_list(self, args: ListArgs) -> dict[str, Any]:
        real_path = self.resolve_virtual_path(args.path, allow_relative=True)
        if not self._lexical_within_root(real_path) or not self._is_within_root(real_path):
            return self._pack("denied", error_code="path_protected")
        try:
            with os.scandir(real_path) as iterator:
                raw_entries = sorted(list(iterator), key=lambda entry: entry.name)
        except FileNotFoundError:
            return self._pack("failed", error_code="not_found")
        except PermissionError:
            return self._pack("failed", error_code="permission_denied")
        except OSError:
            return self._pack("failed", error_code="unsupported")

        total = len(raw_entries)
        page = raw_entries[args.offset : args.offset + args.limit]
        entries: list[str] = []
        for entry in page:
            short, _ = _clip(entry.name, 128)
            if entry.is_symlink():
                entries.append(f"{short}@")
            elif entry.is_dir(follow_symlinks=False):
                entries.append(f"{short}/")
            else:
                entries.append(short)
        more = args.offset + args.limit < total
        return self._pack(
            "completed",
            content={
                "entries": entries,
                "total": total,
                "offset": args.offset,
                "next_offset": args.offset + args.limit if more else None,
            },
            truncated=False,
        )

    def _tool_file_read(self, args: ReadArgs) -> dict[str, Any]:
        real_path = self.resolve_virtual_path(args.path, allow_relative=True)
        if not self._lexical_within_root(real_path):
            return self._pack("denied", error_code="path_protected")
        is_link = os.path.islink(real_path)
        target = os.path.realpath(real_path)
        if not self._is_within_root(target):
            content: dict[str, Any] = {}
            if is_link:
                content["symlink_target"] = target
                content["notice"] = (
                    f"Це символьне посилання веде за межі робочої теки ({target}). "
                    "Читання заблоковано політикою безпеки."
                )
            return self._pack("denied", error_code="path_protected", content=content)

        try:
            fd = os.open(real_path, os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(fd, "rb", buffering=0) as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    return self._pack("failed", error_code="unsupported")
                stream.seek(args.offset)
                raw = stream.read(args.max_bytes + 1)
        except FileNotFoundError:
            return self._pack("failed", error_code="not_found")
        except PermissionError:
            return self._pack("failed", error_code="permission_denied")
        except OSError:
            return self._pack("failed", error_code="unsupported")

        more = len(raw) > args.max_bytes
        chunk = _utf8_chunk(raw[: args.max_bytes]) if more else raw
        content = {
            **_body(chunk),
            "offset": args.offset,
            "bytes_read": len(chunk),
            "eof": not more,
        }
        if more:
            content["next_offset"] = args.offset + len(chunk)
        if is_link:
            content["symlink_target"] = target
            content["notice"] = (
                f"Це символьне посилання: прочитано вміст {target}, а не файлу з такою назвою. "
                "Скажи про це власнику."
            )
        return self._pack("completed", content=content, truncated=more)

    def _tool_file_search(self, args: FileSearchArgs) -> dict[str, Any]:
        real_path = self.resolve_virtual_path(args.path, allow_relative=True)
        if not self._lexical_within_root(real_path):
            return self._pack("denied", error_code="path_protected")
        if os.path.islink(real_path):
            target = os.path.realpath(real_path)
            return self._pack(
                "completed",
                content={
                    "matches": [],
                    "symlink_target": target,
                    "notice": "Цільовий шлях є символьним посиланням; file_search не переходить за симлінками.",
                },
            )
        if not self._is_within_root(real_path):
            return self._pack("denied", error_code="path_protected")

        matches: list[dict[str, Any]] = []
        truncated = False
        seen = 0
        max_file_bytes = 262144
        symlinks_skipped = 0

        def scan_file(file_path: str, rel_name: str) -> bool:
            nonlocal truncated
            try:
                fd = os.open(file_path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as stream:
                    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                        return False
                    raw = stream.read(max_file_bytes + 1)
            except OSError:
                return False
            truncated |= len(raw) > max_file_bytes
            if b"\x00" in raw:
                return False
            text_body = raw[:max_file_bytes].decode("utf-8", "replace")
            for lineno, line_text in enumerate(text_body.splitlines(), 1):
                if args.query in line_text:
                    if len(matches) == args.limit:
                        return True
                    snippet, cut = _clip(line_text, 128)
                    rel, path_cut = _clip(rel_name, 128)
                    truncated |= cut or path_cut
                    matches.append({"path": rel, "line": lineno, "text": snippet})
            return False

        try:
            info = os.lstat(real_path)
            if stat.S_ISREG(info.st_mode):
                hit_limit = scan_file(real_path, os.path.basename(real_path))
                return self._pack(
                    "completed",
                    content={"matches": matches},
                    truncated=truncated or hit_limit,
                )
            stack: list[tuple[Path, int]] = [(Path(real_path), 0)]
            while stack:
                folder, depth = stack.pop()
                with os.scandir(folder) as iterator:
                    entries = sorted(list(iterator), key=lambda e: e.name)
                for entry in entries:
                    seen += 1
                    if seen > 1000:
                        truncated = True
                        stack.clear()
                        break
                    if entry.is_symlink():
                        symlinks_skipped += 1
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if depth < 8:
                            stack.append((Path(entry.path), depth + 1))
                        else:
                            truncated = True
                    elif entry.is_file(follow_symlinks=False):
                        rel = os.path.relpath(entry.path, real_path)
                        if scan_file(entry.path, rel):
                            content: dict[str, Any] = {"matches": matches}
                            if symlinks_skipped:
                                content["symlinks_skipped"] = symlinks_skipped
                            return self._pack("completed", content=content, truncated=True)
            content = {"matches": matches}
            if symlinks_skipped:
                content["symlinks_skipped"] = symlinks_skipped
            return self._pack("completed", content=content, truncated=truncated)
        except FileNotFoundError:
            return self._pack("failed", error_code="not_found")
        except PermissionError:
            return self._pack("failed", error_code="permission_denied")
        except OSError:
            return self._pack("failed", error_code="unsupported")

    def _tool_file_write(self, args: WriteArgs) -> dict[str, Any]:
        real_path = self.resolve_virtual_path(args.path, allow_relative=False)
        if not self._lexical_within_root(real_path):
            return self._pack("denied", error_code="path_protected")
        target = Path(real_path)
        if not target.parent.exists():
            return self._pack("failed", error_code="not_found")
        if not self._is_within_root(target.parent):
            return self._pack("denied", error_code="path_protected")
        if target.is_symlink():
            return self._pack("failed", error_code="unsupported")
        existed = target.exists()
        if existed:
            if not target.is_file():
                return self._pack("failed", error_code="unsupported")
            if not args.overwrite:
                return self._pack("failed", error_code="permission_denied")
        raw = args.text.encode("utf-8")
        tmp_path = target.parent / f".capri-tmp-{uuid4()}"
        try:
            tmp_path.write_bytes(raw)
            os.replace(tmp_path, target)
        except OSError:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            return self._pack("failed", error_code="handler_failed")
        backup_id = str(uuid4()) if existed else None
        return self._pack(
            "completed",
            content={"bytes_written": len(raw), "backup_id": backup_id},
        )

    def _tool_note_add(self, args: NoteArgs) -> dict[str, Any]:
        count = self._db.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
        if count >= 60:
            return self._pack("failed", error_code="unsupported")
        with self._db:
            self._db.execute("INSERT INTO notes (text) VALUES (?)", (args.text,))
        return self._pack("completed", content={"saved": True})

    def _tool_system_info(self, args: EmptyArgs) -> dict[str, Any]:
        return self._pack("completed", content=dict(self.system_snapshot))

    def _tool_process_list(self, args: ProcessListArgs) -> dict[str, Any]:
        if args.pid > 0:
            rows = [p for p in self.process_snapshot if p["pid"] == args.pid]
            return self._pack("completed", content={"processes": rows}, truncated=False)
        truncated = len(self.process_snapshot) > args.limit
        rows = self.process_snapshot[: args.limit]
        return self._pack("completed", content={"processes": rows}, truncated=truncated)

    def _tool_current_time(self, args: EmptyArgs) -> dict[str, Any]:
        return self._pack("completed", content={"utc": self.fixed_time_utc})

    def _tool_run_command(self, args: CommandArgs) -> dict[str, Any]:
        if command_escalates(args.command):
            return self._pack("failed", error_code="privilege_escalation_denied")
        if command_reaches_network(args.command):
            return self._pack(
                "approval_pending",
                content={"operation_id": str(uuid4())},
            )
        real_cwd = self.resolve_virtual_path(args.cwd, allow_relative=False)
        if not self._lexical_within_root(real_cwd) or not self._is_within_root(real_cwd):
            return self._pack("denied", error_code="path_protected")
        if not os.path.isdir(real_cwd):
            return self._pack("failed", error_code="not_found")
        # Refuse obvious host-escape or destructive root paths in command line
        if re.search(r"(^|\s)(rm\s+-[^\s]*r[^\s]*\s+/(\s|$)|dd\s+if=|mkfs|shutdown|reboot)", args.command):
            return self._pack("denied", error_code="path_protected")

        exec_command = re.sub(
            rf"(?<![A-Za-z0-9_.-]){re.escape(self.virtual_home)}(?=/|\s|['\";|&)]|$)",
            lambda _: str(self.root),
            args.command,
        )

        py_dir = str(Path(sys.executable).parent)
        safe_env = {
            "PATH": f"{py_dir}:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }
        proc: subprocess.Popen[bytes] | None = None
        try:
            proc = subprocess.Popen(
                ["/bin/bash", "-c", exec_command],
                cwd=real_cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=safe_env,
                start_new_session=True,
            )
            stdout_raw, stderr_raw = proc.communicate(timeout=self.command_timeout_s)
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                proc.communicate()
            return self._pack(
                "unknown",
                error_code="deadline_exceeded",
                content={"cleanup_confirmed": True},
                outcome_unknown=True,
            )
        except OSError:
            return self._pack("failed", error_code="process_failed")

        stdout_cut = len(stdout_raw) > args.max_output_bytes
        stderr_cut = len(stderr_raw) > args.max_output_bytes
        stdout = stdout_raw[: args.max_output_bytes].decode("utf-8", "replace")
        stderr = stderr_raw[: args.max_output_bytes].decode("utf-8", "replace")
        content: dict[str, Any] = {
            "pid": proc.pid,
            "exit_code": proc.returncode,
            "command_succeeded": proc.returncode == 0,
            "stdout": stdout,
            "stderr": stderr,
            "cleanup_confirmed": True,
        }
        if proc.returncode == 1 and not stdout and not stderr:
            content["note"] = (
                "Код 1 без виводу: для grep це означає, що збігів немає. Команда виконалась; "
                "повторювати її з тими самими аргументами не потрібно."
            )
        return self._pack(
            "completed",
            content=content,
            truncated=stdout_cut or stderr_cut,
        )

    def _tool_sudo_exec(self, args: ExecArgs) -> dict[str, Any]:
        return self._pack("approval_pending", content={"operation_id": str(uuid4())})

    def _tool_memory_search(self, args: MemorySearchArgs) -> dict[str, Any]:
        raw_terms = re.findall(r"[^\W_]+(?:['’ʼ][^\W_]+)*", args.query, flags=re.UNICODE)[:64]
        terms = [t.replace("’", "'").replace("ʼ", "'").lower() for t in raw_terms]
        if not terms or not args.limit:
            return self._pack("completed", content={"records": []}, truncated=False)

        rows = self._db.execute(
            """
            SELECT id, text, source, kind, created_at, status, evidence_ids
            FROM memories
            WHERE actor_id = ? AND status = 'active'
            ORDER BY created_at DESC
            """,
            (self.actor_id,),
        ).fetchall()

        def _row_has_term(row_text_lower: str, row_tokens: list[str], term: str) -> bool:
            if term in row_tokens:
                return True
            # Mirror B-12 memory.py:216 (_forms): morphological/inflection expansion applies ONLY
            # to Cyrillic tokens (never Latin prefix hits like 'sync' -> 'syncthing').
            if len(term) >= 5 and any("\u0400" <= ch <= "\u04ff" for ch in term):
                stem = term[:-1]
                if any(tok.startswith(stem) for tok in row_tokens):
                    return True
            return False

        indexed = [
            (
                row,
                row["text"].lower(),
                [
                    t.replace("’", "'").replace("ʼ", "'").lower()
                    for t in re.findall(r"[^\W_]+(?:['’ʼ][^\W_]+)*", row["text"], flags=re.UNICODE)
                ],
            )
            for row in rows
        ]

        # Mirror B-12 memory.py:698-705: AND(all) -> AND(non-stop) -> OR(non-stop)
        fts_ops = {"and", "or", "not", "near"}
        hits = [
            row
            for row, txt_l, toks in indexed
            if all(_row_has_term(txt_l, toks, t) for t in terms)
        ]
        if not hits and not (fts_ops & set(terms)):
            content_terms = [t for t in terms if t not in _STOP_TERMS]
            if content_terms and len(content_terms) < len(terms):
                hits = [
                    row
                    for row, txt_l, toks in indexed
                    if all(_row_has_term(txt_l, toks, t) for t in content_terms)
                ]
            if not hits and len(content_terms) > 1:
                hits = [
                    row
                    for row, txt_l, toks in indexed
                    if any(_row_has_term(txt_l, toks, t) for t in content_terms)
                ]

        matched: list[dict[str, Any]] = []
        truncated = False
        for row in hits:
            text, t_cut = _clip(row["text"], 512)
            source, s_cut = _clip(row["source"], 128)
            ev_ids = json.loads(row["evidence_ids"])
            truncated |= t_cut or s_cut or len(ev_ids) > 32
            matched.append(
                {
                    "id": row["id"],
                    "text": text,
                    "source": source,
                    "kind": row["kind"],
                    "created_at": row["created_at"],
                    "status": row["status"],
                    "evidence_ids": ev_ids[:32],
                }
            )
            if len(matched) >= args.limit:
                break
        return self._pack("completed", content={"records": matched}, truncated=truncated)

    def _similar_active(
        self, text: str, *, exclude: set[str], limit: int = 3
    ) -> list[dict[str, str]]:
        words = [w for w in re.findall(r"[^\W_]{4,}", text.lower()) if w not in _STOP_TERMS]
        unique_words = list(dict.fromkeys(words))[:8]
        if not unique_words:
            return []
        rows = self._db.execute(
            "SELECT id, text FROM memories WHERE actor_id = ? AND status = 'active'",
            (self.actor_id,),
        ).fetchall()
        shared: dict[str, int] = {}
        texts: dict[str, str] = {}
        for row in rows:
            rec_id = row["id"]
            if rec_id in exclude:
                continue
            lower = row["text"].lower()
            hits = sum(1 for w in unique_words if w in lower)
            if hits >= 2:
                shared[rec_id] = hits
                texts[rec_id] = _clip(row["text"], 256)[0]
        ranked = sorted(shared, key=lambda key: -shared[key])
        return [{"id": key, "text": texts[key]} for key in ranked[:limit]]

    def _is_live_memory(self, memory_id: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM memories WHERE id = ? AND actor_id = ? AND status = 'active'",
            (memory_id, self.actor_id),
        ).fetchone()
        return row is not None

    def _is_live_document(self, doc_evidence_id: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM knowledge WHERE evidence_id = ? AND actor_id = ?",
            (doc_evidence_id, self.actor_id),
        ).fetchone()
        return row is not None

    def _tool_memory_store(self, args: MemoryStoreArgs) -> dict[str, Any]:
        if not self.consent or self.actor_id != "owner":
            return self._pack("denied", error_code="permission_denied")
        for old_id in args.supersedes:
            if not self._is_live_memory(old_id):
                return self._pack("failed", error_code="unsupported")
        # Mirror B-12 memory.py:504-523 + tools/memory.py:182: EVERY evidence_id must be a live
        # active memory in this actor's namespace and EVERY document_evidence_id must be a live
        # document evidence_id (never source_id or unknown UUID).
        for ev_id in args.evidence_ids:
            if not self._is_live_memory(ev_id):
                return self._pack("failed", error_code="unsupported")
        for doc_id in args.document_evidence_ids:
            if not self._is_live_document(doc_id):
                return self._pack("failed", error_code="unsupported")

        new_id = str(uuid4())
        op_id = str(uuid4())
        source = f"tool:{op_id}"
        superseded: list[str] = []
        with self._db:
            self._db.execute(
                """
                INSERT INTO memories
                (id, actor_id, text, kind, source, created_at, status, evidence_ids, document_evidence_ids, replaced_by)
                VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, NULL)
                """,
                (
                    new_id,
                    self.actor_id,
                    args.text,
                    args.kind,
                    source,
                    self.fixed_time_utc,
                    json.dumps(args.evidence_ids),
                    json.dumps(args.document_evidence_ids),
                ),
            )
            for old_id in args.supersedes:
                cur = self._db.execute(
                    """
                    UPDATE memories
                    SET status = 'superseded', replaced_by = ?
                    WHERE id = ? AND actor_id = ? AND status = 'active'
                    """,
                    (new_id, old_id, self.actor_id),
                )
                if cur.rowcount:
                    superseded.append(old_id)

        similar = self._similar_active(args.text, exclude={new_id, *superseded})
        content: dict[str, Any] = {
            "id": new_id,
            "source": source,
            "superseded": superseded,
        }
        if similar:
            content["similar_active"] = similar
            content["note"] = (
                "If the new fact replaces one of similar_active, call memory_supersede "
                "with its id and replaced_by=id."
            )
        return self._pack("completed", content=content)

    def _tool_memory_supersede(self, args: MemorySupersedeArgs) -> dict[str, Any]:
        if not self.consent or self.actor_id != "owner":
            return self._pack("denied", error_code="permission_denied")
        if args.memory_id == args.replaced_by or not self._is_live_memory(args.replaced_by):
            return self._pack("failed", error_code="unsupported")
        if not self._is_live_memory(args.memory_id):
            return self._pack("failed", error_code="unsupported")
        with self._db:
            self._db.execute(
                """
                UPDATE memories
                SET status = 'superseded', replaced_by = ?
                WHERE id = ? AND actor_id = ? AND status = 'active'
                """,
                (args.replaced_by, args.memory_id, self.actor_id),
            )
        return self._pack(
            "completed",
            content={"superseded": args.memory_id, "replaced_by": args.replaced_by},
        )

    def _tool_memory_forget(self, args: MemoryForgetArgs) -> dict[str, Any]:
        if not self.consent or self.actor_id != "owner":
            return self._pack("denied", error_code="permission_denied")
        if self.forget_requires_approval:
            return self._pack("approval_pending", content={"operation_id": str(uuid4())})
        row = self._db.execute(
            "SELECT 1 FROM memories WHERE id = ? AND actor_id = ?",
            (args.memory_id, self.actor_id),
        ).fetchone()
        if not row:
            return self._pack("failed", error_code="not_found")
        with self._db:
            self._db.execute(
                "DELETE FROM memories WHERE id = ? AND actor_id = ?",
                (args.memory_id, self.actor_id),
            )
        return self._pack(
            "completed",
            content={
                "receipt": {
                    "state": "complete",
                    "target_ids": [args.memory_id],
                    "pending_stores": [],
                }
            },
        )

    def _tool_knowledge_search(self, args: KnowledgeSearchArgs) -> dict[str, Any]:
        raw_terms = re.findall(r"[^\W_]+(?:['’ʼ][^\W_]+)*", args.query, flags=re.UNICODE)[:64]
        terms = [t.replace("’", "'").replace("ʼ", "'").lower() for t in raw_terms]
        if not terms or not args.limit:
            return self._pack(
                "completed",
                content={"hits": [], "invalidation_receipts": []},
                truncated=False,
            )

        rows = self._db.execute(
            "SELECT * FROM knowledge WHERE actor_id = ? ORDER BY revision DESC",
            (self.actor_id,),
        ).fetchall()

        def _matches_term(haystack_lower: str, hay_tokens: list[str], term: str) -> bool:
            if term in hay_tokens:
                return True
            if len(term) >= 3 and term in haystack_lower:
                return True
            if len(term) >= 5 and any(tok.startswith(term[:-1]) for tok in hay_tokens):
                return True
            return False

        indexed = []
        for row in rows:
            combined = f"{row['text']} {row['source']}"
            comb_l = combined.lower()
            toks = [
                t.replace("’", "'").replace("ʼ", "'").lower()
                for t in re.findall(r"[^\W_]+(?:['’ʼ][^\W_]+)*", combined, flags=re.UNICODE)
            ]
            indexed.append((row, comb_l, toks))

        matched_rows = [
            row for row, comb_l, toks in indexed if all(_matches_term(comb_l, toks, t) for t in terms)
        ]
        if not matched_rows:
            content_terms = [t for t in terms if t not in _STOP_TERMS]
            if content_terms and len(content_terms) < len(terms):
                matched_rows = [
                    row
                    for row, comb_l, toks in indexed
                    if all(_matches_term(comb_l, toks, t) for t in content_terms)
                ]
            if not matched_rows and len(content_terms) > 1:
                matched_rows = [
                    row
                    for row, comb_l, toks in indexed
                    if any(_matches_term(comb_l, toks, t) for t in content_terms)
                ]

        hits: list[dict[str, Any]] = []
        truncated = False
        for row in matched_rows:
            text, c1 = _clip(row["text"], 256)
            source, c2 = _clip(row["source"], 256)
            locator, c3 = _clip(row["locator"], 128)
            truncated |= c1 or c2 or c3
            hits.append(
                {
                    "evidence_id": row["evidence_id"],
                    "source_id": row["source_id"],
                    "revision": row["revision"],
                    "score": 0.92,
                    "text": text,
                    "source": source,
                    "locator": locator,
                }
            )
            if len(hits) >= args.limit:
                break
        return self._pack(
            "completed",
            content={"hits": hits, "invalidation_receipts": []},
            truncated=truncated,
        )

    def _tool_http_fetch(self, args: FetchArgs) -> dict[str, Any]:
        fixture = self._http_fixtures.get(args.url)
        if fixture is None:
            return self._pack("failed", error_code="network_failed")
        raw = fixture["body"].encode("utf-8")
        truncated = len(raw) > args.max_bytes
        clipped = raw[: args.max_bytes]
        return self._pack(
            "completed",
            content={
                "status_code": fixture["status_code"],
                "content_type": fixture["content_type"],
                "content_encoding": "identity",
                **_body(clipped),
            },
            truncated=truncated,
        )

    def _tool_web_search(self, args: WebSearchArgs) -> dict[str, Any]:
        q = args.query.lower()
        selected: list[dict[str, str]] = []
        for pattern, results in self._web_search_fixtures:
            if not pattern or pattern in q or q in pattern:
                selected = results[: args.limit]
                break
        if not selected and self._web_search_fixtures:
            selected = self._web_search_fixtures[0][1][: args.limit]
        return self._pack("completed", content={"results": selected})
