#!/usr/bin/env python3
"""Import a fine-tuned Gemma 4 E4B GGUF + tokenizer bundle into local Ollama
and write a calibrated B-12 ModelProfile JSON.

Usage:
    python scripts/import_to_ollama.py \
        --gguf /path/or/gs://bucket/capri-gemma4-e4b-Q4_K_M.gguf \
        --tokenizer-dir /path/or/gs://bucket/tokenizer \
        --tag q4km

Supports ``--dry-run`` for offline validation without invoking gcloud or Ollama.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEPLOY_DIR = REPO_ROOT / "deploy"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL_BASENAME = "capri-gemma4-e4b"
DEFAULT_TAG = "q4km"
DEFAULT_SAFETY_TOKENS = 16

REQUIRED_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)

ALLOWED_INLINE_REASONING: tuple[list[list[str]], ...] = (
    [],
    [["<think>", "</think>"]],
)

CHANNEL_LEAK_MARKERS: tuple[str, ...] = (
    "<|channel>",
    "<channel|>",
    "<|thought>",
    "<thought|>",
    "<think>",
    "</think>",
)

SHA256_RE = re.compile(r"^[a-f0-9]{64}$")

FORBIDDEN_MODELFILE_DIRECTIVES: tuple[str, ...] = (
    "RENDERER",
    "PARSER",
    "TEMPLATE",
)

SMOKE_TIME_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "current_time",
        "description": "Read current UTC time",
        "parameters": {
            "additionalProperties": False,
            "properties": {},
            "title": "EmptyArgs",
            "type": "object",
        },
    },
}


def sha256_bytes(data: bytes) -> str:
    """Return lowercase 64-char hex SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file by streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_loopback_ollama_url(url: str) -> str:
    """Enforce that Ollama URL points strictly to a local loopback address (never remote)."""
    raw = str(url or "").strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Ollama URL must use http/https loopback endpoint, got scheme {parsed.scheme!r} ({url!r})"
        )
    if parsed.username or parsed.password:
        raise ValueError(f"Ollama loopback URL must not contain credentials: {url!r}")
    host = parsed.hostname
    if not host:
        raise ValueError(f"Ollama URL missing loopback hostname: {url!r}")
    if host.lower() != "localhost":
        try:
            ip = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError(
                f"Refusing non-loopback Ollama host {host!r} (only localhost/127.0.0.0/8/::1 allowed)"
            ) from exc
        if not ip.is_loopback:
            raise ValueError(
                f"Refusing non-loopback Ollama IP {host!r} (only loopback addresses allowed)"
            )
    return raw


def detect_channel_leaks(text: str) -> list[str]:
    """Return any Gemma 4 / reasoning channel markers leaked into model output."""
    if not text:
        return []
    return [marker for marker in CHANNEL_LEAK_MARKERS if marker in text]


def normalize_model_name(model_name: str, tag: str = DEFAULT_TAG) -> str:
    """Resolve Ollama model name, appending ``:latest`` when no tag is present.

    Ollama's ``/api/tags`` always reports untagged models as ``<name>:latest``,
    and B-12's ``_check_deployment`` requires an exact name match.
    """
    raw = (
        model_name.strip()
        if model_name and model_name.strip()
        else f"{DEFAULT_MODEL_BASENAME}:{tag}"
    )
    if ":" not in raw.rsplit("/", 1)[-1]:
        return f"{raw}:latest"
    return raw


def count_local_prompt_tokens(
    tokenizer_dir: Path,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Render messages + tools via local Gemma 4 chat template and count tokens.

    Mirrors ``b12.model_profile.ModelProfile.count`` (``add_generation_prompt=True``,
    ``enable_thinking=False``, ``conversational_mode=False``, ``add_special_tokens=False``)
    so ``prompt_eval_count <= local_rendered_count`` validates B-12's admission invariant.
    """
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    tok_dir = Path(tokenizer_dir)
    for name in REQUIRED_TOKENIZER_FILES:
        if not (tok_dir / name).is_file():
            raise FileNotFoundError(f"missing required tokenizer asset: {tok_dir / name}")

    tokenizer = Tokenizer.from_str((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    cfg = json.loads((tok_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    special_tokens = {key: cfg[key] for key in ("bos_token", "eos_token")}

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(message: str) -> None:
        raise ValueError(f"chat_template rejected input: {message}")

    env.globals["raise_exception"] = raise_exception
    template = env.from_string((tok_dir / "chat_template.jinja").read_text(encoding="utf-8"))
    rendered = template.render(
        messages=list(messages),
        tools=list(tools) if tools else [],
        add_generation_prompt=True,
        enable_thinking=False,
        conversational_mode=False,
        **special_tokens,
    )
    return len(tokenizer.encode(rendered, add_special_tokens=False).ids)


def build_modelfile(
    gguf_path: Path | str,
    *,
    num_ctx: int = 8192,
    num_predict: int = 1024,
    draft_num_predict: int = 0,
    temperature: float = 0.0,
    top_p: float = 1.0,
    stops: list[str] | tuple[str, ...] | None = None,
) -> str:
    """Generate an Ollama Modelfile matching Gemma 4 & B-12 expectations.

    Preserves Ollama's native Gemma 4 renderer, parser, and template by never
    emitting RENDERER, PARSER, or TEMPLATE overrides.
    """
    gguf_str = str(gguf_path)
    if not gguf_str.strip():
        raise ValueError("gguf_path must be non-empty")
    if "\n" in gguf_str or "\r" in gguf_str:
        raise ValueError("gguf_path must not contain newlines")
    if num_ctx <= 0 or num_predict <= 0 or num_predict >= num_ctx:
        raise ValueError("require 0 < num_predict < num_ctx")

    lines = [
        f"FROM {gguf_str}",
        f"PARAMETER num_ctx {num_ctx}",
        f"PARAMETER num_predict {num_predict}",
        f"PARAMETER draft_num_predict {draft_num_predict}",
        f"PARAMETER temperature {temperature}",
        f"PARAMETER top_p {top_p}",
    ]
    for tok in stops or ():
        if "\n" in tok or "\r" in tok:
            raise ValueError(f"Modelfile stop token must not contain newlines: {tok!r}")
        lines.append(f'PARAMETER stop "{tok}"')
    modelfile = "\n".join(lines) + "\n"
    for line in lines:
        directive = line.split()[0].upper()
        if directive in FORBIDDEN_MODELFILE_DIRECTIVES:
            raise RuntimeError(f"forbidden directive in Modelfile: {directive}")
    return modelfile


def hash_tokenizer_assets(tokenizer_dir: Path) -> dict[str, str]:
    """Read and SHA-256 hash the exact 3 tokenizer assets required by B-12."""
    if not tokenizer_dir.is_dir():
        raise FileNotFoundError(f"tokenizer directory does not exist: {tokenizer_dir}")

    hashes: dict[str, str] = {}
    for name in REQUIRED_TOKENIZER_FILES:
        asset_path = tokenizer_dir / name
        if not asset_path.is_file():
            raise FileNotFoundError(f"missing required tokenizer asset: {asset_path}")
        raw = asset_path.read_bytes()
        if name == "tokenizer_config.json":
            cfg = json.loads(raw.decode("utf-8"))
            for key in ("bos_token", "eos_token"):
                if key not in cfg:
                    raise ValueError(f"tokenizer_config.json missing required key: {key}")
        hashes[name] = sha256_bytes(raw)
    return hashes


def build_profile_dict(
    *,
    model: str,
    revision: str,
    server_version: str,
    manifest_digest: str,
    native_template: str | None = None,
    native_template_sha256: str | None = None,
    tokenizer_dir: Path | None = None,
    file_hashes: dict[str, str] | None = None,
    safety_tokens: int = DEFAULT_SAFETY_TOKENS,
    inline_reasoning: list[list[str]] | None = None,
) -> dict[str, Any]:
    """Construct a B-12 ProfileSpec-compliant dictionary.

    Matches every invariant enforced by ``b12.model_profile.ProfileSpec`` and
    ``b12.model_profile.ModelProfile``.
    """
    if not model or not model.strip() or any(c.isspace() for c in model):
        raise ValueError("model must be a nonblank identifier without whitespace")
    if not revision or not revision.strip():
        raise ValueError("revision must be non-empty")
    if not server_version or not server_version.strip():
        raise ValueError("server_version must be non-empty")
    if not SHA256_RE.fullmatch(manifest_digest):
        raise ValueError(f"manifest_digest must be 64 lowercase hex chars, got {manifest_digest!r}")

    if native_template_sha256 is None:
        if native_template is None:
            raise ValueError("either native_template or native_template_sha256 is required")
        native_template_sha256 = sha256_bytes(native_template.encode("utf-8"))
    if not SHA256_RE.fullmatch(native_template_sha256):
        raise ValueError(
            f"native_template_sha256 must be 64 lowercase hex chars, got {native_template_sha256!r}"
        )

    if file_hashes is None:
        if tokenizer_dir is None:
            raise ValueError("either tokenizer_dir or file_hashes is required")
        file_hashes = hash_tokenizer_assets(tokenizer_dir)

    if set(file_hashes.keys()) != set(REQUIRED_TOKENIZER_FILES):
        raise ValueError(
            f"files keys must be exactly {set(REQUIRED_TOKENIZER_FILES)}, got {set(file_hashes.keys())}"
        )
    for name, digest in file_hashes.items():
        if not SHA256_RE.fullmatch(digest):
            raise ValueError(f"invalid SHA-256 for {name}: {digest!r}")

    if not isinstance(safety_tokens, int) or isinstance(safety_tokens, bool) or not (0 <= safety_tokens <= 1024):
        raise ValueError(f"safety_tokens must be an int in [0, 1024], got {safety_tokens!r}")

    reasoning = [] if inline_reasoning is None else inline_reasoning
    if reasoning not in ALLOWED_INLINE_REASONING:
        raise ValueError(
            f"inline_reasoning must be [] or [['<think>', '</think>']], got {reasoning!r}"
        )

    return {
        "renderer": "hf-jinja-v1",
        "revision": revision,
        "model": model,
        "server_version": server_version,
        "manifest_digest": manifest_digest,
        "native_template_sha256": native_template_sha256,
        "files": {name: file_hashes[name] for name in REQUIRED_TOKENIZER_FILES},
        "safety_tokens": safety_tokens,
        "inline_reasoning": reasoning,
    }


def fetch_ollama_metadata(
    ollama_url: str,
    model: str,
    *,
    client: httpx.Client | None = None,
    timeout_s: float = 15.0,
) -> dict[str, str]:
    """Query Ollama /api/version, /api/tags, and /api/show for B-12 calibration fields."""
    base = ollama_url.rstrip("/")
    owns_client = client is None
    http = client or httpx.Client(base_url=base, timeout=timeout_s)
    try:
        version_resp = http.get(f"{base}/api/version")
        version_resp.raise_for_status()
        server_version = version_resp.json()["version"]

        tags_resp = http.get(f"{base}/api/tags")
        tags_resp.raise_for_status()
        models = tags_resp.json().get("models", [])
        matches = [m for m in models if isinstance(m, dict) and m.get("name") == model]
        if len(matches) != 1 or not isinstance(matches[0].get("digest"), str):
            raise RuntimeError(
                f"expected exactly one /api/tags entry for {model!r}, found {len(matches)}"
            )
        manifest_digest = matches[0]["digest"]

        show_resp = http.post(f"{base}/api/show", json={"model": model})
        show_resp.raise_for_status()
        show_data = show_resp.json()
        template = show_data.get("template")
        if not isinstance(template, str) or not template:
            raise RuntimeError(f"/api/show did not return a native template for {model!r}")
        native_template_sha256 = sha256_bytes(template.encode("utf-8"))

        return {
            "server_version": server_version,
            "manifest_digest": manifest_digest,
            "native_template_sha256": native_template_sha256,
        }
    finally:
        if owns_client:
            http.close()


def run_smoke_tests(
    ollama_url: str,
    model: str,
    *,
    tokenizer_dir: Path | None = None,
    client: httpx.Client | None = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run B-12 protocol smoke tests against the imported Ollama model.

    Verifies:
    1. Basic chat with ``think: False`` returns non-empty text with zero channel leaks.
    2. Tool-calling turn invokes ``current_time`` cleanly with zero channel leaks.
    3. When ``tokenizer_dir`` is provided, verifies B-12's critical context calibration
       invariant ``prompt_eval_count <= local_rendered_count`` on both requests so
       ``ModelError("context_mismatch")`` is caught immediately at import time.
    """
    base = ollama_url.rstrip("/")
    owns_client = client is None
    http = client or httpx.Client(base_url=base, timeout=timeout_s)
    common_options = {
        "num_ctx": 8192,
        "num_predict": 1024,
        "draft_num_predict": 0,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
    }
    try:
        # 1. Plain chat + zero <|channel> leak check
        chat_payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "Ти — Capri. Відповідай стисло українською."},
                {"role": "user", "content": "Привіт! Скажи одне коротке речення."},
            ],
            "stream": False,
            "think": False,
            "options": common_options,
        }
        chat_resp = http.post(f"{base}/api/chat", json=chat_payload)
        chat_resp.raise_for_status()
        chat_body = chat_resp.json()
        chat_msg = chat_body.get("message") or {}
        chat_content = str(chat_msg.get("content") or "")
        chat_leaks = detect_channel_leaks(chat_content)
        chat_has_cyrillic = any("\u0400" <= c <= "\u04ff" for c in chat_content)
        chat_ok = bool(chat_content.strip()) and chat_has_cyrillic and not chat_leaks

        # 2. Tool call test + zero <|channel> leak check
        tool_payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "Ти — Capri. Використовуй доступні інструменти, коли потрібні точні дані.",
                },
                {
                    "role": "user",
                    "content": "Котра зараз година в UTC? Виклич інструмент current_time.",
                },
            ],
            "tools": [SMOKE_TIME_TOOL],
            "stream": False,
            "think": False,
            "options": common_options,
        }
        tool_resp = http.post(f"{base}/api/chat", json=tool_payload)
        tool_resp.raise_for_status()
        tool_body = tool_resp.json()
        tool_msg = tool_body.get("message") or {}
        tool_content = str(tool_msg.get("content") or "")
        tool_calls = tool_msg.get("tool_calls") or []
        called_names = [
            tc.get("function", {}).get("name")
            for tc in tool_calls
            if isinstance(tc, dict)
        ]
        tool_args_ok = (
            len(tool_calls) == 1
            and isinstance(tool_calls[0], dict)
            and isinstance(tool_calls[0].get("function"), dict)
            and tool_calls[0]["function"].get("name") == "current_time"
            and tool_calls[0]["function"].get("arguments", {}) == {}
        )
        tool_leaks = detect_channel_leaks(tool_content)
        tool_ok = tool_args_ok and not tool_leaks

        # 3. B-12 prompt token calibration check: prompt_eval_count <= local_rendered_count
        if tokenizer_dir is not None:
            chat_local_count = count_local_prompt_tokens(
                tokenizer_dir, chat_payload["messages"], []
            )
            tool_local_count = count_local_prompt_tokens(
                tokenizer_dir, tool_payload["messages"], [SMOKE_TIME_TOOL]
            )

            def _check_cal(body: dict[str, Any], local_count: int) -> dict[str, Any]:
                provider_count = body.get("prompt_eval_count")
                valid_int = (
                    isinstance(provider_count, int)
                    and not isinstance(provider_count, bool)
                    and provider_count >= 0
                )
                ok = valid_int and provider_count <= local_count
                error: str | None = None
                if not valid_int:
                    error = f"missing_or_invalid_prompt_eval_count: {provider_count!r}"
                elif provider_count > local_count:
                    error = (
                        f"context_mismatch: prompt_eval_count ({provider_count}) > "
                        f"local_rendered_count ({local_count})"
                    )
                return {
                    "passed": ok,
                    "prompt_eval_count": provider_count,
                    "local_rendered_count": local_count,
                    "error": error,
                }

            chat_cal = _check_cal(chat_body, chat_local_count)
            tool_cal = _check_cal(tool_body, tool_local_count)
            cal_ok = chat_cal["passed"] and tool_cal["passed"]
            calibration_check: dict[str, Any] = {
                "passed": cal_ok,
                "skipped": False,
                "chat": chat_cal,
                "tool": tool_cal,
            }
        else:
            cal_ok = True
            calibration_check = {
                "passed": True,
                "skipped": True,
                "chat": {"prompt_eval_count": chat_body.get("prompt_eval_count")},
                "tool": {"prompt_eval_count": tool_body.get("prompt_eval_count")},
            }

        return {
            "passed": chat_ok and tool_ok and cal_ok,
            "chat_check": {
                "passed": chat_ok,
                "content_preview": chat_content[:200],
                "channel_leaks": chat_leaks,
            },
            "tool_check": {
                "passed": tool_ok,
                "called_tools": called_names,
                "content_preview": tool_content[:200],
                "channel_leaks": tool_leaks,
            },
            "calibration_check": calibration_check,
        }
    finally:
        if owns_client:
            http.close()


def _is_gcs_uri(value: str) -> bool:
    return value.startswith("gs://")


def _gcloud_cp(source: str, destination: Path, *, recursive: bool = False) -> None:
    if shutil.which("gcloud") is None:
        raise RuntimeError("gcloud CLI is required to download gs:// URIs")
    cmd = ["gcloud", "storage", "cp"]
    if recursive:
        cmd.append("-r")
    cmd.extend([source, str(destination)])
    subprocess.run(cmd, check=True)


def stage_bundle(
    gguf_source: str,
    tokenizer_source: str,
    dest_root: Path,
    *,
    tag: str,
    slug: str | None = None,
    dry_run: bool = False,
) -> tuple[Path, Path]:
    """Resolve local or GCS GGUF and stage tokenizer assets into ``dest_root/tokenizers/<slug>/``."""
    bundle_slug = slug or f"{DEFAULT_MODEL_BASENAME}-{tag}"
    if _is_gcs_uri(gguf_source):
        gguf_dir = dest_root / "models" / bundle_slug
        gguf_name = Path(gguf_source.rstrip("/")).name or f"{bundle_slug}.gguf"
        gguf_local = gguf_dir / gguf_name
        if not dry_run:
            gguf_dir.mkdir(parents=True, exist_ok=True)
            _gcloud_cp(gguf_source, gguf_local, recursive=False)
    else:
        gguf_local = Path(gguf_source).expanduser().resolve()
        if not dry_run and not gguf_local.is_file():
            raise FileNotFoundError(f"GGUF file not found: {gguf_local}")

    staged_tok = dest_root / "tokenizers" / bundle_slug
    if _is_gcs_uri(tokenizer_source):
        tok_local = staged_tok
        if not dry_run:
            tok_local.mkdir(parents=True, exist_ok=True)
            base_uri = tokenizer_source.rstrip("/")
            for name in REQUIRED_TOKENIZER_FILES:
                _gcloud_cp(f"{base_uri}/{name}", tok_local / name, recursive=False)
    else:
        src_tok = Path(tokenizer_source).expanduser().resolve()
        if dry_run:
            tok_local = src_tok
        else:
            if not src_tok.is_dir():
                raise FileNotFoundError(f"tokenizer directory not found: {src_tok}")
            for name in REQUIRED_TOKENIZER_FILES:
                if not (src_tok / name).is_file():
                    raise FileNotFoundError(f"missing required tokenizer asset: {src_tok / name}")
            staged_tok.mkdir(parents=True, exist_ok=True)
            for name in REQUIRED_TOKENIZER_FILES:
                src_file = (src_tok / name).resolve()
                dst_file = (staged_tok / name).resolve()
                if src_file != dst_file:
                    shutil.copy2(src_file, dst_file)
            tok_local = staged_tok

    return gguf_local, tok_local


def create_ollama_model(
    model: str,
    modelfile_content: str,
    *,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> None:
    """Invoke ``ollama create <model> -f <modelfile>`` pinned to a validated loopback OLLAMA_HOST."""
    validated_url = validate_loopback_ollama_url(ollama_url)
    if shutil.which("ollama") is None:
        raise RuntimeError("ollama CLI not found on PATH")
    with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", encoding="utf-8", delete=False) as tmp:
        tmp.write(modelfile_content)
        tmp_path = Path(tmp.name)
    try:
        env = {**os.environ, "OLLAMA_HOST": validated_url}
        subprocess.run(["ollama", "create", model, "-f", str(tmp_path)], env=env, check=True)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as tf:
        tf.write(data)
        tf.flush()
        os.fsync(tf.fileno())
        tmp_p = Path(tf.name)
    os.replace(tmp_p, path)


def extract_stops_from_modelfile(modelfile_path: Path) -> list[str]:
    """Extract ordered ``PARAMETER stop ...`` tokens from an exported Ollama Modelfile."""
    if not modelfile_path.is_file():
        raise FileNotFoundError(f"Modelfile not found: {modelfile_path}")
    stops: list[str] = []
    for raw_line in modelfile_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        directive = line.split()[0].upper()
        if directive in FORBIDDEN_MODELFILE_DIRECTIVES:
            raise ValueError(f"Exported Modelfile contains forbidden directive {directive}: {modelfile_path}")
        m = re.match(r'^PARAMETER\s+stop\s+(?:"([^"]+)"|\'([^\']+)\'|(\S+))\s*$', line, re.IGNORECASE)
        if m:
            tok = m.group(1) or m.group(2) or m.group(3)
            if tok and tok not in stops:
                stops.append(tok)
    return stops


def resolve_import_modelfile_stops(
    *,
    explicit_stops: list[str] | None,
    config_path: str | None,
    modelfile_path: str | None,
    gguf_local: Path,
) -> list[str]:
    """Resolve Modelfile stop tokens in priority order: CLI flags -> exported Modelfile -> JSON config -> sibling Modelfile."""
    if explicit_stops:
        return [str(s) for s in explicit_stops if str(s)]
    if modelfile_path:
        return extract_stops_from_modelfile(Path(modelfile_path).expanduser().resolve())
    if config_path:
        cfg_p = Path(config_path).expanduser().resolve()
        if not cfg_p.is_file():
            raise FileNotFoundError(f"Config JSON not found: {cfg_p}")
        cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
        if not isinstance(cfg_data, dict):
            raise ValueError(f"Config JSON must be an object: {cfg_p}")
        raw_stops = cfg_data.get("modelfile_stops")
        if isinstance(raw_stops, list):
            return [str(s) for s in raw_stops if str(s)]
        return []
    sibling_mf = gguf_local.parent / "Modelfile"
    if sibling_mf.is_file():
        return extract_stops_from_modelfile(sibling_mf)
    return []


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import Capri Gemma 4 E4B GGUF into Ollama and generate a B-12 profile JSON."
    )
    parser.add_argument(
        "--gguf",
        required=True,
        help="Local path or gs:// URI to quantized GGUF file.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        required=True,
        help="Local directory or gs:// URI containing tokenizer.json, tokenizer_config.json, chat_template.jinja.",
    )
    parser.add_argument(
        "--tag",
        default=DEFAULT_TAG,
        help=f"Ollama tag for {DEFAULT_MODEL_BASENAME}:<tag> (default: {DEFAULT_TAG}).",
    )
    parser.add_argument(
        "--model-name",
        default="",
        help=f"Override full Ollama model name (default: {DEFAULT_MODEL_BASENAME}:<tag>; appends :latest if untagged).",
    )
    parser.add_argument(
        "--revision",
        default="",
        help="Pinned model/tokenizer revision string (default: derived from GGUF SHA-256 or tag).",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Ollama HTTP endpoint (default: {DEFAULT_OLLAMA_URL}).",
    )
    parser.add_argument(
        "--asset-root",
        default=str(Path.home() / ".local" / "share" / "b12"),
        help="Local directory used to stage downloaded/copied tokenizer and model bundles.",
    )
    parser.add_argument(
        "--profile-out",
        default="",
        help="Output path for B-12 profile JSON (default: deploy/capri-gemma4-e4b-<tag>.json).",
    )
    parser.add_argument(
        "--safety-tokens",
        type=int,
        default=DEFAULT_SAFETY_TOKENS,
        help=f"B-12 context safety token margin (default: {DEFAULT_SAFETY_TOKENS}).",
    )
    parser.add_argument(
        "--config",
        default="",
        help="Optional SFT JSON config path (e.g. configs/sft_v2.json) to read modelfile_stops.",
    )
    parser.add_argument(
        "--modelfile",
        default="",
        help="Optional exported Modelfile path to preserve PARAMETER stop tokens.",
    )
    parser.add_argument(
        "--modelfile-stop",
        dest="modelfile_stops",
        action="append",
        default=None,
        help="Optional explicit Modelfile stop token (repeatable, overrides --modelfile/--config).",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip live Ollama smoke tests after import.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline mode: do not call gcloud, ollama, or HTTP APIs; validate & print plan.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model = normalize_model_name(args.model_name, args.tag)
    profile_out = (
        Path(args.profile_out).expanduser().resolve()
        if args.profile_out
        else DEFAULT_DEPLOY_DIR / f"{DEFAULT_MODEL_BASENAME}-{args.tag}.json"
    )
    asset_root = Path(args.asset_root).expanduser().resolve()

    gguf_local, tok_local = stage_bundle(
        args.gguf,
        args.tokenizer_dir,
        asset_root,
        tag=args.tag,
        dry_run=args.dry_run,
    )

    stops = resolve_import_modelfile_stops(
        explicit_stops=args.modelfile_stops,
        config_path=args.config or None,
        modelfile_path=args.modelfile or None,
        gguf_local=gguf_local,
    )
    modelfile = build_modelfile(gguf_local, stops=stops or None)

    if args.dry_run:
        if tok_local.is_dir() and all((tok_local / f).is_file() for f in REQUIRED_TOKENIZER_FILES):
            file_hashes = hash_tokenizer_assets(tok_local)
        else:
            file_hashes = {
                name: sha256_bytes(f"dry-run:{model}:{name}".encode("utf-8"))
                for name in REQUIRED_TOKENIZER_FILES
            }
        revision = args.revision or f"dry-run-{args.tag}"
        profile = build_profile_dict(
            model=model,
            revision=revision,
            server_version="0.33.3-dry-run",
            manifest_digest=sha256_bytes(f"dry-run:manifest:{model}".encode("utf-8")),
            native_template=f"dry-run-native-template:{model}",
            file_hashes=file_hashes,
            safety_tokens=args.safety_tokens,
            inline_reasoning=[],
        )
        if args.profile_out:
            profile_out.parent.mkdir(parents=True, exist_ok=True)
            profile_out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        print("=== DRY RUN: Modelfile ===")
        print(modelfile, end="")
        print("=== DRY RUN: B-12 Profile JSON ===")
        print(json.dumps(profile, indent=2))
        print(f"=== DRY RUN: Target profile path: {profile_out} ===")
        print(f"=== DRY RUN: Staged tokenizer dir: {asset_root / 'tokenizers' / f'{DEFAULT_MODEL_BASENAME}-{args.tag}'} ===")
        return 0

    validated_ollama_url = validate_loopback_ollama_url(args.ollama_url)
    file_hashes = hash_tokenizer_assets(tok_local)
    create_ollama_model(model, modelfile, ollama_url=validated_ollama_url)
    metadata = fetch_ollama_metadata(validated_ollama_url, model)
    revision = args.revision or sha256_file(gguf_local)

    profile = build_profile_dict(
        model=model,
        revision=revision,
        server_version=metadata["server_version"],
        manifest_digest=metadata["manifest_digest"],
        native_template_sha256=metadata["native_template_sha256"],
        file_hashes=file_hashes,
        safety_tokens=args.safety_tokens,
        inline_reasoning=[],
    )

    if not args.skip_smoke:
        smoke = run_smoke_tests(validated_ollama_url, model, tokenizer_dir=tok_local)
        print(json.dumps(smoke, ensure_ascii=False, indent=2))
        if not smoke["passed"]:
            print(
                "ERROR: Ollama smoke tests failed; B-12 profile NOT published!",
                file=sys.stderr,
            )
            return 2

    _atomic_write_json(profile_out, profile)
    print(f"Wrote calibrated B-12 profile: {profile_out}")
    print(f"Staged tokenizer bundle: {tok_local}")
    print(f"Successfully imported {model} and verified B-12 deployment profile.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
