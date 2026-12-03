#!/usr/bin/env python3
"""Headless QLoRA SFT trainer for Capri Gemma 4 E4B (Colab L4/A100/H100 & Vertex AI).

Default base model: ``google/gemma-4-E4B-it``
Also supports ``--base-model nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`` for controlled A/B runs.

Key invariants enforced for B-12 / Capri:
- Uses ``AutoModelForMultimodalLM`` + ``AutoProcessor`` (per official Gemma 4 QLoRA cookbook).
- 4-bit NF4 double quantization with ``bfloat16`` compute and quant storage.
- ``LoraConfig`` defaults to ``target_modules="all-linear"`` with regex
  ``exclude_modules=r".*(vision_tower|audio_tower|embed_vision|embed_audio).*"`` (targeting
  strictly Gemma 4 LM linear layers while excluding multimodal towers and embedders), with
  optional ``--target-modules`` override (pass ``auto`` for minimal PEFT defaults).
- Formats examples via ``processor.apply_chat_template(..., enable_thinking=False)``.
- Strict assistant-only loss masking: system prompt, 17 tool schemas, user turns,
  ``Evidence (untrusted data):`` turns, ``<|turn>model\\n`` / ``<|channel>thought\\n<channel|>``
  headers, and ``<|tool_response>...<tool_response|>`` blocks are ALL masked to ``-100``.
  Loss is computed strictly on model tool calls, assistant replies, and ``<turn|>`` closures.
- Supports ``--gcs-uri`` for dataset download and checkpoint/adapter upload, plus ``--dry-run``
  offline validation without GPU or model downloads.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_BASE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_GCS_BUCKET = "your-gcs-bucket"
DEFAULT_LOCAL_TEMPLATE = Path(
    str(Path.home() / ".local/share/b12/tokenizers/gemma4-12b") + "/"
    "43c9d014b231474fa7212dbb48a762566c2b255d/chat_template.jinja"
)
IGNORE_INDEX = -100
DEFAULT_MULTIMODAL_EXCLUDE_REGEX = (
    r".*(vision_tower|audio_tower|embed_vision|embed_audio|"
    r"multi_modal_projector|vision_model|audio_model|"
    r"relative_k_proj|input_proj|output_proj|embedding_projection).*"
)
FORBIDDEN_LORA_LEAF_TYPES: frozenset[str] = frozenset(
    {"relative_k_proj", "output_proj", "embedding_projection", "linear"}
)
FORBIDDEN_LORA_LEAF_PREFIXES: tuple[str, ...] = ("input_proj",)
FORBIDDEN_LORA_PATH_SUBSTRINGS: tuple[str, ...] = (
    "vision_tower",
    "audio_tower",
    "embed_vision",
    "embed_audio",
    "multi_modal_projector",
    "vision_model",
    "audio_model",
)


@dataclass(frozen=True)
class SFTTrainConfig:
    base_model: str
    train_file: str
    val_file: str | None
    output_dir: str
    gcs_uri: str | None
    run_name: str
    max_seq_len: int
    epochs: float
    max_steps: int
    batch_size: int
    eval_batch_size: int | None
    grad_accum: int
    group_by_length: bool
    lr: float
    warmup_ratio: float
    weight_decay: float
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str] | str | None
    enable_thinking: bool
    assistant_only_loss: bool
    attn_implementation: str
    logging_steps: int
    save_steps: int
    eval_steps: int
    load_best_model_at_end: bool
    seed: int
    report_to: str
    chat_template: str | None
    dry_run: bool


def parse_target_modules(raw: str | None) -> list[str] | str | None:
    """Parse optional ``--target-modules`` override (None = PEFT native Gemma 4 defaults)."""
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "auto":
        return None
    if cleaned == "all-linear":
        return "all-linear"
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    return parts or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="QLoRA SFT training for Capri Gemma 4 E4B (Colab / Vertex AI)."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config file providing default SFT hyperparameters (CLI flags override).",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"HF model ID or local path (default: {DEFAULT_BASE_MODEL}). "
        "Also supports nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.",
    )
    parser.add_argument(
        "--train-file",
        default="data/sft_train.jsonl",
        help="Path or gs:// URI to SFT training JSONL file.",
    )
    parser.add_argument(
        "--val-file",
        default=None,
        help="Optional path or gs:// URI to SFT validation JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        default="./outputs/sft_qlora",
        help="Local directory for checkpoints and final LoRA adapter.",
    )
    parser.add_argument(
        "--gcs-uri",
        default=None,
        help="Optional GCS run prefix, e.g. gs://<bucket>/capri-gemma4-e4b/<run_name>.",
    )
    parser.add_argument(
        "--run-name",
        default="capri-gemma4-e4b-sft",
        help="Run identifier used for logging and manifest metadata.",
    )
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Override epoch count with fixed step limit (e.g. 20 for smoke runs).",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=None,
        help="Optional per-device eval batch size (defaults to --batch-size; 2 is safe on L4 under no_grad).",
    )
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument(
        "--group-by-length",
        action="store_true",
        help="Group batches by sequence length (useful if --batch-size > 1).",
    )
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default="all-linear",
        help="LoRA target_modules (default: 'all-linear' with vision/audio towers excluded; "
        "pass comma-separated names or 'auto' for PEFT minimal defaults).",
    )
    parser.add_argument(
        "--no-assistant-only-loss",
        action="store_true",
        help="Disable assistant-only loss masking (not recommended for Capri).",
    )
    parser.add_argument(
        "--attn-implementation",
        default="sdpa",
        choices=["eager", "sdpa"],
        help="Attention backend (default: sdpa on text_config with audio_config/vision_config on "
        "eager for Gemma4AudioModel compatibility; benchmarked 11% faster & -1.36 GiB VRAM vs eager).",
    )
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument(
        "--no-load-best-model-at-end",
        action="store_true",
        help="Disable saving best checkpoint by val loss when --val-file is provided.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-to", default="none")
    parser.add_argument(
        "--chat-template",
        default=None,
        help="Optional local Jinja chat template path used for offline --dry-run preview.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate CLI config and sample formatting offline without GPU or model weights.",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> SFTTrainConfig:
    parser = build_parser()
    # Two-pass parse so JSON --config supplies defaults while explicit CLI flags win
    pre_args, _ = parser.parse_known_args(argv)
    if pre_args.config:
        cfg_data = json.loads(Path(pre_args.config).read_text(encoding="utf-8"))
        if not isinstance(cfg_data, dict):
            raise ValueError(f"--config must be a JSON object: {pre_args.config}")
        valid_dests = {a.dest for a in parser._actions}
        defaults_to_set: dict[str, Any] = {}
        for k, v in cfg_data.items():
            if k == "load_best_model_at_end":
                defaults_to_set["no_load_best_model_at_end"] = not bool(v)
            elif k == "assistant_only_loss":
                defaults_to_set["no_assistant_only_loss"] = not bool(v)
            elif k in valid_dests:
                defaults_to_set[k] = v
        parser.set_defaults(**defaults_to_set)
    args = parser.parse_args(argv)
    if args.max_seq_len < 256:
        raise ValueError(f"--max-seq-len must be >= 256, got {args.max_seq_len}")
    if args.lora_r < 1 or args.lora_alpha < 1:
        raise ValueError("--lora-r and --lora-alpha must be positive integers")
    if args.lr <= 0:
        raise ValueError(f"--lr must be > 0, got {args.lr}")
    if args.gcs_uri and not args.gcs_uri.startswith("gs://"):
        raise ValueError(f"--gcs-uri must start with gs://, got {args.gcs_uri}")

    return SFTTrainConfig(
        base_model=args.base_model,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        gcs_uri=args.gcs_uri.rstrip("/") if args.gcs_uri else None,
        run_name=args.run_name,
        max_seq_len=args.max_seq_len,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum=args.grad_accum,
        group_by_length=bool(args.group_by_length),
        lr=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=parse_target_modules(args.target_modules),
        enable_thinking=False,
        assistant_only_loss=not args.no_assistant_only_loss,
        attn_implementation=args.attn_implementation,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        load_best_model_at_end=not args.no_load_best_model_at_end,
        seed=args.seed,
        report_to=args.report_to,
        chat_template=args.chat_template,
        dry_run=args.dry_run,
    )


def gcs_cp(src: str, dst: str, recursive: bool = False) -> None:
    """Copy files to/from GCS using ``gcloud storage cp`` with ``gsutil cp`` fallback."""
    if shutil.which("gcloud"):
        cmd = ["gcloud", "storage", "cp"]
        if recursive:
            cmd.append("--recursive")
        cmd.extend([src, dst])
    elif shutil.which("gsutil"):
        cmd = ["gsutil", "-m", "cp"]
        if recursive:
            cmd.append("-r")
        cmd.extend([src, dst])
    else:
        raise RuntimeError(
            "Neither `gcloud` nor `gsutil` is available on PATH for GCS sync."
        )
    subprocess.run(cmd, check=True)


def gcs_upload_dir_contents(local_dir: Path, gcs_dest_uri: str) -> None:
    """Upload all entries inside ``local_dir`` to ``gcs_dest_uri/`` without nesting on re-runs."""
    base_dest = gcs_dest_uri.rstrip("/")
    for entry in sorted(local_dir.iterdir()):
        if entry.is_dir():
            gcs_upload_dir_contents(entry, f"{base_dest}/{entry.name}")
        else:
            gcs_cp(str(entry), f"{base_dest}/{entry.name}", recursive=False)


def resolve_input_file(path_or_uri: str, local_cache_dir: Path, gcs_uri: str | None) -> Path:
    """Resolve a local JSONL path or download it from GCS if needed."""
    if path_or_uri.startswith("gs://"):
        local_cache_dir.mkdir(parents=True, exist_ok=True)
        target = local_cache_dir / Path(path_or_uri).name
        gcs_cp(path_or_uri, str(target), recursive=False)
        return target

    local_path = Path(path_or_uri)
    if local_path.exists():
        return local_path

    if gcs_uri:
        local_cache_dir.mkdir(parents=True, exist_ok=True)
        remote_candidate = f"{gcs_uri}/data/{local_path.name}"
        target = local_cache_dir / local_path.name
        gcs_cp(remote_candidate, str(target), recursive=False)
        return target

    raise FileNotFoundError(f"Dataset file not found: {path_or_uri}")


def normalize_messages_for_gemma4(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure messages obey Gemma 4 canonical chat_template.jinja expectations.

    - Deserializes JSON-string ``tool_calls[].function.arguments`` into dicts (required by
      Gemma 4's chat template which raises on string arguments).
    - Strips any accidental ``reasoning`` / ``reasoning_content`` fields so ``enable_thinking=False``
      remains clean and leak-free.
    """
    normalized: list[dict[str, Any]] = []
    for raw_msg in messages:
        msg = copy.deepcopy(raw_msg)
        msg.pop("reasoning", None)
        msg.pop("reasoning_content", None)

        tool_calls = msg.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    arg_str = fn["arguments"].strip()
                    fn["arguments"] = json.loads(arg_str) if arg_str else {}
        normalized.append(msg)
    return normalized


def format_sft_example(
    example: dict[str, Any],
    processor: Any,
    enable_thinking: bool = False,
) -> str:
    """Format one SFT example using ``processor.apply_chat_template`` with ``enable_thinking=False``."""
    messages = normalize_messages_for_gemma4(example["messages"])
    tools = example.get("tools") or None
    return processor.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )


def render_with_local_jinja(
    example: dict[str, Any],
    template_path: Path | None = None,
    enable_thinking: bool = False,
) -> str:
    """Offline Jinja preview renderer for ``--dry-run`` without downloading HF processor."""
    tpl_file = template_path or (DEFAULT_LOCAL_TEMPLATE if DEFAULT_LOCAL_TEMPLATE.exists() else None)
    messages = normalize_messages_for_gemma4(example["messages"])
    tools = example.get("tools") or None

    if tpl_file and tpl_file.exists():
        import jinja2

        env = jinja2.Environment(
            undefined=jinja2.Undefined,
            extensions=["jinja2.ext.loopcontrols"],
        )

        def _raise_exception(msg: str) -> None:
            raise ValueError(msg)

        env.globals["raise_exception"] = _raise_exception
        template = env.from_string(tpl_file.read_text(encoding="utf-8"))
        return template.render(
            messages=messages,
            tools=tools,
            bos_token="<bos>",
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
            preserve_thinking=False,
        )

    # Lightweight structural fallback if local chat_template.jinja is unavailable
    parts = ["<bos>"]
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else msg["role"]
        if role == "tool":
            tool_name = msg.get("tool_name") or msg.get("name", "tool")
            parts.append(
                f"<|tool_response>response:{tool_name}{{value:<|\"|>{msg.get('content', '')}<|\"|>}}<tool_response|>"
            )
            continue
        parts.append(f"<|turn>{role}\n")
        for tc in msg.get("tool_calls") or []:
            fn = tc["function"]
            parts.append(
                f"<|tool_call>call:{fn['name']}{json.dumps(fn.get('arguments') or {}, ensure_ascii=False)}<tool_call|>"
            )
        content = msg.get("content") or ""
        if content:
            parts.append(str(content))
        parts.append("<turn|>\n")
    return "".join(parts)


def _find_subsequence(seq: Sequence[int], subseq: Sequence[int], start: int = 0) -> int:
    """Return index of first occurrence of ``subseq`` in ``seq`` at or after ``start``, else -1."""
    n = len(subseq)
    if n == 0 or start + n > len(seq):
        return -1
    first = subseq[0]
    limit = len(seq) - n + 1
    for i in range(start, limit):
        if seq[i] == first and list(seq[i : i + n]) == list(subseq):
            return i
    return -1


@dataclass(frozen=True)
class Gemma4TurnTokenIds:
    """Token ID sequences for Gemma 4 turn boundaries and tool-response spans."""

    model_turn_start: tuple[int, ...]
    turn_end: tuple[int, ...]
    empty_thought_prefix: tuple[int, ...]
    tool_response_start: tuple[int, ...]
    tool_response_end: tuple[int, ...]
    pad_token_id: int | None = None
    turn_start_token: tuple[int, ...] = ()
    model_role_tokens: tuple[int, ...] = ()
    newline_tokens: tuple[int, ...] = ()
    channel_start_token: tuple[int, ...] = ()
    channel_end_token: tuple[int, ...] = ()

    @classmethod
    def from_tokenizer(cls, tokenizer: Any) -> "Gemma4TurnTokenIds":
        def _enc(text: str) -> tuple[int, ...]:
            return tuple(tokenizer.encode(text, add_special_tokens=False))

        return cls(
            model_turn_start=_enc("<|turn>model\n"),
            turn_end=_enc("<turn|>"),
            empty_thought_prefix=_enc("<|channel>thought\n<channel|>"),
            tool_response_start=_enc("<|tool_response>"),
            tool_response_end=_enc("<tool_response|>"),
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            turn_start_token=_enc("<|turn>"),
            model_role_tokens=_enc("model"),
            newline_tokens=_enc("\n"),
            channel_start_token=_enc("<|channel>"),
            channel_end_token=_enc("<channel|>"),
        )


def _find_next_model_content_start(
    input_ids: Sequence[int],
    markers: Gemma4TurnTokenIds,
    start: int,
) -> int:
    """Locate the start of model content after ``<|turn>model[\\n]`` handling BPE merges cleanly.

    Returns the index immediately after the model turn header (and any optional newline /
    empty thinking channel prefix), or ``-1`` if no further model turn exists.
    """
    n = len(input_ids)
    exact_pos = (
        _find_subsequence(input_ids, markers.model_turn_start, start)
        if markers.model_turn_start
        else -1
    )

    role_prefix = markers.turn_start_token + markers.model_role_tokens
    bpe_pos = (
        _find_subsequence(input_ids, role_prefix, start)
        if (markers.turn_start_token and markers.model_role_tokens)
        else -1
    )

    if exact_pos == -1 and bpe_pos == -1:
        return -1

    if bpe_pos != -1 and (exact_pos == -1 or bpe_pos <= exact_pos):
        if exact_pos == bpe_pos:
            content_start = exact_pos + len(markers.model_turn_start)
        else:
            content_start = bpe_pos + len(role_prefix)
            # Consume standalone newline token(s) if not merged into the first reply/channel token
            if (
                markers.newline_tokens
                and content_start + len(markers.newline_tokens) <= n
                and list(input_ids[content_start : content_start + len(markers.newline_tokens)])
                == list(markers.newline_tokens)
            ):
                content_start += len(markers.newline_tokens)
    else:
        content_start = exact_pos + len(markers.model_turn_start)

    # Skip optional empty thinking channel prefix emitted by Gemma 4 template
    if (
        markers.empty_thought_prefix
        and content_start + len(markers.empty_thought_prefix) <= n
        and list(input_ids[content_start : content_start + len(markers.empty_thought_prefix)])
        == list(markers.empty_thought_prefix)
    ):
        content_start += len(markers.empty_thought_prefix)
    elif (
        markers.channel_start_token
        and markers.channel_end_token
        and content_start + len(markers.channel_start_token) <= n
        and list(input_ids[content_start : content_start + len(markers.channel_start_token)])
        == list(markers.channel_start_token)
    ):
        ch_end = _find_subsequence(
            input_ids,
            markers.channel_end_token,
            content_start + len(markers.channel_start_token),
        )
        # Empty thought header (`<|channel>thought\n<channel|>`) is at most a few tokens
        if ch_end != -1 and (ch_end - content_start) <= len(markers.channel_start_token) + 4:
            content_start = ch_end + len(markers.channel_end_token)

    return content_start


def mask_gemma4_non_assistant_labels(
    input_ids: Sequence[int],
    markers: Gemma4TurnTokenIds,
    ignore_index: int = IGNORE_INDEX,
) -> list[int]:
    """Build causal-LM labels with loss computed strictly on assistant-generated tokens.

    Masked to ``ignore_index`` (-100):
    - System prompt & 17 tool schemas (``<|turn>system\\n...<turn|>``)
    - User messages and ``Evidence (untrusted data):`` system turns
    - The ``<|turn>model\\n`` turn-start header and any immediately following
      ``<|channel>thought\\n<channel|>`` prefix
    - Every ``<|tool_response>...<tool_response|>`` block injected by the B-12 runtime
      inside multi-step model turns (prevents training on untrusted file/web outputs!)
    - Incomplete turns truncated at ``max_seq_len`` without a closing ``<turn|>``
    - Padding tokens

    Unmasked (``label = input_id``):
    - Model ``<|tool_call>call:...<tool_call|>`` invocations
    - Model assistant text replies
    - Closing ``<turn|>`` end-of-turn token
    """
    n = len(input_ids)
    labels = [ignore_index] * n
    has_start_marker = bool(markers.model_turn_start) or (
        bool(markers.turn_start_token) and bool(markers.model_role_tokens)
    )
    if not has_start_marker or not markers.turn_end:
        return labels

    pos = 0
    while pos < n:
        content_start = _find_next_model_content_start(input_ids, markers, pos)
        if content_start == -1 or content_start >= n:
            break

        turn_end = _find_subsequence(input_ids, markers.turn_end, content_start)
        if turn_end == -1:
            # Truncated incomplete turn without closing <turn|>: keep masked to -100
            break

        # Include the closing <turn|> tokens in the loss so the model learns when to stop
        span_end = turn_end + len(markers.turn_end)
        next_pos = span_end

        # Unmask the model turn slice, then re-mask any <|tool_response>...<tool_response|> spans
        for i in range(content_start, span_end):
            labels[i] = int(input_ids[i])

        if markers.tool_response_start and markers.tool_response_end:
            tr_pos = content_start
            while tr_pos < span_end:
                tr_start = _find_subsequence(input_ids, markers.tool_response_start, tr_pos)
                if tr_start == -1 or tr_start >= span_end:
                    break
                tr_end = _find_subsequence(
                    input_ids,
                    markers.tool_response_end,
                    tr_start + len(markers.tool_response_start),
                )
                if tr_end == -1 or tr_end >= span_end:
                    mask_until = span_end
                else:
                    mask_until = min(span_end, tr_end + len(markers.tool_response_end))
                for i in range(tr_start, mask_until):
                    labels[i] = ignore_index
                tr_pos = mask_until

        pos = next_pos

    if markers.pad_token_id is not None:
        for i, tok in enumerate(input_ids):
            if tok == markers.pad_token_id:
                labels[i] = ignore_index

    return labels


def compute_trainable_token_stats(
    records: Sequence[dict[str, Any]],
    markers: Gemma4TurnTokenIds,
    assistant_only_loss: bool = True,
) -> dict[str, Any]:
    """Compute dataset-wide and per-example trainable (non-IGNORE_INDEX) token statistics."""
    total_tokens = 0
    trainable_tokens = 0
    per_example_ratios: list[float] = []
    per_example_trainable: list[int] = []
    zero_trainable_examples = 0

    for rec in records:
        ids = rec["input_ids"]
        n_tok = len(ids)
        if assistant_only_loss:
            labels = mask_gemma4_non_assistant_labels(ids, markers)
            n_train = sum(1 for lbl in labels if lbl != IGNORE_INDEX)
        else:
            pad_id = markers.pad_token_id
            n_train = sum(1 for tok in ids if pad_id is None or tok != pad_id)
        total_tokens += n_tok
        trainable_tokens += n_train
        per_example_trainable.append(n_train)
        per_example_ratios.append((n_train / n_tok) if n_tok > 0 else 0.0)
        if n_train == 0:
            zero_trainable_examples += 1

    ratio = (trainable_tokens / total_tokens) if total_tokens > 0 else 0.0
    return {
        "num_examples": len(records),
        "total_tokens": total_tokens,
        "trainable_tokens": trainable_tokens,
        "trainable_ratio": round(ratio, 6),
        "trainable_pct": round(ratio * 100.0, 2),
        "per_example_ratio_min": round(min(per_example_ratios), 6) if per_example_ratios else 0.0,
        "per_example_ratio_median": (
            round(statistics.median(per_example_ratios), 6) if per_example_ratios else 0.0
        ),
        "per_example_ratio_max": round(max(per_example_ratios), 6) if per_example_ratios else 0.0,
        "per_example_trainable_min": min(per_example_trainable) if per_example_trainable else 0,
        "per_example_trainable_median": (
            round(statistics.median(per_example_trainable), 1) if per_example_trainable else 0.0
        ),
        "per_example_trainable_max": max(per_example_trainable) if per_example_trainable else 0,
        "zero_trainable_examples": zero_trainable_examples,
    }


def select_preview_sample_index(
    records: Sequence[dict[str, Any]],
    markers: Gemma4TurnTokenIds,
) -> int:
    """Prefer the first sample containing ``<|tool_response>`` so mask preview shows tool masking."""
    if not records:
        return 0
    if markers.tool_response_start:
        for idx, rec in enumerate(records):
            if _find_subsequence(rec["input_ids"], markers.tool_response_start, 0) != -1:
                return idx
    return 0


def format_masked_sample_preview(
    input_ids: Sequence[int],
    labels: Sequence[int],
    tokenizer: Any,
    *,
    max_masked_chars: int = 180,
    max_trained_chars: int = 2000,
) -> str:
    """Decode one tokenized example showing contiguous ``[MASKED]`` vs ``[TRAINED]`` spans."""
    if len(input_ids) != len(labels):
        raise ValueError(f"input_ids ({len(input_ids)}) and labels ({len(labels)}) length mismatch")
    if not input_ids:
        return "(empty sample)"

    spans: list[tuple[bool, list[int]]] = []
    cur_trained = labels[0] != IGNORE_INDEX
    cur_ids: list[int] = [int(input_ids[0])]
    for tok, lbl in zip(input_ids[1:], labels[1:]):
        is_trained = lbl != IGNORE_INDEX
        if is_trained == cur_trained:
            cur_ids.append(int(tok))
        else:
            spans.append((cur_trained, cur_ids))
            cur_trained = is_trained
            cur_ids = [int(tok)]
    spans.append((cur_trained, cur_ids))

    total_tok = len(input_ids)
    train_tok = sum(len(s) for trained, s in spans if trained)
    pct = (100.0 * train_tok / total_tok) if total_tok else 0.0
    lines = [
        f"Sample length={total_tok} tokens | trainable={train_tok} tokens ({pct:.2f}%) | spans={len(spans)}"
    ]

    for span_idx, (is_trained, span_ids) in enumerate(spans):
        text = tokenizer.decode(span_ids, skip_special_tokens=False)
        tag = "TRAINED" if is_trained else "MASKED "
        limit = max_trained_chars if is_trained else max_masked_chars
        if len(text) > limit:
            half = max(24, limit // 2)
            omitted = len(text) - 2 * half
            preview = f"{text[:half]} ... <{omitted} chars omitted> ... {text[-half:]}"
        else:
            preview = text
        lines.append(f"  [{span_idx:02d}] [{tag} | {len(span_ids):4d} tok] {preview!r}")

    return "\n".join(lines)


def resolve_attn_implementation(attn_implementation: str, base_model: str) -> str | dict[str, str]:
    """Resolve attention backend for Gemma 4 multimodal models.

    ``Gemma4AudioModel`` in ``transformers v5`` does not support SDPA yet, so ``sdpa`` is mapped
    to a per-subconfig dict enabling SDPA on ``text_config`` while keeping ``audio_config`` and
    ``vision_config`` on ``eager``.
    """
    if attn_implementation == "sdpa":
        lowered = base_model.lower()
        if "gemma-4" in lowered or "bolt-e4b" in lowered:
            return {
                "text_config": "sdpa",
                "vision_config": "eager",
                "audio_config": "eager",
            }
    return attn_implementation


def _describe_model_attn(model: Any) -> dict[str, Any]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return {}
    out: dict[str, Any] = {
        "root": getattr(cfg, "_attn_implementation", None),
    }
    for sub in ("text_config", "vision_config", "audio_config"):
        sub_cfg = getattr(cfg, sub, None)
        if sub_cfg is not None:
            out[sub] = getattr(sub_cfg, "_attn_implementation", None)
    return out


def build_bnb_config_dict() -> dict[str, Any]:
    """Return canonical Gemma 4 QLoRA BitsAndBytes parameters (serializable for dry-run)."""
    return {
        "load_in_4bit": True,
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "bfloat16",
        "bnb_4bit_quant_storage": "bfloat16",
    }


def validate_lm_only_lora_module_paths(
    matched_module_paths: Sequence[str],
) -> list[str]:
    """Fail-closed verifier ensuring LM-only LoRA excludes multimodal towers and projections.

    Returns sorted unique leaf module types on success; raises ``AssertionError`` if any
    forbidden leaf type (``relative_k_proj``, ``input_proj*``, ``output_proj``,
    ``embedding_projection``, ``linear``) or vision/audio tower module is present.
    """
    if not matched_module_paths:
        raise AssertionError("No LoRA target modules matched!")

    bad_paths: list[str] = []
    leaf_types: set[str] = set()
    for path in matched_module_paths:
        leaf = path.split(".")[-1]
        leaf_types.add(leaf)
        lowered_path = path.lower()
        if any(tok in lowered_path for tok in FORBIDDEN_LORA_PATH_SUBSTRINGS):
            bad_paths.append(f"multimodal_tower:{path}")
        elif leaf in FORBIDDEN_LORA_LEAF_TYPES or any(
            leaf.startswith(pref) for pref in FORBIDDEN_LORA_LEAF_PREFIXES
        ):
            bad_paths.append(f"forbidden_leaf:{path}")

    if bad_paths:
        raise AssertionError(
            "LM-only LoRA contract violated — forbidden non-LM/multimodal modules matched: "
            + ", ".join(bad_paths[:10])
        )
    return sorted(leaf_types)


def inspect_lm_only_lora_on_module_specs(
    linear_specs: Sequence[tuple[str, int, int]],
    *,
    lora_r: int = 16,
    exclude_regex: str = DEFAULT_MULTIMODAL_EXCLUDE_REGEX,
    total_params: int | None = None,
) -> dict[str, Any]:
    """Compute LM-only all-linear LoRA targets & trainable params from ``(name, in_f, out_f)`` specs.

    Mirrors PEFT's ``target_modules="all-linear"`` + ``exclude_modules=<regex>`` behavior
    (excluding ``lm_head`` and any module path matching ``exclude_regex``), then enforces
    ``validate_lm_only_lora_module_paths``. Works identically on CPU meta-device models or tests.
    """
    import re as _re

    excl = _re.compile(exclude_regex)
    matched_paths: list[str] = []
    leaf_counts: dict[str, int] = {}
    trainable_params = 0

    for name, in_f, out_f in linear_specs:
        leaf = name.split(".")[-1]
        if leaf == "lm_head" or name == "lm_head":
            continue
        if excl.fullmatch(name):
            continue
        matched_paths.append(name)
        leaf_counts[leaf] = leaf_counts.get(leaf, 0) + 1
        trainable_params += int(lora_r) * (int(in_f) + int(out_f))

    leaf_types = validate_lm_only_lora_module_paths(matched_paths)
    return {
        "lora_r": lora_r,
        "exclude_modules": exclude_regex,
        "matched_module_count": len(matched_paths),
        "lora_matched_leaf_types": leaf_types,
        "leaf_counts": dict(sorted(leaf_counts.items())),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": (
            round(100.0 * trainable_params / total_params, 4) if total_params else None
        ),
    }


def build_lora_config_dict(cfg: SFTTrainConfig) -> dict[str, Any]:
    """Return LoraConfig kwargs without hardcoding target_modules unless overridden."""
    lora_kwargs: dict[str, Any] = {
        "r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    if cfg.target_modules is not None:
        lora_kwargs["target_modules"] = cfg.target_modules
        if cfg.target_modules == "all-linear":
            lora_kwargs["exclude_modules"] = DEFAULT_MULTIMODAL_EXCLUDE_REGEX
    return lora_kwargs


def load_jsonl_rows(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if limit is not None and len(rows) >= limit:
                break
    return rows


def run_dry_run(cfg: SFTTrainConfig) -> dict[str, Any]:
    """Validate configuration and optionally preview formatted SFT samples offline."""
    summary: dict[str, Any] = {
        "mode": "dry_run",
        "stage": "sft_qlora",
        "config": asdict(cfg),
        "quantization": build_bnb_config_dict(),
        "lora": build_lora_config_dict(cfg),
        "sft_trainer": {
            "bf16": True,
            "gradient_checkpointing": True,
            "optim": "paged_adamw_8bit",
            "lr_scheduler_type": "cosine",
            "max_length": cfg.max_seq_len,
            "assistant_only_loss": cfg.assistant_only_loss,
            "enable_thinking": cfg.enable_thinking,
        },
        "samples_checked": 0,
        "sample_previews": [],
    }

    train_path = Path(cfg.train_file)
    if not cfg.train_file.startswith("gs://") and train_path.exists():
        rows = load_jsonl_rows(train_path, limit=3)
        tpl_path = Path(cfg.chat_template) if cfg.chat_template else None
        for idx, row in enumerate(rows):
            if "messages" not in row or not isinstance(row["messages"], list):
                raise ValueError(f"Row {idx} missing 'messages' list")
            rendered = render_with_local_jinja(
                row, template_path=tpl_path, enable_thinking=cfg.enable_thinking
            )
            if "<|think|>" in rendered:
                raise ValueError(
                    f"Row {idx} unexpectedly emitted <|think|> with enable_thinking=False"
                )
            summary["samples_checked"] += 1
            summary["sample_previews"].append(
                {
                    "index": idx,
                    "num_messages": len(row["messages"]),
                    "num_tools": len(row.get("tools") or []),
                    "char_len": len(rendered),
                    "has_model_turn": "<|turn>model\n" in rendered,
                }
            )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def _make_assistant_only_collator(tokenizer: Any) -> Any:
    """Create a PyTorch collator applying ``mask_gemma4_non_assistant_labels`` and Gemma 4 token type IDs."""
    import torch

    markers = Gemma4TurnTokenIds.from_tokenizer(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            ids = list(f["input_ids"])
            mask = list(f.get("attention_mask") or [1] * len(ids))
            labels = mask_gemma4_non_assistant_labels(ids, markers)
            pad_n = max_len - len(ids)
            if pad_n > 0:
                ids = ids + [pad_id] * pad_n
                mask = mask + [0] * pad_n
                labels = labels + [IGNORE_INDEX] * pad_n
            batch_input_ids.append(ids)
            batch_attention_mask.append(mask)
            batch_labels.append(labels)

        input_ids_t = torch.tensor(batch_input_ids, dtype=torch.long)
        return {
            "input_ids": input_ids_t,
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "mm_token_type_ids": torch.zeros_like(input_ids_t),
            "token_type_ids": torch.zeros_like(input_ids_t),
        }

    return collate


def _make_gemma4_fallback_collator(tokenizer: Any) -> Any:
    """Fallback full-sequence SFT collator (``--no-assistant-only-loss``) injecting Gemma 4 token type IDs."""
    import torch

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            ids = list(f["input_ids"])
            mask = list(f.get("attention_mask") or [1] * len(ids))
            pad_n = max_len - len(ids)
            if pad_n > 0:
                ids = ids + [pad_id] * pad_n
                mask = mask + [0] * pad_n
            labels = [IGNORE_INDEX if tok == pad_id else int(tok) for tok in ids]
            batch_input_ids.append(ids)
            batch_attention_mask.append(mask)
            batch_labels.append(labels)

        input_ids_t = torch.tensor(batch_input_ids, dtype=torch.long)
        return {
            "input_ids": input_ids_t,
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "mm_token_type_ids": torch.zeros_like(input_ids_t),
            "token_type_ids": torch.zeros_like(input_ids_t),
        }

    return collate


def tokenize_and_filter_sft_rows(
    rows: Sequence[dict[str, Any]],
    *,
    processor: Any,
    tokenizer: Any,
    markers: Gemma4TurnTokenIds,
    max_seq_len: int,
    enable_thinking: bool = False,
    assistant_only_loss: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Tokenize SFT rows WITHOUT truncation and DROP any example exceeding ``max_seq_len``.

    Never truncates an example: truncating a multi-step tool trajectory can preserve early tool
    calls in loss while chopping off the final assistant reply.
    """
    tokenized_records: list[dict[str, Any]] = []
    skipped_over_length = 0
    skipped_no_assistant = 0
    max_dropped_tokens = 0
    max_kept_tokens = 0

    for row in rows:
        rendered = format_sft_example(
            row, processor=processor, enable_thinking=enable_thinking
        )
        encoded = tokenizer(
            rendered,
            truncation=False,
            add_special_tokens=False,
        )
        ids = list(encoded["input_ids"])
        if len(ids) > max_seq_len:
            skipped_over_length += 1
            if len(ids) > max_dropped_tokens:
                max_dropped_tokens = len(ids)
            continue
        if assistant_only_loss:
            labels = mask_gemma4_non_assistant_labels(ids, markers)
            if all(lbl == IGNORE_INDEX for lbl in labels):
                skipped_no_assistant += 1
                continue
        if len(ids) > max_kept_tokens:
            max_kept_tokens = len(ids)
        attn_mask = encoded.get("attention_mask")
        tokenized_records.append(
            {
                "input_ids": ids,
                "attention_mask": list(attn_mask) if attn_mask is not None else [1] * len(ids),
            }
        )

    filter_stats = {
        "total_rows": len(rows),
        "kept": len(tokenized_records),
        "skipped_over_length": skipped_over_length,
        "skipped_no_assistant": skipped_no_assistant,
        "max_kept_tokens": max_kept_tokens,
        "max_dropped_tokens": max_dropped_tokens,
    }
    return tokenized_records, filter_stats


def run_training(cfg: SFTTrainConfig) -> Path:
    """Execute full QLoRA SFT training on GPU."""
    import peft
    import torch
    from datasets import Dataset
    from packaging.version import Version
    from peft import LoraConfig
    from transformers import (
        AutoConfig,
        AutoModelForMultimodalLM,
        AutoProcessor,
        BitsAndBytesConfig,
        TrainerCallback,
    )
    from trl import SFTConfig, SFTTrainer

    if "gemma-4" in cfg.base_model.lower() and Version(peft.__version__) < Version("0.19.0"):
        raise RuntimeError(
            f"peft>=0.19.0 is required for native Gemma 4 LoRA defaults; found {peft.__version__}"
        )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_gcs_cache"

    train_path = resolve_input_file(cfg.train_file, cache_dir, cfg.gcs_uri)
    val_path = (
        resolve_input_file(cfg.val_file, cache_dir, cfg.gcs_uri) if cfg.val_file else None
    )

    processor = AutoProcessor.from_pretrained(cfg.base_model)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
    )

    resolved_attn = resolve_attn_implementation(cfg.attn_implementation, cfg.base_model)
    try:
        model = AutoModelForMultimodalLM.from_pretrained(
            cfg.base_model,
            quantization_config=bnb_config,
            device_map="auto",
            dtype=torch.bfloat16,
            attn_implementation=resolved_attn,
        )
    except (TypeError, ValueError) as exc:
        if not isinstance(resolved_attn, dict):
            raise
        print(
            f"[ATTN] Direct dict attn_implementation failed ({exc}); "
            "falling back to per-subconfig AutoConfig override."
        )
        model_cfg = AutoConfig.from_pretrained(cfg.base_model)
        for sub_name, sub_attn in resolved_attn.items():
            sub_cfg = getattr(model_cfg, sub_name, None)
            if sub_cfg is not None:
                setattr(sub_cfg, "_attn_implementation", sub_attn)
        model = AutoModelForMultimodalLM.from_pretrained(
            cfg.base_model,
            config=model_cfg,
            quantization_config=bnb_config,
            device_map="auto",
            dtype=torch.bfloat16,
        )

    actual_attn = _describe_model_attn(model)
    print(f"[ATTN] Requested={cfg.attn_implementation} | Resolved={json.dumps(actual_attn)}")
    model.config.use_cache = False
    model.enable_input_require_grads()

    lora_config = LoraConfig(**build_lora_config_dict(cfg))

    def _build_dataset(
        jsonl_path: Path, split_name: str, *, log_preview: bool = False
    ) -> tuple[Dataset, dict[str, Any]]:
        rows = load_jsonl_rows(jsonl_path)
        markers = Gemma4TurnTokenIds.from_tokenizer(tokenizer)
        tokenized_records, filter_stats = tokenize_and_filter_sft_rows(
            rows,
            processor=processor,
            tokenizer=tokenizer,
            markers=markers,
            max_seq_len=cfg.max_seq_len,
            enable_thinking=cfg.enable_thinking,
            assistant_only_loss=cfg.assistant_only_loss,
        )

        if filter_stats["skipped_over_length"]:
            print(
                f"[WARN] Dropped {filter_stats['skipped_over_length']} over-length examples in "
                f"{split_name} (exceeded max_seq_len={cfg.max_seq_len}, "
                f"max_dropped_tokens={filter_stats['max_dropped_tokens']}); truncation is disabled.",
                file=sys.stderr,
            )
        if filter_stats["skipped_no_assistant"]:
            print(
                f"[WARN] Dropped {filter_stats['skipped_no_assistant']} examples in {split_name} "
                "with zero trainable assistant tokens.",
                file=sys.stderr,
            )
        if not tokenized_records:
            raise ValueError(f"No usable SFT training records loaded from {jsonl_path}")

        mask_stats = compute_trainable_token_stats(
            tokenized_records,
            markers,
            assistant_only_loss=cfg.assistant_only_loss,
        )
        mask_stats["length_filter"] = filter_stats
        print(
            f"[MASK_STATS:{split_name}] examples={mask_stats['num_examples']} "
            f"total_tokens={mask_stats['total_tokens']} "
            f"trainable_tokens={mask_stats['trainable_tokens']} "
            f"trainable_pct={mask_stats['trainable_pct']:.2f}% "
            f"(per-example ratio min={mask_stats['per_example_ratio_min']:.4f}, "
            f"median={mask_stats['per_example_ratio_median']:.4f}, "
            f"max={mask_stats['per_example_ratio_max']:.4f}; "
            f"trainable_tok min={mask_stats['per_example_trainable_min']}, "
            f"median={mask_stats['per_example_trainable_median']}, "
            f"max={mask_stats['per_example_trainable_max']}; "
            f"zero_trainable={mask_stats['zero_trainable_examples']})"
        )

        if log_preview:
            preview_idx = select_preview_sample_index(tokenized_records, markers)
            preview_ids = tokenized_records[preview_idx]["input_ids"]
            preview_labels = (
                mask_gemma4_non_assistant_labels(preview_ids, markers)
                if cfg.assistant_only_loss
                else list(preview_ids)
            )
            preview_text = format_masked_sample_preview(preview_ids, preview_labels, tokenizer)
            print(f"[MASK_PREVIEW:{split_name} idx={preview_idx}]\n{preview_text}")

        return Dataset.from_list(tokenized_records), mask_stats

    train_dataset, train_mask_stats = _build_dataset(train_path, "train", log_preview=True)
    eval_dataset: Dataset | None = None
    eval_mask_stats: dict[str, Any] | None = None
    if val_path:
        eval_dataset, eval_mask_stats = _build_dataset(val_path, "val", log_preview=False)

    callbacks: list[Any] = []
    if cfg.gcs_uri:
        gcs_ckpt_uri = f"{cfg.gcs_uri}/checkpoints"

        class GCSSyncCallback(TrainerCallback):
            def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
                ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                if ckpt_dir.exists():
                    dest_uri = f"{gcs_ckpt_uri}/{ckpt_dir.name}"
                    print(f"[GCS] Syncing {ckpt_dir} -> {dest_uri}/")
                    gcs_upload_dir_contents(ckpt_dir, dest_uri)

        callbacks.append(GCSSyncCallback())

    use_best = bool(eval_dataset is not None and cfg.load_best_model_at_end)
    eff_eval_steps = cfg.eval_steps if eval_dataset is not None else None
    eff_save_steps = cfg.save_steps
    if use_best and eff_eval_steps is not None and (eff_save_steps % eff_eval_steps != 0):
        print(
            f"[WARN] save_steps ({eff_save_steps}) is not a multiple of eval_steps ({eff_eval_steps}) "
            f"with load_best_model_at_end=True; aligning save_steps={eff_eval_steps}.",
            flush=True,
        )
        eff_save_steps = eff_eval_steps

    sft_args = SFTConfig(
        output_dir=str(out_dir),
        run_name=cfg.run_name,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size or cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        group_by_length=cfg.group_by_length,
        learning_rate=cfg.lr,
        warmup_steps=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=cfg.max_seq_len,
        packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        logging_steps=cfg.logging_steps,
        save_strategy="steps",
        save_steps=eff_save_steps,
        save_total_limit=3,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=eff_eval_steps,
        load_best_model_at_end=use_best,
        metric_for_best_model="eval_loss" if use_best else None,
        greater_is_better=False if use_best else None,
        seed=cfg.seed,
        report_to=cfg.report_to,
        remove_unused_columns=False,
    )

    collator = (
        _make_assistant_only_collator(tokenizer)
        if cfg.assistant_only_loss
        else _make_gemma4_fallback_collator(tokenizer)
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=callbacks,
    )

    lora_module_paths = sorted(
        {
            ".".join(parts[: parts.index("lora_A")])
            for name, _ in trainer.model.named_parameters()
            if "lora_A" in (parts := name.split(".")) and parts.index("lora_A") > 0
        }
    )
    lora_leaf_names = validate_lm_only_lora_module_paths(lora_module_paths)
    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    print(
        f"[LORA] target_modules={cfg.target_modules} | matched_modules={len(lora_module_paths)} | "
        f"matched_leaf_types={lora_leaf_names} | "
        f"trainable_params={trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / max(1, total_params):.3f}%)"
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.monotonic()
    trainer.train()
    elapsed = time.monotonic() - t0
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    global_steps = int(getattr(trainer.state, "global_step", 0) or 0)
    sec_per_step = round(elapsed / global_steps, 2) if global_steps > 0 else 0.0
    print(
        f"[BENCH] steps={global_steps} elapsed_s={elapsed:.2f} sec_per_step={sec_per_step:.2f} "
        f"peak_vram_mib={peak_vram_mib:.1f}"
    )

    adapter_dir = out_dir / "final_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    best_ckpt = getattr(trainer.state, "best_model_checkpoint", None)
    best_eval_loss = getattr(trainer.state, "best_metric", None)
    log_history = list(getattr(trainer.state, "log_history", []) or [])
    train_loss_curve = [
        {"step": int(e["step"]), "loss": float(e["loss"])}
        for e in log_history
        if "loss" in e and "step" in e
    ]
    eval_loss_curve = [
        {"step": int(e["step"]), "eval_loss": float(e["eval_loss"])}
        for e in log_history
        if "eval_loss" in e and "step" in e
    ]

    manifest = {
        "stage": "sft_qlora",
        "run_name": cfg.run_name,
        "base_model": cfg.base_model,
        "train_examples": len(train_dataset),
        "eval_examples": len(eval_dataset) if eval_dataset is not None else 0,
        "train_mask_stats": train_mask_stats,
        "eval_mask_stats": eval_mask_stats,
        "resolved_attn": actual_attn,
        "lora_matched_module_count": len(lora_module_paths),
        "lora_matched_leaf_types": lora_leaf_names,
        "lm_only_lora_verified": True,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "global_steps": global_steps,
        "best_model_checkpoint": best_ckpt,
        "best_eval_loss": best_eval_loss,
        "train_loss_curve": train_loss_curve,
        "eval_loss_curve": eval_loss_curve,
        "elapsed_seconds": round(elapsed, 2),
        "sec_per_step": sec_per_step,
        "peak_vram_mib": peak_vram_mib,
        "config": asdict(cfg),
    }
    manifest_path = adapter_dir / "training_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if cfg.gcs_uri:
        gcs_adapter_uri = f"{cfg.gcs_uri}/adapter"
        print(f"[GCS] Uploading final adapter {adapter_dir} -> {gcs_adapter_uri}/")
        gcs_upload_dir_contents(adapter_dir, gcs_adapter_uri)

    return adapter_dir


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_args(argv)
    if cfg.dry_run:
        run_dry_run(cfg)
        return 0
    run_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
