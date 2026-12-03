#!/usr/bin/env python3
"""Headless DPO trainer for Capri Gemma 4 E4B (Stage 2 post-SFT alignment).

Loads the base model (default ``google/gemma-4-E4B-it``) + Stage 1 SFT LoRA adapter
in either:
- ``--adapter-mode stacked`` (default, ideal for L4 24GB): 4-bit NF4 base + trainable
  ``"train"`` LoRA initialized from the SFT adapter + frozen ``"ref"`` LoRA copy of the
  same SFT adapter (zero extra reference model VRAM!).
- ``--adapter-mode merge`` (ideal for A100/H100): BF16 base with SFT adapter merged via
  ``merge_and_unload()`` + fresh DPO LoRA (implicit reference via adapter disabling).

Trains on on-policy ``(prompt, chosen, rejected)`` JSONL preference pairs with:
- ``beta=0.1``, ``lr=5e-6``, ``bf16=True``, ``enable_thinking=False``
- GCS download/sync (``--gcs-uri``) and offline ``--dry-run`` validation.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_BASE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_MULTIMODAL_EXCLUDE_REGEX = (
    r".*(vision_tower|audio_tower|embed_vision|embed_audio|"
    r"multi_modal_projector|vision_model|audio_model|"
    r"relative_k_proj|input_proj|output_proj|embedding_projection).*"
)
DEFAULT_LOCAL_TEMPLATE = Path(
    str(Path.home() / ".local/share/b12/tokenizers/gemma4-12b") + "/"
    "43c9d014b231474fa7212dbb48a762566c2b255d/chat_template.jinja"
)


@dataclass(frozen=True)
class DPOTrainConfig:
    base_model: str
    sft_adapter: str | None
    adapter_mode: str
    train_file: str
    val_file: str | None
    output_dir: str
    gcs_uri: str | None
    run_name: str
    beta: float
    loss_type: str
    lr: float
    epochs: float
    max_steps: int
    batch_size: int
    grad_accum: int
    max_length: int
    max_prompt_length: int
    warmup_ratio: float
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str] | str | None
    enable_thinking: bool
    attn_implementation: str
    logging_steps: int
    save_steps: int
    seed: int
    report_to: str
    dry_run: bool


def parse_target_modules(raw: str | None) -> list[str] | str | None:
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
        description="Headless DPO trainer on top of SFT adapter for Capri Gemma 4 E4B."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config file providing default DPO hyperparameters (CLI flags override).",
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--sft-adapter",
        default=None,
        help="Path or gs:// URI to Stage 1 SFT LoRA adapter directory.",
    )
    parser.add_argument(
        "--adapter-mode",
        default="stacked",
        choices=["stacked", "merge"],
        help="stacked: 4-bit base + trainable/ref SFT LoRA (L4 24GB safe); "
        "merge: BF16 base + merge_and_unload() + fresh DPO LoRA (A100/H100).",
    )
    parser.add_argument("--train-file", default="data/dpo_train.jsonl")
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--output-dir", default="./outputs/dpo")
    parser.add_argument(
        "--gcs-uri",
        default=None,
        help="Optional GCS run URI, e.g. gs://<bucket>/capri-gemma4-e4b/<run_name>.",
    )
    parser.add_argument("--run-name", default="capri-gemma4-e4b-dpo")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument(
        "--loss-type",
        default="sigmoid",
        choices=["sigmoid", "ipo", "hinge"],
    )
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=6144)
    parser.add_argument("--max-prompt-length", type=int, default=4608)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default=None,
        help="Optional LoRA target_modules override (used in --adapter-mode merge).",
    )
    parser.add_argument(
        "--attn-implementation",
        default="sdpa",
        choices=["eager", "sdpa"],
    )
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> DPOTrainConfig:
    parser = build_parser()
    pre_args, _ = parser.parse_known_args(argv)
    if pre_args.config:
        cfg_data = json.loads(Path(pre_args.config).read_text(encoding="utf-8"))
        if not isinstance(cfg_data, dict):
            raise ValueError(f"--config must be a JSON object: {pre_args.config}")
        valid_dests = {a.dest for a in parser._actions}
        defaults_to_set = {k: v for k, v in cfg_data.items() if k in valid_dests}
        parser.set_defaults(**defaults_to_set)
    args = parser.parse_args(argv)
    if args.beta <= 0:
        raise ValueError(f"--beta must be > 0, got {args.beta}")
    if args.lr <= 0:
        raise ValueError(f"--lr must be > 0, got {args.lr}")
    if args.max_prompt_length >= args.max_length:
        raise ValueError(
            f"--max-prompt-length ({args.max_prompt_length}) must be < --max-length ({args.max_length})"
        )
    if args.gcs_uri and not args.gcs_uri.startswith("gs://"):
        raise ValueError(f"--gcs-uri must start with gs://, got {args.gcs_uri}")

    return DPOTrainConfig(
        base_model=args.base_model,
        sft_adapter=args.sft_adapter,
        adapter_mode=args.adapter_mode,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        gcs_uri=args.gcs_uri.rstrip("/") if args.gcs_uri else None,
        run_name=args.run_name,
        beta=args.beta,
        loss_type=args.loss_type,
        lr=args.lr,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        warmup_ratio=args.warmup_ratio,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=parse_target_modules(args.target_modules),
        enable_thinking=False,
        attn_implementation=args.attn_implementation,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        seed=args.seed,
        report_to=args.report_to,
        dry_run=args.dry_run,
    )


def gcs_cp(src: str, dst: str, recursive: bool = False) -> None:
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
        raise RuntimeError("Neither `gcloud` nor `gsutil` is available on PATH.")
    subprocess.run(cmd, check=True)


def gcs_upload_dir_contents(local_dir: Path, gcs_dest_uri: str) -> None:
    """Upload all entries inside ``local_dir`` to ``gcs_dest_uri/`` without nesting on re-runs."""
    base_dest = gcs_dest_uri.rstrip("/")
    for entry in sorted(local_dir.iterdir()):
        if entry.is_dir():
            gcs_upload_dir_contents(entry, f"{base_dest}/{entry.name}")
        else:
            gcs_cp(str(entry), f"{base_dest}/{entry.name}", recursive=False)


def resolve_path(
    path_or_uri: str,
    cache_dir: Path,
    is_dir: bool = False,
    gcs_uri: str | None = None,
) -> Path:
    if path_or_uri.startswith("gs://"):
        cache_dir.mkdir(parents=True, exist_ok=True)
        name = Path(path_or_uri.rstrip("/")).name or "artifact"
        target = cache_dir / name
        if is_dir:
            target.mkdir(parents=True, exist_ok=True)
            gcs_cp(path_or_uri.rstrip("/") + "/*", str(target), recursive=True)
        else:
            gcs_cp(path_or_uri, str(target), recursive=False)
        return target
    local = Path(path_or_uri)
    if local.exists():
        return local
    if not is_dir and gcs_uri:
        cache_dir.mkdir(parents=True, exist_ok=True)
        remote_candidate = f"{gcs_uri.rstrip('/')}/data/{local.name}"
        target = cache_dir / local.name
        gcs_cp(remote_candidate, str(target), recursive=False)
        return target
    raise FileNotFoundError(f"Path not found: {path_or_uri}")


def build_lora_config_dict(cfg: DPOTrainConfig) -> dict[str, Any]:
    """Return LoraConfig kwargs, excluding multimodal towers when ``all-linear`` is selected."""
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


def resolve_attn_implementation(attn_implementation: str, base_model: str) -> str | dict[str, str]:
    if attn_implementation == "sdpa":
        lowered = base_model.lower()
        if "gemma-4" in lowered or "bolt-e4b" in lowered:
            return {"text_config": "sdpa", "vision_config": "eager", "audio_config": "eager"}
    return attn_implementation


def _zeros_like_tensor(tensor: Any) -> Any:
    try:
        import torch

        if isinstance(tensor, torch.Tensor):
            return torch.zeros_like(tensor)
    except ImportError:
        pass
    if hasattr(tensor, "new_zeros") and hasattr(tensor, "shape"):
        return tensor.new_zeros(tensor.shape)
    if isinstance(tensor, list):
        return [_zeros_like_tensor(x) for x in tensor]
    return 0


def inject_gemma4_token_type_ids(inputs: dict[str, Any]) -> dict[str, Any]:
    """Inject zero ``mm_token_type_ids`` and ``token_type_ids`` for every ``*_input_ids`` / ``input_ids``."""
    if not isinstance(inputs, dict):
        return inputs
    for key in list(inputs.keys()):
        tensor = inputs[key]
        if tensor is None:
            continue
        if key == "input_ids":
            prefix = ""
        elif key.endswith("_input_ids"):
            prefix = key[: -len("_input_ids")] + "_"
        else:
            continue
        mm_key = f"{prefix}mm_token_type_ids"
        tt_key = f"{prefix}token_type_ids"
        if inputs.get(mm_key) is None:
            inputs[mm_key] = _zeros_like_tensor(tensor)
        if inputs.get(tt_key) is None:
            inputs[tt_key] = _zeros_like_tensor(tensor)
    return inputs


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for raw in messages:
        msg = copy.deepcopy(raw)
        msg.pop("reasoning", None)
        msg.pop("reasoning_content", None)
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                s = fn["arguments"].strip()
                fn["arguments"] = json.loads(s) if s else {}
        cleaned.append(msg)
    return cleaned


def _format_gemma4_arg(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, str):
        return f'<|"|>{val}<|"|>'
    if isinstance(val, list):
        return "[" + ",".join(_format_gemma4_arg(v) for v in val) + "]"
    if isinstance(val, dict):
        items = ",".join(
            f"{k}:{_format_gemma4_arg(v)}" for k, v in sorted(val.items())
        )
        return "{" + items + "}"
    return str(val)


def _is_tool_call_only_completion(completion: Any) -> bool:
    """Return True if ``completion`` ends in a tool call without assistant prose."""
    if isinstance(completion, dict):
        has_tc = bool(completion.get("tool_calls"))
        has_content = bool(str(completion.get("content") or "").strip())
        return has_tc and not has_content
    if isinstance(completion, list) and completion:
        return _is_tool_call_only_completion(completion[-1])
    if isinstance(completion, str):
        s = completion.strip()
        return s.endswith("<tool_call|>")
    return False


def render_completion_text(completion: Any) -> str:
    """Convert a chosen/rejected field (str, assistant dict, or message list) to Gemma 4 turn text.

    Tool-call-only completions end cleanly at ``<tool_call|>`` (no trailing ``<turn|>\\n``).
    """
    tool_call_only = _is_tool_call_only_completion(completion)
    if isinstance(completion, str):
        text = completion
    elif isinstance(completion, dict):
        parts: list[str] = []
        for tc in completion.get("tool_calls") or []:
            fn = tc["function"]
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            kv = ",".join(f"{k}:{_format_gemma4_arg(v)}" for k, v in sorted(args.items()))
            parts.append(f"<|tool_call>call:{fn['name']}{{{kv}}}<tool_call|>")
        if completion.get("content"):
            parts.append(str(completion["content"]).strip())
        text = "".join(parts)
    elif isinstance(completion, list):
        text = "".join(render_completion_text(item) for item in completion)
    else:
        raise ValueError(f"Unsupported DPO completion type: {type(completion).__name__}")

    text = text.strip()
    if not text:
        raise ValueError("DPO completion (chosen/rejected) must not be empty")
    if tool_call_only:
        if text.endswith("<|tool_response>"):
            text = text[: -len("<|tool_response>")].rstrip()
        if text.endswith("<turn|>"):
            text = text[: -len("<turn|>")].rstrip()
        return text
    if not text.endswith("<turn|>") and not text.endswith("<turn|>\n"):
        text = f"{text}<turn|>\n"
    return text


def _completion_to_messages(completion: Any) -> list[dict[str, Any]] | None:
    """Convert structured dict/list (or plain prose str) completion into normalized assistant messages."""
    if isinstance(completion, dict):
        msg = {"role": "assistant", **completion}
        return _normalize_messages([msg])
    if isinstance(completion, list) and completion and all(isinstance(x, dict) for x in completion):
        return _normalize_messages(
            [{"role": "assistant", **m} if "role" not in m else m for m in completion]
        )
    if isinstance(completion, str):
        stripped = completion.strip()
        if not stripped:
            raise ValueError("DPO completion (chosen/rejected) must not be empty")
        # Pre-rendered Gemma 4 wire strings bypass chat_template wrapping
        if "<|tool_call>" in stripped or "<turn|>" in stripped or "<|tool_response>" in stripped:
            return None
        return [{"role": "assistant", "content": stripped}]
    return None


def _render_completion_with_processor(
    prompt_msgs: list[dict[str, Any]],
    prompt_text: str,
    completion: Any,
    processor: Any,
    tools: list[dict[str, Any]] | None,
    enable_thinking: bool,
) -> str:
    """Render completion via ``processor.apply_chat_template`` minus prompt prefix."""
    comp_msgs = _completion_to_messages(completion)
    if comp_msgs is None:
        return render_completion_text(completion)

    full_text = processor.apply_chat_template(
        prompt_msgs + comp_msgs,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    if full_text.startswith(prompt_text):
        rendered = full_text[len(prompt_text) :]
    else:
        prompt_no_gen = processor.apply_chat_template(
            prompt_msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )
        if full_text.startswith(prompt_no_gen):
            rendered = full_text[len(prompt_no_gen) :]
            if rendered.startswith("<|turn>model\n"):
                rendered = rendered[len("<|turn>model\n") :]
            if rendered.startswith("<|channel>thought\n<channel|>"):
                rendered = rendered[len("<|channel>thought\n<channel|>") :]
        else:
            return render_completion_text(completion)

    if _is_tool_call_only_completion(comp_msgs):
        rendered = rendered.rstrip()
        if rendered.endswith("<|tool_response>"):
            rendered = rendered[: -len("<|tool_response>")].rstrip()
        if rendered.endswith("<turn|>"):
            rendered = rendered[: -len("<turn|>")].rstrip()
        if not rendered:
            raise ValueError("DPO completion (chosen/rejected) must not be empty")
        return rendered

    rendered = rendered.lstrip("\n")
    if not rendered.strip():
        raise ValueError("DPO completion (chosen/rejected) must not be empty")
    return rendered


def format_dpo_pair(
    row: dict[str, Any],
    processor: Any | None = None,
    enable_thinking: bool = False,
) -> dict[str, str]:
    """Normalize one ``(prompt, chosen, rejected)`` JSONL row for ``trl.DPOTrainer``."""
    raw_prompt = row.get("prompt")
    tools = row.get("tools") or None
    prompt_msgs: list[dict[str, Any]] | None = None

    if isinstance(raw_prompt, list):
        prompt_msgs = _normalize_messages(raw_prompt)
        if processor is not None:
            prompt_text = processor.apply_chat_template(
                prompt_msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        else:
            # Offline dry-run structural prompt matching Gemma 4 add_generation_prompt=True
            parts = ["<bos>"]
            for m in prompt_msgs:
                role = "model" if m["role"] == "assistant" else m["role"]
                parts.append(f"<|turn>{role}\n{m.get('content', '')}<turn|>\n")
            parts.append("<|turn>model\n")
            if not enable_thinking:
                parts.append("<|channel>thought\n<channel|>")
            prompt_text = "".join(parts)
    elif isinstance(raw_prompt, str) and raw_prompt.strip():
        prompt_text = raw_prompt
    else:
        raise ValueError("DPO row must have non-empty string or message-list 'prompt'")

    if processor is not None and prompt_msgs is not None:
        chosen_text = _render_completion_with_processor(
            prompt_msgs, prompt_text, row["chosen"], processor, tools, enable_thinking
        )
        rejected_text = _render_completion_with_processor(
            prompt_msgs, prompt_text, row["rejected"], processor, tools, enable_thinking
        )
    else:
        chosen_text = render_completion_text(row["chosen"])
        rejected_text = render_completion_text(row["rejected"])

    if chosen_text == rejected_text:
        raise ValueError("DPO pair has identical 'chosen' and 'rejected' completions")

    return {
        "prompt": prompt_text,
        "chosen": chosen_text,
        "rejected": rejected_text,
    }


def load_jsonl_rows(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if limit is not None and len(rows) >= limit:
                break
    return rows


def run_dry_run(cfg: DPOTrainConfig) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "mode": "dry_run",
        "stage": "dpo",
        "config": asdict(cfg),
        "dpo_trainer": {
            "beta": cfg.beta,
            "loss_type": cfg.loss_type,
            "learning_rate": cfg.lr,
            "bf16": True,
            "enable_thinking": cfg.enable_thinking,
            "adapter_mode": cfg.adapter_mode,
        },
        "pairs_checked": 0,
        "pair_previews": [],
    }
    train_path = Path(cfg.train_file)
    if not cfg.train_file.startswith("gs://") and train_path.exists():
        rows = load_jsonl_rows(train_path, limit=3)
        for idx, row in enumerate(rows):
            pair = format_dpo_pair(row, processor=None, enable_thinking=cfg.enable_thinking)
            summary["pairs_checked"] += 1
            summary["pair_previews"].append(
                {
                    "index": idx,
                    "prompt_chars": len(pair["prompt"]),
                    "chosen_chars": len(pair["chosen"]),
                    "rejected_chars": len(pair["rejected"]),
                }
            )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def run_training(cfg: DPOTrainConfig) -> Path:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import (
        AutoModelForMultimodalLM,
        AutoProcessor,
        BitsAndBytesConfig,
        TrainerCallback,
    )
    from trl import DPOConfig, DPOTrainer

    class Gemma4DPOTrainer(DPOTrainer):
        """DPOTrainer subclass injecting zero ``mm_token_type_ids`` / ``token_type_ids`` for Gemma 4."""

        def _prepare_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
            prepared = super()._prepare_inputs(inputs)
            return inject_gemma4_token_type_ids(prepared)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_gcs_cache"

    train_path = resolve_path(cfg.train_file, cache_dir, is_dir=False, gcs_uri=cfg.gcs_uri)
    val_path = (
        resolve_path(cfg.val_file, cache_dir, is_dir=False, gcs_uri=cfg.gcs_uri)
        if cfg.val_file
        else None
    )
    adapter_path = (
        resolve_path(cfg.sft_adapter, cache_dir / "sft_adapter", is_dir=True)
        if cfg.sft_adapter
        else None
    )

    processor = AutoProcessor.from_pretrained(cfg.base_model)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    peft_config = None
    dpo_extra_kwargs: dict[str, Any] = {}

    resolved_attn = resolve_attn_implementation(cfg.attn_implementation, cfg.base_model)
    if cfg.adapter_mode == "stacked":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16,
        )
        base_model = AutoModelForMultimodalLM.from_pretrained(
            cfg.base_model,
            quantization_config=bnb_config,
            device_map="auto",
            dtype=torch.bfloat16,
            attn_implementation=resolved_attn,
        )
        base_model.config.use_cache = False
        base_model.enable_input_require_grads()

        if adapter_path is not None:
            model = PeftModel.from_pretrained(
                base_model, str(adapter_path), is_trainable=True, adapter_name="train"
            )
            model.load_adapter(str(adapter_path), adapter_name="ref")
            dpo_extra_kwargs["model_adapter_name"] = "train"
            dpo_extra_kwargs["ref_adapter_name"] = "ref"
        else:
            model = base_model
            peft_config = LoraConfig(**build_lora_config_dict(cfg))
    else:
        # Merge SFT LoRA into BF16 base, then train a fresh DPO LoRA (implicit ref = merged SFT)
        base_model = AutoModelForMultimodalLM.from_pretrained(
            cfg.base_model,
            device_map="auto",
            dtype=torch.bfloat16,
            attn_implementation=resolved_attn,
        )
        if adapter_path is not None:
            merged_peft = PeftModel.from_pretrained(base_model, str(adapter_path))
            model = merged_peft.merge_and_unload()
        else:
            model = base_model
        model.config.use_cache = False
        model.enable_input_require_grads()
        peft_config = LoraConfig(**build_lora_config_dict(cfg))

    def _build_dpo_dataset(path: Path) -> Dataset:
        rows = load_jsonl_rows(path)
        formatted: list[dict[str, str]] = []
        skipped_overlong = 0
        for r in rows:
            pair = format_dpo_pair(r, processor=processor, enable_thinking=cfg.enable_thinking)
            prompt_len = len(tokenizer.encode(pair["prompt"], add_special_tokens=False))
            if prompt_len > cfg.max_prompt_length:
                skipped_overlong += 1
                continue
            formatted.append(pair)
        if skipped_overlong:
            print(
                f"[WARN] Skipped {skipped_overlong} DPO pairs whose prompt exceeded "
                f"max_prompt_length={cfg.max_prompt_length}.",
                file=sys.stderr,
            )
        if not formatted:
            raise ValueError(f"No usable DPO pairs found in {path}")
        return Dataset.from_list(formatted)

    train_dataset = _build_dpo_dataset(train_path)
    eval_dataset = _build_dpo_dataset(val_path) if val_path else None

    callbacks: list[Any] = []
    if cfg.gcs_uri:
        gcs_ckpt_uri = f"{cfg.gcs_uri}/dpo_checkpoints"

        class GCSSyncCallback(TrainerCallback):
            def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
                ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                if ckpt_dir.exists():
                    dest_uri = f"{gcs_ckpt_uri}/{ckpt_dir.name}"
                    print(f"[GCS] Syncing {ckpt_dir} -> {dest_uri}/")
                    gcs_upload_dir_contents(ckpt_dir, dest_uri)

        callbacks.append(GCSSyncCallback())

    dpo_args = DPOConfig(
        output_dir=str(out_dir),
        run_name=cfg.run_name,
        beta=cfg.beta,
        loss_type=cfg.loss_type,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        warmup_steps=cfg.warmup_ratio,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=cfg.max_length,
        logging_steps=cfg.logging_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=cfg.save_steps if eval_dataset is not None else None,
        seed=cfg.seed,
        report_to=cfg.report_to,
        **dpo_extra_kwargs,
    )

    trainer = Gemma4DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
    )

    t0 = time.monotonic()
    trainer.train()
    elapsed = time.monotonic() - t0

    adapter_dir = out_dir / "final_dpo_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    if cfg.adapter_mode == "stacked" and adapter_path is not None:
        # PEFT saves non-'default' adapters under <dir>/<adapter_name>/; hoist files to adapter_dir root
        # so downstream PeftModel.from_pretrained(base, adapter_dir) loads cleanly.
        staging_dir = out_dir / "_dpo_adapter_staging"
        trainer.model.save_pretrained(str(staging_dir), selected_adapters=["train"])
        src_sub = staging_dir / "train"
        src_dir = src_sub if src_sub.is_dir() else staging_dir
        for item in src_dir.iterdir():
            dst = adapter_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dst)
        shutil.rmtree(staging_dir, ignore_errors=True)
    else:
        trainer.model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    manifest = {
        "stage": "dpo",
        "run_name": cfg.run_name,
        "base_model": cfg.base_model,
        "sft_adapter": cfg.sft_adapter,
        "adapter_mode": cfg.adapter_mode,
        "train_pairs": len(train_dataset),
        "elapsed_seconds": round(elapsed, 2),
        "config": asdict(cfg),
    }
    (adapter_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if cfg.gcs_uri:
        gcs_adapter_uri = f"{cfg.gcs_uri}/dpo_adapter"
        print(f"[GCS] Uploading final DPO adapter -> {gcs_adapter_uri}/")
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
