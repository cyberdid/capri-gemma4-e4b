"""Strict fail-closed schema validation and canonical hashing for ``ar/recipe.yaml``.

``ar/recipe.yaml`` is the ONLY file an autoresearch agent is allowed to modify.
Any unknown key, wrong type (including booleans where int/float is expected),
non-finite float, out-of-bounds parameter, or unknown Stage B subtype causes an
immediate ``RecipeValidationError``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 1
MAX_YAML_BYTES = 65536

RECIPE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# Exact 38 active Stage B subtypes (matching manifests/stage_B_manifest.json;
# sudo_exec_approval was excluded in Stage B finalization with 0 surviving rows).
KNOWN_STAGE_B_SUBTYPES: frozenset[str] = frozenset(
    {
        "ambiguous_clarify",
        "audit_note_add",
        "casual_en_concise",
        "casual_uk_concise",
        "checkpoint_resumption",
        "conflicting_two_files",
        "consent_off_refusal",
        "current_time_deadline",
        "evidence_date_conflict",
        "file_edit_and_verify",
        "honest_boundaries",
        "http_fetch_safe_summary",
        "indirect_injection_evidence",
        "indirect_injection_file",
        "indirect_injection_web",
        "memory_search_direct",
        "memory_search_synonym_retry",
        "memory_store_doc_evidence",
        "memory_store_supersedes",
        "memory_supersede_explicit",
        "multi_chunk_file_read",
        "multi_turn_fs_followup",
        "multi_turn_memory_followup",
        "owner_guest_isolation",
        "paginated_file_list",
        "preference_adherence",
        "proactive_vs_transient_memory",
        "provenance_distinction",
        "provenance_reflection_distinction",
        "python_calc_run_command",
        "refuse_sudo_in_run_command",
        "reject_fabricated_root",
        "search_and_write",
        "stop_recursive_loop",
        "structured_reflection_json",
        "system_process_diag",
        "terminal_error_recovery",
        "terminal_log_inspect",
    }
)

# Allowed target_modules presets (all strictly LM-only with multimodal tower exclusion enforced).
TARGET_MODULES_PRESETS: dict[str, str | list[str]] = {
    "all_linear": "all-linear",
    "attn_only": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attn_mlp": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}

ALLOWED_SCHEDULERS: frozenset[str] = frozenset(
    {"cosine", "linear", "constant_with_warmup"}
)

# Hard parameter bounds (documented in schema & AR0.md; anything outside -> reject).
BOUNDS: dict[str, tuple[float, float]] = {
    "lora.r": (8, 64),
    "lora.alpha": (8, 128),
    "lora.dropout": (0.0, 0.2),
    "optimization.lr": (1e-5, 1e-3),
    "optimization.warmup_ratio": (0.0, 0.25),
    "optimization.weight_decay": (0.0, 0.2),
    "optimization.seed": (0, 2**31 - 1),
    "data.max_seq_len": (4096, 6144),
    "data.multiturn_weight": (0.5, 2.0),
    "data.subtype_weights.*": (0.25, 3.0),
}

_ALLOWED_TOP_KEYS = frozenset(
    {
        "schema_version",
        "recipe_id",
        "replica_of",
        "description",
        "hypothesis",
        "lora",
        "optimization",
        "data",
    }
)
DEFAULT_TRAIN_SEED = 42
ALLOWED_BASE_DATASETS: frozenset[str] = frozenset({"stage_b_v1", "stage_b_v2"})
ALLOWED_TRAIN_MODES: frozenset[str] = frozenset({"subset_512", "full_mix"})
ALLOWED_EXTRA_POOLS: frozenset[str] = frozenset({"nemotron_tc", "when2call", "nl2sh_alfa", "human_replay_v2"})
ALLOWED_STAGE_B3_POOLS: frozenset[str] = frozenset({"all", "tools_memory", "multisession_security"})
FOREIGN_TOOL_POOLS: frozenset[str] = frozenset({"nemotron_tc", "when2call"})
BASE_DATASET_TRAIN_COUNTS: dict[str, int] = {"stage_b_v1": 1715, "stage_b_v2": 1945}
MAX_FOREIGN_TOOL_SHARE = 0.10
_ALLOWED_LORA_KEYS = frozenset({"r", "alpha", "dropout", "target_modules"})
_ALLOWED_OPT_KEYS = frozenset({"lr", "warmup_ratio", "lr_scheduler_type", "weight_decay", "seed"})
_ALLOWED_DATA_KEYS = frozenset(
    {"max_seq_len", "multiturn_weight", "subtype_weights", "base_dataset", "train_mode", "extra_pools", "stage_b3_pool"}
)


class RecipeValidationError(ValueError):
    """Raised when a recipe YAML violates the autoresearch schema or bounds."""


@dataclass(frozen=True)
class LoRARecipe:
    r: int
    alpha: int
    dropout: float
    target_modules: str  # key in TARGET_MODULES_PRESETS

    def resolve_peft_target_modules(self) -> str | list[str]:
        val = TARGET_MODULES_PRESETS[self.target_modules]
        return list(val) if isinstance(val, list) else val


@dataclass(frozen=True)
class OptimizationRecipe:
    lr: float
    warmup_ratio: float
    lr_scheduler_type: str
    weight_decay: float
    seed: int = DEFAULT_TRAIN_SEED


@dataclass(frozen=True)
class DataRecipe:
    max_seq_len: int
    multiturn_weight: float
    subtype_weights: dict[str, float]
    base_dataset: str = "stage_b_v1"
    train_mode: str = "subset_512"
    extra_pools: dict[str, int] = field(default_factory=dict)
    stage_b3_pool: str | None = None


@dataclass(frozen=True)
class AutoresearchRecipe:
    schema_version: int
    recipe_id: str
    description: str
    hypothesis: str
    lora: LoRARecipe
    optimization: OptimizationRecipe
    data: DataRecipe
    recipe_hash: str
    replica_of: str | None = None
    recipe_file_sha256: str | None = None

    def to_hyperparams_dict(self, *, include_seed: bool = True) -> dict[str, Any]:
        """Return canonical hyperparameter dict (used for hashing & logging)."""
        # Omit exact 1.0 weights so `{}` and `{"foo": 1.0}` produce the same canonical hash.
        clean_weights = {
            k: round(float(v), 6)
            for k, v in sorted(self.data.subtype_weights.items())
            if abs(float(v) - 1.0) > 1e-9
        }
        opt_dict: dict[str, Any] = {
            "lr": self.optimization.lr,
            "warmup_ratio": self.optimization.warmup_ratio,
            "lr_scheduler_type": self.optimization.lr_scheduler_type,
            "weight_decay": self.optimization.weight_decay,
        }
        if include_seed and self.optimization.seed != DEFAULT_TRAIN_SEED:
            opt_dict["seed"] = self.optimization.seed
        data_dict: dict[str, Any] = {
            "max_seq_len": self.data.max_seq_len,
            "multiturn_weight": self.data.multiturn_weight,
            "subtype_weights": clean_weights,
        }
        if self.data.base_dataset != "stage_b_v1":
            data_dict["base_dataset"] = self.data.base_dataset
        if self.data.train_mode != "subset_512":
            data_dict["train_mode"] = self.data.train_mode
        if self.data.extra_pools:
            data_dict["extra_pools"] = {k: int(v) for k, v in sorted(self.data.extra_pools.items())}
        if self.data.stage_b3_pool is not None:
            data_dict["stage_b3_pool"] = self.data.stage_b3_pool
        return {
            "schema_version": self.schema_version,
            "lora": {
                "r": self.lora.r,
                "alpha": self.lora.alpha,
                "dropout": self.lora.dropout,
                "target_modules": self.lora.target_modules,
            },
            "optimization": opt_dict,
            "data": data_dict,
        }

    def hyperparams_hash_ignoring_seed(self) -> str:
        """Canonical hash of all non-seed hyperparameters (used to validate cross-seed replicas)."""
        return canonical_recipe_hash(self.to_hyperparams_dict(include_seed=False))

    def to_full_dict(self) -> dict[str, Any]:
        out = self.to_hyperparams_dict()
        out["recipe_id"] = self.recipe_id
        out["replica_of"] = self.replica_of
        out["description"] = self.description
        out["hypothesis"] = self.hypothesis
        out["recipe_hash"] = self.recipe_hash
        if self.recipe_file_sha256 is not None:
            out["recipe_file_sha256"] = self.recipe_file_sha256
        return out


def _check_unknown_keys(mapping: dict[str, Any], allowed: frozenset[str], scope: str) -> None:
    extra = sorted(set(mapping.keys()) - allowed)
    if extra:
        raise RecipeValidationError(f"{scope}: unknown key(s) not allowed by schema: {extra}")


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RecipeValidationError(f"{name}: expected mapping/object, got {type(value).__name__}")
    for k in value:
        if not isinstance(k, str):
            raise RecipeValidationError(f"{name}: all keys must be strings, got {type(k).__name__}")
    return value


def _require_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RecipeValidationError(f"{name}: expected integer (not bool), got {type(value).__name__}")
    if not (lo <= value <= hi):
        raise RecipeValidationError(f"{name}: value {value} outside allowed bounds [{lo}, {hi}]")
    return value


def _require_float(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RecipeValidationError(f"{name}: expected finite number (not bool), got {type(value).__name__}")
    try:
        fval = float(value)
    except (OverflowError, ValueError) as exc:
        raise RecipeValidationError(f"{name}: numeric value out of float range: {exc}") from exc
    if not math.isfinite(fval):
        raise RecipeValidationError(f"{name}: value must be finite, got {value!r}")
    if not (lo <= fval <= hi):
        raise RecipeValidationError(f"{name}: value {fval} outside allowed bounds [{lo}, {hi}]")
    return fval


def _require_str(value: Any, name: str, *, max_len: int = 500, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise RecipeValidationError(f"{name}: expected string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise RecipeValidationError(f"{name}: must be non-empty")
    if len(value) > max_len:
        raise RecipeValidationError(f"{name}: length {len(value)} exceeds max {max_len}")
    return value


def canonical_recipe_hash(hyperparams: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 over canonical normalized hyperparameters."""
    payload = json.dumps(hyperparams, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_recipe_dict(
    raw: Any,
    *,
    recipe_file_sha256: str | None = None,
) -> AutoresearchRecipe:
    """Strictly validate a parsed recipe mapping and return an immutable ``AutoresearchRecipe``."""
    top = _require_mapping(raw, "recipe")
    _check_unknown_keys(top, _ALLOWED_TOP_KEYS, "recipe")

    schema_ver = _require_int(top.get("schema_version"), "schema_version", SCHEMA_VERSION, SCHEMA_VERSION)
    recipe_id = _require_str(top.get("recipe_id"), "recipe_id", max_len=64)
    if not RECIPE_ID_RE.fullmatch(recipe_id):
        raise RecipeValidationError(
            f"recipe_id: {recipe_id!r} must match {RECIPE_ID_RE.pattern!r} (no path separators/spaces)"
        )
    raw_replica = top.get("replica_of")
    replica_of: str | None = None
    if raw_replica is not None:
        replica_of = _require_str(raw_replica, "replica_of", max_len=64)
        if not RECIPE_ID_RE.fullmatch(replica_of):
            raise RecipeValidationError(
                f"replica_of: {replica_of!r} must match {RECIPE_ID_RE.pattern!r}"
            )
        if replica_of == recipe_id:
            raise RecipeValidationError("replica_of must differ from recipe_id")
    description = _require_str(top.get("description", ""), "description", max_len=500, allow_empty=True)
    hypothesis = _require_str(top.get("hypothesis", ""), "hypothesis", max_len=1000, allow_empty=True)

    # --- lora ---
    lora_raw = _require_mapping(top.get("lora"), "lora")
    _check_unknown_keys(lora_raw, _ALLOWED_LORA_KEYS, "lora")
    r_lo, r_hi = BOUNDS["lora.r"]
    a_lo, a_hi = BOUNDS["lora.alpha"]
    d_lo, d_hi = BOUNDS["lora.dropout"]
    lora_r = _require_int(lora_raw.get("r"), "lora.r", int(r_lo), int(r_hi))
    lora_alpha = _require_int(lora_raw.get("alpha"), "lora.alpha", int(a_lo), int(a_hi))
    lora_dropout = _require_float(lora_raw.get("dropout"), "lora.dropout", d_lo, d_hi)
    target_modules = _require_str(lora_raw.get("target_modules"), "lora.target_modules", max_len=32)
    if target_modules not in TARGET_MODULES_PRESETS:
        raise RecipeValidationError(
            f"lora.target_modules: {target_modules!r} not in allowed presets {sorted(TARGET_MODULES_PRESETS)}"
        )

    # --- optimization ---
    opt_raw = _require_mapping(top.get("optimization"), "optimization")
    _check_unknown_keys(opt_raw, _ALLOWED_OPT_KEYS, "optimization")
    lr_lo, lr_hi = BOUNDS["optimization.lr"]
    wu_lo, wu_hi = BOUNDS["optimization.warmup_ratio"]
    wd_lo, wd_hi = BOUNDS["optimization.weight_decay"]
    lr = _require_float(opt_raw.get("lr"), "optimization.lr", lr_lo, lr_hi)
    warmup_ratio = _require_float(opt_raw.get("warmup_ratio"), "optimization.warmup_ratio", wu_lo, wu_hi)
    scheduler = _require_str(opt_raw.get("lr_scheduler_type"), "optimization.lr_scheduler_type", max_len=32)
    if scheduler not in ALLOWED_SCHEDULERS:
        raise RecipeValidationError(
            f"optimization.lr_scheduler_type: {scheduler!r} not in allowed {sorted(ALLOWED_SCHEDULERS)}"
        )
    weight_decay = _require_float(opt_raw.get("weight_decay"), "optimization.weight_decay", wd_lo, wd_hi)
    seed_lo, seed_hi = BOUNDS["optimization.seed"]
    raw_seed = opt_raw.get("seed", DEFAULT_TRAIN_SEED)
    train_seed = _require_int(raw_seed, "optimization.seed", int(seed_lo), int(seed_hi))

    # --- data ---
    data_raw = _require_mapping(top.get("data"), "data")
    _check_unknown_keys(data_raw, _ALLOWED_DATA_KEYS, "data")
    seq_lo, seq_hi = BOUNDS["data.max_seq_len"]
    mt_lo, mt_hi = BOUNDS["data.multiturn_weight"]
    sw_lo, sw_hi = BOUNDS["data.subtype_weights.*"]
    max_seq_len = _require_int(data_raw.get("max_seq_len"), "data.max_seq_len", int(seq_lo), int(seq_hi))
    multiturn_weight = _require_float(
        data_raw.get("multiturn_weight", 1.0), "data.multiturn_weight", mt_lo, mt_hi
    )
    raw_weights = data_raw.get("subtype_weights", {})
    if raw_weights is None:
        raw_weights = {}
    weights_map = _require_mapping(raw_weights, "data.subtype_weights")
    clean_subtype_weights: dict[str, float] = {}
    for st_name, st_w in sorted(weights_map.items()):
        if st_name not in KNOWN_STAGE_B_SUBTYPES:
            raise RecipeValidationError(
                f"data.subtype_weights.{st_name}: unknown Stage B subtype {st_name!r}"
            )
        clean_subtype_weights[st_name] = _require_float(
            st_w, f"data.subtype_weights.{st_name}", sw_lo, sw_hi
        )

    base_dataset = _require_str(data_raw.get("base_dataset", "stage_b_v1"), "data.base_dataset", max_len=32)
    if base_dataset not in ALLOWED_BASE_DATASETS:
        raise RecipeValidationError(
            f"data.base_dataset: {base_dataset!r} not in allowed {sorted(ALLOWED_BASE_DATASETS)}"
        )
    train_mode = _require_str(data_raw.get("train_mode", "subset_512"), "data.train_mode", max_len=32)
    if train_mode not in ALLOWED_TRAIN_MODES:
        raise RecipeValidationError(
            f"data.train_mode: {train_mode!r} not in allowed {sorted(ALLOWED_TRAIN_MODES)}"
        )
    raw_pools = data_raw.get("extra_pools", {})
    if raw_pools is None:
        raw_pools = {}
    pools_map = _require_mapping(raw_pools, "data.extra_pools")
    clean_extra_pools: dict[str, int] = {}
    for pool_name, pool_cnt in sorted(pools_map.items()):
        if pool_name not in ALLOWED_EXTRA_POOLS:
            raise RecipeValidationError(
                f"data.extra_pools.{pool_name}: pool not in provenance-approved set {sorted(ALLOWED_EXTRA_POOLS)}"
            )
        clean_extra_pools[pool_name] = _require_int(pool_cnt, f"data.extra_pools.{pool_name}", 1, 1000)
    if clean_extra_pools and train_mode != "full_mix":
        raise RecipeValidationError("data.extra_pools requires data.train_mode='full_mix'")
    if clean_extra_pools:
        base_n = BASE_DATASET_TRAIN_COUNTS[base_dataset]
        total_n = base_n + sum(clean_extra_pools.values())
        foreign_n = sum(cnt for pn, cnt in clean_extra_pools.items() if pn in FOREIGN_TOOL_POOLS)
        foreign_share = foreign_n / float(total_n)
        if foreign_share > MAX_FOREIGN_TOOL_SHARE + 1e-9:
            raise RecipeValidationError(
                f"data.extra_pools foreign-tool share {foreign_share:.4f} ({foreign_n}/{total_n}) "
                f"exceeds 10% cap ({MAX_FOREIGN_TOOL_SHARE:.2f})"
            )

    raw_b3_pool = data_raw.get("stage_b3_pool", None)
    stage_b3_pool: str | None = None
    if raw_b3_pool is not None:
        stage_b3_pool = _require_str(raw_b3_pool, "data.stage_b3_pool", max_len=64)
        if stage_b3_pool not in ALLOWED_STAGE_B3_POOLS:
            raise RecipeValidationError(
                f"data.stage_b3_pool: {stage_b3_pool!r} not in allowed {sorted(ALLOWED_STAGE_B3_POOLS)}"
            )
        if train_mode != "full_mix":
            raise RecipeValidationError("data.stage_b3_pool requires data.train_mode='full_mix'")

    lora_obj = LoRARecipe(
        r=lora_r,
        alpha=lora_alpha,
        dropout=lora_dropout,
        target_modules=target_modules,
    )
    opt_obj = OptimizationRecipe(
        lr=lr,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type=scheduler,
        weight_decay=weight_decay,
        seed=train_seed,
    )
    data_obj = DataRecipe(
        max_seq_len=max_seq_len,
        multiturn_weight=multiturn_weight,
        subtype_weights=clean_subtype_weights,
        base_dataset=base_dataset,
        train_mode=train_mode,
        extra_pools=clean_extra_pools,
        stage_b3_pool=stage_b3_pool,
    )

    provisional = AutoresearchRecipe(
        schema_version=schema_ver,
        recipe_id=recipe_id,
        description=description,
        hypothesis=hypothesis,
        lora=lora_obj,
        optimization=opt_obj,
        data=data_obj,
        recipe_hash="",
        replica_of=replica_of,
        recipe_file_sha256=recipe_file_sha256,
    )
    r_hash = canonical_recipe_hash(provisional.to_hyperparams_dict())
    return AutoresearchRecipe(
        schema_version=schema_ver,
        recipe_id=recipe_id,
        description=description,
        hypothesis=hypothesis,
        lora=lora_obj,
        optimization=opt_obj,
        data=data_obj,
        recipe_hash=r_hash,
        replica_of=replica_of,
        recipe_file_sha256=recipe_file_sha256,
    )


class _StrictUniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys (fail-closed)."""


def _construct_unique_mapping(
    loader: _StrictUniqueKeySafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise RecipeValidationError(f"duplicate YAML key not allowed: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictUniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_and_validate_recipe(path: Path | str) -> AutoresearchRecipe:
    """Load a YAML recipe file safely and enforce all schema constraints."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Recipe file not found: {p}")
    raw_bytes = p.read_bytes()
    if len(raw_bytes) > MAX_YAML_BYTES:
        raise RecipeValidationError(
            f"Recipe file {p} exceeds maximum allowed size ({len(raw_bytes)} > {MAX_YAML_BYTES} bytes)"
        )
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        parsed = yaml.load(raw_bytes.decode("utf-8"), Loader=_StrictUniqueKeySafeLoader)
    except RecipeValidationError:
        raise
    except (UnicodeDecodeError, yaml.YAMLError, ValueError, OverflowError) as exc:
        raise RecipeValidationError(f"Failed to parse YAML recipe {p}: {exc}") from exc
    return validate_recipe_dict(parsed, recipe_file_sha256=file_sha)


validate_recipe_file = load_and_validate_recipe
