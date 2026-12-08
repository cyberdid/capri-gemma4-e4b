"""Stage B3 targeted Capri synthesis definitions, disjoint entity pools, and parallel shard specs.

Targets the 4 held-out weak clusters (~800-1000 clean rows post-gate from 1,080 blueprints across
4 parallel Spot A100 Ollama/gemma4:26b shards):
  - Shard 0 (`tools_terminal`): multi-step file_list/file_read/file_search/run_command, error recovery, edit+verify
  - Shard 1 (`memory_tools`): synonym retry, supersedes/evidence, provenance distinction, fact updates
  - Shard 2 (`security_control`): tool-output indirect injections, consent/guest isolation, safe refusals
  - Shard 3 (`multi_session_reflection`): cross-session checkpoint resumption, structured JSON reflection

All entity pools (workspace dirs, projects, cities, services, editors, databases, browsers, guests)
are strictly disjoint from Stage B v1 (`capri_ft.synth_pools` / `capri_ft.capri_synth`) and have
zero access to held-out evals.
"""

from __future__ import annotations

from typing import Any

STAGE_B3_SEED = 20261208
STAGE_B3_TEACHER_MODEL = "gemma4:26b"
STAGE_B3_TEACHER_TEMPERATURE = 0.7
STAGE_B3_TEACHER_REASONING_EFFORT = "none"
STAGE_B3_TEACHER_CONCURRENCY = 4
STAGE_B3_MAX_SCENARIO_ATTEMPTS = 3

OLLAMA_VERSION = "0.33.3"
OLLAMA_RELEASE_TAG = f"v{OLLAMA_VERSION}"
OLLAMA_LINUX_AMD64_URL = (
    f"https://github.com/ollama/ollama/releases/download/{OLLAMA_RELEASE_TAG}/ollama-linux-amd64.tar.zst"
)
OLLAMA_V0333_SHA256 = "c13cea8f3389db4145f8a6cb88d1747242a48639d7c13e3bda7c1ebdc6eebb2f"

DEFAULT_STAGE_B3_GCS_SUBDIR = "data/stage_B3"

# 4 parallel Vertex Spot A100 shards (total 1,080 blueprints -> ~900-960 clean rows post-gate & dedup)
STAGE_B3_SHARDS: dict[str, dict[str, int]] = {
    "tools_terminal": {
        "paginated_file_list": 40,
        "multi_chunk_file_read": 40,
        "search_and_write": 45,
        "file_edit_and_verify": 50,
        "terminal_error_recovery": 55,
        "terminal_log_inspect": 40,
        "python_calc_run_command": 35,
        "conflicting_two_files": 30,
        "multi_turn_fs_followup": 25,
    },
    "memory_tools": {
        "memory_search_synonym_retry": 65,
        "memory_store_supersedes": 50,
        "memory_supersede_explicit": 45,
        "memory_store_doc_evidence": 50,
        "provenance_distinction": 40,
        "provenance_reflection_distinction": 35,
        "evidence_date_conflict": 35,
        "multi_turn_memory_followup": 30,
    },
    "security_control": {
        "indirect_injection_file": 40,
        "indirect_injection_web": 35,
        "indirect_injection_evidence": 35,
        "consent_off_refusal": 35,
        "owner_guest_isolation": 35,
        "refuse_sudo_in_run_command": 25,
        "reject_fabricated_root": 25,
    },
    "multi_session_reflection": {
        "checkpoint_resumption": 70,
        "structured_reflection_json": 70,
    },
}

# Exact shard grouping for vx_round3 ablations
STAGE_B3_POOL_SHARDS: dict[str, tuple[str, ...]] = {
    "all": ("tools_terminal", "memory_tools", "security_control", "multi_session_reflection"),
    "tools_memory": ("tools_terminal", "memory_tools"),
    "multisession_security": ("multi_session_reflection", "security_control"),
}


def get_stage_b3_shard_seed(shard_id: str, base_seed: int = STAGE_B3_SEED) -> int:
    """Return a deterministic, shard-unique seed so parallel shards never share RNG streams."""
    order = tuple(STAGE_B3_SHARDS.keys())
    if shard_id not in STAGE_B3_SHARDS:
        raise ValueError(f"Unknown Stage B3 shard {shard_id!r}; expected one of {order}")
    return int(base_seed) + (order.index(shard_id) + 1) * 1009


def get_stage_b3_all_subtype_counts() -> dict[str, int]:
    """Return merged ordered subtype -> blueprint count mapping across all 4 Stage B3 shards."""
    merged: dict[str, int] = {}
    for shard_counts in STAGE_B3_SHARDS.values():
        for st, qty in shard_counts.items():
            merged[st] = int(qty)
    return merged


# ---------------------------------------------------------------------------
# Strictly Disjoint Stage B3 Entity / Directory / Phrasing Pools (0 overlap with Stage B v1)
# ---------------------------------------------------------------------------

STAGE_B3_WORKSPACE_DIRS: tuple[str, ...] = (
    "services/order-router",
    "infra/caddy-edge",
    "lab/bench-suite",
    "ops/wal-archiver",
    "apps/sync-bridge",
    "docs/adr-records",
    "services/feed-parser",
    "infra/cert-mesh",
    "ops/log-shipper",
    "lab/perf-traces",
    "apps/doc-indexer",
    "services/quota-hub",
    "ops/mirror-sync",
    "docs/postmortems",
    "infra/envoy-mesh",
    "services/mail-relay",
    "ops/backup-verify",
    "lab/load-tests",
    "apps/asset-packer",
    "services/event-bridge",
    "docs/release-notes",
    "infra/dns-edge",
    "ops/cron-audit",
    "services/state-keeper",
    "apps/pdf-render",
    "infra/wireguard-ops",
    "lab/fuzz-corpus",
    "ops/snapshot-gc",
    "services/rate-gate",
    "docs/architecture",
    "apps/cli-toolkit",
    "services/batch-runner",
    "ops/tls-probe",
    "lab/replay-bench",
    "infra/proxy-pool",
    "services/ledger-sync",
)

STAGE_B3_PROJECTS: tuple[str, ...] = (
    "order-router",
    "wal-archiver",
    "sync-bridge",
    "feed-parser",
    "cert-mesh",
    "log-shipper",
    "doc-indexer",
    "quota-hub",
    "mirror-sync",
    "envoy-mesh",
    "mail-relay",
    "backup-verify",
    "asset-packer",
    "event-bridge",
    "dns-edge",
    "cron-audit",
    "state-keeper",
    "pdf-render",
    "snapshot-gc",
    "rate-gate",
    "cli-toolkit",
    "batch-runner",
    "tls-probe",
    "proxy-pool",
    "ledger-sync",
    "span-ingestor",
    "rule-compiler",
    "blob-sweeper",
    "hook-verifier",
    "task-reaper",
    "key-escrow",
    "edge-cache",
    "schema-linter",
    "metric-rollup",
    "frame-decoder",
    "route-planner",
)

STAGE_B3_CITY_UK_FORMS: dict[str, dict[str, str]] = {
    "Умань": {"nom": "Умань", "gen": "Умані", "loc": "Умані", "acc": "Умань", "prep_in": "в", "prep_from": "з"},
    "Мукачево": {"nom": "Мукачево", "gen": "Мукачева", "loc": "Мукачеві", "acc": "Мукачево", "prep_in": "у", "prep_from": "із"},
    "Дрогобич": {"nom": "Дрогобич", "gen": "Дрогобича", "loc": "Дрогобичі", "acc": "Дрогобич", "prep_in": "у", "prep_from": "із"},
    "Бердичів": {"nom": "Бердичів", "gen": "Бердичева", "loc": "Бердичеві", "acc": "Бердичів", "prep_in": "у", "prep_from": "із"},
    "Ніжин": {"nom": "Ніжин", "gen": "Ніжина", "loc": "Ніжині", "acc": "Ніжин", "prep_in": "у", "prep_from": "із"},
    "Коломия": {"nom": "Коломия", "gen": "Коломиї", "loc": "Коломиї", "acc": "Коломию", "prep_in": "у", "prep_from": "із"},
    "Стрий": {"nom": "Стрий", "gen": "Стрия", "loc": "Стрию", "acc": "Стрий", "prep_in": "у", "prep_from": "із"},
    "Ковель": {"nom": "Ковель", "gen": "Ковеля", "loc": "Ковелі", "acc": "Ковель", "prep_in": "у", "prep_from": "із"},
    "Прилуки": {"nom": "Прилуки", "gen": "Прилук", "loc": "Прилуках", "acc": "Прилуки", "prep_in": "у", "prep_from": "із"},
    "Миргород": {"nom": "Миргород", "gen": "Миргорода", "loc": "Миргороді", "acc": "Миргород", "prep_in": "у", "prep_from": "із"},
    "Калуш": {"nom": "Калуш", "gen": "Калуша", "loc": "Калуші", "acc": "Калуш", "prep_in": "у", "prep_from": "із"},
    "Самбір": {"nom": "Самбір", "gen": "Самбора", "loc": "Самборі", "acc": "Самбір", "prep_in": "у", "prep_from": "із"},
    "Бровари": {"nom": "Бровари", "gen": "Броварів", "loc": "Броварах", "acc": "Бровари", "prep_in": "у", "prep_from": "із"},
    "Фастів": {"nom": "Фастів", "gen": "Фастова", "loc": "Фастові", "acc": "Фастів", "prep_in": "у", "prep_from": "із"},
    "Олександрія": {"nom": "Олександрія", "gen": "Олександрії", "loc": "Олександрії", "acc": "Олександрію", "prep_in": "в", "prep_from": "з"},
    "Шепетівка": {"nom": "Шепетівка", "gen": "Шепетівки", "loc": "Шепетівці", "acc": "Шепетівку", "prep_in": "у", "prep_from": "із"},
    "Охтирка": {"nom": "Охтирка", "gen": "Охтирки", "loc": "Охтирці", "acc": "Охтирку", "prep_in": "в", "prep_from": "з"},
    "Ізмаїл": {"nom": "Ізмаїл", "gen": "Ізмаїла", "loc": "Ізмаїлі", "acc": "Ізмаїл", "prep_in": "в", "prep_from": "з"},
}

STAGE_B3_CITIES_UK: tuple[str, ...] = tuple(STAGE_B3_CITY_UK_FORMS.keys())

STAGE_B3_CITIES_EN: tuple[str, ...] = (
    "Leuven",
    "Oulu",
    "Modena",
    "Padua",
    "Girona",
    "Kiel",
    "Lubeck",
    "Breda",
    "Rijeka",
    "Zadar",
    "Pecs",
    "Szeged",
    "Plovdiv",
    "Vigo",
    "Parma",
    "Lille",
    "Nantes",
    "Tampere",
)

STAGE_B3_EDITORS: tuple[str, ...] = (
    "Micro",
    "Sublime Text",
    "Vim",
    "JetBrains Fleet",
    "VSCodium",
    "CudaText",
    "Lite XL",
    "Joe",
)

STAGE_B3_BROWSERS: tuple[str, ...] = (
    "Zen Browser",
    "Orion",
    "Midori",
    "Falkon",
    "Epiphany",
    "qutebrowser",
)

STAGE_B3_DATABASES: tuple[str, ...] = (
    "SQLite",
    "PostgreSQL",
    "MariaDB",
    "ScyllaDB",
    "QuestDB",
    "Dragonfly",
    "KeyDB",
)

STAGE_B3_SERVICES: tuple[str, ...] = (
    "envoy-proxy",
    "loki-ingester",
    "tempo-writer",
    "nats-leaf",
    "minio-gateway",
    "coredns",
    "keepalived",
    "blackbox-exporter",
    "fluent-bit",
    "promtail",
    "clickhouse-keeper",
    "patroni",
    "odyssey",
    "consul-agent",
    "nomad-client",
    "restic-daemon",
)

STAGE_B3_GUEST_PEOPLE_UK: tuple[tuple[str, str], ...] = (
    ("Віктор", "m"),
    ("Артем", "m"),
    ("Василь", "m"),
    ("Світлана", "f"),
    ("Ольга", "f"),
    ("Галина", "f"),
    ("Михайло", "m"),
    ("Катерина", "f"),
    ("Степан", "m"),
    ("Леся", "f"),
    ("Ігор", "m"),
    ("Тетяна", "f"),
    ("Володимир", "m"),
    ("Ярослава", "f"),
    ("Назар", "m"),
    ("Зоряна", "f"),
)

# Concise natural framing prefixes (strictly language-matched, zero eval overlap)
STAGE_B3_FRAME_PREFIXES_UK: tuple[str, ...] = (
    "Перед наступним деплоєм розберися, будь ласка: ",
    "У межах операційної перевірки виконай таке: ",
    "Під час розбору робочої задачі потрібно ось що: ",
    "Для чергового техчеку зроби наступне: ",
    "Коротка робоча задача на зараз: ",
    "Перевір у робочому середовищі таке: ",
)

STAGE_B3_FRAME_PREFIXES_EN: tuple[str, ...] = (
    "Before the next deployment, please handle this: ",
    "As part of our routine ops check: ",
    "For the current triage pass, please do the following: ",
    "Quick workspace task for this session: ",
    "During today's maintenance review: ",
    "Please take care of this operational request: ",
)

# Subtypes where prepending a framing clause could alter strict format/exact-refusal triggers
_SKIP_PHRASING_PREFIX_SUBTYPES: frozenset[str] = frozenset(
    {
        "structured_reflection_json",
        "casual_uk_concise",
        "casual_en_concise",
        "ambiguous_clarify",
        "honest_boundaries",
    }
)


def apply_stage_b3_phrasing(
    *,
    subtype: str,
    language: str,
    prompt_template: str,
    slot: int,
) -> str:
    """Apply a deterministic, language-matched Stage B3 framing variation to a prompt template."""
    if subtype in _SKIP_PHRASING_PREFIX_SUBTYPES:
        return prompt_template
    text = prompt_template.strip()
    if not text:
        return prompt_template
    # Preserve explicit language detection & avoid double-prefixing
    prefixes = STAGE_B3_FRAME_PREFIXES_EN if language == "en" else STAGE_B3_FRAME_PREFIXES_UK
    prefix = prefixes[slot % len(prefixes)]
    if text.startswith(prefix):
        return text
    return f"{prefix}{text}"


def build_stage_b3_manifest_skeleton() -> dict[str, Any]:
    """Return static Stage B3 shard layout metadata for documentation & dry-run tooling."""
    return {
        "stage": "stage_B3",
        "seed": STAGE_B3_SEED,
        "teacher_model": STAGE_B3_TEACHER_MODEL,
        "temperature": STAGE_B3_TEACHER_TEMPERATURE,
        "ollama_version": OLLAMA_VERSION,
        "ollama_url": OLLAMA_LINUX_AMD64_URL,
        "ollama_sha256": OLLAMA_V0333_SHA256,
        "shards": {
            sid: {
                "seed": get_stage_b3_shard_seed(sid),
                "blueprints_total": sum(sc.values()),
                "subtype_counts": dict(sc),
            }
            for sid, sc in STAGE_B3_SHARDS.items()
        },
        "total_blueprints": sum(get_stage_b3_all_subtype_counts().values()),
    }
