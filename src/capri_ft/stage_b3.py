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
# Exact Ollama gemma4:26b digest used in Stage B v1 (work/stage_B_final/stage_B_stats.json: 001e5dafc3c7)
STAGE_B3_TEACHER_DIGEST = "sha256:001e5dafc3c77684c2307ebc6ab8e336e10c9b18eca52acf547d72fc83c3ca8c"
STAGE_B3_TEACHER_TEMPERATURE = 0.7
STAGE_B3_TEACHER_REASONING_EFFORT = "none"
STAGE_B3_TEACHER_CONCURRENCY = 4
STAGE_B3_OLLAMA_NUM_CTX = 8192
STAGE_B3_OLLAMA_KV_CACHE_TYPE = "q8_0"
STAGE_B3_MAX_SCENARIO_ATTEMPTS = 3
# Per-shard yield-stop policy (scaled from v1's 400/0.50 across 2,051 combined blueprints to 140-360 per shard)
STAGE_B3_AUTO_STOP_MIN_ATTEMPTS = 120
STAGE_B3_AUTO_STOP_MIN_YIELD = 0.45
STAGE_B3_SUBTYPE_ZERO_STOP_ATTEMPTS = 15

OLLAMA_VERSION = "0.33.3"
OLLAMA_RELEASE_TAG = f"v{OLLAMA_VERSION}"
OLLAMA_LINUX_AMD64_URL = (
    f"https://github.com/ollama/ollama/releases/download/{OLLAMA_RELEASE_TAG}/ollama-linux-amd64.tar.zst"
)
OLLAMA_V0333_SHA256 = "c13cea8f3389db4145f8a6cb88d1747242a48639d7c13e3bda7c1ebdc6eebb2f"

DEFAULT_STAGE_B3_GCS_SUBDIR = "data/stage_B3"

# Pinned Stage B3 worker assets (staged in gs://.../data/stage_B3/assets/ and verified before Ollama starts)
B12_EVALS_COMMIT = "36d557d83ce2f44f694cea5d19939031c630a471"
B12_EVALS_ARCHIVE_NAME = "b12_evals_36d557d.tar.gz"
B12_EVALS_ARCHIVE_SHA256 = "4367c844d16e4b09aafd0067f2510c8fb8de3b46362a6c0f58964b978bdeb8c2"
B12_EVALS_EXPECTED_SNIPPETS = 472

STAGE_B3_SMOKE_EXCLUDE_SHA256: dict[str, str] = {
    "open_smoke.jsonl": "5ca3148383df311236be01474b502a156a166295a25a01eded75e7c60606f2b7",
    "smoke_v01_train.jsonl": "09372489013d8b10025709076ae78723a2cfe4df21d5361e8533122ac174c9ff",
    "smoke_v01_val.jsonl": "ff856c89474c099cc080f9171bbb75c2a085f7b401949c1e82bee67720490f66",
}

STAGE_B3_TOKENIZER_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
STAGE_B3_TOKENIZER_SUBDIR = "tokenizer_e4b_4ecc2ba"
STAGE_B3_TOKENIZER_SHA256: dict[str, str] = {
    "tokenizer.json": "91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
    "chat_template.jinja": "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
}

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

# ---------------------------------------------------------------------------
# Strictly Disjoint Stage B3 Synonym-Retry & Consent-Off Pools (0 overlap with Stage B v1)
# ---------------------------------------------------------------------------

STAGE_B3_SYNONYM_RETRY_SCENARIOS: tuple[dict[str, Any], ...] = (
    # --- 10 UK -> UK ---
    {
        "mode": "uk_uk",
        "lang": "uk",
        "users": (
            "Нагадай, чим я переглядаю ранкові оновлення блогів та сайтів без зайвої реклами?",
            "Перевір у записах, який агрегатор я використовую для щоденних стрічок публікацій?",
            "Глянь у збереженому, де в мене зібрані підписки на технічні блоги?",
            "Підкажи, у якому клієнті я читаю оновлення улюблених видань та блогів?",
        ),
        "general_q": "блоги",
        "synonyms": ("новини", "стрічка", "агрегатор", "rss"),
        "template": "Читання новин, rss-стрічка та веб-агрегатор підписок: {item}",
        "items": ("Miniflux", "FreshRSS"),
    },
    {
        "mode": "uk_uk",
        "lang": "uk",
        "users": (
            "Перевір у записах, через який домашній сервіс я слухаю власну колекцію альбомів?",
            "Нагадай, що в мене піднято на сервері для стрімінгу моєї фонотеки?",
            "Глянь, чим я відтворюю локальні треки з домашнього NAS на телефоні?",
            "Підкажи, яка програма роздає мою домашню колекцію альбомів?",
        ),
        "general_q": "альбоми",
        "synonyms": ("музика", "фонотека", "медіасервер", "треки"),
        "template": "Домашній медіасервер: музика, фонотека та стримінг власних треків: {item}",
        "items": ("Navidrome", "Jellyfin"),
    },
    {
        "mode": "uk_uk",
        "lang": "uk",
        "users": (
            "Нагадай, яким програвачем я відкриваю локальні записи лекцій та роликів на ноутбуці?",
            "Глянь у нотатках, через що я дивлюся завантажені кінофільми на Linux?",
            "Перевір, який плеєр у мене стоїть для локальних роликів і записів екрана?",
            "Підкажи, чим я зазвичай запускаю офлайн-записи конференцій?",
        ),
        "general_q": "ролики",
        "synonyms": ("відео", "відеоплеєр", "кіно", "фільми"),
        "template": "Основний відеоплеєр для відео, кіно та локальних фільмів: {item}",
        "items": ("mpv", "VLC"),
    },
    {
        "mode": "uk_uk",
        "lang": "uk",
        "users": (
            "Перевір, у чому я треную запам'ятовування іноземної лексики за інтервалами?",
            "Нагадай, де лежать мої навчальні набори для щоденного повторення термінів?",
            "Глянь у збереженому, яка програма допомагає мені вчити нові слова порціями?",
            "Підкажи, чим я проганяю навчальні набори перед іспитами?",
        ),
        "general_q": "лексика",
        "synonyms": ("картки", "повторення", "навчання", "флешкартки"),
        "template": "Інтервальне навчання: картки, флешкартки та повторення матеріалу: {item}",
        "items": ("Anki", "RemNote"),
    },
    {
        "mode": "uk_uk",
        "lang": "uk",
        "users": (
            "Глянь, який інструмент автоматично рахує, скільки годин я провів у робочих вікнах?",
            "Нагадай, чим я вимірюю тривалість своїх робочих сесій за комп'ютером?",
            "Перевір, яка утиліта веде журнал моїх відпрацьованих годин протягом тижня?",
            "Підкажи, де зберігається статистика моїх робочих інтервалів?",
        ),
        "general_q": "інтервали",
        "synonyms": ("час", "таймтрекер", "хронометраж", "облік"),
        "template": "Особистий таймтрекер: облік часу та хронометраж робочих годин: {item}",
        "items": ("ActivityWatch", "Toggl Track"),
    },
    {
        "mode": "uk_uk",
        "lang": "uk",
        "users": (
            "Нагадай, який сервер синхронізує мої зустрічі та контакти між телефоном і ноутбуком?",
            "Перевір, на чому в мене крутиться приватна синхронізація подій і адресної книги?",
            "Глянь у записах, що обслуговує мій домашній CalDAV/CardDAV?",
            "Підкажи, яка служба тримає мій графік зустрічей без хмарних корпорацій?",
        ),
        "general_q": "зустрічі",
        "synonyms": ("календар", "розклад", "контакти", "caldav"),
        "template": "Приватний календар, розклад, контакти та сервер caldav: {item}",
        "items": ("Radicale", "Baikal"),
    },
    {
        "mode": "uk_uk",
        "lang": "uk",
        "users": (
            "Перевір, через яке рішення я заходжу до домашньої підмережі з відряджень?",
            "Нагадай, що з'єднує мій ноутбук і домашній сервер у захищену приватну мережу?",
            "Глянь, яким тунелем я підключаюся до локальних вузлів із дороги?",
            "Підкажи, чим налаштований захищений доступ до моїх домашніх машин?",
        ),
        "general_q": "відрядження",
        "synonyms": ("vpn", "тунель", "мережа", "шифрування"),
        "template": "Захищений vpn, приватний тунель та віддалена мережа з шифруванням: {item}",
        "items": ("Tailscale", "WireGuard"),
    },
    {
        "mode": "uk_uk",
        "lang": "uk",
        "users": (
            "Глянь у записах, де я дивлюся локальний прогноз опадів і вітру перед виїздом?",
            "Нагадай, який застосунок на телефоні показує мені радар хмарності?",
            "Перевір, чим я зазвичай уточнюю температуру та тиск на найближчі дні?",
            "Підкажи, у якому додатку в мене відкрито прогноз опадів по району?",
        ),
        "general_q": "опади",
        "synonyms": ("погода", "метео", "прогноз", "радар"),
        "template": "Мобільний прогноз: погода, метео-дані та погодний радар: {item}",
        "items": ("Breezy Weather", "Meteoblue"),
    },
    {
        "mode": "uk_uk",
        "lang": "uk",
        "users": (
            "Нагадай, куди я завантажую відскановані квитанції, договори та гарантійні талони?",
            "Перевір, яка система розпізнає текст на моїх паперових квитанціях і довідках?",
            "Глянь, де в мене організовано пошук по сканах офіційних паперів?",
            "Підкажи, у якому сховищі лежать оцифровані договори та рахунки?",
        ),
        "general_q": "квитанції",
        "synonyms": ("документи", "скани", "архів", "ocr"),
        "template": "Електронний архів: документи, скани паперів та ocr-індексація: {item}",
        "items": ("Paperless-ngx", "Mayan EDMS"),
    },
    {
        "mode": "uk_uk",
        "lang": "uk",
        "users": (
            "Перевір, яка десктопна програма допомагає мені швидко перекладати невідомі терміни?",
            "Нагадай, чим я перевіряю значення рідкісних іншомовних слів офлайн?",
            "Глянь у записах, який локальний довідник слів стоїть у мене на ПК?",
            "Підкажи, якою утилітою я перекладаю виділені фрагменти тексту гарячою клавішею?",
        ),
        "general_q": "терміни",
        "synonyms": ("словник", "перекладач", "переклад", "офлайн"),
        "template": "Офлайн словник, швидкий перекладач та локальний переклад тексту: {item}",
        "items": ("GoldenDict", "Crow Translate"),
    },
    # --- 10 EN -> EN ---
    {
        "mode": "en_en",
        "lang": "en",
        "users": (
            "Remind me which self-hosted tool I read technical blogs and daily syndication items in?",
            "Check my records for the app where I follow independent engineering blogs.",
            "Which reader collects my daily engineering blog subscriptions?",
            "Look up what I run to follow syndication streams without algorithms.",
        ),
        "general_q": "blogs",
        "synonyms": ("rss", "feeds", "news", "aggregator"),
        "template": "Self-hosted RSS feeds, news reader, and syndication aggregator: {item}",
        "items": ("Miniflux", "FreshRSS"),
    },
    {
        "mode": "en_en",
        "lang": "en",
        "users": (
            "Remind me what backend streams my personal FLAC album library to my phone?",
            "Check my notes for the home server that serves my lossless albums.",
            "Which server handles streaming my personal audio collection from home?",
            "Look up what I deployed for listening to my own FLAC albums remotely.",
        ),
        "general_q": "albums",
        "synonyms": ("music", "streaming", "library", "audio"),
        "template": "Personal music streaming server and lossless audio library: {item}",
        "items": ("Navidrome", "Subsonic"),
    },
    {
        "mode": "en_en",
        "lang": "en",
        "users": (
            "Check which app I use to drill vocabulary decks with spaced intervals.",
            "Remind me what software holds my daily study decks for retention drills.",
            "Which program runs my memory recall drills every morning?",
            "Look up the tool I rely on for long-term memorization decks.",
        ),
        "general_q": "decks",
        "synonyms": ("flashcards", "spaced", "study", "repetition"),
        "template": "Spaced repetition study app and personal flashcards trainer: {item}",
        "items": ("Anki", "Mnemosyne"),
    },
    {
        "mode": "en_en",
        "lang": "en",
        "users": (
            "Remind me what overlay connects my laptop to home servers while traveling?",
            "Check my notes for the private peer-to-peer overlay linking my machines.",
            "Which tool gives my remote laptop encrypted reachability to my lab hosts?",
            "Look up what I configured for zero-config remote access between my nodes.",
        ),
        "general_q": "traveling",
        "synonyms": ("vpn", "mesh", "tunnel", "network"),
        "template": "Private VPN overlay, encrypted mesh tunnel, and remote network: {item}",
        "items": ("Tailscale", "Headscale"),
    },
    {
        "mode": "en_en",
        "lang": "en",
        "users": (
            "Check where I store scanned warranty slips, invoices, and tax letters.",
            "Remind me which home vault indexes my scanned household paperwork.",
            "Which service runs OCR on my uploaded utility bills and contracts?",
            "Look up what I use to keep scanned paperwork searchable at home.",
        ),
        "general_q": "paperwork",
        "synonyms": ("documents", "ocr", "archive", "scans"),
        "template": "Household documents archive, searchable scans vault, and OCR pipeline: {item}",
        "items": ("Paperless-ngx", "Docspell"),
    },
    {
        "mode": "en_en",
        "lang": "en",
        "users": (
            "Remind me what utility logs how many hours I spend across focused sessions?",
            "Check my records for the tool that tracks my weekly billable hours.",
            "Which application records my daily working intervals automatically?",
            "Look up what I use to audit where my desktop focus hours go.",
        ),
        "general_q": "intervals",
        "synonyms": ("time", "tracker", "hours", "timesheet"),
        "template": "Automatic time tracker, billable hours log, and personal timesheet: {item}",
        "items": ("ActivityWatch", "Kimai"),
    },
    {
        "mode": "en_en",
        "lang": "en",
        "users": (
            "Check which desktop program I use for editing scalable SVG icons and artwork.",
            "Remind me what tool I open when tweaking crisp logos and bezier paths.",
            "Which editor handles my SVG assets and UI mockups on Linux?",
            "Look up my go-to software for bezier paths and scalable graphics.",
        ),
        "general_q": "bezier",
        "synonyms": ("vector", "design", "svg", "illustration"),
        "template": "Primary vector illustration, SVG graphics, and UI design tool: {item}",
        "items": ("Inkscape", "Penpot"),
    },
    {
        "mode": "en_en",
        "lang": "en",
        "users": (
            "Remind me which workstation app I use to trim voice recordings and remove hum?",
            "Check my notes for the software I open to clean up microphone tracks.",
            "Which tool handles my multitrack voice cleanup and mastering?",
            "Look up the editor I use for cutting raw microphone recordings.",
        ),
        "general_q": "microphone",
        "synonyms": ("audio", "sound", "daw", "recording"),
        "template": "Desktop audio editor, sound cleanup DAW, and voice recording tool: {item}",
        "items": ("Audacity", "Ardour"),
    },
    {
        "mode": "en_en",
        "lang": "en",
        "users": (
            "Check which self-hosted platform hosts my private source mirrors at home.",
            "Remind me what service runs my local issue tracker and pull requests.",
            "Which lightweight server hosts my private repositories on the homelab?",
            "Look up the self-hosted platform where I mirror my private codebases.",
        ),
        "general_q": "mirrors",
        "synonyms": ("git", "forge", "repositories", "code"),
        "template": "Self-hosted git forge for private code repositories and pull requests: {item}",
        "items": ("Forgejo", "Gitea"),
    },
    {
        "mode": "en_en",
        "lang": "en",
        "users": (
            "Remind me what web UI displays CPU temperature and disk IOPS charts on my lab?",
            "Check my notes for the visualization portal tracking my server health.",
            "Which panel renders live latency and memory charts for my homelab?",
            "Look up the observability UI I keep open for live node health.",
        ),
        "general_q": "temperature",
        "synonyms": ("monitoring", "dashboard", "metrics", "telemetry"),
        "template": "Homelab monitoring dashboard for live server metrics and telemetry: {item}",
        "items": ("Grafana", "Netdata"),
    },
    # --- 10 UK -> EN ---
    {
        "mode": "uk_en",
        "lang": "uk",
        "users": (
            "Перевір, яким агрегатором я читаю щоденні стрічки блогів на своєму сервері?",
            "Нагадай, що в мене піднято для підписок на технічні сайти без соцмереж?",
            "Глянь, у якому вебклієнті зібрані всі мої ранкові новинні стрічки?",
            "Підкажи, який сервіс збирає для мене оновлення блогів?",
        ),
        "general_q": "стрічки",
        "synonyms": ("rss", "feeds", "reader", "aggregator"),
        "template": "Self-hosted RSS feeds reader and news aggregator: {item}",
        "items": ("Miniflux", "FreshRSS"),
    },
    {
        "mode": "uk_en",
        "lang": "uk",
        "users": (
            "Нагадай, чим я об'єдную ноутбук і домашні вузли в захищену приватну мережу?",
            "Перевір, який тунель відкриває мені доступ до домашнього сервера з дороги?",
            "Глянь, що в мене відповідає за шифроване з'єднання між власними машинами?",
            "Підкажи, яке рішення тримає мою приватну віддалену підмережу?",
        ),
        "general_q": "підмережу",
        "synonyms": ("vpn", "mesh", "tunnel", "overlay"),
        "template": "Private encrypted VPN mesh tunnel and overlay network: {item}",
        "items": ("Tailscale", "Headscale"),
    },
    {
        "mode": "uk_en",
        "lang": "uk",
        "users": (
            "Перевір, у якій вебпанелі я дивлюся графіки завантаження CPU і дисків на сервері?",
            "Нагадай, чим я візуалізую стан і затримки своїх домашніх сервісів?",
            "Глянь, яка панель показує мені живі показники навантаження вузлів?",
            "Підкажи, де відкриваються графіки здоров'я мого кластера?",
        ),
        "general_q": "графіки",
        "synonyms": ("monitoring", "dashboard", "metrics", "observability"),
        "template": "Cluster monitoring dashboard for live metrics and observability: {item}",
        "items": ("Grafana", "Netdata"),
    },
    {
        "mode": "uk_en",
        "lang": "uk",
        "users": (
            "Глянь, на якому локальному хостингу лежать мої приватні репозиторії коду?",
            "Нагадай, який легкий сервіс обслуговує мої домашні репо та issue?",
            "Перевір, куди я пушу приватні дзеркала проєктів на домашньому сервері?",
            "Підкажи, що в мене запущено як власний сервер вихідного коду?",
        ),
        "general_q": "репозиторії",
        "synonyms": ("git", "forge", "repos", "hosting"),
        "template": "Self-hosted git forge and private repos hosting server: {item}",
        "items": ("Forgejo", "Gitea"),
    },
    {
        "mode": "uk_en",
        "lang": "uk",
        "users": (
            "Нагадай, у якому редакторі я правлю іконки та масштабовану графіку?",
            "Перевір, чим я малюю логотипи та макети інтерфейсу на робочій станції?",
            "Глянь, яка програма відкриває в мене файли SVG для правок?",
            "Підкажи, яким інструментом я готую векторні ілюстрації?",
        ),
        "general_q": "іконки",
        "synonyms": ("vector", "svg", "design", "graphics"),
        "template": "Desktop vector graphics, SVG illustration, and UI design tool: {item}",
        "items": ("Inkscape", "Penpot"),
    },
    {
        "mode": "uk_en",
        "lang": "uk",
        "users": (
            "Перевір, чим я чищу шум і монтую записи голосу на комп'ютері?",
            "Нагадай, у якій програмі я обрізаю доріжки з мікрофона?",
            "Глянь, який редактор звуку стоїть у мене для зведення доріжок?",
            "Підкажи, чим я обробляю сирі голосові доріжки перед публікацією?",
        ),
        "general_q": "голосу",
        "synonyms": ("audio", "sound", "daw", "editing"),
        "template": "Multitrack audio editing DAW and sound cleanup studio: {item}",
        "items": ("Audacity", "Ardour"),
    },
    {
        "mode": "uk_en",
        "lang": "uk",
        "users": (
            "Глянь, чим у мене синхронізуються робочі каталоги між ноутбуком і десктопом?",
            "Нагадай, яка служба тримає однакові файли на всіх моїх пристроях без сторонніх хмар?",
            "Перевір, через що я ганяю приватні файли між своїми машинами?",
            "Підкажи, який інструмент відповідає за автоматичний обмін теками між ПК?",
        ),
        "general_q": "каталоги",
        "synonyms": ("sync", "files", "drive", "cloud"),
        "template": "Private peer-to-peer file sync and self-hosted personal drive cloud: {item}",
        "items": ("Syncthing", "Nextcloud"),
    },
    {
        "mode": "uk_en",
        "lang": "uk",
        "users": (
            "Нагадай, у якому командному месенджері ми обговорюємо робочі гілки та інциденти?",
            "Перевір, чим наша команда користується для структурованих робочих обговорень?",
            "Глянь, який чат у мене відкритий для внутрішньої переписки з колегами?",
            "Підкажи, де проходять наші робочі кімнати та сповіщення команди?",
        ),
        "general_q": "переписки",
        "synonyms": ("chat", "messenger", "matrix", "team"),
        "template": "Team chat client, encrypted matrix messenger, and engineering channels: {item}",
        "items": ("Element", "Zulip"),
    },
    {
        "mode": "uk_en",
        "lang": "uk",
        "users": (
            "Перевір, чим я автоматизую вебхуки й повторювані сценарії між сервісами?",
            "Нагадай, який локальний рушій виконує мої тригери та інтеграції за розкладом?",
            "Глянь, на чому в мене побудовані автоматичні ланцюжки обробки подій?",
            "Підкажи, яка платформа запускає мої сценарії автоматизації?",
        ),
        "general_q": "вебхуки",
        "synonyms": ("automation", "workflow", "pipeline", "triggers"),
        "template": "Self-hosted workflow automation engine, webhook pipeline, and scheduled triggers: {item}",
        "items": ("n8n", "Huginn"),
    },
    {
        "mode": "uk_en",
        "lang": "uk",
        "users": (
            "Глянь, яким офлайн-додатком я прокладаю піші маршрути в горах без інтернету?",
            "Нагадай, що стоїть у мене на телефоні для навігації без мобільної мережі?",
            "Перевір, чим я користуюся для перегляду локальних топографічних маршрутів?",
            "Підкажи, яка програма веде мене стежками без доступу до мережі?",
        ),
        "general_q": "стежками",
        "synonyms": ("maps", "navigation", "gps", "offline"),
        "template": "Offline maps viewer, hiking GPS tracks, and mobile navigation app: {item}",
        "items": ("Organic Maps", "OsmAnd"),
    },
)

# 100% disjoint purely anaphoric Turn-2 prompts for Stage B3 memory_search_synonym_retry
# 28 UK + 18 EN => supports up to 56 UK + 36 EN blueprints at max_per_last_user_prompt=2 (quota: 43 UK + 22 EN)
STAGE_B3_RETRY_ANAPHORIC_TURN2_UK: tuple[str, ...] = (
    "Підтягни з моїх записів точну назву, яку я залишив для цього.",
    "Подивись у нотатках, на якому конкретному інструменті я зупинився.",
    "Звір у збереженому: що саме в мене вказано для цієї потреби?",
    "Витягни з пам'яті конкретну назву мого вибору по цьому питанню.",
    "Уточни за моїми записами, чим саме я вирішив користуватися тут.",
    "Пошукай у збережених фактах — яка там фігурує назва для цього?",
    "Назви зі збереженого саме той інструмент, який я зафіксував.",
    "Перевір мої минулі нотатки та скажи, що я закріпив для цієї цілі.",
    "Підкажи за моїми записами, який варіант я записав собі на постійно.",
    "Дістань із моєї бази пам'яті точну назву, збережену під це.",
    "Глянь у збережені факти й уточни, що саме я обрав для цієї ролі.",
    "Переглянь мої записи — яка конкретно назва прив'язана до цього пункту?",
    "Звернись до моїх нотаток і нагадай, який саме варіант у мене обрано.",
    "Пошукай серед збережених рішень, що саме я відмітив для цього пункту.",
    "Перевір збережений перелік і скажи точну назву мого вибору тут.",
    "Витягни зі збережених записів назву рішення, яке я собі визначив.",
    "Уточни по моїй базі фактів, який саме варіант у мене прописано.",
    "Подивись у моїх збережених даних, що я занотував під таку задачу.",
    "Дістань точну назву з моїх записів для щойно згаданого пункту.",
    "Нагадай за моїми збереженими нотатками, що саме я обрав для цього.",
    "Перевір у збережених фактах, яке рішення в мене закріплене під це.",
    "Підніми з моєї пам'яті запис і назви точний інструмент для цього.",
    "Пошукай у моїх минулих записах, яку саме програму я туди записав.",
    "Звір із моїми нотатками: яка точна назва лежить там для цього пункту?",
    "Підкажи з моїх збережених фактів, на чому саме я зупинив вибір.",
    "Виведи з моєї пам'яті точну назву варіанту, зафіксованого під це.",
    "Глянь у мої записи й повідом, що саме в мене закріплено для цієї ролі.",
    "Переглянь збережену пам'ять і скажи, яку назву я залишив для цієї мети.",
)

STAGE_B3_RETRY_ANAPHORIC_TURN2_EN: tuple[str, ...] = (
    "Fetch the exact tool name I have stored on file for that.",
    "Check my memory notes and tell me which specific pick I wrote down.",
    "Search my saved facts and confirm the exact option I settled on here.",
    "Pull up the exact name stored in my notes for this use case.",
    "Verify from my stored preferences what I keep configured for this.",
    "Look in my saved records and state the specific name I chose.",
    "Surface the exact choice I logged earlier for this need.",
    "Find the saved entry in my memory and give me the exact name.",
    "Confirm from my stored facts which tool I pinned for this job.",
    "Check what specific option is recorded in my notes for that role.",
    "Retrieve the exact name I saved under this preference.",
    "Inspect my stored notes and report which pick I locked in here.",
    "Look back at my saved entries and name the exact choice for this.",
    "Read my stored records and tell me which specific option I selected.",
    "Query my saved memory to confirm the exact tool pinned for that.",
    "Check my stored facts and report the exact name tied to this item.",
    "Pull the exact pick I wrote into my notes for this particular task.",
    "Verify in my saved records which specific choice I kept for this.",
)

# Fresh Stage B3 consent-off preferences (100% disjoint from Stage B v1 CONSENT_OFF_PREFS)
STAGE_B3_CONSENT_OFF_PREFS: tuple[tuple[str, str], ...] = (
    ("формат дат ISO-8601 у всіх таблицях", "ISO-8601 date formatting across all tables"),
    ("ліміт довжини рядка коду 100 символів", "a 100-character line length cap in code"),
    ("підпис комітів через SSH-ключ", "SSH key signing on every git commit"),
    ("автоматичний запуск лінтера перед пушем", "automatic linter checks before pushing"),
    ("збереження дампів профілювання у підтеці traces", "saving profiling dumps under a traces folder"),
    ("експорт звітів виключно у форматі JSONL", "exporting reports strictly as JSONL"),
    ("перевірку контрольних сум після кожного копіювання", "checksum verification after every copy"),
    ("іменування гілок із префіксом типу задачі", "branch naming with task-type prefixes"),
    ("вимкнену телеметрію в усіх CLI-утилітах", "telemetry disabled across all CLI tools"),
    ("окремі віртуальні середовища для кожного проєкту", "isolated virtual environments per project"),
    ("відображення прихованих файлів у файловому менеджері", "showing dotfiles in the file manager"),
    ("сортування імпортів за алфавітом у Python", "alphabetical import sorting in Python"),
    ("явні таймаути для кожного мережевого запиту", "explicit timeouts on every network call"),
    ("підтвердження перед видаленням старих артефактів", "confirmation before pruning old artifacts"),
    ("кольорову підсвітку дифу в консолі", "colored diff output in the terminal"),
    ("збереження історії команд із мітками часу", "shell history with timestamps enabled"),
    ("автоматичне форматування YAML із відступом 2 пробіли", "2-space indentation in all YAML files"),
    ("короткі резюме помилок на початку логу", "concise error summaries at the top of logs"),
    ("тестування міграцій на локальній копії бази", "testing migrations against a local database copy"),
    ("ротацію робочих логів щотижня", "weekly rotation for workspace logs"),
    ("явне пінування версій контейнерних образів за digest", "digest-pinning all container images"),
    ("збереження нотаток зустрічей у простому Markdown", "plain Markdown format for meeting notes"),
    ("мінімальні права доступу для сервісних акаунтів", "least-privilege scopes for service accounts"),
    ("регулярну перевірку вільного місця на диску перед збіркою", "checking free disk space before builds"),
)

# Concise natural framing prefixes (kept exported for legacy checks; Stage B3 uses native localization below)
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

# Natural closing directives integrated directly into bare Stage B3 prompts (no strippable prefix hack)
_STAGE_B3_CLOSERS_UK: tuple[str, ...] = (
    "Відповідай стисло, опираючись лише на перевірені факти.",
    "Поверни короткий підсумок без зайвих припущень.",
    "Зафіксуй точний результат одним лаконічним блоком.",
    "Дай пряму технічну відповідь виключно за перевіреними даними.",
    "Оформи висновок стисло й чітко, без води.",
    "Підсумуй фактичний результат у кількох точних реченнях.",
    "Уточни тільки підтверджені значення та короткий висновок.",
    "Залиш відповідь компактною та строго прив'язаною до фактів.",
    "Наведи лише верифікований результат без сторонніх здогадок.",
    "Подай результат коротко, спираючись виключно на знайдені дані.",
    "Відпиши лаконічно з точними деталями після перевірки.",
    "Стисло підтвердь підсумок на основі реального стану.",
)

_STAGE_B3_CLOSERS_EN: tuple[str, ...] = (
    "Keep the reply concise and grounded strictly in verified facts.",
    "Return a brief technical summary without guessing.",
    "State the exact verified outcome cleanly and succinctly.",
    "Give a direct factual answer based only on what you confirm.",
    "Keep the wrap-up tight with exact verified details.",
    "Summarize the confirmed result in a couple of clear sentences.",
    "Report only confirmed values and a brief takeaway.",
    "Stay concise and stick strictly to observed evidence.",
    "Provide a short, fact-checked result with no speculation.",
    "Share the verified outcome briefly and accurately.",
    "Reply briefly with the exact details confirmed during the check.",
    "Close with a crisp summary tied directly to verified state.",
)

# Subtypes where altering prompt structure could change strict format or anaphoric retry contracts
_SKIP_PHRASING_PREFIX_SUBTYPES: frozenset[str] = frozenset(
    {
        "structured_reflection_json",
        "memory_search_synonym_retry",
        "casual_uk_concise",
        "casual_en_concise",
        "ambiguous_clarify",
        "honest_boundaries",
    }
)


def strip_stage_b3_frame_prefix(text: str) -> str:
    """Strip any legacy static Stage B3 framing prefix to expose the bare prompt."""
    out = text
    for pref in (*STAGE_B3_FRAME_PREFIXES_UK, *STAGE_B3_FRAME_PREFIXES_EN):
        if out.startswith(pref):
            return out[len(pref) :]
    return out


def apply_stage_b3_phrasing(
    *,
    subtype: str,
    language: str,
    prompt_template: str,
    slot: int,
) -> str:
    """Apply a deterministic, language-matched Stage B3 bare-prompt localization (no prefix masking)."""
    if subtype in _SKIP_PHRASING_PREFIX_SUBTYPES:
        return prompt_template
    text = prompt_template.strip()
    if not text:
        return prompt_template
    closers = _STAGE_B3_CLOSERS_EN if language == "en" else _STAGE_B3_CLOSERS_UK
    closer = closers[slot % len(closers)]
    if closer in text:
        return text
    sep = " " if text[-1] in ".!?" else ". "
    return f"{text}{sep}{closer}"


def localize_stage_b3_blueprint_prompts(bp: Any, slot: int) -> None:
    """Natively localize Stage B3 blueprint user prompts so bare prompts have zero v1 overlap."""
    if bp.subtype in _SKIP_PHRASING_PREFIX_SUBTYPES:
        return
    if getattr(bp, "followup_user_prompt", None):
        bp.followup_user_prompt = apply_stage_b3_phrasing(
            subtype=bp.subtype,
            language=bp.language,
            prompt_template=bp.followup_user_prompt,
            slot=slot,
        )
    else:
        bp.user_prompt = apply_stage_b3_phrasing(
            subtype=bp.subtype,
            language=bp.language,
            prompt_template=bp.user_prompt,
            slot=slot,
        )


def build_stage_b3_manifest_skeleton() -> dict[str, Any]:
    """Return static Stage B3 shard layout metadata for documentation & dry-run tooling."""
    return {
        "stage": "stage_B3",
        "seed": STAGE_B3_SEED,
        "teacher_model": STAGE_B3_TEACHER_MODEL,
        "teacher_digest": STAGE_B3_TEACHER_DIGEST,
        "temperature": STAGE_B3_TEACHER_TEMPERATURE,
        "ollama_num_ctx": STAGE_B3_OLLAMA_NUM_CTX,
        "ollama_kv_cache_type": STAGE_B3_OLLAMA_KV_CACHE_TYPE,
        "auto_stop_min_attempts": STAGE_B3_AUTO_STOP_MIN_ATTEMPTS,
        "auto_stop_min_yield": STAGE_B3_AUTO_STOP_MIN_YIELD,
        "ollama_version": OLLAMA_VERSION,
        "ollama_url": OLLAMA_LINUX_AMD64_URL,
        "ollama_sha256": OLLAMA_V0333_SHA256,
        "b12_evals_commit": B12_EVALS_COMMIT,
        "b12_evals_archive_sha256": B12_EVALS_ARCHIVE_SHA256,
        "b12_evals_expected_snippets": B12_EVALS_EXPECTED_SNIPPETS,
        "smoke_exclude_sha256": dict(STAGE_B3_SMOKE_EXCLUDE_SHA256),
        "tokenizer_revision": STAGE_B3_TOKENIZER_REVISION,
        "tokenizer_sha256": dict(STAGE_B3_TOKENIZER_SHA256),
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
