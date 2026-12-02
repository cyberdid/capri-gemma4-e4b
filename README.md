# `capri-gemma4-e4b` — Gemma 4 E4B Post-Training Pipeline for B-12 / Capri

Повний наскрізний пайплайн спеціалізації **Gemma 4 E4B** (`google/gemma-4-E4B-it`) під локального AI-компаньйона [B-12 / Capri](https://github.com/cyberdid/B-12) з фокусом на агентну роботу в терміналі, файловій системі, керування пам’яттю (`memory_store` + `supersedes`, `memory_supersede`, `Evidence (untrusted data):`) та 17 інструментів `B-12`.

Репозиторій `B-12` використовується **тільки на читання** — усі артефакти, датасети, тренери та A/B-оцінки живуть тут.

---

## Структура проєкту

* [`SPEC.md`](SPEC.md) — технічна специфікація, аудит `B-12` та критерії A/B-приймання.
* `contracts/` — заморожені контракти з `B-12` (`b12_tools.json` — 17 видимих + `shell_exec`, `b12_system_prompt.txt`, `b12_persona_prompt.txt`).
* `src/capri_ft/`
  * `contracts.py` — суворий JSON-Schema валідатор усіх 18 інструментів B-12 (`strict=True, extra="forbid"`).
  * `validate.py` — валідатор SFT/DPO записів, розміщення `Evidence (untrusted data):`, чистоти `enable_thinking=False` (0 `<|channel>`/`<think>`), рендер і точний підрахунок токенів через канонічний Gemma 4 `chat_template.jinja`.
  * `leakage.py` + `scripts/check_leakage.py` — Zero-Leakage Guardrail (201 eval-сценарій `B-12`: 109 Great Eval + 92 Comprehensive Eval; 5-gram шингли + точні короткі промпти + char-trigram/word TF-IDF cosine similarity + 284 маркери).
  * `prompts.py` — `FULL_SYSTEM_PROMPT` (1 799 токенів), `FIXED_FULL_SYSTEM_PROMPT` і `COMPACT_SYSTEM_PROMPT` (254 токени) для dual-prompt навчання.
  * `sandbox_sim.py` — ізольована тимчасова пісочниця `CapriSandbox` для всіх 17 видимих інструментів B-12.
  * `capri_synth.py` — генератор 40 підтипів сценаріїв (термінал, ФС, пам’ять, безпека, мультисесійність): `seed`, `vertex-live` (Gemini 2.5 Pro/Flash через `GCLOUD_ADC`, з фільтром `part.thought`, retry та resume), `vertex-batch` і `grpo-prompts`.
  * `open_datasets.py` — стрімінговий завантажувач і мапер відкритих HF-корпусів (`xLAM`, `Hermes`, `NL2SH/Bash → run_command`, `Aya/OASST2 UK`).
  * `dataset_mixer.py` — збірка фінального `train.jsonl` / `val.jsonl` (контроль пропорції open/Capri, дедуплікація, fail-closed `LeakageGuard` + `validate`, стратифікований груповий спліт, `mix_report.json`).
  * `on_policy_dpo.py` — збір реальних on-policy помилок локальної моделі в Ollama по всіх кроках багатокрокових траєкторій у валідні DPO-пари.
* `train/`
  * `train_sft_qlora.py` — QLoRA SFT (`google/gemma-4-E4B-it`, `AutoModelForMultimodalLM`, NF4 BF16, `mm_token_type_ids`, точне маскування non-assistant + `<|tool_response>`).
  * `train_dpo.py` — DPO (`Gemma4DPOTrainer`, stacked L4 / merge A100, коректний Gemma 4 completion renderer).
  * `train_grpo_sandbox.py` — GRPO RLVR (`Gemma4GRPOTrainer`, 6 детермінованих анти-хак reward-функцій, KL-якір на SFT/DPO policy).
  * `export_gguf.py` — `merge_and_unload()` → `llama.cpp` GGUF `Q4_K_M` + SHA-256 + tokenizer bundle → GCS.
* `scripts/`
  * `launch_colab.sh` — headless запуск на Colab (`L4`/`A100`) через `colab run` із `EXIT`/`INT`/`TERM` trap для звільнення GPU.
  * `import_to_ollama.py` — імпорт GGUF в Ollama (`capri-gemma4-e4b:<tag>`), генерація каліброваного профілю `B-12` (`deploy/capri-gemma4-e4b-<tag>.json`) і smoke-тест із перевіркою `prompt_eval_count <= ModelProfile.count`.
  * `run_ab_eval.sh` — чесне read-only A/B-порівняння проти `b12-bolt-e4b:q4km` на обох eval-сьютах `B-12` (109 + 92 сценарії).

---

## Швидкі команди

### 1. Локальні тести
```bash
pytest -q
```

### 2. Збірка smoke-датасету (`v0.1`)
```bash
export PYTHONPATH=src:.
python3 -m capri_ft.capri_synth --mode seed --count 600 --seed 42 --out data/capri_seed.jsonl
python3 -m capri_ft.dataset_mixer --capri data/capri_seed.jsonl --out-dir data/smoke_v01 --val-ratio 0.08 --max-tokens 6144 --seed 42
python3 -m capri_ft.capri_synth --mode grpo-prompts --count 200 --seed 42 --out data/smoke_v01/grpo_prompts.jsonl
```

### 3. Генерація масштабного Capri-корпусу через Vertex AI (GCP)
```bash
export GOOGLE_CLOUD_PROJECT="<your-gcp-project>"
python3 -m capri_ft.capri_synth --mode vertex-live --count 5000 --seed 101 --out data/capri_vertex_live.jsonl
```

### 4. Запуск у Google Colab через `colab` CLI
```bash
export CAPRI_GCS_BUCKET="<your-gcs-bucket>"
export GCP_SA_KEY_B64="$(base64 -w0 /path/to/gcp-service-account-key.json)"

# Smoke v0.1 на L4 (~3–4 CU):
gcloud storage cp data/smoke_v01/train.jsonl data/smoke_v01/val.jsonl "gs://${CAPRI_GCS_BUCKET}/capri-gemma4-e4b/smoke-v01/data/"
./scripts/launch_colab.sh --stage smoke --run-name smoke-v01

# Експорт у GGUF Q4_K_M:
./scripts/launch_colab.sh --stage export --run-name smoke-v01 -- --adapter-path "gs://${CAPRI_GCS_BUCKET}/capri-gemma4-e4b/smoke-v01/adapter"
```

### 5. Імпорт у локальну Ollama та чесний A/B eval
```bash
python3 scripts/import_to_ollama.py \
  --gguf "gs://${CAPRI_GCS_BUCKET}/capri-gemma4-e4b/exports/smoke-v01/capri-gemma4-e4b-Q4_K_M.gguf" \
  --tokenizer-dir "gs://${CAPRI_GCS_BUCKET}/capri-gemma4-e4b/exports/smoke-v01/tokenizer" \
  --tag v01-q4km
./scripts/run_ab_eval.sh --tag v01-q4km --run-name smoke-v01-ab
```
