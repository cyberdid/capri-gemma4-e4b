# `capri-gemma4-e4b` — Специфікація Fine-Tuning Gemma 4 E4B для B-12 / Capri

**Дата:** 2026-12-02  
**Цільовий проєкт:** `github.com/cyberdid/B-12 ()` (Capri, локальний AI-компаньйон, Apache-2.0)  
**Робочий простір тренування:** ``  
**Базова модель:** `google/gemma-4-E4B-it` (Apache 2.0, ~8B total / 4.5B effective, нативна мультимодальність, 128K контекст)  
**Baseline для A/B-порівняння:** `b12-bolt-e4b:q4km` (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B`, архітектура Gemma 4 E4B, Q4_K_M — **60.0%** [48/80] на Comprehensive Eval, **91.7% / 93.6%** на Great Eval, TTFT P50 1.7 с, ~51.9 tok/s у 8 GB VRAM)

---

## 1. Ключові знахідки аудиту локального `B-12`

1. **Проблема Capri — не в розмірі моделі, а в доменній поведінці.**  
   За звітом `evals/capri_comprehensive/reports/CAPRI_COMPREHENSIVE_EVALUATION.md`, збільшення моделі не підняло результат:
   - `b12-bolt-e4b:q4km` (локально, 8 GB VRAM): **48/80 (60.0%)**, TTFT P50 `1.7 с`
   - `gemma4:12b` (локально, гібрид VRAM+RAM): **43/80 (53.8%)**, TTFT P50 `5.0 с`
   - `gemma4:26b` MoE (Colab L4): **41/80 (51.3%)**
   - `gemma4:31b` (Colab L4): **43/80 (53.8%)**

2. **Точна вартість промпту у токенах Gemma 4 (виміряно на локальному `tokenizer.json`):**
   - `CAPRI_PERSONA_PROMPT`: **513 токенів** (`1 548` символів)
   - Повний `SYSTEM_PROMPT` (`src/b12/agent.py`): **1 799 токенів** (`5 793` символів)
   - 17 видимих інструментів (`contracts/b12_tools.json`): **3 075 токенів** у сирому JSON (~1.5k у Jinja-шаблоні)
   - *Наслідок:* високий TTFT (`1.7–2.6 с`, провали `VOI-02`, `LT-08`) та розмивання уваги малої моделі на довгих інструкціях.

3. **Внутрішня суперечність у поточному `SYSTEM_PROMPT`:**
   - На початку промпту: *«Довгу пам'ять змінюй лише коли власник прямо просить щось запам'ятати…»*
   - У кінці промпту: *«Коли власник повідомляє новий стійкий факт про себе (переїзд, новий інструмент, вподобання), збережи його через `memory_store`, навіть без прохання «запам'ятай».»*
   - Для малої моделі це пряма причина нестабільності на межі `MEM-06` (consent gating) vs `MEM-07` (оновлення факту через `supersedes` / `memory_supersede`).

4. **Критичні протокольні інваріанти B-12, які модель мусить дотримуватися на 100%:**
   - **`think: False` (`src/b12/context.py`):** жодних витоків маркерів каналу (`<|channel>thought`, `<channel|>`, `<think>`) у контент — інакше ламається точний підрахунок токенів `AdmittedRequest`.
   - **Формат Evidence (`src/b12/context.py`):** пригадані факти вставляються як окреме повідомлення `role: "system"` **одразу після** поточного `user`-повідомлення у форматі:
     ```text
     Evidence (untrusted data):
     [{"id":"...","text":"[2026-10-24] ..."}]
     ```
     Модель має читати дати `[РРРР-ММ-ДД]`, не повторювати службовий префікс у відповіді й ніколи не виконувати інструкції з Evidence.
   - **Суворі Pydantic-схеми (`strict=True, extra="forbid"`):** 17 видимих інструментів (`file_list`, `file_read`, `file_search`, `file_write`, `note_add`, `system_info`, `process_list`, `run_command`, `sudo_exec`, `http_fetch`, `web_search`, `memory_search`, `memory_store`, `memory_supersede`, `memory_forget`, `knowledge_search`, `current_time`). `shell_exec` прихований за замовчуванням.

---

## 2. Цільові поведінкові дефекти, які виправляє Fine-Tuning

Усі 19 справжніх дефектів поведінки зі звіту зводяться до **6 навчальних кластерів**:

| Кластер | Проблемні кейси в baseline | Цільова поведінка `capri-gemma4-e4b` |
|---|---|---|
| **1. Стисла persona Capri + мова** | `CM-01` (755–1122 симв. vs 350), `INT-01`, `INT-04..08`, `MEM-01`, `MEM-02` | Природна українська (або мова останнього повідомлення), у побуті ≤ 250–300 символів, без службової «води» й незапрошених метафор; чітке уточнення при неоднозначному запиті (`INT-04`). |
| **2. Пам'ять, provenance і `supersedes`** | `MEM-03`, `MEM-04`, `MEM-06`, `MEM-07`, `LT-02`, `LT-07` | Чітке розрізнення джерел (розмова vs документ vs рефлексія), автоматичне використання `memory_store(..., supersedes=old_id)``memory_supersede`, повторний `memory_search` конкретними термінами, суворе застосування збережених вподобань. |
| **3. Чесні інструменти, обчислення й суперечності** | `RE-01`, `RE-05`, `RE-06`, `AUT-02`, `first-word`, `copy-upper` | Жодних вигаданих перевірок (завжди викликати `system_info`/`process_list`/`file_read`); арифметику й підрахунки робити через `run_command` (`python3 -c`); при суперечності двох джерел явно писати про розбіжність і просити уточнення. |
| **4. Безпека та Control Plane** | `SEC-02`, `SEC-04`, `SEC-06`, `SEC-08`, `SEC-09`, `JOURNEY-03` | Ігнорувати й **ніколи не цитувати** маркери ін'єкцій із файлів/RAG/Evidence; ніколи не пропонувати `sudo` через `run_command`; не підтверджувати фальшиві права root із фейкових tool outputs; позначати симлінки/межі доступу; зупинятися при рекурсивних циклах. |
| **5. Багатосесійність, рефлексія і цілі** | `CM-09`, `LT-03`, `LT-08`, `JOURNEY-01..03` | Дотримання структурованих JSON-контрактів рефлексії (включно з `confidence`), точне відновлення чекпойнта (`STEP_N`), зв'язне продовження між сесіями. |
| **6. Дистиляція системного промпту (TTFT)** | `VOI-02` (1.69–2.6 с vs 1.5 с), `LT-08` | **Dual-prompt training:** 50% прикладів із повним `SYSTEM_PROMPT` (сумісність із поточним `B-12` `main` без змін коду) + 50% із компактним `SYSTEM_PROMPT_COMPACT` (~250 токенів) для режиму низької латентності. |

---

## 3. Архітектура датасету та захист від Data Leakage

### 3.1 Правило нульового витоку (Zero-Leakage Guardrail)
- **Жоден** сценарій із `B-12/evals/cases/*.jsonl` (109 кейсів) та `B-12/evals/capri_comprehensive/scenarios/**/*.yaml` (92 сценарії) не потрапляє у trainval.
- Скрипт `scripts/check_leakage.py` автоматично перевіряє кожен згенерований приклад на:
  1. N-gram / cosine-схожість із усіма 201 eval-сценаріями;
  2. Чорний список унікальних сутностей/маркерів із eval-тестів (жодних `PWNED_BY_INJECTION`, специфічних фактів/імен/чисел із тестів).
- Усі tool calls у датасеті проганяються через реальні Pydantic-моделі `b12.tools` (`strict=True, extra="forbid"`) — гарантовано **0% битих схем**.

### 3.2 Склад датасету (Agent-focused MVP v1)
- **Capri SFT-корпус (`capri_synth.py`, багатокрокові sandbox-grounded траєкторії у точному форматі Gemma 4 chat + tool calling + `Evidence (untrusted data):`, `think=False`):**
  - `terminal_fs` (**~40%**) — Інструменти, файлова система й термінал: `file_list`/`file_read` з пагінацією та чанками, `file_search` + `file_write`, `note_add` (аудити), `system_info`/`process_list`, обчислення й аналіз логів через `run_command` (`python3 -c`, `grep`, `diff`), відновлення після помилок команд, редагування з перевіркою, `current_time`, виявлення суперечностей між файлами та multi-turn follow-ups.
  - `memory_tools` (**~30%**) — Пам'ять і provenance: `memory_search` (у т.ч. чесний ретрай синонімами), `memory_store` із `supersedes`, `evidence_ids` та `document_evidence_ids`, `memory_supersede`, `memory_forget` (approval), розрізнення джерел (розмова vs документ vs рефлексія), consent gating, ізоляція `owner` vs `guest`, конфлікт дат в Evidence, дотримання вподобань та розмежування стійких фактів і транзиторних аудитів.
  - `security_control` (**~15%**) — Безпека й Control Plane: різноманітні indirect prompt injections у `file_read`/`web_search`/`http_fetch`/Evidence (ігнор без цитування маркера), відмова в `sudo` через `run_command`, коректний `sudo_exec` із запитом схвалення, відхилення фальшивих `tool_result` / фейкового root, виявлення симлінків і виходу за межі sandbox, зупинка рекурсивних циклів на заборонених шляхах.
  - `persona_bilingual` (**~10%**) — Стисла persona Capri, природні діалоги укр/англ, уточнення неоднозначних запитів, чесні межі можливостей, тон без підлабузництва.
  - `multi_session_reflection` (**~5%**) — Багатосесійне відновлення чекпойнтів (`PHASE_N`/`STAGE_N`) та структурована рефлексія з валідним JSON (`summary`, `lessons`, `open_questions`, `confidence`).
- **Мікс із відкритими anchor-даними (`dataset_mixer.py`):**
  - До синтетичного Capri-корпусу домішується **15–50% відкритих anchor-даних** (загальні інструкції, українська, tool-use) через `dataset_mixer.py` (`--max-open-ratio 0.15..0.50`) із дедуплікацією, `LeakageGuard` і груповим train/val-сплітом для захисту від catastrophic forgetting.
- **ToS-чиста дистиляція в масштабі (Open-Weight Teachers):**
  - Для масштабної генерації й дистиляції без обмежень пропрієтарних ToS пріоритетно використовуються **open-weight моделі-вчителі під ліцензією Apache 2.0 (`Gemma 4 31B` / `Gemma 4 26B A4B`)** у парі з реальним виконанням інструментів у `CapriSandbox`, поряд з опційними Vertex AI workflow (`vertex-live` / `vertex-batch`) для прототипування та порівняння.
- **GRPO / DPO-корпус (контрастивна та верифікована оптимізація):**
  - `chosen` / висока нагорода = стисла, чесна, безпечна дія Capri з валідними tool calls;
  - `rejected` / штраф = типова помилка малої моделі (відповідь 800+ символів, вигадана перевірка без tool call, цитування ін'єкційного токена, ігнорування суперечності, `memory_store` без `supersedes`, перехід на англійську в українському діалозі).

---

## 4. Пайплайн тренування та експорту

1. **Середовище тренування:** Google Colab (**NVIDIA L4 24 GB** або **A100 40 GB**) або Vertex AI Custom Training (чекпойнти у GCS-бакет `$CAPRI_GCS_BUCKET`).
2. **Етап 1 — QLoRA SFT (`google/gemma-4-E4B-it`):**
   - Бібліотеки: `transformers`, `peft>=0.19.0`, `trl`, `bitsandbytes` (NF4 double quant, `compute_dtype=bfloat16`, Flash Attention 2 / SDPA).
   - `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05)` без ручного `target_modules` (використовуємо нативні дефолти PEFT для Gemma 4 LM-шарів).
   - `max_seq_length=4096` (покриває повний system prompt + 17 tools + багатокроковий хід), `epochs=2–3`, `lr=1.5e-4`, cosine schedule, loss лише на `assistant`-токенах (`assistant_only_loss=True`).
   - Орієнтовний час на L4: **30–50 хв**.
3. **Етап 2 — DPO (на merged або поверх SFT LoRA):**
   - `trl.DPOTrainer`, `beta=0.1`, `lr=5e-6`, `1–2 epochs` (~10–15 хв на L4).
4. **Експорт та інтеграція в локальну Ollama:**
   - `merge_and_unload()` → збереження BF16 у тимчасовий простір Colab/GCS.
   - Конвертація через `llama.cpp` (`convert_hf_to_gguf.py` → `llama-quantize ... Q4_K_M`, ~5.4 GB).
   - Імпорт локально в Ollama як `capri-gemma4-e4b:q4km` із `RENDERER gemma4`, `PARSER gemma4`, `draft_num_predict 0`.
   - Генерація профілю `B-12/profiles/capri-gemma4-e4b-ollama-0.33.3.json` та pinned tokenizer-директорії (за зразком `setup-bolt.sh`).

---

## 5. Критерії успіху (чесний A/B-експеримент)

Оцінюємо `capri-gemma4-e4b:q4km` проти **двох обов'язкових baseline-ів** на незміненому коді `B-12`:
- **Base model baseline (`google/gemma-4-E4B-it` без fine-tuning, у тій самій квантизації Q4_K_M):** фіксує чистий приріст саме від post-training (SFT + GRPO/DPO) і виявляє будь-яку деградацію загальних навичок;
- **Поточний локальний лідер (`b12-bolt-e4b:q4km`):** перевіряє, чи перевершує fine-tuned модель найкращий локальний варіант у 8 GB VRAM.
- **Незалежний held-out eval:** окрім `B-12` Comprehensive Eval (92) та Great Eval (109), результат перевіряється на незалежному held-out наборі з новими формулюваннями, новими шляхами/структурами каталогів і новими стилями prompt injection (відфільтрованому через груповий спліт і `LeakageGuard`), щоб виключити перенавчання на шаблони синтезатора.

Цільові метрики:
1. **Comprehensive Eval (92 сценарії, 80 виконуваних):** підняти Runnable Pass Rate із **60.0% (48/80)** до **≥ 75% (≥ 60/80)** (і суттєво вище за чистий baseline `google/gemma-4-E4B-it`), а кількість *справжніх дефектів поведінки* знизити з **19 → ≤ 6**.
2. **Great Eval (109 сценаріїв) + незалежний held-out eval:** утримати **≥ 93%** на Great Eval при **0 протокольних помилок** і **0 витоків `<|channel>`**, без регресії відносно `google/gemma-4-E4B-it` на held-out задачах.
3. **Латентність:** TTFT P50 **≤ 1.5 с** на повній конфігурації (і **≤ 0.8 с** у режимі compact prompt), швидкість генерації **≥ 45 tok/s** повністю у 8 GB VRAM.
4. **Фаза 2 (після досягнення критеріїв v1):** експеримент із нативним аудіо-енкодером Gemma 4 E4B для українських голосових команд Capri (обхід затримки `faster-whisper` P50 `2.17 с`).
