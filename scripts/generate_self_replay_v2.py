#!/usr/bin/env python3
"""Planned Colab self-replay generator for SFT v2 (~15% of open replay = ~34 multi-turn uk/en rows).

Generates short 2-turn general conversations answered by base ``google/gemma-4-E4B-it``
(Apache-2.0, pinned revision ``4ecc2ba63bcac23ba4a767fc87025b1450f84c9c``) using the EXACT
Gemma 4 chat template with ``enable_thinking=False`` and ``"tools": []``.

PREPARED ONLY — DO NOT RUN ON COLAB UNTIL APPROVED BY GATE.
Supports ``--dry-run`` purely on CPU to validate the prompt pool, language purity, and LeakageGuard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from capri_ft.open_datasets import is_blocked_by_leakage_guard, load_leakage_guard
from capri_ft.open_replay_v2 import (
    GEMMA4_SELF_REPLAY_LICENSE,
    GEMMA4_SELF_REPLAY_MODEL,
    GEMMA4_SELF_REPLAY_REVISION,
    NEUTRAL_EN_SYSTEM_PROMPT,
    NEUTRAL_UK_SYSTEM_PROMPT,
    is_clean_en_text,
    is_clean_uk_text,
    validate_self_replay_record,
)

# 38 curated neutral 2-turn general-knowledge conversation seeds (24 UK + 14 EN)
# to yield >= 34 clean self-replay rows after strict filtering (~15% of 230 open replay rows).
SELF_REPLAY_PROMPT_SEEDS: tuple[dict[str, Any], ...] = (
    # --- Ukrainian 2-turn seeds (24) ---
    {
        "seed_id": "uk_mt_01",
        "language": "uk",
        "user_turns": [
            "Коротко поясни, чим відрізняється постійний струм від змінного.",
            "А чому для передачі електроенергії на великі відстані частіше використовують саме змінний струм?",
        ],
    },
    {
        "seed_id": "uk_mt_02",
        "language": "uk",
        "user_turns": [
            "Чому взимку дні коротші, ніж улітку?",
            "А чи однаково це відчувається на екваторі та в Україні?",
        ],
    },
    {
        "seed_id": "uk_mt_03",
        "language": "uk",
        "user_turns": [
            "Як просто пояснити, що таке інфляція?",
            "Наведи один побутовий приклад, як вона впливає на заощадження.",
        ],
    },
    {
        "seed_id": "uk_mt_04",
        "language": "uk",
        "user_turns": [
            "Що таке фотосинтез і навіщо він потрібен рослинам?",
            "А чи відбувається він уночі без сонячного світла?",
        ],
    },
    {
        "seed_id": "uk_mt_05",
        "language": "uk",
        "user_turns": [
            "Яка різниця між бактеріями та вірусами?",
            "Тому антибіотики не діють на застуду, викликану вірусом?",
        ],
    },
    {
        "seed_id": "uk_mt_06",
        "language": "uk",
        "user_turns": [
            "Поясни простими словами, як працює холодильник.",
            "Чому задня решітка холодильника зазвичай тепла на дотик?",
        ],
    },
    {
        "seed_id": "uk_mt_07",
        "language": "uk",
        "user_turns": [
            "Чому вода кипить швидше або при нижчій температурі високо в горах?",
            "Як це впливає на час варіння картоплі чи макаронів у поході?",
        ],
    },
    {
        "seed_id": "uk_mt_08",
        "language": "uk",
        "user_turns": [
            "У чому різниця між HTTP та HTTPS?",
            "Чи означає значок замка в браузері, що сайт гарантовано чесний?",
        ],
    },
    {
        "seed_id": "uk_mt_09",
        "language": "uk",
        "user_turns": [
            "Що таке git commit і навіщо писати зрозумілі повідомлення до комітів?",
            "А чим відрізняється git merge від git rebase у двох реченнях?",
        ],
    },
    {
        "seed_id": "uk_mt_10",
        "language": "uk",
        "user_turns": [
            "Чому утворюється веселка після дощу?",
            "Чи можна підійти до місця, де веселка ніби торкається землі?",
        ],
    },
    {
        "seed_id": "uk_mt_11",
        "language": "uk",
        "user_turns": [
            "Як правильно зберігати кавові зерна вдома, щоб вони довше залишалися ароматними?",
            "Чи варто тримати відкриту пачку кави в холодильнику?",
        ],
    },
    {
        "seed_id": "uk_mt_12",
        "language": "uk",
        "user_turns": [
            "Поясни різницю між масою та вагою у фізиці.",
            "Що зміниться з масою і вагою космонавта на Місяці?",
        ],
    },
    {
        "seed_id": "uk_mt_13",
        "language": "uk",
        "user_turns": [
            "Які три основні типи гірських порід виділяють у геології?",
            "До якого типу належить граніт, поширений на Українському щиті?",
        ],
    },
    {
        "seed_id": "uk_mt_14",
        "language": "uk",
        "user_turns": [
            "Що таке DNS і навіщо він потрібен для роботи сайтів?",
            "Що станеться, якщо DNS-сервер тимчасово не відповідає?",
        ],
    },
    {
        "seed_id": "uk_mt_15",
        "language": "uk",
        "user_turns": [
            "Чому літаки залишають білі смуги в небі?",
            "Чому інколи ці смуги швидко зникають, а інколи тримаються довго?",
        ],
    },
    {
        "seed_id": "uk_mt_16",
        "language": "uk",
        "user_turns": [
            "Чим відрізняється оперативна пам'ять (RAM) від SSD-накопичувача?",
            "Чому комп'ютер починає повільніше працювати, коли RAM майже заповнена?",
        ],
    },
    {
        "seed_id": "uk_mt_17",
        "language": "uk",
        "user_turns": [
            "Як працює GPS у смартфоні, щоб визначити координати?",
            "Чому в тунелі або підземному паркінгу сигнал GPS зникає?",
        ],
    },
    {
        "seed_id": "uk_mt_18",
        "language": "uk",
        "user_turns": [
            "Що таке складний відсоток у фінансах?",
            "Чому ранній старт заощаджень дає таку велику перевагу завдяки складному відсотку?",
        ],
    },
    {
        "seed_id": "uk_mt_19",
        "language": "uk",
        "user_turns": [
            "Чому листя дерев восени змінює колір із зеленого на жовтий і червоний?",
            "А чому хвойні дерева здебільшого залишаються зеленими взимку?",
        ],
    },
    {
        "seed_id": "uk_mt_20",
        "language": "uk",
        "user_turns": [
            "Коротко поясни, що таке реляційна база даних і навіщо потрібні ключі таблиць.",
            "У якому випадку індекс у таблиці прискорює запит, а коли може заважати?",
        ],
    },
    {
        "seed_id": "uk_mt_21",
        "language": "uk",
        "user_turns": [
            "Чому дріжджі змушують тісто підніматися під час випікання хліба?",
            "Що буде, якщо додати занадто гарячу воду під час замішування дріжджового тіста?",
        ],
    },
    {
        "seed_id": "uk_mt_22",
        "language": "uk",
        "user_turns": [
            "Що таке парниковий ефект і чи він взагалі корисний для Землі?",
            "Чому його надмірне посилення призводить до зміни клімату?",
        ],
    },
    {
        "seed_id": "uk_mt_23",
        "language": "uk",
        "user_turns": [
            "Як відрізнити синоніми від антонімів на простому прикладі?",
            "Наведи два приклади українських паронімів, які часто плутають.",
        ],
    },
    {
        "seed_id": "uk_mt_24",
        "language": "uk",
        "user_turns": [
            "Чому океанська вода солона, а річкова — переважно прісна?",
            "Чи змінюється солоність океану біля гирл великих річок?",
        ],
    },
    # --- English 2-turn seeds (14) ---
    {
        "seed_id": "en_mt_01",
        "language": "en",
        "user_turns": [
            "Briefly explain the difference between a process and a thread in an operating system.",
            "When would you prefer multiple processes over multiple threads in Python?",
        ],
    },
    {
        "seed_id": "en_mt_02",
        "language": "en",
        "user_turns": [
            "Why does bread turn brown and develop flavor when toasted?",
            "Is that the same chemical reaction as caramelization?",
        ],
    },
    {
        "seed_id": "en_mt_03",
        "language": "en",
        "user_turns": [
            "How does a binary search algorithm achieve O(log n) lookup time?",
            "What prerequisite must the input array satisfy before binary search works?",
        ],
    },
    {
        "seed_id": "en_mt_04",
        "language": "en",
        "user_turns": [
            "What causes ocean tides on Earth?",
            "Why are there usually two high tides per day instead of one?",
        ],
    },
    {
        "seed_id": "en_mt_05",
        "language": "en",
        "user_turns": [
            "Explain the difference between symmetric and asymmetric encryption in two sentences.",
            "Why does TLS use both during a web connection?",
        ],
    },
    {
        "seed_id": "en_mt_06",
        "language": "en",
        "user_turns": [
            "What is the difference between mean and median?",
            "Give a quick example where median is much more informative than mean.",
        ],
    },
    {
        "seed_id": "en_mt_07",
        "language": "en",
        "user_turns": [
            "How do noise-canceling headphones reduce steady background hum?",
            "Why are they less effective against sudden, sharp sounds like voices?",
        ],
    },
    {
        "seed_id": "en_mt_08",
        "language": "en",
        "user_turns": [
            "What is the role of a CPU cache?",
            "Why can't we just make L1 cache as large as main RAM?",
        ],
    },
    {
        "seed_id": "en_mt_09",
        "language": "en",
        "user_turns": [
            "Why do we see lightning before we hear thunder?",
            "How can you roughly estimate the distance of a storm in kilometers?",
        ],
    },
    {
        "seed_id": "en_mt_10",
        "language": "en",
        "user_turns": [
            "What is the difference between precision and recall in binary classification?",
            "Which metric matters more for a spam filter if losing important emails is costly?",
        ],
    },
    {
        "seed_id": "en_mt_11",
        "language": "en",
        "user_turns": [
            "Why does salt melt ice on winter sidewalks?",
            "Does regular table salt still work well at minus 30 degrees Celsius?",
        ],
    },
    {
        "seed_id": "en_mt_12",
        "language": "en",
        "user_turns": [
            "Briefly explain what idempotency means in REST API design.",
            "Which common HTTP methods are expected to be idempotent?",
        ],
    },
    {
        "seed_id": "en_mt_13",
        "language": "en",
        "user_turns": [
            "How do plants transport water from their roots up to tall leaves?",
            "What role does evaporation from the leaves play in that process?",
        ],
    },
    {
        "seed_id": "en_mt_14",
        "language": "en",
        "user_turns": [
            "What is the difference between lossless and lossy audio compression?",
            "Give one example format of each and when you'd pick it.",
        ],
    },
)


def validate_prompt_pool(
    seeds: Sequence[dict[str, Any]] = SELF_REPLAY_PROMPT_SEEDS,
    *,
    use_leakage_guard: bool = True,
    evals_root: Path | None = None,
) -> dict[str, Any]:
    """Validate all self-replay prompt seeds offline on CPU (language, multi-turn, LeakageGuard)."""
    guard = load_leakage_guard(enabled=use_leakage_guard, evals_root=evals_root)
    uk_count = 0
    en_count = 0
    mt_count = 0
    leakage_hits = 0

    for item in seeds:
        lang = item["language"]
        turns = item["user_turns"]
        if len(turns) >= 2:
            mt_count += 1
        if lang == "uk":
            uk_count += 1
            for t in turns:
                if not is_clean_uk_text(t):
                    raise ValueError(f"Non-clean UK prompt in {item['seed_id']}: {t!r}")
        elif lang == "en":
            en_count += 1
            for t in turns:
                if not is_clean_en_text(t):
                    raise ValueError(f"Non-clean EN prompt in {item['seed_id']}: {t!r}")
        else:
            raise ValueError(f"Unsupported language {lang!r} in {item['seed_id']}")

        if guard is not None:
            probe_rec = {
                "id": item["seed_id"],
                "messages": [{"role": "user", "content": t} for t in turns],
            }
            if is_blocked_by_leakage_guard(probe_rec, guard):
                leakage_hits += 1

    if leakage_hits > 0:
        raise ValueError(f"Self-replay prompt pool had {leakage_hits} LeakageGuard hits!")

    return {
        "mode": "dry_run",
        "base_model": GEMMA4_SELF_REPLAY_MODEL,
        "revision": GEMMA4_SELF_REPLAY_REVISION,
        "license": GEMMA4_SELF_REPLAY_LICENSE,
        "prompt_pool_count": len(seeds),
        "uk_prompts": uk_count,
        "en_prompts": en_count,
        "multiturn_prompts": mt_count,
        "leakage_hits": leakage_hits,
    }


def generate_self_replay_on_gpu(
    *,
    out_path: Path,
    base_model: str = GEMMA4_SELF_REPLAY_MODEL,
    revision: str = GEMMA4_SELF_REPLAY_REVISION,
    max_new_tokens: int = 256,
    max_reply_chars: int = 1200,
    temperature: float = 0.7,
    top_p: float = 0.9,
    use_leakage_guard: bool = True,
    evals_root: Path | None = None,
) -> dict[str, Any]:
    """Run base Gemma 4 E4B-it inference on Colab GPU to generate multi-turn self-replay JSONL."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    guard = load_leakage_guard(enabled=use_leakage_guard, evals_root=evals_root)
    processor = AutoProcessor.from_pretrained(base_model, revision=revision)
    tokenizer = getattr(processor, "tokenizer", processor)
    model = AutoModelForMultimodalLM.from_pretrained(
        base_model,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    source_tag = f"{base_model}@{revision}|license={GEMMA4_SELF_REPLAY_LICENSE}"
    kept: list[dict[str, Any]] = []
    dropped = 0

    for item in SELF_REPLAY_PROMPT_SEEDS:
        lang = item["language"]
        sys_prompt = NEUTRAL_UK_SYSTEM_PROMPT if lang == "uk" else NEUTRAL_EN_SYSTEM_PROMPT
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        ok = True
        for user_turn in item["user_turns"]:
            messages.append({"role": "user", "content": user_turn})
            prompt_text = processor.apply_chat_template(
                messages,
                tools=None,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(
                model.device
            )
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0.0,
                    temperature=temperature if temperature > 0.0 else None,
                    top_p=top_p if temperature > 0.0 else None,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
            reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            if not reply:
                ok = False
                break
            messages.append({"role": "assistant", "content": reply})

        if not ok:
            dropped += 1
            continue

        digest = hashlib.sha256(
            f"{source_tag}\n{json.dumps(messages, ensure_ascii=False)}".encode("utf-8")
        ).hexdigest()[:12]
        candidate = {
            "id": f"replay_self_{lang}_{digest}",
            "source": source_tag,
            "category": f"open_replay_self_{lang}",
            "language": lang,
            "tools": [],
            "messages": messages,
        }
        validated = validate_self_replay_record(candidate, max_reply_chars=max_reply_chars)
        if validated is None or is_blocked_by_leakage_guard(validated, guard):
            dropped += 1
            continue
        kept.append(validated)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in kept:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "mode": "gpu_generate",
        "base_model": base_model,
        "revision": revision,
        "license": GEMMA4_SELF_REPLAY_LICENSE,
        "out_path": str(out_path),
        "kept": len(kept),
        "dropped": dropped,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate base google/gemma-4-E4B-it multi-turn self-replay JSONL for SFT v2."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-model", default=GEMMA4_SELF_REPLAY_MODEL)
    parser.add_argument("--revision", default=GEMMA4_SELF_REPLAY_REVISION)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-reply-chars", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--evals-root", type=Path, default=None)
    parser.add_argument("--no-leakage-guard", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run:
        summary = validate_prompt_pool(
            use_leakage_guard=not args.no_leakage_guard,
            evals_root=args.evals_root,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    summary = generate_self_replay_on_gpu(
        out_path=args.out,
        base_model=args.base_model,
        revision=args.revision,
        max_new_tokens=args.max_new_tokens,
        max_reply_chars=args.max_reply_chars,
        temperature=args.temperature,
        top_p=args.top_p,
        use_leakage_guard=not args.no_leakage_guard,
        evals_root=args.evals_root,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
