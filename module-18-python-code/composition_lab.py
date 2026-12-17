"""Продолжаем с весов number_model. Записываем нетронутый вывод каждой пробы."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from composition_data import (
    DEV,
    DIALOG,
    ROLES,
    RULE,
    SOURCE,
    mbpp_examples,
    task_groups,
)
from composition_exam import COURSE_WORDING, DETAILED, REQUIREMENTS, SHORT
from doc_lab import extend_context
from free_lab import UNKNOWN, expand_vocabulary, generate, task_token, words
from number_lab import encode, write_json
from save_safetensors import load_model_from_safetensors
from safetensors.torch import save_file


def train(model, tokenizer, groups, steps=3200):
    # В уроке 18.13 группы идут в таком порядке. Сначала целые программы, потом части
    # программ и в конце функции из MBPP. В уроке 18.14 передадим сюда другие группы.
    device = next(model.parameters()).device
    # Один раз превращаем каждую пару в два тензора. Формат запроса и маску для
    # ответа берём из number_lab.
    groups = [[encode(example, tokenizer) for example in group] for group in groups]
    # Сразу проверим самый длинный пример. Так не придётся прерывать обучение
    # посередине, когда он впервые попадёт в батч.
    if max(len(x) for group in groups for x, _ in group) > model.max_seq_length:
        raise ValueError("Обучающий пример не помещается в окно")
    # Отдельный генератор задаёт порядок выбора примеров из каждой группы.
    rng = torch.Generator().manual_seed(41)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008)
    model.train()
    for step in range(1, steps + 1):
        batch = []
        # Самая большая группа не должна вытеснять остальные. На каждом шаге берём
        # три целые программы, три фрагмента и две функции из MBPP.
        for group, count in zip(groups, (3, 3, 2)):
            batch.extend(
                # Выбор с возвращением. Один пример иногда попадёт в батч несколько
                # раз.
                group[i] for i in torch.randint(len(group), (count,), generator=rng)
            )
        # Длина каждой программы своя. Выравниваем только восемь выбранных строк и
        # переносим их туда же, где лежат веса модели.
        xs, ys = zip(*batch)
        x = pad_sequence(xs, batch_first=True, padding_value=tokenizer.eos_token_id).to(
            device
        )
        y = pad_sequence(ys, batch_first=True, padding_value=-100).to(device)
        # У добавленных слов задания ID начинаются за пределами исходного словаря
        # GPT-2. Каждое такое слово с вероятностью 3,5% заменим на UNKNOWN.
        hide = (x >= tokenizer.vocab_size) & (
            torch.rand(x.shape, device=device) < 0.035
        )
        x.masked_fill_(hide, tokenizer.convert_tokens_to_ids(UNKNOWN))
        # При расчёте ошибки игнорируем условие и добавленные справа позиции. Дальше
        # обновляем параметры по всем токенам ответов в батче.
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 400 == 0:
            print(f"Шаг {step}: {loss.item():.4f}", flush=True)


def examine(model, tokenizer):
    def attempt(requests):
        # Каждый вызов generate начинается со своего запроса. Для трёх частей это три
        # отдельных ответа, а для целой программы один.
        parts = [generate(model, tokenizer, text) for text in requests]
        # Считаем SHA-256 по тем байтам, которые запишем на диск. Проверка игры
        # сможет заметить даже добавленный в конце перевод строки.
        data = "".join(parts).encode("utf-8")
        return {
            "requests": requests,
            "parts": parts,
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    # Первые три варианта проверяют, что получится за один ответ. Меняется только
    # подробность и формулировка задания.
    result = {
        "short": attempt([SHORT]),
        "detailed": attempt([DETAILED]),
        "course": attempt(["Программа. " + " ".join(COURSE_WORDING)]),
        # Здесь просим каждую часть отдельно. Повторяем опыт с обычными фразами и с
        # формулировками из учебных заданий.
        "sections": attempt(
            [role + ". " + text for role, text in zip(ROLES, REQUIREMENTS)]
        ),
        "course_sections": attempt(
            [role + ". " + text for role, text in zip(ROLES, COURSE_WORDING)]
        ),
    }
    for name, record in result.items():
        # Между частями ничего не добавляем, даже перевод строки.
        Path(f"transfer_{name}.txt").write_bytes(
            "".join(record["parts"]).encode("utf-8")
        )
    dev = []
    # Для двух задач DEV знаем точное решение. Из каждой части берём первую
    # формулировку и собираем вопрос для модели.
    for key in DEV:
        blocks = [table[k] for table, k in zip((SOURCE, RULE, DIALOG), key)]
        request = "Программа. " + " ".join(b[0][0] for b in blocks)
        code = generate(model, tokenizer, request)
        dev.append(
            {
                "key": key,
                "request": request,
                "code": code,
                # exact требует посимвольного совпадения. Даже при одинаковом
                # поведении программ лишний пробел изменит результат такого
                # сравнения.
                "exact": code == "".join(b[1] for b in blocks),
            }
        )
    return {
        "gpu": torch.cuda.get_device_name(),
        "seed": 41,
        "steps": 3200,
        "probes": result,
        "dev": dev,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="Повторить генерацию из сохранённых весов"
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Нужна CUDA из урока 18.1")
    # С --replay читаем уже обученные веса. При первом запуске начинаем с весов и
    # словаря после задач на сравнение чисел.
    prefix = "composition" if args.replay else "number"
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    old = json.loads(Path(f"{prefix}_words.json").read_text(encoding="utf-8"))
    tokenizer.add_tokens(old)
    model = load_model_from_safetensors(
        f"{prefix}_model.safetensors", f"{prefix}_config.json"
    )
    if not args.replay:
        torch.manual_seed(41)
        # Все три группы нужны только для обучения. При повторной генерации файл с
        # выборкой MBPP читать не придётся.
        full, parts = task_groups()
        mbpp = mbpp_examples()
        groups = (full, parts, mbpp)
        # Берём слова из текстов обучающих заданий. Отложенные просьбы об игре при
        # составлении словаря не используем.
        new = sorted(
            {
                task_token(w)
                for group in groups
                for text, _ in group
                for w in words(text)
            }
            - set(old)
        )
        # Старые ID оставляем на местах. Под новые токены расширяем входную и
        # выходную матрицы, а для длинных ответов увеличиваем окно.
        tokenizer.add_tokens(new)
        expand_vocabulary(model, len(tokenizer))
        extend_context(model, 320)
        print(
            torch.cuda.get_device_name(),
            "Полные/части/MBPP:",
            [len(g) for g in groups],
            flush=True,
        )
        # По умолчанию train сделает 3200 шагов. Сохраним результат под новым именем,
        # чтобы оставить исходные веса для опыта без MBPP.
        train(model.to("cuda"), tokenizer, groups)
        save_file(model.cpu().state_dict(), "composition_model.safetensors")
        # Вместе с весами записываем новые размеры таблиц и весь список добавленных
        # токенов в том же порядке.
        config = json.loads(Path("number_config.json").read_text(encoding="utf-8"))
        config.update(max_seq_length=model.max_seq_length, vocab_size=model.vocab_size)
        write_json("composition_config.json", config)
        write_json("composition_words.json", old + new)
    # При обычном запуске и с --replay задаём одни и те же вопросы. В отчёте можно
    # сравнить и текст ответов, и контрольные суммы.
    result = examine(model.to("cuda"), tokenizer)
    write_json("composition_results.json", result)
    print({name: data["sha256"] for name, data in result["probes"].items()}, flush=True)


if __name__ == "__main__":
    main()
