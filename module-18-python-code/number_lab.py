"""Дообучение на сравнениях. Запуск из папки с весами третьего этапа."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from free_lab import expand_vocabulary, generate, instruction_ids, task_token, words
from number_pairs import (
    CONTROL,
    FUNCTION_REQUEST,
    GAME_REQUEST,
    comparison_examples,
    direction,
    function_examples,
    question,
)
from save_safetensors import load_model_from_safetensors


def encode(example, tokenizer):
    # Ответом может быть одно слово или несколько строк Python. В обоих случаях
    # разбиваем его на токены одинаково.
    text, answer = example
    prefix = instruction_ids(tokenizer, text)
    # Даже в ответе из одного слова может быть несколько токенов. После последнего
    # добавляем EOS.
    suffix = tokenizer.encode(answer) + [tokenizer.eos_token_id]
    # Во входе последнего EOS нет. В целях он есть, а первую часть запроса закрываем
    # маской до позиции, которая предсказывает начало ответа.
    return (
        torch.tensor(prefix + suffix[:-1]),
        torch.tensor([-100] * (len(prefix) - 1) + suffix),
    )


def train(model, tokenizer, comparisons, functions, steps):
    # В каждом батче поровну ответов трёх направлений, плюс два примера кода.
    # Если брать пары наугад, равенства встретятся намного реже. Разделяем задачи по
    # правильной подсказке до выбора батча.
    groups = [
        [encode(p, tokenizer) for p in comparisons if p[1] == label]
        for label in ("больше", "меньше", "равно")
    ]
    # У четвёртой группы ответом служит код. В ней всего четыре примера, но в каждом
    # батче им отведено два места.
    groups.append([encode(p, tokenizer) for p in functions])
    rng = torch.Generator().manual_seed(42)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    model.train()
    for step in range(1, steps + 1):
        batch = []
        for group in groups:
            # Из каждой группы выбираем по два индекса. randint допускает повтор, так
            # что один пример может попасть в батч дважды.
            for i in torch.randint(len(group), (2,), generator=rng):
                batch.append(group[i])
        # Получилось восемь пар. Отделяем входы от целей и дополняем их до длины
        # самого длинного примера в этом батче.
        xs, ys = zip(*batch)
        x = pad_sequence(xs, batch_first=True, padding_value=tokenizer.eos_token_id).to(
            "cuda"
        )
        y = pad_sequence(ys, batch_first=True, padding_value=-100).to("cuda")
        # В loss учитываются все токены ответов, включая EOS. Длинная функция даст
        # больше учитываемых позиций, чем одно слово.
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        # Сбрасываем градиенты предыдущего шага и обновляем веса по текущему батчу.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 500 == 0:
            print(f"Шаг {step}: {loss.item():.4f}", flush=True)


def measure(model, tokenizer):
    rows = []
    # На 16 отложенных парах просим модель самой написать подсказку. Сгенерированную
    # функцию hint здесь не вызываем.
    for value, target in CONTROL:
        response = generate(model, tokenizer, question(value, target))
        rows.append(
            {
                "value": value,
                "target": target,
                # Для отчёта считаем верный ответ отдельно и сохраняем рядом с
                # дословным ответом модели.
                "expected": direction(value, target),
                "response": response,
            }
        )
    return rows


def write_json(name, value):
    # При ensure_ascii=False русские буквы останутся читаемыми в файле JSON.
    Path(name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ask", help="Отправить запрос сохранённой модели без обучения"
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Нужна CUDA. См. урок 18.1.")
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    # С ключом --ask сразу загружаем результат этого урока. Порядок слов в
    # number_words.json должен совпасть с порядком при обучении.
    if args.ask is not None:
        tokenizer.add_tokens(
            json.loads(Path("number_words.json").read_text(encoding="utf-8"))
        )
        model = load_model_from_safetensors(
            "number_model.safetensors", "number_config.json"
        ).to("cuda")
        print(generate(model, tokenizer, args.ask))
        return
    # При обычном запуске начинаем с модели из опыта с играми про слова. Сначала
    # восстанавливаем её словарь без изменений.
    old = json.loads(Path("free_words.json").read_text(encoding="utf-8"))
    tokenizer.add_tokens(old)
    model = load_model_from_safetensors(
        "free_model.safetensors", "free_config.json"
    ).to("cuda")
    # Пока не добавили новые токены, сохраним исходные ответы на просьбу об игре и на
    # те же 16 пар.
    before_game = generate(model, tokenizer, GAME_REQUEST)
    before = measure(model, tokenizer)
    comparisons = list(comparison_examples())
    functions = list(function_examples())
    # В словарь добавляем только слова из обучающих вопросов. Разность множеств
    # убирает слова, которым уже присвоены номера.
    new = sorted(
        {task_token(w) for text, _ in comparisons + functions for w in words(text)}
        - set(old)
    )
    tokenizer.add_tokens(new)
    # expand_vocabulary создаёт новые слои на CPU. Переносим туда старые веса,
    # расширяем таблицы и возвращаем всю модель на GPU.
    model.cpu()
    expand_vocabulary(model, len(tokenizer))
    model.to("cuda")
    print(torch.cuda.get_device_name(), flush=True)
    steps = 2000
    train(model, tokenizer, comparisons, functions, steps)
    # Разделим три результата. Модель может ошибиться в ответе на пару чисел,
    # написать правильную функцию и всё ещё не справиться с игрой.
    after = measure(model, tokenizer)
    helper = generate(model, tokenizer, FUNCTION_REQUEST)
    game = generate(model, tokenizer, GAME_REQUEST)
    print(
        "После обучения:",
        # Сравниваем весь ответ с эталонным словом. Лишний текст не засчитываем.
        sum(r["response"] == r["expected"] for r in after),
        "/",
        len(after),
    )
    print("Функция:\n" + helper + "\nОтвет на просьбу об игре:\n" + game)
    # Сохраняем сами запросы и ответы. Позже из поля helper возьмём функцию для игры
    # и проверим её отдельно на 400 парах.
    write_json(
        "number_results.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "seed": 42,
            "steps": steps,
            "comparisons": len(comparisons),
            "functions": len(functions),
            "before": before,
            "after": after,
            "helper_request": FUNCTION_REQUEST,
            "helper": helper,
            "game_request": GAME_REQUEST,
            "before_game": before_game,
            "game": game,
        },
    )
    # При загрузке размер таблиц должен совпасть с длиной словаря. Сначала идут
    # старые токены, за ними новые.
    config = json.loads(Path("free_config.json").read_text(encoding="utf-8"))
    config["vocab_size"] = len(tokenizer)
    write_json("number_config.json", config)
    write_json("number_words.json", old + new)
    save_file(model.cpu().state_dict(), "number_model.safetensors")


if __name__ == "__main__":
    main()
