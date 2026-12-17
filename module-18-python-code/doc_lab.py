"""Продолжение модуля 18. Обучение программам по справке str на GPU."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer

from code_lab import generate
from doc_check import check
from doc_tasks import TEST_TASKS, TRAIN_TASKS, program, prompt
from save_safetensors import load_model_from_safetensors


def extend_context(model, size):
    # В старой таблице каждая строка задаёт вектор одной позиции. Количество строк и
    # есть прежняя длина окна.
    old = model.position_embedding
    if size < old.num_embeddings:
        raise ValueError("Новое окно короче старого")
    # Строк станет больше, а размер каждого вектора останется тем же. Остальные слои
    # менять не придётся.
    positions = nn.Embedding(size, old.embedding_dim)
    # Меняем начальные значения весов вручную. Эти операции не должны участвовать в
    # вычислении градиентов.
    with torch.no_grad():
        nn.init.normal_(positions.weight, std=0.02)
        # Сначала заполнили всю таблицу случайными числами. Теперь вернём выученные
        # векторы на прежние места. Случайными останутся только новые строки.
        positions.weight[: old.num_embeddings].copy_(old.weight)
    # Передаём модели и новую таблицу, и новый предел длины. Иначе при генерации она
    # всё ещё остановится у старой границы.
    model.position_embedding = positions
    model.max_seq_length = size


def training_data(tokenizer, window):
    rows, labels = [], []
    # Здесь только обучающие пары. Шесть отложенных задач прочитает evaluate.
    for method, n in TRAIN_TASKS:
        # Оба комментария относятся к условию. В ответ входят строки Python и
        # служебный токен конца программы.
        prefix = tokenizer.encode(prompt(method, n))
        answer = tokenizer.encode(program(method, n)) + [tokenizer.eos_token_id]
        # Убираем EOS из входа, но оставляем его в целях. Последний токен программы
        # должен предсказывать конец ответа.
        ids = prefix + answer[:-1]
        # На последней позиции условия ждём первый токен кода. Маской пропускаем
        # только те предсказания, которые ещё относятся к условию.
        targets = [-100] * (len(prefix) - 1) + answer
        if len(ids) > window:
            raise ValueError("Пример не помещается в окно")
        rows.append(torch.tensor(ids))
        labels.append(torch.tensor(targets))
    # Программы разной длины. Дополняем их до самой длинной строки в наборе.
    # batch_first ставит номер примера на первую ось.
    pad = nn.utils.rnn.pad_sequence
    return (
        pad(rows, batch_first=True, padding_value=tokenizer.eos_token_id),
        # В целях для добавленных позиций ставим -100. Настоящая цель EOS в конце
        # кода по-прежнему участвует в обучении.
        pad(labels, batch_first=True, padding_value=-100),
    )


def train(model, tokenizer, steps):
    inputs, targets = training_data(tokenizer, model.max_seq_length)
    device = next(model.parameters()).device
    # Все 30 примеров помещаются на видеокарте. Переносим их один раз, до цикла.
    inputs, targets = inputs.to(device), targets.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    model.train()
    for step in range(1, steps + 1):
        # Выбираем восемь разных строк прямо на GPU. По тем же индексам берём цели
        # при подсчёте ошибки.
        rows = torch.randperm(len(inputs), device=device)[:8]
        logits = model(inputs[rows])
        # Объединяем оси батча и времени. Для каждой позиции с целью, отличной от
        # -100, сравниваем прогноз с правильным токеном.
        loss = F.cross_entropy(
            logits.flatten(0, 1), targets[rows].flatten(), ignore_index=-100
        )
        # Обнуляем накопленные градиенты, считаем их для нового батча и обновляем
        # веса.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 200 == 0 or step == steps:
            print(f"Шаг {step}: loss = {loss.item():.4f}", flush=True)


def evaluate(model, tokenizer, mode="doc"):
    answers = []
    # Перебираем одни и те же шесть пар. Режим меняет только то, как будет выглядеть
    # вопрос.
    for method, n in TEST_TASKS:
        question = prompt(method, n, mode)
        code = generate(model, tokenizer, question)
        # Модель получает текст вопроса. Правильный метод и длину передаём проверке,
        # чтобы независимо вычислить ожидаемый вывод.
        status = check(code, method, n)
        # Запишем и сам код, и вердикт. По одному числу решённых задач нельзя понять,
        # какой метод перепутала модель.
        answers.append(
            {
                "method": method.__name__,
                "width": n,
                "prompt": question,
                "code": code,
                "status": status,
            }
        )
        print(f"{method.__name__} / {n}: {status}")
    print(
        "Решено:",
        sum(row["status"] == "верно" for row in answers),
        "/",
        len(answers),
        flush=True,
    )
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Из первого этапа берём веса, а размеры слоёв пока читаем из старой
    # конфигурации. Увеличим окно после загрузки.
    parser.add_argument(
        "--weights", type=Path, default=Path("python_model.safetensors")
    )
    parser.add_argument("--config", type=Path, default=Path("simple_llm_config.json"))
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Нужен хотя бы один шаг обучения")
    if not torch.cuda.is_available():
        parser.error("Для обучения нужна CUDA. Проверьте окружение по уроку 18.1.")
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = load_model_from_safetensors(str(args.weights), str(args.config))
    # Расширяем окно до первого замера. Теперь до и после обучения модели доступно
    # одинаковое число позиций.
    extend_context(model, 64)
    model.to("cuda")
    gpu = torch.cuda.get_device_name(0)
    print("Устройство:", gpu)
    # Сначала проверим, что модель умеет с весами предыдущего этапа. Затем обучим её
    # на примерах со справкой.
    print("До обучения, со справкой")
    before = evaluate(model, tokenizer)
    train(model, tokenizer, args.steps)
    print("После обучения, со справкой")
    after = evaluate(model, tokenizer)
    # Дальше веса не меняем. Один раз убираем описание совсем, ещё раз заменяем его
    # новой формулировкой.
    print("После обучения, без справки")
    blind = evaluate(model, tokenizer, mode="none")
    print("После обучения, с новыми формулировками")
    reworded = evaluate(model, tokenizer, mode="reworded")
    save_file(model.cpu().state_dict(), "doc_model.safetensors")
    # В новой таблице 64 строки. Если оставить в конфигурации 32, размеры при
    # следующей загрузке весов не совпадут.
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["max_seq_length"] = model.max_seq_length
    Path("doc_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    # В каждом разделе отчёта задачи идут в одном порядке. Сравните, например, первый
    # ответ во всех четырёх разделах.
    report = {
        "gpu": gpu,
        "steps": args.steps,
        "seed": 42,
        "before": before,
        "after": after,
        "without_doc": blind,
        "reworded": reworded,
    }
    Path("doc_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
