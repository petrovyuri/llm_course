"""Третий этап модуля 18. Запуск: python free_lab.py"""

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from doc_lab import extend_context
from free_check import check
from free_tasks import BLIND, DEV, EXAM, FINAL, FRESH, training_pairs
from save_safetensors import load_model_from_safetensors

# В первых 48 позициях разместим задание. Последнюю позицию оставим для перевода
# строки, так что помещается до 47 слов.
PREFIX = 48
# Один общий токен заменит слова, которых не было в обучающих задачах.
UNKNOWN = "[task:?]"


def words(text):
    # casefold убирает различия в регистре. Регулярное выражение выделяет буквы и
    # цифры, пропуская пробелы, подчёркивания и знаки препинания.
    return re.findall(r"[^\W_]+", text.casefold())


def task_token(word):
    # Так слово из задания получит отдельное имя в словаре. Например, слово длиннее
    # превратится в [task:длиннее].
    return f"[task:{word}]"


def instruction_ids(tokenizer, text):
    tokens = [task_token(word) for word in words(text)]
    # Ищем ID в той части словаря, которую добавили сами. Если слово новое, берём ID
    # общего токена UNKNOWN.
    vocab = tokenizer.get_added_vocab()
    ids = [vocab.get(token, vocab[UNKNOWN]) for token in tokens]
    # Ровно 48 слов уже не поместятся. Нам ещё нужен перевод строки.
    if len(ids) >= PREFIX:
        raise ValueError(f"Сократите задание до {PREFIX - 1} слов.")
    # Дополняем короткие задания до одной длины. EOS внутри условия служит
    # заполнителем, а конец ответа будем искать только при генерации.
    return (
        ids
        + [tokenizer.eos_token_id] * (PREFIX - len(ids) - 1)
        # С этой позиции модель всегда предсказывает первый токен кода.
        + tokenizer.encode("\n")
    )


def expand_vocabulary(model, size):
    # Номер каждого старого токена должен остаться прежним. Запоминаем границу, за
    # которой появятся новые строки.
    old_size = model.vocab_size
    # По ID входная таблица находит вектор. На выходе нужен ещё один логит для
    # каждого нового токена. Поэтому расширяем сразу две матрицы.
    embedding = nn.Embedding(size, model.embed_dim)
    head = nn.Linear(model.embed_dim, size, bias=False)
    # Подготовим случайные начальные значения, не записывая эти операции для
    # обратного распространения ошибки.
    with torch.no_grad():
        nn.init.normal_(embedding.weight, std=0.02)
        nn.init.normal_(head.weight, std=0.02)
        # Возвращаем выученные строки на свои места. Новые строки при этом остаются
        # случайными до первого обновления весов.
        embedding.weight[:old_size].copy_(model.token_embedding.weight)
        head.weight[:old_size].copy_(model.lm_head.weight)
    # Подключаем новые слои к модели до создания оптимизатора, чтобы он получил
    # именно эти параметры.
    model.token_embedding, model.lm_head = embedding, head
    model.vocab_size = size


@torch.inference_mode()
def generate(model, tokenizer, task):
    model.eval()
    # На входе только задание. На каждом следующем шаге дописываем один токен к уже
    # полученной последовательности.
    ids = instruction_ids(tokenizer, task)
    while len(ids) <= model.max_seq_length:
        logits = model(torch.tensor([ids], device="cuda"))
        # Для единственной строки батча берём самую вероятную следующую часть кода.
        # EOS в ответ не включаем.
        token = logits[0, -1].argmax().item()
        if token == tokenizer.eos_token_id:
            break
        ids.append(token)
    # Отрезаем все 48 позиций условия вместе с заполнителями. Отступы в полученном
    # коде нужно сохранить.
    return tokenizer.decode(ids[PREFIX:], clean_up_tokenization_spaces=False)


def encode_pairs(tokenizer, window):
    rows = []
    for task, code in training_pairs():
        # Для задания используем наш словарь слов, а для программы обычное разбиение
        # GPT-2. В конце решения учим модель предсказывать EOS.
        prefix = instruction_ids(tokenizer, task)
        answer = tokenizer.encode(code) + [tokenizer.eos_token_id]
        # Вход заканчивается последним токеном кода. В целях на той же позиции стоит
        # EOS. На последней позиции условия ждём начало программы.
        x = prefix + answer[:-1]
        y = [-100] * (len(prefix) - 1) + answer
        # Слишком длинные программы отлавливаем до обучения, пока ещё видно, к какой
        # просьбе они относятся.
        if len(x) > window:
            raise ValueError(f"Нужно {len(x)} позиций для {task}")
        rows.append((torch.tensor(x), torch.tensor(y)))
    return rows


def train(model, tokenizer, steps):
    pairs = encode_pairs(tokenizer, model.max_seq_length)
    # Для выбора примеров заведём отдельный генератор. Случайные операции на GPU не
    # изменят порядок выборки из него.
    rng = torch.Generator().manual_seed(42)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    model.train()
    for step in range(1, steps + 1):
        # Выбираем восемь пар. zip разложит их на две группы, отдельно входы и
        # отдельно цели.
        indices = torch.randperm(len(pairs), generator=rng)[:8]
        xs, ys = zip(*(pairs[i] for i in indices))
        # Дополняем строки до длины самого длинного примера в этом батче. Для входа
        # используем EOS, для целей ставим -100.
        x = pad_sequence(xs, batch_first=True, padding_value=tokenizer.eos_token_id).to(
            "cuda"
        )
        y = pad_sequence(ys, batch_first=True, padding_value=-100).to("cuda")
        # Редкие незнакомые слова встречаются и при обучении. Код ответа сохраняем целиком.
        # Это срез x. Изменения через prefix попадут прямо во входной батч, а токены
        # кода за границей PREFIX останутся на месте.
        prefix = x[:, :PREFIX]
        # tokenizer.vocab_size даёт размер исходного словаря GPT-2. У добавленных
        # слов ID не меньше этого числа. Только их скрываем с вероятностью 8%.
        hide = (prefix >= tokenizer.vocab_size) & (
            torch.rand(prefix.shape, device="cuda") < 0.08
        )
        prefix.masked_fill_(hide, tokenizer.convert_tokens_to_ids(UNKNOWN))
        logits = model(x)
        # Все позиции с целью -100 пропускаем. Ошибка зависит от кода и завершающего
        # EOS, даже когда мы скрыли слово в вопросе.
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        # Обнуляем старые градиенты, вычисляем новые по текущему ответу и делаем один
        # шаг AdamW.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 500 == 0:
            print(f"Шаг {step}: {loss.item():.4f}", flush=True)


def evaluate(model, tokenizer, tasks):
    results = []
    for key, task in tasks.items():
        # В generate передаём только просьбу. По ключу check узнает, какого
        # результата мы ждали, даже если ответ модели оказался неверным.
        code = generate(model, tokenizer, task)
        status = check(code, key)
        results.append({"key": list(key), "task": task, "code": code, "status": status})
        print(key, status, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--ask", help="Сгенерировать код с уже обученными весами")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Нужен PyTorch с CUDA из урока 18.1")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    # При запуске с --ask обучение не повторяем. Восстанавливаем токены в прежнем
    # порядке, иначе слова получат чужие ID.
    if args.ask is not None:
        tokens = json.loads(Path("free_words.json").read_text(encoding="utf-8"))
        tokenizer.add_tokens(tokens)
        model = load_model_from_safetensors(
            "free_model.safetensors", "free_config.json"
        ).to("cuda")
        print(generate(model, tokenizer, args.ask))
        return
    if args.steps < 1:
        parser.error("Число шагов должно быть положительным")
    torch.manual_seed(42)
    # Начинаем с модели, которая писала программы по справке Python.
    model = load_model_from_safetensors("doc_model.safetensors", "doc_config.json")
    # Собираем слова только из обучающих просьб. Сортировка задаёт воспроизводимый
    # порядок добавления токенов.
    tokens = [UNKNOWN] + sorted(
        {task_token(w) for text, _ in training_pairs() for w in words(text)}
    )
    tokenizer.add_tokens(tokens)
    # len(tokenizer) уже учитывает добавленные слова. Для более длинного кода игр
    # увеличим и окно модели.
    expand_vocabulary(model, len(tokenizer))
    extend_context(model, 256)
    model.to("cuda")
    print(torch.cuda.get_device_name(), flush=True)
    # До обучения и после него проверяем один и тот же EXAM. Результаты остальных
    # наборов сохраняем по отдельности.
    print("До обучения")
    before = evaluate(model, tokenizer, EXAM)
    train(model, tokenizer, args.steps)
    print("Проверочные задачи")
    dev = evaluate(model, tokenizer, DEV)
    print("Отложенные задачи")
    exam = evaluate(model, tokenizer, EXAM)
    print("Дополнительные отложенные задачи")
    blind = evaluate(model, tokenizer, BLIND)
    print("Новый контроль")
    fresh = evaluate(model, tokenizer, FRESH)
    # В отчёте оставляем и ответы до обучения, и все четыре набора после. Так можно
    # разобрать каждую ошибку, а не только узнать общий счёт.
    result = {
        "gpu": torch.cuda.get_device_name(),
        "steps": args.steps,
        "seed": 42,
        "before": before,
        "dev": dev,
        "exam": exam,
        "blind": blind,
        "fresh": fresh,
    }
    Path("free_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Размер окна и размер словаря изменились. Для следующего запуска нужны новые
    # настройки, дополнения к словарю и сами веса.
    config = json.loads(Path("doc_config.json").read_text(encoding="utf-8"))
    config["max_seq_length"] = model.max_seq_length
    config["vocab_size"] = model.vocab_size
    Path("free_words.json").write_text(
        json.dumps(tokens, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    Path("free_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    save_file(model.cpu().state_dict(), "free_model.safetensors")
    # Находим игру по ключу, а не по её месту в списке. Создаём файл с ответом
    # модели, только если игра прошла проверку.
    game = next(row for row in exam if row["key"] == list(FINAL))
    if game["status"] == "верно":
        Path("space_game.py").write_text(game["code"] + "\n", encoding="utf-8")
        print("Игра прошла проверку: space_game.py")
    else:
        print("Финальная игра не прошла проверку; см. free_results.json")


if __name__ == "__main__":
    main()
