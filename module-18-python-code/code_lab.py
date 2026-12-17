"""Дообучение SimpleLLM на коротких функциях Python. Запуск из simple_llm/."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import AutoTokenizer

from check_code import check
from code_data import HOLDOUT, prompt, training_batch
from save_safetensors import load_model_from_safetensors


# При генерации веса не меняются. Отключаем запись градиентов, а вызовом eval
# выключаем dropout.
@torch.inference_mode()
def generate(model, tokenizer, task):
    model.eval()
    # Вход и веса должны находиться на одном устройстве. Узнаем его у первого
    # параметра модели.
    device = next(model.parameters()).device
    ids = tokenizer.encode(task)
    # В ids пока лежит только запрос. Запоминаем его длину, чтобы потом отделить
    # написанный код от комментария.
    start = len(ids)
    if start > model.max_seq_length:
        raise ValueError(f"Запрос занимает {start} токенов при окне {model.max_seq_length}.")
    # Даже по полностью заполненному окну можно предсказать ещё один токен. Подать
    # удлинившуюся строку на следующем шаге уже нельзя.
    while len(ids) <= model.max_seq_length:
        # Скобки вокруг ids добавляют размерность батча. Здесь у нас один пример.
        logits = model(torch.tensor([ids], device=device))
        # Берём пример 0, последнюю позицию и все логиты словаря. Индекс самого
        # большого логита станет ID следующего токена.
        next_id = logits[0, -1].argmax().item()
        # EOS завершает ответ. В сам текст программы этот служебный токен не
        # добавляем.
        if next_id == tokenizer.eos_token_id:
            break
        # На следующем шаге модель увидит и запрос, и весь код, который успела
        # написать.
        ids.append(next_id)
    # Декодируем только ответ. Для Python важны пробелы, поэтому отключаем
    # автоматическую правку пробелов у токенизатора.
    return tokenizer.decode(ids[start:], clean_up_tokenization_spaces=False)


def evaluate(model, tokenizer):
    passed = 0
    # До и после обучения задаём одни и те же три вопроса в одном порядке. Функции
    # solution среди входов нет.
    for action, number in sorted(HOLDOUT):
        code = generate(model, tokenizer, prompt(action, number))
        status = check(code, action, number)
        # При сложении с целым числом True даёт 1, а False даёт 0. Считаем только
        # полностью верные функции.
        passed += status == "верно"
        print(f"{action} {number} | {status}\n{code}\n")
    print(f"Решено: {passed}/{len(HOLDOUT)}")


def train(model, tokenizer, steps):
    device = next(model.parameters()).device
    # Один раз готовим все 15 пар. На каждом шаге будем брать из них небольшой батч.
    inputs, targets = training_batch(tokenizer, model.max_seq_length)
    # Передаём оптимизатору все параметры SimpleLLM. Скорость обучения задаёт lr.
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    # До этого generate включала eval. Возвращаем модель в режим обучения.
    model.train()
    for step in range(1, steps + 1):
        # Перемешиваем номера строк и берём первые четыре. Одни и те же индексы
        # выбирают и входы, и соответствующие им цели.
        rows = torch.randperm(len(inputs))[:4]
        x, y = inputs[rows], targets[rows]
        # Убираем общий правый хвост из паддинга в этом батче.
        # В каждом столбце ищем хотя бы одну цель, отличную от -100. Если последняя
        # такая цель стоит в столбце 12, нужен срез до 13, чтобы сам столбец 12 тоже
        # попал в батч.
        length = y.ne(-100).any(dim=0).nonzero()[-1].item() + 1
        x, y = x[:, :length].to(device), y[:, :length].to(device)
        logits = model(x)
        # Логиты имеют форму [батч, позиции, словарь]. Объединяем первые две оси.
        # Теперь каждой строке логитов соответствует одна цель из y.
        loss = F.cross_entropy(logits.flatten(0, 1), y.reshape(-1), ignore_index=-100)
        # Сначала сбрасываем старые градиенты. backward вычисляет новые по текущему
        # батчу, а step применяет их к весам.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # Это ошибка на четырёх обучающих примерах. Для проверки новых задач отдельно
        # вызовем evaluate.
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"Шаг {step}: loss = {loss.item():.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # В base-dir лежат исходные веса и описание архитектуры. По умолчанию ищем их в
    # папке, из которой запустили скрипт.
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps должно быть положительным")
    device = args.device
    # Автоматический выбор разрешает CPU. Если вы явно указали cuda, сразу сообщаем,
    # что запустить опыт на видеокарте не получилось.
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error(
            "CUDA недоступна. Проверьте сборку PyTorch и драйвер NVIDIA (урок 18.1, шаг 2)."
        )
    print("Устройство:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")
    # Фиксируем начальное состояние генератора PyTorch для выбора батчей. Число
    # потоков относится к вычислениям на CPU.
    torch.manual_seed(42)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    # Берём знакомую модель из модуля 17. Файл конфигурации нужен, чтобы собрать слои
    # нужных размеров перед загрузкой весов.
    model = load_model_from_safetensors(
        str(args.base_dir / "chat_model.safetensors"),
        str(args.base_dir / "simple_llm_config.json"),
    ).to(device)
    # Сначала записываем ответы без дообучения. После train изменятся веса, а способ
    # генерации и условия проверки останутся прежними.
    print("До обучения")
    evaluate(model, tokenizer)
    train(model, tokenizer, args.steps)
    print("После обучения")
    evaluate(model, tokenizer)
    # Новые веса сохраняем отдельно. Можно вернуться к исходной модели и повторить
    # опыт с другим числом шагов.
    save_file(model.cpu().state_dict(), "python_model.safetensors")


# При импорте generate в другом уроке обучение запускать не нужно.
if __name__ == "__main__":
    main()
