"""Пары «условие - функция» и цели для предсказания следующего токена."""

import torch

# Название команды попадёт в вопрос, а соответствующий знак в тело функции. Для add
# нужно напечатать плюс, даже если в самом задании плюса нет.
OPERATIONS = {"add": "+", "subtract": "-", "multiply": "*"}
# По одному сочетанию на каждую операцию оставляем для проверки. При обучении эти три
# ответа модель не увидит.
HOLDOUT = {("add", 2), ("subtract", 4), ("multiply", 6)}


def prompt(action, number):
    # Перевод строки завершает комментарий Python. С новой строки модель должна
    # начать определение функции.
    return f"# {action} {number}\n"


def solution(action, number):
    # Внутри строки четыре пробела перед return. Токенизатор закодирует их вместе с
    # остальным текстом, так что отступ тоже надо предсказать.
    return f"def f(x):\n    return x {OPERATIONS[action]} {number}"


def training_batch(tokenizer, context_size):
    # В inputs кладём то, что модель увидит на входе. В targets записываем, какой
    # токен она должна предсказать на каждой позиции.
    inputs, targets = [], []
    for action in OPERATIONS:
        for number in range(1, 7):
            # Например, пропускаем add 2. Задачи subtract 2 и multiply 2 остаются.
            if (action, number) in HOLDOUT:
                continue
            # Условие и решение кодируем отдельно. Длина prefix нужна нам для маски,
            # а при генерации именно эти токены получит модель.
            prefix = tokenizer.encode(prompt(action, number))
            answer = tokenizer.encode(solution(action, number))
            # Добавляем EOS один раз, сразу после последнего числа. Это правильный
            # ответ на вопрос, что идёт за последним токеном кода.
            tokens = prefix + answer + [tokenizer.eos_token_id]
            # Для каждого входного токена цель сдвинута на один вправо. После EOS
            # предсказывать уже нечего, поэтому во вход он пока не попал.
            x = tokens[:-1]
            # Пусть в prefix четыре токена. Тогда скрываем три цели. На позиции с
            # индексом 3 модель уже предсказывает def по переводу строки.
            y = [-100] * (len(prefix) - 1) + tokens[len(prefix) :]
            # При обрезке можно потерять конец функции или цель EOS. Лучше узнать о
            # слишком длинной паре сразу.
            if len(x) > context_size:
                raise ValueError("Пример длиннее окна модели")
            # Дополняем все строки до одной длины. Справа во входе будут EOS, а в
            # целях -100. Эти добавленные EOS не участвуют в расчёте ошибки.
            padding = context_size - len(x)
            inputs.append(x + [tokenizer.eos_token_id] * padding)
            targets.append(y + [-100] * padding)
    # В нашем наборе оба тензора имеют форму [15, 32]. Строка с одним и тем же
    # номером в них относится к одной задаче.
    return torch.tensor(inputs), torch.tensor(targets)
