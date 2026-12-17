"""Проверка stdout и ходов игры. Запускаем только программы учебного подмножества."""

import ast
import operator
import random
import subprocess
import sys

from free_tasks import TOPICS, training_pairs


def structure(tree):
    # Сравниваем синтаксис. Значения литералов проверяются отдельно при запуске.
    # Проходим по всем узлам дерева, в том числе внутри функций, циклов и условий.
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            # Заменяем допустимые числа нулями, а строки пустыми строками. Тогда
            # циклы на три и пять попыток имеют одинаковую структуру.
            if type(node.value) is int and 0 <= node.value <= 12:
                node.value = 0
            elif isinstance(node.value, str) and len(node.value) <= 120:
                node.value = ""
            else:
                # Другие константы выходят за рамки упражнения. Такое дерево не
                # допускаем к запуску.
                return None
    return ast.dump(tree)


# Собираем разрешённые формы по уникальным решениям. Семь формулировок одной задачи
# не требуют семи одинаковых деревьев.
ALLOWED = {
    structure(ast.parse(code)) for code in {code for _, code in training_pairs()}
}
# Нужное сравнение выбираем по условию задачи. Эталон не зависит от того, какой знак
# подставила модель.
COMPARE = {"длиннее": operator.gt, "короче": operator.lt, "ровно": operator.eq}
# Включаем граничные длины, повторы, кириллицу и пустой ввод.
LINES = (
    "",
    "я мы кот киты лимон облака тишина",
    "  кот  кот   я ",
    "a bb ccc dddd eeeee ffffff ggggggg",
)
# Первым аргументом передадим начальное состояние генератора, вторым код после
# проверки структуры. Так воспроизведём выбор слова в отдельном процессе.
RUNNER = "import random, sys; random.seed(int(sys.argv[1])); exec(sys.argv[2])"


def games(key):
    topic, hint, rounds = key
    words = TOPICS[topic]
    tested = set()
    # Один и тот же seed даёт один и тот же первый выбор. Ищем по одному такому
    # значению для каждого слова в теме.
    for seed in range(100):
        word = random.Random(seed).choice(words)
        if word in tested:
            continue
        tested.add(word)
        # Подсказку строим сами, чтобы потом сравнить с первой строкой игры.
        clue = word[::-1] if hint == "наоборот" else word[0] + "..." + word[-1]
        label = "Прочти наоборот" if hint == "наоборот" else "Угадай по краям"
        opening = f"{label}: {clue}\n"
        # Ноль промахов даёт победу сразу. После rounds - 1 промахов ещё можно
        # победить, после rounds промахов партия проиграна.
        for misses in (0, rounds - 1, rounds):
            attempts = ["?"] * misses
            # В stdout попадёт приглашение ввести слово. Текст, который мы передали
            # на вход, туда сам по себе не попадёт.
            expected = opening + "> Мимо\n" * misses
            if misses < rounds:
                # Правильное слово пишем заглавными буквами и добавляем пробелы. Так
                # заодно проверим обработку ввода.
                attempts.append(" " + word.upper() + " ")
                expected += "> Победа!\n"
            else:
                expected += "Ответ: " + word + "\n"
            # Отдаём одну партию целиком. Каждую попытку завершаем переводом строки,
            # будто игрок нажал Enter.
            yield seed, "\n".join(attempts) + "\n", expected
        if tested == set(words):
            return
    raise ValueError("Не удалось проверить все секретные слова")


def cases(key):
    kind, rule, n = key
    if kind in TOPICS:
        # Для игры передаём все подготовленные партии. После них выходим, чтобы не
        # проверять игру на строках из задач про длину слов.
        yield from games(key)
        return
    for line in LINES:
        # Сначала отбираем нужные слова. В одном задании печатаем их количество, в
        # другом каждое слово с новой строки.
        selected = [w for w in line.split() if COMPARE[rule](len(w), n)]
        output = (
            f"{len(selected)}\n"
            if kind == "число"
            else "".join(w + "\n" for w in selected)
        )
        # Для работы со строками случайные числа не нужны. Ноль занимает место seed в
        # общем формате теста.
        yield 0, line + "\n", output


def check(code, key):
    # Сначала ловим ошибки синтаксиса. Даже одна пропущенная скобка может помешать
    # построить дерево.
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return "синтаксис"
    # Сохраняем программу до вызова structure. Этот вызов заменит в дереве числа и
    # строки, а запускать надо код с исходными значениями.
    source = ast.unparse(tree)
    if structure(tree) not in ALLOWED:
        return "форма"
    for seed, stdin, expected in cases(key):
        # На каждый тест запускаем отдельный Python с заданными входными данными.
        # Проверяем только программы из учебного подмножества.
        run = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-X",
                "utf8",
                "-c",
                RUNNER,
                str(seed),
                source,
            ],
            # Передаём все ответы через stdin, собираем вывод процесса и ограничиваем
            # время одного запуска пятью секундами.
            input=stdin,
            capture_output=True,
            encoding="utf-8",
            check=False,
            timeout=5,
        )
        # Сравниваем всю партию, включая подсказки и приглашения ввести слово. Лишняя
        # попытка тоже изменит вывод.
        if run.returncode or run.stdout != expected:
            return "вывод"
    return "верно"
