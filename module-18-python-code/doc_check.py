"""Запускаем проверенные по структуре программы и сравниваем stdout."""

import ast
import subprocess
import sys

from doc_tasks import METHODS, WIDTHS, program

# Пробелы по краям помогают отличить strip от других методов. На букве ß видно, когда
# взяли срез, до изменения регистра или после.
INPUTS = ("", "  aBc de  ", "aB cD eF", "ßTRAẞE", "прИвеТ мИр", "0123456789")

# Допуск к запуску определяется грамматикой упражнения, без выбора верного ответа.
# Один раз строим 36 деревьев для всех пар метода и длины. ast.dump позволяет
# сопоставить их без учёта пробелов вокруг знака равенства.
ALLOWED = {
    ast.dump(ast.parse(program(method, n))) for method in METHODS for n in WIDTHS
}


def check(code, method, n):
    # Если Python не смог прочитать ответ, запускать его дальше нельзя.
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return "синтаксис"
    # Разрешаем только форму из этого упражнения. Например, программа с upper вместо
    # lower пройдёт этот этап и попадёт на проверку вывода.
    if ast.dump(tree) not in ALLOWED:
        return "форма"
    # Для каждой строки запускаем новый процесс. Данные от предыдущего запуска в
    # следующую проверку не перейдут.
    for sample in INPUTS:
        run = subprocess.run(
            [sys.executable, "-I", "-S", "-X", "utf8", "-c", code],
            # Перевод строки в конце имитирует нажатие Enter. Вывод и ошибки процесса
            # попадут в run, откуда их можно прочитать после завершения.
            input=sample + "\n",
            capture_output=True,
            check=False,
            encoding="utf-8",
            timeout=5,
        )
        # Считаем правильный ответ по условию задачи. В конце ждём перевод строки,
        # который обычный print добавляет сам.
        expected = method(sample)[:n] + "\n"
        # Даже при верном тексте программа с ненулевым кодом завершения проверку не
        # проходит. Лишние пробелы и строки тоже заметим.
        if run.returncode or run.stdout != expected:
            return "вывод"
    # Сюда дойдём, только если все шесть запусков прошли проверку.
    return "верно"
