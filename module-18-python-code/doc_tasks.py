"""Задачи на ввод, обработку строки по справке и вывод результата."""

# Храним сами методы Python. По одному объекту можно получить имя метода, прочитать
# справку и вычислить правильный ответ.
METHODS = (str.upper, str.lower, str.strip, str.swapcase, str.title, str.capitalize)
# Правая граница range не входит в диапазон. Будем брать от одного до шести символов.
WIDTHS = range(1, 7)
# Эти описания оставим до проверки. Сравним, узнает ли модель знакомый метод, когда
# мы расскажем о нём другими словами.
NEW_DESCRIPTIONS = {
    str.upper: "Make every cased letter a capital letter.",
    str.lower: "Make every cased letter small.",
    str.strip: "Remove whitespace at both ends.",
    str.swapcase: "Flip the case of every letter.",
    str.title: "Start each word with a capital and lowercase the rest.",
    str.capitalize: "Capitalize the first character and lowercase the rest.",
}

# При каждой ширине у двух контрольных задач одинаковое условие после справки.
TEST_TASKS = (
    # В первой паре обе программы берут два символа. Без описания операции запросы
    # для upper и lower совпадут.
    (str.upper, 2),
    (str.lower, 2),
    (str.strip, 4),
    (str.swapcase, 4),
    (str.title, 6),
    (str.capitalize, 6),
)
# Перебираем 6 методов и 6 длин. После исключения 6 контрольных пар остаётся 30 задач
# для обучения.
TRAIN_TASKS = tuple(
    (method, n) for method in METHODS for n in WIDTHS if (method, n) not in TEST_TASKS
)


def prompt(method, n, mode="doc"):
    # Второй комментарий задаёт длину среза. В режиме none это весь запрос, который
    # получит модель.
    task = f"# first {n}\n"
    if mode == "none":
        return task
    # Для обычного задания читаем первую строку встроенной справки. Для reworded
    # подставляем наше описание, не меняя длину среза.
    doc = (
        NEW_DESCRIPTIONS[method]
        if mode == "reworded"
        else method.__doc__.splitlines()[0]
    )
    # В запросе нет имени метода из кода решения. Его модель должна выбрать по
    # описанию.
    return f"# {doc}\n{task}"


def program(method, n):
    # Для обучения подставляем имя метода в строку кода. Сначала программа
    # преобразует всю строку и только потом берёт первые n символов.
    return f"s = input()\nprint(s.{method.__name__}()[:{n}])"
