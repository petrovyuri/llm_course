"""Проверка арифметических функций из практикума без запуска чужого кода."""

import ast
import operator

# По узлу дерева узнаём, какую операцию выбрала модель. Например, ast.Add
# соответствует обычному сложению двух чисел.
EVALUATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
# По команде из условия независимо выбираем правильное действие. Сравнивать будем
# результаты этих двух операций.
EXPECTED = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul}
# Ноль сразу обнаружит подмену x + 2 на x * 2. А на одном лишь x = 2 обе формулы
# случайно дадут 4.
CASES = (-3, 0, 5)


def check(source, action, number):
    # Сначала разбираем текст как Python. Здесь только строится дерево, ни одна
    # инструкция из ответа модели не выполняется.
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return "синтаксис"

    # Поддерживаем def f(x) с одним return и выражением x <оператор> <цифра>.
    # Квадратные скобки в образце означают, что в файле должна быть ровно одна
    # функция. Сохраним её параметры в args, а выражение после return в expr.
    match tree.body:
        case [
            ast.FunctionDef(
                name="f",
                args=args,
                body=[ast.Return(value=expr)],
                decorator_list=[],
                returns=None,
            )
        ]:
            # Отсекаем дополнительные способы передачи аргументов. В этом упражнении
            # ждём ровно один обычный параметр без значения по умолчанию.
            if (
                args.posonlyargs
                or args.kwonlyargs
                or args.vararg
                or args.kwarg
                or args.defaults
            ):
                return "форма"
            # Даже если выражение верное, функция g или параметр y не соответствуют
            # нашему формату. Такую ошибку отличаем от ошибки в вычислении.
            match args.args:
                case [ast.arg(arg="x", annotation=None)]:
                    pass
                case _:
                    return "форма"
        case _:
            return "форма"

    # В x + 2 узел слева хранит имя x, узел справа число 2, а в op лежит знак.
    # Выражение 2 + x в этот образец уже не попадёт.
    match expr:
        case ast.BinOp(left=ast.Name(id="x"), op=op, right=ast.Constant(value=n)):
            # Проверяем точный тип числа. В Python True тоже ведёт себя как единица,
            # а в условии допускаются только целые числа от 1 до 6.
            if type(n) is int and 1 <= n <= 6 and type(op) in EVALUATORS:
                actual = EVALUATORS[type(op)]
                # Для каждого x считаем ответ по дереву и по условию. Если расходится
                # хотя бы одно значение, all вернёт False.
                if all(actual(x, n) == EXPECTED[action](x, number) for x in CASES):
                    return "верно"
                return "результат"
    # Здесь оказались выражения, которые Python разобрал, но для которых у нас нет
    # правила проверки.
    return "форма"
