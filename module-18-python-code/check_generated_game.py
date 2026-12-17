"""Проверка консольного протокола урока. Перед запуском прочитайте файл модели."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

# Фиксируем только генератор случайных чисел. Ввод и вывод идут через процесс Python.
# Обычный запуск игры остаётся случайным. Только при проверке задаём seed до
# выполнения файла игры через runpy.
RUN = "import random,runpy,sys; random.seed(int(sys.argv[2])); runpy.run_path(sys.argv[1],run_name='__main__')"


def scenarios():
    # Как проверить победу с первой попытки? Заранее найдём seed, при котором первый
    # randint выдаёт нужное нам число.
    seeds = {}
    for seed in range(1000):
        target = random.Random(seed).randint(1, 20)
        # Если этот секрет уже встречался, setdefault оставит первый найденный seed.
        seeds.setdefault(target, seed)
    # До запуска партий убеждаемся, что для каждого из двадцати чисел нашёлся
    # подходящий seed.
    assert set(seeds) == set(range(1, 21))
    for target in sorted(seeds):
        # Одна партия состоит из названия, seed, списка ходов и ожидаемых строк.
        # Первым же ходом называем правильное число.
        yield (
            f"Победа с первого ввода, число {target}",
            seeds[target],
            [target],
            ["Верно!"],
        )
    # Теперь секрет равен 10. Попробуем число меньше секрета, число больше секрета и
    # только потом правильный ответ.
    yield "Оба направления", seeds[10], [1, 20, 10], ["больше", "меньше", "Верно!"]
    # Четыре промаха ещё не означают проигрыш. Совпадение на последнем ходу должно
    # завершить цикл без сообщения с ответом.
    yield (
        "Победа на пятой попытке",
        seeds[10],
        [9, 11, 1, 20, 10],
        ["больше", "меньше", "больше", "меньше", "Верно!"],
    )
    # В этой партии игрок так и не угадает число. После пятой подсказки программа
    # должна сама показать секрет.
    yield (
        "Пять промахов",
        seeds[10],
        [1, 20, 1, 20, 1],
        ["больше", "меньше", "больше", "меньше", "больше", "Ответ: 10"],
    )


def check(path):
    runs = []
    for title, seed, inputs, expected in scenarios():
        # Собираем ввод так, будто игрок после каждого числа нажал Enter. В каждой
        # партии даём программе только предусмотренные для неё ходы.
        stdin = "".join(f"{n}\n" for n in inputs)
        # Игра выполнится как обычная программа. До проверки прочитайте файл модели.
        # Отдельный процесс и тайм-аут не делают произвольный код безопасным.
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-X", "utf8", "-c", RUN, str(path), str(seed)],
            input=stdin,
            capture_output=True,
            encoding="utf-8",
            timeout=3,
        )
        # Убираем приглашения к вводу и сверяем остальные строки по порядку. Лишнее
        # сообщение после победы тоже считается ошибкой.
        lines = result.stdout.replace("Число: ", "").splitlines()
        ok = result.returncode == 0 and lines == expected
        # Сохраняем ход партии даже при ошибке. По inputs, stdout и stderr можно
        # воспроизвести расхождение.
        runs.append(
            dict(
                case=title,
                seed=seed,
                inputs=inputs,
                stdout=result.stdout,
                stderr=result.stderr,
                passed=ok,
            )
        )
        # На первом же сбое останавливаем проверку. Последняя запись покажет, что
        # пошло не так.
        if not ok:
            break
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # candidate указывает на ответ модели, а report на отчёт именно того запуска, в
    # котором был получен файл.
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--report", type=Path, default=Path("composition_results.json"))
    parser.add_argument(
        "--save", action="store_true", help="Сохранить прошедший проверку файл и отчёт"
    )
    args = parser.parse_args()
    # Читаем байты напрямую. При чтении в текстовом режиме могли бы измениться
    # переводы строк и вместе с ними контрольная сумма.
    data = args.candidate.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    probes = json.loads(args.report.read_text("utf-8"))["probes"]
    # Разные запросы иногда дают один и тот же код. Поэтому сохраняем имена всех
    # ответов, чья контрольная сумма совпала.
    matches = [name for name, probe in probes.items() if probe["sha256"] == digest]
    if not matches:
        parser.error("Байты файла отличаются от всех сохранённых ответов модели")
    # Совпадение SHA-256 говорит лишь о совпадении файла с записью в отчёте. Правила
    # игры проверяем отдельно.
    runs = check(args.candidate.resolve())
    if not all(r["passed"] for r in runs):
        # Показываем первую неудачную партию и выходим до сохранения файла с
        # расширением .py.
        raise SystemExit(json.dumps(runs[-1], ensure_ascii=False))
    print(f"{len(runs)} проверок пройдено. SHA-256 {digest}")
    if args.save:
        # После успешных проверок переносим те же байты без исправлений. В отдельном
        # JSON оставляем результаты всех партий.
        Path("generated_number_game.py").write_bytes(data)
        report = dict(
            candidate=args.candidate.name,
            report=args.report.name,
            probes=matches,
            sha256=digest,
            cases=runs,
        )
        Path("composition_checks.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
