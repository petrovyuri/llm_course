"""Скачиваем учебную часть MBPP и готовим mbpp_subset.json для урока 18.12."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

# Адрес набора на Hugging Face и версия, с которой мы работали.
# Если авторы обновят данные, мы всё равно получим те же задачи.
DATASET = "google-research-datasets/mbpp"
REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"

# В этой версии все задачи раздела train лежат в одном файле.
# В папке full хранится полный вариант набора.
FILENAME = "full/train-00000-of-00001.parquet"

# Эти номера мы выбрали сами, когда смотрели условия задач.
# Это значения поля task_id. Номера строк таблицы здесь не подойдут.
TASK_IDS = (602, 604, 610, 624, 625, 629, 632, 637, 641, 649, 650, 654)

# Сохраним выборку рядом со скриптом, чтобы её нашёл composition_data.py.
OUTPUT = Path(__file__).with_name("mbpp_subset.json")


def load_tasks():
    # В модуле 17 мы скачивали файлы модели. Теперь указываем
    # repo_type="dataset", чтобы искать файл в репозитории с данными.
    # Функция вернёт путь к скачанному файлу на вашем компьютере.
    path = hf_hub_download(
        repo_id=DATASET,
        repo_type="dataset",
        filename=FILENAME,
        revision=REVISION,
        token=False,  # Для этого открытого набора вход в аккаунт не нужен.
    )

    # Parquet хранит таблицу. Прочитаем только четыре нужных столбца.
    # В text лежит условие, в code решение, в test_list список проверок.
    # Код и тесты читаем как текст. Здесь мы их не запускаем.
    columns = ["task_id", "text", "code", "test_list"]
    table = pq.read_table(path, columns=columns)

    # Превращаем строки таблицы в обычные словари Python.
    # У первой строки индекс 0, хотя её task_id равен 601.
    return table.to_pylist()


def select_tasks(rows):
    # Соберём словарь, чтобы находить задачи по их номерам.
    # Например, by_id[604] вернёт задачу про перестановку слов.
    by_id = {row["task_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("В таблице повторяются номера задач")

    # Лучше сразу заметить пропущенный номер, чем молча получить
    # меньше задач и потом искать причину при обучении.
    if len(set(TASK_IDS)) != len(TASK_IDS):
        raise ValueError("Один и тот же номер указан в TASK_IDS дважды")
    missing = [n for n in TASK_IDS if n not in by_id]
    if missing:
        raise ValueError(f"В разделе train нет задач с номерами {missing}")

    # Возьмём задачи в том порядке, в котором записали их в TASK_IDS.
    # Задачу 650 оставляем. Её решение проверим на следующем шаге.
    return [by_id[n] for n in TASK_IDS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Показать условия задач")
    args = parser.parse_args()
    rows = load_tasks()
    print("Задач в full/train:", len(rows))

    # Первый запуск с --list нужен, чтобы просмотреть условия.
    # В этом режиме файл с выборкой не создаём и не меняем.
    if args.list:
        for row in rows:
            print(row["task_id"], row["text"])
        return

    selected = select_tasks(rows)

    # Вместе с задачами сохраняем источник, версию и лицензию.
    # По этим данным можно повторить выборку на другом компьютере.
    subset = {
        "dataset": DATASET,
        "revision": REVISION,
        "source": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "config": "full",
        "split": "train",
        "selection": f"{len(selected)} selected records, original text, code and tests",
        "rows": selected,
    }

    # Если уже делали свою выборку, не будем перезаписывать её без проверки.
    if OUTPUT.exists():
        saved = json.loads(OUTPUT.read_text(encoding="utf-8-sig"))
        if saved != subset:
            raise SystemExit("В mbpp_subset.json другие данные. Файл не изменён.")
    else:
        # indent=2 добавит отступы. С ними JSON проще читать в редакторе.
        text = json.dumps(subset, ensure_ascii=False, indent=2)
        OUTPUT.write_text(text + "\n", encoding="utf-8")

    print("Задач в файле:", len(selected))
    print("Номера:", *[row["task_id"] for row in selected])
    print("Файл:", OUTPUT.name)


if __name__ == "__main__":
    main()
