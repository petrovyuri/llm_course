"""Дообучение 4x4 на названиях других заданий и проверка короткой просьбы."""

import argparse
import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from composition_lab import train
from free_lab import expand_vocabulary, generate, task_token, words
from local_loop_lab import read
from number_lab import write_json
from paragraph_lab import ParagraphAttention, beam_answers
from save_safetensors import load_model_from_safetensors
from short_title_data import datasets

# Начинаем с весов для четырёх слоёв и четырёх голов. Результат запишем в другую
# папку, чтобы не потерять исходную модель.
BASE = Path("local_loops/l4_h4")
OUT = Path("short_titles")
# До и после обучения передаём ровно эти четыре слова. Ни диапазона чисел, ни
# количества попыток здесь нет.
REQUEST = "Напиши игру Угадай число"
SEED = 73
STEPS = 1600


def probe(net, tok, label):
    # Первый ответ получаем без перебора. На каждом шаге generate берёт токен с самым
    # большим логитом. Этот ответ проверим отдельно.
    candidates = [("greedy", None, generate(net, tok, REQUEST))]
    # Для сравнения сохраняем и результаты поиска. Даже если один из них окажется
    # лучше, он не заменит первый ответ greedy.
    candidates.extend(
        (f"beam_{rank}", score, code)
        for rank, (score, code) in enumerate(beam_answers(net, tok, REQUEST), 1)
    )
    probes = {}
    for name, score, code in candidates:
        # Строку записываем в UTF-8 без дополнительных символов. Приставки before и
        # after помогут отличить результаты двух замеров.
        raw = code.encode("utf-8")
        key = f"{label}_{name}"
        (OUT / (key + ".txt")).write_bytes(raw)
        # Сохраняем запрос, ответ и контрольную сумму. Для greedy общую оценку
        # вариантов не считали, поэтому score равен None.
        probes[key] = {
            "request": REQUEST,
            "code": code,
            "score": score,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Режимы взаимоисключающие. Можно повторить опыт с сохранёнными весами или
    # передать свой запрос. Без этих ключей запустится обучение.
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--ask", help="Передать свой запрос сохранённой модели")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Нужна CUDA")
    OUT.mkdir(exist_ok=True)
    # Токенизатор уже загружали в прошлых уроках. Здесь используем только его
    # локальную копию.
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    # Для первого запуска читаем файлы из BASE. После обучения параметры --ask и
    # --replay берут результат из OUT.
    checkpoint = OUT if args.replay or args.ask is not None else BASE
    original = read(checkpoint / "words.json")
    tok.add_tokens(original)
    model = load_model_from_safetensors(
        checkpoint / "model.safetensors", checkpoint / "config.json"
    )
    # Проверяем обе характеристики сразу. Если выбрали папку от другого опыта, лучше
    # выяснить это до первого замера.
    assert model.num_layers == model.num_heads == 4
    net = ParagraphAttention(model, tok).to("cuda")
    # Печатаем один ответ на ваш запрос и завершаем программу. Файлы контрольного
    # опыта при этом не перезаписываем.
    if args.ask is not None:
        sys.stdout.buffer.write(generate(net, tok, args.ask).encode("utf-8"))
        return
    if not args.replay:
        # Сначала задаём вопрос исходной модели. Только после этого добавим слова из
        # коротких просьб и изменим веса.
        write_json(OUT / "before.json", {"probes": probe(net, tok, "before")})
        training = datasets()
        # Все новые токены берём из обучающих данных. Строку REQUEST используем
        # только для проверки.
        added = sorted(
            {
                task_token(w)
                for group in training
                for prompt, _ in group
                for w in words(prompt)
            }
            - set(original)
        )
        torch.manual_seed(SEED)
        tok.add_tokens(added)
        # При расширении словаря сохраняем прежние строки таблиц. net ссылается на
        # тот же model, поэтому после переноса на GPU обучаем его новые и старые веса
        # вместе.
        expand_vocabulary(model.cpu(), len(tok))
        # Число шагов задали заранее. Градиенты считаем по правильным ответам из
        # обучающих пар. Тесты игры запустим отдельно, когда обучение уже закончится.
        train(net.to("cuda"), tok, training, steps=STEPS)
        save_file(model.cpu().state_dict(), OUT / "model.safetensors")
        # В конфигурации меняется размер словаря. Число слоёв, число голов и окно
        # остаются такими же, как у исходной модели.
        config = read(BASE / "config.json")
        config.update(vocab_size=len(tok))
        write_json(OUT / "config.json", config)
        write_json(OUT / "words.json", original + added)
        # После сохранения на CPU возвращаем модель на видеокарту для повторного
        # запроса.
        net.to("cuda")
    write_json(
        OUT / "generation.json",
        {
            "base": str(BASE / "model.safetensors"),
            # Здесь фиксируем, с какой версии исходных весов начали обучение. У
            # каждого сгенерированного ответа будет своя отдельная контрольная сумма.
            "base_sha256": hashlib.sha256(
                (BASE / "model.safetensors").read_bytes()
            ).hexdigest(),
            "gpu": torch.cuda.get_device_name(),
            "steps": STEPS,
            "seed": SEED,
            # Вызов probe с меткой after сохранит первый ответ в after_greedy.txt.
            # Его и передадим проверке игры без правок.
            "probes": probe(net, tok, "after"),
        },
    )


if __name__ == "__main__":
    main()
