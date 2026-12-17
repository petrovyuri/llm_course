"""Урок 18.14. Запуск из simple_llm с весами урока 18.11 и токенизатором GPT-2."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from composition_exam import COURSE_WORDING, DETAILED, SHORT
from composition_lab import train
from doc_lab import extend_context
from free_lab import expand_vocabulary, generate, task_token, words
from local_loop_data import groups
from number_lab import write_json
from paragraph_lab import ParagraphAttention, beam_answers
from save_safetensors import load_model_from_safetensors
from transformer_block import TransformerBlock

# Храним результаты отдельно от опыта с MBPP. Старые ответы понадобятся для
# сравнения.
OUT = Path("local_loops")
# Проверяем четыре просьбы на одних весах. В named и course текст правил совпадает,
# меняется только начало запроса.
REQUESTS = {
    "short": SHORT,
    "detailed": DETAILED,
    "named": "Напиши игру «Угадай число». " + " ".join(COURSE_WORDING),
    "course": "Программа. " + " ".join(COURSE_WORDING),
}


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def resize_blocks(model, layers, heads):
    # Существующие блоки оставляем на месте. Ширина вектора должна делиться поровну
    # между всеми головами.
    if layers < model.num_layers or model.embed_dim % heads:
        raise ValueError("Проверьте глубину модели и делимость ширины на число голов")
    # Проекции Q, K, V имеют прежний размер. Меняется разбиение их выхода.
    for block in model.blocks:
        # Меняем число голов и у блока, и у его слоя внимания. При ширине 64 на две
        # головы приходится по 32 координаты, на четыре по 16.
        block.num_heads = block.attention.num_heads = heads
        block.attention.head_dim = model.embed_dim // heads
    model.num_heads = heads
    # Если в модели уже есть два блока и мы хотим четыре, этот цикл создаст только
    # два новых.
    for _ in range(model.num_layers, layers):
        block = TransformerBlock(model.embed_dim, heads, model.ff_dim)
        # В момент добавления обе остаточные ветви возвращают нули.
        # Обнуляем выходные преобразования, а не все матрицы блока. В начале обучения
        # к основному пути пока ничего не прибавляется.
        torch.nn.init.zeros_(block.attention.W_output.weight)
        torch.nn.init.zeros_(block.ffn.linear_2.weight)
        torch.nn.init.zeros_(block.ffn.linear_2.bias)
        model.blocks.append(block)
    # После добавления блоков обновляем число слоёв в самой модели. При сохранении
    # оно должно совпасть с конфигурацией.
    model.num_layers = len(model.blocks)


def run_training(tok, layers=2, heads=2, out=OUT):
    # Получаем три группы заданий курса. Все варианты архитектуры начинают с одного и
    # того же словаря и весов из урока 18.11.
    datasets = groups()
    original = read("number_words.json")
    # Из текстов заданий выбираем только новые слова. Не используем контрольные
    # запросы REQUESTS при сборке словаря.
    new = sorted(
        {
            task_token(w)
            for group in datasets
            for prompt, _ in group
            for w in words(prompt)
        }
        - set(original)
    )
    # Порядок важен. Старые слова должны сохранить ID, для которых уже есть векторы в
    # number_model.
    tok.add_tokens(original + new)
    model = load_model_from_safetensors(
        "number_model.safetensors", "number_config.json"
    )
    # Фиксируем начальное состояние генератора перед созданием новых весов. Сначала
    # расширяем словарь и окно, затем меняем число слоёв и голов.
    torch.manual_seed(41)
    expand_vocabulary(model, len(tok))
    extend_context(model, 320)
    resize_blocks(model, layers, heads)
    print(torch.cuda.get_device_name(), [len(g) for g in datasets], flush=True)
    # Первый этап проходит с обычным вниманием. В каждом батче есть и прежние
    # задания, и новые упражнения на сравнения и циклы.
    train(model.to("cuda"), tok, datasets, steps=3200)
    torch.manual_seed(59)
    # Продолжаем обучение той же сети. Теперь после пустой строки внимание видит
    # условие и текущий абзац программы.
    net = ParagraphAttention(model, tok).to("cuda")
    train(net, tok, datasets, steps=2400)
    # При загрузке по этой конфигурации нужно воссоздать число слоёв, число голов,
    # размер окна и расширенный словарь.
    config = read("number_config.json")
    config.update(
        vocab_size=len(tok),
        max_seq_length=model.max_seq_length,
        num_layers=layers,
        num_heads=heads,
    )
    # Сохраняем веса model. Объект net использует те же параметры, а маску по абзацам
    # при загрузке построим заново.
    save_file(model.cpu().state_dict(), out / "model.safetensors")
    write_json(out / "config.json", config)
    write_json(out / "words.json", original + new)
    return net.to("cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    # Оба параметра меняются независимо. Можно проверить, что произойдёт при
    # увеличении числа голов без добавления слоёв.
    parser.add_argument("--layers", type=int, choices=(2, 4), default=2)
    parser.add_argument("--heads", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Для опыта нужна CUDA")
    # Вариант 2 на 2 сохраняем в local_loops. Для четырёх слоёв и двух голов,
    # например, создаём отдельную папку l4_h2.
    out = (
        OUT
        if (args.layers, args.heads) == (2, 2)
        else OUT / f"l{args.layers}_h{args.heads}"
    )
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    # С --replay пропускаем обучение и берём все три файла из папки выбранной
    # архитектуры.
    if args.replay:
        tok.add_tokens(read(out / "words.json"))
        model = load_model_from_safetensors(
            out / "model.safetensors", out / "config.json"
        )
        net = ParagraphAttention(model, tok).to("cuda")
    else:
        net = run_training(tok, args.layers, args.heads, out)
    probes = {}
    for name, prompt in REQUESTS.items():
        # По короткой просьбе берём один ответ без поиска вариантов. Для остальных
        # запросов получим до восьми законченных программ.
        answers = (
            [(None, generate(net, tok, prompt))]
            if name == "short"
            else beam_answers(net, tok, prompt)
        )
        for i, (score, code) in enumerate(answers, 1):
            # Имя сохранит вид запроса и место по оценке модели. Например, named_1
            # означает первый вариант для просьбы с названием и правилами.
            key = f"{name}_{i}"
            raw = code.encode("utf-8")
            # Сохраняем исходные байты, а для отчёта считаем по ним SHA-256. При
            # проверке этот файл нельзя переписывать вручную.
            (out / (key + ".txt")).write_bytes(raw)
            probes[key] = {
                "request": prompt,
                "score": score,
                "code": code,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
    # Записываем параметры запуска вместе с ответами. Так можно проверить, сколько
    # слоёв и голов было у модели, выдавшей конкретную игру.
    write_json(
        out / "generation.json",
        {
            "base": "number_model.safetensors",
            "gpu": torch.cuda.get_device_name(),
            "steps": [3200, 2400],
            "seeds": [41, 59],
            "mbpp": 0,
            "num_layers": net.model.num_layers,
            "num_heads": net.model.num_heads,
            "parameters": net.model.get_num_parameters(),
            "probes": probes,
        },
    )


if __name__ == "__main__":
    main()
