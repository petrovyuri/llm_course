"""Непрерывная генерация программы с локальным вниманием между пустыми строками."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from composition_data import mbpp_examples, task_groups
from composition_exam import SHORT, DETAILED, COURSE_WORDING
from composition_lab import train
from free_lab import PREFIX, generate, instruction_ids
from number_lab import write_json
from save_safetensors import load_model_from_safetensors


# Используем слои и веса нашей SimpleLLM. Здесь изменим только способ нумерации
# позиций и доступ токенов друг к другу.
class ParagraphAttention(torch.nn.Module):
    def __init__(self, model, tokenizer):
        super().__init__()
        self.model = model
        self.max_seq_length = model.max_seq_length
        # Два перевода строки могут быть одним токеном или двумя соседними токенами.
        # Запоминаем ID для обоих случаев.
        (self.nl,) = tokenizer.encode("\n")
        (self.blank,) = tokenizer.encode("\n\n")

    def forward(self, ids, last_only=False):
        # pos содержит номера позиций от нуля до конца входа. У всех строк батча эта
        # шкала одна, а границы абзацев могут отличаться.
        pos = torch.arange(ids.shape[1], device=ids.device)
        prev_nl = torch.zeros_like(ids, dtype=torch.bool)
        # Сдвигаем проверку на одну позицию вправо. Теперь в каждой ячейке видно, был
        # ли предыдущий токен переводом строки.
        prev_nl[:, 1:] = ids[:, :-1] == self.nl
        # В первых PREFIX позициях лежит условие. Ищем пустые строки только в коде,
        # чтобы перевод строки в задании не начал новый абзац.
        boundary = (pos >= PREFIX) & (
            (ids == self.blank) | ((ids == self.nl) & prev_nl)
        )
        # Накопленная сумма увеличивается на единицу на каждой границе. Например, из
        # 0, 0, 1, 0, 1 получим номера абзацев 0, 0, 1, 1, 2.
        paragraph = boundary.long().cumsum(dim=1)
        # cummax запоминает индекс последней встретившейся границы. Вычитая его из
        # pos, получаем смещение внутри абзаца.
        last = torch.where(boundary, pos, 0).cummax(dim=1).values
        # В каждом абзаце своя начальная позиция независимо от длины предыдущих.
        # Для первого абзаца оставляем прежние номера. Начала следующих разнесём на
        # 64 позиции независимо от длины уже написанных функций.
        rel = torch.where(paragraph == 0, pos, PREFIX - 1 + paragraph * 64 + pos - last)
        # При длинном абзаце индекс может выйти за пределы таблицы. В таком случае
        # используем её последнюю строку.
        rel = rel.clamp(max=self.max_seq_length - 1)
        # Строка матрицы задаёт позицию запроса, столбец позицию ключа. Сначала
        # запрещаем смотреть вперёд. Из уже видимых токенов оставляем условие и свой
        # абзац.
        visible = (pos[None, :] <= pos[:, None]) & (
            (pos < PREFIX) | (paragraph[:, :, None] == paragraph[:, None, :])
        )
        # Ноль не меняет оценку внимания. После прибавления минус бесконечности
        # softmax даст закрытым позициям нулевой вес.
        mask = torch.zeros_like(visible, dtype=self.model.token_embedding.weight.dtype)
        mask.masked_fill_(~visible, float("-inf"))
        x = self.model.dropout(
            # Для выбора вектора токена используем ids. Для выбора вектора позиции
            # берём пересчитанные номера rel.
            self.model.token_embedding(ids) + self.model.position_embedding(rel)
        )
        for block in self.model.blocks:
            # Добавляем ось для голов. Одна и та же маска строки батча применяется ко
            # всем головам внимания в каждом слое.
            x = block(x, mask=mask[:, None])
        # При обучении нужны логиты всех позиций. При поиске следующего токена хватит
        # последней, поэтому экономим память перед lm_head.
        if last_only:
            x = x[:, -1:]
        return self.model.lm_head(self.model.final_norm(x))


@torch.inference_mode()
def beam_answers(model, tokenizer, request, width=8):
    """Сохраняем несколько полных продолжений запроса по вероятности токенов."""
    model.eval()
    # Пока есть только один вариант, сам запрос. Его начальная оценка равна нулю,
    # ведь ни один токен кода ещё не выбран.
    ids = torch.tensor([instruction_ids(tokenizer, request)], device="cuda")
    scores = torch.zeros(1, device="cuda")
    # Завершённые ответы храним отдельно. Их больше не будем подавать модели для
    # продолжения.
    done = []
    for _ in range(PREFIX, model.max_seq_length + 1):
        # На каждом шаге отбираем продолжения по сумме логарифмов вероятностей.
        # Для каждой незаконченной строки получаем логарифмы вероятностей всех
        # возможных следующих токенов.
        logp = model(ids, last_only=True)[:, -1].log_softmax(dim=-1)
        # К оценке каждого варианта прибавляем оценку очередного токена. Получается
        # таблица с одной строкой на вариант и одним столбцом на токен.
        scores_all = scores[:, None] + logp
        # Выбираем лучшие продолжения из всей таблицы сразу. У одной строки может
        # оказаться несколько удачных продолжений, у другой ни одного.
        scores, flat = scores_all.flatten().topk(width)
        # После flatten деление на размер словаря возвращает номер исходной строки, а
        # остаток от деления даёт ID выбранного токена.
        parent = flat // logp.shape[1]
        token = flat % logp.shape[1]
        # Собираем новые строки из выбранных родителей. К каждой дописываем только
        # один токен.
        ids = torch.cat((ids[parent], token[:, None]), dim=1)
        ended = token == tokenizer.eos_token_id
        # Для готовых программ убираем запрос слева и завершающий EOS справа. Отступы
        # в самом ответе сохраняем.
        for row, score in zip(ids[ended, PREFIX:-1], scores[ended]):
            code = tokenizer.decode(row.tolist(), clean_up_tokenization_spaces=False)
            # В сумму вошёл и EOS. При делении учитываем его через +1, чтобы сравнить
            # средние оценки ответов разной длины.
            done.append((score.item() / (len(row) + 1), code))
        if ended.all():
            break
        # Отбрасываем завершённые строки вместе с их оценками. Следующий вызов модели
        # продолжит только оставшиеся варианты.
        ids, scores = ids[~ended], scores[~ended]
    # Сортируем готовые ответы по средней оценке. Высокая оценка ещё не говорит, что
    # игра работает. Для этого нужны партии из тестов.
    return sorted(done, reverse=True)[:width]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--beam",
        action="store_true",
        help="Сохранить до восьми вариантов одного ответа",
    )
    parser.add_argument("--ask", help="Свой запрос к сохранённой модели")
    args = parser.parse_args()
    torch.manual_seed(59)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.add_tokens(json.loads(Path("composition_words.json").read_text("utf-8")))
    # При повторном запуске, своём вопросе или поиске нескольких ответов сразу
    # загружаем результат дообучения с новой маской.
    replay = args.replay or args.ask or args.beam
    checkpoint = (
        "paragraph_model.safetensors" if replay else "composition_model.safetensors"
    )
    net = load_model_from_safetensors(checkpoint, "composition_config.json")
    # Оборачиваем загруженную сеть. Веса остаются в net, а вызов model теперь
    # проходит через ParagraphAttention.
    model = ParagraphAttention(net, tokenizer).to("cuda")
    if not replay:
        full, parts = task_groups()
        # Берём те же три группы примеров. Ещё 2400 шагов дадут модели возможность
        # обучиться с новой маской.
        train(model, tokenizer, (full, parts, mbpp_examples()), steps=2400)
        # Сохраняем веса самой SimpleLLM. При следующей загрузке маску снова построит
        # ParagraphAttention.
        save_file(net.cpu().state_dict(), "paragraph_model.safetensors")
        model.to("cuda")
    # Для своей просьбы печатаем один ответ и выходим, не запуская остальные опыты.
    if args.ask:
        print(generate(model, tokenizer, args.ask))
        return
    if args.beam:
        # Все варианты получаем по одному и тому же запросу. Меняться будут выбранные
        # продолжения кода.
        request = "Программа. " + " ".join(COURSE_WORDING)
        results = {}
        for rank, (score, code) in enumerate(
            beam_answers(model, tokenizer, request), 1
        ):
            # Номер в имени файла показывает место по оценке модели. Проверку
            # поведения программы мы ещё не проводили.
            name = f"beam_{rank}"
            raw = code.encode("utf-8")
            # Сохраняем байты ответа и контрольную сумму именно этих байтов. Так
            # потом можно проверить, что программа не менялась.
            Path(name + ".txt").write_bytes(raw)
            results[name] = dict(
                request=request,
                score=score,
                code=code,
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        write_json("beam_results.json", {"width": 8, "probes": results})
        return
    # В обычном режиме получаем по одному ответу на каждую из трёх просьб, каждый раз
    # выбирая самый вероятный следующий токен.
    requests = {
        "short": SHORT,
        "detailed": DETAILED,
        "course": "Программа. " + " ".join(COURSE_WORDING),
    }
    results = {}
    for name, text in requests.items():
        code = generate(model, tokenizer, text)
        raw = code.encode("utf-8")
        Path("paragraph_" + name + ".txt").write_bytes(raw)
        results[name] = dict(
            request=text, code=code, sha256=hashlib.sha256(raw).hexdigest()
        )
    write_json(
        "paragraph_results.json",
        {"gpu": torch.cuda.get_device_name(), "steps": 2400, "probes": results},
    )


if __name__ == "__main__":
    main()
