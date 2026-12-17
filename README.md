# Математика LLM: создаём ChatGPT своими руками с нуля

Учебный код к курсу [«Математика LLM - Создаём ChatGPT своими руками с нуля»](https://stepik.org/a/276236) на Stepik. Автор курса - Юрий Петров.

Здесь мы шаг за шагом собираем миниатюрную GPT-модель на PyTorch: от подготовки текста и токенизации до механизма внимания, трансформер-блока, обучения, генерации текста с управляемым сэмплированием и дообучения на парах «вопрос - ответ». В модуле 17 открываем готовые модели на Hugging Face и публикуем там свою. В модуле 18 учим SimpleLLM писать код на Python и проверяем игру, которую она сгенерировала.

## Интерактивные демо

К урокам курса есть интерактивные демо: живые схемы, в которых можно менять числа, двигать векторы и проигрывать расчёт по шагам в том же порядке, что и урок. В уроках они стоят сразу после теории, а на [сайте с демо](https://petrovyuri.github.io/llm_course_interactive/) собраны все вместе. Демо первых пяти модулей открыты всем, остальные работают в уроках курса.

Пример - [карта слов GPT-2](https://petrovyuri.github.io/llm_course_interactive/m07/word-map/) из модуля 7: 25 слов, векторы которых спроецированы на плоскость. До обучения векторы случайные, и слова рассыпаны как попало. После обучения близкие по смыслу слова стоят рядом: животные, еда, цвета, числа и чувства собираются в свои группы.

| До обучения | После обучения (GPT-2) |
|:---:|:---:|
| [![Карта слов до обучения: векторы случайные, слова рассыпаны](docs/img/word-map-random.png)](https://petrovyuri.github.io/llm_course_interactive/m07/word-map/) | [![Карта слов GPT-2 после обучения: слова одной группы стоят рядом](docs/img/word-map-trained.png)](https://petrovyuri.github.io/llm_course_interactive/m07/word-map/) |

## Как устроен репозиторий

Курс последовательный - каждый модуль продолжает предыдущий. Поэтому **каждая папка `module-NN-*` - это полный рабочий снимок проекта на конец соответствующего модуля**. Любой модуль можно открыть и запустить отдельно, а сравнив соседние папки, легко увидеть, какой код добавился на очередном шаге.

Сквозной пример через весь курс - предложение «The cat loved sour cream» («Кот любит сметану») и текст `cat_story.txt`.

| Модуль | Что добавляется | Ключевые файлы |
|--------|-----------------|----------------|
| [module-06-text-prep](module-06-text-prep/) | Скользящее окно, `Dataset`, `DataLoader` | `dataset.py`, `loader.py` |
| [module-07-embeddings](module-07-embeddings/) | Токенные и позиционные эмбеддинги | `embedding.py` |
| [module-08-attention-basic](module-08-attention-basic/) | Внимание без обучаемых весов | `attention_simple.py` |
| [module-09-attention-weights](module-09-attention-weights/) | Внимание с обучаемыми Q/K/V и каузальной маской | `attention.py` |
| [module-10-multi-head](module-10-multi-head/) | Multi-Head Attention | `attention_multihead.py` |
| [module-11-feed-forward](module-11-feed-forward/) | Feed-Forward сеть | `feed_forward.py` |
| [module-12-transformer-block](module-12-transformer-block/) | Трансформер-блок и модель `SimpleLLM` | `transformer_block.py`, `model.py` |
| [module-13-training](module-13-training/) | Цикл обучения (loss, backprop, оптимизатор) | `train.py` |
| [module-14-generation](module-14-generation/) | Авторегрессионная генерация текста | `generate.py` |
| [module-15-sampling](module-15-sampling/) | Температура, top-k, top-p | `sampling.py` |
| [module-16-finetuning](module-16-finetuning/) | Дообучение на парах «вопрос - ответ», чат с остановкой по EOS | `qa_data.py`, `qa_dataset.py`, `finetune.py`, `chat.py` |
| [module-17-hugging-face](module-17-hugging-face/) | Настоящие модели с Hugging Face, `generate()`, chat template, квантизация, публикация своей модели | `compare_gpt2.py`, `hf_generate.py`, `hf_chat.py`, `quant_manual.py`, `publish.py` |
| [module-18-python-code](module-18-python-code/) | От комментария к функции, задачи по справке Python и игра *Угадай число* | `code_lab.py`, `doc_lab.py`, `free_lab.py`, `local_loop_lab.py`, `short_title_lab.py` |

## Требования

- Python 3.11
- Зависимости из [requirements.txt](requirements.txt): `torch` 2.10, `transformers` 5.3, а для модуля 17 ещё `accelerate` и `optimum-quanto`
- В модуле 18 первый опыт можно провести на CPU. С урока 18.6 для обучения и генерации нужны видеокарта NVIDIA и сборка PyTorch с CUDA. Для самостоятельной загрузки задач MBPP используется `pyarrow`.

При первом запуске `transformers` скачает токенизатор `gpt2` из интернета. В модуле 17 скачаются и сами модели, около 0,8 ГБ: GPT-2 и SmolLM2-135M-Instruct.

## Установка

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Запуск

Каждый модуль запускается из своей папки (импорты внутри модуля плоские):

```bash
cd module-16-finetuning

# Демонстрационный прогон
python main.py

# Обучение модели (сохранит best_model.pth / final_model.pth)
python train.py

# Генерация текста (нужен обученный best_model.pth)
python generate.py

# Дообучение на парах «вопрос - ответ» (сохранит chat_model.pth)
python finetune.py

# Диалог с дообученной моделью (нужен chat_model.pth)
python chat.py

# Тесты
python -m pytest -q
```

Команды `finetune.py` и `chat.py` появляются в модуле 16, а работа с чужими моделями, квантизация и публикация - в модуле 17; в остальных модулях доступны те, что появились к их шагу курса.

> На Windows для корректного вывода символов вроде `×·Σ` задайте кодировку:
> `set PYTHONIOENCODING=utf-8` (cmd) или `$env:PYTHONIOENCODING="utf-8"` (PowerShell).

## Как запустить игру из модуля 18

Из корня репозитория можно сразу запустить проверенный ответ SimpleLLM. Веса и видеокарта для игры не нужны.

```bash
python module-18-python-code/short_titles/generated_number_game.py
```

В [README модуля 18](module-18-python-code/README.md) показано, как повторить обучение, задать свой вопрос и проверить сгенерированную игру в 23 партиях.

## Тесты

Начиная с модуля 9 к коду прилагаются тесты (`test_*.py`). Прогнать все тесты во всех модулях:

```bash
for dir in module-*/; do
  ls "$dir"test_*.py >/dev/null 2>&1 && (cd "$dir" && python -m pytest -q)
done
```

В модулях 17 и 18 тесты Hugging Face используют веса `chat_model.pth`. При первом запуске они скачивают GPT-2 и SmolLM2. Как получить веса, написано в [README модуля 17](module-17-hugging-face/README.md).
