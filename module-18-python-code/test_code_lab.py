import pytest

from check_code import check
from code_data import HOLDOUT, OPERATIONS, prompt, solution, training_batch


@pytest.mark.parametrize(
    ("code", "status"),
    [
        ("def f(x): return x + 2", "верно"),
        ("def f(x): return x * 2", "результат"),
        ("def f(x) return x + 2", "синтаксис"),
        ("def g(x): return x + 2", "форма"),
        ("def f(x): return 2 + x", "форма"),
        ("def f(x): return abs(x)", "форма"),
        ("def f(x): return x + 2\nprint(f(1))", "форма"),
    ],
)
def test_check(code, status):
    assert check(code, "add", 2) == status


def test_training_split_and_shift():
    # У посимвольного токенизатора границу условия видно без скачивания GPT-2.
    class CharacterTokenizer:
        eos_token_id = 0

        @staticmethod
        def encode(text):
            return list(map(ord, text))

    tokenizer = CharacterTokenizer()
    inputs, targets = training_batch(tokenizer, 40)
    training_tasks = []
    for row, labels in zip(inputs, targets):
        answer_start = labels.ne(-100).nonzero()[0].item() + 1
        prefix = "".join(map(chr, row[:answer_start].tolist()))
        training_tasks.append(prefix)
        _, action, number = prefix.split()
        assert labels[: answer_start - 1].eq(-100).all()
        answer = tokenizer.encode(solution(action, int(number)))
        assert row[answer_start : answer_start + len(answer)].tolist() == answer
        assert labels[labels != -100].tolist() == answer + [tokenizer.eos_token_id]
    assert sorted(training_tasks) == sorted(
        prompt(action, number)
        for action in OPERATIONS
        for number in range(1, 7)
        if (action, number) not in HOLDOUT
    )
