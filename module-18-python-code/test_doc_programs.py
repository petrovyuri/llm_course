import pytest

from doc_check import check
from doc_tasks import METHODS, TEST_TASKS, TRAIN_TASKS, WIDTHS, program, prompt


def test_unseen_combinations():
    all_pairs = {(method, n) for method in METHODS for n in WIDTHS}
    assert set(TRAIN_TASKS) == all_pairs - set(TEST_TASKS)
    assert len(TRAIN_TASKS) == 30 and len(TEST_TASKS) == 6
    for method, n in TEST_TASKS:
        assert (method, n) not in TRAIN_TASKS
        assert prompt(method, n, "none") == f"# first {n}\n"
        assert prompt(method, n, "reworded") != prompt(method, n)


@pytest.mark.parametrize(("method", "n"), TEST_TASKS)
def test_reference_programs(method, n):
    assert check(program(method, n), method, n) == "верно"


def test_checker_distinguishes_failure_modes():
    assert check("print(", str.lower, 2) == "синтаксис"
    assert check("print('ok')", str.lower, 2) == "форма"
    assert check(program(str.upper, 2), str.lower, 2) == "вывод"
    assert check(program(str.lower, 1), str.lower, 2) == "вывод"
