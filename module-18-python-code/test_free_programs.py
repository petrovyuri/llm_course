import pytest

from free_check import cases, check
from free_tasks import BLIND, DEV, EXAM, FINAL, FRESH, reference, training_pairs


def test_split_by_behavior_and_prompt():
    pairs = list(training_pairs())
    prompts, answers = map(set, zip(*pairs))
    assert len(prompts) == len(pairs)
    seen = set()
    for group in (DEV, EXAM, BLIND, FRESH):
        assert seen.isdisjoint(group)
        seen.update(group)
        for key, text in group.items():
            assert text not in prompts
            assert reference(key) not in answers


@pytest.mark.parametrize(
    "key", [FINAL, ("число", "ровно", 5), ("список", "длиннее", 4)]
)
def test_new_reference_programs(key):
    assert check(reference(key), key) == "верно"


def test_game_requires_all_three_turns_and_the_correct_hint():
    assert len(list(cases(FINAL))) == 9
    assert check(reference(("космос", "наоборот", 2)), FINAL) == "вывод"
    assert check(reference(("космос", "края", 3)), FINAL) == "вывод"


def test_out_of_scope_program_is_not_run():
    assert check("raise AssertionError('unexpected execution')", FINAL) == "форма"
