import ast
import json
from pathlib import Path

from number_hint import hint
from number_pairs import (
    CONTROL,
    GAME_REQUEST,
    HELD_OUT,
    LIMIT,
    comparison_examples,
    direction,
    function_examples,
    question,
)
from play_numbers import play


def test_training_has_only_comparisons():
    pairs = list(comparison_examples())
    assert len(pairs) == 3 * (LIMIT**2 - len(CONTROL))
    assert len(CONTROL) == 16
    for value, target in CONTROL:
        assert tuple(sorted((value, target))) in HELD_OUT
        assert (target, value) in CONTROL
        assert question(value, target) not in {text for text, _ in pairs}
    assert {answer for _, answer in pairs} == {"больше", "меньше", "равно"}
    for text, answer in pairs + list(function_examples()):
        assert "игр" not in text.casefold() and "угадай" not in text.casefold()
        assert text != GAME_REQUEST
    for _, code in function_examples():
        assert not any(
            isinstance(n, (ast.Call, ast.For, ast.While, ast.Import, ast.ImportFrom))
            for n in ast.walk(ast.parse(code))
        )


def test_actual_model_function_on_full_range():
    here = Path(__file__).parent
    result = json.loads((here / "number_results.json").read_text("utf-8"))
    assert (here / "number_hint.py").read_text("utf-8").rstrip("\n") == result["helper"]
    for value in range(1, LIMIT + 1):
        for target in range(1, LIMIT + 1):
            assert hint(value, target) == direction(value, target)


def test_play_follows_both_hints(monkeypatch, capsys):
    moves = iter(("abc", "0", "7", "19", "14"))
    monkeypatch.setattr("builtins.input", lambda _: next(moves))
    play(14)
    assert capsys.readouterr().out.splitlines()[1:] == [
        "Введи целое число.",
        "Выбери число от 1 до 20.",
        "больше",
        "меньше",
        "Угадано! Это 14.",
    ]


def test_loss(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "1")
    play(20)
    lines = capsys.readouterr().out.splitlines()
    assert lines.count("больше") == 5
    assert lines[-1] == "Попытки закончились. Было загадано 20."
