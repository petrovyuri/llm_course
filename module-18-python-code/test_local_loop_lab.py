import ast
import hashlib
import json
from pathlib import Path

import pytest

from check_generated_game import check
from local_loop_data import groups, loop_functions

OUT = Path(__file__).with_name("local_loops")


def test_new_logs_only_read_a_fixed_list(capsys):
    _, _, extra = groups()
    short = {code for _, code in loop_functions()}
    logs = {code for _, code in extra} - short
    assert len(logs) == 36
    for code in logs:
        tree = ast.parse(code)
        (loop,) = (node for node in ast.walk(tree) if isinstance(node, ast.For))
        assert isinstance(loop.iter, ast.List)
        assert not any(
            isinstance(node, ast.Name) and node.id == "input" for node in ast.walk(loop)
        )
        assert 'print("Эталон:", target)' in code
    sample = next(
        code
        for code in logs
        if 'input("Эталон: ")' in code and 'return "больше"' in code and "break" in code
    )
    exec(sample, {"input": lambda prompt: "9"})  # noqa: S102 - local training fixture
    assert capsys.readouterr().out.splitlines() == ["Эталон: 9", "больше", "Верно!"]


@pytest.mark.parametrize("i,expected", list(enumerate([2, 2, 1, 7, 1, 5])))
def test_loop_functions(i, expected):
    _, code = loop_functions()[i]
    namespace = {}
    exec(code, namespace)  # noqa: S102 - local training fixture
    name = ast.parse(code).body[0].name
    assert namespace[name]([2, 5, 1, 7], 5) == expected


def test_local_game_is_an_unedited_model_answer():
    record = json.loads((OUT / "composition_checks.json").read_text("utf-8"))
    report = json.loads((OUT / record["report"]).read_text("utf-8"))
    assert report["base"] == "number_model.safetensors" and report["mbpp"] == 0
    game = OUT / "generated_number_game.py"
    raw = game.read_bytes()
    chosen = Path(record["candidate"]).stem
    probe = report["probes"][chosen]
    assert (
        raw == probe["code"].encode("utf-8") == (OUT / record["candidate"]).read_bytes()
    )
    assert hashlib.sha256(raw).hexdigest() == probe["sha256"] == record["sha256"]
    assert all(probe["code"] != code for g in groups() for _, code in g)
    runs = check(game)
    assert len(runs) == 23 and all(r["passed"] for r in runs)
