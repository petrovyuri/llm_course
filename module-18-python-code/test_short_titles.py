import hashlib
import json
from pathlib import Path

from check_generated_game import check
from short_title_data import datasets, title_examples

OUT = Path(__file__).with_name("short_titles")
REQUEST = "Напиши игру Угадай число"


def test_title_holdout():
    titles = title_examples()
    assert len(titles) == 56 and len({code for _, code in titles}) == 14
    for title, code in titles:
        if "Угадай" in title:
            assert title.endswith(("сумму", "произведение"))
            assert 'print(a, ' in code and 'return "больше"' not in code
        if title.endswith("число"):
            assert 'print("Эталон:", target)' in code
    game = (OUT / "after_greedy.txt").read_bytes().decode("utf-8")
    for group in datasets():
        for prompt, answer in group:
            assert "угадай число" not in prompt.casefold()
            assert answer != game


def test_first_completion_is_the_game_we_play():
    probe = json.loads((OUT / "generation.json").read_text("utf-8"))["probes"]["after_greedy"]
    game = OUT / "generated_number_game.py"
    raw = game.read_bytes()
    assert probe["request"] == REQUEST
    assert raw == probe["code"].encode("utf-8") == (OUT / "after_greedy.txt").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == probe["sha256"]
    runs = check(game)
    assert len(runs) == 23 and all(run["passed"] for run in runs)
