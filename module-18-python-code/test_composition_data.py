import ast
import json
import subprocess
import sys
from itertools import product

from composition_data import (
    ACCEPTED,
    DEV,
    DIALOG,
    MBPP_FILE,
    RULE,
    SOURCE,
    allowed,
    mbpp_examples,
    task_groups,
)


def test_reviewed_snapshot():
    rows = json.loads(MBPP_FILE.read_text("utf-8-sig"))["rows"]
    assert sorted(row["task_id"] for row in rows) == sorted((*ACCEPTED, 650))
    examples = dict(mbpp_examples())
    for row in rows:
        code = examples.get(row["text"], row["code"])
        checks = list(row["test_list"])
        if row["task_id"] == 650:
            assert row["text"] not in examples
            checks.append("assert are_Equal([1], [2], 1, 1) is True")
        subprocess.run(
            [sys.executable, "-I", "-S", "-c", code + "\n" + "\n".join(checks)],
            check=True,
            timeout=3,
        )


def test_transfer_split():
    full, parts = task_groups()
    training = {code for _, code in full}
    for source, rule, dialog in product(SOURCE, RULE, DIALOG):
        key = source, rule, dialog
        program = SOURCE[source][1] + RULE[rule][1] + DIALOG[dialog][1]
        assert (program in training) == (allowed(key) and key not in DEV)
        if dialog.startswith("tries") and (
            rule == "direction" or source.startswith("random")
        ):
            assert program not in training
    for _, code in parts:
        ast.parse(code)
        assert code not in training


def test_published_game_is_the_unedited_complete_answer():
    from hashlib import sha256

    from check_generated_game import check

    folder = MBPP_FILE.parent
    checks = json.loads((folder / "composition_checks.json").read_text("utf-8"))
    result = json.loads((folder / checks["report"]).read_text("utf-8"))
    game = folder / "generated_number_game.py"
    answer = result["probes"][checks["probes"][0]]
    assert answer["code"].encode("utf-8") == game.read_bytes()
    assert game.read_bytes() == (folder / checks["candidate"]).read_bytes()
    assert sha256(game.read_bytes()).hexdigest() == checks["sha256"] == answer["sha256"]
    full, parts = task_groups()
    assert answer["code"] not in {code for _, code in full + parts + mbpp_examples()}
    runs = check(game)
    assert len(runs) == 23
    assert all(case["passed"] for case in runs)
