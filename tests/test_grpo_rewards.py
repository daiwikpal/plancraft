import copy
import pytest
from plancraft_vlm.grpo_rewards import SimulatorReward
from plancraft_vlm.upstream import load
from plancraft_vlm.prompts import inventory_to_text

WEIGHTS = dict(progress=1., success=1., impossible=1., invalid=.5, reading=.1)


@pytest.fixture(scope="module")
def scorer():
    return SimulatorReward(WEIGHTS)


def test_candidate_isolation_and_noop_penalty(scorer):
    row = dict(inventory={15: {"type": "coal_ore", "quantity": 1}}, target="coal", impossible=False)
    original = copy.deepcopy(row)
    good = "smelt: from [I6] to [I7] with quantity 1"
    first = scorer.score(row, good, "A")
    bad = scorer.score(row, "move: from [I1] to [I2] with quantity 1", "A")
    repeated = scorer.score(row, good, "C")
    assert first == repeated
    assert first["success"] and first["reward"] > 0
    assert not bad["valid"] and bad["reward"] == -.5
    assert row == original


def test_reading_cannot_pay_for_false_impossible(scorer):
    row = dict(inventory={15: {"type": "coal_ore", "quantity": 1}}, target="coal", impossible=False)
    answer = inventory_to_text(row["inventory"]) + "\nAction: impossible: no recipe"
    result = scorer.score(row, answer, "B")
    assert result["reading_f1"] == 1
    assert result["false_impossible"] and result["reward"] < 0
    missing = scorer.score(row, "Action: impossible: no recipe", "B")
    assert not missing["parse_ok"] and missing["components"]["reading"] == 0


def test_correct_impossible_uses_label_not_unknown_planner(scorer):
    row = dict(inventory={}, target="diamond", impossible=True)
    assert scorer.score(row, "impossible: no materials", "A")["reward"] == 1
    assert scorer.distance({}, "diamond") is None


def test_replaying_output_slot_restores_ingredient_bookkeeping(scorer):
    row = dict(inventory={1: {"type": "oak_log", "quantity": 1},
                          0: {"type": "oak_planks", "quantity": 4}}, target="oak_planks", impossible=False)
    result = scorer.score(row, "move: from [0] to [I1] with quantity 4", "A")
    assert result["success"] and result["valid"]
