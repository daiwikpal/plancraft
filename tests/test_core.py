import pytest
from plancraft_vlm.data import format_example, assert_disjoint
from plancraft_vlm.metrics import inventory_metrics, summarize


def test_conditions_prevent_oracle_leakage():
    row = dict(task_id="x", split="train", step=0, target="stick", history=list("12345"),
               inventory={10: {"type": "secret_item", "quantity": 2}}, image="images/x.png", action="impossible")
    import json
    a, b, c = [format_example(row, condition) for condition in "ABC"]
    assert "secret_item" not in json.dumps(a)
    assert "secret_item" not in json.dumps(b["messages"][0])
    assert "secret_item" in b["messages"][1]["content"]
    assert all(part["type"] != "image" for part in c["messages"][0]["content"])
    assert '"3", "4", "5"' in a["messages"][0]["content"][1]["text"]


def test_reading_penalizes_wrong_quantity_and_extra_slots():
    true = {10: {"type": "stone", "quantity": 2}}
    assert inventory_metrics(true, true)["reading_f1"] == 1
    assert inventory_metrics({10: {"type": "stone", "quantity": 1}}, true)["reading_f1"] == 0
    assert inventory_metrics({}, {})["inventory_exact_match"] == 1


def test_task_leakage(tmp_path):
    paths = [tmp_path / x for x in ["train", "val"]]
    for path in paths:
        path.write_text('{"task_id":"same"}\n')
    with pytest.raises(ValueError, match="leakage"):
        assert_disjoint(paths)


def test_impossible_f1_and_success_denominator():
    def ep(impossible, predicted, success):
        return dict(impossible=impossible, predicted_impossible=predicted, success=success,
                    difficulty="easy", steps=3, expert_steps=2)
    result = summarize([ep(True, True, True), ep(False, True, False), ep(False, False, True)])
    assert result["solvable_success_rate"] == 0.5
    assert result["impossible_f1"] == pytest.approx(2 / 3)
    assert result["extra_steps_on_success"] == 1
    assert summarize([])["solvable_success_rate"] is None


def test_read_then_act_parser_separates_state_from_action():
    from plancraft_vlm.api_agent import parse_answer
    output = parse_answer('{"10":{"type":"stone","quantity":2}}\nAction: impossible: no recipe')
    assert output["inventory"]["10"]["quantity"] == 2
    assert output["action"] == "impossible: no recipe"
