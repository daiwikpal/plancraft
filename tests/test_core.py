import json
import pytest
from plancraft_vlm.data import format_example, assert_disjoint, oversample_impossible
from plancraft_vlm.metrics import inventory_metrics, summarize, step_rates

ROW = dict(task_id="x", split="train", step=0, target="stick", history=list("12345"),
           inventory={10: {"type": "secret_item", "quantity": 2}}, image="images/x.png",
           action="move: from [I1] to [A1] with quantity 1", impossible=False)


def test_conditions_prevent_oracle_leakage():
    a, b, c = [format_example(ROW, condition) for condition in "ABC"]
    assert "secret_item" not in json.dumps(a)
    assert "secret_item" not in json.dumps(b["messages"][:2])
    assert "secret_item [I1] quantity 2" in b["messages"][2]["content"][0]["text"]
    assert "secret_item [I1] quantity 2" in json.dumps(c["messages"][1])
    assert c["image"] is None and all(p["type"] != "image" for m in c["messages"] for p in m["content"])
    user = a["messages"][1]["content"][1]["text"]
    assert " - 3\n - 4\n - 5" in user and " - 2" not in user


def test_b_reading_matches_c_input():
    b_target = format_example(ROW, "B")["messages"][2]["content"][0]["text"]
    c_input = format_example(ROW, "C")["messages"][1]["content"][0]["text"]
    reading = b_target.split("Action:")[0].strip()
    assert reading in c_input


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


def test_step_rates_and_oversample():
    episodes = [{"trace": [{"valid": True, "parse_ok": True}, {"valid": False, "parse_ok": False}]}]
    assert step_rates(episodes) == {"executed_steps": 2, "invalid_action_rate": 0.5, "parse_failure_rate": 0.5}
    rows = [{"impossible": True}, {"impossible": False}]
    assert len(oversample_impossible(rows, 3)) == 4
    with pytest.raises(ValueError):
        oversample_impossible(rows, 1.5)
