from plancraft_vlm.prompts import (SYSTEM_PROMPT, build_messages, inventory_to_text, parse_response,
                                   target_segments, text_to_inventory)

INV = {"0": {"type": "stick", "quantity": 4}, "1": {"type": "oak_planks", "quantity": 1},
       "10": {"type": "oak_log", "quantity": 3}, "45": {"type": "cobblestone", "quantity": 64}}


def test_inventory_round_trip_uses_action_slot_names():
    text = inventory_to_text(INV)
    assert text.splitlines() == ["inventory:", " - stick [0] quantity 4", " - oak_planks [A1] quantity 1",
                                 " - oak_log [I1] quantity 3", " - cobblestone [I36] quantity 64"]
    assert text_to_inventory(text) == INV
    assert inventory_to_text({}) == "inventory:"


def test_system_prompt_lists_impossible_and_messages_have_one_image():
    assert "impossible: <reason>" in SYSTEM_PROMPT
    a = build_messages("stick", [], "A")
    assert [p["type"] for p in a[1]["content"]] == ["image", "text"]
    assert "Last three actions: none" in a[1]["content"][1]["text"]


def test_b_segments_put_action_prefix_in_act_bucket():
    row = {"inventory": INV, "action": "impossible: "}
    (read_bucket, read), (act_bucket, act) = target_segments(row, "B")
    assert (read_bucket, act_bucket) == ("read", "act")
    assert read.endswith("\n") and act == "Action: impossible: "
    assert target_segments(row, "A") == [("act", "impossible: ")]


def test_parse_valid_outputs():
    a = parse_response("I will do this: move: from [I1] to [A1] with quantity 1\nthanks", "A")
    assert a["action"] == "move: from [I1] to [A1] with quantity 1" and a["parse_ok"]
    b = parse_response(inventory_to_text(INV) + "\nAction: smelt: from [I1] to [I2] with quantity 3", "B")
    assert b["inventory"] == INV and b["action"] == "smelt: from [I1] to [I2] with quantity 3" and b["parse_ok"]
    assert parse_response("impossible: no recipe", "C")["action"] == "impossible: no recipe"
    for text in ("impossible: ", "impossible:", "Action: impossible:"):  # the expert emits an empty reason
        assert parse_response(text, "A")["action"] == "impossible: "


def test_parse_malformed_outputs_never_raise_and_stay_invalid():
    for text in ["", "I am not sure", "move: from [I99] to [A1] with quantity 1", "```json\n{}\n```"]:
        out = parse_response(text, "A")
        assert not out["parse_ok"] and out["action"].startswith("invalid:")
    missing_delim = parse_response(inventory_to_text(INV) + "\nmove: from [I1] to [A1] with quantity 1", "B")
    assert missing_delim["inventory"] == INV and not missing_delim["parse_ok"]
    assert missing_delim["action"] == "move: from [I1] to [A1] with quantity 1"
    no_reading = parse_response("Action: move: from [I1] to [A1] with quantity 1", "B")
    assert no_reading["inventory"] is None and not no_reading["parse_ok"]
