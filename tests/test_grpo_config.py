from plancraft_vlm.config import load_config


def test_grpo_conditions_use_matching_adapters_and_smoke_budget():
    for condition in "ABC":
        cfg = load_config(f"grpo_{condition}.yaml")
        assert cfg["grpo"]["init_adapter"] == f"outputs/sft_{condition}/adapter"
        assert cfg["adapter"] == f"outputs/grpo_{condition}/adapter"
        assert cfg["condition"] == condition
        smoke = load_config(f"grpo_{condition}.yaml", {"smoke": True})
        assert smoke["name"] == f"grpo_{condition}_smoke"
        assert smoke["grpo"]["max_updates"] == 1
        assert smoke["grpo"]["init_adapter"] == cfg["grpo"]["init_adapter"]
    assert load_config("grpo_C_zeroshot.yaml")["grpo"]["init_adapter"] is None
    assert load_config("grpo_B_action_only.yaml")["grpo"]["reward"]["reading"] == 0
