"""Real simulator checks, including Windows recipe loading and output-slot semantics."""
from plancraft_vlm.upstream import load


def test_real_crafting_and_impossible():
    Wrapper, examples, planner = load()
    import copy
    task = next(e for e in examples("train") if not e.impossible)
    env = Wrapper(task, use_text_inventory=False)
    obs, *_ = env.step()
    assert obs["image"].shape == (664, 704, 3)
    plans, _ = planner(copy.deepcopy(obs))
    actions = [a for p in plans for a in p]
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            break
    assert reward == 1 and terminated and not truncated
    assert any(k != 0 and v["type"] == task.target for k, v in obs["inventory"].items())
    impossible = next(e for e in examples("train") if e.impossible)
    env.example = impossible
    env.stopped, env.current_step = False, 0
    env.environment.reset(copy.deepcopy(impossible.slotted_inventory))
    _, reward, terminated, _, info = env.step("impossible: no plan")
    assert terminated and reward == 1
    assert info["reason"] == "correctly_identified_impossible"
