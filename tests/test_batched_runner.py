"""The lockstep runner must reproduce simulator outcomes: a replanning oracle (condition C) solves every task."""
import copy
from plancraft_vlm.runner import expert_plan, get_plancraft_examples, run, run_batched
from plancraft_vlm.prompts import parse_response


class ReplanningExpert:
    """Oracle for condition C: replans from the true inventory each step and emits the first action."""

    def reset(self, seed):
        self.calls = 0

    def act_batch(self, observations):
        self.calls += 1
        out = []
        for obs in observations:
            state = {"inventory": {int(k): copy.deepcopy(v) for k, v in obs["inventory"].items()}, "target": obs["target"]}
            out.append(parse_response(expert_plan(state)[0], "C"))
        return out


class Garbage:
    def reset(self, seed):
        pass

    def act_batch(self, observations):
        assert all("image" in o and "inventory" not in o for o in observations)
        return [parse_response("no idea", "A") for _ in observations]


def _ids(n=6):
    examples = get_plancraft_examples("test.small")
    solvable = [e for e in examples if not e.impossible and e.complexity_split == "easy"][:n - 1]
    impossible = [e for e in examples if e.impossible][:1]
    return [str(e.id) for e in solvable + impossible]


def test_batched_oracle_matches_sequential_expert(tmp_path):
    ids = _ids()
    agent = ReplanningExpert()
    summary = run_batched("test.small", tmp_path / "batched", agent, "C", batch_size=4, task_ids=ids)
    assert summary["tasks"] == len(ids) and summary["overall_success_rate"] == 1
    assert summary["impossible_f1"] == 1 and summary["invalid_action_rate"] == 0
    episodes = summary["executed_steps"]
    assert agent.calls < episodes  # several episodes share each batched call
    reference = run("test.small", tmp_path / "seq", limit=3, baseline="expert")
    assert reference["overall_success_rate"] == 1


def test_batched_counts_invalid_actions_and_caps_steps(tmp_path):
    summary = run_batched("test.small", tmp_path / "garbage", Garbage(), "A", batch_size=3, max_steps=4,
                          task_ids=_ids(3))
    assert summary["overall_success_rate"] == 0 and summary["invalid_action_rate"] == 1
    assert summary["parse_failure_rate"] == 1 and summary["executed_steps"] == 3 * 4
