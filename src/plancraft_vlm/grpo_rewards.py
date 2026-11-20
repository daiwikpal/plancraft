"""Independent candidate replay and bounded, auditable single-step rewards."""
import copy
from collections import OrderedDict
from .upstream import load

load()
from plancraft.environment.env import PlancraftEnvironment
from plancraft.environment.actions import MoveActionHandler, SmeltActionHandler, StopAction
from plancraft.environment.planner import get_subplans
from .prompts import canonical_inventory, parse_response
from .metrics import inventory_metrics


def reached(inventory, target):
    return any(int(k) != 0 and v["type"] == target and v["quantity"] > 0 for k, v in inventory.items())


class SimulatorReward:
    """One GUI instance reused after full reset; no candidate modifies its source row.

    Upstream conflates exhausted search and timeouts. Unknown distances are never
    treated as proof of impossibility; impossible labels come only from frozen tasks.
    """
    def __init__(self, weights, cache_size=4096):
        self.weights = weights
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.env = PlancraftEnvironment(resolution="low")
        self.handlers = [MoveActionHandler(), SmeltActionHandler()]

    def distance(self, inventory, target):
        if reached(inventory, target):
            return 0
        state = canonical_inventory(inventory)
        key = (target, tuple((k, v["type"], v["quantity"]) for k, v in state.items()))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        try:
            plans, recipes = get_subplans({"inventory": {int(k): v for k, v in state.items()}, "target": target})
            # A StopAction plan means unresolved, not an infinite numeric distance.
            value = sum(map(len, plans)) if recipes else None
        except (ValueError, KeyError, AssertionError, TimeoutError, IndexError):
            value = None
        self.cache[key] = value
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return value

    def score(self, row, text, condition):
        response = parse_response(text, condition)
        source = {int(k): copy.deepcopy(v) for k, v in canonical_inventory(row["inventory"]).items()}
        result = {"parse_ok": response["parse_ok"], "valid": False, "noop": False,
                  "success": False, "progress": 0.0, "distance_unknown": False,
                  "correct_impossible": False, "false_impossible": False, "reading_f1": 0.0}
        if condition == "B":
            result["reading_f1"] = inventory_metrics(response["inventory"] or {}, source)["reading_f1"]
        action = response["action"]
        if response["parse_ok"] and action.startswith("impossible:"):
            result["valid"] = True
            result["correct_impossible"] = bool(row["impossible"])
            result["false_impossible"] = not row["impossible"]
        elif response["parse_ok"]:
            parsed = next((a for h in self.handlers if (a := h.match(action)) and not isinstance(a, str)), None)
            if parsed is not None and not isinstance(parsed, StopAction):
                self.env.reset(copy.deepcopy(source))
                # reset() does not restore the internal ingredient indices used when taking output.
                self.env.populate_craft_slot_craft_item()
                try:
                    after = self.env.step(parsed)["inventory"]
                    result["noop"] = canonical_inventory(after) == canonical_inventory(source)
                    result["valid"] = not result["noop"]
                    result["success"] = reached(after, row["target"])
                    if result["valid"] and not row["impossible"]:
                        before_d, after_d = self.distance(source, row["target"]), self.distance(after, row["target"])
                        result["distance_unknown"] = before_d is None or after_d is None
                        if not result["distance_unknown"]:
                            result["progress"] = max(-1.0, min(1.0, before_d - after_d))
                except (ValueError, KeyError, AssertionError, IndexError):
                    result["valid"] = False
        w = self.weights
        # Invalid/missing B reconstructions receive no reading bonus. Correct reading
        # never compensates for false-impossible declarations with the default weights.
        components = {"progress": w["progress"] * result["progress"],
                      "success": w["success"] * result["success"],
                      "impossible": w["impossible"] * (int(result["correct_impossible"]) - int(result["false_impossible"])),
                      "invalid": -w["invalid"] * (not result["valid"]),
                      "reading": w["reading"] * result["reading_f1"] if condition == "B" and response["parse_ok"] else 0.0}
        return {**result, "action": action, "components": components, "reward": sum(components.values())}
