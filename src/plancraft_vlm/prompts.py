"""Prompts, targets and response parsing shared by zero-shot, SFT, evaluation and GRPO.

Inventories use Plancraft's own text format (` - oak_log [I1] quantity 3`), so B's written
reading and C's oracle input are identical strings and slot names match the action syntax.
"""
import re
from .upstream import load

load()  # import plancraft through the portable loader before touching its submodules
from plancraft.environment.actions import (  # noqa: E402
    ImpossibleActionHandler, MoveActionHandler, SmeltActionHandler, convert_from_slot_index, convert_to_slot_index)
from plancraft.environment.prompts import get_system_prompt  # noqa: E402

CONDITIONS = ("A", "B", "C")
SYSTEM_PROMPT = get_system_prompt([MoveActionHandler(), SmeltActionHandler(), ImpossibleActionHandler()])["content"]
ACT_PREFIX = "Action: "
INSTRUCTIONS = {
    "A": "Look at the crafting screen and respond with exactly one action.",
    "B": ("First transcribe the crafting screen: write `inventory:` and then one line per occupied slot "
          "in the format ` - item [slot] quantity N`. Then write a new line `Action: ` followed by exactly one action."),
    "C": "Respond with exactly one action.",
}
_SLOT = r"\[(0|[ABC][1-3]|I[1-9]|I[12][0-9]|I3[0-6])\]"
_ACTION_RE = re.compile(rf"(?:move|smelt): from {_SLOT} to {_SLOT} with quantity \d+|impossible:[^\n]*")
_ITEM_RE = re.compile(rf"-\s*([a-z0-9_]+)\s*{_SLOT}\s*quantity\s*(\d+)")


def canonical_inventory(inventory):
    return {str(int(k)): {"type": v["type"], "quantity": int(v["quantity"])}
            for k, v in sorted(inventory.items(), key=lambda kv: int(kv[0])) if v["quantity"] > 0}


def inventory_to_text(inventory):
    lines = [f" - {v['type']} {convert_from_slot_index(int(k))} quantity {v['quantity']}"
             for k, v in canonical_inventory(inventory).items()]
    return "\n".join(["inventory:"] + lines)


def text_to_inventory(text):
    """Parse ` - item [slot] quantity N` lines; later duplicates of a slot overwrite earlier ones."""
    inventory = {}
    for item, slot, quantity in _ITEM_RE.findall(text):
        inventory[str(convert_to_slot_index(f"[{slot}]"))] = {"type": item, "quantity": int(quantity)}
    return inventory


def history_text(history):
    recent = list(history)[-3:]
    return "Last three actions:" + ("".join(f"\n - {a}" for a in recent) if recent else " none")


def user_text(target, history, condition, inventory=None):
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    parts = [f"Craft an item of type: {target}"]
    if condition == "C":
        if inventory is None:
            raise ValueError("Condition C requires the true inventory")
        parts.append(inventory_to_text(inventory))
    parts += [history_text(history), INSTRUCTIONS[condition]]
    return "\n".join(parts)


def build_messages(target, history, condition, inventory=None):
    """Chat messages for Qwen's processor; images are passed separately and A/B get one image slot."""
    content = [{"type": "text", "text": user_text(target, history, condition, inventory)}]
    if condition != "C":
        content.insert(0, {"type": "image"})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content}]


def target_segments(row, condition):
    """Assistant target split into loss buckets: ("read", text) then ("act", text starting at `Action:`)."""
    if condition == "B":
        return [("read", inventory_to_text(row["inventory"]) + "\n"), ("act", ACT_PREFIX + row["action"])]
    return [("act", row["action"])]


def target_text(row, condition):
    return "".join(text for _, text in target_segments(row, condition))


def extract_action(text):
    match = _ACTION_RE.search(text)
    if not match:
        return None
    action = match.group(0).strip()
    # Upstream only accepts `impossible: <reason>` with the space, even when the reason is empty.
    return "impossible: " + action[len("impossible:"):].strip() if action.startswith("impossible:") else action


def parse_response(text, condition):
    """Never raises: unparseable output is passed through so the simulator rejects it as an invalid action."""
    text = text or ""
    inventory, has_delimiter, act_text = None, True, text
    if condition == "B":
        head, sep, tail = text.rpartition(ACT_PREFIX.strip())
        has_delimiter = bool(sep)
        reading, act_text = (head, tail) if sep else (text, text)
        if "inventory:" in reading or _ITEM_RE.search(reading):
            inventory = text_to_inventory(reading)
    action = extract_action(act_text)
    parse_ok = action is not None and has_delimiter and (condition != "B" or inventory is not None)
    # A non-empty, non-action string makes the simulator count an invalid step (empty would be a no-op reset).
    fallback = "invalid: " + " ".join(text.split())[:300]
    return {"action": action or fallback, "inventory": inventory, "parse_ok": parse_ok, "raw": text}
