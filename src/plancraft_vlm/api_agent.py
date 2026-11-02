"""Adapter for a user-provided OpenAI-compatible Qwen/VLM inference server.

No calls occur until explicitly selected with --agent. Endpoint/model are required.
"""
import base64
import io
import json
import os
from PIL import Image
from .data import ACTION_RULES, canonical_inventory


def parse_answer(answer):
    if "\nAction:" in answer:
        inventory, action = answer.rsplit("\nAction:", 1)
        return {"inventory": json.loads(inventory), "action": action.strip()}
    return {"action": answer.strip()}


class VLMServerAgent:
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(base_url=os.environ["VLM_BASE_URL"], api_key=os.environ.get("VLM_API_KEY", "local"))
        self.model = os.environ["VLM_MODEL"]
        self.temperature = float(os.environ.get("VLM_TEMPERATURE", "0.6"))
        self.read_first = os.environ.get("VLM_READ_FIRST", "0") == "1"

    def reset(self, seed):
        self.seed = seed

    def act(self, observation):
        text = f"Craft: {observation['target']}\nLast three actions: {json.dumps(observation['history'])}\n{ACTION_RULES}"
        if "inventory" in observation:
            text += "\nTrue inventory: " + json.dumps(canonical_inventory(observation["inventory"]))
        elif self.read_first:
            text += '\nWrite inventory as a JSON object with numeric slot keys, type and quantity fields, then a newline and Action: followed by exactly one action. No code fences.'
        content = [{"type": "text", "text": text}]
        if "image" in observation:
            buffer = io.BytesIO()
            Image.fromarray(observation["image"]).save(buffer, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
            content.append({"type": "image_url", "image_url": {"url": url}})
        response = self.client.chat.completions.create(model=self.model, messages=[{"role": "user", "content": content}],
                                                       temperature=self.temperature, seed=self.seed, max_tokens=2048)
        return parse_answer(response.choices[0].message.content)
