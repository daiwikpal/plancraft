"""Adapter for a user-provided OpenAI-compatible Qwen/VLM inference server.

No calls occur until explicitly selected with --agent. Endpoint/model are required.
"""
import base64
import io
import os
from PIL import Image
from .prompts import build_messages, parse_response


def parse_answer(answer, condition="B"):
    return parse_response(answer, condition)


def to_openai_messages(messages, image):
    """Convert prompts.build_messages output (image placeholder) to OpenAI content parts."""
    converted = []
    for message in messages:
        parts = []
        for part in message["content"]:
            if part["type"] == "image":
                buffer = io.BytesIO()
                Image.fromarray(image).save(buffer, format="PNG")
                parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}})
            else:
                parts.append(part)
        converted.append({"role": message["role"], "content": parts})
    return converted


class VLMServerAgent:
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(base_url=os.environ["VLM_BASE_URL"], api_key=os.environ.get("VLM_API_KEY", "local"))
        self.model = os.environ["VLM_MODEL"]
        self.temperature = float(os.environ.get("VLM_TEMPERATURE", "0.6"))
        self.condition = os.environ.get("VLM_CONDITION", "B" if os.environ.get("VLM_READ_FIRST", "0") == "1" else "A")

    def reset(self, seed):
        self.seed = seed

    def act(self, observation):
        condition = "C" if "inventory" in observation else self.condition
        messages = build_messages(observation["target"], observation["history"], condition, observation.get("inventory"))
        response = self.client.chat.completions.create(model=self.model, messages=to_openai_messages(messages, observation.get("image")),
                                                       temperature=self.temperature, seed=self.seed, max_tokens=2048)
        return parse_response(response.choices[0].message.content, condition)

    def act_batch(self, observations):
        return [self.act(o) for o in observations]
