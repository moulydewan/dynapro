# simulation/modules/user_simulator_qwen.py
from __future__ import annotations

import logging
import os
import re
import time
from typing import List

from openai import OpenAI

from utils.template import parse_messages
from utils.extract_json_reliable import extract_json
from simulation.prompts import USER_SIMULATOR_PROMPT, TERMINATION_SIGNAL

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://localhost:8000/v1")
DEFAULT_API_KEY = os.environ.get("QWEN_API_KEY", "EMPTY")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class UserSimulator(object):
    def __init__(self, task_desc='', single_turn_prompt='', num_retries=10,
                 base_url=DEFAULT_BASE_URL, api_key=DEFAULT_API_KEY, **llm_kwargs):
        """
        Initialize the UserSimulator model, backed by Qwen served through an
        OpenAI-compatible endpoint (vLLM, Ollama, ...).
        """
        super().__init__()
        self.task_desc = task_desc
        self.single_turn_prompt = single_turn_prompt
        self.num_retries = num_retries
        self.llm_kwargs = {"temperature": 1.0, "max_tokens": 1024, **llm_kwargs}
        self.client = OpenAI(base_url=base_url, api_key=api_key)

        assert 'model' in self.llm_kwargs, "Model name must be provided in llm_kwargs"

    def __call__(self, messages: List[dict]) -> tuple[str, dict]:

        prompt = USER_SIMULATOR_PROMPT.format(
            task_desc=self.task_desc,
            single_turn_prompt=self.single_turn_prompt,
            chat_history=parse_messages(messages, strip_sys_prompt=True),
            terminal_signal=TERMINATION_SIGNAL,
        )
        messages = [{"role": "user", "content": prompt}]

        for _ in range(self.num_retries):
            try:
                t0 = time.monotonic()
                resp = self.client.chat.completions.create(
                    model=self.llm_kwargs.get('model'),
                    messages=messages,
                    max_tokens=self.llm_kwargs.get('max_tokens', 1024),
                    temperature=self.llm_kwargs.get('temperature', 1.0),
                    top_p=self.llm_kwargs.get('top_p', 0.8),
                    extra_body={
                        "top_k": self.llm_kwargs.get('top_k', 20),
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                usage = resp.usage
                stats = {
                    "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                    "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
                    "time_s": time.monotonic() - t0,
                }
                full_response = _THINK_RE.sub("", resp.choices[0].message.content or "").strip()

                try:
                    if isinstance(full_response, str):
                        full_response = extract_json(full_response)
                except Exception as e:
                    logger.error(f"[UserSimulator] Error extracting JSON: {e}")
                    continue

                if isinstance(full_response, dict):
                    keys = full_response.keys()
                    if {'current_answer', 'thought', 'response'}.issubset(keys):
                        response = full_response.pop('response')
                        return response.strip(), stats
                    else:
                        logger.error(f"[UserSimulator] Keys {keys} do not match expected keys. Retrying...")
                        continue

            except Exception as e:
                logger.error(f"[UserSimulator] Error on attempt: {e}")
                continue

        else:
            logger.error("[UserSimulator] All retries failed. Returning termination signal.")
            return TERMINATION_SIGNAL, {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0}