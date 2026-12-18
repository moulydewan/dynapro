#simulation/modules/user_simulator.py
from __future__ import annotations

import json
import logging
import os
import re
import time
import boto3
from typing import List

from openai import OpenAI

from utils.template import parse_messages
from utils.extract_json_reliable import extract_json
from simulation.prompts import USER_SIMULATOR_PROMPT, TERMINATION_SIGNAL
from utils.api_tracking import call_and_track, call_and_track_converse

logger = logging.getLogger(__name__)

# ── Qwen (OpenAI-compatible endpoint: vLLM on erelas via ssh tunnel) ──────────
QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://localhost:8000/v1")
QWEN_API_KEY = os.environ.get("QWEN_API_KEY", "EMPTY")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class UserSimulator(object):
    """
    Backend is picked from the model name:
      'qwen' in model      → OpenAI-compatible endpoint (QWEN_BASE_URL)
      'anthropic' in model → Bedrock invoke_model (Anthropic Messages API)
      'gpt-*' (not gpt-oss) → OpenAI API (OPENAI_API_KEY)
      otherwise            → Bedrock converse API (Llama, Mistral, GLM, GPT-OSS, ...)
    """

    def __init__(self, task_desc='', single_turn_prompt='', num_retries=10, region='us-east-1', **llm_kwargs):
        """
        Initialize the UserSimulator model.
        """
        super().__init__()
        self.task_desc = task_desc
        self.single_turn_prompt = single_turn_prompt
        self.num_retries = num_retries
        self.llm_kwargs = {"temperature": 1.0, "max_tokens": 1024, **llm_kwargs}

        assert 'model' in self.llm_kwargs, "Model name must be provided in llm_kwargs"

        model_name = self.llm_kwargs["model"].lower()
        self.is_qwen = "qwen" in model_name
        self.is_anthropic = "anthropic" in model_name
        self.is_openai = model_name.startswith("gpt-") and "oss" not in model_name  # OpenAI API (e.g. gpt-6-luna); GPT-OSS stays on Bedrock

        if self.is_qwen:
            self.client = OpenAI(base_url=QWEN_BASE_URL, api_key=QWEN_API_KEY)
        elif self.is_openai:
            self.client = OpenAI()  # reads OPENAI_API_KEY from the environment
        else:
            self.client = boto3.client('bedrock-runtime', region_name=region)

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
                full_response, stats = self._generate(messages)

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

    # ── Backends ───────────────────────────────────────────────────────────────
    def _generate(self, messages: List[dict]) -> tuple[str, dict]:
        """Call the model once; return (raw text, stats)."""
        max_tokens = self.llm_kwargs.get('max_tokens', 1024)
        temperature = self.llm_kwargs.get('temperature', 1.0)

        if self.is_qwen:
            t0 = time.monotonic()
            resp = self.client.chat.completions.create(
                model=self.llm_kwargs.get('model'),
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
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
            return _THINK_RE.sub("", resp.choices[0].message.content or "").strip(), stats

        if self.is_openai:
            t0 = time.monotonic()
            resp = self.client.chat.completions.create(
                model=self.llm_kwargs.get('model'),
                messages=messages,
                # reasoning tokens count against this limit, so keep it above the visible-reply budget
                max_completion_tokens=self.llm_kwargs.get('max_completion_tokens', 4096),
                reasoning_effort=self.llm_kwargs.get('reasoning_effort', 'low'),
            )
            usage = resp.usage
            stats = {
                "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "output_tokens": getattr(usage, "completion_tokens", 0) or 0,  # includes reasoning tokens (billed)
                "time_s": time.monotonic() - t0,
            }
            return (resp.choices[0].message.content or "").strip(), stats

        if self.is_anthropic:
            body, stats = call_and_track(lambda: self.client.invoke_model(
                modelId=self.llm_kwargs.get('model'),
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "messages": messages
                })
            ))
            return body['content'][0]['text'], stats

        body, stats = call_and_track_converse(lambda: self.client.converse(
            modelId=self.llm_kwargs.get('model'),
            messages=[{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages],
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
        ))
        # Reasoning models return reasoning blocks before the answer — keep only text blocks
        blocks = body["output"]["message"]["content"]
        return "".join(b["text"] for b in blocks if "text" in b), stats
