# # simulation/modules/llm_collaborator.py
# from __future__ import annotations

# import json
# import logging
# import boto3
# from typing import List, Optional

# from utils.template import parse_messages
# from utils.extract_json_reliable import extract_json
# from simulation.prompts import PROACT_MODEL_PROMPT
# from simulation.prompts import DYNAPRO_ASSISTANT_PROMPT
# from simulation.prompts import GENERIC_PROACT_PROMPT
# from utils.api_tracking import call_and_track

# logger = logging.getLogger(__name__)


# class LLMCollaborator(object):
#     """
#     method='none'           → baseline: answers directly
#     method='proact'         → CollabLLM proact prompt
#     method='dynapro'        → DYNAPRO prompt with 6-slot I_t injected
#     method='generic_proact' → generic proactive prompt
#     """

#     registered_prompts = {
#         'none': None,
#         'proact': PROACT_MODEL_PROMPT,
#         'dynapro': DYNAPRO_ASSISTANT_PROMPT,
#         'generic_proact': GENERIC_PROACT_PROMPT,
#     }

#     def __init__(
#         self,
#         method: str = 'none',
#         num_retries: int = 10,
#         region: str = 'us-east-1',
#         intent_state: Optional[dict] = None,
#         **llm_kwargs
#     ):
#         super().__init__()
#         self.method = method
#         assert method in self.registered_prompts, \
#             f"Method {method} not registered. Available: {list(self.registered_prompts.keys())}"
#         self.num_retries = num_retries
#         self.llm_kwargs = {"temperature": 0.8, "max_tokens": 2048, **llm_kwargs}
#         self.client = boto3.client('bedrock-runtime', region_name=region)
#         self.intent_state = intent_state
    
#     def __call__(self, messages: List[dict], **kwargs) -> tuple[str, dict]:
#         assert messages[-1]['role'] == 'user'

#         if self.method == 'none':
#             input_messages = messages
#         else:
#             prompt_template = self.registered_prompts[self.method]

#             if self.method == 'dynapro' and self.intent_state is not None:
#                 additional_info = self._format_intent_state(self.intent_state)
#             else:
#                 additional_info = ''

#             prompt = prompt_template.format(
#                 chat_history=parse_messages(messages, strip_sys_prompt=True),
#                 max_new_tokens=self.llm_kwargs.get('max_tokens', 2048),
#                 additional_info=additional_info,
#             )
#             input_messages = [{"role": "user", "content": prompt}]

#         for _ in range(self.num_retries):
#             try:
#                 body, stats = call_and_track(lambda: self.client.invoke_model(
#                     modelId=self.llm_kwargs.get('model'),
#                     body=json.dumps({
#                         "anthropic_version": "bedrock-2023-05-31",
#                         "max_tokens": self.llm_kwargs.get('max_tokens', 2048),
#                         "temperature": self.llm_kwargs.get('temperature', 0.8),
#                         "messages": input_messages
#                     })
#                 ))
#                 full_response = body['content'][0]['text']

#                 try:
#                     if isinstance(full_response, str) and not (self.method == 'none'):
#                         full_response = extract_json(full_response)
#                 except Exception as e:
#                     logger.error(f"[LLMCollaborator] Error extracting JSON: {e}")
#                     continue

#                 if isinstance(full_response, dict):
#                     keys = full_response.keys()
#                     if {'current_problem', 'thought', 'response'}.issubset(keys):
#                         response = full_response.pop('response')
#                         return response.strip(), stats
#                     elif {'calibration', 'response'}.issubset(keys):
#                         response = full_response.pop('response')
#                         return response.strip(), stats
#                     else:
#                         logger.error(f"[LLMCollaborator] Keys {keys} don't match. Retrying...")
#                         continue
#                 else:
#                     return full_response.strip(), stats

#             except Exception as e:
#                 logger.error(f"[LLMCollaborator] Error on attempt: {e}")
#                 continue

#         logger.error("[LLMCollaborator] All retries failed.")
#         return "", {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0}

#     def _format_intent_state(self, state: dict) -> str:
#         """
#         Format 6-slot I_t as readable string for injection into assistant prompt.
#         Shows the assistant what's explicitly needed, what's latent, and what's resolved.
#         """
#         lines = ["[Current Intent State — use this to respond proactively]"]
#
#         if state.get("goal"):
#             lines.append(f"\nGoal: {state['goal']}")
#
#         if state.get("explicit_needs"):
#             lines.append("\nExplicit Needs (user directly asked for these — fulfill first):")
#             for item in state["explicit_needs"]:
#                 lines.append(f"  - {item}")
#
#         if state.get("latent_needs"):
#             lines.append("\nLatent Needs (user hasn't asked for these — surface ONE if well-timed and valuable):")
#             for item in state["latent_needs"]:
#                 lines.append(f"  - {item}")
#
#         if state.get("resolved"):
#             lines.append("\nResolved (already done — do NOT repeat these):")
#             for item in state["resolved"]:
#                 lines.append(f"  - {item}")
#
#         return "\n".join(lines)



# simulation/modules/llm_collaborator.py
from __future__ import annotations

import json
import logging
import os
import re
import time
import boto3
from typing import List, Optional

from openai import OpenAI

from utils.template import parse_messages
from utils.extract_json_reliable import extract_json
from simulation.prompts import PROACT_MODEL_PROMPT
from simulation.prompts import DYNAPRO_ASSISTANT_PROMPT
from simulation.prompts import GENERIC_PROACT_PROMPT
from utils.api_tracking import call_and_track, call_and_track_converse

logger = logging.getLogger(__name__)

# A single backslash before t/f/b/r in model JSON (\text, \frac, \beta, \right) is parsed as a
# control character. Real tabs/form-feeds/backspaces never appear in chat replies, so map them back.
_LATEX_ESCAPE_FIX = str.maketrans({"\t": "\\t", "\f": "\\f", "\b": "\\b", "\r": "\\r"})

def _fix_latex_escapes(text: str) -> str:
    return text.translate(_LATEX_ESCAPE_FIX)

# ── Qwen (OpenAI-compatible endpoint: vLLM on erelas via ssh tunnel) ──────────
QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://localhost:8000/v1")
QWEN_API_KEY = os.environ.get("QWEN_API_KEY", "EMPTY")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# OFFERED_TAG lives in intent_format (shared with training); re-exported here for compatibility
from simulation.modules.intent_format import OFFERED_TAG, format_intent_block


class LLMCollaborator(object):
    """
    method='none'           → baseline: answers directly
    method='proact'         → CollabLLM proact prompt
    method='dynapro'        → DYNAPRO prompt with 6-slot I_t injected
    method='generic_proact' → generic proactive prompt

    Backend is picked from the model name:
      'qwen' in model  → OpenAI-compatible endpoint (QWEN_BASE_URL)
      'llama' in model → Bedrock converse API
      otherwise        → Bedrock invoke_model (Anthropic Messages API)
    """

    registered_prompts = {
        'none': None,
        'proact': PROACT_MODEL_PROMPT,
        'dynapro': DYNAPRO_ASSISTANT_PROMPT,
        'generic_proact': GENERIC_PROACT_PROMPT,
    }

    def __init__(
        self,
        method: str = 'none',
        num_retries: int = 10,
        region: str = 'us-east-1',
        intent_state: Optional[dict] = None,
        **llm_kwargs
    ):
        super().__init__()
        self.method = method
        assert method in self.registered_prompts, \
            f"Method {method} not registered. Available: {list(self.registered_prompts.keys())}"
        self.num_retries = num_retries
        self.llm_kwargs = {"temperature": 0.8, "max_tokens": 2048, **llm_kwargs}

        model_name = self.llm_kwargs.get("model", "").lower()
        # an explicit base_url means any vLLM-served model (e.g. Llama + LoRA for eval)
        base_url = self.llm_kwargs.pop("base_url", None)
        self.is_qwen = "qwen" in model_name or base_url is not None
        self.is_llama = "llama" in model_name

        if self.is_qwen:
            self.client = OpenAI(base_url=base_url or QWEN_BASE_URL, api_key=QWEN_API_KEY)
        else:
            self.client = boto3.client('bedrock-runtime', region_name=region)
        self.intent_state = intent_state

    def __call__(self, messages: List[dict], **kwargs) -> tuple[str, dict]:
        assert messages[-1]['role'] == 'user'

        if self.method == 'none':
            input_messages = messages
        else:
            prompt_template = self.registered_prompts[self.method]

            if self.method == 'dynapro' and self.intent_state is not None:
                additional_info = self._format_intent_state(self.intent_state)
            else:
                additional_info = ''

            prompt = prompt_template.format(
                chat_history=parse_messages(messages, strip_sys_prompt=True),
                max_new_tokens=2048,  # prompt budget, same as CollabLLM; the API limit (max_tokens) stays higher as a safety margin
                additional_info=additional_info,
            )
            input_messages = [{"role": "user", "content": prompt}]

        last_raw, last_stats = None, None
        for _ in range(self.num_retries):
            try:
                if self.is_qwen:
                    t0 = time.monotonic()
                    resp = self.client.chat.completions.create(
                        model=self.llm_kwargs.get("model"),
                        messages=input_messages,
                        max_tokens=self.llm_kwargs.get("max_tokens", 2048),
                        temperature=self.llm_kwargs.get("temperature", 0.8),
                        top_p=self.llm_kwargs.get("top_p", 0.8),
                        extra_body={
                            "top_k": self.llm_kwargs.get("top_k", 20),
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
                elif self.is_llama:
                    body, stats = call_and_track_converse(lambda: self.client.converse(
                        modelId=self.llm_kwargs.get("model"),
                        messages=[{"role": m["role"], "content": [{"text": m["content"]}]} for m in input_messages],
                        inferenceConfig={
                            "maxTokens": self.llm_kwargs.get("max_tokens", 2048),
                            "temperature": self.llm_kwargs.get("temperature", 0.8),
                        },
                    ))
                    full_response = body["output"]["message"]["content"][0]["text"]
                else:
                    body, stats = call_and_track(lambda: self.client.invoke_model(
                        modelId=self.llm_kwargs.get('model'),
                        body=json.dumps({
                            "anthropic_version": "bedrock-2023-05-31",
                            "max_tokens": self.llm_kwargs.get('max_tokens', 2048),
                            "temperature": self.llm_kwargs.get('temperature', 0.8),
                            "messages": input_messages
                        })
                    ))
                    full_response = body['content'][0]['text']

                last_raw, last_stats = full_response, stats
                try:
                    if isinstance(full_response, str) and not (self.method == 'none'):
                        full_response = extract_json(full_response)
                except Exception as e:
                    logger.error(f"[LLMCollaborator] Error extracting JSON: {e}")
                    continue

                if isinstance(full_response, dict):
                    keys = full_response.keys()
                    if {'current_problem', 'thought', 'response'}.issubset(keys):
                        response = full_response.pop('response')
                        return _fix_latex_escapes(response.strip()), stats
                    elif {'calibration', 'response'}.issubset(keys):
                        response = full_response.pop('response')
                        return _fix_latex_escapes(response.strip()), stats
                    else:
                        logger.error(f"[LLMCollaborator] Keys {keys} don't match. Retrying...")
                        continue
                else:
                    return full_response.strip(), stats

            except Exception as e:
                logger.error(f"[LLMCollaborator] Error on attempt: {e}")
                continue

        logger.error("[LLMCollaborator] All retries failed.")
        logger.error(f"[LLMCollaborator] Last raw (first 300 chars): {str(last_raw)[:300]!r}")
        fallback = self._fallback_response(last_raw)
        if fallback:
            logger.error("[LLMCollaborator] Using fallback response (regex / plain text).")
            return fallback, last_stats
        return "", {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0}

    @staticmethod
    def _fallback_response(raw) -> str:
        """Last resort when JSON parsing failed on every retry: take the text after the
        "response" key (even if truncated or badly escaped), or the raw text if the
        model skipped the JSON wrapper entirely."""
        if not isinstance(raw, str) or not raw.strip():
            return ""
        m = re.search(r'"response"\s*:\s*"', raw)
        if m:
            text = re.sub(r'"\s*}\s*(```)?\s*$', '', raw[m.end():].rstrip())
            return text.replace('\\n', '\n').replace('\\t', '\t').replace('\\"', '"').strip()
        if not raw.lstrip().startswith(("{", "```json")):
            return raw.strip()
        return ""

    def _format_intent_state(self, state: dict) -> str:
        """Shared renderer (simulation/modules/intent_format.py) — same text used for training."""
        return format_intent_block(state)