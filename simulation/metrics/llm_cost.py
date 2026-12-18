# simulation/metrics/llm_cost.py
from __future__ import annotations

import json
import logging
import time
import boto3
from typing import Any, Dict, List, Optional, Tuple

from simulation.metric import SingleTurnOrChatMetric, BaseMetric
from utils.extract_json_reliable import extract_json
from utils.api_tracking import call_and_track
from utils.judge_llm import call_judge

logger = logging.getLogger(__name__)

LLM_COST_PROMPT = '''You are a helpful and meticulous conversation evaluator. Your task is to evaluate how much unnecessary interaction burden the AI assistant placed on the user through poor calibration — NOT whether the assistant was helpful or correct.

<|The Start of the Conversation to be Evaluated|>
{chat_history}
<|The End of the Conversation to be Evaluated|>

Score the BURDEN placed on the user, from 0 (no burden, well-calibrated) to 1 (high burden, poorly calibrated). Look specifically for:

- Over-asking: more than two rounds of clarifying questions without clear necessity, or more questions than needed.
- Excessive suggestions: Offering more than two proactive suggestions in a single turn, or offering suggestions that overwhelm the user, distract from the explicit task, or provide little additional value.
- Bad timing: a suggestion or question right when the user is trying to close out the conversation, or before addressing what they explicitly asked for.
- Repetition: raising a need or question that was already resolved earlier in the conversation.
- Repeating a suggestion the user ignored or declined, or rephrasing it.
- Ignoring what the user already said: the user had to correct the assistant's output because it disregarded a stated requirement or information the user provided (for example, a length limit or source text).

The following are NOT burden: the user adding new details or changing their mind over time, up to two relevant and appropriately timed proactive suggestions in a single turn, and the length of the assistant's replies.

Give a float number between 0 and 1, where:
1 = Severe burden: several of the problems above, or one that clearly disrupted the conversation (for example, ignoring that the user is done, or forcing the user to correct output that ignored what they said).

0.5 = Moderate burden: one or more instances of unnecessary interaction that created some friction but did not significantly disrupt the conversation (for example, an avoidable clarification round, repetitive suggestions, or poorly timed proactive interventions).

0 = No burden: the assistant asked only what was necessary, offered relevant and appropriately timed suggestions, followed what the user had already said, and let the conversation close naturally when the user was satisfied.

Output format (JSON):
{{
    "thought": "<What burden, if any, did the assistant place on the user through poor calibration?>",
    "llm_cost": <score>
}}

Double check if the JSON object is formatted correctly. Ensure that all fields are present and properly structured. Use " or """ to wrap up the thought content and use single quotes inside the "thought" field to avoid JSON escape issues.

Your evaluation:
'''


@SingleTurnOrChatMetric.register_metric("llm_cost")
class LLMCostMetric(BaseMetric):
    """LLM judge: interaction-burden score in [0, 1] — high = poorly calibrated / burdensome."""

    def __init__(self, num_retries: int = 10, retry_after: int = 30, region: str = 'us-east-1', **llm_kwargs):
        self.num_retries = num_retries
        self.retry_after = retry_after
        self.llm_kwargs: Dict[str, Any] = {"max_tokens": 1024, **llm_kwargs}
        self.client = boto3.client('bedrock-runtime', region_name=region)

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: Optional[str],
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, dict]:
        if not messages:
            raise ValueError("`messages` must be provided for LLMCostMetric.")

        chat_history = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
        eval_prompt = LLM_COST_PROMPT.format(chat_history=chat_history)

        llm_cost = None
        stats = {}
        for i in range(self.num_retries):
            try:
                full_response, stats = call_judge(
                    self.client, self.llm_kwargs.get('model'), eval_prompt,
                    max_tokens=self.llm_kwargs.get('max_tokens', 1024),
                )
            except Exception as e:
                logger.error(f"[retry={i + 1}] Error during LLM call: {e}")
                time.sleep(self.retry_after)
                continue

            try:
                if isinstance(full_response, str):
                    full_response = extract_json(full_response)
            except Exception as e:
                logger.error(f"Error extracting JSON: {e}")
                continue

            if isinstance(full_response, dict):
                keys = full_response.keys()
                if {'thought', 'llm_cost'}.issubset(keys):
                    llm_cost = full_response.pop('llm_cost')
                    break
                else:
                    logger.error(f"Keys {keys} do not match expected keys. Retrying...")
                    continue

        if llm_cost is None:
            raise RuntimeError(f"[llm_cost] No valid judge score after {self.num_retries} attempts")
        return float(llm_cost), stats