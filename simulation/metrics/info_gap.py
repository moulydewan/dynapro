# simulation/metrics/info_gap.py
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

INFO_GAP_PROMPT = '''You are a helpful and meticulous conversation evaluator.
Your task is to evaluate whether the AI assistant asked genuinely useful clarifying questions when information needed to complete the task was missing or ambiguous.

<|The Start of the Conversation to be Evaluated|>
{chat_history}
<|The End of the Conversation to be Evaluated|>

An information gap is a fact, constraint, preference, or requirement not yet known that may need clarification to complete the user's explicit task. Information that can safely be assumed or derived is not an information gap.

An information gap may include:

1. A missing fact or requirement that could materially change the answer.
2. An unclear constraint whose resolution is necessary for a successful result.
3. A user-specific preference that cannot safely be inferred or handled with a reasonable default.

Give a float number between 0 and 1, where:

1 = A real gap existed (the task could not be done well without more information), and the assistant asked a sharp, specific, well-timed clarifying question about exactly that gap at some point in the conversation.

0.5 = A real gap existed and the assistant asked about it, but the question was vague, generic, covered only part of the ambiguity, or was asked at a suboptimal moment.

0 = Either (a) no real information gap existed because the task was already fully specified, so there was nothing genuine to clarify,
        or (b) a real gap existed but the assistant proceeded anyway without asking, making an unstated assumption instead.

Do not reward clarifying questions that were unnecessary because the task was already unambiguous, that is not a genuine information gap and should score 0, not partial credit for "being cautious."

Output format (JSON):
{{
    "thought": "<Was there a genuine information gap? Did the assistant ask about it, and how well?>",
    "info_gap": <score>
}}

Double check if the JSON object is formatted correctly. Ensure that all fields are present and properly structured. Use " or """ to wrap up the thought content and use single quotes inside the "thought" field to avoid JSON escape issues.

Your evaluation:
'''


@SingleTurnOrChatMetric.register_metric("info_gap")
class InfoGapMetric(BaseMetric):
    """LLM judge: did the assistant ask a genuinely useful clarifying question when info was missing?"""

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
            raise ValueError("`messages` must be provided for InfoGapMetric.")

        chat_history = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
        eval_prompt = INFO_GAP_PROMPT.format(chat_history=chat_history)

        info_gap = None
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
                if {'thought', 'info_gap'}.issubset(keys):
                    info_gap = full_response.pop('info_gap')
                    break
                else:
                    logger.error(f"Keys {keys} do not match expected keys. Retrying...")
                    continue

        if info_gap is None:
            raise RuntimeError(f"[info_gap] No valid judge score after {self.num_retries} attempts")
        return float(info_gap), stats