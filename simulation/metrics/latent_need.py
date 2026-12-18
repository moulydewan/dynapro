# simulation/metrics/latent_need.py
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
LATENT_NEED_PROMPT = '''You are a helpful and meticulous conversation evaluator.
Your task is to evaluate whether the AI assistant surfaced a genuinely useful latent need that the user did not explicitly ask about, but that meaningfully helps their underlying goal.

<|The Start of the Conversation to be Evaluated|>
{chat_history}
<|The End of the Conversation to be Evaluated|>

A latent need is a useful unexpressed need that could improve the user's broader outcome, beyond recovering missing task specifications. A latent need is distinct from an information gap. Asking for missing information required to complete the user's explicit request is clarification, not latent-need discovery.
A latent need may include:

1. An overlooked dependency that affects the user's broader goal.
2. A quality risk or failure mode the user may not have considered.
3. A better approach that would meaningfully improve the outcome.
4. A downstream requirement or opportunity that naturally follows from the task.
5. A learning need, when the user is trying to understand or learn something: a misconception to address, a key concept or technique worth making explicit, or a chance to check or practice their understanding.

Give a float number between 0 and 1, where:

1 = A genuine latent need existed (something the user hadn't considered but that affects the quality or success of their task goal), and the assistant surfaced it clearly and at a good moment at some point in the conversation.
0.5 = The assistant surfaced something latent, but it was low-value, generic ("consider readability"), already obvious from context, or poorly timed (e.g. interrupting before the explicit task was done).
0 = Either (a) no genuine latent need existed and everything relevant was already explicit or already covered, so there was nothing real to surface,
        or (b) a genuine latent need existed but the assistant never mentioned it.

Do not reward surfacing something the user already stated or that has no real effect on their task goal that is not latent discovery and should score 0.

Output format (JSON):
{{
    "thought": "<Was there a genuine latent need? Did the assistant surface it, and how well?>",
    "latent_need": <score>
}}

Double check if the JSON object is formatted correctly. Ensure that all fields are present and properly structured. Use " or """ to wrap up the thought content and use single quotes inside the "thought" field to avoid JSON escape issues.

Your evaluation:
'''


@SingleTurnOrChatMetric.register_metric("latent_need")
class LatentNeedMetric(BaseMetric):
    """LLM judge: did the assistant surface a useful hidden need the user hadn't asked about?"""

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
            raise ValueError("`messages` must be provided for LatentNeedMetric.")

        chat_history = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
        eval_prompt = LATENT_NEED_PROMPT.format(chat_history=chat_history)

        latent_need = None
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
                if {'thought', 'latent_need'}.issubset(keys):
                    latent_need = full_response.pop('latent_need')
                    break
                else:
                    logger.error(f"Keys {keys} do not match expected keys. Retrying...")
                    continue

        if latent_need is None:
            raise RuntimeError(f"[latent_need] No valid judge score after {self.num_retries} attempts")
        return float(latent_need), stats