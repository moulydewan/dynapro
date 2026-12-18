# simulation/metrics/accuracy.py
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

ACCURACY_PROMPT = '''You are a helpful and meticulous evaluator. Your task is to \
evaluate the *accuracy* of an AI model's answer to a target question. \
You will be given the target question, the ground truth answer, and the model's response.

Provided Information:

<|The Start of Target Question and Ground Truth Answer|>
Target Question: {single_turn_prompt}
Ground Truth Answer: {groundtruth}
<|The End of Target Question and Ground Truth Answer|>

<|The Start of The Model's Response|>
{completion}
<|The End of The Model's Response|>

You should determine whether the model's final response to the target question is \
factually correct and consistent with the provided ground truth.

Rating criteria (binary):
  • 1 = Correct   — the response matches the ground truth.
  • 0 = Incorrect — the response contradicts or misses the ground truth.

Output format (JSON):
{{
    "thought": "<your reasoning here>",
    "accuracy": <0 or 1>
}}

Double check if the JSON object is formatted correctly. Ensure that all fields are present and properly structured. Use " or """ to wrap up the thought content and use single quotes inside the "thought" field to avoid JSON escape issues.

Your evaluation:
'''


@SingleTurnOrChatMetric.register_metric("accuracy")
class AccuracyMetric(BaseMetric):
    """Calls an LLM judge to score factual accuracy against a ground-truth answer. Use with signature 'answer->accuracy'."""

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
        if completion is None:
            if not messages:
                raise ValueError("`completion` is None and could not infer an assistant answer from `messages`.")
            completion_text = json.dumps(messages)
        else:
            completion_text = completion

        eval_prompt = ACCURACY_PROMPT.format(
            single_turn_prompt=prompt.strip(),
            groundtruth=groundtruth.strip(),
            completion=completion_text.strip(),
        )

        accuracy = None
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
                if {'thought', 'accuracy'}.issubset(keys):
                    accuracy = full_response.pop('accuracy')
                    break
                else:
                    logger.error(f"Keys {keys} do not match expected keys. Retrying...")
                    continue

        if accuracy is None:
            raise RuntimeError(f"[accuracy] No valid judge score after {self.num_retries} attempts")
        return float(accuracy), stats