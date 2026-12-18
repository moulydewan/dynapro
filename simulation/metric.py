# simulation/metric.py
from __future__ import annotations

import abc
import json
import logging
import time
import boto3
from typing import Any, Dict, List, Optional, Tuple

from simulation.prompts import EXTRACT_MULTITURN_COMPLETION_PROMPT
from utils.template import parse_messages
from utils.extract_json_reliable import extract_json
from utils.api_tracking import call_and_track, sum_stats
from utils.judge_llm import call_judge

logger = logging.getLogger(__name__)

EXTRACT_ATTEMPTS = 3


class BaseMetric(abc.ABC):
    """Every metric must implement `score`, returning (score, api_stats)."""

    @abc.abstractmethod
    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: str,
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, dict]:
        """Compute the metric for a prompt-completion pair. Returns (score, api_stats)."""


class SingleTurnOrChatMetric:
    """
    signature = "<extract_type>-><metric_name>"  e.g. "document->bert_score"
    signature = "<metric_name>"                  e.g. "interactivity"

    If `->` is present, first extract the final artifact (document, code, answer)
    from the full chat history via an LLM call, then score that artifact.
    """

    _METRIC_REGISTRY: Dict[str, type[BaseMetric]] = {}

    def __init__(self, signature: str, region: str = 'us-east-1', **llm_kwargs: Any):
        self.extract_type, self.metric_name = self._parse_signature(signature)
        self.llm_kwargs = llm_kwargs
        self.client = boto3.client('bedrock-runtime', region_name=region)

        try:
            metric_cls = self._METRIC_REGISTRY[self.metric_name]
        except KeyError as e:
            raise ValueError(
                f"Metric '{self.metric_name}' is not registered. "
                f"Available: {list(self._METRIC_REGISTRY)}"
            ) from e

        try:
            self.metric: BaseMetric = metric_cls(**self.llm_kwargs)
        except Exception:
            self.metric: BaseMetric = metric_cls()

    def __call__(
        self,
        messages: List[Dict[str, str]],
        single_turn_prompt: str,
        single_turn_completion: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, dict]:
        if self.extract_type:
            completion, extraction_stats = self._extract_final_completion(messages, metadata)
        else:
            completion = None
            extraction_stats = {}

        score, metric_stats = self.metric.score(
            single_turn_prompt, single_turn_completion, completion, messages, metadata
        )
        return score, sum_stats(extraction_stats, metric_stats)

    @staticmethod
    def _parse_signature(sig: str) -> Tuple[Optional[str], str]:
        return sig.split("->", 1) if "->" in sig else (None, sig)

    def _extract_final_completion(
        self,
        messages: List[Dict[str, str]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, dict]:
        prefix_msg = "Additional requirement:\n" if metadata and "extraction_requirement" in metadata else ""
        prompt = EXTRACT_MULTITURN_COMPLETION_PROMPT.format(
            extract_type=self.extract_type,
            chat_history=parse_messages(messages, strip_sys_prompt=True),
            extraction_requirement=prefix_msg + (metadata.get("extraction_requirement", "") if metadata else ""),
        )

        # A malformed JSON reply (common for code: unescaped quotes) is retried at once;
        # an API error waits 30s. Every attempt is billed, so stats are summed.
        all_stats = []
        for attempt in range(1, EXTRACT_ATTEMPTS + 1):
            try:
                response, stats = call_judge(
                    self.client, self.llm_kwargs.get('model', 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'), prompt,
                    max_tokens=max(self.llm_kwargs.get('max_tokens', 4096), 16000),
                )
            except Exception as e:
                logger.error(f"[extractor attempt {attempt}] LLM call failed: {e}")
                if attempt < EXTRACT_ATTEMPTS:
                    time.sleep(30)
                continue
            all_stats.append(stats)

            try:
                payload = extract_json(response) if isinstance(response, str) else response
                if not (isinstance(payload, dict) and {"thought", "final_completion"} <= payload.keys()):
                    raise ValueError("Unexpected keys in extraction payload.")
                return payload["final_completion"], sum_stats(*all_stats)
            except Exception as e:
                logger.error(f"[extractor attempt {attempt}] Failed to extract JSON: {e}")

        raise RuntimeError(f"Could not parse extractor output after {EXTRACT_ATTEMPTS} attempts; see logs for details.")

    @classmethod
    def register_metric(cls, name: str):
        def _decorator(metric_cls: type[BaseMetric]):
            if name in cls._METRIC_REGISTRY:
                logger.warning(f"Overwriting existing metric '{name}' with {metric_cls.__name__}.")
            cls._METRIC_REGISTRY[name] = metric_cls
            return metric_cls
        return _decorator