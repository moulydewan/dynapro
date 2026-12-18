# simulation/metrics/rm_score.py
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from simulation.metric import SingleTurnOrChatMetric, BaseMetric

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _load_reward_model(model_name: str, device: str, dtype: str, **hf_kwargs):
    logger.info(f"Loading reward model {model_name}...")
    torch_dtype = getattr(torch, dtype)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, torch_dtype=torch_dtype, device_map=device, **hf_kwargs,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model.eval(), tokenizer


@SingleTurnOrChatMetric.register_metric("rm_score")
class RewardModelMetric(BaseMetric):
    """
    Scalar reward from a local HF sequence-classification reward model,
    scored directly on the full chat (no extractor needed).
    """

    def __init__(self, model_name: str, device: str = "cuda:0", dtype: str = "bfloat16", **hf_kwargs):
        self.model, self.tokenizer = _load_reward_model(model_name, device, dtype, **hf_kwargs)

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: Optional[str],
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, dict]:
        if messages is None:
            raise ValueError("`messages` must be provided for rm_score.")

        input_ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            score = self.model(input_ids).logits[0][0].item()
        return float(score), {}