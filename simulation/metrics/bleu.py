# simulation/metrics/bleu.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from nltk.translate.bleu_score import sentence_bleu

from simulation.metric import SingleTurnOrChatMetric, BaseMetric


@SingleTurnOrChatMetric.register_metric("bleu")
class BLEUMetric(BaseMetric):
    """
    Corpus-free sentence-level BLEU. Use with signature 'document->bleu'
    so `completion` is the extracted final document, not raw chat turns.
    """

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: Optional[str],
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, dict]:
        if completion is None:
            raise ValueError("`completion` must not be None for BLEU scoring.")
        return float(sentence_bleu([groundtruth], completion)), {}