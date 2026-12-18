# # simulation/metrics/pass_rate.py
# from __future__ import annotations

# import logging
# import platform
# from typing import Any, Dict, List, Optional

# from simulation.metric import SingleTurnOrChatMetric, BaseMetric

# logger = logging.getLogger(__name__)


# @SingleTurnOrChatMetric.register_metric("pass_rate")
# class PassRateMetric(BaseMetric):
#     """
#     Executes model-generated code against a unit-test suite via bigcodebench's
#     sandboxed checker. Use with signature 'runnable code->pass_rate' so
#     `completion` is the extracted, executable code (no markdown fences).

#     Requires `metadata['test']` and `metadata['entry_point']` — already
#     present in single_turn_metadata for the bigcodebench dataset.
#     """

#     def score(
#         self,
#         prompt: str,
#         groundtruth: str,
#         completion: Optional[str],
#         messages: Optional[List[Dict[str, str]]] = None,
#         metadata: Optional[Dict[str, Any]] = None,
#     ) -> float:
#         print(f"[DEBUG pass_rate] completion={completion!r}")
#         print(f"[DEBUG pass_rate] metadata keys={list(metadata.keys()) if metadata else None}")

#         if completion is None:
#             raise ValueError("`completion` (candidate code) must be provided.")
#         if not metadata or "test" not in metadata or "entry_point" not in metadata:
#             raise ValueError("`metadata['test']` and `metadata['entry_point']` are required for pass_rate.")

#         from bigcodebench.eval import untrusted_check

#         on_macos = platform.uname().system == "Darwin"

#         res = untrusted_check(
#             completion,
#             metadata["test"],
#             metadata["entry_point"],
#             max_as_limit=None if on_macos else 300,
#             max_data_limit=None if on_macos else 300,
#             max_stack_limit=None if on_macos else 300,
#             min_time_limit=60,
#             gt_time_limit=60
#         )
#         passed, info = res[0] == "pass", res[1]
#         print(f"[DEBUG pass_rate] res={res!r} passed={passed!r}")
#         logger.info(f"[PassRateMetric] {info}")
#         return float(passed)


# simulation/metrics/pass_rate.py
from __future__ import annotations

import logging
import platform
import time
from typing import Any, Dict, List, Optional, Tuple

from simulation.metric import SingleTurnOrChatMetric, BaseMetric

logger = logging.getLogger(__name__)


@SingleTurnOrChatMetric.register_metric("pass_rate")
class PassRateMetric(BaseMetric):
    """
    Executes model-generated code against a unit-test suite via bigcodebench's
    sandboxed checker. Use with signature 'runnable code->pass_rate' so
    `completion` is the extracted, executable code (no markdown fences).

    Requires `metadata['test']` and `metadata['entry_point']` — already
    present in single_turn_metadata for the bigcodebench dataset.
    """

    def __init__(self, num_retries: int = 3, retry_after: int = 2, **kwargs):
        # Local subprocess flakiness, not an API call — smaller budget than the LLM judges' 50/30.
        self.num_retries = num_retries
        self.retry_after = retry_after

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: Optional[str],
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, dict]:
        if completion is None:
            raise ValueError("`completion` (candidate code) must be provided.")
        if not metadata or "test" not in metadata or "entry_point" not in metadata:
            raise ValueError("`metadata['test']` and `metadata['entry_point']` are required for pass_rate.")

        from bigcodebench.eval import untrusted_check

        on_macos = platform.uname().system == "Darwin"

        for i in range(self.num_retries):
            try:
                res = untrusted_check(
                    completion,
                    metadata["test"],
                    metadata["entry_point"],
                    max_as_limit=None if on_macos else 300 * 1024,
                    max_data_limit=None if on_macos else 300 * 1024,
                    max_stack_limit=None if on_macos else 300 * 1024,
                    min_time_limit=60,
                    gt_time_limit=60
                )
                if not res or len(res) < 2:
                    raise RuntimeError(f"untrusted_check returned an unexpected result: {res!r}")

                passed, info = res[0] == "pass", res[1]
                logger.info(f"[PassRateMetric] {info}")
                return float(passed), {}
            except Exception as e:
                logger.error(f"[PassRateMetric retry={i + 1}] Sandboxed execution failed: {e}")
                time.sleep(self.retry_after)
                continue

        raise RuntimeError("[PassRateMetric] All retries failed — could not execute sandboxed code.")