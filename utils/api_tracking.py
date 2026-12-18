# # utils/api_tracking.py
# """
# Lightweight token + latency tracking for Bedrock calls.

# Each Bedrock-calling function returns (parsed_body, stats) where stats is
# {"input_tokens": int, "output_tokens": int, "time_s": float}. Callers that
# fan out to parallel calls sum stats after collecting results in the main
# thread via as_completed()/pool context exit — safe because that summation
# never happens inside a worker thread, only after futures resolve.
# """
# import json
# import time


# def call_and_track(invoke_fn, *, is_openai_format: bool = False):
#     """
#     Times a Bedrock invoke_model call and extracts token usage.

#     Args:
#         invoke_fn: zero-arg callable that performs client.invoke_model(...)
#                    and returns the raw boto3 response.
#         is_openai_format: True for OpenAI-style responses (the tracker's
#                            gpt-oss model), False for Anthropic Messages API
#                            responses (LLMCollaborator, UserSimulator, judges).

#     Returns:
#         (parsed_body: dict, stats: dict)
#     """
#     t0 = time.monotonic()
#     response_raw = invoke_fn()
#     elapsed = time.monotonic() - t0

#     body = json.loads(response_raw['body'].read())
#     usage = body.get('usage', {})

#     if is_openai_format:
#         input_tokens = usage.get('prompt_tokens', 0)
#         output_tokens = usage.get('completion_tokens', 0)
#     else:
#         input_tokens = usage.get('input_tokens', 0)
#         output_tokens = usage.get('output_tokens', 0)

#     stats = {"input_tokens": input_tokens, "output_tokens": output_tokens, "time_s": elapsed}
#     return body, stats


# def sum_stats(*stats_list) -> dict:
#     """Sum any number of stats dicts (or None) into one total."""
#     total = {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0}
#     for s in stats_list:
#         if not s:
#             continue
#         total["input_tokens"] += s.get("input_tokens", 0)
#         total["output_tokens"] += s.get("output_tokens", 0)
#         total["time_s"] += s.get("time_s", 0.0)
#     return total



# utils/api_tracking.py
"""
Lightweight token + latency tracking for Bedrock calls.

Each Bedrock-calling function returns (parsed_body, stats) where stats is
{"input_tokens": int, "output_tokens": int, "time_s": float}. Callers that
fan out to parallel calls sum stats after collecting results in the main
thread via as_completed()/pool context exit — safe because that summation
never happens inside a worker thread, only after futures resolve.
"""
import json
import time


def call_and_track(invoke_fn, *, is_openai_format: bool = False):
    """
    Times a Bedrock invoke_model call and extracts token usage.

    Args:
        invoke_fn: zero-arg callable that performs client.invoke_model(...)
                   and returns the raw boto3 response.
        is_openai_format: True for OpenAI-style responses (the tracker's
                           gpt-oss model), False for Anthropic Messages API
                           responses (LLMCollaborator, UserSimulator, judges).

    Returns:
        (parsed_body: dict, stats: dict)
    """
    t0 = time.monotonic()
    response_raw = invoke_fn()
    elapsed = time.monotonic() - t0

    body = json.loads(response_raw['body'].read())
    usage = body.get('usage', {})

    if is_openai_format:
        input_tokens = usage.get('prompt_tokens', 0)
        output_tokens = usage.get('completion_tokens', 0)
    else:
        input_tokens = usage.get('input_tokens', 0)
        output_tokens = usage.get('output_tokens', 0)

    stats = {"input_tokens": input_tokens, "output_tokens": output_tokens, "time_s": elapsed}
    return body, stats


def call_and_track_converse(invoke_fn) -> tuple[dict, dict]:
    """
    Times a Bedrock Converse API call and extracts token usage.

    Args:
        invoke_fn: zero-arg callable that performs client.converse(...)
                   and returns the raw boto3 response. Converse gives a
                   unified response shape across providers (Anthropic,
                   Meta Llama, etc.) — no is_openai_format branch needed.

    Returns:
        (response: dict, stats: dict)
    """
    t0 = time.monotonic()
    response = invoke_fn()
    elapsed = time.monotonic() - t0

    usage = response.get("usage", {})
    stats = {
        "input_tokens": usage.get("inputTokens", 0),
        "output_tokens": usage.get("outputTokens", 0),
        "time_s": elapsed,
    }
    return response, stats


def tag_stats(stats, role: str) -> dict:
    """Label a single call's stats with its role (user/assistant/tracker/judge) for per-model cost."""
    if not stats:
        return stats
    return {**stats, "by_role": {role: {k: stats.get(k, 0) for k in ("input_tokens", "output_tokens", "time_s")}}}


def sum_stats(*stats_list) -> dict:
    """Sum any number of stats dicts (or None) into one total, merging per-role breakdowns."""
    total = {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0, "by_role": {}}
    for s in stats_list:
        if not s:
            continue
        total["input_tokens"] += s.get("input_tokens", 0)
        total["output_tokens"] += s.get("output_tokens", 0)
        total["time_s"] += s.get("time_s", 0.0)
        for role, r in (s.get("by_role") or {}).items():
            acc = total["by_role"].setdefault(role, {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0})
            for k in acc:
                acc[k] += r.get(k, 0)
    return total