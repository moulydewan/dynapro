# utils/judge_llm.py
"""
Shared LLM call for the judges and the extractor.

Routes by model id:
  'claude-*' (e.g. 'claude-haiku-5-5')       → Anthropic API (ANTHROPIC_API_KEY in .env)
  anything else (e.g. 'us.anthropic.claude-…') → Bedrock invoke_model (unchanged path)
No temperature is sent: the Anthropic API rejects sampling params.
"""
import json
import time

import anthropic

from utils.api_tracking import call_and_track

_anthropic_client = None


def _get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    return _anthropic_client


def call_judge(bedrock_client, model: str, prompt: str, max_tokens: int = 1024, effort: str = "medium"):
    """Returns (text, stats) with stats = {input_tokens, output_tokens, time_s}."""
    if model.startswith("claude-"):
        t0 = time.monotonic()
        resp = _get_anthropic_client().messages.create(
            model=model,
            max_tokens=max(max_tokens, 8000),  # thinking tokens count toward max_tokens
            output_config={"effort": effort},
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"Judge refused: {resp.stop_details}")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        stats = {
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "time_s": time.monotonic() - t0,
        }
        return text, stats

    body, stats = call_and_track(lambda: bedrock_client.invoke_model(
        modelId=model,
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }),
    ))
    text = next((b["text"] for b in body["content"] if b.get("type") == "text"), "")
    return text, stats
