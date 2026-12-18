# check_bedrock_key.py
"""
Check which Bedrock models the AWS_BEARER_TOKEN_BEDROCK key can call.
A Bedrock API key only works for model calls (no list/sts), so the model list
is the one from the earlier sandbox probe (2026-10-09).

Usage: python check_bedrock_key.py
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import boto3
from dotenv import load_dotenv

load_dotenv(".env")
assert os.environ.get("AWS_BEARER_TOKEN_BEDROCK"), "AWS_BEARER_TOKEN_BEDROCK is not set"

REGION = "us-east-1"

MODEL_IDS = [
    # ── OK with SSO role on 2026-10-09 ──
    "ai21.jamba-1-5-large-v1:0", "ai21.jamba-1-5-mini-v1:0",
    "amazon.nova-lite-v1:0", "amazon.nova-micro-v1:0", "amazon.nova-pro-v1:0",
    "deepseek.v3.2", "us.deepseek.r1-v1:0",
    "google.gemma-3-12b-it", "google.gemma-3-27b-it", "google.gemma-3-4b-it",
    "meta.llama3-70b-instruct-v1:0", "meta.llama3-8b-instruct-v1:0",
    "us.meta.llama3-1-70b-instruct-v1:0", "us.meta.llama3-1-8b-instruct-v1:0",
    "us.meta.llama3-3-70b-instruct-v1:0",
    "us.meta.llama4-maverick-17b-instruct-v1:0", "us.meta.llama4-scout-17b-instruct-v1:0",
    "minimax.minimax-m2", "minimax.minimax-m2.1", "minimax.minimax-m2.5",
    "mistral.devstral-2-123b", "mistral.magistral-small-2509",
    "mistral.ministral-3-14b-instruct", "mistral.ministral-3-3b-instruct", "mistral.ministral-3-8b-instruct",
    "mistral.mistral-7b-instruct-v0:2", "mistral.mistral-large-2402-v1:0",
    "mistral.mistral-large-3-675b-instruct", "mistral.mistral-small-2402-v1:0",
    "mistral.mixtral-8x7b-instruct-v0:1", "us.mistral.pixtral-large-2502-v1:0",
    "moonshot.kimi-k2-thinking", "moonshotai.kimi-k2.5", "us.moonshotai.kimi-k3",
    "nvidia.nemotron-nano-12b-v2", "nvidia.nemotron-nano-3-30b",
    "nvidia.nemotron-nano-9b-v2", "nvidia.nemotron-super-3-120b",
    "openai.gpt-oss-120b-1:0", "openai.gpt-oss-20b-1:0",
    "openai.gpt-oss-safeguard-120b", "openai.gpt-oss-safeguard-20b",
    "qwen.qwen3-32b-v1:0", "qwen.qwen3-coder-30b-a3b-v1:0", "qwen.qwen3-coder-next",
    "qwen.qwen3-next-80b-a3b", "qwen.qwen3-vl-235b-a22b",
    "us.amazon.nova-2-lite-v1:0", "us.amazon.nova-lite-v1:0",
    "us.amazon.nova-micro-v1:0", "us.amazon.nova-pro-v1:0",
    "us.anthropic.claude-opus-4-1-20250805-v1:0", "us.anthropic.claude-opus-4-5-20251101-v1:0",
    "us.anthropic.claude-opus-4-6-v1", "us.anthropic.claude-sonnet-4-20250514-v1:0",
    "us.writer.palmyra-x4-v1:0", "us.writer.palmyra-x5-v1:0", "writer.palmyra-vision-7b",
    "zai.glm-4.7", "zai.glm-4.7-flash", "zai.glm-5",
    # ── BLOCKED with SSO role on 2026-10-09 (check if the key differs) ──
    "us.anthropic.claude-fable-5", "us.anthropic.claude-fable-5-1",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0", "us.anthropic.claude-haiku-5-5",
    "us.anthropic.claude-opus-4-7", "us.anthropic.claude-opus-4-8",
    "us.anthropic.claude-opus-5", "us.anthropic.claude-opus-5-5",
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0", "us.anthropic.claude-sonnet-4-6",
    "us.anthropic.claude-sonnet-5", "us.anthropic.claude-sonnet-5-5",
    "us.openai.gpt-5.4", "us.openai.gpt-5.5", "us.openai.gpt-5.6-luna",
    "us.openai.gpt-5.6-sol", "us.openai.gpt-5.6-terra",
    "us.openai.gpt-6-astra", "us.openai.gpt-6-luna", "us.openai.gpt-6-sol", "us.openai.gpt-6.1-sol",
    "us.xai.grok-4.6", "us.xai.grok-4.7", "us.zai.glm-5.3",
]

runtime = boto3.client("bedrock-runtime", region_name=REGION)


def probe(model_id: str) -> tuple[str, str, str]:
    try:
        runtime.converse(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": "Say OK"}]}],
            inferenceConfig={"maxTokens": 20},
        )
        return "OK", model_id, ""
    except Exception as e:
        code = getattr(e, "response", {}).get("Error", {}).get("Code", type(e).__name__)
        return ("BLOCKED" if code == "AccessDeniedException" else "OTHER"), model_id, code


with ThreadPoolExecutor(max_workers=8) as pool:
    results = sorted(pool.map(probe, MODEL_IDS))

print(f"Bedrock API key   Region: {REGION}   Models tested: {len(results)}\n")
for status in ["OK", "BLOCKED", "OTHER"]:
    group = [r for r in results if r[0] == status]
    print(f"── {status} ({len(group)}) " + "─" * 40)
    for _, model_id, code in group:
        print(f"  {model_id}" + (f"   [{code}]" if code else ""))
    print()