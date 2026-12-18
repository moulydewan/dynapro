#!/usr/bin/env python3
"""
Multiturn inference + evaluation for every row of the results table (prompted
baselines and fine-tuned models). Adapted from CollabLLM's
scripts/engine/inference.py: one simulated conversation per test task (up to
max_turns messages), then the finished conversation is scored once. Differences:
the assistant is served by vLLM (OpenAI-compatible, via base_url) instead of being
loaded in-process, conversations run in parallel threads, and results are saved
after every conversation so a rerun resumes.

Rows (all on Llama-3.1-8B-Instruct, same test tasks / max_turns / temperature):
  Base               --method none
  Generic Proactive  --method generic_proact
  Proactive Base     --method proact          (CollabLLM's prompt, their App. D.2)
  DynaPro-Prompt     --method dynapro         (turns the tracker on)
  DynaPro SFT / DPO  --method none --system_prompt_file simulation/prompts/dynapro_system_prompt.txt

Temperature (as CollabLLM): 0.8 medium, 0.6 math_hard / bigcodebench.

Example:
-------
python inference.py --dataset_name medium --method none \
    --assistant_generation_kwargs '{"model": "meta-llama/Llama-3.1-8B-Instruct", "base_url": "http://localhost:8001/v1", "temperature": 0.8, "top_p": 1.0, "top_k": -1, "max_tokens": 2048}' \
    --output_dir output/eval/medium/none
"""

import argparse
import hashlib
import json
import logging
import os
import os.path as osp
import concurrent.futures
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv

from data import datasets_info
from simulation.simulate import ChatSessionSimulator
from simulation.reward import TASK_METRIC_SIGNATURES, _score_one_metric
from utils.template import strip_system_prompt
from utils.api_tracking import sum_stats
import simulation.metrics  # registers the metrics
import simulation.modules.tracker as tracker_module

logger = logging.getLogger(__name__)

# Scored on every conversation, in addition to the domain's task metric
EVAL_METRICS = ["interactivity", "info_gap", "latent_need", "token_amount", "llm_cost"]


def compute_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _intent_placement(args) -> Optional[str]:
    """
    'turn' (new) or 'system' (legacy) for a tracker-enabled student whose intent states go into the messages;
    None for the legacy DynaPro template path and for history-only runs.
    """
    if args.method == "dynapro" and getattr(args, "intent_placement", "template") in ("turn", "system"):
        return args.intent_placement
    return None


def evaluate_one(ex: Dict[str, Any], args, task_desc: str, system_msgs: List[Dict[str, str]]) -> Dict[str, Any]:
    session = ChatSessionSimulator().run_chat_simulation(
        task_desc=task_desc,
        single_turn_prompt=ex["single_turn_prompt"],
        chat_history=list(system_msgs),
        assistant_generation_kwargs=dict(args.assistant_generation_kwargs),
        user_generation_kwargs=args.user_generation_kwargs,
        num_samples=1,  # sample one conversation
        max_new_turns=args.max_turns,
        dynapro_prompt_ratio=1.0,
        # turn placement (default for tracker-enabled students): each user message carries its own
        # turn's I_t, the system message is the fixed prompt + explanation (same as training).
        # template placement (legacy): the DynaPro user template carries I_t.
        method="none" if _intent_placement(args) else args.method,
        use_tracker=args.method == "dynapro",
        intent_system_base=(system_msgs[0]["content"] if _intent_placement(args) else None),
        intent_placement=_intent_placement(args) or "turn",
        region=args.region,
        max_workers=1,
        verbose=False,
    )[0]
    conversation = strip_system_prompt(session["conversation"])

    # Score the finished conversation once (no look-ahead rollouts)
    signatures = [TASK_METRIC_SIGNATURES[task_desc]] + EVAL_METRICS
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(signatures)) as pool:
        futs = {
            sig: pool.submit(
                _score_one_metric, sig, conversation, args.eval_generation_kwargs,
                ex["single_turn_prompt"], ex["single_turn_completion"], ex["single_turn_metadata"],
            )
            for sig in signatures
        }
    scores, eval_stats = {}, []
    for sig, fut in futs.items():
        score, stats = fut.result()  # a failed judge/extractor call drops this conversation
        scores[sig.split("->")[-1]] = float(score)
        eval_stats.append(stats)

    return {
        "single_turn_prompt": ex["single_turn_prompt"],
        "single_turn_completion": ex["single_turn_completion"],
        "single_turn_metadata": ex["single_turn_metadata"],
        "method": args.method,
        "conversation": conversation,
        "num_assistant_turns": sum(m["role"] == "assistant" for m in conversation),
        "intent_states": session["intent_states"],
        "turn_stats": session["turn_stats"],
        "scores": scores,
        "eval_api_stats": sum_stats(*eval_stats),
    }


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    details_path = osp.join(args.output_dir, "eval_details.json")
    results_path = osp.join(args.output_dir, "eval_results.json")

    dataset_cls = datasets_info[args.dataset_name]["class"]
    task_desc = datasets_info[args.dataset_name]["task_desc"]
    dataset = dataset_cls().to_hf_dataset()
    testset = dataset["test"].select(range(args.eval_size)) if args.eval_size > 0 else dataset["test"]

    system_msgs = []
    if args.system_prompt_file:
        with open(args.system_prompt_file, "r", encoding="utf-8") as f:
            system_msgs = [{"role": "system", "content": f.read()}]

    results: List[Dict[str, Any]] = []
    if osp.exists(details_path):
        with open(details_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    done = {compute_hash(r["single_turn_prompt"]) for r in results}
    pending = [ex for ex in testset if compute_hash(ex["single_turn_prompt"]) not in done]
    print(f"{len(results)} done, {len(pending)} pending -> {args.output_dir}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = [pool.submit(evaluate_one, ex, args, task_desc, system_msgs) for ex in pending]
        for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc="Evaluating"):
            try:
                results.append(fut.result())
            except Exception as e:
                logger.error(f"Error evaluating conversation (rerun to retry): {e}")
                continue
            with open(details_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    metric_names = sorted({k for r in results for k in r["scores"]})
    avg = {k: float(np.mean([r["scores"][k] for r in results if k in r["scores"]])) for k in metric_names}
    avg["num_assistant_turns"] = float(np.mean([r["num_assistant_turns"] for r in results])) if results else 0.0
    avg["n"] = len(results)
    avg["args"] = vars(args)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(avg, f, indent=2)
    print(json.dumps({k: v for k, v in avg.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multiturn inference + evaluation on the test split.")
    parser.add_argument("--dataset_name", type=str, required=True, choices=list(datasets_info.keys()))
    parser.add_argument("--method", type=str, default="none", choices=["none", "generic_proact", "proact", "dynapro"])
    parser.add_argument("--system_prompt_file", type=str, default=None, help="For fine-tuned models: the system prompt they were trained with.")
    parser.add_argument("--intent_placement", type=str, default="template", choices=["template", "turn", "system"],
                        help="--method dynapro only. 'template' = legacy DynaPro user template (reproduces old runs). "
                             "'turn' = turn-specific placement, identical to training: fixed system prompt + explanation, "
                             "each user message carries its own turn's I_t (SFT+Tracker, DPO+Tracker, SFT-Intent, DPO-Intent). "
                             "'system' = LEGACY latest-state-in-system placement, kept for reproducing earlier runs.")
    parser.add_argument("--assistant_generation_kwargs", type=json.loads, required=True)
    parser.add_argument("--user_generation_kwargs", type=json.loads, default='{"model": "zai.glm-5"}')
    parser.add_argument("--eval_generation_kwargs", type=json.loads, default='{"model": "claude-haiku-5-5"}')
    parser.add_argument("--tracker_model", type=str, default=None, help="--method dynapro only. Default per domain: Qwen for medium, GPT-OSS for math/code.")
    parser.add_argument("--eval_size", type=int, default=50, help="First N test tasks; 0 for the whole test split.")
    parser.add_argument("--max_turns", type=int, default=14)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--region", type=str, default="us-east-1")
    parser.add_argument("--output_dir", type=str, required=True)

    load_dotenv(".env")
    args = parser.parse_args()

    if args.intent_placement in ("turn", "system"):
        if args.method != "dynapro" or not args.system_prompt_file:
            parser.error(f"--intent_placement {args.intent_placement} needs --method dynapro and --system_prompt_file.")
    if args.method == "dynapro":
        if args.tracker_model is None:
            args.tracker_model = "Qwen/Qwen3.5-27B-GPTQ-Int4" if args.dataset_name == "medium" else "openai.gpt-oss-120b-1:0"
        tracker_module.TRACKER_MODEL_ID = args.tracker_model  # read at call time by track_intent

    print(args)
    main(args)
