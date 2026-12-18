# build_dataset.py
"""
Generate DynaPro synthetic multi-turn conversations for a single-turn dataset,
save incrementally to JSON, and optionally push a flattened SFT/DPO-ready
version to the HF Hub.

Example usage:
-------
python build_dataset.py --dataset_name medium --train_size 200 --push_to_hub
python build_dataset.py --dataset_name math_hard --train_size 100 --push_to_hub
python build_dataset.py --dataset_name bigcodebench --train_size 200 --push_to_hub
"""

import argparse
import hashlib
import json
import os
import os.path as osp
import warnings
import concurrent.futures
from typing import List, Dict, Any

from tqdm import tqdm
from dotenv import load_dotenv

from data.multiturn import MultiturnDataset
from simulation.synthetic import generate_multiturn_dataset
from data import datasets_info


def compute_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def data_engine(args):
    dataset_cls = datasets_info[args.dataset_name]["class"]
    task_desc = datasets_info[args.dataset_name]["task_desc"]
    dataset = dataset_cls().to_hf_dataset()
    train = (
        dataset["train"].select(range(args.train_size))
        if args.train_size > 0
        else dataset["train"]
    )

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = osp.join(args.output_dir, f"{args.dataset_name}_multiturn{args.output_suffix}.json")

    data_list: List[Dict[str, Any]] = []
    seen_prompt_hashes = set()

    if osp.exists(output_path):
        if args.resume:
            with open(output_path, "r", encoding="utf-8") as f:
                data_list = json.load(f)
            seen_prompt_hashes = {
                compute_hash(ex["single_turn_prompt"]) for ex in data_list
            }
        else:
            warnings.warn(
                "Output file already exists. Use --resume to continue from the last saved state.",
                UserWarning,
            )
            return

    pending_examples = [
        ex for ex in train
        if compute_hash(ex["single_turn_prompt"]) not in seen_prompt_hashes
    ]

    if not pending_examples:
        print("No new examples to generate (all seen).")
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_gen_workers) as executor:
        future_to_hash = {}
        for example in pending_examples:
            prompt_hash = compute_hash(example["single_turn_prompt"])

            future = executor.submit(
                generate_multiturn_dataset,
                task_desc=task_desc,
                single_turn_prompt=example["single_turn_prompt"],
                single_turn_completion=example["single_turn_completion"],
                single_turn_metadata=example["single_turn_metadata"],
                user_generation_kwargs=args.user_generation_kwargs,
                assistant_generation_kwargs=args.assistant_generation_kwargs,
                reward_generation_kwargs=args.reward_generation_kwargs,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
                lam=args.lam,
                method=args.method,
                region=args.region,
                dynapro_prompt_ratio=args.dynapro_prompt_ratio,
                num_candidate_responses=args.num_candidate_responses,
                max_total_turns=args.max_total_turns,
                max_new_turns=args.max_new_turns,
                num_samples=args.num_samples,
                max_workers=min(args.num_samples, 4),
                max_metric_workers=args.max_metric_workers,
            )
            future_to_hash[future] = prompt_hash

        for future in tqdm(
            concurrent.futures.as_completed(future_to_hash),
            total=len(future_to_hash),
            desc="Generating multi-turn conversations",
        ):
            prompt_hash = future_to_hash[future]
            try:
                multiturn_data = future.result()
            except Exception as e:
                print(f"Error generating for prompt {prompt_hash}: {e}")
                continue

            if multiturn_data is None:
                continue

            data_list.append(multiturn_data)
            seen_prompt_hashes.add(prompt_hash)

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data_list, f, indent=2)

            if args.push_to_hub:
                MultiturnDataset(data_list).push_to_hub(
                    repo_id=f"{args.hf_entity}/dynapro-multiturn-{args.dataset_name}"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate DynaPro multi-turn synthetic conversations.")

    parser.add_argument("--dataset_name", type=str, required=True, choices=list(datasets_info.keys()))
    parser.add_argument(
        "--user_generation_kwargs", type=json.loads,
        default='{"model": "zai.glm-5"}',
    )
    parser.add_argument(
        "--assistant_generation_kwargs", type=json.loads,
        default='{"model": "Qwen/Qwen3.5-27B-GPTQ-Int4", "temperature": 0.9, "max_tokens": 4096}',
    )
    parser.add_argument(
        "--reward_generation_kwargs", type=json.loads,
        default='{"model": "claude-haiku-5-5"}',  # Anthropic API (ANTHROPIC_API_KEY); a Bedrock id still routes to Bedrock
    )
    parser.add_argument("--alpha", type=float, default=1.0, help="Task completion weight.")
    parser.add_argument("--beta", type=float, default=0.5, help="Proactivity weight.")
    parser.add_argument("--gamma", type=float, default=0.5, help="Cost penalty weight.")
    parser.add_argument("--lam", type=float, default=None, help="Token-amount scaling inside cost term. Default per domain: 0.2 medium, 1.0 otherwise (x gamma 0.5 = collabllm's 0.1 / 0.5).")
    parser.add_argument("--tracker_model", type=str, default=None, help="Default per domain: Qwen for medium, GPT-OSS for math/code.")
    parser.add_argument("--method", type=str, default="dynapro", choices=["dynapro", "generic_proact", "none"])
    parser.add_argument("--region", type=str, default="us-east-1")
    parser.add_argument("--dynapro_prompt_ratio", type=float, default=0.67, help="0 for none, 1 for method, 0~1 for mixed. 0.67 with 3 candidates = 2 dynapro + 1 none.")
    parser.add_argument("--num_candidate_responses", type=int, default=3)
    parser.add_argument("--max_total_turns", type=int, default=14)
    parser.add_argument("--max_new_turns", type=int, default=4)
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--train_size", type=int, default=100)
    parser.add_argument("--max_metric_workers", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="output/multiturn")
    parser.add_argument("--output_suffix", type=str, default="", help="Appended to the output filename, e.g. '_2'.")
    parser.add_argument("--push_to_hub", action="store_true", help="Push flattened dataset to HF Hub incrementally.")
    parser.add_argument("--hf_entity", type=str, default="moulydewan", help="Required if --push_to_hub is set.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max_gen_workers", type=int, default=8, help="Thread pool size for parallel conversation generation.")

    load_dotenv(".env")

    args = parser.parse_args()
    if args.push_to_hub and not args.hf_entity:
        parser.error("--hf_entity is required when --push_to_hub is set.")

    # Per-domain defaults (override with --lam / --tracker_model)
    if args.lam is None:
        # gamma (0.5) multiplies lam, so these give collabllm's effective token weights: 0.1 medium, 0.5 math/code
        args.lam = 0.2 if args.dataset_name == "medium" else 1.0
    if args.tracker_model is None:
        args.tracker_model = "Qwen/Qwen3.5-27B-GPTQ-Int4" if args.dataset_name == "medium" else "openai.gpt-oss-120b-1:0"
    import simulation.modules.tracker as tracker_module
    tracker_module.TRACKER_MODEL_ID = args.tracker_model  # read at call time by track_intent

    print(args)
    data_engine(args)