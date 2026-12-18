# multiturn_run_simulation.py

"""
Stage 4 smoke test: run the full DYNAPRO reward-driven multi-turn pipeline
across all three domains, generating 2 conversations per domain.

Kept at cheap settings (num_candidate_responses=2, num_samples=1, max_new_turns=1,
max_total_turns=4) to validate the pipeline end-to-end before scaling up
toward collabllm's full config (3/3/4/14).
"""

import json
import os
from data import datasets_info
from simulation.synthetic import generate_multiturn_dataset

USER_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
ASSISTANT_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
JUDGE_MODEL = "arn:aws:bedrock:us-east-1:033792130535:inference-profile/us.anthropic.claude-sonnet-4-6"
REGION = "us-east-1"

DATASETS_TO_TEST = ["medium", "math_hard", "bigcodebench"]
NUM_CONVOS_PER_DATASET = 2

OUTPUT_FILE = "output/multiturn/simulation_test.json"


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    results = []

    for dataset_name in DATASETS_TO_TEST:
        info = datasets_info[dataset_name]
        task_desc = info["task_desc"]
        dataset = info["class"]().to_hf_dataset()

        for idx in range(NUM_CONVOS_PER_DATASET):
            print(f"\n{'='*60}\n{dataset_name} [{idx+1}/{NUM_CONVOS_PER_DATASET}]\n{'='*60}")
            example = dataset["train"][idx]

            try:
                multiturn_data = generate_multiturn_dataset(
                    task_desc=task_desc,
                    single_turn_prompt=example["single_turn_prompt"],
                    single_turn_completion=example["single_turn_completion"],
                    single_turn_metadata=example["single_turn_metadata"],
                    user_generation_kwargs={"model": USER_MODEL},
                    assistant_generation_kwargs={"model": ASSISTANT_MODEL, "temperature": 0.8},
                    reward_generation_kwargs={"model": JUDGE_MODEL},
                    region=REGION,
                    num_candidate_responses=3,   # cheap (collabllm default: 3)
                    max_total_turns=14,            # cheap: ~2 real exchanges (collabllm: 14)
                    max_new_turns=3,              # cheap (collabllm: 4)
                    num_samples=3,                # cheap (collabllm: 3)
                    max_workers=2,
                    max_metric_workers=4,
                )
                multiturn_data["dataset_name"] = dataset_name
                results.append(multiturn_data)

                print(f"Generated {len(multiturn_data['turns'])} turn(s).")
                for t in multiturn_data["turns"]:
                    print(f"  candidate scores: {[round(r['score'], 3) for r in t['responses']]}")

            except Exception as e:
                print(f"FAILED: {e!r}")
                results.append({"dataset_name": dataset_name, "index": idx, "error": repr(e)})

            # save incrementally so a later failure doesn't lose earlier results
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    print(f"\n\nDone. Saved {len(results)} entries to {OUTPUT_FILE}")