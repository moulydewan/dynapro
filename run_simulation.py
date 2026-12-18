# run_simulation.py
import json
import os
import logging

from dotenv import load_dotenv
load_dotenv(".env")   # AWS_BEARER_TOKEN_BEDROCK for sandbox Bedrock

from data import datasets_info
from simulation.simulate import ChatSessionSimulator

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
# Change DATASET_NAME to switch between datasets:
#   'medium'       → Medium articles (document editing)
#   'math_hard'    → MATH-Hard (math tutoring)
#   'bigcodebench' → BigCodeBench (code generation)
#   'meddialog'    → MedDialog (medical diagnosis)

# Change METHOD to switch between runs:
#   'none'          → baseline (no proactivity, no tracker)
#   'proact'        → CollabLLM original proact prompt
#   'generic_proact'→ proactive prompt only, no tracker (ablation)
#   'dynapro'       → full system (tracker + intent state injected)

DATASET_NAME = os.environ.get("DATASET", "medium")

# DATASET_NAME = 'medium'
METHOD       = 'dynapro'
USE_TRACKER  = METHOD == 'dynapro' #tracker only runs for dynapro not fore others

# ── Models ──
# user      → Llama-3.3-70B on Bedrock (converse API)
# assistant → Qwen3.5-27B on erelas (vLLM, via ssh tunnel on localhost:8000)
# tracker   → GPT-OSS 120B on Bedrock (hardcoded in tracker.py, uses REGION)
USER_MODEL_ID      = 'zai.glm-5'
ASSISTANT_MODEL_ID = 'Qwen/Qwen3.5-27B-GPTQ-Int4'
REGION             = 'us-east-1'

MAX_NEW_TURNS      = 14
NUM_SAMPLES        = 1
NUM_ARTICLES       = 10                   # test with one first
OUTPUT_DIR         = 'output/simulations'
OUTPUT_FILE        = os.path.join(OUTPUT_DIR, f'{DATASET_NAME}_{METHOD}_qwen27b_glm_v9.json')

# ── Previous Bedrock config ──
# USER_MODEL_ID      = 'us.anthropic.claude-haiku-4-5-20251001-v1:0'
# ASSISTANT_MODEL_ID = 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'

# ── Step 1: Load dataset ───────────────────────────────────────────────────────
logger.info(f"Loading {DATASET_NAME} dataset... [method={METHOD}, tracker={USE_TRACKER}]")
dataset_cls = datasets_info[DATASET_NAME]["class"]
task_desc   = datasets_info[DATASET_NAME]["task_desc"]
dataset     = dataset_cls().to_hf_dataset()
train       = dataset["train"]

# ── Step 2: Run simulation ─────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
simulator = ChatSessionSimulator()
data_list = []

for idx in range(NUM_ARTICLES):
    example = train[idx]
    single_turn_prompt     = example["single_turn_prompt"]
    single_turn_completion = example["single_turn_completion"]
    single_turn_metadata   = example["single_turn_metadata"]

    logger.info(f"\n[{idx+1}/{NUM_ARTICLES}] {DATASET_NAME}: {single_turn_prompt[:80]}...")

    try:
        sessions = simulator.run_chat_simulation(
            task_desc=task_desc,
            single_turn_prompt=single_turn_prompt,
            chat_history=[],
            user_generation_kwargs={"model": USER_MODEL_ID},
            assistant_generation_kwargs={"model": ASSISTANT_MODEL_ID, "temperature": 0.9, "max_tokens": 4096},
            num_samples=NUM_SAMPLES,
            max_new_turns=MAX_NEW_TURNS,
            dynapro_prompt_ratio=1.0,
            method=METHOD,
            use_tracker=USE_TRACKER,
            region=REGION,
            verbose=True,
        )

        # ── Unpack session ─────────────────────────────────────────────────
        session = sessions[0]

        if isinstance(session, dict):
            # session is always {"conversation": [...], "intent_states": [...], "turn_stats": [...]}
            conversation  = session["conversation"]
            intent_states = session["intent_states"]
            turn_stats    = session["turn_stats"]
        else:
            conversation  = session
            intent_states = []
            turn_stats    = []

        data_list.append({
            "conv_id":                idx + 1,
            "method":                 METHOD,
            "user_model":             USER_MODEL_ID,
            "assistant_model":        ASSISTANT_MODEL_ID,
            "task_desc":              task_desc,
            "single_turn_prompt":     single_turn_prompt,
            "single_turn_completion": single_turn_completion,
            "single_turn_metadata":   single_turn_metadata,
            "conversation":           conversation,
            "intent_states":          intent_states,
            "turn_stats":             turn_stats,
        })

        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(data_list, f, indent=2)

        logger.info(f"Saved {len(data_list)} conversations to {OUTPUT_FILE}")

    except Exception as e:
        logger.error(f"Error on article {idx+1}: {e}")
        continue

logger.info(f"\nDone. {len(data_list)} simulations saved to {OUTPUT_FILE}")