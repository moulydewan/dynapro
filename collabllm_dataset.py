# download_collabllm_medium.py
import json
from datasets import load_dataset

ds = load_dataset("collabllm/collabllm-multiturn-medium")["train"]

# Convert to a plain list of dicts and save as JSON
data = [dict(row) for row in ds]

with open("collabllm_medium_multiturn.json", "w") as f:
    json.dump(data, f, indent=2)

print(f"Saved {len(data)} rows to collabllm_medium_multiturn.json")
print("Columns:", list(data[0].keys()))