# export_dataset.py
import json
from data.multiturn import MultiturnDataset

with open("output/multiturn/simulation_test.json", "r") as f:
    multiturn_data_list = json.load(f)

mtd = MultiturnDataset(multiturn_data_list)   # sessions/rewards still intact in the JSON on disk

sft = mtd.to_sft_dataset()
dpo = mtd.to_dpo_dataset(minimum_gap=0.05)

print(sft)
print(dpo)

# Only if/when you're ready to publish:
mtd.push_to_hub("moulydewan/dynapro-multiturn-medium")