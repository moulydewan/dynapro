# export_sft.py — SFT export. One complete winning conversation per example:
#   the latest winning decision turn of each conversation (original CollabLLM conversation-level selection).
#   python export_sft.py --out_dir DIR [--intent] [--src_dir output/multiturn] medium math_hard bigcodebench
#   --intent          SFT-Intent: each user message carries its own turn's shared state (turn-specific placement)
#   --legacy_per_turn old behaviour: one example per decision turn (system-message intent when --intent)
#   Split: one shared conversation-level split (eval_ratio=0.1, seed 42). Writes {name}_split.json next to the data.
#   Pass a NEW --out_dir; existing datasets are not touched.
import argparse, json, os
from data.multiturn import MultiturnDataset

p = argparse.ArgumentParser()
p.add_argument("names", nargs="+")
p.add_argument("--src_dir", default="output/multiturn")
p.add_argument("--out_dir", required=True)
p.add_argument("--intent", action="store_true")
p.add_argument("--legacy_per_turn", action="store_true")
args = p.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
for name in args.names:
    raw = json.load(open(os.path.join(args.src_dir, f"{name}_multiturn_v2.json")))
    mds = MultiturnDataset(raw)
    ds = mds.to_sft_dataset(
        eval_ratio=0.1,
        per_turn=args.legacy_per_turn,
        with_intent=args.intent,
        intent_placement="system" if args.legacy_per_turn else "turn",
    )
    for split in ["train", "eval"]:
        ds[split].to_json(os.path.join(args.out_dir, f"{name}_{split}.jsonl"))
        print(name, split, len(ds[split]))
    if getattr(mds, "split_info", None):
        with open(os.path.join(args.out_dir, f"{name}_split.json"), "w") as f:
            json.dump(mds.split_info, f)
