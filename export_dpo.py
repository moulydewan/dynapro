# export_dpo.py — offline DPO export: best vs worst candidate per decision turn (gap >= 0.02; selection unchanged)
#   python export_dpo.py --out_dir DIR [--intent] [--src_dir output/multiturn] medium math_hard bigcodebench
#   --intent            DPO-Intent: chosen/rejected share the turn-specific shared states in the prompt
#   --legacy_uniform_split  old row-level split (default is the shared conversation-level split)
#   Writes {name}_split.json next to the data so the split can be checked against the SFT exports.
#   Pass a NEW --out_dir; existing datasets are not touched.
import argparse, json, os
from data.multiturn import MultiturnDataset

p = argparse.ArgumentParser()
p.add_argument("names", nargs="+")
p.add_argument("--src_dir", default="output/multiturn")
p.add_argument("--out_dir", required=True)
p.add_argument("--intent", action="store_true")
p.add_argument("--legacy_uniform_split", action="store_true")
args = p.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
for name in args.names:
    raw = json.load(open(os.path.join(args.src_dir, f"{name}_multiturn_v2.json")))
    mds = MultiturnDataset(raw)
    ds = mds.to_dpo_dataset(
        minimum_gap=0.02,
        eval_ratio=0.1,
        with_intent=args.intent,
        intent_placement="turn",
        split="uniform" if args.legacy_uniform_split else "conversation",
    )
    for split in ["train", "eval"]:
        ds[split].to_json(os.path.join(args.out_dir, f"{name}_{split}.jsonl"))
        print(name, split, len(ds[split]))
    if getattr(mds, "split_info", None):
        with open(os.path.join(args.out_dir, f"{name}_split.json"), "w") as f:
            json.dump(mds.split_info, f)
