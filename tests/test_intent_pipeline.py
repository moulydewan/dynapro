"""Mocked verification of the turn-specific intent pipeline. No API calls, no training, no data writes."""
import copy, json, os, sys, statistics as st
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoTokenizer
from simulation import simulate as sim_mod
from simulation.prompts import SYSTEM_PROMPT
from simulation.modules.intent_format import (INTENT_HEADER, INTENT_SYSTEM_EXPLANATION, INTENT_SEPARATOR,
                                              build_intent_messages, build_plain_messages, format_intent_block)
from data.labels import build_example, intent_char_spans
from data.multiturn import MultiturnDataset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def proxy_states(raw):
    """Stand-in for the shared per-turn state: the winning candidate's own state (old files have no turn-level state)."""
    for conv in raw:
        for t in conv["turns"]:
            best = max(t["responses"], key=lambda r: r["score"])
            t["intent_state"] = best.get("intent_state") or next(r["intent_state"] for r in t["responses"] if r.get("intent_state"))
    return raw


def load(name):
    return proxy_states(json.load(open(f"{REPO}/output/multiturn/{name}_multiturn_v2.json")))


def ids_of(messages):
    out = tok.apply_chat_template(messages, tokenize=True, return_dict=False)
    return list(out["input_ids"]) if isinstance(out, dict) else list(out)


def user_states_of(conv_turns, k):
    """States of turns 0..k for the prompt of turn k (one per user message)."""
    return [t["intent_state"] for t in conv_turns[: k + 1]]


raw_math = load("math_hard")
C = raw_math[0]["turns"]
last = len(C) - 1
winner_conv = C[last]["prompt"] + [{"role": "assistant", "content": max(C[last]["responses"], key=lambda r: r["score"])["completion"]}]
states_conv = [t["intent_state"] for t in C]

# ---------------------------------------------------------------- 1. builder
print("\n== 1. build_intent_messages ==")
base = SYSTEM_PROMPT
before = copy.deepcopy(winner_conv)
msgs = build_intent_messages(winner_conv, states_conv, base)
check("input conversation not modified", winner_conv == before)
check("system = original prompt + fixed explanation", msgs[0]["content"] == base + "\n\n" + INTENT_SYSTEM_EXPLANATION)
check("system contains no state text", INTENT_HEADER not in msgs[0]["content"])
n_user = sum(m["role"] == "user" for m in winner_conv)
check("one intent block per user message (no accumulation)", sum(INTENT_HEADER in m["content"] for m in msgs) == n_user, f"{n_user} user msgs")
j = 0
ok = True
for m_in, m_out in zip([m for m in winner_conv if m["role"] != "system"], msgs[1:]):
    if m_in["role"] == "user":
        ok &= m_out["content"] == m_in["content"] + INTENT_SEPARATOR + format_intent_block(states_conv[j]).strip()
        j += 1
    else:
        ok &= m_out["content"] == m_in["content"]
check("each state sits on its own user message, history positions kept", ok)
try:
    build_intent_messages(winner_conv, states_conv[:-1], base)
    check("state/user count mismatch raises", False)
except ValueError:
    check("state/user count mismatch raises", True)

# ---------------------------------------------------------------- 2. SFT without intent = original formatting
print("\n== 2. SFT (no intent) matches the original chat formatting ==")
sft_plain = [{"role": "system", "content": SYSTEM_PROMPT}] + winner_conv
ex = build_example(sft_plain, tok, mask_intent=False, max_length=10**6)
check("labels == input_ids when no masking (full-sequence supervision)", ex["labels"] == ex["input_ids"])
check("token ids == apply_chat_template(tokenize=True)", ex["input_ids"] == ids_of(sft_plain))

# ---------------------------------------------------------------- 3. SFT-Intent masking
print("\n== 3. SFT-Intent token-level masks ==")
sft_int = build_intent_messages(winner_conv, states_conv, base)
ex_i = build_example(sft_int, tok, mask_intent=True, max_length=10**6)
text = tok.apply_chat_template(sft_int, tokenize=False)
enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
spans = intent_char_spans(text)
check("found one intent span per user message", len(spans) == n_user, f"{len(spans)} spans")
masked = [l == -100 for l in ex_i["labels"]]
in_span = [any(s < b and e > a for a, b in spans) for s, e in enc["offset_mapping"]]
check("masked tokens are exactly the intent-span tokens", masked == in_span, f"masked={sum(masked)}")
check("no non-intent token is masked (user, system, assistant all supervised)",
      all(ex_i["labels"][i] == ex_i["input_ids"][i] for i in range(len(masked)) if not in_span[i]))
# every assistant content token is supervised
pos, asst_ok = 0, True
for m in sft_int:
    if m["role"] != "assistant":
        continue
    s = text.find(m["content"], pos)
    e = s + len(m["content"])
    pos = e
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a >= s and b <= e and b > a:
            asst_ok &= ex_i["labels"][i] != -100
check("every assistant content token is supervised", asst_ok)
n_all, n_mask = len(ex_i["input_ids"]), sum(masked)
check("labels aligned with input_ids (same length)", len(ex_i["labels"]) == n_all)
print(f"   total={n_all} masked(intent)={n_mask} supervised={n_all - n_mask}")
# show token-level view around the first intent block and the first assistant turn
first_block_tok = next(i for i, m in enumerate(masked) if m)
lo = max(0, first_block_tok - 4)
print("   first intent block, tokens (label -100 shown as [M]):")
show = []
for i in range(lo, min(lo + 14, n_all)):
    t = tok.convert_ids_to_tokens(ex_i["input_ids"][i])
    show.append(f"{t}{'[M]' if ex_i['labels'][i] == -100 else ''}")
print("   " + " | ".join(show))
ex_end = [i for i, m in enumerate(masked) if m]
print("   last 6 tokens of the first intent block:")
blk_end = max(i for i in range(first_block_tok, n_all) if masked[i])
print("   " + " | ".join(f"{tok.convert_ids_to_tokens(ex_i['input_ids'][i])}[M]" for i in range(blk_end - 5, blk_end + 1)) +
      " | " + " | ".join(f"{tok.convert_ids_to_tokens(ex_i['input_ids'][i])}" for i in range(blk_end + 1, blk_end + 4)))

# TRL collator must respect provided labels
try:
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    coll = DataCollatorForLanguageModeling(pad_token_id=tok.eos_token_id)
    batch = coll([ex_i, build_example(sft_plain, tok, mask_intent=False, max_length=10**6)])
    lab0 = batch["labels"][0].tolist()[: n_all]
    check("TRL collator keeps our -100 labels", lab0 == ex_i["labels"])
except Exception as e:  # report, don't hide
    check("TRL collator keeps our -100 labels", False, repr(e))

# ---------------------------------------------------------------- 4. shared split across the four datasets
print("\n== 4. shared conversation-level split ==")
raw_m = load("math_hard")
mds = MultiturnDataset(copy.deepcopy(raw_m))
sft_ds = mds.to_sft_dataset(eval_ratio=0.1, per_turn=False, with_intent=False)
split_sft = copy.deepcopy(mds.split_info)
mds_i = MultiturnDataset(copy.deepcopy(raw_m))
sft_int_ds = mds_i.to_sft_dataset(eval_ratio=0.1, per_turn=False, with_intent=True, intent_placement="turn")
split_sft_i = copy.deepcopy(mds_i.split_info)
mds_d = MultiturnDataset(copy.deepcopy(raw_m))
dpo_ds = mds_d.to_dpo_dataset(minimum_gap=0.02, eval_ratio=0.1, with_intent=False)
split_dpo = copy.deepcopy(mds_d.split_info)
mds_di = MultiturnDataset(copy.deepcopy(raw_m))
dpo_int_ds = mds_di.to_dpo_dataset(minimum_gap=0.02, eval_ratio=0.1, with_intent=True, intent_placement="turn")
split_dpo_i = copy.deepcopy(mds_di.split_info)
check("SFT and SFT-Intent use the same eval conversations", split_sft == split_sft_i)
check("DPO and DPO-Intent use the same eval conversations", split_dpo == split_dpo_i)
check("SFT and DPO use the same eval conversations", split_sft == split_dpo)
tr, ev = set(split_sft["train_conv_ids"]), set(split_sft["eval_conv_ids"])
check("no conversation in both train and eval", not (tr & ev), f"train={len(tr)} eval={len(ev)}")
check("eval conversations = 10% of conversations", len(ev) == int(0.1 * len(tr | ev)), f"{len(ev)} of {len(tr | ev)}")
check("SFT rows = one per conversation", len(sft_ds["train"]) + len(sft_ds["eval"]) == len(tr | ev))
print(f"   sizes  SFT train/eval={len(sft_ds['train'])}/{len(sft_ds['eval'])}  DPO train/eval={len(dpo_ds['train'])}/{len(dpo_ds['eval'])}")
print(f"   DPO-Intent prompt keys: {list(dpo_int_ds['train'][0].keys())}")

# ---------------------------------------------------------------- 5. DPO: shared prompt, identical conditioning
print("\n== 5. DPO prompt / chosen / rejected ==")
row = dpo_int_ds["train"][0] if len(dpo_int_ds["train"]) else dpo_int_ds["eval"][0]
pr = row["prompt"]
check("DPO-Intent prompt has system explanation", pr[0]["content"] == base + "\n\n" + INTENT_SYSTEM_EXPLANATION)
check("DPO-Intent prompt carries intent blocks", INTENT_HEADER in pr[-1]["content"])
check("chosen and rejected are distinct completions", row["chosen"] != row["rejected"])
check("chosen score >= rejected score", row["score_chosen"] >= row["score_rejected"])
plain = dpo_ds["train"][0] if len(dpo_ds["train"]) else dpo_ds["eval"][0]
check("DPO (no intent) prompt uses original system prompt only", plain["prompt"][0]["content"] == SYSTEM_PROMPT and INTENT_HEADER not in json.dumps(plain["prompt"]))

# ---------------------------------------------------------------- 6. inference simulation (mocked)
print("\n== 6. inference input through run_chat_simulation (mocked LLM calls) ==")
captured = []
track_k = {"n": 0}


def fake_track(conversation, client=None, task_desc=None, previous_state=None):
    track_k["n"] += 1
    k = track_k["n"]
    st_ = {"context": f"ctx{k}", "goal": "g", "explicit_needs": [f"need{k}"], "information_gaps": [],
           "latent_needs": [], "resolved": [], "invalidated": []}
    return st_, {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0}


def fake_user(self, session):
    return "user says something", {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0}


def fake_collab(self, messages, **kw):
    captured.append({"method": self.method, "messages": [dict(m) for m in messages]})
    return f"assistant reply {len(captured)}", {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0}


with mock.patch.object(sim_mod, "track_intent", fake_track), \
     mock.patch.object(sim_mod, "get_tracker_client", lambda region: None), \
     mock.patch.object(sim_mod.UserSimulator, "__call__", fake_user), \
     mock.patch.object(sim_mod.LLMCollaborator, "__call__", fake_collab), \
     mock.patch.object(sim_mod.ChatSessionSimulator, "_should_terminate_conversation", lambda self, t: False):
    out = sim_mod.ChatSessionSimulator().run_chat_simulation(
        task_desc="math tutoring", single_turn_prompt="P",
        chat_history=[{"role": "system", "content": base}],
        assistant_generation_kwargs={"model": "x"}, user_generation_kwargs={"model": "y"},
        num_samples=1, max_new_turns=6, dynapro_prompt_ratio=1.0,
        method="none", use_tracker=True, intent_system_base=base, intent_placement="turn",
        max_workers=1, verbose=False)[0]

check("assistant called once per user turn", len(captured) == 3, f"{len(captured)} calls")
ok_sys = all(c["messages"][0]["content"] == base + "\n\n" + INTENT_SYSTEM_EXPLANATION for c in captured)
check("system message is fixed in every turn", ok_sys)
ok_pos = True
for k, c in enumerate(captured):
    blocks = [m["content"] for m in c["messages"] if m["role"] == "user" and INTENT_HEADER in m["content"]]
    ok_pos &= len(blocks) == k + 1
    for j in range(k + 1):
        ok_pos &= f"need{j+1}" in blocks[j]
    ok_pos &= f"need{k+2}" not in json.dumps(c["messages"])
check("turn k: states 1..k+1 on their own user messages, no future state", ok_pos)
stored_text = json.dumps(out["conversation"])
check("stored conversation contains no intent text", INTENT_HEADER not in stored_text and "need1" not in stored_text)
check("method passed as none (template bypassed, tracker still on)", all(c["method"] == "none" for c in captured))
# identical formatting to training: rebuild from the stored conversation and the states
for k, c in enumerate(captured):
    stripped = []
    for m in c["messages"]:
        if m["role"] == "user" and INTENT_SEPARATOR + INTENT_HEADER in m["content"]:
            stripped.append({"role": "user", "content": m["content"].split(INTENT_SEPARATOR + INTENT_HEADER)[0]})
        elif m["role"] != "system":
            stripped.append(dict(m))
    states_k = [h for h in out["intent_states"][: k + 1]]
    check(f"turn {k+1}: inference messages == training formatting of the same states",
          build_intent_messages(stripped, [s["intent_state"] for s in states_k], base) == c["messages"])

# ---------------------------------------------------------------- 7. six inference configurations (real conv 0, turn 2)
print("\n== 7. inference inputs for the six configurations (math conv 0, decision turn 2) ==")
hist = C[2]["prompt"]
st2 = states_conv[:3]
cfg_inputs = {
    "SFT": build_plain_messages(hist, base),
    "SFT+Tracker": build_intent_messages(hist, st2, base),
    "SFT-Intent": build_intent_messages(hist, st2, base),
    "DPO": build_plain_messages(hist, base),
    "DPO+Tracker": build_intent_messages(hist, st2, base),
    "DPO-Intent": build_intent_messages(hist, st2, base),
}
check("the four tracker configs share one input format", cfg_inputs["SFT+Tracker"] == cfg_inputs["SFT-Intent"] == cfg_inputs["DPO+Tracker"] == cfg_inputs["DPO-Intent"])
check("history-only configs have no intent text", all(INTENT_HEADER not in json.dumps(cfg_inputs[c]) for c in ["SFT", "DPO"]))

# ---------------------------------------------------------------- 8. lengths, three domains
print("\n== 8. token lengths (proxy states), three domains ==")
for name in ["medium", "math_hard", "bigcodebench"]:
    raw = load(name)
    sft_no, sft_i, dpo_no, dpo_i = [], [], [], []
    for conv in raw:
        T = conv["turns"]
        L = len(T) - 1
        final = T[L]["prompt"] + [{"role": "assistant", "content": max(T[L]["responses"], key=lambda r: r["score"])["completion"]}]
        sft_no.append(len(ids_of([{"role": "system", "content": SYSTEM_PROMPT}] + final)))
        sft_i.append(len(ids_of(build_intent_messages(final, [t["intent_state"] for t in T], base))))
        for k, t in enumerate(T):
            best = max(t["responses"], key=lambda r: r["score"])
            worst = min(t["responses"], key=lambda r: r["score"])
            if best["score"] - worst["score"] < 0.02:
                continue
            p_no = [{"role": "system", "content": SYSTEM_PROMPT}] + t["prompt"]
            p_i = build_intent_messages(t["prompt"], [x["intent_state"] for x in T[: k + 1]], base)
            dpo_no.append(len(ids_of(p_no + [{"role": "assistant", "content": best["completion"]}])))
            dpo_i.append(len(ids_of(p_i + [{"role": "assistant", "content": best["completion"]}])))
    f = lambda xs: f"median {int(st.median(xs))}  max {max(xs)}  >6144: {sum(x > 6144 for x in xs)}  >2048: {sum(x > 2048 for x in xs)}"
    print(f"   {name}: n_conv={len(raw)}  SFT {f(sft_no)}")
    print(f"   {name}:        SFT-Intent {f(sft_i)}")
    print(f"   {name}:        DPO pair (prompt+chosen) {f(dpo_no)}")
    print(f"   {name}:        DPO-Intent pair (prompt+chosen) {f(dpo_i)}")

print("\n== summary ==")
fails = [n for n, ok in RESULTS if not ok]
print(f"{len(RESULTS) - len(fails)}/{len(RESULTS)} checks passed")
for n in fails:
    print("FAILED:", n)
