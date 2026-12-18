"""Mocked check of the LEGACY system-message intent placement (intent_placement="system"). No LLM calls."""
import os, sys
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation import simulate as sim_mod
from simulation.modules.intent_format import build_system_with_intent, with_intent_system_message

BASE = "BASE SYSTEM INSTRUCTIONS"
seen = []  # (turn, messages sent to assistant)
tracker_turn = {"n": 0}


def fake_track(conversation, client=None, task_desc=None, previous_state=None):
    tracker_turn["n"] += 1
    k = tracker_turn["n"]
    state = {"goal": "g", "explicit_needs": [f"need{k}"], "information_gaps": [],
             "latent_needs": [f"latent{k}"], "resolved": [], "invalidated": []}
    return state, {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0}


def fake_user_call(self, session):
    return "user msg", {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0}


def fake_collab_call(self, messages, **kw):
    seen.append({"method": self.method, "messages": [dict(m) for m in messages]})
    return f"reply {len(seen)}", {"input_tokens": 0, "output_tokens": 0, "time_s": 0.0}


with mock.patch.object(sim_mod, "track_intent", fake_track), \
     mock.patch.object(sim_mod, "get_tracker_client", lambda region: None), \
     mock.patch.object(sim_mod.UserSimulator, "__call__", fake_user_call), \
     mock.patch.object(sim_mod.LLMCollaborator, "__call__", fake_collab_call), \
     mock.patch.object(sim_mod.ChatSessionSimulator, "_should_terminate_conversation", lambda self, t: False):
    start = [{"role": "system", "content": BASE}]
    out = sim_mod.ChatSessionSimulator().run_chat_simulation(
        task_desc="math tutoring", single_turn_prompt="P",
        chat_history=list(start), assistant_generation_kwargs={"model": "x"},
        user_generation_kwargs={"model": "y"}, num_samples=1, max_new_turns=4,
        dynapro_prompt_ratio=1.0, method="none", use_tracker=True,
        intent_system_base=BASE, intent_placement="system", max_workers=1, verbose=False,
    )[0]

print("assistant calls:", len(seen))
checks = []
for k, call in enumerate(seen):
    sysmsgs = [m for m in call["messages"] if m["role"] == "system"]
    checks.append(("one system message", len(sysmsgs) == 1))
    content = sysmsgs[0]["content"]
    checks.append(("starts with original instructions", content.startswith(BASE)))
    checks.append(("contains only the latest state", content.count("Current Intent State") == 1))
    latest = f"need{k + 1}"
    checks.append((f"turn {k+1} shows latest need '{latest}'", latest in content))
    old = [f"need{j}" for j in range(1, k + 1)]
    checks.append((f"turn {k+1} has no earlier needs", not any(o in content for o in old if o != latest)))
    checks.append(("no EVAL block", "deliverable" not in content and "no information gaps remain" not in content))
    checks.append(("method passed as none (template bypassed)", call["method"] == "none"))

# stored conversation keeps the original system message only, no intent block
stored_sys = [m["content"] for m in out["conversation"] if m["role"] == "system"]
checks.append(("stored conversation has original system only", stored_sys == [BASE]))
checks.append(("intent states persisted (one per assistant turn)", len(out["intent_states"]) == len(seen)))

bad = [name for name, ok in checks if not ok]
for name, ok in checks:
    pass
print("checks:", len(checks), "failed:", bad)
assert not bad
print("SYSTEM PLACEMENT CHECKS PASSED")
