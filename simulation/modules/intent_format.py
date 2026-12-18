# simulation/modules/intent_format.py
"""
Single source of truth for rendering the 6-slot intent state I_t as prompt text.

Used by:
  - data/multiturn.py       → intent-conditioned SFT / DPO training inputs
  - llm_collaborator.py     → teacher candidate generation (DynaPro template)
  - any student inference that injects I_t into the system message

There is deliberately no EVAL-ONLY block here: the intent text is identical for
training and inference.
"""

from __future__ import annotations

from typing import Any, Dict

# Tracker prefix for latent needs the assistant already offered (see tracker.py)
OFFERED_TAG = "[OFFERED]"

# First line of every rendered block. Loss masking finds intent spans by this header.
INTENT_HEADER = "[Current Intent State — use this to respond proactively]"

# Fixed system-prompt addendum for intent-conditioned configs (approved wording).
# The system prompt never contains actual states; states go on their own user messages.
INTENT_SYSTEM_EXPLANATION = (
    "An external intent tracker supplies a structured intent state after each user message and before the "
    "corresponding assistant response. The intent state contains context, goal, explicit_needs, information_gaps, "
    "latent_needs, resolved, and invalidated. The [OFFERED] marker identifies latent needs for which assistance has "
    "already been offered. Use the intent states alongside the conversation history to generate appropriate responses. "
    "Each state corresponds to its own user turn. If earlier intent states conflict with the latest state, prioritize "
    "the latest state. Address tracked needs when relevant and beneficial to the user's goal."
)

INTENT_SEPARATOR = "\n\n"


def format_intent_block(state: Dict[str, Any]) -> str:
    """Render I_t as the readable block the assistant sees."""
    lines = [INTENT_HEADER]

    if state.get("context"):
        lines.append(f"\nContext: {state['context']}")

    if state.get("goal"):
        lines.append(f"\nGoal: {state['goal']}")

    if state.get("explicit_needs"):
        lines.append("\nExplicit Needs (user directly asked for these — fulfill first):")
        lines += [f"  - {x}" for x in state["explicit_needs"]]

    if state.get("information_gaps"):
        lines.append("\nInformation Gaps (missing details that affect the task — ask only if they can't be reasonably assumed):")
        lines += [f"  - {x}" for x in state["information_gaps"]]

    latent = state.get("latent_needs") or []
    offered = [l[len(OFFERED_TAG):].strip() for l in latent if l.startswith(OFFERED_TAG)]
    not_offered = [l for l in latent if not l.startswith(OFFERED_TAG)]

    if not_offered:
        lines.append("\nLatent Needs (user hasn't asked for these — surface ONE if well-timed and valuable):")
        lines += [f"  - {x}" for x in not_offered]

    if offered:
        lines.append("\nAlready Offered (waiting for the user's answer — do NOT offer these again):")
        lines += [f"  - {x}" for x in offered]

    if state.get("resolved"):
        lines.append("\nResolved (already done — do NOT repeat these):")
        lines += [f"  - {x}" for x in state["resolved"]]

    if state.get("invalidated"):
        lines.append("\nDeclined or No Longer Relevant (do NOT suggest these):")
        lines += [f"  - {x}" for x in state["invalidated"]]

    return "\n".join(lines)


def build_intent_system_prompt(base_system: str) -> str:
    """Fixed system prompt for intent-conditioned configs: original instructions + fixed explanation."""
    return base_system + "\n\n" + INTENT_SYSTEM_EXPLANATION


def build_intent_messages(messages, states, base_system: str):
    """
    Turn-specific intent placement. Used for training (SFT-Intent, DPO-Intent) AND inference
    (SFT+Tracker, SFT-Intent, DPO+Tracker, DPO-Intent), so both sides format identically.

    messages: a conversation or history, without or with a system message (any system message is replaced).
    states:   one intent state per user message, in order. states[j] is the state of the j-th user message.
    Returns a new list. The input is not modified, so the stored conversation stays clean.
    Each state is appended to its own user message; historical states keep their positions and nothing accumulates.
    """
    convo = [dict(m) for m in messages if m.get("role") != "system"]
    n_user = sum(m["role"] == "user" for m in convo)
    if len(states) != n_user:
        raise ValueError(f"{len(states)} intent states for {n_user} user messages; they must match one-to-one.")
    if any(s is None for s in states):
        raise ValueError("Every user message needs its own intent state (got None).")
    j = 0
    for m in convo:
        if m["role"] == "user":
            m["content"] = m["content"] + INTENT_SEPARATOR + format_intent_block(states[j]).strip()
            j += 1
    return [{"role": "system", "content": build_intent_system_prompt(base_system)}] + convo


def build_plain_messages(messages, base_system: str):
    """History-only configs (SFT, DPO): original system prompt, no intent states."""
    convo = [dict(m) for m in messages if m.get("role") != "system"]
    return [{"role": "system", "content": base_system}] + convo


# ---------------------------------------------------------------------------
# LEGACY system-message placement. Superseded for new runs by build_intent_messages.
# Kept only so earlier experiments can be reproduced (`--intent_placement system`).
# ---------------------------------------------------------------------------
def build_system_with_intent(base_system: str, state: Dict[str, Any]) -> str:
    """
    Original system instructions, unchanged, with the formatted I_t appended.
    Call with the current I_t each decision turn; never pass accumulated states.
    """
    return base_system + "\n\n" + format_intent_block(state)


def with_intent_system_message(messages, base_system: str, state):
    """
    Return a copy of `messages` whose system message is rebuilt from the ORIGINAL
    system instructions (`base_system`) plus the latest intent state. Previous states
    are never accumulated. With state=None the system message is just the base text.
    The stored conversation is not modified; only the prompt sent to the assistant changes.
    """
    content = build_system_with_intent(base_system, state) if state is not None else base_system
    out = [dict(m) for m in messages]
    for m in out:
        if m.get("role") == "system":
            m["content"] = content
            return out
    return [{"role": "system", "content": content}] + out
