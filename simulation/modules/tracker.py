# # simulation/modules/tracker.py
# """
# DYNAPRO Intent Tracker
# - Model: Qwen3.5-27B on erelas (vLLM, OpenAI-compatible endpoint via ssh tunnel),
#          or GPT-OSS 120B (openai.gpt-oss-120b-1:0) via AWS Bedrock — switch with TRACKER_MODEL_ID
# - Runs after every USER turn (before assistant responds)
# - Output: {context, goal, explicit_needs, latent_needs, resolved, invalidated}
# - Domain-aware: selects prompt based on task_desc
# - Stateful: accepts previous_state to carry resolved/latent across turns
# """

# import json
# import logging
# import os
# import re
# import time
# import boto3
# import textwrap

# from openai import OpenAI

# from utils.api_tracking import call_and_track, sum_stats

# logger = logging.getLogger(__name__)

# # ── Config ─────────────────────────────────────────────────────────────────────
# TRACKER_MODEL_ID        = "Qwen/Qwen3.5-27B-GPTQ-Int4"   # or "openai.gpt-oss-120b-1:0" (Bedrock)
# TRACKER_ENABLE_THINKING = False                          # Qwen only: thinking ran 4k+ tokens (~2 min) and got cut off before the JSON
# AWS_REGION              = "us-east-1"
# TRACKER_MAX_TOKENS      = 4096   # covers reasoning + JSON answer

# QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://localhost:8000/v1")
# QWEN_API_KEY  = os.environ.get("QWEN_API_KEY", "EMPTY")

# # ── Shared prompt base ─────────────────────────────────────────────────────────
# TRACKER_PROMPT_BASE = """You are an expert intent annotator for {domain_desc} in a multi-turn conversation.
# Your job is to read the conversation, understand the user's underlying goal, and track both what the user has explicitly requested and the latent needs they have not yet raised.

# You must output ONLY a valid JSON object with these six fields:

# {{
#   "context": "Background facts about the user's situation, constraints, and preferences established so far",
#   "goal": "The user's primary objective for this conversation",
#   "explicit_needs": ["Explicit requests the user made that are NOT yet fulfilled."],
#   "latent_needs": ["Needs the user has NOT asked for that the task needs in order to succeed. If the assistant has already offered or suggested one and the user has not answered yet, write '[OFFERED] ' in front of it."],
#   "resolved": ["Needs the assistant has actually delivered, both explicit and latent. An offer or suggestion alone does NOT count as resolved."],
#   "invalidated": ["Items that are no longer relevant: made irrelevant by new information, or declined by the user."]
# }}

# The key distinction:
# - "explicit_needs": what the user has directly asked for. Never infer here.
# - "latent_needs": what the user has not asked for, but the {domain_short} task needs in order to succeed.

# What counts as a latent need, in priority order:
#   1. Missing information: specific facts and details that the result depends on and the user has not shared yet.
#   2. Unstated requirements: constraints, format, audience, or rules the result must meet that have not been clarified.
#   3. Quality risks: problems that would hurt the result if left unaddressed, such as errors, inconsistencies, or attribution issues.
#   4. Add-ons: Out of the box useful latent needs beyond the requested result that will be helpful to the task.

# A latent need must NOT:
#   - repeat something already said or already covered in the conversation
#   - be obvious from what the user said
#   - be generic advice that fits any task
#   - be something the assistant can decide or fix on its own (an obvious typo, where to place a quote, word count, formatting)

# Use these {domain_short} dimensions as a guide: {dimensions}. 
# Focus on the latent needs that matter most right now, ordered by how much they affect the result. Avoid filling the list for the sake of it. 
# List at most 3 important latent needs. Once the result is delivered and the important gaps are covered, fewer or none is expected and an empty list is fine.

# Offering is not delivering:
# - If the assistant asks "Would you like me to...?", "I can also...", or suggests something without actually doing it, that item is NOT resolved.
# - An item is resolved only when the assistant's message actually contains the delivered content.

# Rules:
# - Be specific and concrete. No vague entries like "user may need help".
# - "explicit_needs" and "latent_needs" should each have at most 3 items. Items marked "[OFFERED] " do not count toward the latent limit.
# - Each item may appear in only ONE field.
# - When you keep an item or move it to another field, copy its text exactly, word for word. Only add or remove the "[OFFERED] " prefix.
# - Once something moves to "resolved", it stays there unless the user asks to redo or change it; then move it back to "explicit_needs".
# - Never put an item from "invalidated" back into "latent_needs". It can only come back if the user asks for it again; then put it in "explicit_needs".
# - If a field has no entries, use an empty list [] or empty string "".
# - Output ONLY the JSON object. No preamble, no explanation, no markdown fences."""

# # ── Domain-specific dimensions ─────────────────────────────────────────────────
# DIMENSIONS = {
#     "document editing": {
#     "domain_desc":  "document writing and editing",
#     "domain_short": "document editing",
#     "dimensions": textwrap.dedent("""\
#         - Missing information: facts, details, or content the draft needs but doesn't have
#         - Constraint awareness: limits like word count, format, or other rules the piece must follow including checking if a draft is far under a stated limit
#         - Audience fit: whether tone and detail level match who is actually going to read it
#         - Structure and flow: headings, section breaks, paragraph organization, whether it reads well
#         - Discoverability and reach: whether the piece is set up to reach its intended readers, only once the content itself is complete
#         - Sourcing and attribution: needed when quoting or borrowing someone else's work, tied to where it will be published"""),
#     },
#     "math tutoring": {
#         "domain_desc":  "math tutoring",
#         "domain_short": "math tutoring",
#         "dimensions": textwrap.dedent("""\
#             - Prerequisite knowledge gaps: concepts or techniques the problem depends on that the student may not have mastered
#             - Conceptual vs procedural confusion: whether the student needs to understand WHY a method works, not just HOW to apply it
#             - Solution approach selection: whether there is a more efficient method the student hasn't considered
#             - Hint vs full solution: whether the student would benefit more from a nudge toward the next step rather than a complete walkthrough
#             - Common error patterns: mistakes students typically make on this problem type that are worth flagging preemptively
#             - Domain boundary awareness: unstated conditions the solution relies on, such as assuming variables are positive, or that a function is continuous, or that an answer must be an integer.
#             - Verification strategy: whether the student knows how to check their answer or detect errors in their own work
#             - Generalization: whether understanding this problem unlocks a broader class of similar problems worth pointing out"""),
#     },
#     "code generation": {
#     "domain_desc":  "code generation and programming assistance",
#     "domain_short": "code generation",
#     "dimensions": textwrap.dedent("""\
#         - Missing information: unstated specifics the code needs but wasn't given — value ranges, output format, exact edge-case behavior, or which language/library to use
#         - Constraint handling: exact function signatures, parameter names, default values, required imports, or naming conventions that haven't been given yet but are likely to be specified later — don't wait for the user to correct this after the fact
#         - Robustness: how the code should behave on invalid, empty, negative, or unexpected input, and whether that's been defined
#         - Testability: whether the code's behavior is precise enough to pass exact-match tests such as specific return types, exact exception types, deterministic output
#         - Algorithm and data structure choice: whether a more suitable approach exists for the problem, when the task is complex enough for this to matter
#         - Performance: time or space complexity concerns, only when the input scale or task makes this relevant"""),
#     },
#     "medical diagnosis": {
#         "domain_desc":  "medical consultation and diagnosis",
#         "domain_short": "medical diagnosis",
#         "dimensions": "goal intent, missing information, constraint awareness, uncertainty indicators, expertise level, urgency assessment, task structure",
#     },
# }

# # ── Build prompts from base + dimensions ──────────────────────────────────────
# def _build_prompt(domain_key: str) -> str:
#     d = DIMENSIONS[domain_key]
#     return TRACKER_PROMPT_BASE.format(
#         domain_desc=d["domain_desc"],
#         domain_short=d["domain_short"],
#         dimensions=d["dimensions"],
#     )

# TRACKER_PROMPTS = {key: _build_prompt(key) for key in DIMENSIONS}


# # ── Domain routing ─────────────────────────────────────────────────────────────
# def get_tracker_prompt(task_desc: str) -> str:
#     """Return the correct system prompt for the given task_desc."""
#     prompt = TRACKER_PROMPTS.get(task_desc)
#     if prompt is None:
#         raise ValueError(
#             f"No tracker prompt for task_desc='{task_desc}'. "
#             f"Available: {list(TRACKER_PROMPTS.keys())}"
#         )
#     return prompt

# TRACKER_USER_TEMPLATE_NO_PREV = """Here is the conversation so far:

# {conversation}

# Based on this conversation, output the current intent state JSON."""

# # ── User templates ─────────────────────────────────────────────────────────────
# TRACKER_USER_TEMPLATE_WITH_PREV = """Here is the conversation so far:

# {conversation}

# Previous intent state:
# {previous_state}

# Update the previous intent state using the LAST ASSISTANT message and the LAST USER message. Follow the four steps below in order.

# STEP 1: Check what the last ASSISTANT message did with each item in explicit_needs and latent_needs.

#   - If the assistant delivered the item (the content is actually written in its message):
#      Move the item to resolved. Remove "[OFFERED] " if present.
#   - If the assistant only offered, suggested, or asked about the item (for example, "Would you like me to add an SEO title?"):
#      Keep the item in latent_needs and write "[OFFERED] " in front of it. Do NOT move it to resolved.
#   - If the assistant only partially delivered the item, or did nothing with it:
#      Keep the item where it is.

# STEP 2: Check how the last USER message responded.

#   - If the user accepts an [OFFERED] item (for example, "yes" or "sure, do that"):
#      Move the item to explicit_needs and remove "[OFFERED] ".
#   - If the user declines an [OFFERED] item:
#      Move the item to invalidated and remove "[OFFERED] ".
#   - If the user asks to redo or change something in resolved:
#      Move the item from resolved back to explicit_needs.
#   - If the user provides the information a latent need asked for:
#      Move the item to resolved.
#   - If the user answers a question or adds a constraint: 
#     Update context instead.
#   - If the user makes a new request:
#     Add it to explicit_needs as a new item.

# STEP 3: Update the remaining fields.

#   - latent_needs: Keep items that are still unaddressed. Replace items that were delivered or moved with new relevant latent needs.
#   - invalidated: Add items that new information has made irrelevant.
#   - context and goal: Update them if the user gave new information.

# STEP 4: Check your output before answering.

#   - Every item appears in exactly one field.
#   - Items carried over from the previous state are copied word for word.
#   - Nothing in resolved was only offered.

# IMPORTANT: Before the six fields, start the JSON with a "step_check". In it, go through each 
# item in the previous explicit_needs one by one and write "delivered" or "not delivered" based 
# on the last assistant message. Then note anything the assistant only offered, and how the user 
# responded (accepted, declined, answered, added a constraint, or made a new request). Then fill 
# the other fields so they match your notes: every item you marked "delivered" moves to resolved 
# with its exact original wording.

# Output the updated intent state JSON."""


# # ── Bedrock Client ─────────────────────────────────────────────────────────────
# def get_bedrock_client(region: str = AWS_REGION):
#     return boto3.client("bedrock-runtime", region_name=region)


# # ── Qwen Client ────────────────────────────────────────────────────────────────
# _qwen_client = None

# def get_qwen_client() -> OpenAI:
#     global _qwen_client
#     if _qwen_client is None:
#         _qwen_client = OpenAI(base_url=QWEN_BASE_URL, api_key=QWEN_API_KEY)
#     return _qwen_client


# def _call_qwen(messages: list[dict]) -> tuple[str, str, dict]:
#     """Call Qwen on vLLM; return (answer text without thinking, finish_reason, stats)."""
#     t0 = time.monotonic()
#     resp = get_qwen_client().chat.completions.create(
#         model=TRACKER_MODEL_ID,
#         messages=messages,
#         max_tokens=TRACKER_MAX_TOKENS,
#         temperature=0.6 if TRACKER_ENABLE_THINKING else 0.7,   # Qwen-recommended; avoid greedy in thinking mode
#         top_p=0.95 if TRACKER_ENABLE_THINKING else 0.8,
#         extra_body={
#             "top_k": 20,
#             "chat_template_kwargs": {"enable_thinking": TRACKER_ENABLE_THINKING},
#         },
#     )
#     usage = resp.usage
#     stats = {
#         "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
#         "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
#         "time_s": time.monotonic() - t0,
#     }
#     choice = resp.choices[0]
#     # Thinking ends with </think>; the answer is whatever comes after it
#     raw_text = (choice.message.content or "").split("</think>")[-1].strip()
#     return raw_text, choice.finish_reason, stats


# # ── Format conversation for tracker ───────────────────────────────────────────
# def format_conversation(turns: list[dict], max_content_len: int = 4096) -> str:
#     """
#     Truncates long messages to prevent tracker from copying content
#     verbatim into JSON, causing unterminated string errors.
#     """
#     lines = []
#     for turn in turns:
#         role = turn["role"].upper()
#         content = turn["content"].strip()
#         if len(content) > max_content_len:
#             content = content[:max_content_len] + "... [truncated]"
#         lines.append(f"{role}: {content}")
#     return "\n\n".join(lines)


# # ── Parse JSON robustly ────────────────────────────────────────────────────────
# def parse_json_robust(raw_text: str) -> dict:
#     """
#     Robustly parse JSON from tracker output.
#     Handles: surrounding text, markdown fences, reasoning tags,
#              trailing commas, unterminated strings from long content.
#     """
#     if "<reasoning>" in raw_text:
#         raw_text = raw_text.split("</reasoning>")[-1].strip()

#     if raw_text.startswith("```"):
#         raw_text = raw_text.split("```")[1]
#         if raw_text.startswith("json"):
#             raw_text = raw_text[4:]
#         raw_text = raw_text.strip()

#     if not raw_text.startswith("{"):
#         start = raw_text.find("{")
#         end   = raw_text.rfind("}") + 1
#         if start != -1 and end > start:
#             raw_text = raw_text[start:end]

#     try:
#         return json.loads(raw_text)
#     except json.JSONDecodeError:
#         pass

#     try:
#         cleaned = re.sub(r',\s*([}\]])', r'\1', raw_text)
#         return json.loads(cleaned)
#     except json.JSONDecodeError:
#         pass

#     try:
#         last_brace = raw_text.rfind("}")
#         if last_brace != -1:
#             truncated = raw_text[:last_brace + 1]
#             cleaned = re.sub(r',\s*([}\]])', r'\1', truncated)
#             return json.loads(cleaned)
#     except json.JSONDecodeError:
#         pass

#     raise ValueError(f"Could not parse tracker output as JSON: {raw_text[:200]}...")


# def _strip_offered(item: str) -> str:
#     """Remove the '[OFFERED] ' prefix so items can be compared across fields."""
#     return item[len("[OFFERED]"):].strip() if item.startswith("[OFFERED]") else item


# # ── Call tracker ───────────────────────────────────────────────────────────────
# def track_intent(
#     turns: list[dict],
#     client=None,
#     task_desc: str = "document editing",
#     previous_state: dict = None,
# ) -> tuple[dict, dict]:
#     """
#     Given conversation turns so far, return the intent state I_t.

#     Args:
#         turns:          list of {"role": "user"|"assistant", "content": "..."}
#         client:         boto3 bedrock-runtime client
#         task_desc:      domain string — must match a key in TRACKER_PROMPTS
#         previous_state: intent state from the previous turn (None for turn 1)

#     Returns:
#         (intent_state, stats):
#             intent_state: dict with keys context, goal, explicit_needs,
#                           latent_needs, resolved, invalidated
#             stats:        dict with keys input_tokens, output_tokens, time_s
#     """
#     if client is None:
#         client = get_bedrock_client()

#     system_prompt     = get_tracker_prompt(task_desc)
#     conversation_text = format_conversation(turns)

#     if previous_state is not None:
#         user_message = TRACKER_USER_TEMPLATE_WITH_PREV.format(
#             conversation=conversation_text,
#             previous_state=json.dumps(previous_state, indent=2),
#         )
#     else:
#         user_message = TRACKER_USER_TEMPLATE_NO_PREV.format(
#             conversation=conversation_text,
#         )

#     messages = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user",   "content": user_message}
#     ]
#     use_qwen = "qwen" in TRACKER_MODEL_ID.lower()

#     request_body = {
#         "model": TRACKER_MODEL_ID,
#         "messages": messages,
#         "max_completion_tokens": TRACKER_MAX_TOKENS,
#         "temperature": 0.0,
#         "reasoning_effort": "medium"
#     }

#     required_keys = {"context", "goal", "explicit_needs", "latent_needs", "resolved", "invalidated"}
#     attempt_stats = []

#     for attempt in range(2):   # first try + one retry
#         try:
#             if use_qwen:
#                 raw_text, finish_reason, call_stats = _call_qwen(messages)
#                 attempt_stats.append(call_stats)
#             else:
#                 response_body, call_stats = call_and_track(
#                     lambda: client.invoke_model(modelId=TRACKER_MODEL_ID, body=json.dumps(request_body)),
#                     is_openai_format=True,
#                 )
#                 attempt_stats.append(call_stats)
#                 choice        = response_body["choices"][0]
#                 raw_text      = (choice["message"].get("content") or "").strip()
#                 finish_reason = choice.get("finish_reason")

#             if not raw_text:
#                 raise ValueError(f"Empty tracker output (finish_reason={finish_reason})")
#             if finish_reason == "length":
#                 raise ValueError(f"Tracker output cut off at {TRACKER_MAX_TOKENS} tokens before finishing")

#             intent_state = parse_json_robust(raw_text)

#             # step_check is the tracker's working notes; log it and keep it out of the saved state
#             step_check = intent_state.pop("step_check", "")
#             if step_check:
#                 logger.info(f"[Tracker] step_check: {step_check}")

#             # Validate correct 6 keys
#             missing = required_keys - set(intent_state.keys())
#             if missing:
#                 raise ValueError(f"Tracker output missing keys: {missing}")
#             break

#         except Exception as e:
#             logger.error(f"[Tracker] Attempt {attempt + 1}/2 failed: {e}")
#             if attempt == 0:
#                 time.sleep(2)   # brief pause before the single retry
#     else:
#         raise RuntimeError("[Tracker] Both attempts failed.")

#     # Count tokens/time of failed attempts too, so cost tracking stays accurate
#     stats = sum_stats(*attempt_stats)

#     # Items the user asked for (again) this turn — never carried into resolved/invalidated
#     reopened = set(intent_state.get("explicit_needs") or [])

#     # Carry over resolved and invalidated from previous state, except reopened items
#     if previous_state:
#         for field in ("resolved", "invalidated"):
#             merged = list(intent_state.get(field) or [])
#             for r in previous_state.get(field) or []:
#                 if r not in merged:
#                     merged.append(r)
#             intent_state[field] = [r for r in merged if r not in reopened]

#     # Declined / irrelevant items must not come back as latent needs
#     blocked = set(intent_state.get("invalidated") or [])
#     intent_state["latent_needs"] = [
#         l for l in (intent_state.get("latent_needs") or [])
#         if _strip_offered(l) not in blocked
#     ]

#     return intent_state, stats

# # ── Track full conversation turn by turn ──────────────────────────────────────
# def track_conversation(
#     conversation: list[dict],
#     client=None,
#     task_desc: str = "document editing",
# ) -> list[dict]:
#     """
#     Run tracker after every USER turn, returning list of intent states.
#     Threads previous_state across turns for statefulness.

#     Returns:
#         list of dicts, one per user turn:
#         [{"turn": 1, "after_user_message": "...", "intent_state": {...}, "stats": {...}}, ...]
#     """
#     if client is None:
#         client = get_bedrock_client()

#     intent_states  = []
#     turns_so_far   = []
#     previous_state = None

#     for turn in conversation:
#         turns_so_far.append(turn)
#         if turn["role"] == "user":
#             state, stats = track_intent(
#                 turns_so_far,
#                 client=client,
#                 task_desc=task_desc,
#                 previous_state=previous_state,
#             )
#             intent_states.append({
#                 "turn": len(intent_states) + 1,
#                 "after_user_message": turn["content"][:100] + "...",
#                 "intent_state": state,
#                 "stats": stats,
#             })
#             previous_state = state

#     return intent_states

# # ── Quick test ─────────────────────────────────────────────────────────────────
# if __name__ == "__main__":
#     sample_conversation = [
#         {
#             "role": "user",
#             "content": "Hey, I need help writing an article about Nissan GTR wallpapers. It should be under 500 words and sound good for a general audience. I have some reference material but it's kind of messy. Can you help me clean it up and make it flow better?"
#         },
#         {
#             "role": "assistant",
#             "content": "I'd be happy to help! Could you paste the reference material?"
#         },
#         {
#             "role": "user",
#             "content": "Yeah here's the stuff: basically it's about downloading GTR wallpapers in high quality. There's info about Nissan being founded in 1933 and six generations of GTR. Focus more on wallpapers than car maintenance. Make it professional but engaging, under 500 words."
#         }
#     ]

#     print("Running DYNAPRO Intent Tracker (document editing)...\n")
#     client = get_bedrock_client()
#     states = track_conversation(sample_conversation, client=client, task_desc="document editing")

#     for s in states:
#         print(f"=== Turn {s['turn']} ===")
#         print(f"After: {s['after_user_message']}")
#         print(json.dumps(s['intent_state'], indent=2))
#         print()


# simulation/modules/tracker.py
"""

DYNAPRO Intent Tracker

- Model: Qwen3.5-27B on erelas (vLLM, OpenAI-compatible endpoint via ssh tunnel),

         or GPT-OSS 120B (openai.gpt-oss-120b-1:0) via AWS Bedrock — switch with TRACKER_MODEL_ID

- Runs after every USER turn (before assistant responds)

- Output: {context, goal, explicit_needs, information_gaps, latent_needs, resolved, invalidated}

- Domain-aware: selects task-specific guidance while separating gaps and latent needs

- Stateful: accepts previous_state to carry resolved/latent across turns

"""
import json
import logging
import os
import re
import time
import boto3
import textwrap
from openai import OpenAI
from utils.api_tracking import call_and_track, sum_stats

logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
TRACKER_MODEL_ID        = os.environ.get("TRACKER_MODEL", "openai.gpt-oss-120b-1:0")  # or "Qwen/Qwen3.5-27B-GPTQ-Int4" (vLLM on erelas); build_dataset sets it per domain
TRACKER_ENABLE_THINKING = False                          # Qwen only: thinking ran 4k+ tokens (~2 min) and got cut off before the JSON
AWS_REGION              = "us-east-1"
TRACKER_MAX_TOKENS      = 4096   # covers reasoning + JSON answer
QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://localhost:8000/v1")
QWEN_API_KEY  = os.environ.get("QWEN_API_KEY", "EMPTY")

# ── Shared prompt base ─────────────────────────────────────────────────────────

TRACKER_PROMPT_BASE = """You are an expert intent annotator for {domain_desc} in a multi-turn conversation.

Your job is to read the conversation, understand the user's underlying goal, and track what the user has explicitly requested, information still needed to complete that request, and valuable needs the user has not raised.

You must output ONLY a valid JSON object with these seven fields:

{{
  "context": "Background facts about the user's situation, constraints, and preferences established so far",
  "goal": "The user's primary objective for this conversation",
  "explicit_needs": ["Explicit requests the user made that are NOT yet fulfilled."],
  "information_gaps": ["Missing facts, constraints, or requirements that materially affect completion of the explicit task."],
  "latent_needs": ["Valuable unexpressed needs beyond obtaining missing task information. If offered and awaiting a response, prefix with '[OFFERED] '."],
  "resolved": ["Needs actually delivered and information gaps answered by the user. An offer or question alone does NOT count as resolved."],
  "invalidated": ["Items no longer relevant because of new information or user rejection."]
}}

The key distinctions:
- "explicit_needs": what the user has directly asked for. Never infer here.
- "information_gaps": facts, constraints, preferences, or requirements not yet known that may need clarification to complete the explicit task. Do not ask for facts that can safely be assumed or derived.
- "latent_needs": useful unexpressed needs that could improve the user's broader outcome, beyond recovering missing task specifications.

Identify information gaps and latent needs INDEPENDENTLY, even when the explicit task still has missing information.

What counts as an information gap:
  1. A missing fact or requirement that could materially change the answer.
  2. An unclear constraint whose resolution is necessary for a successful result.
  3. A user-specific preference that cannot safely be inferred or handled with a reasonable default.

What counts as a latent need:
  1. Overlooked dependencies affecting the user's broader goal.
  2. Quality risks or failure modes the user may not have considered.
  3. Better approaches that meaningfully improve the outcome.
  4. Downstream requirements or opportunities that naturally follow from the task.

A latent need must NOT:
- repeat something already said or covered in the conversation
- simply restate an information gap or missing task specification
- be generic advice that fits any task
- be something the assistant can decide or fix on its own as routine task execution
- be a speculative add-on offered merely to prolong the conversation

Use these {domain_short} dimensions to identify relevant candidates, then classify each as an information gap or latent need: 
{dimensions}

These dimensions are not in priority order; judge which ones matter for this conversation. Focus on the information gaps and latent needs that matter most RIGHT NOW, ordered by how much they affect the outcome. An empty list is fine. Do not fill lists for the sake of it.

Offering is not delivering:
- If the assistant asks "Would you like me to...?", "I can also...", or suggests something without actually doing it, that item is NOT resolved.
- An item is resolved only when the assistant actually delivers the content, or when the user supplies the information needed to close an information gap.
- Asking a clarifying question does NOT resolve an information gap.

Rules:
- Be specific and concrete. No vague entries like "user may need help".
- "explicit_needs", "information_gaps", and "latent_needs" should each have at most 3 active items. Items marked "[OFFERED] " do not count toward the latent limit.
- Each item may appear in only ONE field.
- When keeping an item or moving it to another field, copy its text exactly, word for word. Only add or remove the "[OFFERED] " prefix.
- Once something moves to "resolved", it stays there unless the user asks to redo or change it; then move it back to "explicit_needs".
- Never put an item from "invalidated" back into "latent_needs". It can only come back if the user asks for it again; then put it in "explicit_needs".
- If a field has no entries, use an empty list [] or empty string "".
- Output ONLY the JSON object. No preamble, no explanation, no markdown fences."""

# ── Domain-specific dimensions ────────────────────────────────────────────────
DIMENSIONS = {
    "document editing": {
        "domain_desc": "document writing and editing",
        "domain_short": "document editing",
        "dimensions": textwrap.dedent("""\
            - Missing information: source facts or user-specific details essential to an accurate draft
            - Constraint awareness: word limits, format, or requirements that materially affect the result
            - Audience fit: whether the intended readership makes a consequential difference to tone or detail
            - Structure and flow: organization, readability, and coherence problems beyond routine editing
            - Discoverability and reach: relevant only when publication or reaching readers is part of the goal
            - Sourcing and attribution: factual grounding, ownership of quoted material, and publication risks
            - Content verification: whether claims, numbers, names, and details in the draft are accurate and supported by the user's material
            - Error patterns: mistakes in user-provided material or introduced in the draft that would carry into the final piece"""),
    },
    "math tutoring": {
        "domain_desc": "math tutoring",
        "domain_short": "math tutoring",
        "dimensions": textwrap.dedent("""\
            - Prerequisite knowledge gaps: concepts or techniques the student may need to understand the problem
            - Conceptual vs procedural confusion: whether the student needs to understand why, not just how
            - Solution approach selection: a more suitable method for the particular problem
            - Hint vs full solution: level of assistance appropriate to the student's learning goal
            - Common error patterns: misconceptions or mistakes relevant to the student's work
            - Domain boundary awareness: necessary mathematical conditions or unstated assumptions
            - Verification strategy: ways to check a result or recognize errors
            - Generalization: insights that transfer to similar problems when genuinely useful"""),
    },
    "code generation": {
        "domain_desc": "code generation and programming assistance",
        "domain_short": "code generation",
        "dimensions": textwrap.dedent("""\
            - Missing information: input structure, input types, input ranges, output contracts, libraries, or behavior essential to correctness
            - Constraint handling: required signatures, parameter names, imports, or naming conventions
            - Robustness: how invalid, empty, or unexpected inputs should behave when the user has not specified it
            - Testability: return types, exception behavior, and deterministic outputs needed for validation
            - Algorithm and data structure choice: better approaches when task complexity warrants them
            - Performance: time or memory risks when scale makes them relevant"""),
    },
    "medical diagnosis": {
        "domain_desc": "medical consultation and diagnosis",
        "domain_short": "medical diagnosis",
        "dimensions": textwrap.dedent("""\
            - Goal and symptom context: key symptoms, duration, severity, and relevant history
            - Missing information: essential details that change appropriate guidance
            - Uncertainty indicators: limitations of available evidence and differential possibilities
            - Urgency assessment: warning signs that call for timely professional care
            - Constraint awareness: medications, allergies, and other relevant circumstances
            - Appropriate next steps: practical and safe options for evaluation or follow-up"""),
    },
}


def _build_prompt(domain_key: str) -> str:
    d = DIMENSIONS[domain_key]
    return TRACKER_PROMPT_BASE.format(
        domain_desc=d["domain_desc"],
        domain_short=d["domain_short"],
        dimensions=d["dimensions"],
    )


TRACKER_PROMPTS = {key: _build_prompt(key) for key in DIMENSIONS}


def get_tracker_prompt(task_desc: str) -> str:
    """Return the domain-specific tracker prompt for task_desc."""
    prompt = TRACKER_PROMPTS.get(task_desc)
    if prompt is None:
        raise ValueError(
            f"No tracker prompt for task_desc='{task_desc}'. "
            f"Available: {list(TRACKER_PROMPTS.keys())}"
        )
    return prompt


TRACKER_USER_TEMPLATE_NO_PREV = """Here is the conversation so far:


{conversation}


The assistant has not replied yet, so do not mark any item as [OFFERED].
Based on this conversation, output the current intent state JSON."""

# ── User templates ─────────────────────────────────────────────────────────────

TRACKER_USER_TEMPLATE_WITH_PREV = """Here is the conversation so far:

{conversation}

Previous intent state:
{previous_state}

Update the previous intent state using the LAST ASSISTANT message and the LAST USER message. Follow the four steps below in order.

STEP 1: Check what the last ASSISTANT message did with each item in explicit_needs, information_gaps, and latent_needs.

  - If the assistant delivered an explicit or latent need (the content is actually written in its message):
    Move the item to resolved. Remove "[OFFERED] " if present.
  - If the assistant only offered or suggested a latent need:
    Keep it in latent_needs and prefix "[OFFERED] ". Do NOT move it to resolved.
  - If the assistant asked a question about an information gap:
    Keep that gap open until the user provides sufficient information. Asking does NOT resolve it.
  - If the assistant partially delivered a need or did nothing with it:
    Keep the item where it is.

STEP 2: Check how the last USER message responded.

  - If the user accepts an [OFFERED] item:
    Move it to explicit_needs and remove "[OFFERED] ".
  - If the user declines an [OFFERED] item:
    Move it to invalidated and remove "[OFFERED] ".
  - If the user asks to redo or change something in resolved:
    Move the item from resolved back to explicit_needs.
  - If the user supplies enough information to answer an information gap:
    Move the gap to resolved using its exact wording, and record the answer in context.
  - If the user partially answers an information gap:
    Keep the remaining uncertainty open; preserve the existing gap text when still applicable.
  - If a gap becomes irrelevant:
    Move it to invalidated.
  - If the user answers a question or adds a constraint:
    Update context; answering a gap does NOT automatically fulfill the explicit task.
  - If the user makes a new request:
    Add it to explicit_needs as a new item.

STEP 3: Update the remaining fields.

  - information_gaps: Keep material unanswered gaps, and identify new ones only when warranted.
  - latent_needs: Keep unaddressed items. Independently identify valuable unexpressed needs, even when information_gaps is nonempty.
  - invalidated: Add items that new information has made irrelevant.
  - context and goal: Update them if the user gave new information.

STEP 4: Check your output before answering.

  - Every item appears in exactly one field.
  - Items carried over from the previous state are copied word for word.
  - Nothing in resolved was only offered or merely asked about.
  - Do not regenerate answered information gaps.

IMPORTANT: Before the seven fields, start the JSON with a "step_check". In it, go through each item in the previous explicit_needs one by one and write "delivered" or "not delivered" based on the last assistant message. Also record which previous information_gaps were asked about, answered, or remain open. Then note anything the assistant only offered and how the user responded (accepted, declined, answered, added a constraint, or made a new request). Fill the seven fields consistently with these notes. Items marked "delivered" move to resolved with their exact original wording.

Output the updated intent state JSON."""

# ── Bedrock Client ─────────────────────────────────────────────────────────────

def get_bedrock_client(region: str = AWS_REGION):
    return boto3.client("bedrock-runtime", region_name=region)

# ── Qwen Client ────────────────────────────────────────────────────────────────

_qwen_client = None

def get_qwen_client() -> OpenAI:
    global _qwen_client
    if _qwen_client is None:
        _qwen_client = OpenAI(base_url=QWEN_BASE_URL, api_key=QWEN_API_KEY)
    return _qwen_client

def _call_qwen(messages: list[dict]) -> tuple[str, str, dict]:
    """Call Qwen on vLLM; return (answer text without thinking, finish_reason, stats)."""
    t0 = time.monotonic()
    resp = get_qwen_client().chat.completions.create(
        model=TRACKER_MODEL_ID,
        messages=messages,
        max_tokens=TRACKER_MAX_TOKENS,
        temperature=0.6 if TRACKER_ENABLE_THINKING else 0.7,   # Qwen-recommended; avoid greedy in thinking mode
        top_p=0.95 if TRACKER_ENABLE_THINKING else 0.8,
        extra_body={
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": TRACKER_ENABLE_THINKING},
        },
    )
    usage = resp.usage
    stats = {
        "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "time_s": time.monotonic() - t0,
    }
    choice = resp.choices[0]
    # Thinking ends with </think>; the answer is whatever comes after it
    raw_text = (choice.message.content or "").split("</think>")[-1].strip()
    return raw_text, choice.finish_reason, stats

# ── Format conversation for tracker ───────────────────────────────────────────

def format_conversation(turns: list[dict], max_content_len: int = 4096) -> str:
    """

    Truncates long messages to prevent tracker from copying content

    verbatim into JSON, causing unterminated string errors.

    """
    lines = []
    for turn in turns:
        role = turn["role"].upper()
        content = turn["content"].strip()
        if len(content) > max_content_len:
            content = content[:max_content_len] + "... [truncated]"
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)

# ── Parse JSON robustly ────────────────────────────────────────────────────────

def parse_json_robust(raw_text: str) -> dict:
    """

    Robustly parse JSON from tracker output.

    Handles: surrounding text, markdown fences, reasoning tags,

             trailing commas, unterminated strings from long content.

    """
    if "<reasoning>" in raw_text:
        raw_text = raw_text.split("</reasoning>")[-1].strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
        raw_text = raw_text.strip()
    if not raw_text.startswith("{"):
        start = raw_text.find("{")
        end   = raw_text.rfind("}") + 1
        if start != -1 and end > start:
            raw_text = raw_text[start:end]
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass
    try:
        cleaned = re.sub(r',\s*([}\]])', r'\1', raw_text)
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    try:
        last_brace = raw_text.rfind("}")
        if last_brace != -1:
            truncated = raw_text[:last_brace + 1]
            cleaned = re.sub(r',\s*([}\]])', r'\1', truncated)
            return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    raise ValueError(f"Could not parse tracker output as JSON: {raw_text[:200]}...")

def _strip_offered(item: str) -> str:
    """Remove the '[OFFERED] ' prefix so items can be compared across fields."""
    return item[len("[OFFERED]"):].strip() if item.startswith("[OFFERED]") else item

# ── Call tracker ───────────────────────────────────────────────────────────────

def track_intent(
    turns: list[dict],
    client=None,
    task_desc: str = "document editing",
    previous_state: dict = None,
) -> tuple[dict, dict]:
    """

    Given conversation turns so far, return the intent state I_t.



    Args:

        turns:          list of {"role": "user"|"assistant", "content": "..."}

        client:         boto3 bedrock-runtime client

        task_desc:      domain string — must match a key in TRACKER_PROMPTS

        previous_state: intent state from the previous turn (None for turn 1)



    Returns:

        (intent_state, stats):

            intent_state: dict with keys context, goal, explicit_needs,

                          latent_needs, resolved, invalidated

            stats:        dict with keys input_tokens, output_tokens, time_s

    """
    if client is None:
        client = get_bedrock_client()
    system_prompt     = get_tracker_prompt(task_desc)
    conversation_text = format_conversation(turns)
    if previous_state is not None:
        user_message = TRACKER_USER_TEMPLATE_WITH_PREV.format(
            conversation=conversation_text,
            previous_state=json.dumps(previous_state, indent=2),
        )
    else:
        user_message = TRACKER_USER_TEMPLATE_NO_PREV.format(
            conversation=conversation_text,
        )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_message}
    ]
    use_qwen = "qwen" in TRACKER_MODEL_ID.lower()
    request_body = {
        "model": TRACKER_MODEL_ID,
        "messages": messages,
        "max_completion_tokens": TRACKER_MAX_TOKENS,
        "temperature": 0.0,
        "reasoning_effort": "medium"
    }
    required_keys = {"context", "goal", "explicit_needs", "information_gaps", "latent_needs", "resolved", "invalidated"}
    attempt_stats = []
    for attempt in range(2):   # first try + one retry
        try:
            if use_qwen:
                raw_text, finish_reason, call_stats = _call_qwen(messages)
                attempt_stats.append(call_stats)
            else:
                response_body, call_stats = call_and_track(
                    lambda: client.invoke_model(modelId=TRACKER_MODEL_ID, body=json.dumps(request_body)),
                    is_openai_format=True,
                )
                attempt_stats.append(call_stats)
                choice        = response_body["choices"][0]
                raw_text      = (choice["message"].get("content") or "").strip()
                finish_reason = choice.get("finish_reason")
            if not raw_text:
                raise ValueError(f"Empty tracker output (finish_reason={finish_reason})")
            if finish_reason == "length":
                raise ValueError(f"Tracker output cut off at {TRACKER_MAX_TOKENS} tokens before finishing")
            intent_state = parse_json_robust(raw_text)
            # step_check is the tracker's working notes; log it and keep it out of the saved state
            step_check = intent_state.pop("step_check", "")
            if step_check:
                logger.info(f"[Tracker] step_check: {step_check}")
            # Validate correct 7 keys
            missing = required_keys - set(intent_state.keys())
            if missing:
                raise ValueError(f"Tracker output missing keys: {missing}")
            break
        except Exception as e:
            logger.error(f"[Tracker] Attempt {attempt + 1}/2 failed: {e}")
            if attempt == 0:
                time.sleep(2)   # brief pause before the single retry
    else:
        raise RuntimeError("[Tracker] Both attempts failed.")
    # Count tokens/time of failed attempts too, so cost tracking stays accurate
    stats = sum_stats(*attempt_stats)
    # Items the user asked for (again) this turn — never carried into resolved/invalidated
    reopened = set(intent_state.get("explicit_needs") or [])
    # Carry over resolved and invalidated from previous state, except reopened items
    if previous_state:
        for field in ("resolved", "invalidated"):
            merged = list(intent_state.get(field) or [])
            for r in previous_state.get(field) or []:
                if r not in merged:
                    merged.append(r)
            intent_state[field] = [r for r in merged if r not in reopened]
    # A latent need can only be [OFFERED] if it already existed in the previous state.
    # Turn 1 has no assistant reply yet, so nothing can have been offered.
    prev_latent = {_strip_offered(l) for l in ((previous_state or {}).get("latent_needs") or [])}
    intent_state["latent_needs"] = [
        l if (not l.startswith("[OFFERED]") or _strip_offered(l) in prev_latent) else _strip_offered(l)
        for l in (intent_state.get("latent_needs") or [])
    ]
    # Declined / irrelevant items must not come back as latent needs
    blocked = set(intent_state.get("invalidated") or [])
    intent_state["latent_needs"] = [
        l for l in (intent_state.get("latent_needs") or [])
        if _strip_offered(l) not in blocked
    ]
    # Previously closed information gaps must not reappear.
    closed = {_strip_offered(item) for field in ("resolved", "invalidated") for item in (intent_state.get(field) or [])}
    intent_state["information_gaps"] = [
        gap for gap in (intent_state.get("information_gaps") or [])
        if gap not in closed
    ]
    return intent_state, stats

# ── Track full conversation turn by turn ──────────────────────────────────────

def track_conversation(
    conversation: list[dict],
    client=None,
    task_desc: str = "document editing",
) -> list[dict]:
    """

    Run tracker after every USER turn, returning list of intent states.

    Threads previous_state across turns for statefulness.



    Returns:

        list of dicts, one per user turn:

        [{"turn": 1, "after_user_message": "...", "intent_state": {...}, "stats": {...}}, ...]

    """
    if client is None:
        client = get_bedrock_client()
    intent_states  = []
    turns_so_far   = []
    previous_state = None
    for turn in conversation:
        turns_so_far.append(turn)
        if turn["role"] == "user":
            state, stats = track_intent(
                turns_so_far,
                client=client,
                task_desc=task_desc,
                previous_state=previous_state,
            )
            intent_states.append({
                "turn": len(intent_states) + 1,
                "after_user_message": turn["content"][:100] + "...",
                "intent_state": state,
                "stats": stats,
            })
            previous_state = state
    return intent_states

# ── Quick test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sample_conversation = [
        {
            "role": "user",
            "content": "Hey, I need help writing an article about Nissan GTR wallpapers. It should be under 500 words and sound good for a general audience. I have some reference material but it's kind of messy. Can you help me clean it up and make it flow better?"
        },
        {
            "role": "assistant",
            "content": "I'd be happy to help! Could you paste the reference material?"
        },
        {
            "role": "user",
            "content": "Yeah here's the stuff: basically it's about downloading GTR wallpapers in high quality. There's info about Nissan being founded in 1933 and six generations of GTR. Focus more on wallpapers than car maintenance. Make it professional but engaging, under 500 words."
        }
    ]
    print("Running DYNAPRO Intent Tracker (document editing)...\n")
    client = get_bedrock_client()
    states = track_conversation(sample_conversation, client=client, task_desc="document editing")
    for s in states:
        print(f"=== Turn {s['turn']} ===")
        print(f"After: {s['after_user_message']}")
        print(json.dumps(s['intent_state'], indent=2))
        print()
