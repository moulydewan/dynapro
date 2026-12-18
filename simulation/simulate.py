# # simulation/simulate.py
# from __future__ import annotations

# import os
# import copy
# import logging
# from typing import Dict, List, Optional, Any
# from concurrent.futures import ThreadPoolExecutor, as_completed
# from tqdm import tqdm

# from simulation.modules.user_simulator import UserSimulator
# from simulation.modules.llm_collaborator import LLMCollaborator
# from simulation.prompts import TERMINATION_SIGNAL
# from simulation.modules.tracker import track_intent, get_bedrock_client as get_tracker_client

# logger = logging.getLogger(__name__)


# class ChatSessionSimulator:
#     """
#     Manages multiple simultaneous chat sessions.

#     Tracker runs AFTER every user turn, BEFORE assistant responds.
#     This means the assistant always sees the current intent state
#     based on what the user just said — enabling turn-1 proactivity.

#     Flow per turn:
#         user message → tracker → I_t → assistant sees I_t → responds
#     """

#     def run_chat_simulation(
#         self,
#         *,
#         task_desc: str,
#         single_turn_prompt: str,
#         chat_history: List[Dict[str, str]],
#         assistant_generation_kwargs: Dict[str, Any],
#         user_generation_kwargs: Dict[str, Any],
#         num_samples: int = 1,
#         max_new_turns: int = 0,
#         proact_prompt_ratio: float = 0.0,
#         method: str = 'none',
#         add_system_prompt_ratio: float = 0.0,
#         region: str = 'us-east-1',
#         max_workers: int = 8,
#         verbose: bool = True,
#         use_tracker: bool = False,
#     ) -> List[List[Dict[str, str]]]:
#         """
#         Simulate num_samples conversations in parallel.

#         Returns
#         -------
#         When use_tracker=False: List[List[Dict]]  — plain conversation lists
#         When use_tracker=True:  List[Dict]         — dicts with 'conversation'
#                                                      and 'intent_states'
#         """
#         self._validate_session_inputs(
#             task_desc,
#             single_turn_prompt,
#             max_new_turns,
#             assistant_generation_kwargs,
#             user_generation_kwargs,
#         )

#         # ── Per-conversation state ─────────────────────────────────────────
#         sessions: List[List[Dict[str, str]]] = [
#             copy.deepcopy(chat_history or []) for _ in range(num_samples)
#         ]

#         current_roles = [
#             self._determine_starting_role(hist) for hist in sessions
#         ]

#         msg_budget = [max_new_turns for _ in range(num_samples)]
#         active: set[int] = {i for i, b in enumerate(msg_budget) if b > 0}

#         user_sims = [
#             UserSimulator(
#                 task_desc=task_desc,
#                 single_turn_prompt=single_turn_prompt,
#                 region=region,
#                 **user_generation_kwargs,
#             )
#             for _ in range(num_samples)
#         ]

#         # ── Tracker state ──────────────────────────────────────────────────
#         # intent_states[i] holds I_t — updated after each user turn,
#         # consumed by the assistant before it responds
#         intent_states: List[Optional[dict]] = [None] * num_samples
#         intent_histories: List[List[dict]]  = [[] for _ in range(num_samples)]
#         tracker_client = get_tracker_client(region) if use_tracker else None

#         pbar = tqdm(total=max_new_turns, desc="Simulating chat", disable=not verbose)

#         # ── Conversation loop ──────────────────────────────────────────────
#         while active:

#             # ── USER TURNS ─────────────────────────────────────────────────
#             user_idx = [i for i in active if current_roles[i] == "user"]
#             if user_idx:
#                 with ThreadPoolExecutor(max_workers=max_workers) as pool:
#                     fut_to_i = {
#                         pool.submit(user_sims[i], sessions[i]): i
#                         for i in user_idx
#                     }
#                     for fut in as_completed(fut_to_i):
#                         i = fut_to_i[fut]
#                         resp = fut.result()
#                         self._log_response(f"user (Turn {len(sessions[i])})", resp)
#                         sessions[i].append({"role": "user", "content": resp})

#                         msg_budget[i] -= 1

#                         if msg_budget[i] == 0 or self._should_terminate_conversation(resp):
#                             current_roles[i] = "terminated"
#                             active.discard(i)
#                         else:
#                             current_roles[i] = "assistant"

#                         # ── Tracker runs after user turn, before assistant ──
#                         # This gives the assistant the current intent state
#                         # based on what the user just said
#                         if use_tracker and current_roles[i] == "assistant":
#                             try:
#                                 new_state = track_intent(sessions[i], client=tracker_client, task_desc=task_desc)
#                                 intent_states[i] = new_state
#                                 intent_histories[i].append({
#                                     "turn": len(intent_histories[i]) + 1,
#                                     "after_user_message": resp[:100] + "...",
#                                     "intent_state": new_state
#                                 })
#                                 logger.info(
#                                     f"[Tracker] Session {i} turn {len(intent_histories[i])}: "
#                                     f"open={new_state.get('open')}, "
#                                     f"anticipated={new_state.get('anticipated')}, "
#                                     f"latent_discovery={new_state.get('latent_discovery')}"
#                                 )
#                             except Exception as e:
#                                 logger.error(f"[Tracker] Session {i} failed: {e}")

#                 pbar.update(1)

#             if not active:
#                 break

#             # ── ASSISTANT TURNS ────────────────────────────────────────────
#             # Assistant sees intent_states[i] which was just updated
#             # from the user's most recent message
#             asst_idx = [i for i in active if current_roles[i] == "assistant"]
#             if not asst_idx:
#                 continue

#             num_asst = len(asst_idx)
#             cutoff   = int(num_asst * proact_prompt_ratio)

#             with ThreadPoolExecutor(max_workers=max_workers) as pool:
#                 fut_to_i = {}
#                 for rank, i in enumerate(asst_idx):
#                     method_i = method if rank < cutoff else "none"
#                     collab_i = LLMCollaborator(
#                         method=method_i,
#                         region=region,
#                         intent_state=intent_states[i],  # ← current I_t
#                         **assistant_generation_kwargs,
#                     )
#                     fut = pool.submit(collab_i, sessions[i])
#                     fut_to_i[fut] = i

#                 responses = {fut_to_i[f]: f.result() for f in fut_to_i}

#             for i, resp in responses.items():
#                 self._log_response(f"assistant (Turn {len(sessions[i])})", resp)
#                 sessions[i].append({"role": "assistant", "content": resp})

#                 msg_budget[i] -= 1

#                 if msg_budget[i] == 0:
#                     current_roles[i] = "terminated"
#                     active.discard(i)
#                 else:
#                     current_roles[i] = "user"
#             pbar.update(1)

#         pbar.close()

#         # ── Return format ──────────────────────────────────────────────────
#         if use_tracker:
#             return [
#                 {
#                     "conversation":  sessions[i],
#                     "intent_states": intent_histories[i],
#                 }
#                 for i in range(num_samples)
#             ]
#         return sessions

#     # ── Helper methods ─────────────────────────────────────────────────────────
#     def _validate_session_inputs(
#         self,
#         task_desc: str,
#         single_turn_prompt: str,
#         max_new_turns: int,
#         assistant_generation_kwargs: Optional[Dict[str, Any]] = None,
#         user_generation_kwargs: Optional[Dict[str, Any]] = None,
#     ) -> None:
#         if not isinstance(task_desc, str) or not task_desc.strip():
#             raise ValueError("`task_desc` must be a non-empty string.")
#         if not isinstance(single_turn_prompt, str) or not single_turn_prompt.strip():
#             raise ValueError("`single_turn_prompt` must be a non-empty string.")
#         if not isinstance(max_new_turns, int) or max_new_turns < 0:
#             raise ValueError("`max_new_turns` must be an integer >= 0.")
#         if assistant_generation_kwargs.get("model") is None:
#             raise ValueError("`assistant_generation_kwargs` must include a 'model' key.")
#         if user_generation_kwargs.get("model") is None:
#             raise ValueError("`user_generation_kwargs` must include a 'model' key.")

#     def _determine_starting_role(self, chat_history: List[Dict[str, str]]) -> str:
#         if chat_history and chat_history[-1]['role'] == 'user':
#             return 'assistant'
#         return 'user'

#     def _should_terminate_conversation(self, response: str) -> bool:
#         try:
#             return TERMINATION_SIGNAL in response
#         except Exception as e:
#             logger.error(f"Error checking for chat termination: {e}")
#             return False

#     def _log_response(self, role: str, response: str) -> None:
#         logger.info(f"[rank {os.environ.get('RANK', 0)}]{role.capitalize()}: {response}")

#     def _batch_generate_with_vllm(self, *args, **kwargs):
#         raise NotImplementedError("vllm support not implemented yet.")

#     def _batch_generate_with_huggingface(self, *args, **kwargs):
#         raise NotImplementedError("HuggingFace support not implemented yet.")


# simulation/simulate.py
from __future__ import annotations

import os
import copy
import logging
from typing import Dict, List, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from simulation.modules.user_simulator import UserSimulator
from simulation.modules.llm_collaborator import LLMCollaborator
from simulation.prompts import TERMINATION_SIGNAL
from simulation.modules.tracker import track_intent, get_bedrock_client as get_tracker_client
from simulation.modules.intent_format import build_intent_messages, with_intent_system_message
from utils.api_tracking import sum_stats, tag_stats

logger = logging.getLogger(__name__)


class ChatSessionSimulator:
    """
    Manages multiple simultaneous chat sessions.

    Tracker runs AFTER every user turn, BEFORE assistant responds.
    This means the assistant always sees the current intent state
    based on what the user just said — enabling turn-1 proactivity.

    Flow per turn:
        user message → tracker → I_t → assistant sees I_t → responds
    """

    def run_chat_simulation(
        self,
        *,
        task_desc: str,
        single_turn_prompt: str,
        chat_history: List[Dict[str, str]],
        assistant_generation_kwargs: Dict[str, Any],
        user_generation_kwargs: Dict[str, Any],
        num_samples: int = 1,
        max_new_turns: int = 0,
        dynapro_prompt_ratio: float = 0.0,
        method: str = 'none',
        add_system_prompt_ratio: float = 0.0,
        region: str = 'us-east-1',
        max_workers: int = 8,
        verbose: bool = True,
        use_tracker: bool = False,
        initial_intent_state: Optional[dict] = None,
        intent_system_base: Optional[str] = None,
        intent_placement: str = "turn",
    ) -> List[List[Dict[str, str]]]:
        
        """
        Simulate num_samples conversations in parallel.

        Returns
        -------
        List[Dict]: one dict per sample — {'conversation', 'intent_states', 'turn_stats'}.
        'intent_states' is [] when use_tracker=False.
        """

        self._validate_session_inputs(
            task_desc,
            single_turn_prompt,
            max_new_turns,
            assistant_generation_kwargs,
            user_generation_kwargs,
        )

        # ── Per-conversation state ─────────────────────────────────────────
        sessions: List[List[Dict[str, str]]] = [
            copy.deepcopy(chat_history or []) for _ in range(num_samples)
        ]

        current_roles = [
            self._determine_starting_role(hist) for hist in sessions
        ]

        msg_budget = [max_new_turns for _ in range(num_samples)]
        active: set[int] = {i for i, b in enumerate(msg_budget) if b > 0}

        user_sims = [
            UserSimulator(
                task_desc=task_desc,
                single_turn_prompt=single_turn_prompt,
                region=region,
                **user_generation_kwargs,
            )
            for _ in range(num_samples)
        ]

        # ── Tracker state ──────────────────────────────────────────────────
        # intent_states[i] holds I_t — updated after each user turn,
        # consumed by the assistant before it responds
        # initial_intent_state: a precomputed shared I_t (set by the caller, one tracker
        # call per decision turn). Every sample gets its own copy; the tracker is not
        # called inside this function for these samples.
        intent_states: List[Optional[dict]]   = [
            copy.deepcopy(initial_intent_state) for _ in range(num_samples)
        ]
        previous_states: List[Optional[dict]]  = [None] * num_samples  # Fix 4: thread previous state
        intent_histories: List[List[dict]]  = [[] for _ in range(num_samples)]
        tracker_client = get_tracker_client(region) if use_tracker else None

        # ── API stats state ───────────────────────────────────────────────
        # turn_stats[i] is a list of per-turn dicts, one entry per real
        # conversational turn for session i. Each entry is built fresh
        # (user_stats + tracker_stats at the user-turn phase, assistant_stats
        # filled in at the assistant-turn phase) — never summed across turns.
        turn_stats: List[List[dict]] = [[] for _ in range(num_samples)]

        # ── Initial tracker run ──────────────────────────────────────────────
        # If chat_history already ends in a user message, the session starts
        # in 'assistant' role and the per-turn tracker call below (which only
        # fires after a NEW user message generated in this call) never runs.
        # Run it once up front so dynapro candidates still get a populated I_t.
        if use_tracker:
            init_idx = [i for i in range(num_samples) if current_roles[i] == "assistant"]
            if init_idx:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    fut_to_i = {
                        pool.submit(track_intent, sessions[i], tracker_client, task_desc, previous_states[i]): i
                        for i in init_idx
                    }
                    for fut in as_completed(fut_to_i):
                        i = fut_to_i[fut]
                        try:
                            new_state, tracker_stats = fut.result()
                            tracker_stats = tag_stats(tracker_stats, "tracker")
                            intent_states[i] = new_state
                            previous_states[i] = new_state
                            turn_stats[i].append({
                                "turn": len(turn_stats[i]) + 1,
                                "user_stats": None,
                                "tracker_stats": tracker_stats,
                                "assistant_stats": None,
                                "total_stats": tracker_stats,
                            })
                            intent_histories[i].append({
                                "turn": len(intent_histories[i]) + 1,
                                "after_user_message": (sessions[i][-1]["content"][:100] + "...") if sessions[i] else "",
                                "intent_state": new_state,
                            })
                        except Exception as e:
                            logger.error(f"[Tracker] Initial tracker run for session {i} failed: {e}")

        pbar = tqdm(total=max_new_turns, desc="Simulating chat", disable=not verbose)

        # ── Conversation loop ──────────────────────────────────────────────
        while active:

            # ── USER TURNS ─────────────────────────────────────────────────
            user_idx = [i for i in active if current_roles[i] == "user"]
            if user_idx:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    fut_to_i = {
                        pool.submit(user_sims[i], sessions[i]): i
                        for i in user_idx
                    }
                    for fut in as_completed(fut_to_i):
                        i = fut_to_i[fut]
                        resp, user_stats = fut.result()
                        user_stats = tag_stats(user_stats, "user")
                        self._log_response(f"user (Turn {len(sessions[i])})", resp)
                        sessions[i].append({"role": "user", "content": resp})

                        turn_stats[i].append({
                            "turn": len(turn_stats[i]) + 1,
                            "user_stats": user_stats,
                            "tracker_stats": None,
                            "assistant_stats": None,
                        })

                        turn_stats[i][-1]["total_stats"] = sum_stats(user_stats)

                        msg_budget[i] -= 1

                        if msg_budget[i] == 0 or self._should_terminate_conversation(resp):
                            current_roles[i] = "terminated"
                            active.discard(i)
                        else:
                            current_roles[i] = "assistant"

                        # ── Tracker runs after user turn, before assistant ──
                        # This gives the assistant the current intent state
                        # based on what the user just said
                        if use_tracker and current_roles[i] == "assistant":
                            try:
                                new_state, tracker_stats = track_intent(
                                    sessions[i],
                                    client=tracker_client,
                                    task_desc=task_desc,
                                    previous_state=previous_states[i],
                                )
                                tracker_stats = tag_stats(tracker_stats, "tracker")
                                intent_states[i] = new_state
                                previous_states[i] = new_state  # Fix 4: carry forward
                                turn_stats[i][-1]["tracker_stats"] = tracker_stats
                                turn_stats[i][-1]["total_stats"] = sum_stats(user_stats, tracker_stats)
                                intent_histories[i].append({
                                    "turn": len(intent_histories[i]) + 1,
                                    "after_user_message": resp[:100] + "...",
                                    "intent_state": new_state
                                })
                                logger.info(
                                    f"[Tracker] Session {i} turn {len(intent_histories[i])}: "
                                    f"explicit_needs={new_state.get('explicit_needs')}, "
                                    f"latent_needs={new_state.get('latent_needs')}"
                                )
                            except Exception as e:
                                logger.error(f"[Tracker] Session {i} failed: {e}")

                pbar.update(1)

            if not active:
                break

            # ── ASSISTANT TURNS ────────────────────────────────────────────
            # Assistant sees intent_states[i] which was just updated
            # from the user's most recent message
            asst_idx = [i for i in active if current_roles[i] == "assistant"]
            if not asst_idx:
                continue

            num_asst = len(asst_idx)
            cutoff   = int(num_asst * dynapro_prompt_ratio)

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                fut_to_i = {}
                for rank, i in enumerate(asst_idx):
                    method_i = method if rank < cutoff else "none"
                    msgs_i = sessions[i]
                    if intent_system_base is not None:
                        # Intent placement at inference, identical to training (build_intent_messages):
                        #   - system message = original instructions + fixed INTENT_SYSTEM_EXPLANATION
                        #   - each user message carries the shared I_t of its own decision turn;
                        #     historical states keep their positions and nothing accumulates
                        # The tracker stays ON: it runs after every user turn and its I_t is stored
                        # in intent_histories[i]. The collaborator is called with method="none"
                        # because the states are already in the messages; "none" only skips the
                        # DynaPro user-template wrapping. It does NOT disable tracking.
                        # The stored conversation (sessions[i]) is not modified.
                        if intent_placement == "turn":
                            states_i = [h["intent_state"] for h in intent_histories[i]]
                            msgs_i = build_intent_messages(msgs_i, states_i, intent_system_base)
                        elif intent_placement == "system":
                            # LEGACY system-message placement, kept for reproducing earlier runs only
                            msgs_i = with_intent_system_message(msgs_i, intent_system_base, intent_states[i])
                        else:
                            raise ValueError(f"Unknown intent_placement: {intent_placement!r}")
                    collab_i = LLMCollaborator(
                        method=method_i,
                        region=region,
                        intent_state=intent_states[i],  # ← current I_t (template path only)
                        **assistant_generation_kwargs,
                    )
                    fut = pool.submit(collab_i, msgs_i)
                    fut_to_i[fut] = i

                results = {fut_to_i[f]: f.result() for f in fut_to_i}

            for i, (resp, asst_stats) in results.items():
                asst_stats = tag_stats(asst_stats, "assistant")
                self._log_response(f"assistant (Turn {len(sessions[i])})", resp)
                sessions[i].append({"role": "assistant", "content": resp})

                if turn_stats[i]:
                    entry = turn_stats[i][-1]
                    entry["assistant_stats"] = asst_stats
                    entry["total_stats"] = sum_stats(
                        entry["user_stats"], entry["tracker_stats"], asst_stats
                    )
                else:
                    # Assistant responded first (continuing a pre-seeded chat_history
                    # whose last message was from the user) — no user call happened
                    # in this invocation; tracker (if any) already ran in the initial
                    # tracker-run block above and created this entry — this branch is
                    # now only a fallback for use_tracker=False continuations.
                    turn_stats[i].append({
                        "turn": len(turn_stats[i]) + 1,
                        "user_stats": None,
                        "tracker_stats": None,
                        "assistant_stats": asst_stats,
                        "total_stats": asst_stats,
                    })

                msg_budget[i] -= 1

                if msg_budget[i] == 0:
                    current_roles[i] = "terminated"
                    active.discard(i)
                else:
                    current_roles[i] = "user"
            pbar.update(1)

        pbar.close()

        # ── Return format ──────────────────────────────────────────────────
        return [
            {
                "conversation":  sessions[i],
                "intent_states": intent_histories[i],
                "turn_stats":    turn_stats[i],
            }
            for i in range(num_samples)
        ]

    # ── Helper methods ─────────────────────────────────────────────────────────
    def _validate_session_inputs(
        self,
        task_desc: str,
        single_turn_prompt: str,
        max_new_turns: int,
        assistant_generation_kwargs: Optional[Dict[str, Any]] = None,
        user_generation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(task_desc, str) or not task_desc.strip():
            raise ValueError("`task_desc` must be a non-empty string.")
        if not isinstance(single_turn_prompt, str) or not single_turn_prompt.strip():
            raise ValueError("`single_turn_prompt` must be a non-empty string.")
        if not isinstance(max_new_turns, int) or max_new_turns < 0:
            raise ValueError("`max_new_turns` must be an integer >= 0.")
        if assistant_generation_kwargs.get("model") is None:
            raise ValueError("`assistant_generation_kwargs` must include a 'model' key.")
        if user_generation_kwargs.get("model") is None:
            raise ValueError("`user_generation_kwargs` must include a 'model' key.")

    def _determine_starting_role(self, chat_history: List[Dict[str, str]]) -> str:
        if chat_history and chat_history[-1]['role'] == 'user':
            return 'assistant'
        return 'user'

    def _should_terminate_conversation(self, response: str) -> bool:
        try:
            return TERMINATION_SIGNAL in response
        except Exception as e:
            logger.error(f"Error checking for chat termination: {e}")
            return False

    def _log_response(self, role: str, response: str) -> None:
        logger.info(f"[rank {os.environ.get('RANK', 0)}]{role.capitalize()}: {response}")

    def _batch_generate_with_vllm(self, *args, **kwargs):
        raise NotImplementedError("vllm support not implemented yet.")

    def _batch_generate_with_huggingface(self, *args, **kwargs):
        raise NotImplementedError("HuggingFace support not implemented yet.")