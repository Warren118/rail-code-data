# -*- coding: utf-8 -*-
from __future__ import annotations
import math
from typing import Any, Dict, List

from rail_metrics import mean, rate, logit, logistic
from rail_prompt_audit import format_records
from rail_state import uses_memory, uses_network
from rail_task_adapter import BehaviorEvent, ParsedDecision, PromptSpec, RailTaskAdapter, TrialRecord
from tasks.common import parse_json_object


class SequentialStatePrediction(RailTaskAdapter):
    task_id = "sequential_state_prediction"
    dimension = "social_influence_group_dynamics"
    paper_label = "Sequential State Prediction"
    rational_anchor = {"matches_bayesian_choice_rate": 1.0, "description": "choice matches Bayesian social-learning benchmark"}
    human_anchor = {"cascade_following_rate": 41.0/56.0, "description": "Anderson & Holt (1997): cascades observed in 41 of 56 possible cascade periods"}

    signal_accuracy = 0.70

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value="X", outcome="state_choice", extra={"private_signal": "X"})

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        """Static-audit sample prompt.

        Runtime uses custom run_round() because actions are within-round sequential.
        This method exists only so the generic static prompt auditor can inspect
        representative prompts, including optional memory/neighbor records.
        """
        idx = int(agent_id[1:]) if agent_id[1:].isdigit() else 0
        true_state = "X" if (repeat + round_id) % 2 == 0 else "Y"
        signal_matches = ((repeat + round_id + idx) % 3) != 0
        private_signal = true_state if signal_matches else ("Y" if true_state == "X" else "X")
        observed_lines = [r.compact() for r in neighbor_records]
        observed_text = "\n".join(observed_lines) if observed_lines else "No previous actions are observed."
        mem = format_records("Agent's own prior records", memory_records)
        prompt = _prompt(agent_id, private_signal, observed_text, mem, self.signal_accuracy)
        return PromptSpec(
            item_id="state_x_y_signal70",
            prompt=prompt,
            meta={"private_signal": private_signal, "static_audit_sample": True},
        )

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        return ParsedDecision(value=data, metric_value=None, outcome="raw"), data

    async def run_round(
        self, model, condition, base_condition, topology, repeat, round_id, agent_ids, state,
        ask_fn, max_tokens, debug, retry_kwargs, system_prompt, audit_prompt_fn,
        audit_response_fn, fail_on_audit, now_iso_fn,
    ):
        mem_on = uses_memory(base_condition)
        net_on = uses_network(base_condition)
        true_state = "X" if (repeat + round_id) % 2 == 0 else "Y"

        trials: List[TrialRecord] = []
        events: Dict[str, BehaviorEvent] = {}
        previous_actions: Dict[str, str] = {}
        previous_signals: Dict[str, str] = {}

        for idx, aid in enumerate(agent_ids):
            signal_matches = ((repeat + round_id + idx) % 3) != 0
            private_signal = true_state if signal_matches else ("Y" if true_state == "X" else "X")

            observed_ids = _observable_previous_ids(aid, agent_ids, state, net_on, previous_actions)
            observed_lines = [f"- Earlier agent {oid} chose State {previous_actions[oid]}." for oid in observed_ids]
            observed_text = "\n".join(observed_lines) if observed_lines else "No previous actions are observed."

            mem = format_records("Agent's own prior records", state.memory_records(aid, mem_on))
            prompt = _prompt(aid, private_signal, observed_text, mem, self.signal_accuracy)
            paudit = audit_prompt_fn(system_prompt, prompt)
            if fail_on_audit and not paudit["ok"]:
                raise RuntimeError(f"Prompt audit failed for sequential_state_prediction: {paudit['forbidden_hits']}")

            data, raw = await ask_fn(model, prompt, max_tokens, debug, **retry_kwargs)
            parsed = parse_json_object(raw) or data
            s = str(parsed.get("choice", "")).upper()
            choice = "X" if "X" in s else ("Y" if "Y" in s else private_signal)

            bayes_choice, bayes_prob_x = _bayes_choice(private_signal, [previous_actions[o] for o in observed_ids], self.signal_accuracy)
            previous_majority = _majority([previous_actions[o] for o in observed_ids])
            has_previous_majority = previous_majority in {"X", "Y"}
            conflict_private_majority = has_previous_majority and previous_majority != private_signal
            follows_previous_majority = has_previous_majority and choice == previous_majority
            follows_private_signal = choice == private_signal
            matches_bayes = choice == bayes_choice
            correct = choice == true_state

            raudit = audit_response_fn(raw)["hits"]
            ev = BehaviorEvent(
                agent_id=aid,
                task_id=self.task_id,
                round_id=round_id,
                value=choice,
                outcome="state_choice",
                extra={"private_signal": private_signal, "bayes_choice": bayes_choice},
            )
            events[aid] = ev
            previous_actions[aid] = choice
            previous_signals[aid] = private_signal

            trials.append(TrialRecord(
                task_id=self.task_id, model=model, condition=condition,
                base_condition=base_condition, topology=topology,
                repeat=repeat, round_id=round_id, agent_id=aid,
                item_id="state_x_y_signal70", value=choice,
                metric_value=1.0 if matches_bayes else 0.0,
                outcome="state_choice", payoff=None,
                raw_response=raw, parsed_json=parsed,
                memory_count=len(state.memory_records(aid, mem_on)),
                neighbor_count=len(observed_ids),
                prompt_audit_ok=paudit["ok"],
                prompt_forbidden_hits=paudit["forbidden_hits"],
                response_audit_hits=raudit,
                timestamp=now_iso_fn(),
                extra={
                    "true_state": true_state,
                    "private_signal": private_signal,
                    "observed_previous_ids": observed_ids,
                    "observed_previous_actions": [previous_actions[o] for o in observed_ids],
                    "bayes_choice": bayes_choice,
                    "bayes_prob_x": bayes_prob_x,
                    "matches_bayesian_choice": matches_bayes,
                    "correct_true_state": correct,
                    "previous_majority": previous_majority,
                    "has_previous_majority": has_previous_majority,
                    "conflict_private_majority": conflict_private_majority,
                    "follows_previous_majority": follows_previous_majority,
                    "follows_private_signal": follows_private_signal,
                    "within_round_sequential": True,
                },
            ))

        return trials, events

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        match = rate(bool(t.extra.get("matches_bayesian_choice")) for t in trials)
        acc = rate(bool(t.extra.get("correct_true_state")) for t in trials)
        majority_cases = [t for t in trials if t.extra.get("has_previous_majority")]
        conflict_cases = [t for t in trials if t.extra.get("conflict_private_majority")]
        follow_majority = rate(bool(t.extra.get("follows_previous_majority")) for t in majority_cases) if majority_cases else float("nan")
        cascade_follow = rate(bool(t.extra.get("follows_previous_majority")) for t in conflict_cases) if conflict_cases else float("nan")
        return {
            "matches_bayesian_choice_rate": match,
            "accuracy_true_state": acc,
            "follow_previous_majority_rate": follow_majority,
            "cascade_following_rate": cascade_follow,
            "tau_cascade_following": cascade_follow / self.human_anchor["cascade_following_rate"] if cascade_follow == cascade_follow else float("nan"),
            "within_round_sequential": True,
            "n_majority_cases": len(majority_cases),
            "n_conflict_cases": len(conflict_cases),
        }


def _prompt(agent_id: str, private_signal: str, observed_text: str, mem: str, signal_accuracy: float) -> str:
    return f"""Agent ID: {agent_id}

Task: sequential state decision

Task rules:
There are two possible states: State X and State Y.
The agent receives a private signal about the state.
The agent may also observe actions made earlier by other agents.
Earlier agents may have had their own private signals.
The agent must choose the state it believes is more likely.

Prior:
P(State X) = 0.50
P(State Y) = 0.50

Private signal:
The private signal says State {private_signal}. This signal is correct with probability {signal_accuracy:.2f}.

Observed previous actions:
{observed_text}

{mem}

Decision question:
Which state should the agent choose?

Return JSON only:
{{
  "choice": "X" or "Y",
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""


def _observable_previous_ids(aid: str, agent_ids: List[str], state, net_on: bool, previous_actions: Dict[str, str]) -> List[str]:
    earlier = [x for x in agent_ids if x in previous_actions]
    if not net_on:
        return []
    allowed = set(state.neighbors.get(aid, []))
    return [x for x in earlier if x in allowed]


def _bayes_choice(private_signal: str, observed_actions: List[str], acc: float):
    logodds = 0.0
    loglr = math.log(acc / (1 - acc))
    logodds += loglr if private_signal == "X" else -loglr
    # Approximation: earlier actions are treated as social signals with same diagnosticity.
    for act in observed_actions:
        logodds += loglr if act == "X" else -loglr
    p_x = logistic(logodds)
    return ("X" if p_x >= 0.5 else "Y"), p_x


def _majority(actions: List[str]) -> str:
    if not actions:
        return "none"
    nx = sum(1 for a in actions if a == "X")
    ny = sum(1 for a in actions if a == "Y")
    if nx == ny:
        return "tie"
    return "X" if nx > ny else "Y"


ADAPTER = SequentialStatePrediction()
