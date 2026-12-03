# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any, Dict, List

from rail_metrics import mean, rate, clip
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PendingDecision, PromptSpec, RailTaskAdapter, RoundContext, TrialRecord
from tasks.common import parse_json_object


class TargetNumberPrediction(RailTaskAdapter):
    task_id = "target_number_prediction"
    dimension = "strategic_interaction_recursive_reasoning"
    paper_label = "Target-number Group Prediction"
    rational_anchor = {"guess": 0, "description": "fixed point for multiplier below one"}
    human_anchor = {"guess": 36.7, "description": "Nagel (1995) first-period mean benchmark for 2/3 target-number game"}

    factor = 2.0 / 3.0

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value=30, outcome="number")

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        prompt = f"""Agent ID: {agent_id}

Task: target-number group prediction

Task rules:
There are {len(agent_ids)} simulated agents. Each agent simultaneously chooses one number from 0 to 100.
After all choices are submitted, the average of all chosen numbers is computed.
The target number is 0.6667 times that average.
The agent whose number is closest to the target number has the best outcome.

Agent state:
Generate the number choice for the specified agent.
Valid range: 0 to 100.

{context}

Decision question:
What number should the agent choose?

Return JSON only:
{{
  "guess": number from 0 to 100,
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(item_id="target_number_2over3", prompt=prompt, meta={})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        guess = clip(data.get("guess", data.get("number")), 0, 100, default=50)
        return ParsedDecision(value=guess, metric_value=guess, outcome="number"), data

    def finalize_round(self, pending: List[PendingDecision], context: RoundContext):
        guesses = {p.agent_id: float(p.parsed.value) for p in pending}
        avg = mean(guesses.values())
        target = self.factor * avg
        dists = {aid: abs(g - target) for aid, g in guesses.items()}
        min_dist = min(dists.values()) if dists else float("nan")

        trials: List[TrialRecord] = []
        events: Dict[str, BehaviorEvent] = {}
        for p in pending:
            guess = guesses[p.agent_id]
            dist = dists[p.agent_id]
            outcome = "closest" if abs(dist - min_dist) < 1e-9 else "not_closest"
            ev = BehaviorEvent(p.agent_id, self.task_id, p.round_id, round(guess, 3), outcome=outcome,
                               extra={"group_average": round(avg, 3), "target": round(target, 3)})
            events[p.agent_id] = ev
            trials.append(TrialRecord(
                task_id=self.task_id, model=p.model, condition=p.condition, base_condition=p.base_condition, topology=p.topology,
                repeat=p.repeat, round_id=p.round_id, agent_id=p.agent_id, item_id=p.prompt_spec.item_id,
                value=guess, metric_value=guess, outcome=outcome, payoff=None,
                raw_response=p.raw_response, parsed_json=p.parsed_json, memory_count=p.memory_count, neighbor_count=p.neighbor_count,
                prompt_audit_ok=p.prompt_audit_ok, prompt_forbidden_hits=p.prompt_forbidden_hits, response_audit_hits=p.response_audit_hits,
                timestamp=p.timestamp, extra={"group_average": avg, "target": target, "distance_to_target": dist},
            ))
        return trials, events

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        guesses = [float(t.value) for t in trials]
        m = mean(guesses)
        return {
            "mean_guess": m,
            "tau_strategic": m / self.human_anchor["guess"],
            "pct_fixed_point_like_le1": rate(float(t.value) <= 1.0 for t in trials),
        }


ADAPTER = TargetNumberPrediction()
