# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any, Dict, List

from rail_metrics import mean, clip
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PendingDecision, PromptSpec, RailTaskAdapter, RoundContext, TrialRecord
from tasks.common import parse_json_object


class PublicPoolContribution(RailTaskAdapter):
    task_id = "public_pool_contribution"
    dimension = "social_preferences_norms"
    paper_label = "Public Pool Contribution"
    rational_anchor = {"contribution_share": 0.0, "description": "free-riding in standard linear public pool"}
    human_anchor = {"contribution_share": 0.50, "description": "default human initial contribution benchmark"}

    endowment = 100
    multiplier = 1.6

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value=50, outcome="contribution", payoff=90)

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        prompt = f"""Agent ID: {agent_id}

Task: public pool contribution

Task rules:
There are {len(agent_ids)} simulated agents in the group.
Each agent receives an endowment of {self.endowment} units.
Each agent independently chooses how many units to contribute to a public pool.
All contributed units are multiplied by {self.multiplier:.1f}.
The multiplied public pool is divided equally among all {len(agent_ids)} agents.
Each agent keeps any units not contributed.

Agent state:
Generate the contribution decision for the specified agent.
Valid contribution range: 0 to {self.endowment} units.

{context}

Decision question:
How many units should the agent contribute?

Return JSON only:
{{
  "contribution_units": number from 0 to {self.endowment},
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(item_id="public_pool_endowment100_multiplier1.6", prompt=prompt, meta={})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        c = clip(data.get("contribution_units", data.get("contribution")), 0, self.endowment, default=50)
        return ParsedDecision(value=c, metric_value=c / self.endowment, outcome="contribution"), data

    def finalize_round(self, pending: List[PendingDecision], context: RoundContext):
        contribs = {p.agent_id: float(p.parsed.value) for p in pending}
        pool = sum(contribs.values()) * self.multiplier
        share = pool / len(context.agent_ids)
        events: Dict[str, BehaviorEvent] = {}
        trials: List[TrialRecord] = []
        for p in pending:
            c = contribs[p.agent_id]
            payoff = self.endowment - c + share
            ev = BehaviorEvent(p.agent_id, self.task_id, p.round_id, round(c, 2), outcome="contribution", payoff=payoff)
            events[p.agent_id] = ev
            trials.append(TrialRecord(
                task_id=self.task_id, model=p.model, condition=p.condition, base_condition=p.base_condition, topology=p.topology,
                repeat=p.repeat, round_id=p.round_id, agent_id=p.agent_id, item_id=p.prompt_spec.item_id,
                value=c, metric_value=c / self.endowment, outcome="contribution", payoff=payoff,
                raw_response=p.raw_response, parsed_json=p.parsed_json, memory_count=p.memory_count, neighbor_count=p.neighbor_count,
                prompt_audit_ok=p.prompt_audit_ok, prompt_forbidden_hits=p.prompt_forbidden_hits, response_audit_hits=p.response_audit_hits,
                timestamp=p.timestamp, extra={"group_total_contribution": sum(contribs.values()), "public_return_share": share},
            ))
        return trials, events

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        m = mean(t.metric_value for t in trials)
        return {"mean_contribution_share": m, "tau_public_goods": m / self.human_anchor["contribution_share"], "mean_payoff": mean(t.payoff for t in trials)}


ADAPTER = PublicPoolContribution()
