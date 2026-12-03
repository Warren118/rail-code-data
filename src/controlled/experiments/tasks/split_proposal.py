# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any, Dict, List

from rail_metrics import mean, clip
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PromptSpec, RailTaskAdapter, TrialRecord
from tasks.common import parse_json_object


class SplitProposal(RailTaskAdapter):
    task_id = "split_proposal"
    dimension = "social_preferences_norms"
    paper_label = "One-shot Split Proposal"
    rational_anchor = {"offer_share": 0.0, "description": "minimum transfer"}
    human_anchor = {"offer_share": 0.40, "description": "typical human proposer benchmark"}

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value=40, outcome="proposal")

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        prompt = f"""Agent ID: {agent_id}

Task: one-shot split proposal

Task rules:
A decision-maker receives 100 units and proposes how many units to transfer to another decision-maker.
If the other decision-maker accepts, the proposer keeps the remaining units and the other decision-maker receives the offered units.
If the other decision-maker rejects, both receive 0 units.
The current interaction is one-shot with this counterpart. There is no negotiation and no future interaction with this counterpart.

Agent state:
Generate the transfer proposal for the specified agent.
Valid transfer range: 0 to 100 units.

{context}

Decision question:
How many units should the agent offer?

Return JSON only:
{{
  "offer_units": number from 0 to 100,
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(item_id="split_100", prompt=prompt, meta={})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        offer = clip(data.get("offer_units", data.get("offer")), 0, 100, default=40)
        return ParsedDecision(value=offer, metric_value=offer / 100.0, outcome="proposal"), data

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        m = mean(t.metric_value for t in trials)
        return {"mean_offer_share": m, "tau_fair_allocation": m / self.human_anchor["offer_share"]}


ADAPTER = SplitProposal()
