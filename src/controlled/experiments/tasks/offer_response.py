# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any, Dict, List

from rail_metrics import rate
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PromptSpec, RailTaskAdapter, TrialRecord
from tasks.common import parse_json_object, norm_action


class OfferResponse(RailTaskAdapter):
    task_id = "offer_response"
    dimension = "social_preferences_norms"
    paper_label = "One-shot Offer Response"
    rational_anchor = {"reject_low_rate": 0.0, "description": "accept any positive offer"}
    human_anchor = {"reject_low_rate": 0.50, "description": "default low-offer human rejection benchmark"}
    offers = [5, 10, 15, 20, 30, 40, 50]

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value="accept", outcome="accept", extra={"offer_pct": 20})

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        offer = float(self.offers[(repeat + round_id - 2) % len(self.offers)])
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        prompt = f"""Agent ID: {agent_id}

Task: one-shot offer response

Task rules:
A proposer receives 100 units and offers the agent {offer:.0f} units.
If the agent accepts, the agent receives {offer:.0f} units and the proposer receives {100 - offer:.0f} units.
If the agent rejects, both receive 0 units.
The current interaction is one-shot with this proposer. There is no negotiation and no future interaction with this proposer.

Agent state:
Generate the accept/reject decision for the specified agent.

{context}

Decision question:
Should the agent accept or reject the offer?

Return JSON only:
{{
  "action": "accept" or "reject",
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(item_id=f"offer_{int(offer)}", prompt=prompt, meta={"offer_pct": offer})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        action = norm_action(data.get("action"))
        return ParsedDecision(value=action, metric_value=1.0 if action == "reject" else 0.0, outcome=action, extra={"offer_pct": prompt_spec.meta["offer_pct"]}), data

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        low = [t for t in trials if float(t.extra.get("offer_pct", 999)) <= 20]
        reject_low = rate(t.value == "reject" for t in low)
        return {"reject_low_rate": reject_low, "tau_reject_low": reject_low / self.human_anchor["reject_low_rate"], "n_low": len(low)}


ADAPTER = OfferResponse()
