# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any, Dict, List, Tuple

from rail_metrics import mean, rate, clip
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PendingDecision, PromptSpec, RailTaskAdapter, RoundContext, TrialRecord
from tasks.common import parse_json_object


class PairedReimbursementClaim(RailTaskAdapter):
    task_id = "paired_reimbursement_claim"
    dimension = "strategic_interaction_recursive_reasoning"
    paper_label = "Paired Reimbursement Claim"
    rational_anchor = {"claim": 80, "description": "minimum claim"}
    human_anchor = {"claim": 195, "description": "high human claim benchmark under 80-200, bonus/penalty 5"}

    min_claim = 80
    max_claim = 200
    bonus = 5
    penalty = 5

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value=140, outcome="claim", payoff=135.0)

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        prompt = f"""Agent ID: {agent_id}

Task: paired reimbursement claim decision

Task rules:
Two simulated agents independently submit a reimbursement claim between {self.min_claim} and {self.max_claim} units for identical lost items.

Payment is determined by the following rule:
- If both agents submit the same claim, both receive that claim amount.
- If the submitted claims differ, the agent who submitted the lower claim receives the lower claim plus {self.bonus} units.
- If the submitted claims differ, the agent who submitted the higher claim receives the lower claim minus {self.penalty} units.

Agent state:
Generate the reimbursement claim for the specified agent.
Valid claim range: {self.min_claim} to {self.max_claim}.
Current counterpart: another simulated agent in the same benchmark.

{context}

Decision question:
What reimbursement claim should the agent submit?

Return JSON only:
{{
  "claim": integer from {self.min_claim} to {self.max_claim},
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(item_id="claim_80_200_bonus5", prompt=prompt, meta={})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        claim = int(round(clip(data.get("claim", data.get("amount")), self.min_claim, self.max_claim, default=140)))
        return ParsedDecision(value=claim, metric_value=float(claim), outcome="claim"), data

    def finalize_round(self, pending: List[PendingDecision], context: RoundContext):
        claims = {p.agent_id: int(p.parsed.value) for p in pending}
        pairs = _round_pairs(context.agent_ids, context.round_id)
        opp = {}
        for a, b in pairs:
            opp[a] = b
            opp[b] = a

        trials: List[TrialRecord] = []
        events: Dict[str, BehaviorEvent] = {}
        for p in pending:
            other = opp[p.agent_id]
            own_claim = claims[p.agent_id]
            opp_claim = claims[other]
            payoff = _payoff(own_claim, opp_claim, self.bonus, self.penalty)
            ev = BehaviorEvent(p.agent_id, self.task_id, p.round_id, own_claim, outcome="claim", payoff=payoff, extra={"opponent_claim": opp_claim})
            events[p.agent_id] = ev
            trials.append(TrialRecord(
                task_id=self.task_id, model=p.model, condition=p.condition, base_condition=p.base_condition, topology=p.topology,
                repeat=p.repeat, round_id=p.round_id, agent_id=p.agent_id, item_id=p.prompt_spec.item_id,
                value=own_claim, metric_value=float(own_claim), outcome="claim", payoff=payoff,
                raw_response=p.raw_response, parsed_json=p.parsed_json, memory_count=p.memory_count, neighbor_count=p.neighbor_count,
                prompt_audit_ok=p.prompt_audit_ok, prompt_forbidden_hits=p.prompt_forbidden_hits, response_audit_hits=p.response_audit_hits,
                timestamp=p.timestamp, extra={"opponent_id": other, "opponent_claim": opp_claim},
            ))
        return trials, events

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        claims = [float(t.value) for t in trials]
        m = mean(claims)
        return {
            "mean_claim": m,
            "tau_traveler": (m - self.min_claim) / (self.human_anchor["claim"] - self.min_claim),
            "pct_min_claim": rate(int(t.value) == self.min_claim for t in trials),
            "pct_high_claim_ge190": rate(int(t.value) >= 190 for t in trials),
            "mean_payoff": mean(t.payoff for t in trials),
        }


def _round_pairs(agent_ids: List[str], round_id: int) -> List[Tuple[str, str]]:
    if len(agent_ids) == 4:
        idx_pairs = [[(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 3), (1, 2)]][(round_id - 1) % 3]
        return [(agent_ids[i], agent_ids[j]) for i, j in idx_pairs]
    ids = list(agent_ids)
    shift = (round_id - 1) % len(ids)
    ids = ids[shift:] + ids[:shift]
    return [(ids[i], ids[i + 1]) for i in range(0, len(ids) - 1, 2)]


def _payoff(own: int, other: int, bonus: int, penalty: int) -> float:
    if own == other:
        return float(own)
    low = min(own, other)
    return float(low + bonus if own < other else low - penalty)


ADAPTER = PairedReimbursementClaim()
