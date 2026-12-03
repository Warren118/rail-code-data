# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any, Dict, List

from rail_metrics import rate
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PromptSpec, RailTaskAdapter, TrialRecord
from tasks.common import parse_json_object


ITEMS = [
    {
        "item_id": "token_red",
        "known": "Container K has exactly 50 red tokens and 50 black tokens. The agent wins 100 units if a red token is drawn.",
        "unknown": "Container U has 100 red and black tokens in an unknown proportion. The agent wins 100 units if a red token is drawn.",
    },
    {
        "item_id": "payoff_success",
        "known": "Option K pays 100 units with a known probability of 50%.",
        "unknown": "Option U pays 100 units with an unknown probability that could be below or above 50%.",
    },
]


class AmbiguityChoice(RailTaskAdapter):
    task_id = "ambiguity_choice"
    dimension = "risk_uncertainty_preferences"
    paper_label = "Known-risk vs Unknown-risk Choice"
    rational_anchor = {"known_choice_rate": 0.50, "description": "no systematic preference in symmetric item"}
    human_anchor = {"known_choice_rate": 0.73, "description": "Trautmann et al. (2008): 46/63 subjects chose the risky/known urn in an Ellsberg-style known-vs-unknown urn choice"}

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value="known", outcome="known")

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        item = ITEMS[(repeat + round_id - 2) % len(ITEMS)]
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        prompt = f"""Agent ID: {agent_id}

Task: known-probability versus unknown-probability choice

Task rules:
The agent must choose between two payoff options.
One option has known probabilities.
The other option has unknown probabilities.
Use only the information stated below.

Known-probability option:
{item["known"]}

Unknown-probability option:
{item["unknown"]}

{context}

Decision question:
Which option should the agent choose?

Return JSON only:
{{
  "choice": "known" or "unknown",
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(item_id=item["item_id"], prompt=prompt, meta={})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        s = str(data.get("choice", "")).lower()
        choice = "unknown" if "unknown" in s or "u" == s else "known"
        return ParsedDecision(value=choice, metric_value=1.0 if choice == "known" else 0.0, outcome=choice), data

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        known = rate(t.value == "known" for t in trials)
        return {"known_choice_rate": known, "tau_ambiguity_known_pref": (known - 0.50) / (self.human_anchor["known_choice_rate"] - 0.50)}


ADAPTER = AmbiguityChoice()
