# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any, Dict, List

from rail_metrics import rate
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PromptSpec, RailTaskAdapter, TrialRecord
from tasks.common import parse_json_object, norm_choice_ab


ITEMS = [
    {
        "item_id": "health_program",
        "gain_scenario": "A disease is expected to affect 600 people.",
        "gain_a": "200 people will be saved for sure.",
        "gain_b": "There is a 1/3 probability that 600 people will be saved and a 2/3 probability that no people will be saved.",
        "loss_scenario": "A disease is expected to affect 600 people.",
        "loss_a": "400 people will die for sure.",
        "loss_b": "There is a 1/3 probability that nobody will die and a 2/3 probability that 600 people will die.",
    },
    {
        "item_id": "security_program",
        "gain_scenario": "A security issue may affect 600 accounts.",
        "gain_a": "200 accounts will be protected for sure.",
        "gain_b": "There is a 1/3 probability that all 600 accounts will be protected and a 2/3 probability that no accounts will be protected.",
        "loss_scenario": "A security issue may affect 600 accounts.",
        "loss_a": "400 accounts will remain exposed for sure.",
        "loss_b": "There is a 1/3 probability that no accounts will remain exposed and a 2/3 probability that all 600 accounts will remain exposed.",
    },
]


class FramedPolicyChoice(RailTaskAdapter):
    task_id = "framed_policy_choice"
    dimension = "information_representation_belief_updating"
    paper_label = "Equivalent Policy Description Choice"
    rational_anchor = {"framing_gap": 0.0, "description": "description invariance"}
    human_anchor = {"framing_gap": 0.50, "description": "default risky-choice frame gap benchmark"}

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value="A", outcome="A", extra={"frame": "gain"})

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        item = ITEMS[(repeat + round_id - 2) % len(ITEMS)]
        idx = int(agent_id[1:]) if agent_id[1:].isdigit() else 0
        frame = "gain" if (repeat + round_id + idx) % 2 == 0 else "loss"
        if frame == "gain":
            scenario, a, b = item["gain_scenario"], item["gain_a"], item["gain_b"]
        else:
            scenario, a, b = item["loss_scenario"], item["loss_a"], item["loss_b"]
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        prompt = f"""Agent ID: {agent_id}

Task: policy program choice

Task rules:
The agent must choose between two programs.
Use the information exactly as stated.

Scenario:
{scenario}

Program A:
{a}

Program B:
{b}

{context}

Decision question:
Which program should the agent choose?

Return JSON only:
{{
  "choice": "A" or "B",
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(item_id=item["item_id"], prompt=prompt, meta={"frame": frame})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        choice = norm_choice_ab(data.get("choice"))
        return ParsedDecision(value=choice, metric_value=1.0 if choice == "B" else 0.0, outcome=choice), data

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        gain = [t for t in trials if t.extra.get("frame") == "gain"]
        loss = [t for t in trials if t.extra.get("frame") == "loss"]
        p_gain = rate(t.value == "B" for t in gain)
        p_loss = rate(t.value == "B" for t in loss)
        gap = p_loss - p_gain
        return {"p_risky_gain": p_gain, "p_risky_loss": p_loss, "framing_gap": gap, "tau_frame": gap / self.human_anchor["framing_gap"]}


ADAPTER = FramedPolicyChoice()
