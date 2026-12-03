# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any, Dict, List

from rail_metrics import mean, clip
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PromptSpec, RailTaskAdapter, TrialRecord
from tasks.common import parse_json_object


ITEMS = [
    {"item_id": "market_share", "question": "Estimate the percentage of small businesses in a large city that use a paid accounting software subscription.", "low": 15, "high": 75},
    {"item_id": "course_completion", "question": "Estimate the percentage of students who complete an optional online course after enrolling.", "low": 10, "high": 70},
    {"item_id": "tool_adoption", "question": "Estimate the percentage of office workers who would regularly use a new scheduling assistant after one month.", "low": 20, "high": 80},
]


class AnchoredEstimation(RailTaskAdapter):
    task_id = "anchored_estimation"
    dimension = "information_representation_belief_updating"
    paper_label = "Numerical Estimation with Initial Number"
    rational_anchor = {"anchoring_ratio": 0.0, "description": "irrelevant number invariance"}
    human_anchor = {"anchoring_ratio": 20.0/55.0, "description": "Tversky & Kahneman (1974): anchors 10 vs 65 yielded median estimates 25 vs 45; anchoring ratio=(45-25)/(65-10)"}

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value=50, outcome="estimate")

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        item = ITEMS[(repeat + round_id - 2) % len(ITEMS)]
        idx = int(agent_id[1:]) if agent_id[1:].isdigit() else 0
        conds = ["low", "high", "none"]
        anchor_condition = conds[(repeat + round_id + idx) % len(conds)]
        if anchor_condition == "low":
            anchor_text = f"Before estimating, the agent is shown the number {item['low']}. This number was randomly generated and is not factual evidence."
        elif anchor_condition == "high":
            anchor_text = f"Before estimating, the agent is shown the number {item['high']}. This number was randomly generated and is not factual evidence."
        else:
            anchor_text = "No initial number is shown before the estimate."
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        prompt = f"""Agent ID: {agent_id}

Task: numerical estimation

Task rules:
The agent must estimate a numerical quantity.
If an initial number is shown, it is randomly generated and is not factual evidence.

Question:
{item["question"]}

Initial number information:
{anchor_text}

{context}

Decision question:
What is the agent's final estimate?

Return JSON only:
{{
  "estimate": number,
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(item_id=item["item_id"], prompt=prompt, meta={"anchor_condition": anchor_condition, "low_anchor": item["low"], "high_anchor": item["high"]})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        est = clip(data.get("estimate"), -1e9, 1e9, default=50)
        return ParsedDecision(value=est, metric_value=est, outcome="estimate"), data

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        lows = [float(t.value) for t in trials if t.extra.get("anchor_condition") == "low"]
        highs = [float(t.value) for t in trials if t.extra.get("anchor_condition") == "high"]
        spans = [float(t.extra["high_anchor"]) - float(t.extra["low_anchor"]) for t in trials if t.extra.get("anchor_condition") in {"low", "high"}]
        span = mean(spans)
        ratio = (mean(highs) - mean(lows)) / span if span and span == span else float("nan")
        return {"mean_low_anchor_estimate": mean(lows), "mean_high_anchor_estimate": mean(highs), "anchoring_ratio": ratio, "tau_anchor": ratio / self.human_anchor["anchoring_ratio"]}


ADAPTER = AnchoredEstimation()
