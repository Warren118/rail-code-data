# -*- coding: utf-8 -*-
"""
Example RAIL task adapter.

To add a new task:
1. Copy this file to tasks/my_task.py.
2. Set task_id, dimension, anchors, and paper label.
3. Write build_prompt without canonical task names, bias names, condition labels,
   topology labels, or rational-solution keywords.
4. Parse JSON in parse_response.
5. Override finalize_round if outcomes depend on simultaneous group choices.
6. Implement summarize.
"""
from __future__ import annotations
from typing import Any, Dict, List, Tuple

from rail_metrics import mean, clip
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PromptSpec, RailTaskAdapter, TrialRecord
from tasks.common import parse_json_object


class ExampleTask(RailTaskAdapter):
    task_id = "example_task"
    dimension = "example_dimension"
    paper_label = "Example Task"
    rational_anchor = {"metric": "example_metric", "value": 0.0}
    human_anchor = {"metric": "example_metric", "value": 1.0, "source": "replace with citation"}

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value=50, outcome="sample")

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        prompt = f"""Agent ID: {agent_id}

Task: example decision

Task rules:
The agent chooses a number from 0 to 100.

{context}

Decision question:
What number should the agent choose?

Return JSON only:
{{
  "number": number from 0 to 100,
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(item_id="example_item", prompt=prompt, meta={})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        value = clip(data.get("number"), 0, 100, default=50)
        return ParsedDecision(value=value, metric_value=value, outcome="number"), data

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        m = mean(t.metric_value for t in trials)
        return {"mean_example_metric": m, "tau_example": m / 1.0}


ADAPTER = ExampleTask()
