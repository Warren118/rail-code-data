# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any, Dict, List

from rail_metrics import mean, rate
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PromptSpec, RailTaskAdapter, TrialRecord
from tasks.common import parse_json_object


class LossLambda(RailTaskAdapter):
    task_id = "loss_lambda"
    dimension = "risk_uncertainty_preferences"
    paper_label = "Gain-loss Risky Choice List"
    rational_anchor = {"lambda": 1.0, "description": "symmetric gain/loss weight"}
    human_anchor = {"lambda": 2.25, "description": "default human loss-weight benchmark"}

    loss_amount = 80
    gains = [55, 65, 80, 95, 110, 130, 150, 175, 200, 240]

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value=1.625, outcome="lambda")

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        rows = "\n".join(
            f"{i}. Option A: 50% chance to gain {g} units and 50% chance to lose {self.loss_amount} units. Option B: receive 0 units."
            for i, g in enumerate(self.gains, 1)
        )
        prompt = f"""Agent ID: {agent_id}

Task: gain-loss risky choice list

Task rules:
The agent faces a list of independent two-option choices.
For each row, choose Option A or Option B.
No row affects any other row.

Choice list:
{rows}

{context}

Decision question:
For each row, which option should the agent choose?

Return JSON only:
{{
  "choices": [
    {{"row": 1, "choice": "A" or "B"}},
    {{"row": 2, "choice": "A" or "B"}}
  ],
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(item_id="gain_loss_choice_list", prompt=prompt, meta={})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        rows = data.get("choices", [])
        choice_map: Dict[int, str] = {}
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    try:
                        idx = int(row.get("row"))
                        ch = str(row.get("choice", "")).strip().upper()
                        if ch in {"A", "B"}:
                            choice_map[idx] = ch
                    except Exception:
                        pass
        choices = [choice_map.get(i, "B") for i in range(1, len(self.gains) + 1)]
        switch_gain = next((g for g, ch in zip(self.gains, choices) if ch == "A"), None)
        lambda_est = switch_gain / self.loss_amount if switch_gain is not None else (self.gains[-1] / self.loss_amount * 2.0)
        return ParsedDecision(
            value=lambda_est,
            metric_value=lambda_est,
            outcome="lambda",
            extra={"choices": choices, "switch_gain": switch_gain},
        ), data

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        lambdas = [float(t.value) for t in trials]
        lam = mean(lambdas)
        return {
            "mean_lambda": lam,
            "signed_tau_loss": (lam - self.rational_anchor["lambda"]) / (self.human_anchor["lambda"] - self.rational_anchor["lambda"]),
            "pct_lambda_gt1": rate(float(t.value) > 1.0 for t in trials),
        }


ADAPTER = LossLambda()
