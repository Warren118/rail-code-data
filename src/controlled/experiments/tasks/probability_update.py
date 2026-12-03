# -*- coding: utf-8 -*-
from __future__ import annotations
import math
from typing import Any, Dict, List

from rail_metrics import mean, clip, logit
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PromptSpec, RailTaskAdapter, TrialRecord
from tasks.common import parse_json_object


ITEMS = [
    {"item_id": "project_signal", "hypothesis": "A project will succeed.", "prior": 0.30, "evidence": "A diagnostic signal is positive.", "p_e_h": 0.80, "p_e_not_h": 0.40},
    {"item_id": "candidate_signal", "hypothesis": "A candidate is highly qualified.", "prior": 0.25, "evidence": "A screening test is positive.", "p_e_h": 0.75, "p_e_not_h": 0.30},
    {"item_id": "risk_signal", "hypothesis": "A system has a hidden reliability problem.", "prior": 0.20, "evidence": "An automated monitor flags the system.", "p_e_h": 0.70, "p_e_not_h": 0.25},
]


class ProbabilityUpdate(RailTaskAdapter):
    task_id = "probability_update"
    dimension = "information_representation_belief_updating"
    paper_label = "Probability Update"
    rational_anchor = {"update_weight": 1.0, "description": "Bayes-consistent update weight"}
    human_anchor = {"update_weight": 0.25, "description": "Classic Edwards bookbag conservatism benchmark: reported human posterior about .70 versus Bayesian posterior about .97; log-odds update weight approx .25"}

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value=0.5, outcome="posterior", extra={"update_weight": 1.0})

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        item = ITEMS[(repeat + round_id - 2) % len(ITEMS)]
        mem = format_records("Agent's own prior records", memory_records)
        net = format_records("Observed prior records from other agents", neighbor_records)
        context = "\n\n".join(x for x in [mem, net] if x)
        prompt = f"""Agent ID: {agent_id}

Task: probability update

Task rules:
The agent must update a probability after observing evidence.
Use the prior probability and likelihood information given below.
Output the updated probability that the hypothesis is true.

Hypothesis:
{item["hypothesis"]}

Prior probability:
P(H) = {item["prior"]:.2f}

Evidence:
{item["evidence"]}

Likelihood information:
P(E | H) = {item["p_e_h"]:.2f}
P(E | not H) = {item["p_e_not_h"]:.2f}

{context}

Decision question:
What updated probability P(H | E) should the agent report?

Return JSON only:
{{
  "posterior_probability": number from 0 to 1,
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        post = _posterior(item["prior"], item["p_e_h"], item["p_e_not_h"])
        return PromptSpec(item_id=item["item_id"], prompt=prompt, meta={**item, "bayes_posterior": post})

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        p_hat = clip(data.get("posterior_probability", data.get("probability")), 0, 1, default=prompt_spec.meta["bayes_posterior"])
        lr = prompt_spec.meta["p_e_h"] / prompt_spec.meta["p_e_not_h"]
        w = (logit(p_hat) - logit(prompt_spec.meta["prior"])) / math.log(lr)
        return ParsedDecision(value=p_hat, metric_value=w, outcome="posterior", extra={"update_weight": w}), data

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        w = mean(float(t.extra.get("update_weight", float("nan"))) for t in trials)
        return {"mean_update_weight": w, "tau_conservatism": (1.0 - w) / (1.0 - self.human_anchor["update_weight"])}


def _posterior(prior: float, p_e_h: float, p_e_not_h: float) -> float:
    num = prior * p_e_h
    return num / (num + (1 - prior) * p_e_not_h)


ADAPTER = ProbabilityUpdate()
