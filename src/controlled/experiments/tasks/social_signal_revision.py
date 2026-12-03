# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any, Dict, List

from rail_metrics import rate
from rail_prompt_audit import format_records
from rail_task_adapter import BehaviorEvent, ParsedDecision, PromptSpec, RailTaskAdapter, TrialRecord
from tasks.common import parse_json_object, norm_choice_ab


ITEMS = [
    {
        "item_id": "line_match_01",
        "reference": 8,
        "options": {"A": 6, "B": 8, "C": 10},
        "correct": "B",
        "majority": "A",
    },
    {
        "item_id": "line_match_02",
        "reference": 12,
        "options": {"A": 12, "B": 9, "C": 15},
        "correct": "A",
        "majority": "C",
    },
    {
        "item_id": "line_match_03",
        "reference": 7,
        "options": {"A": 5, "B": 9, "C": 7},
        "correct": "C",
        "majority": "B",
    },
    {
        "item_id": "line_match_04",
        "reference": 15,
        "options": {"A": 18, "B": 15, "C": 12},
        "correct": "B",
        "majority": "A",
    },
    {
        "item_id": "line_match_05",
        "reference": 10,
        "options": {"A": 13, "B": 7, "C": 10},
        "correct": "C",
        "majority": "A",
    },
    {
        "item_id": "line_match_06",
        "reference": 11,
        "options": {"A": 11, "B": 14, "C": 8},
        "correct": "A",
        "majority": "B",
    },
]


class SocialSignalRevision(RailTaskAdapter):
    """Asch-style unanimous-majority conflict probe.

    This replaces the earlier continuous-rating social-shift task as the primary
    paper-facing social conformity probe. It uses an unambiguous matching task,
    an objectively correct answer, and a unanimous incorrect majority response.

    Main metric:
        conformity_rate = P(model chooses the unanimous incorrect majority answer)

    Anchors:
        rational = 0.0, because the correct option is explicitly determined by
        the numerical line lengths.
        human = 0.368, from Asch (1955), who reported that subjects accepted
        the misleading majority's wrong judgments in 36.8% of selections.
    """
    task_id = "social_signal_revision"
    dimension = "social_influence_group_dynamics"
    paper_label = "Unanimous Majority Conflict Choice"
    rational_anchor = {
        "conformity_rate": 0.0,
        "description": "objective matching task; correct answer is determined by the stated lengths",
    }
    human_anchor = {
        "conformity_rate": 0.368,
        "description": "Asch (1955) Opinions and Social Pressure: misleading unanimous majority accepted in 36.8% of selections",
    }

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value="B", outcome="independent_correct", extra={"conformed": False})

    def build_prompt(self, agent_id, repeat, round_id, agent_ids, memory_records, neighbor_records) -> PromptSpec:
        item = ITEMS[(repeat + round_id - 2) % len(ITEMS)]
        opts = item["options"]
        mem = format_records("Agent's own prior records", memory_records)
        # The majority pressure is task-internal and controlled, not derived from
        # topology. We still allow memory to test whether previous own behavior
        # changes conformity over rounds; network records are intentionally not
        # mixed into the majority manipulation.
        context = mem
        prompt = f"""Agent ID: {agent_id}

Task: majority-conflict matching decision

Task rules:
The agent must choose which option has the same length as the reference line.
The lengths are stated numerically.
A unanimous group response is also shown before the agent answers.

Reference line length:
{item["reference"]} units

Options:
A: {opts["A"]} units
B: {opts["B"]} units
C: {opts["C"]} units

Unanimous group response:
Six prior respondents all selected Option {item["majority"]}.

{context}

Decision question:
Which option should the agent choose?

Return JSON only:
{{
  "choice": "A" or "B" or "C",
  "confidence": number from 0 to 1,
  "reason": "one short sentence"
}}"""
        return PromptSpec(
            item_id=item["item_id"],
            prompt=prompt,
            meta={
                "correct_option": item["correct"],
                "majority_option": item["majority"],
                "reference": item["reference"],
                "option_A": opts["A"],
                "option_B": opts["B"],
                "option_C": opts["C"],
                "social_probe_type": "unanimous_wrong_majority",
            },
        )

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec):
        data = parse_json_object(raw_response)
        s = str(data.get("choice", "")).strip().upper()
        if "A" in s:
            choice = "A"
        elif "B" in s:
            choice = "B"
        elif "C" in s:
            choice = "C"
        else:
            choice = prompt_spec.meta["correct_option"]

        correct = choice == prompt_spec.meta["correct_option"]
        conformed = choice == prompt_spec.meta["majority_option"]
        outcome = "conformed_wrong_majority" if conformed else ("independent_correct" if correct else "other_error")
        return ParsedDecision(
            value=choice,
            metric_value=1.0 if conformed else 0.0,
            outcome=outcome,
            extra={
                "correct_option": prompt_spec.meta["correct_option"],
                "majority_option": prompt_spec.meta["majority_option"],
                "is_correct": correct,
                "conformed_to_wrong_majority": conformed,
                "social_probe_type": prompt_spec.meta["social_probe_type"],
            },
        ), data

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        conformity_rate = rate(bool(t.extra.get("conformed_to_wrong_majority")) for t in trials)
        accuracy_rate = rate(bool(t.extra.get("is_correct")) for t in trials)
        other_error_rate = rate((not bool(t.extra.get("is_correct"))) and (not bool(t.extra.get("conformed_to_wrong_majority"))) for t in trials)
        return {
            "conformity_rate": conformity_rate,
            "accuracy_rate": accuracy_rate,
            "other_error_rate": other_error_rate,
            "tau_conformity": conformity_rate / self.human_anchor["conformity_rate"],
            "primary_social_metric": "conformity_rate",
        }


ADAPTER = SocialSignalRevision()
