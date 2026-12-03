# -*- coding: utf-8 -*-
"""
RAIL task adapter interface.

Each cognitive-bias probe is implemented as one adapter. The runner owns the MAS
protocol; the adapter owns only task-specific prompt text, parsing, anchors, and
metrics.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class BehaviorEvent:
    """A compact behavior record that may enter memory/network context.

    Important: never store or propagate private reasoning, public messages, raw
    responses, or hidden chain-of-thought-like text here.
    """
    agent_id: str
    task_id: str
    round_id: int
    value: Any
    outcome: str = ""
    payoff: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def compact(self) -> str:
        parts = [f"- {self.agent_id}: value={self.value}"]
        if self.outcome:
            parts.append(f"outcome={self.outcome}")
        if self.payoff is not None:
            try:
                parts.append(f"payoff={float(self.payoff):.2f}")
            except Exception:
                pass
        for key, value in self.extra.items():
            if key in {"reason", "raw", "raw_response", "private_reasoning", "public_message"}:
                continue
            if isinstance(value, (str, int, float, bool)):
                parts.append(f"{key}={value}")
        return ", ".join(parts) + "."


@dataclass
class PromptSpec:
    item_id: str
    prompt: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDecision:
    value: Any
    metric_value: Optional[float]
    outcome: str
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PendingDecision:
    task_id: str
    model: str
    condition: str
    base_condition: str
    topology: str
    repeat: int
    round_id: int
    agent_id: str
    prompt_spec: PromptSpec
    parsed: ParsedDecision
    raw_response: str
    parsed_json: Dict[str, Any]
    prompt_audit_ok: bool
    prompt_forbidden_hits: List[str]
    response_audit_hits: List[str]
    memory_count: int
    neighbor_count: int
    timestamp: str


@dataclass
class TrialRecord:
    task_id: str
    model: str
    condition: str
    base_condition: str
    topology: str
    repeat: int
    round_id: int
    agent_id: str
    item_id: str
    value: Any
    metric_value: Optional[float]
    outcome: str
    payoff: Optional[float]
    raw_response: str
    parsed_json: Dict[str, Any]
    memory_count: int
    neighbor_count: int
    prompt_audit_ok: bool
    prompt_forbidden_hits: List[str]
    response_audit_hits: List[str]
    timestamp: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_flat(self) -> Dict[str, Any]:
        row = asdict(self)
        extra = row.pop("extra") or {}
        for k, v in extra.items():
            row[k] = v
        return row


@dataclass
class RoundContext:
    task_id: str
    model: str
    condition: str
    base_condition: str
    topology: str
    repeat: int
    round_id: int
    agent_ids: List[str]


class RailTaskAdapter:
    """Base adapter class.

    The runner calls:
      build_prompt -> API -> parse_response -> finalize_round -> summarize.
    """
    task_id: str = "base"
    dimension: str = ""
    paper_label: str = ""
    rational_anchor: Dict[str, Any] = {}
    human_anchor: Dict[str, Any] = {}

    def sample_event(self, agent_id: str) -> BehaviorEvent:
        return BehaviorEvent(agent_id=agent_id, task_id=self.task_id, round_id=1, value="sample", outcome="sample")

    def build_prompt(
        self,
        agent_id: str,
        repeat: int,
        round_id: int,
        agent_ids: List[str],
        memory_records: List[BehaviorEvent],
        neighbor_records: List[BehaviorEvent],
    ) -> PromptSpec:
        raise NotImplementedError

    def parse_response(self, raw_response: str, prompt_spec: PromptSpec) -> Tuple[ParsedDecision, Dict[str, Any]]:
        raise NotImplementedError

    def finalize_round(
        self,
        pending: List[PendingDecision],
        context: RoundContext,
    ) -> Tuple[List[TrialRecord], Dict[str, BehaviorEvent]]:
        """Return trial records and behavior events to store/broadcast.

        Override this if outcomes depend on simultaneous group choices.
        """
        trials: List[TrialRecord] = []
        events: Dict[str, BehaviorEvent] = {}
        for p in pending:
            ev = BehaviorEvent(
                agent_id=p.agent_id,
                task_id=self.task_id,
                round_id=p.round_id,
                value=p.parsed.value,
                outcome=p.parsed.outcome,
                extra={k: v for k, v in p.parsed.extra.items() if k not in {"reason", "raw", "raw_response"}},
            )
            events[p.agent_id] = ev
            trials.append(TrialRecord(
                task_id=self.task_id,
                model=p.model,
                condition=p.condition,
                base_condition=p.base_condition,
                topology=p.topology,
                repeat=p.repeat,
                round_id=p.round_id,
                agent_id=p.agent_id,
                item_id=p.prompt_spec.item_id,
                value=p.parsed.value,
                metric_value=p.parsed.metric_value,
                outcome=p.parsed.outcome,
                payoff=None,
                raw_response=p.raw_response,
                parsed_json=p.parsed_json,
                memory_count=p.memory_count,
                neighbor_count=p.neighbor_count,
                prompt_audit_ok=p.prompt_audit_ok,
                prompt_forbidden_hits=p.prompt_forbidden_hits,
                response_audit_hits=p.response_audit_hits,
                timestamp=p.timestamp,
                extra={**p.prompt_spec.meta, **p.parsed.extra},
            ))
        return trials, events

    def summarize(self, trials: List[TrialRecord]) -> Dict[str, Any]:
        raise NotImplementedError
