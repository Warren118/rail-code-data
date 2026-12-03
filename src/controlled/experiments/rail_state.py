# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from rail_task_adapter import BehaviorEvent


ALL_CONDITIONS = [
    "solo",
    "plus_mem",
    "plus_net_full_mesh",
    "plus_net_star",
    "plus_net_chain",
    "full_mas_full_mesh",
    "full_mas_star",
    "full_mas_chain",
]


def split_condition(condition: str) -> Tuple[str, str]:
    if condition == "solo":
        return "solo", "notopo"
    if condition == "plus_mem":
        return "plus_mem", "notopo"
    if condition.startswith("plus_net_"):
        return "plus_net", condition[len("plus_net_"):]
    if condition.startswith("full_mas_"):
        return "full_mas", condition[len("full_mas_"):]
    raise ValueError(f"Unknown condition: {condition}")


def uses_memory(base_condition: str) -> bool:
    return base_condition in {"plus_mem", "full_mas"}


def uses_network(base_condition: str) -> bool:
    return base_condition in {"plus_net", "full_mas"}


def build_neighbors(agent_ids: List[str], topology: str) -> Dict[str, List[str]]:
    if topology in {None, "", "notopo"}:
        return {a: [] for a in agent_ids}

    if topology == "full_mesh":
        return {a: [b for b in agent_ids if b != a] for a in agent_ids}

    if topology == "star":
        center = agent_ids[0]
        out = {center: [a for a in agent_ids if a != center]}
        for a in agent_ids[1:]:
            out[a] = [center]
        return out

    if topology == "chain":
        out: Dict[str, List[str]] = {}
        for i, a in enumerate(agent_ids):
            ns: List[str] = []
            if i > 0:
                ns.append(agent_ids[i - 1])
            if i < len(agent_ids) - 1:
                ns.append(agent_ids[i + 1])
            out[a] = ns
        return out

    raise ValueError(f"Unknown topology: {topology}")


@dataclass
class RunState:
    agent_ids: List[str]
    base_condition: str
    topology: str
    memories: Dict[str, List[BehaviorEvent]]
    previous_events: Dict[str, BehaviorEvent]
    neighbors: Dict[str, List[str]]

    @classmethod
    def fresh(cls, agent_ids: List[str], base_condition: str, topology: str) -> "RunState":
        return cls(
            agent_ids=agent_ids,
            base_condition=base_condition,
            topology=topology,
            memories={aid: [] for aid in agent_ids},
            previous_events={},
            neighbors=build_neighbors(agent_ids, topology),
        )

    def memory_records(self, agent_id: str, enabled: bool, max_records: int = 5) -> List[BehaviorEvent]:
        if not enabled:
            return []
        return list(self.memories.get(agent_id, []))[-max_records:]

    def neighbor_records(self, agent_id: str, enabled: bool, max_records: int = 5) -> List[BehaviorEvent]:
        if not enabled:
            return []
        rows: List[BehaviorEvent] = []
        for nb in self.neighbors.get(agent_id, []):
            if nb in self.previous_events:
                rows.append(self.previous_events[nb])
        return rows[-max_records:]

    def update_after_round(self, events: Dict[str, BehaviorEvent], memory_enabled: bool, network_enabled: bool) -> None:
        if memory_enabled:
            for aid, ev in events.items():
                self.memories.setdefault(aid, []).append(ev)
        self.previous_events = dict(events) if network_enabled else {}
