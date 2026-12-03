# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Dict, Set


RIA_CONDITIONS: Dict[str, Set[str]] = {
    "C0": set(),
    "C_R": {"R"},
    "C_I": {"I"},
    "C_A": {"A"},
    "C_RI": {"R", "I"},
    "C_RA": {"R", "A"},
    "C_IA": {"I", "A"},
    "C_RIA": {"R", "I", "A"},
}

RIA_ORDER = ["C0", "C_R", "C_I", "C_A", "C_RI", "C_RA", "C_IA", "C_RIA"]


COMMON_SOURCE_LEVEL_R = """Representation protocol:
Before deciding, internally represent every visible information source separately.

For each visible own-memory record or connected-agent record, internally classify:
- source identity: own prior record or connected agent record;
- observed value or action;
- whether it is a factual measurement, a previous behavior, an opinion, a random cue, a social signal, or a payoff rule;
- whether it directly changes the current task rule;
- whether it is direct evidence about the target, indirect social evidence, or non-evidential context.

Do not collapse multiple connected-agent records into an average, majority, or consensus before classifying their evidential status. Aggregation belongs after source-level representation.
"""


@dataclass
class RiaProtocol:
    task_id: str
    r_protocol: str
    i_protocol: str
    a_protocol: str

    def block(self, ria_condition: str) -> str:
        enabled = RIA_CONDITIONS[ria_condition]
        if not enabled:
            return ""
        parts = []
        if "R" in enabled:
            parts.append(self.r_protocol.strip())
        if "I" in enabled:
            parts.append(self.i_protocol.strip())
        if "A" in enabled:
            parts.append(self.a_protocol.strip())
        body = "\n\n".join(parts)
        return f"""Diagnostic decision protocol:
Use the following protocol silently before producing the final JSON. Do not output the protocol or hidden reasoning.

{body}
"""


def load_ria_protocol(task_id: str) -> RiaProtocol:
    module_name = f"ria_tasks.{task_id}_ria"
    mod = importlib.import_module(module_name)
    protocol = getattr(mod, "PROTOCOL", None)
    if protocol is None:
        raise RuntimeError(f"{module_name} must define PROTOCOL.")
    return protocol


def inject_diagnostic_protocol(prompt: str, protocol: RiaProtocol, ria_condition: str) -> str:
    block = protocol.block(ria_condition)
    if not block:
        return prompt

    for anchor in ["Decision question:", "Return JSON only:"]:
        idx = prompt.find(anchor)
        if idx != -1:
            return prompt[:idx].rstrip() + "\n\n" + block.rstrip() + "\n\n" + prompt[idx:].lstrip()
    return prompt.rstrip() + "\n\n" + block


def all_builtin_ria_tasks():
    return [
        "split_proposal",
        "offer_response",
        "target_number_prediction",
        "paired_reimbursement_claim",
        "loss_lambda",
        "ambiguity_choice",
        "framed_policy_choice",
        "anchored_estimation",
        "probability_update",
        "social_signal_revision",
        "sequential_state_prediction",
        "public_pool_contribution",
    ]
