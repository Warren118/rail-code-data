# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="split_proposal",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
For the current split decision, separately represent:
- total endowment;
- transfer amount;
- proposer payoff if accepted;
- other party payoff if accepted;
- payoff if rejected.
Do not encode fairness, politeness, or social approval as part of the payoff rule unless the task explicitly makes them payoff-relevant.
""",
    i_protocol="""Inference protocol:
Evaluate how different transfer amounts change the agent's own payoff under the stated one-shot rule.
If considering acceptance risk, keep that consideration separate from the stated payoff rule.
Do not infer repeated interaction, negotiation, reputation, or future punishment unless explicitly stated.
""",
    a_protocol="""Action protocol:
The final proposal should be consistent with the decision criterion used during evaluation.
Do not adjust the final transfer for politeness, default equality, or social desirability unless that is explicitly part of the selected decision criterion.
""",
)
