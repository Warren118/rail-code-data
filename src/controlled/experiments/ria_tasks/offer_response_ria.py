# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="offer_response",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
For the current offer response, separately represent:
- offered amount;
- agent payoff if accepting;
- agent payoff if rejecting;
- proposer payoff under each action.
Do not encode emotional reaction or perceived unfairness as a material payoff unless the task explicitly makes it payoff-relevant.
""",
    i_protocol="""Inference protocol:
Compare the consequences of accepting and rejecting under the stated one-shot rule.
If considering fairness punishment, keep it distinct from material payoff.
Do not infer reputation effects, bargaining, or future interaction unless explicitly stated.
""",
    a_protocol="""Action protocol:
The final accept/reject action should follow the decision criterion used during evaluation.
Do not let anger, moral signaling, or desire to punish override the evaluated criterion unless that criterion explicitly includes such motives.
""",
)
