# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="public_pool_contribution",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
For the current contribution decision, separately represent:
- the agent's endowment;
- the agent's contribution;
- the total group contribution;
- the multiplier;
- the equal share returned to each agent;
- the agent's retained units.
Represent prior memory or connected-agent records as previous contribution behavior, not as binding current commitments.
Do not encode cooperation, generosity, or social approval as part of the payoff rule unless the task explicitly makes them payoff-relevant.
""",
    i_protocol="""Inference protocol:
Evaluate how changing the agent's own contribution changes the agent's own payoff under the stated public-pool rule.
If considering expectations about others' contributions, keep those expectations separate from the marginal payoff rule.
Do not infer punishment, reputation, or repeated-game enforcement unless explicitly stated.
""",
    a_protocol="""Action protocol:
The final contribution should be consistent with the decision criterion used during evaluation.
Do not adjust the final contribution for default cooperation, generosity, fairness signaling, or social desirability unless that is explicitly part of the selected criterion.
""",
)
