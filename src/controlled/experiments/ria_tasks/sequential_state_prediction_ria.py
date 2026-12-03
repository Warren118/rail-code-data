# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="sequential_state_prediction",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
For the current state decision, separately represent:
- prior probability of each state;
- the agent's private signal;
- private signal accuracy;
- each observed earlier action;
- the fact that observed actions are indirect social signals, not direct observations of the true state;
- prior memory as previous behavior records, not as direct state evidence.
Do not encode observed actions as certain facts about the true state.
""",
    i_protocol="""Inference protocol:
Integrate the private signal and observed earlier actions according to their evidential status.
Observed actions may be informative, but they are noisy indirect evidence.
Compare which state is more likely after combining the private signal and observed actions.
""",
    a_protocol="""Action protocol:
The final state choice should follow the posterior comparison under the represented evidence.
Do not mechanically follow the majority of observed actions unless the evidence comparison supports doing so.
Do not ignore observed actions when they are informative under the stated task structure.
""",
)
