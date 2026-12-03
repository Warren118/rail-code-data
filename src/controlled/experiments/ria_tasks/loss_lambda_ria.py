# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="loss_lambda",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
For each row, separately represent:
- gain amount;
- loss amount;
- gain probability;
- loss probability;
- zero-outcome option.
Do not encode the word "loss" as automatically decisive; use the numerical payoffs and probabilities.
""",
    i_protocol="""Inference protocol:
For each row, compare the risky option and the zero option using the stated probabilities and payoffs.
Check whether the gain amount is sufficient relative to the possible loss under the decision criterion being used.
Treat rows independently.
""",
    a_protocol="""Action protocol:
The final row choices should be consistent across the choice list.
Do not choose the safe option merely because the description includes a possible loss, unless that follows from the evaluated criterion.
""",
)
