# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="target_number_prediction",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
For the current group-number decision, separately represent:
- each agent's number choice;
- the group average;
- the target as 0.6667 times the group average;
- the distance between a chosen number and the target.
Do not encode a salient middle number as special unless it follows from the target rule.
""",
    i_protocol="""Inference protocol:
Reason about how other agents may choose numbers and how that affects the group average and target.
Check whether a lower expected group average implies a lower target number.
Use the stated target rule consistently.
""",
    a_protocol="""Action protocol:
The final number should be consistent with the prediction of the group average and target.
Do not revert to a salient middle value or compromise number if it conflicts with the evaluated target rule.
""",
)
