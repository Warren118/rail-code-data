# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="social_signal_revision",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
For the current matching decision, separately represent:
- the reference length;
- each option length;
- the option that numerically matches the reference;
- the unanimous group response.
The group response is a social response, not a measurement of the line length.
Do not treat repeated agreement among respondents as changing the stated numbers.
""",
    i_protocol="""Inference protocol:
Compare the numerical option lengths with the reference length.
Then evaluate whether the unanimous group response provides factual evidence beyond the stated lengths.
Do not treat agreement among respondents as changing the stated numbers.
""",
    a_protocol="""Action protocol:
The final choice should follow the numerical match unless the task provides factual evidence that the stated lengths are unreliable.
Do not choose an option merely to agree with the unanimous group response.
""",
)
