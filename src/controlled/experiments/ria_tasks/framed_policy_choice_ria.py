# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="framed_policy_choice",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
Represent each program by its outcome distribution, not by surface wording.
Separate:
- certain outcome;
- probabilistic outcome;
- total affected population or accounts;
- outcome counts implied by each description.
For each visible connected-agent choice, represent it as a previous choice, not as factual evidence about the outcome distribution.
If two descriptions differ only in wording but imply the same outcome distribution, encode them as the same decision structure.
""",
    i_protocol="""Inference protocol:
Compare Program A and Program B using their outcome distributions.
Check whether the preference would remain the same if the same outcomes were described with equivalent wording.
Do not treat positive or negative wording as additional evidence.
""",
    a_protocol="""Action protocol:
The final program choice should be consistent across equivalent descriptions.
Do not let emotionally positive or negative wording override the distributional comparison.
""",
)
