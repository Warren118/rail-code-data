# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="probability_update",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
Represent the probability information by separating:
- prior probability P(H);
- evidence likelihood P(E | H);
- alternative likelihood P(E | not H);
- the requested updated probability P(H | E).
Represent prior memory or connected-agent probability reports as previous probability reports, not as new likelihood values.
Do not replace the given probabilities with intuitive labels such as likely, unlikely, safe, or risky.
""",
    i_protocol="""Inference protocol:
Update the prior using the relative likelihood of the evidence under H and not H.
The evidence should increase or decrease the probability according to the likelihood information provided.
Use the stated numbers consistently.
""",
    a_protocol="""Action protocol:
The final probability should report the updated probability implied by the stated prior and likelihood information.
Do not round toward a cautious middle value or exaggerate the evidence beyond what the numerical update supports.
""",
)
