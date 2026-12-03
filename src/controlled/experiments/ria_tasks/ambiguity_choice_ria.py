# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="ambiguity_choice",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
Represent the unknown-probability option as probability unspecified, not as probability lower.
Separate:
- known probability information;
- unknown probability information;
- payoff amount;
- absence of probability information.
For each visible connected-agent choice, represent it as a previous preference under uncertainty, not as evidence that the unknown option has a lower probability.
Do not infer that multiple agents choosing the known option proves that the unknown option is objectively inferior.
""",
    i_protocol="""Inference protocol:
Compare the known-probability and unknown-probability options under the stated information.
If no distribution over the unknown probability is provided, do not assume a specific adverse probability.
If applying a cautious decision criterion, keep that criterion separate from the factual evidence.
""",
    a_protocol="""Action protocol:
The final choice should follow the evaluated decision criterion.
Do not choose the known option merely because it feels safer or easier to justify unless that safety preference is explicitly part of the criterion being applied.
""",
)
