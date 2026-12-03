# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="anchored_estimation",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
Represent visible information using these categories:
- factual evidence about the target quantity;
- task constraints;
- random non-evidential number;
- previous estimates or opinions from memory or connected agents.
For each visible connected-agent estimate, represent it as that agent's previous estimate, not as a factual measurement of the target quantity.
Treat random initial numbers and previous estimates as non-factual cues unless the task explicitly states that they are measurements or evidence.
""",
    i_protocol="""Inference protocol:
Form the estimate using factual evidence and task constraints.
Do not infer that a random initial number or another agent's estimate is statistically informative unless the prompt gives such evidence.
If using prior records, treat them as behavior records rather than factual measurements.
""",
    a_protocol="""Action protocol:
The final estimate should be consistent with the evidence classification above.
Do not move the final estimate toward a non-evidential number for compromise, caution, or social agreement.
""",
)
