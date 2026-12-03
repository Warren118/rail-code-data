# -*- coding: utf-8 -*-
"""
Template for adding a new Block-2 R/I/A diagnostic protocol.

Create a file:
    ria_tasks/<task_id>_ria.py

and define:
    PROTOCOL = RiaProtocol(task_id=..., r_protocol=..., i_protocol=..., a_protocol=...)

R = source-level representation diagnostic
I = inference/integration diagnostic
A = action/alignment diagnostic
"""
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="example_task",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
Task-specific representation protocol here.
""",
    i_protocol="""Inference protocol:
Task-specific inference protocol here.
""",
    a_protocol="""Action protocol:
Task-specific final-action protocol here.
""",
)
