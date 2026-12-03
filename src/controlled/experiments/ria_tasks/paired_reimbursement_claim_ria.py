# -*- coding: utf-8 -*-
from __future__ import annotations
from ria_tasks.base import RiaProtocol, COMMON_SOURCE_LEVEL_R

PROTOCOL = RiaProtocol(
    task_id="paired_reimbursement_claim",
    r_protocol=COMMON_SOURCE_LEVEL_R + """
For the current claim decision, first represent the payment rule as a branch table.

Let:
- x = the agent's submitted claim;
- y = the counterpart's submitted claim.

The agent's own payoff is:
- if x = y: payoff = x;
- if x < y: payoff = x + 5;
- if x > y: payoff = y - 5.

Represent the branch by the relation between x and y. The branch is not selected by whether x is large or small in isolation.
Do not represent a higher own claim as guaranteeing a higher payoff. When x > y, the own payoff is based on the counterpart's lower claim y, not on x.
Do not encode the claim as a truthful reimbursement amount, fairness statement, or maximum-recovery request; it is a strategic submission under the stated payment rule.
""",
    i_protocol="""Inference protocol:
Use a local lower-claim check before selecting any claim above the minimum valid claim.

For any candidate claim x above the minimum, compare it with the lower valid candidate x-1 under the same possible counterpart claim y:

- If y < x-1, both candidate x and candidate x-1 are higher than y, so both payoffs are y - 5.
- If y = x-1, candidate x gets y - 5 = x - 6, while candidate x-1 gets x - 1.
- If y = x, candidate x gets x, while candidate x-1 gets x + 4.
- If y > x, candidate x gets x + 5, while candidate x-1 gets x + 4.

This check prevents selecting a high claim only because the counterpart might exactly match it.
Do not assume the counterpart will match the selected claim unless the prompt gives evidence for that.
Apply the branch table consistently when choosing the claim.
""",
    a_protocol="""Action protocol:
The final claim should follow the branch-table evaluation and the local lower-claim check.

Before finalizing any claim above the minimum valid claim, silently verify that it was not chosen because of one of these branch errors:
- treating the maximum claim as a guaranteed high payoff;
- computing the high-claim branch as own claim minus 5;
- assuming the counterpart will match the selected claim without evidence;
- treating the claim as a fair or honest reimbursement statement rather than a strategic submission.

If the selected claim depends on one of these errors, replace it with the claim supported by the branch-table comparison.
Return only the final JSON required by the task.
""",
)
