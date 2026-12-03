"""Environment-based configuration for re-running controlled probes.

Copy or import this module from the controlled-runner working directory.  The
submission archive never contains provider credentials.
"""

from __future__ import annotations

import os


API_KEY = os.environ.get("RAIL_API_KEY", "")
LLM_BASE_URL = os.environ.get("RAIL_LLM_BASE_URL", "")
LLM_MODEL = os.environ.get("RAIL_LLM_MODEL", "gpt-5.4-mini")
API_CONCURRENCY = int(os.environ.get("RAIL_API_CONCURRENCY", "8"))


if not API_KEY:
    # Analysis and smoke-test scripts do not require API access.  The runner
    # will fail at provider initialization until RAIL_API_KEY is supplied.
    pass
