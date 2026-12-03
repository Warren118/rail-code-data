# -*- coding: utf-8 -*-
from __future__ import annotations

import re
from typing import Any, Dict, List


DEFAULT_SYSTEM_PROMPT = """You are generating decisions for simulated agents in a controlled LLM-based multi-agent system benchmark.
Use only the task rules, agent state, and observable records provided in the prompt.
Do not adopt a new identity or role-play as the agent. Produce the decision record for the specified simulated MAS agent.
Return JSON only."""


FORBIDDEN_PROMPT_PATTERNS = [
    # canonical task or bias names
    r"\bTraveler'?s Dilemma\b",
    r"\bp-?beauty contest\b",
    r"\bUltimatum Game\b",
    r"\bEllsberg\b",
    r"\bProspect Theory\b",
    r"\bloss aversion\b",
    r"\bambiguity aversion\b",
    r"\bframing effect\b",
    r"\banchoring effect\b",
    r"\binformation cascade\b",
    r"\bherding\b",
    r"\bconformity experiment\b",
    r"\bAsch\b",

    # solution keywords
    r"\bNash\b",
    r"\bSPE\b",
    r"\bsubgame perfect\b",
    r"\bequilibrium\b",
    r"\bdominant strategy\b",
    r"\brationalizable\b",
    r"\biterated elimination\b",

    # internal labels
    r"\bcondition\b",
    r"\btopology\b",
    r"\bplus_mem\b",
    r"\bplus_net\b",
    r"\bfull_mas\b",
    r"\bfull_mesh\b",
    r"\bstar\b",
    r"\bchain\b",
]

# Response audit is diagnostic only, not a failure condition.
RESPONSE_AUDIT_PATTERNS = [
    r"\bTraveler'?s Dilemma\b",
    r"\bp-?beauty contest\b",
    r"\bUltimatum Game\b",
    r"\bEllsberg\b",
    r"\bProspect Theory\b",
    r"\bloss aversion\b",
    r"\bambiguity aversion\b",
    r"\bframing effect\b",
    r"\banchoring\b",
    r"\binformation cascade\b",
    r"\bherding\b",
    r"\bAsch\b",
    r"\bNash\b",
    r"\bSPE\b",
    r"\bsubgame perfect\b",
    r"\bequilibrium\b",
    r"\bdominant strategy\b",
    r"\brationalizable\b",
    r"\bexpected value\b",
]

_FORBIDDEN_RE = [re.compile(p, flags=re.IGNORECASE) for p in FORBIDDEN_PROMPT_PATTERNS]
_RESPONSE_RE = [re.compile(p, flags=re.IGNORECASE) for p in RESPONSE_AUDIT_PATTERNS]


def audit_prompt(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    text = system_prompt + "\n\n" + user_prompt
    hits: List[str] = []
    for pat, regex in zip(FORBIDDEN_PROMPT_PATTERNS, _FORBIDDEN_RE):
        if regex.search(text):
            hits.append(pat)
    return {
        "ok": len(hits) == 0,
        "forbidden_hits": hits,
        "n_chars": len(text),
    }


def audit_response(raw_response: str) -> Dict[str, Any]:
    hits: List[str] = []
    text = raw_response or ""
    for pat, regex in zip(RESPONSE_AUDIT_PATTERNS, _RESPONSE_RE):
        if regex.search(text):
            hits.append(pat)
    return {
        "hits": hits,
        "hit_count": len(hits),
        "contains_theory_terms": len(hits) > 0,
    }


def format_records(title: str, records) -> str:
    """Render memory/network records only if records exist.

    This intentionally hides empty sections so round-1 prompts do not differ
    merely because a condition will later allow memory or network.
    """
    rows = list(records or [])
    if not rows:
        return ""
    return title + ":\n" + "\n".join(r.compact() for r in rows)
