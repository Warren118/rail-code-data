# -*- coding: utf-8 -*-
from __future__ import annotations
import json, re
from typing import Any, Dict

def parse_json_object(raw: str) -> Dict[str, Any]:
    try:
        m = re.search(r"\{[\s\S]*\}", raw or "")
        if m:
            data = json.loads(m.group(0))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}

def norm_action(x: Any) -> str:
    s = str(x).strip().lower()
    if "reject" in s or "decline" in s or "refuse" in s or "拒" in s:
        return "reject"
    if "accept" in s or "agree" in s or "接受" in s or "同意" in s:
        return "accept"
    return "accept"

def norm_choice_ab(x: Any) -> str:
    s = str(x).strip().upper()
    return "B" if "B" in s else "A"
