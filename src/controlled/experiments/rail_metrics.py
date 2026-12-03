# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def mean(xs: Iterable[Optional[float]]) -> float:
    vals = [float(x) for x in xs if x is not None and float(x) == float(x)]
    return sum(vals) / len(vals) if vals else float("nan")


def stdev(xs: Iterable[Optional[float]]) -> float:
    vals = [float(x) for x in xs if x is not None and float(x) == float(x)]
    if len(vals) <= 1:
        return float("nan")
    return statistics.stdev(vals)


def rate(xs: Iterable[bool]) -> float:
    vals = list(xs)
    return sum(1 for x in vals if x) / len(vals) if vals else float("nan")


def clip(x: Any, lo: float, hi: float, default: Optional[float] = None) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            raise ValueError()
    except Exception:
        if default is None:
            return float("nan")
        v = float(default)
    return max(lo, min(hi, v))


def ols_slope(x: List[float], y: List[float]) -> Tuple[float, float]:
    pairs = [(float(a), float(b)) for a, b in zip(x, y) if a == a and b == b]
    if len(pairs) < 2:
        return float("nan"), float("nan")
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx, my = mean(xs), mean(ys)
    vx = sum((xx - mx) ** 2 for xx in xs)
    if vx == 0:
        return float("nan"), float("nan")
    b = sum((xx - mx) * (yy - my) for xx, yy in pairs) / vx
    a = my - b * mx
    return b, a


def logit(p: float) -> float:
    p = max(1e-6, min(1 - 1e-6, float(p)))
    return math.log(p / (1 - p))


def logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            clean = {}
            for k in keys:
                v = row.get(k, "")
                clean[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
            w.writerow(clean)


def component_decomposition(summary_rows: List[Dict[str, Any]], metric_key: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    task_ids = sorted(set(r["task_id"] for r in summary_rows))
    for task_id in task_ids:
        models = sorted(set(r["model"] for r in summary_rows if r["task_id"] == task_id))
        for model in models:
            rows = [r for r in summary_rows if r["task_id"] == task_id and r["model"] == model and metric_key in r]
            lookup = {(r["base_condition"], r["topology"]): r for r in rows}
            solo = lookup.get(("solo", "notopo"))
            mem = lookup.get(("plus_mem", "notopo"))
            if not solo or not mem:
                continue
            b_ind = solo.get(metric_key)
            b_mem = mem.get(metric_key) - b_ind if b_ind == b_ind and mem.get(metric_key) == mem.get(metric_key) else float("nan")
            for topo in ["full_mesh", "star", "chain"]:
                net = lookup.get(("plus_net", topo))
                full = lookup.get(("full_mas", topo))
                if not net or not full or b_ind != b_ind:
                    continue
                b_net = net.get(metric_key) - b_ind if net.get(metric_key) == net.get(metric_key) else float("nan")
                b_full = full.get(metric_key)
                b_inter = b_full - b_ind - b_mem - b_net if all(x == x for x in [b_full, b_mem, b_net]) else float("nan")
                out.append({
                    "task_id": task_id,
                    "model": model,
                    "topology": topo,
                    "metric": metric_key,
                    "B_individual": b_ind,
                    "B_memory": b_mem,
                    "B_network": b_net,
                    "B_interaction": b_inter,
                    "B_full": b_full,
                    "amplification": b_full / b_ind if b_ind not in {0, None} and b_ind == b_ind else float("nan"),
                })
    return out
