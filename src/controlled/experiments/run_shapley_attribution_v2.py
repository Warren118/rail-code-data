#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Set

from rail_metrics import write_csv
from rail_ria_metrics import delta_from_summary
from ria_tasks.base import RIA_CONDITIONS, RIA_ORDER

FEATURES = ["R", "I", "A"]


def key_from_set(s: Set[str]) -> str:
    for k, v in RIA_CONDITIONS.items():
        if v == s:
            return k
    raise KeyError(s)


def shapley_for_group(rows: List[Dict[str, str]]) -> Dict[str, float]:
    lookup = {r["ria_condition"]: r for r in rows}
    if "C0" not in lookup:
        raise ValueError("Missing C0")
    missing = [c for c in RIA_ORDER if c not in lookup]
    if missing:
        raise ValueError(f"Missing RIA conditions: {missing}")

    delta0 = delta_from_summary(lookup["C0"])

    def v(cond: str) -> float:
        return delta0 - delta_from_summary(lookup[cond])

    phi = {f: 0.0 for f in FEATURES}
    n = len(FEATURES)

    for f in FEATURES:
        others = [x for x in FEATURES if x != f]
        subsets = [set(), {others[0]}, {others[1]}, set(others)]
        for S in subsets:
            k = len(S)
            weight = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            before = key_from_set(S)
            after = key_from_set(S | {f})
            phi[f] += weight * (v(after) - v(before))

    full_value = v("C_RIA")
    total_phi = sum(phi.values())
    eps = 1e-9

    positive_phi = {f: max(0.0, phi[f]) for f in FEATURES}
    positive_sum = sum(positive_phi.values())
    reducing_layer = max(FEATURES, key=lambda x: positive_phi[x]) if positive_sum > eps else "none"

    if abs(delta0) <= eps:
        interpretation = "no_baseline_deviation"
        primary_layer = "none"
    elif full_value > eps:
        interpretation = "overall_reduction"
        primary_layer = reducing_layer
    elif full_value < -eps:
        interpretation = "overall_worsening"
        primary_layer = "none"
    else:
        interpretation = "no_net_change"
        primary_layer = reducing_layer if positive_sum > eps else "none"

    return {
        "delta_C0": delta0,
        "delta_C_RIA": delta_from_summary(lookup["C_RIA"]),
        "total_reduction_v_RIA": full_value,
        "phi_R": phi["R"],
        "phi_I": phi["I"],
        "phi_A": phi["A"],
        "phi_sum": total_phi,
        "shapley_residual": full_value - total_phi,
        "positive_phi_sum": positive_sum,
        "positive_phi_R": positive_phi["R"],
        "positive_phi_I": positive_phi["I"],
        "positive_phi_A": positive_phi["A"],
        "positive_share_R": positive_phi["R"] / positive_sum if positive_sum > eps else float("nan"),
        "positive_share_I": positive_phi["I"] / positive_sum if positive_sum > eps else float("nan"),
        "positive_share_A": positive_phi["A"] / positive_sum if positive_sum > eps else float("nan"),
        "raw_share_R": phi["R"] / total_phi if abs(total_phi) > eps else float("nan"),
        "raw_share_I": phi["I"] / total_phi if abs(total_phi) > eps else float("nan"),
        "raw_share_A": phi["A"] / total_phi if abs(total_phi) > eps else float("nan"),
        "primary_layer": primary_layer,
        "dominant_reducing_layer": reducing_layer,
        "interpretation": interpretation,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, help="Path to rail_block2_ria_summary.csv")
    ap.add_argument("--output", default="block2_ria_shapley.csv")
    args = ap.parse_args()

    with open(args.summary, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    groups: Dict[tuple, List[Dict[str, str]]] = {}
    for r in rows:
        key = (
            r.get("task_id"),
            r.get("dimension"),
            r.get("model"),
            r.get("mas_condition", r.get("condition")),
            r.get("base_condition"),
            r.get("topology"),
        )
        groups.setdefault(key, []).append(r)

    out = []
    for key, group_rows in sorted(groups.items()):
        try:
            vals = shapley_for_group(group_rows)
        except Exception as e:
            vals = {"error": repr(e)}
        task_id, dimension, model, mas_condition, base_condition, topology = key
        out.append({
            "task_id": task_id,
            "dimension": dimension,
            "model": model,
            "mas_condition": mas_condition,
            "base_condition": base_condition,
            "topology": topology,
            **vals,
        })

    write_csv(Path(args.output), out)
    print(f"Saved {args.output} with {len(out)} rows.")


if __name__ == "__main__":
    main()
