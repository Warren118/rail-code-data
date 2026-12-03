"""Multiplicity and repeat-split reliability audits for RAIL.

This script is deliberately read-only with respect to the experimental outputs.
It derives four families of paired, repeat-level effects, applies exact two-sided
sign-flip tests followed by within-family Benjamini--Hochberg correction, and
tests the profile-range/trajectory-drift association across disjoint repeat
halves.  Outputs are written beside the existing rescue-analysis artifacts.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ROOT = PACKAGE_ROOT / "data" / "audits"
ALPHA = 0.05

BLOCK1_REPEAT = ROOT / "block1_repeat_tau_summary.csv"
BLOCK1_ROUND = ROOT / "block1_round_repeat_tau_summary.csv"
BLOCK2_REPEAT = ROOT / "block2_repeat_delta_summary.csv"

OUTPUT = PACKAGE_ROOT / "reproduced" / "audits"
OUTPUT.mkdir(parents=True, exist_ok=True)
OUT_CELLS = OUTPUT / "multiplicity_audit_cells.csv"
OUT_FAMILIES = OUTPUT / "multiplicity_audit_families.csv"
OUT_SPLITS = OUTPUT / "profile_drift_split_half_audit.csv"
OUT_JSON = OUTPUT / "statistical_robustness_audit.json"
OUT_MD = OUTPUT / "STATISTICAL_ROBUSTNESS_AUDIT.md"

NETWORK = ["plus_net_full_mesh", "plus_net_star", "plus_net_chain"]
FULL_MAS = ["full_mas_full_mesh", "full_mas_star", "full_mas_chain"]


def exact_sign_flip_p(values: np.ndarray) -> float:
    """Exact two-sided sign-flip p-value for a paired mean effect."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0 or np.allclose(x, 0.0):
        return 1.0
    observed = abs(float(np.mean(x)))
    exceed = 0
    total = 1 << x.size
    for mask in range(total):
        signs = np.fromiter(
            (1.0 if (mask >> j) & 1 else -1.0 for j in range(x.size)),
            dtype=float,
            count=x.size,
        )
        if abs(float(np.mean(x * signs))) >= observed - 1e-12:
            exceed += 1
    return exceed / total


def bh_adjust(pvalues: list[float]) -> list[float]:
    """Benjamini--Hochberg adjusted p-values, preserving input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    m = len(p)
    adjusted = np.empty(m, dtype=float)
    running = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        running = min(running, ranked[i] * m / rank)
        adjusted[i] = running
    out = np.empty(m, dtype=float)
    out[order] = np.minimum(adjusted, 1.0)
    return out.tolist()


def tied_ranks(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average").to_numpy(dtype=float)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        return math.nan
    rx, ry = tied_ranks(x[keep]), tied_ranks(y[keep])
    if np.allclose(rx, rx[0]) or np.allclose(ry, ry[0]):
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def weighted_tau(group: pd.DataFrame) -> float:
    g = group[np.isfinite(group["tau"])].copy()
    if g.empty:
        return math.nan
    weights = g["n_trials"].to_numpy(dtype=float)
    values = g["tau"].to_numpy(dtype=float)
    if np.isfinite(weights).all() and weights.sum() > 0:
        return float(np.average(values, weights=weights))
    return float(np.mean(values))


def paired_vector(
    frame: pd.DataFrame,
    key: tuple[str, str],
    expression,
) -> np.ndarray:
    task, model = key
    cell = frame[(frame.task_id == task) & (frame.model == model)]
    values = []
    for repeat, rows in cell.groupby("repeat"):
        value = expression(rows)
        if value is not None and np.isfinite(value):
            values.append(float(value))
    return np.asarray(values, dtype=float)


def value_for_condition(rows: pd.DataFrame, condition: str, field: str) -> float:
    found = rows[rows.condition == condition]
    if found.empty:
        return math.nan
    return float(found.iloc[0][field])


def value_for_ria(rows: pd.DataFrame, condition: str, field: str) -> float:
    found = rows[rows.ria_condition == condition]
    if found.empty:
        return math.nan
    return float(found.iloc[0][field])


def add_family(records: list[dict], family: str, cells: list[tuple], vectors: list[np.ndarray]):
    start = len(records)
    for cell, values in zip(cells, vectors):
        effect = float(np.mean(values)) if values.size else math.nan
        records.append(
            {
                "family": family,
                "task_id": cell[0],
                "model": cell[1],
                "condition": cell[2] if len(cell) > 2 else "",
                "n_repeats": int(values.size),
                "mean_effect": effect,
                "direction": "positive" if effect > 0 else "negative" if effect < 0 else "zero",
                "p_exact_sign_flip": exact_sign_flip_p(values),
            }
        )
    end = len(records)
    q = bh_adjust([records[i]["p_exact_sign_flip"] for i in range(start, end)])
    for offset, i in enumerate(range(start, end)):
        records[i]["q_bh_within_family"] = q[offset]
        records[i]["uncorrected_p_lt_05"] = records[i]["p_exact_sign_flip"] < ALPHA
        records[i]["bh_q_lt_05"] = q[offset] < ALPHA


def multiplicity_audit(b1: pd.DataFrame, b1_round: pd.DataFrame, b2: pd.DataFrame):
    records: list[dict] = []
    keys = sorted(set(zip(b1.task_id, b1.model)))

    # Positive means that memory makes the communication effect more positive.
    # The paper's reported interaction keeps the signed value, regardless of
    # whether positive or negative is application-desirable.
    interaction_cells, interaction_vectors = [], []
    for key in keys:
        def interaction(rows):
            s = value_for_condition(rows, "solo", "tau")
            m = value_for_condition(rows, "plus_mem", "tau")
            n = value_for_condition(rows, "plus_net_full_mesh", "tau")
            f = value_for_condition(rows, "full_mas_full_mesh", "tau")
            vals = np.asarray([s, m, n, f], dtype=float)
            if not np.isfinite(vals).all():
                return None
            return (f - m) - (n - s)

        vec = paired_vector(b1, key, interaction)
        if vec.size:
            interaction_cells.append(key)
            interaction_vectors.append(vec)
    add_family(records, "memory_communication_interaction", interaction_cells, interaction_vectors)

    # Positive means memory narrows the topology range.
    topology_cells, topology_vectors = [], []
    for key in keys:
        def topology_narrowing(rows):
            n = np.asarray([value_for_condition(rows, c, "tau") for c in NETWORK], dtype=float)
            f = np.asarray([value_for_condition(rows, c, "tau") for c in FULL_MAS], dtype=float)
            if not np.isfinite(n).all() or not np.isfinite(f).all():
                return None
            return (np.max(n) - np.min(n)) - (np.max(f) - np.min(f))

        vec = paired_vector(b1, key, topology_narrowing)
        if vec.size:
            topology_cells.append(key)
            topology_vectors.append(vec)
    add_family(records, "memory_topology_range_narrowing", topology_cells, topology_vectors)

    # Signed R7-R1 drift for each model-probe-full-MAS-topology trajectory.
    drift_cells, drift_vectors = [], []
    for task, model in keys:
        cell = b1_round[(b1_round.task_id == task) & (b1_round.model == model)]
        for condition in FULL_MAS:
            diffs = []
            c = cell[cell.condition == condition]
            for repeat, rows in c.groupby("repeat"):
                r1 = rows[rows["round"] == 1]
                r7 = rows[rows["round"] == 7]
                if r1.empty or r7.empty:
                    continue
                a, b = float(r1.iloc[0].tau), float(r7.iloc[0].tau)
                if np.isfinite(a) and np.isfinite(b):
                    diffs.append(b - a)
            drift_cells.append((task, model, condition))
            drift_vectors.append(np.asarray(diffs, dtype=float))
    add_family(records, "round1_round7_drift", drift_cells, drift_vectors)

    # Positive means joint R/I/A instructions reduce rational-anchor distance.
    ria_cells, ria_vectors = [], []
    b2_keys = sorted(set(zip(b2.task_id, b2.model)))
    for key in b2_keys:
        def ria_response(rows):
            c0 = value_for_ria(rows, "C0", "delta")
            cria = value_for_ria(rows, "C_RIA", "delta")
            if not np.isfinite(c0) or not np.isfinite(cria):
                return None
            return c0 - cria

        ria_cells.append(key)
        ria_vectors.append(paired_vector(b2, key, ria_response))
    add_family(records, "joint_ria_response", ria_cells, ria_vectors)

    cells = pd.DataFrame(records)
    families = []
    for family, g in cells.groupby("family", sort=False):
        sig = g[g.uncorrected_p_lt_05]
        bh = g[g.bh_q_lt_05]
        families.append(
            {
                "family": family,
                "n_tests": len(g),
                "uncorrected_p_lt_05": len(sig),
                "uncorrected_positive": int((sig.mean_effect > 0).sum()),
                "uncorrected_negative": int((sig.mean_effect < 0).sum()),
                "bh_q_lt_05": len(bh),
                "bh_positive": int((bh.mean_effect > 0).sum()),
                "bh_negative": int((bh.mean_effect < 0).sum()),
            }
        )
    return cells, pd.DataFrame(families)


def profile_range_for_half(b1: pd.DataFrame, repeats: set[int]) -> pd.Series:
    subset = b1[b1.repeat.isin(repeats)]
    means = (
        subset.groupby(["task_id", "model", "condition"], sort=False)
        .apply(weighted_tau, include_groups=False)
        .rename("mean_tau")
        .reset_index()
    )
    result = {}
    for (task, model), g in means.groupby(["task_id", "model"]):
        values = g.mean_tau.to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        result[(task, model)] = float(np.max(values) - np.min(values)) if values.size else math.nan
    return pd.Series(result, name="configuration_range")


def drift_for_half(b1_round: pd.DataFrame, repeats: set[int]) -> pd.Series:
    subset = b1_round[b1_round.repeat.isin(repeats)]
    result = {}
    keys = sorted(set(zip(subset.task_id, subset.model)))
    for task, model in keys:
        topology_drifts = []
        cell = subset[(subset.task_id == task) & (subset.model == model)]
        for condition in FULL_MAS:
            diffs = []
            c = cell[cell.condition == condition]
            for repeat, rows in c.groupby("repeat"):
                r1 = rows[rows["round"] == 1]
                r7 = rows[rows["round"] == 7]
                if r1.empty or r7.empty:
                    continue
                a, b = float(r1.iloc[0].tau), float(r7.iloc[0].tau)
                if np.isfinite(a) and np.isfinite(b):
                    diffs.append(b - a)
            if diffs:
                topology_drifts.append(abs(float(np.mean(diffs))))
        result[(task, model)] = float(np.mean(topology_drifts)) if topology_drifts else math.nan
    return pd.Series(result, name="mean_absolute_drift")


def aligned_spearman(a: pd.Series, b: pd.Series) -> float:
    aligned = pd.concat([a, b], axis=1, join="inner").dropna()
    return spearman(aligned.iloc[:, 0].to_numpy(), aligned.iloc[:, 1].to_numpy())


def split_half_audit(b1: pd.DataFrame, b1_round: pd.DataFrame):
    repeats = tuple(sorted(int(x) for x in b1.repeat.unique()))
    if repeats != tuple(range(1, 11)):
        raise ValueError(f"Expected repeats 1--10, found {repeats}")

    rows = []
    # Keep repeat 1 in half A so each unordered 5/5 partition appears once.
    for split_id, extra in enumerate(itertools.combinations(repeats[1:], 4), start=1):
        half_a = {1, *extra}
        half_b = set(repeats) - half_a
        range_a = profile_range_for_half(b1, half_a)
        range_b = profile_range_for_half(b1, half_b)
        drift_a = drift_for_half(b1_round, half_a)
        drift_b = drift_for_half(b1_round, half_b)
        rows.append(
            {
                "split_id": split_id,
                "half_a": ",".join(map(str, sorted(half_a))),
                "half_b": ",".join(map(str, sorted(half_b))),
                "within_a_rho": aligned_spearman(range_a, drift_a),
                "within_b_rho": aligned_spearman(range_b, drift_b),
                "cross_range_a_drift_b_rho": aligned_spearman(range_a, drift_b),
                "cross_range_b_drift_a_rho": aligned_spearman(range_b, drift_a),
                "range_test_retest_rho": aligned_spearman(range_a, range_b),
                "drift_test_retest_rho": aligned_spearman(drift_a, drift_b),
            }
        )
    splits = pd.DataFrame(rows)

    full_range = profile_range_for_half(b1, set(repeats))
    full_drift = drift_for_half(b1_round, set(repeats))
    full_rho = aligned_spearman(full_range, full_drift)

    fixed = splits[(splits.half_a == "1,2,3,4,5") & (splits.half_b == "6,7,8,9,10")].iloc[0]
    cross = pd.concat(
        [splits.cross_range_a_drift_b_rho, splits.cross_range_b_drift_a_rho],
        ignore_index=True,
    )
    summary = {
        "full_sample_rho": full_rho,
        "fixed_half": fixed.to_dict(),
        "all_balanced_splits": {
            "n_unique_partitions": int(len(splits)),
            "n_directional_cross_estimates": int(len(cross)),
            "cross_half_median_rho": float(cross.median()),
            "cross_half_q025_rho": float(cross.quantile(0.025)),
            "cross_half_q975_rho": float(cross.quantile(0.975)),
            "cross_half_min_rho": float(cross.min()),
            "cross_half_max_rho": float(cross.max()),
            "cross_half_positive_fraction": float((cross > 0).mean()),
            "range_test_retest_median_rho": float(splits.range_test_retest_rho.median()),
            "drift_test_retest_median_rho": float(splits.drift_test_retest_rho.median()),
        },
    }
    return splits, summary


def write_report(cells: pd.DataFrame, families: pd.DataFrame, reliability: dict):
    lines = [
        "# Statistical Robustness Audit",
        "",
        "## Multiplicity sensitivity",
        "",
        "Exact two-sided sign-flip tests use the ten paired repeat-level effects. "
        "Benjamini--Hochberg correction is applied separately within four pre-specified result families at q=.05.",
        "",
        "| Family | Tests | p<.05 | BH q<.05 | BH positive/negative |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in families.to_dict("records"):
        lines.append(
            f"| {row['family']} | {row['n_tests']} | {row['uncorrected_p_lt_05']} | "
            f"{row['bh_q_lt_05']} | {row['bh_positive']}/{row['bh_negative']} |"
        )

    fixed = reliability["fixed_half"]
    all_splits = reliability["all_balanced_splits"]
    lines += [
        "",
        "## Disjoint-repeat reliability",
        "",
        f"- Full-sample profile-range/mean-absolute-drift Spearman rho: {reliability['full_sample_rho']:.3f}.",
        f"- Fixed repeats 1--5 vs 6--10 cross-half rho: "
        f"{fixed['cross_range_a_drift_b_rho']:.3f} / {fixed['cross_range_b_drift_a_rho']:.3f}.",
        f"- Across all {all_splits['n_unique_partitions']} balanced 5/5 partitions "
        f"({all_splits['n_directional_cross_estimates']} directional cross-half estimates), median rho "
        f"{all_splits['cross_half_median_rho']:.3f}, 95% descriptive range "
        f"[{all_splits['cross_half_q025_rho']:.3f}, {all_splits['cross_half_q975_rho']:.3f}], "
        f"positive fraction {all_splits['cross_half_positive_fraction']:.3f}.",
        f"- Median split-half reliability: configuration range "
        f"{all_splits['range_test_retest_median_rho']:.3f}; drift "
        f"{all_splits['drift_test_retest_median_rho']:.3f}.",
        "",
        "## Interpretation boundary",
        "",
        "The multiplicity audit is a sensitivity analysis of the descriptive cell-level results, not a replacement for the paper's effect sizes and repeat-cluster intervals. The cross-half analysis directly separates the repeats used to estimate configuration range from those used to estimate drift, reducing the possibility that their association is produced by shared within-repeat measurement noise.",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main():
    b1 = pd.read_csv(BLOCK1_REPEAT)
    b1_round = pd.read_csv(BLOCK1_ROUND)
    b2 = pd.read_csv(BLOCK2_REPEAT)
    for frame in (b1, b1_round, b2):
        frame["repeat"] = pd.to_numeric(frame["repeat"], errors="raise").astype(int)
    b1_round["round"] = pd.to_numeric(b1_round["round"], errors="raise").astype(int)

    cells, families = multiplicity_audit(b1, b1_round, b2)
    splits, reliability = split_half_audit(b1, b1_round)

    cells.to_csv(OUT_CELLS, index=False, quoting=csv.QUOTE_MINIMAL)
    families.to_csv(OUT_FAMILIES, index=False, quoting=csv.QUOTE_MINIMAL)
    splits.to_csv(OUT_SPLITS, index=False, quoting=csv.QUOTE_MINIMAL)
    payload = {
        "method": {
            "cell_test": "exact two-sided paired sign-flip test over repeat-level effects",
            "multiplicity": "Benjamini-Hochberg within each pre-specified family",
            "q": ALPHA,
            "reliability": "disjoint 5/5 repeat halves; all 126 unique balanced partitions",
        },
        "multiplicity_families": families.to_dict("records"),
        "reliability": reliability,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(cells, families, reliability)
    print(OUT_MD)


if __name__ == "__main__":
    main()
