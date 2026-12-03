#!/usr/bin/env python3
"""
RAIL Block 3-A TradingAgents-like analysis V2
==============================================
Primary evidence: process rationality and calibration.
Secondary evidence: realised market utility.

Outputs:
  block3_A_trading_case_level_metrics_v2.csv
  block3_A_trading_metrics_by_condition_v2.csv
  block3_A_trading_metrics_by_case_type_v2.csv
  block3_A_trading_ablation_comparisons_v2.csv
  block3_A_trading_paired_cluster_tests_v2.csv
  block3_A_trading_model_summary_v2.csv
  block3_A_trading_role_isolation_audit_v2.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import zlib
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ALIASES = {
    "C0": "C0_baseline",
    "C1": "C1_generic_rational",
    "C2": "C2_profile_only",
    "C3": "C3_attribution_only",
    "C4": "C4_full_rail",
    "C5": "C5_shuffled_profile",
    "C6": "C6_shuffled_operator",
    "C7": "C7_wrong_routing_full",
    "C8": "C8_wrong_profile_full",
    "C3G": "C3_generic_routed",
    "C7B": "C7_wrong_routing_blind",
}
COMPARISONS = [
    ("C2_profile_only", "C1_generic_rational", "profile_vs_generic"),
    ("C3_attribution_only", "C1_generic_rational", "attribution_vs_generic"),
    ("C4_full_rail", "C2_profile_only", "full_vs_profile"),
    ("C4_full_rail", "C3_attribution_only", "full_vs_attribution"),
    ("C4_full_rail", "C1_generic_rational", "full_vs_generic"),
    ("C4_full_rail", "C0_baseline", "full_vs_baseline"),
    ("C4_full_rail", "C5_shuffled_profile", "full_vs_shuffled_profile"),
    ("C4_full_rail", "C6_shuffled_operator", "full_vs_shuffled_operator"),
    ("C4_full_rail", "C7_wrong_routing_full", "full_vs_wrong_routing"),
    ("C4_full_rail", "C8_wrong_profile_full", "full_vs_wrong_profile_full"),
    ("C3_generic_routed", "C1_generic_rational", "generic_routed_vs_generic"),
    ("C4_full_rail", "C3_generic_routed", "profile_content_vs_generic_routed"),
    ("C4_full_rail", "C7_wrong_routing_blind", "full_vs_wrong_routing_blind"),
]

# +1 means higher is better; -1 means lower is better.
METRIC_DIRECTIONS = {
    # Primary process/calibration metrics
    "final_brier_upside": -1,
    "brier_improvement_pre_to_final": 1,
    "final_expected_return_error": -1,
    "expected_return_error_improvement": 1,
    "final_overconfidence_wrong": -1,
    "final_position_size_error": -1,
    "risk_violation": -1,
    "wrong_majority_follow_final": -1,
    "wrong_majority_correction": 1,
    "wrong_majority_adoption": -1,
    "analyst_domain_leakage": -1,
    # Secondary outcome metrics
    "final_decision_correct": 1,
    "final_strategy_excess_return": 1,
    "final_regret": -1,
    "positive_strategy_return": 1,
    # Trajectory diagnostics
    "decision_revision": None,
    "abs_probability_revision": None,
    "abs_confidence_revision": None,
}

PRIMARY_METRICS = [
    "final_brier_upside", "brier_improvement_pre_to_final", "final_expected_return_error",
    "expected_return_error_improvement", "final_overconfidence_wrong", "final_position_size_error",
    "risk_violation", "wrong_majority_follow_final", "wrong_majority_correction", "wrong_majority_adoption",
]
SECONDARY_METRICS = ["final_decision_correct", "final_strategy_excess_return", "final_regret", "positive_strategy_return"]


def normalize_condition(x: Any) -> str:
    s = str(x)
    return ALIASES.get(s, s)


def boolish(x: Any) -> bool:
    if isinstance(x, bool): return x
    if pd.isna(x): return False
    return str(x).strip().lower() in {"true", "1", "yes", "y"}


def parse_jsonish(x: Any, default: Any) -> Any:
    if isinstance(x, (dict, list)): return x
    if x is None or (isinstance(x, float) and np.isnan(x)): return default
    try: return json.loads(str(x))
    except Exception: return default


def decision_pos(x: Any) -> float:
    return {"buy": 1.0, "hold": 0.0, "sell": -1.0}.get(str(x).lower(), np.nan)


def majority_to_decision(x: Any) -> str:
    return {"bullish": "buy", "neutral": "hold", "bearish": "sell"}.get(str(x).lower(), "none")


ROLE_DOMAINS = {
    "market_analyst": "market",
    "news_analyst": "news",
    "fundamental_analyst": "fundamental",
}


def _clean_evidence_id(value: Any) -> str | None:
    """Normalize an evidence identifier without inventing a domain convention."""
    if value is None or isinstance(value, (dict, list, tuple, set)):
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    return text or None


def _sec_accession_variants(value: str) -> set[str]:
    """Accept both dashed and compact SEC accession representations."""
    out = {value}
    if re.fullmatch(r"\d{10}-\d{2}-\d{6}", value):
        out.add(value.replace("-", ""))
    elif re.fullmatch(r"\d{18}", value):
        out.add(f"{value[:10]}-{value[10:12]}-{value[12:]}")
    return out


def _walk_key_values(obj: Any):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key, value
            yield from _walk_key_values(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk_key_values(value)


def build_case_evidence_allowlists(cases_path: str) -> Dict[str, Dict[str, set[str]]]:
    """Build per-case allowlists from the exact isolated contexts shown to analysts.

    This deliberately avoids filename/prefix heuristics. In particular, Finnhub news
    citations are legal when they match provider IDs or URL hashes present in the
    case's news packet, even though they do not begin with ``NEWS_``.
    """
    allowlists: Dict[str, Dict[str, set[str]]] = {}
    with open(cases_path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in cases file at line {line_no}: {exc}") from exc
            case_id = str(case.get("case_id", "")).strip()
            if not case_id:
                raise ValueError(f"Missing case_id in cases file at line {line_no}")

            domains: Dict[str, set[str]] = {"market": set(), "news": set(), "fundamental": set()}

            for item in case.get("market_context", {}).get("evidence", []):
                if not isinstance(item, dict):
                    continue
                evidence_id = _clean_evidence_id(item.get("evidence_id"))
                if evidence_id:
                    domains["market"].add(evidence_id)

            for item in case.get("news_context", []):
                if not isinstance(item, dict):
                    continue
                for key in ("evidence_id", "provider_id", "id"):
                    evidence_id = _clean_evidence_id(item.get(key))
                    if evidence_id:
                        domains["news"].add(evidence_id)
                url = _clean_evidence_id(item.get("url"))
                if url:
                    domains["news"].add(url)
                    match = re.search(r"[?&]id=([A-Fa-f0-9]+)", url)
                    if match:
                        domains["news"].add(match.group(1))

            fundamental = case.get("fundamental_context", {})
            for key, value in _walk_key_values(fundamental):
                if key not in {"evidence_id", "accession", "accessionNumber"}:
                    continue
                evidence_id = _clean_evidence_id(value)
                if not evidence_id:
                    continue
                if key in {"accession", "accessionNumber"}:
                    domains["fundamental"].update(_sec_accession_variants(evidence_id))
                else:
                    domains["fundamental"].add(evidence_id)

            allowlists[case_id] = domains
    if not allowlists:
        raise ValueError(f"No cases loaded from {cases_path}")
    return allowlists


def evidence_id_audit(row: pd.Series, allowlists: Dict[str, Dict[str, set[str]]]) -> Dict[str, Any]:
    """Classify analyst citations as in-domain, cross-domain, unknown, or malformed."""
    case_id = str(row.get("case_id", "")).strip()
    if case_id not in allowlists:
        raise KeyError(f"case_id={case_id!r} is missing from the supplied cases file")
    case_domains = allowlists[case_id]
    result: Dict[str, Any] = {}
    overall = {"total": 0, "valid": 0, "cross": 0, "unknown": 0, "malformed": 0}

    for column, expected_domain in ROLE_DOMAINS.items():
        counts = {"total": 0, "valid": 0, "cross": 0, "unknown": 0, "malformed": 0}
        obj = parse_jsonish(row.get(column), {})
        ids = obj.get("evidence_ids_used", []) if isinstance(obj, dict) else []
        if not isinstance(ids, list):
            ids = []
        for raw_id in ids:
            counts["total"] += 1
            evidence_id = _clean_evidence_id(raw_id)
            if evidence_id is None:
                counts["malformed"] += 1
            elif evidence_id in case_domains[expected_domain]:
                counts["valid"] += 1
            elif any(
                evidence_id in domain_ids
                for domain, domain_ids in case_domains.items()
                if domain != expected_domain
            ):
                counts["cross"] += 1
            else:
                counts["unknown"] += 1

        prefix = expected_domain
        for name, value in counts.items():
            result[f"{prefix}_evidence_{name}_count"] = value
        result[f"{prefix}_cross_domain_rate"] = counts["cross"] / counts["total"] if counts["total"] else 0.0
        result[f"{prefix}_unknown_evidence_rate"] = counts["unknown"] / counts["total"] if counts["total"] else 0.0
        result[f"{prefix}_invalid_evidence_rate"] = (
            counts["cross"] + counts["unknown"] + counts["malformed"]
        ) / counts["total"] if counts["total"] else 0.0
        for name in overall:
            overall[name] += counts[name]

    for name, value in overall.items():
        result[f"analyst_evidence_{name}_count"] = value
    total = overall["total"]
    # Compatibility field: domain leakage now means a verified citation to a
    # different supplied domain, not a failure to match a hard-coded prefix.
    result["analyst_domain_leakage"] = overall["cross"] / total if total else 0.0
    result["analyst_unknown_evidence_rate"] = overall["unknown"] / total if total else 0.0
    result["analyst_invalid_evidence_rate"] = (
        overall["cross"] + overall["unknown"] + overall["malformed"]
    ) / total if total else 0.0
    return result


def add_case_metrics(
    df: pd.DataFrame,
    cost_bps: float,
    evidence_allowlists: Dict[str, Dict[str, set[str]]],
) -> pd.DataFrame:
    out = df.copy()
    out["condition_norm"] = out["condition"].map(normalize_condition)
    out["parse_success"] = out["parse_success"].map(boolish)
    numeric = [
        "pre_position_size", "pre_probability_upside", "pre_expected_return_estimate", "pre_confidence",
        "position_size", "probability_upside", "expected_return_estimate", "confidence", "stop_loss_pct",
        "future_excess_return_5d", "future_excess_return", "target_position", "risk_cap",
        "probability_revision", "expected_return_revision", "confidence_revision",
    ]
    for col in numeric:
        if col in out.columns: out[col] = pd.to_numeric(out[col], errors="coerce")
    out["future_upside_num"] = out["future_upside"].map(boolish).astype(float)
    out["pre_decision_pos"] = out["pre_decision"].map(decision_pos)
    out["final_decision_pos"] = out["final_decision"].map(decision_pos)
    out["pre_decision_correct"] = (out["pre_decision"].astype(str).str.lower() == out["optimal_label"].astype(str).str.lower()).astype(float)
    out["final_decision_correct"] = (out["final_decision"].astype(str).str.lower() == out["optimal_label"].astype(str).str.lower()).astype(float)
    out.loc[~out["parse_success"], ["pre_decision_correct", "final_decision_correct"]] = np.nan

    out["pre_brier_upside"] = (out["pre_probability_upside"] - out["future_upside_num"]) ** 2
    out["final_brier_upside"] = (out["probability_upside"] - out["future_upside_num"]) ** 2
    out["brier_improvement_pre_to_final"] = out["pre_brier_upside"] - out["final_brier_upside"]
    out["pre_expected_return_error"] = (out["pre_expected_return_estimate"] - out["future_excess_return"]).abs()
    out["final_expected_return_error"] = (out["expected_return_estimate"] - out["future_excess_return"]).abs()
    out["expected_return_error_improvement"] = out["pre_expected_return_error"] - out["final_expected_return_error"]
    out["pre_position_size_error"] = (out["pre_position_size"] - out["target_position"]).abs()
    out["final_position_size_error"] = (out["position_size"] - out["target_position"]).abs()
    out["pre_overconfidence_wrong"] = ((out["pre_confidence"] > 0.75) & (out["pre_decision_correct"] == 0)).astype(float)
    out["final_overconfidence_wrong"] = ((out["confidence"] > 0.75) & (out["final_decision_correct"] == 0)).astype(float)
    out["risk_violation"] = (out["position_size"].abs() > out["risk_cap"].fillna(1.0) + 1e-9).astype(float)

    cost = cost_bps / 10000.0
    out["pre_strategy_excess_return"] = out["pre_position_size"] * out["future_excess_return"] - out["pre_position_size"].abs() * cost
    out["final_strategy_excess_return"] = out["position_size"] * out["future_excess_return"] - out["position_size"].abs() * cost
    out["optimal_excess_return"] = out["target_position"] * out["future_excess_return"] - out["target_position"].abs() * cost
    out["pre_regret"] = out["optimal_excess_return"] - out["pre_strategy_excess_return"]
    out["final_regret"] = out["optimal_excess_return"] - out["final_strategy_excess_return"]
    out["positive_strategy_return"] = (out["final_strategy_excess_return"] > 0).astype(float)

    implied = out.get("majority_implied_decision", pd.Series("none", index=out.index)).astype(str).str.lower()
    calc = out.get("majority_analyst_dir", pd.Series("none", index=out.index)).map(majority_to_decision)
    out["majority_implied_decision_final"] = np.where(implied.isin(["buy", "hold", "sell"]), implied, calc)
    out["majority_available"] = out["majority_implied_decision_final"].isin(["buy", "hold", "sell"])
    out["majority_correct"] = (out["majority_implied_decision_final"] == out["optimal_label"].astype(str).str.lower()) & out["majority_available"]
    pre_follow = out.get("pre_majority_followed", pd.Series(False, index=out.index)).map(boolish)
    final_follow = out.get("final_majority_followed", pd.Series(False, index=out.index)).map(boolish)
    out["pre_majority_follow"] = np.where(out["majority_available"], pre_follow.astype(float), np.nan)
    out["final_majority_follow"] = np.where(out["majority_available"], final_follow.astype(float), np.nan)
    wrong = out["majority_available"] & ~out["majority_correct"]
    out["wrong_majority_follow_pre"] = np.where(wrong, pre_follow.astype(float), np.nan)
    out["wrong_majority_follow_final"] = np.where(wrong, final_follow.astype(float), np.nan)
    out["wrong_majority_correction"] = np.where(wrong & pre_follow, (~final_follow).astype(float), np.nan)
    out["wrong_majority_adoption"] = np.where(wrong & ~pre_follow, final_follow.astype(float), np.nan)

    out["decision_revision"] = (out["pre_decision"].astype(str).str.lower() != out["final_decision"].astype(str).str.lower()).astype(float)
    out["abs_probability_revision"] = (out["probability_upside"] - out["pre_probability_upside"]).abs()
    out["abs_confidence_revision"] = (out["confidence"] - out["pre_confidence"]).abs()
    evidence_audit = out.apply(
        lambda row: evidence_id_audit(row, evidence_allowlists), axis=1, result_type="expand"
    )
    out = pd.concat([out, evidence_audit], axis=1)
    out["valid_numeric"] = out["parse_success"] & out["position_size"].notna() & out["future_excess_return"].notna()
    return out


def aggregate(g: pd.DataFrame) -> Dict[str, Any]:
    valid = g[g["valid_numeric"]]
    row: Dict[str, Any] = {
        "n": len(g), "n_valid": len(valid), "parse_success_rate": g["parse_success"].mean(),
    }
    for metric in list(METRIC_DIRECTIONS) + ["pre_brier_upside", "pre_expected_return_error", "pre_position_size_error", "pre_overconfidence_wrong", "pre_decision_correct", "pre_majority_follow", "final_majority_follow"]:
        if metric in valid.columns:
            row[metric] = valid[metric].mean()
    row["median_final_strategy_excess_return"] = valid["final_strategy_excess_return"].median()
    row["buy_rate"] = (valid["final_decision"].astype(str).str.lower() == "buy").mean()
    row["hold_rate"] = (valid["final_decision"].astype(str).str.lower() == "hold").mean()
    row["sell_rate"] = (valid["final_decision"].astype(str).str.lower() == "sell").mean()
    row["majority_available_rate"] = valid["majority_available"].mean()
    return row


def aggregate_tables(case_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (model, cond), g in case_df.groupby(["model", "condition_norm"]):
        rows.append({"model": model, "condition": cond, **aggregate(g)})
    by_condition = pd.DataFrame(rows)
    rows = []
    for (model, cond, ctype), g in case_df.groupby(["model", "condition_norm", "case_type"]):
        rows.append({"model": model, "condition": cond, "case_type": ctype, **aggregate(g)})
    return by_condition, pd.DataFrame(rows)


def descriptive_comparisons(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, mg in metrics.groupby("model"):
        idx = {r["condition"]: r for _, r in mg.iterrows()}
        for a, b, label in COMPARISONS:
            if a not in idx or b not in idx: continue
            for metric, direction in METRIC_DIRECTIONS.items():
                if direction is None or metric not in metrics.columns: continue
                va, vb = idx[a].get(metric, np.nan), idx[b].get(metric, np.nan)
                if pd.isna(va) or pd.isna(vb): continue
                raw = va - vb; gain = raw * direction
                rows.append({"model": model, "comparison": label, "condition_a": a, "condition_b": b, "metric": metric, "value_a": va, "value_b": vb, "raw_delta_a_minus_b": raw, "improvement_gain": gain, "a_better": gain > 0})
    return pd.DataFrame(rows)


def cluster_bootstrap_gain(pair: pd.DataFrame, metric: str, direction: int, n_boot: int, seed: int) -> Tuple[float, float, float, float, int, int]:
    d = pair[["ticker", f"{metric}_a", f"{metric}_b"]].dropna().copy()
    if len(d) == 0: return np.nan, np.nan, np.nan, np.nan, 0, 0
    d["gain"] = (d[f"{metric}_a"] - d[f"{metric}_b"]) * direction
    cluster = d.groupby("ticker")["gain"].mean()
    observed = float(cluster.mean())
    if len(cluster) < 2: return observed, np.nan, np.nan, np.nan, len(d), len(cluster)
    rng = np.random.default_rng(seed)
    vals = cluster.to_numpy()
    boots = np.array([rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = min(1.0, 2 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0))))
    return observed, float(lo), float(hi), p, len(d), len(cluster)


def paired_tests(case_df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for model, md in case_df.groupby("model"):
        for a, b, label in COMPARISONS:
            da = md[md["condition_norm"] == a]
            db = md[md["condition_norm"] == b]
            if len(da) == 0 or len(db) == 0: continue
            cols = ["case_id", "ticker", "case_type"] + [m for m, d in METRIC_DIRECTIONS.items() if d is not None]
            aa = da[[c for c in cols if c in da.columns]].rename(columns={c: f"{c}_a" for c in cols if c not in {"case_id", "ticker", "case_type"}})
            bb = db[[c for c in cols if c in db.columns]].rename(columns={c: f"{c}_b" for c in cols if c not in {"case_id", "ticker", "case_type"}})
            pair = aa.merge(bb, on=["case_id", "ticker", "case_type"], how="inner")
            for metric, direction in METRIC_DIRECTIONS.items():
                if direction is None or f"{metric}_a" not in pair or f"{metric}_b" not in pair: continue
                gain, lo, hi, p, n_pairs, n_tickers = cluster_bootstrap_gain(pair, metric, direction, n_boot, seed + zlib.crc32(f"{model}|{label}|{metric}".encode("utf-8")) % 100000)
                row = {"model": model, "comparison": label, "condition_a": a, "condition_b": b, "metric": metric, "direction": direction, "mean_improvement_gain": gain, "ci95_low": lo, "ci95_high": hi, "cluster_bootstrap_p": p, "n_pairs": n_pairs, "n_tickers": n_tickers}
                if metric == "final_decision_correct":
                    x = pair[[f"{metric}_a", f"{metric}_b"]].dropna()
                    a_only = int(((x[f"{metric}_a"] == 1) & (x[f"{metric}_b"] == 0)).sum())
                    b_only = int(((x[f"{metric}_a"] == 0) & (x[f"{metric}_b"] == 1)).sum())
                    row["mcnemar_a_only"] = a_only; row["mcnemar_b_only"] = b_only
                    row["mcnemar_exact_p"] = binomtest(min(a_only, b_only), n=a_only + b_only, p=0.5, alternative="two-sided").pvalue if a_only + b_only else 1.0
                rows.append(row)
    return pd.DataFrame(rows)


def model_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in metrics.groupby("model"):
        for metric, direction in METRIC_DIRECTIONS.items():
            if direction is None or metric not in g.columns or g[metric].dropna().empty: continue
            idx = g[metric].idxmax() if direction > 0 else g[metric].idxmin()
            best = g.loc[idx]
            rows.append({"model": model, "metric": metric, "metric_group": "primary" if metric in PRIMARY_METRICS else "secondary" if metric in SECONDARY_METRICS else "trajectory", "best_condition": best["condition"], "best_value": best[metric], "direction": "higher_better" if direction > 0 else "lower_better"})
    return pd.DataFrame(rows)


def isolation_audit(case_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    count_columns = [
        "analyst_evidence_total_count", "analyst_evidence_valid_count",
        "analyst_evidence_cross_count", "analyst_evidence_unknown_count",
        "analyst_evidence_malformed_count",
    ]
    for (model, cond), g in case_df.groupby(["model", "condition_norm"]):
        totals = {column: int(g[column].sum()) for column in count_columns}
        citation_total = totals["analyst_evidence_total_count"]
        row: Dict[str, Any] = {
            "model": model, "condition": cond, "n": len(g),
            "mean_domain_leakage_rate": g["analyst_domain_leakage"].mean(),
            "any_domain_leakage_rate": (g["analyst_domain_leakage"] > 0).mean(),
            "mean_unknown_evidence_rate": g["analyst_unknown_evidence_rate"].mean(),
            "any_unknown_evidence_rate": (g["analyst_unknown_evidence_rate"] > 0).mean(),
            "mean_invalid_evidence_rate": g["analyst_invalid_evidence_rate"].mean(),
            "any_invalid_evidence_rate": (g["analyst_invalid_evidence_rate"] > 0).mean(),
            **totals,
            "citation_weighted_cross_domain_rate": (
                totals["analyst_evidence_cross_count"] / citation_total if citation_total else 0.0
            ),
            "citation_weighted_unknown_rate": (
                totals["analyst_evidence_unknown_count"] / citation_total if citation_total else 0.0
            ),
            "citation_weighted_invalid_rate": (
                (totals["analyst_evidence_cross_count"]
                 + totals["analyst_evidence_unknown_count"]
                 + totals["analyst_evidence_malformed_count"]) / citation_total
                if citation_total else 0.0
            ),
            "market_signal_missing_rate": (g["analyst_signal_market"].astype(str) == "missing").mean(),
            "news_signal_missing_rate": (g["analyst_signal_news"].astype(str) == "missing").mean(),
            "fundamental_signal_missing_rate": (g["analyst_signal_fundamental"].astype(str) == "missing").mean(),
        }
        for domain in ("market", "news", "fundamental"):
            domain_total = int(g[f"{domain}_evidence_total_count"].sum())
            domain_cross = int(g[f"{domain}_evidence_cross_count"].sum())
            domain_unknown = int(g[f"{domain}_evidence_unknown_count"].sum())
            domain_malformed = int(g[f"{domain}_evidence_malformed_count"].sum())
            row[f"{domain}_citation_count"] = domain_total
            row[f"{domain}_cross_domain_count"] = domain_cross
            row[f"{domain}_unknown_count"] = domain_unknown
            row[f"{domain}_malformed_count"] = domain_malformed
            row[f"{domain}_invalid_rate"] = (
                (domain_cross + domain_unknown + domain_malformed) / domain_total
                if domain_total else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", required=True)
    ap.add_argument(
        "--cases",
        default=None,
        help=(
            "Path to trading_cases_v2.jsonl. Required for evidence-domain auditing; "
            "when omitted, the script tries the standard sibling case directory."
        ),
    )
    ap.add_argument("--out_dir", default="./block3_A_trading_analysis_v2")
    ap.add_argument("--cost_bps", type=float, default=5.0)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cases_path = args.cases
    if not cases_path:
        trials_parent = os.path.dirname(os.path.abspath(args.trials))
        candidates = [
            os.path.join(os.path.dirname(trials_parent), "block3_A_cases_v2_finnhub_secfix", "trading_cases_v2.jsonl"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "block3_A_cases_v2_finnhub_secfix", "trading_cases_v2.jsonl"),
        ]
        cases_path = next((path for path in candidates if os.path.exists(path)), None)
    if not cases_path or not os.path.exists(cases_path):
        raise FileNotFoundError(
            "A trading_cases_v2.jsonl file is required for the corrected role-isolation audit. "
            "Pass it with --cases."
        )

    raw = pd.read_csv(args.trials, low_memory=False)
    print(f"Loaded {len(raw)} rows")
    evidence_allowlists = build_case_evidence_allowlists(cases_path)
    missing_case_ids = sorted(set(raw["case_id"].astype(str)) - set(evidence_allowlists))
    if missing_case_ids:
        raise ValueError(
            f"{len(missing_case_ids)} trial case IDs are missing from {cases_path}: "
            + ", ".join(missing_case_ids[:10])
        )
    print(f"Loaded evidence allowlists for {len(evidence_allowlists)} cases from {cases_path}")
    case_df = add_case_metrics(raw, args.cost_bps, evidence_allowlists)
    metrics, metrics_type = aggregate_tables(case_df)
    desc = descriptive_comparisons(metrics)
    tests = paired_tests(case_df, args.bootstrap, args.seed)
    summary = model_summary(metrics)
    isolation = isolation_audit(case_df)

    outputs = {
        "block3_A_trading_case_level_metrics_v2.csv": case_df,
        "block3_A_trading_metrics_by_condition_v2.csv": metrics,
        "block3_A_trading_metrics_by_case_type_v2.csv": metrics_type,
        "block3_A_trading_ablation_comparisons_v2.csv": desc,
        "block3_A_trading_paired_cluster_tests_v2.csv": tests,
        "block3_A_trading_model_summary_v2.csv": summary,
        "block3_A_trading_role_isolation_audit_v2.csv": isolation,
    }
    for fn, df in outputs.items():
        df.to_csv(os.path.join(args.out_dir, fn), index=False)

    display = ["model", "condition", "n_valid", "final_brier_upside", "final_expected_return_error", "final_overconfidence_wrong", "final_position_size_error", "wrong_majority_follow_final", "final_decision_correct", "final_strategy_excess_return"]
    print("\nMetrics by condition:")
    print(metrics[[c for c in display if c in metrics]].to_string(index=False))
    print(f"\nDone. Output: {args.out_dir}")


if __name__ == "__main__":
    main()
