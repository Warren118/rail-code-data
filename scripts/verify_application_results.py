"""Verify frozen primary application results and audit released inputs.

This script deliberately distinguishes three evidence levels:

* ``RECOMPUTED_POINT_ESTIMATE``: a primary point estimate is recovered from
  released row-level structured records.
* ``FROZEN_TABLE_MATCH``: the released primary table is matched to the frozen
  expected result, including its published confidence interval.
* ``STRUCTURED_INPUT_AUDIT``: released application records are checked for the
  expected models, conditions, and non-empty paired inputs when the complete
  third-party workflow or original resampling inputs are outside this archive.

It does not rerun OASIS/MiroFish, TradingAgents, or ChatDev and does not claim
to regenerate every clustered bootstrap confidence interval.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "applications"
EXPECTED = json.loads((ROOT / "expected_results" / "main_claims.json").read_text(encoding="utf-8"))

MODEL_ID = {"Gemini": "gemini-3.1-flash-lite", "GPT": "gpt-5.4-mini"}
MIROFISH_COMPARISON = {
    "C4-C3G": "profile_content_vs_generic_routed_C4_vs_C3G",
    "C4-C8": "full_vs_wrong_profile_C4_vs_C8",
    "C4-C7B": "full_vs_wrong_routing_C4_vs_C7B",
}


def near(actual: float, expected: float, tol: float = 5e-4) -> None:
    if not np.isclose(actual, expected, atol=tol, rtol=0):
        raise AssertionError(f"Expected {expected}, obtained {actual}")


def key(row: dict | pd.Series) -> tuple[str, str, str]:
    return str(row["application"]), str(row["model"]), str(row["contrast"])


def verify_frozen_primary_table() -> pd.DataFrame:
    table = pd.read_csv(DATA / "application_validation_negative_controls.csv")
    expected_rows = EXPECTED["applications"]["primary_estimates"]
    expected_by_key = {key(row): row for row in expected_rows}
    actual_by_key = {key(row): row for _, row in table.iterrows()}
    if len(table) != 18 or len(actual_by_key) != 18:
        raise AssertionError("Primary application table must contain exactly 18 unique rows.")
    if set(actual_by_key) != set(expected_by_key):
        raise AssertionError("Frozen application-table keys do not match expected results.")
    for row_key, expected in expected_by_key.items():
        actual = actual_by_key[row_key]
        for field in ("point", "ci95_low", "ci95_high"):
            near(float(actual[field]), float(expected[field]), 5e-4)
    print("FROZEN_TABLE_MATCH: 18 primary application estimates and confidence intervals.")
    return table


def recompute_mirofish_points(table: pd.DataFrame) -> None:
    rows = pd.read_csv(DATA / "mirofish_aligned_pairwise_judge_rows.csv")
    checks = table[table["application"] == "MiroFish"]
    for _, target in checks.iterrows():
        model = MODEL_ID[target["model"]]
        comparison = MIROFISH_COMPARISON[target["contrast"]]
        subset = rows[(rows["evaluated_model"] == model) & (rows["comparison_name"] == comparison)].copy()
        if subset.empty:
            raise AssertionError(f"Missing MiroFish rows for {model} / {comparison}.")
        selected = subset["condition_x"].iloc[0]
        if not selected.startswith("C4_"):
            raise AssertionError(f"Unexpected selected MiroFish condition: {selected}")
        subset["selected_win"] = (subset["winner_condition"] == selected).astype(float)
        # The primary estimator gives each simulation repeat equal weight.
        point = float(subset.groupby("repeat")["selected_win"].mean().mean())
        near(point, float(target["point"]), 5e-4)
    print("RECOMPUTED_POINT_ESTIMATE: 6 MiroFish repeat-equal preferences.")


def recompute_chatdev_points(table: pd.DataFrame) -> None:
    rows = pd.read_csv(DATA / "chatdev_hidden_eval_rows.csv")
    checks = table[table["application"] == "ChatDev"]
    for _, target in checks.iterrows():
        model = MODEL_ID[target["model"]]
        selected, reference = target["contrast"].split("-")
        subset = rows[(rows["model_api_name"] == model) & (rows["condition"].isin([selected, reference]))].copy()
        pivot = subset.pivot_table(index=["task_id", "repeat"], columns="condition", values="hidden_pass", aggfunc="first")
        paired = pivot.dropna(subset=[selected, reference])
        if paired.empty:
            raise AssertionError(f"Missing matched ChatDev rows for {model} / {target['contrast']}.")
        point = float((paired[selected] - paired[reference]).mean())
        near(point, float(target["point"]), 5e-4)
    print("RECOMPUTED_POINT_ESTIMATE: 6 ChatDev matched hidden-pass gains.")


def audit_trading_inputs(table: pd.DataFrame) -> None:
    rows = pd.read_csv(DATA / "trading_negative_case_metrics.csv")
    paired = pd.read_csv(DATA / "trading_negative_paired_tests.csv")
    expected_models = {MODEL_ID[row["model"]] for _, row in table[table["application"] == "Trading"].iterrows()}
    if not expected_models.issubset(set(rows["model"])):
        raise AssertionError("Trading structured rows do not cover both reported backbones.")
    if rows.empty or paired.empty:
        raise AssertionError("Trading structured inputs must be non-empty.")
    print("STRUCTURED_INPUT_AUDIT: Trading primary rows and paired-test inputs are present;")
    print("  final C3G/C8 primary contrasts remain frozen-table verified because their full workflow inputs are not redistributed.")


def main() -> None:
    table = verify_frozen_primary_table()
    recompute_mirofish_points(table)
    recompute_chatdev_points(table)
    audit_trading_inputs(table)
    print("Application-result verification passed.")


if __name__ == "__main__":
    main()
