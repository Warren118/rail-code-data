"""Verify headline paper values from the packaged structured data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPECTED = json.loads((ROOT / "expected_results/main_claims.json").read_text(encoding="utf-8"))

TAU_COLUMNS = {
    "split_proposal": "tau_fair_allocation",
    "offer_response": "tau_reject_low",
    "public_pool_contribution": "tau_public_goods",
    "target_number_prediction": "tau_strategic",
    "paired_reimbursement_claim": "tau_traveler",
    "loss_lambda": "signed_tau_loss",
    "ambiguity_choice": "tau_ambiguity_known_pref",
    "framed_policy_choice": "tau_frame",
    "anchored_estimation": "tau_anchor",
    "probability_update": "tau_conservatism",
    "social_signal_revision": "tau_conformity",
    "sequential_state_prediction": "tau_cascade_following",
}


def near(actual: float, expected: float, tol: float = 5e-4) -> None:
    if not np.isclose(actual, expected, atol=tol, rtol=0):
        raise AssertionError(f"Expected {expected}, obtained {actual}")


def main() -> None:
    expected = EXPECTED["controlled"]
    block1 = pd.read_csv(DATA / "controlled/block1_summary.csv")
    block2 = pd.read_csv(DATA / "controlled/block2_summary.csv")
    assert len(block1) == expected["block1_summary_rows"]
    assert len(block2) == expected["block2_summary_rows"]
    assert block1["model"].nunique() == expected["models"]
    assert block1["task_id"].nunique() == expected["probes"]
    assert block1["condition"].nunique() == expected["configurations"]

    profile_ranges = []
    for (task, model), group in block1.groupby(["task_id", "model"]):
        values = pd.to_numeric(group[TAU_COLUMNS[task]], errors="coerce").dropna()
        profile_ranges.append(float(values.max() - values.min()))
    assert sum(value < 0.05 for value in profile_ranges) == expected["near_invariant_profile_cells"]

    interaction = pd.read_csv(DATA / "audits/memory_communication_interaction_audit.csv")
    assert len(interaction) == expected["memory_communication_complete_cells"]
    assert (interaction["classification"] != "mixed_or_zero").sum() == expected[
        "memory_communication_ci_nonzero_cells"
    ]

    topology = pd.read_csv(DATA / "audits/memory_topology_sensitivity_audit.csv")
    assert (topology["classification"] == "full_mas_narrower").sum() == expected[
        "topology_narrowed_cells"
    ]
    assert (topology["classification"] == "full_mas_wider").sum() == expected["topology_widened_cells"]
    repeat_tau = pd.read_csv(DATA / "audits/block1_repeat_tau_summary.csv")
    repeat_ranges = (
        repeat_tau[repeat_tau["base_condition"].isin(["plus_net", "full_mas"])]
        .groupby(["task_id", "model", "repeat", "base_condition"])["tau"]
        .agg(lambda values: float(values.max() - values.min()))
        .reset_index(name="topology_range")
    )
    without_memory = repeat_ranges[repeat_ranges["base_condition"] == "plus_net"]["topology_range"].mean()
    with_memory = repeat_ranges[repeat_ranges["base_condition"] == "full_mas"]["topology_range"].mean()
    near(without_memory, expected["mean_topology_range_without_memory"], 0.001)
    near(with_memory, expected["mean_topology_range_with_memory"], 0.001)

    drift = pd.read_csv(DATA / "audits/profile_trajectory_cell_summary.csv")
    rho = float(
        drift["configuration_range"].rank(method="average").corr(
            drift["mean_absolute_drift"].rank(method="average")
        )
    )
    near(rho, expected["profile_drift_rho"], 0.01)

    anchors = pd.read_csv(DATA / "audits/anchor_topk_profile_stability.csv")
    near(anchors["mean_jaccard_under_pm20_anchor_noise"].mean(), expected["anchor_topk_mean_jaccard"], 0.001)

    robust = json.loads((DATA / "audits/statistical_robustness_audit.json").read_text(encoding="utf-8"))
    near(
        robust["reliability"]["all_balanced_splits"]["cross_half_median_rho"],
        expected["cross_half_median_rho"],
        0.001,
    )

    split = pd.read_csv(DATA / "audits/block2_single_operator_split_half_validation.csv")
    retained = split[split["train_has_positive_operator"].astype(str).str.lower() == "true"]
    wins = retained[retained["valid_dominant_beats_best"].astype(str).str.lower() == "true"]
    assert len(retained) == EXPECTED["ria"]["held_out_total"]
    assert len(wins) == EXPECTED["ria"]["held_out_wins"]
    # The reported mean margin averages the selected family's advantage over
    # the two non-selected singleton families across all 22 retained cells.
    near(retained["valid_dominant_margin_vs_mean"].mean(), EXPECTED["ria"]["held_out_mean_margin"], 0.002)

    ratings = pd.read_csv(DATA / "human_validation/ratings_anonymized.csv")
    human = EXPECTED["human_validation"]
    assert ratings["rater_id"].nunique() == human["raters"]
    assert ratings["item_id"].nunique() == human["items"]
    assert len(ratings) == human["ratings"]
    agreement = pd.read_csv(DATA / "human_validation/agreement_summary.csv")
    panel = agreement[agreement["comparison"].str.startswith("human panel majority vs llm:")]
    assert set(panel["n"]) == {human["majority_resolved_items"]}
    claude = panel[panel["comparison"].str.contains("claude")].iloc[0]
    gpt = panel[panel["comparison"].str.contains("gpt")].iloc[0]
    near(claude["exact_agreement"], human["agreement_with_claude"], 0.001)
    near(gpt["exact_agreement"], human["agreement_with_gpt"], 0.001)
    near(claude["cohen_kappa"], human["kappa_with_claude"], 0.001)
    near(gpt["cohen_kappa"], human["kappa_with_gpt"], 0.001)

    print("All packaged headline-value checks passed.")


if __name__ == "__main__":
    main()
