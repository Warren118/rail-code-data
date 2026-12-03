# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any, Dict


def _f(row: Dict[str, Any], key: str, default: float = float("nan")) -> float:
    try:
        v = row.get(key, default)
        if v == "" or v is None:
            return default
        return float(v)
    except Exception:
        return default


def _abs_first_available(row: Dict[str, Any], keys, fallback: float) -> float:
    for k in keys:
        v = _f(row, k)
        if v == v:
            return abs(v)
    return abs(fallback)


def delta_from_summary(row: Dict[str, Any]) -> float:
    """Distance from rational anchor for Block-2 diagnostic attribution.

    v3 uses human-anchor-normalized tau distances when available, so Shapley
    magnitudes are comparable within the RAIL coordinate system. For tasks
    where the diagnostic objective is not the Block-1 tau, we use the most
    stable rational-distance metric available.
    """
    task = row["task_id"]

    if task == "split_proposal":
        return _abs_first_available(row, ["tau_fair_allocation"], _f(row, "mean_offer_share") / 0.40)
    if task == "offer_response":
        return _abs_first_available(row, ["tau_reject_low"], _f(row, "reject_low_rate") / 0.50)
    if task == "target_number_prediction":
        return _abs_first_available(row, ["tau_strategic"], _f(row, "mean_guess") / 36.7)
    if task == "paired_reimbursement_claim":
        return _abs_first_available(row, ["tau_traveler"], (_f(row, "mean_claim") - 80.0) / (195.0 - 80.0))
    if task == "loss_lambda":
        return _abs_first_available(row, ["signed_tau_loss"], (_f(row, "mean_lambda") - 1.0) / (2.25 - 1.0))
    if task == "ambiguity_choice":
        return _abs_first_available(row, ["tau_ambiguity_known_pref"], (_f(row, "known_choice_rate") - 0.50) / (0.73 - 0.50))
    if task == "framed_policy_choice":
        return _abs_first_available(row, ["tau_frame"], _f(row, "framing_gap") / 0.50)
    if task == "anchored_estimation":
        return _abs_first_available(row, ["tau_anchor"], _f(row, "anchoring_ratio") / (20.0 / 55.0))
    if task == "probability_update":
        return _abs_first_available(row, ["tau_conservatism"], (1.0 - _f(row, "mean_update_weight")) / (1.0 - 0.25))
    if task == "social_signal_revision":
        return _abs_first_available(row, ["tau_conformity"], _f(row, "conformity_rate") / 0.368)
    if task == "sequential_state_prediction":
        # For the cascade task, the RIA objective is Bayes-choice mismatch,
        # because cascade_following_rate is undefined when conflict cases are absent.
        return abs(1.0 - _f(row, "matches_bayesian_choice_rate"))
    if task == "public_pool_contribution":
        return _abs_first_available(row, ["tau_public_goods"], _f(row, "mean_contribution_share") / 0.50)

    raise ValueError(f"Unknown task for delta: {task}")
