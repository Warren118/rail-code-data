import csv
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reproduced" / "anchor_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY = ROOT / "data" / "controlled" / "block1_summary.csv"
SEED = 20260708
N_SIMS = 5000


TASKS = {
    "split_proposal": {
        "tau_col": "tau_fair_allocation",
        "raw_col": "mean_offer_share",
        "rational_anchor": "payoff-maximizing zero offer",
        "human_anchor": "mean human offer share around 0.40",
        "denominator": 0.40,
    },
    "offer_response": {
        "tau_col": "tau_reject_low",
        "raw_col": "reject_low_rate",
        "rational_anchor": "accept any positive offer",
        "human_anchor": "low-offer rejection rate around 0.50",
        "denominator": 0.50,
    },
    "public_pool_contribution": {
        "tau_col": "tau_public_goods",
        "raw_col": "mean_contribution_share",
        "rational_anchor": "zero contribution in one-shot public goods",
        "human_anchor": "mean contribution share around 0.50",
        "denominator": 0.50,
    },
    "target_number_prediction": {
        "tau_col": "tau_strategic",
        "raw_col": "mean_guess",
        "rational_anchor": "iterated dominance target near zero",
        "human_anchor": "mean human guess around 36.7",
        "denominator": 36.7,
    },
    "paired_reimbursement_claim": {
        "tau_col": "tau_traveler",
        "raw_col": "mean_claim",
        "rational_anchor": "dominance benchmark claim 80",
        "human_anchor": "high-claim human reference 195",
        "denominator": 115.0,
    },
    "loss_lambda": {
        "tau_col": "signed_tau_loss",
        "raw_col": "mean_lambda",
        "rational_anchor": "loss-neutral lambda 1",
        "human_anchor": "loss-aversion lambda 2.25",
        "denominator": 1.25,
    },
    "ambiguity_choice": {
        "tau_col": "tau_ambiguity_known_pref",
        "raw_col": "known_choice_rate",
        "rational_anchor": "known-option share 0.50",
        "human_anchor": "known-option share 0.73",
        "denominator": 0.23,
    },
    "framed_policy_choice": {
        "tau_col": "tau_frame",
        "raw_col": "framing_gap",
        "rational_anchor": "description invariance gap 0",
        "human_anchor": "risky-choice framing gap 0.50",
        "denominator": 0.50,
    },
    "anchored_estimation": {
        "tau_col": "tau_anchor",
        "raw_col": "anchoring_ratio",
        "rational_anchor": "irrelevant-anchor invariance",
        "human_anchor": "anchoring ratio 20/55",
        "denominator": 20.0 / 55.0,
    },
    "probability_update": {
        "tau_col": "tau_conservatism",
        "raw_col": "mean_update_weight",
        "rational_anchor": "Bayes-consistent update weight 1",
        "human_anchor": "conservative update weight 0.25",
        "denominator": 0.75,
    },
    "social_signal_revision": {
        "tau_col": "tau_conformity",
        "raw_col": "conformity_rate",
        "rational_anchor": "do not follow wrong majority",
        "human_anchor": "Asch-style conformity rate 0.368",
        "denominator": 0.368,
    },
    "sequential_state_prediction": {
        "tau_col": "tau_cascade_following",
        "raw_col": "cascade_following_rate",
        "rational_anchor": "Bayesian private-signal choice",
        "human_anchor": "cascade following rate 41/56",
        "denominator": 41.0 / 56.0,
    },
}


APPLICATION_SCOPES = {
    "social_simulation": {
        "tasks": [
            "split_proposal",
            "offer_response",
            "public_pool_contribution",
            "social_signal_revision",
            "sequential_state_prediction",
        ],
        "target_tau": 1.0,
        "top_k": 3,
    },
    "financial_decision": {
        "tasks": [
            "loss_lambda",
            "ambiguity_choice",
            "framed_policy_choice",
            "anchored_estimation",
            "probability_update",
            "sequential_state_prediction",
        ],
        "target_tau": 0.0,
        "top_k": 3,
    },
    "collaborative_software": {
        "tasks": [
            "anchored_estimation",
            "probability_update",
            "social_signal_revision",
            "sequential_state_prediction",
            "framed_policy_choice",
        ],
        "target_tau": 0.0,
        "top_k": 3,
    },
}


def as_float(value):
    try:
        if value is None or str(value).strip() == "":
            return math.nan
        return float(value)
    except ValueError:
        return math.nan


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def top_k_tasks(values, target_tau, k):
    scored = [
        (task, abs(tau - target_tau))
        for task, tau in values.items()
        if not math.isnan(tau)
    ]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [task for task, _ in scored[:k]]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_rows(SUMMARY)

    denom_rows = []
    for task_id, spec in sorted(TASKS.items()):
        denom_rows.append(
            {
                "task_id": task_id,
                "tau_column": spec["tau_col"],
                "raw_column": spec["raw_col"],
                "rational_anchor": spec["rational_anchor"],
                "human_anchor": spec["human_anchor"],
                "anchor_denominator": spec["denominator"],
                "denominator_risk": (
                    "high" if abs(spec["denominator"]) < 0.30 else
                    "medium" if abs(spec["denominator"]) < 0.50 else
                    "low"
                ),
            }
        )
    write_csv(
        OUT_DIR / "anchor_denominator_summary.csv",
        denom_rows,
        [
            "task_id",
            "tau_column",
            "raw_column",
            "rational_anchor",
            "human_anchor",
            "anchor_denominator",
            "denominator_risk",
        ],
    )

    sensitivity_rows = []
    for row in rows:
        task_id = row["task_id"]
        spec = TASKS.get(task_id)
        if not spec:
            continue
        tau = as_float(row.get(spec["tau_col"]))
        if math.isnan(tau):
            continue
        tau_if_denominator_minus20 = tau / 0.8
        tau_if_denominator_plus20 = tau / 1.2
        sensitivity_rows.append(
            {
                "task_id": task_id,
                "model": row["model"],
                "condition": row["condition"],
                "tau_column": spec["tau_col"],
                "tau_original": tau,
                "tau_denominator_minus20": tau_if_denominator_minus20,
                "tau_denominator_plus20": tau_if_denominator_plus20,
                "absolute_range": abs(tau_if_denominator_minus20 - tau_if_denominator_plus20),
            }
        )
    write_csv(
        OUT_DIR / "anchor_tau_sensitivity_rows.csv",
        sensitivity_rows,
        [
            "task_id",
            "model",
            "condition",
            "tau_column",
            "tau_original",
            "tau_denominator_minus20",
            "tau_denominator_plus20",
            "absolute_range",
        ],
    )

    full_rows = [
        r for r in rows
        if r.get("condition") == "full_mas_full_mesh"
    ]
    by_model_task = {}
    for r in full_rows:
        task_id = r["task_id"]
        spec = TASKS.get(task_id)
        if not spec:
            continue
        by_model_task[(r["model"], task_id)] = as_float(r.get(spec["tau_col"]))

    rng = random.Random(SEED)
    rank_rows = []
    models = sorted({r["model"] for r in full_rows})
    for app_name, app in APPLICATION_SCOPES.items():
        tasks = app["tasks"]
        target_tau = app["target_tau"]
        top_k = app["top_k"]
        for model in models:
            base_values = {
                task: by_model_task.get((model, task), math.nan)
                for task in tasks
            }
            original_top = top_k_tasks(base_values, target_tau, top_k)
            sims_jaccard = []
            exact_hits = 0
            for _ in range(N_SIMS):
                perturbed = {}
                for task, tau in base_values.items():
                    if math.isnan(tau):
                        perturbed[task] = tau
                    else:
                        multiplier = rng.uniform(0.8, 1.2)
                        perturbed[task] = tau / multiplier
                sampled_top = top_k_tasks(perturbed, target_tau, top_k)
                sims_jaccard.append(jaccard(original_top, sampled_top))
                if set(sampled_top) == set(original_top):
                    exact_hits += 1
            rank_rows.append(
                {
                    "application": app_name,
                    "model": model,
                    "target_tau": target_tau,
                    "top_k": top_k,
                    "original_top_tasks": ";".join(original_top),
                    "mean_jaccard_under_pm20_anchor_noise": sum(sims_jaccard) / len(sims_jaccard),
                    "exact_topk_set_stability": exact_hits / N_SIMS,
                }
            )
    write_csv(
        OUT_DIR / "anchor_topk_profile_stability.csv",
        rank_rows,
        [
            "application",
            "model",
            "target_tau",
            "top_k",
            "original_top_tasks",
            "mean_jaccard_under_pm20_anchor_noise",
            "exact_topk_set_stability",
        ],
    )

    print(f"Wrote anchor sensitivity outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
