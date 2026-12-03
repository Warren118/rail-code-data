#!/usr/bin/env python3
"""Analyze returned MiroFish human ratings against the private LLM reference."""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import pandas as pd


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[1]
DEFAULT_RATINGS = PACKAGE_ROOT / "data/human_validation/ratings_anonymized.csv"
DEFAULT_KEY = PACKAGE_ROOT / "data/human_validation/item_key_anonymized.csv"
DEFAULT_LLM = PACKAGE_ROOT / "data/human_validation/llm_judge_reference.csv"
VALID_CHOICES = {"A", "B", "TIE"}


def wilson(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total == 0:
        return (math.nan, math.nan)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return center - margin, center + margin


def cohen_kappa(left: Sequence[str], right: Sequence[str]) -> float:
    if not left:
        return math.nan
    categories = sorted(set(left) | set(right))
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    expected = sum(
        (sum(x == category for x in left) / len(left))
        * (sum(x == category for x in right) / len(right))
        for category in categories
    )
    return (observed - expected) / (1 - expected) if expected < 1 else math.nan


def fleiss_kappa(ratings: pd.DataFrame, categories: Sequence[str]) -> float:
    """Fleiss' kappa for a complete item × rater response matrix."""
    if ratings.empty or ratings.isna().any().any() or ratings.shape[1] < 2:
        return math.nan
    n_raters = ratings.shape[1]
    counts = pd.DataFrame(
        [{category: int((row == category).sum()) for category in categories} for _, row in ratings.iterrows()]
    )
    per_item = ((counts.pow(2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))).mean()
    proportions = counts.sum(axis=0) / (len(counts) * n_raters)
    expected = float((proportions**2).sum())
    return float((per_item - expected) / (1 - expected)) if expected < 1 else math.nan


def majority(values: Iterable[str]) -> str:
    counts = pd.Series(list(values)).value_counts()
    if counts.empty:
        return "NO_RATING"
    winners = counts[counts == counts.max()].index.tolist()
    return str(winners[0]) if len(winners) == 1 else "NO_MAJORITY"


def agreement_row(label: str, left: Sequence[str], right: Sequence[str]) -> Dict[str, Any]:
    exact = sum(a == b for a, b in zip(left, right))
    low, high = wilson(exact, len(left))
    decisive = [(a, b) for a, b in zip(left, right) if a in {"A", "B"} and b in {"A", "B"}]
    decisive_hits = sum(a == b for a, b in decisive)
    dlow, dhigh = wilson(decisive_hits, len(decisive))
    return {
        "comparison": label,
        "n": len(left),
        "exact_agreement": exact / len(left) if left else math.nan,
        "exact_ci_low": low,
        "exact_ci_high": high,
        "cohen_kappa": cohen_kappa(list(left), list(right)),
        "decisive_n": len(decisive),
        "decisive_agreement": decisive_hits / len(decisive) if decisive else math.nan,
        "decisive_ci_low": dlow,
        "decisive_ci_high": dhigh,
    }


def load_ratings(paths: Sequence[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path, dtype={"rater_id": str, "item_id": str})
        required = {"dataset_id", "rater_id", "item_id", "choice", "confidence"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frame["source_file"] = path.name
        frames.append(frame)
    ratings = pd.concat(frames, ignore_index=True)
    ratings["choice"] = ratings["choice"].astype(str).str.upper()
    invalid = ratings[~ratings["choice"].isin(VALID_CHOICES)]
    if not invalid.empty:
        raise ValueError(f"Invalid human choices: {invalid[['rater_id', 'item_id', 'choice']].to_dict('records')}")
    duplicated = ratings.duplicated(["dataset_id", "rater_id", "item_id"], keep=False)
    if duplicated.any():
        raise ValueError("Duplicate rater-item rows found; keep one final export per rater.")
    return ratings


def analyze(args: argparse.Namespace) -> None:
    ratings = load_ratings(args.ratings)
    key = pd.read_csv(args.key, dtype=str)
    llm = pd.read_csv(args.llm_reference, dtype=str)

    datasets = ratings["dataset_id"].dropna().unique().tolist()
    if len(datasets) != 1:
        raise ValueError(f"Expected one dataset ID, found {datasets}")
    dataset_id = datasets[0]
    key = key[key["dataset_id"] == dataset_id].copy()
    llm = llm[llm["dataset_id"] == dataset_id].copy()
    if key.empty or llm.empty:
        raise ValueError(f"Private key/reference does not match dataset {dataset_id}")

    human_items = set(ratings["item_id"])
    unknown = human_items - set(key["item_id"])
    if unknown:
        raise ValueError(f"Ratings contain unknown item IDs: {sorted(unknown)}")

    item_matrix = ratings.pivot(index="item_id", columns="rater_id", values="choice").sort_index()
    complete_items = item_matrix.dropna()
    raters = item_matrix.columns.astype(str).tolist()
    consensus = pd.DataFrame(
        {
            "item_id": item_matrix.index,
            "human_majority": [majority(row.dropna().tolist()) for _, row in item_matrix.iterrows()],
            "human_ratings_n": item_matrix.notna().sum(axis=1).to_numpy(),
            "human_A": (item_matrix == "A").sum(axis=1).to_numpy(),
            "human_B": (item_matrix == "B").sum(axis=1).to_numpy(),
            "human_TIE": (item_matrix == "TIE").sum(axis=1).to_numpy(),
        }
    )
    consensus = consensus.merge(key, on="item_id", how="left")

    ratings_decoded = ratings.merge(
        key[
            [
                "item_id",
                "evaluated_model",
                "comparison_name",
                "condition_x",
                "condition_y",
                "display_a_condition",
                "display_b_condition",
            ]
        ],
        on="item_id",
        how="left",
    )
    ratings_decoded["chosen_condition"] = ratings_decoded.apply(
        lambda row: row["display_a_condition"]
        if row["choice"] == "A"
        else row["display_b_condition"]
        if row["choice"] == "B"
        else "TIE",
        axis=1,
    )
    consensus["human_majority_condition"] = consensus.apply(
        lambda row: row["display_a_condition"]
        if row["human_majority"] == "A"
        else row["display_b_condition"]
        if row["human_majority"] == "B"
        else row["human_majority"],
        axis=1,
    )

    agreement_rows: List[Dict[str, Any]] = []
    for left_rater, right_rater in combinations(raters, 2):
        paired = item_matrix[[left_rater, right_rater]].dropna()
        agreement_rows.append(
            agreement_row(
                f"human:{left_rater} vs human:{right_rater}",
                paired[left_rater].tolist(),
                paired[right_rater].tolist(),
            )
        )

    llm_joined = ratings.merge(
        llm[["item_id", "judge_model", "llm_winner_display"]], on="item_id", how="inner"
    )
    for (rater, judge), group in llm_joined.groupby(["rater_id", "judge_model"], sort=True):
        agreement_rows.append(
            agreement_row(
                f"human:{rater} vs llm:{judge}",
                group["choice"].tolist(),
                group["llm_winner_display"].tolist(),
            )
        )

    panel_individual = consensus[["item_id", "human_majority"]].merge(
        llm[["item_id", "judge_model", "llm_winner_display"]], on="item_id", how="inner"
    )
    panel_individual = panel_individual[panel_individual["human_majority"].isin(VALID_CHOICES)]
    for judge, group in panel_individual.groupby("judge_model", sort=True):
        agreement_rows.append(
            agreement_row(
                f"human panel majority vs llm:{judge}",
                group["human_majority"].tolist(),
                group["llm_winner_display"].tolist(),
            )
        )

    llm_matrix = llm.pivot(index="item_id", columns="judge_model", values="llm_winner_display")
    llm_consensus = pd.Series(index=llm_matrix.index, dtype=object)
    for item_id, row in llm_matrix.iterrows():
        values = row.dropna().tolist()
        llm_consensus.loc[item_id] = values[0] if values and len(set(values)) == 1 else "NO_CONSENSUS"
    panel_vs_llm = consensus[["item_id", "human_majority"]].merge(
        llm_consensus.rename("llm_consensus"), left_on="item_id", right_index=True
    )
    panel_vs_llm = panel_vs_llm[
        panel_vs_llm["human_majority"].isin(VALID_CHOICES)
        & panel_vs_llm["llm_consensus"].isin(VALID_CHOICES)
    ]
    if not panel_vs_llm.empty:
        agreement_rows.append(
            agreement_row(
                "human panel majority vs unanimous LLM judges",
                panel_vs_llm["human_majority"].tolist(),
                panel_vs_llm["llm_consensus"].tolist(),
            )
        )

    agreement = pd.DataFrame(agreement_rows)

    strata_rows: List[Dict[str, Any]] = []
    consensus_with_llm = consensus.merge(
        llm[["item_id", "judge_model", "llm_winner_display"]], on="item_id", how="inner"
    )
    consensus_with_llm = consensus_with_llm[consensus_with_llm["human_majority"].isin(VALID_CHOICES)]
    for (model, comparison, judge), group in consensus_with_llm.groupby(
        ["evaluated_model", "comparison_name", "judge_model"], sort=True
    ):
        row = agreement_row(
            f"{model} | {comparison} | {judge}",
            group["human_majority"].tolist(),
            group["llm_winner_display"].tolist(),
        )
        row.update({"evaluated_model": model, "comparison_name": comparison, "judge_model": judge})
        strata_rows.append(row)
    by_stratum = pd.DataFrame(strata_rows)

    preference_rows: List[Dict[str, Any]] = []

    def append_preference(group: pd.DataFrame, source: str, choice_column: str) -> None:
        condition_x = str(group["condition_x"].iloc[0])
        condition_y = str(group["condition_y"].iloc[0])
        choices = group[choice_column].astype(str)
        x_wins = int((choices == condition_x).sum())
        y_wins = int((choices == condition_y).sum())
        ties = int((choices == "TIE").sum())
        no_majority = int((choices == "NO_MAJORITY").sum())
        scored_n = x_wins + y_wins + ties
        preference_rows.append(
            {
                "source": source,
                "evaluated_model": group["evaluated_model"].iloc[0],
                "comparison_name": group["comparison_name"].iloc[0],
                "condition_x": condition_x,
                "condition_y": condition_y,
                "x_wins": x_wins,
                "y_wins": y_wins,
                "ties": ties,
                "no_majority": no_majority,
                "scored_n": scored_n,
                "x_tie_adjusted_score": (x_wins + 0.5 * ties) / scored_n if scored_n else math.nan,
            }
        )

    for (_, _), group in ratings_decoded.groupby(
        ["evaluated_model", "comparison_name"], sort=True
    ):
        append_preference(group, "individual_human_votes", "chosen_condition")
    for (_, _), group in consensus.groupby(["evaluated_model", "comparison_name"], sort=True):
        append_preference(group, "human_panel_majority", "human_majority_condition")

    llm_decoded = llm.merge(
        key[["item_id", "evaluated_model", "comparison_name", "condition_x", "condition_y"]],
        on="item_id",
        how="left",
    )
    for (_, _, judge), group in llm_decoded.groupby(
        ["evaluated_model", "comparison_name", "judge_model"], sort=True
    ):
        append_preference(group, f"llm:{judge}", "winner_condition")
    preference = pd.DataFrame(preference_rows)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    consensus.to_csv(output_dir / "human_item_consensus.csv", index=False, encoding="utf-8-sig")
    agreement.to_csv(output_dir / "agreement_summary.csv", index=False, encoding="utf-8-sig")
    by_stratum.to_csv(output_dir / "agreement_by_stratum.csv", index=False, encoding="utf-8-sig")
    preference.to_csv(output_dir / "condition_preference_summary.csv", index=False, encoding="utf-8-sig")

    summary = {
        "dataset_id": dataset_id,
        "raters": raters,
        "rater_count": len(raters),
        "rated_items_union": int(item_matrix.shape[0]),
        "items_completed_by_all_raters": int(complete_items.shape[0]),
        "fleiss_kappa_complete_items": fleiss_kappa(complete_items, ["A", "B", "TIE"]),
        "llm_judge_models": sorted(llm["judge_model"].unique().tolist()),
        "llm_unanimous_items": int((llm_consensus != "NO_CONSENSUS").sum()),
        "human_panel_majority_items": int(consensus["human_majority"].isin(VALID_CHOICES).sum()),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        f"# MiroFish human-validation summary",
        "",
        f"- Dataset: `{dataset_id}`",
        f"- Human raters: {len(raters)} ({', '.join(raters)})",
        f"- Items rated by every rater: {complete_items.shape[0]} / {item_matrix.shape[0]}",
        f"- Fleiss' kappa across humans: {summary['fleiss_kappa_complete_items']:.3f}",
        f"- Items with unanimous LLM-judge choice: {summary['llm_unanimous_items']} / {len(llm_consensus)}",
        "",
        "See `agreement_summary.csv` for human–human and human–LLM exact agreement,",
        "Cohen's kappa, decisive-only agreement, and Wilson 95% intervals.",
    ]
    (output_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Outputs: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", nargs="+", type=Path, default=[DEFAULT_RATINGS])
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--llm-reference", type=Path, default=DEFAULT_LLM)
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "reproduced/human_validation")
    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
