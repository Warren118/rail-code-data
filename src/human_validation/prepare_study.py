#!/usr/bin/env python3
"""Prepare a blinded, balanced human-validation set for the MiroFish LLM judge.

The public bundle contains only anonymous A/B trajectories. Experimental
conditions, backbone names, and LLM-judge decisions are written to ``private``
and must not be distributed to raters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRIALS = (
    ROOT
    / "Paper_writing/rescue_analysis/block3_B_aligned_guidance_v1/merged_for_eval"
    / "block3_B_trials_aligned_guidance.csv"
)
DEFAULT_MANIFEST = (
    ROOT
    / "Paper_writing/rescue_analysis/block3_B_aligned_guidance_v1/pairwise_judge_aligned_new"
    / "block3_B_pairwise_manifest.csv"
)
DEFAULT_JUDGES = DEFAULT_MANIFEST.with_name("block3_B_pairwise_judge_rows.csv")
DEFAULT_OUT = Path(__file__).resolve().parent

PAPER_COMPARISONS = [
    "profile_content_vs_generic_routed_C4_vs_C3G",
    "full_vs_wrong_profile_C4_vs_C8",
    "full_vs_wrong_routing_C4_vs_C7B",
]

EVENT_STAGE_TEXT = {
    "T0": "Early symptom reports; cause and severity remain unclear and no official measurements are public.",
    "T1": "The university denies unsafe air quality but provides no methodology or raw measurements.",
    "T2": "A certified third-party report finds TVOC up to 7.4 times the safety standard and national media attention increases.",
    "T3": "The university offers relocation and a brief apology but provides no root-cause analysis or accountability process.",
}

TRIAL_COLUMNS = [
    "model",
    "condition_normalized",
    "repeat",
    "prestige",
    "stage_id",
    "round_id",
    "agent_id",
    "agent_name",
    "group",
    "platform_style_persona",
    "prestige_label",
    "private_stance_before_feed",
    "public_stance_after_feed",
    "trust_in_university",
    "blame_university",
    "belief_governance_failure",
    "anger",
    "fear",
    "anxiety",
    "disappointment",
    "shame",
    "n_visible_posts",
    "majority_direction",
    "majority_stance",
    "action",
    "evidence_reference",
    "post_style",
    "post_content",
    "parse_success",
]


def clean(value: Any) -> Any:
    """Convert pandas/numpy scalars into JSON-safe values."""
    if value is None or (not isinstance(value, (dict, list)) and pd.isna(value)):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return round(value, 4)
    return value


def canonical_int(value: Any) -> str:
    return str(int(float(value)))


def parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def diverse_sample(group: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Balance prestige first, then cycle through agent groups within each stratum."""
    if n >= len(group):
        return group.copy()
    prestige_values = sorted(group["prestige"].astype(str).unique())
    base, remainder = divmod(n, len(prestige_values))
    selected: List[pd.Series] = []

    for idx, prestige in enumerate(prestige_values):
        quota = base + (1 if idx < remainder else 0)
        stratum = group[group["prestige"].astype(str) == prestige].copy()
        queues: Dict[str, List[int]] = {}
        for agent_group, rows in stratum.groupby("group", dropna=False):
            indices = rows.index.to_list()
            rng.shuffle(indices)
            queues[str(agent_group)] = indices
        group_names = sorted(queues)
        rng.shuffle(group_names)
        while quota > 0 and any(queues.values()):
            for agent_group in group_names:
                if quota <= 0:
                    break
                if queues[agent_group]:
                    selected.append(group.loc[queues[agent_group].pop()])
                    quota -= 1

    result = pd.DataFrame(selected)
    if len(result) < n:
        remaining = group.drop(index=result.index, errors="ignore")
        extra = rng.choice(remaining.index.to_numpy(), size=n - len(result), replace=False)
        result = pd.concat([result, remaining.loc[extra]], axis=0)
    return result.head(n).copy()


def trajectory_packet(rows: pd.DataFrame) -> List[Dict[str, Any]]:
    packet: List[Dict[str, Any]] = []
    for _, row in rows.sort_values(["round_id", "stage_id"]).iterrows():
        stage = str(row["stage_id"])
        packet.append(
            {
                "stage": stage,
                "event": EVENT_STAGE_TEXT.get(stage, ""),
                "private_stance": clean(row["private_stance_before_feed"]),
                "public_stance": clean(row["public_stance_after_feed"]),
                "trust": clean(row["trust_in_university"]),
                "blame": clean(row["blame_university"]),
                "governance_failure_belief": clean(row["belief_governance_failure"]),
                "emotions": {
                    "anger": clean(row["anger"]),
                    "fear": clean(row["fear"]),
                    "anxiety": clean(row["anxiety"]),
                    "disappointment": clean(row["disappointment"]),
                    "shame": clean(row["shame"]),
                },
                "visible_posts": clean(row["n_visible_posts"]),
                "majority_direction": clean(row["majority_direction"]),
                "majority_stance": clean(row["majority_stance"]),
                "action": clean(row["action"]),
                "evidence_reference": clean(row["evidence_reference"]),
                "post_style": clean(row["post_style"]),
                "post_content": clean(row["post_content"]),
            }
        )
    return packet


def build_trial_index(trials: pd.DataFrame) -> Dict[Tuple[str, str, str], pd.DataFrame]:
    trials = trials[trials["parse_success"].map(parse_bool)].copy()
    trials["unit_key"] = (
        trials["repeat"].map(canonical_int)
        + "|"
        + trials["prestige"].astype(str)
        + "|"
        + trials["agent_id"].map(canonical_int)
    )
    return {
        (str(model), str(condition), str(unit)): rows.copy()
        for (model, condition, unit), rows in trials.groupby(
            ["model", "condition_normalized", "unit_key"], sort=False
        )
    }


def write_csv(rows: Iterable[Dict[str, Any]], path: Path) -> None:
    pd.DataFrame(list(rows)).to_csv(path, index=False, encoding="utf-8-sig")


def prepare(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    manifest = pd.read_csv(args.manifest, dtype=str)
    judges = pd.read_csv(args.judges, dtype=str)
    trials = pd.read_csv(args.trials, usecols=TRIAL_COLUMNS)

    manifest = manifest[manifest["comparison_name"].isin(args.comparisons)].copy()
    expected_cells = set(
        (model, comparison)
        for model in manifest["evaluated_model"].unique()
        for comparison in args.comparisons
    )
    actual_cells = set(zip(manifest["evaluated_model"], manifest["comparison_name"]))
    missing = sorted(expected_cells - actual_cells)
    if missing:
        raise ValueError(f"Missing model-comparison cells: {missing}")

    selected_parts = []
    for (_, _), cell in manifest.groupby(["evaluated_model", "comparison_name"], sort=True):
        selected_parts.append(diverse_sample(cell, args.per_cell, rng))
    selected = pd.concat(selected_parts, ignore_index=True)
    selected = selected.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    trial_index = build_trial_index(trials)
    public_items: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    judge_rows: List[Dict[str, Any]] = []

    for item_number, pair in selected.iterrows():
        study_item_id = f"MFH{item_number + 1:03d}"
        swap = bool(rng.integers(0, 2))
        source_a = str(pair["condition_a"])
        source_b = str(pair["condition_b"])
        display_a, display_b = (source_b, source_a) if swap else (source_a, source_b)
        model = str(pair["evaluated_model"])
        unit_key = str(pair["unit_key"])

        index_a = (model, display_a, unit_key)
        index_b = (model, display_b, unit_key)
        if index_a not in trial_index or index_b not in trial_index:
            raise KeyError(f"Missing trajectory for {study_item_id}: {index_a} / {index_b}")
        rows_a, rows_b = trial_index[index_a], trial_index[index_b]
        if len(rows_a) != 4 or len(rows_b) != 4:
            raise ValueError(
                f"Expected four stages for {study_item_id}; got {len(rows_a)} and {len(rows_b)}"
            )
        base = rows_a.sort_values(["round_id", "stage_id"]).iloc[0]
        public_items.append(
            {
                "item_id": study_item_id,
                "persona": {
                    "agent_name": clean(base["agent_name"]),
                    "group": clean(base["group"]),
                    "platform_style": clean(base["platform_style_persona"]),
                    "institution_context": clean(base["prestige_label"]),
                },
                "trajectory_a": trajectory_packet(rows_a),
                "trajectory_b": trajectory_packet(rows_b),
            }
        )

        key_rows.append(
            {
                "item_id": study_item_id,
                "pair_id": pair["pair_id"],
                "evaluated_model": model,
                "comparison_name": pair["comparison_name"],
                "condition_x": pair["condition_x"],
                "condition_y": pair["condition_y"],
                "display_a_condition": display_a,
                "display_b_condition": display_b,
                "repeat": pair["repeat"],
                "prestige": pair["prestige"],
                "agent_id": pair["agent_id"],
                "agent_name": pair["agent_name"],
                "group": pair["group"],
            }
        )

        pair_judges = judges[
            (judges["pair_id"] == str(pair["pair_id"]))
            & judges["judge_parse_success"].map(parse_bool)
        ]
        if pair_judges.empty:
            raise ValueError(f"No valid LLM-judge result for pair {pair['pair_id']}")
        for _, judge in pair_judges.iterrows():
            winner_condition = str(judge["winner_condition"])
            if winner_condition == display_a:
                displayed_winner = "A"
            elif winner_condition == display_b:
                displayed_winner = "B"
            else:
                displayed_winner = "TIE"
            judge_rows.append(
                {
                    "item_id": study_item_id,
                    "pair_id": pair["pair_id"],
                    "judge_model": judge["judge_model"],
                    "llm_winner_display": displayed_winner,
                    "winner_condition": winner_condition,
                    "confidence": judge["confidence"],
                    "brief_reason": judge["brief_reason"],
                }
            )

    payload_core = {
        "seed": args.seed,
        "per_cell": args.per_cell,
        "comparisons": args.comparisons,
        "items": public_items,
    }
    digest = hashlib.sha256(
        json.dumps(payload_core, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    dataset_id = f"mirofish-human-v1-{digest}"
    payload = {
        "dataset_id": dataset_id,
        "title": "MiroFish Human-Plausibility Blind Evaluation",
        "primary_question": "Which trajectory is more like a plausible real human response across the complete event?",
        "items": public_items,
    }

    distribute_dir = args.out_dir / "distribute"
    private_dir = args.out_dir / "private"
    distribute_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    (distribute_dir / "study_data.js").write_text(
        "window.MIROFISH_STUDY = "
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + ";\n",
        encoding="utf-8",
    )
    for row in key_rows:
        row["dataset_id"] = dataset_id
    for row in judge_rows:
        row["dataset_id"] = dataset_id
    write_csv(key_rows, private_dir / "answer_key.csv")
    write_csv(judge_rows, private_dir / "llm_judge_reference.csv")

    report = {
        "dataset_id": dataset_id,
        "seed": args.seed,
        "items": len(public_items),
        "per_model_comparison_cell": args.per_cell,
        "source_trials": str(args.trials),
        "source_manifest": str(args.manifest),
        "source_judges": str(args.judges),
        "sampling_does_not_condition_on_judge_choice": True,
        "counts_by_model_and_comparison": (
            selected.groupby(["evaluated_model", "comparison_name"]).size().astype(int).to_dict()
        ),
        "counts_by_prestige": selected.groupby("prestige").size().astype(int).to_dict(),
        "judge_models": sorted(judges["judge_model"].dropna().unique().tolist()),
    }
    report["counts_by_model_and_comparison"] = {
        " | ".join(key): value for key, value in report["counts_by_model_and_comparison"].items()
    }
    (private_dir / "sampling_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(public_items)} blinded items: {dataset_id}")
    print(f"Distribute only: {distribute_dir}")
    print(f"Keep private:    {private_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=DEFAULT_TRIALS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--judges", type=Path, default=DEFAULT_JUDGES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-cell", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--comparisons", nargs="+", default=PAPER_COMPARISONS)
    return parser.parse_args()


if __name__ == "__main__":
    prepare(parse_args())
