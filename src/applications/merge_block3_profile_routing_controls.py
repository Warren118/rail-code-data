#!/usr/bin/env python3
"""Create frozen evaluation datasets for the C7/C8 profile-routing controls.

The script never edits an existing experiment directory.  It copies the
established formal C0--C4 snapshot, the legacy C7 run, and a newly completed
C8 run into a fresh rescue-analysis directory before producing a merged CSV.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parent
RESCUE = ROOT / "Paper_writing" / "rescue_analysis"

CONDITION_ALIASES: Dict[str, str] = {
    "C0": "C0_baseline",
    "C0_baseline": "C0_baseline",
    "C1": "C1_generic",
    "C1_generic_rational": "C1_generic",
    "C1_generic_target": "C1_generic",
    "C2": "C2_profile_only",
    "C2_profile_only": "C2_profile_only",
    "C3": "C3_attribution_only",
    "C3_attribution_only": "C3_attribution_only",
    "C4": "C4_full_rail",
    "C4_full_rail": "C4_full_rail",
    "C7": "C7_wrong_routing_full",
    "C7_wrong_routing_full": "C7_wrong_routing_full",
    "C8": "C8_wrong_profile_full",
    "C8_wrong_profile_full": "C8_wrong_profile_full",
}

SPECS = {
    "trading": {
        "formal": RESCUE / "block3_A_negative_controls" / "source_snapshot" / "formal_block3_A_trading_trials_v2.csv",
        "legacy_c7": RESCUE / "block3_A_negative_controls" / "block3_A_trading_trials_v2.csv",
        "out_dir": RESCUE / "block3_A_profile_routing_controls_v2",
        "merged_name": "block3_A_trading_trials_profile_routing_eval.csv",
        "formal_conditions": {"C0_baseline", "C1_generic", "C2_profile_only", "C3_attribution_only", "C4_full_rail"},
        "case_snapshot": RESCUE / "block3_A_negative_controls" / "source_snapshot" / "trading_cases_v2.jsonl",
    },
    "mirofish": {
        "formal": RESCUE / "block3_B_negative_controls" / "source_snapshot" / "formal_block3_B_trials_final_merged.csv",
        "legacy_c7": RESCUE / "block3_B_negative_controls" / "block3_B_trials.csv",
        "out_dir": RESCUE / "block3_B_profile_routing_controls_v2",
        "merged_name": "block3_B_trials_profile_routing_eval.csv",
        "formal_conditions": {"C0_baseline", "C1_generic", "C2_profile_only", "C3_attribution_only", "C4_full_rail"},
        "case_snapshot": RESCUE / "block3_B_negative_controls" / "source_snapshot" / "formal_block3_B_scoped_ria_run_metadata.json",
    },
}


def canonical_condition(value: object) -> str:
    return CONDITION_ALIASES.get(str(value).strip(), str(value).strip())


def condition_series(df: pd.DataFrame) -> pd.Series:
    raw = df["condition"].astype(str)
    if "condition_normalized" in df.columns:
        raw = df["condition_normalized"].where(df["condition_normalized"].notna(), raw).astype(str)
    return raw.map(canonical_condition)


def select_conditions(path: Path, wanted: Iterable[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, low_memory=False)
    frame["_rail_condition"] = condition_series(frame)
    selected = frame[frame["_rail_condition"].isin(set(wanted))].copy()
    if selected.empty:
        available = sorted(frame["_rail_condition"].dropna().unique())
        raise ValueError(f"No requested conditions in {path}. Available={available}")
    return selected


def copy_snapshot(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze C0--C4/C7/C8 profile-routing evaluation data in a new directory.")
    parser.add_argument("--target", choices=sorted(SPECS), required=True)
    parser.add_argument("--c8_trials", required=True, help="CSV produced by a fresh C8-only run.")
    parser.add_argument("--out_dir", default=None, help="Fresh destination; defaults to the target-specific rescue directory.")
    args = parser.parse_args()

    spec = SPECS[args.target]
    out_dir = Path(args.out_dir) if args.out_dir else spec["out_dir"]
    c8_path = Path(args.c8_trials)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to reuse non-empty destination {out_dir}. Choose a new directory so old results remain frozen."
        )

    formal = select_conditions(spec["formal"], spec["formal_conditions"])
    c7 = select_conditions(spec["legacy_c7"], {"C7_wrong_routing_full"})
    c8 = select_conditions(c8_path, {"C8_wrong_profile_full"})

    required_formal = set(spec["formal_conditions"])
    observed_formal = set(formal["_rail_condition"].unique())
    if observed_formal != required_formal:
        raise ValueError(f"Formal snapshot incomplete: expected={sorted(required_formal)}, observed={sorted(observed_formal)}")
    if set(c7["_rail_condition"].unique()) != {"C7_wrong_routing_full"}:
        raise ValueError("Legacy C7 source does not contain a clean C7-only subset.")
    if set(c8["_rail_condition"].unique()) != {"C8_wrong_profile_full"}:
        raise ValueError("Fresh C8 source does not contain a clean C8-only subset.")

    out_dir.mkdir(parents=True, exist_ok=False)
    snapshots = out_dir / "source_snapshot"
    copy_snapshot(spec["formal"], snapshots / f"formal_{spec['formal'].name}")
    copy_snapshot(spec["legacy_c7"], snapshots / f"legacy_c7_{spec['legacy_c7'].name}")
    copy_snapshot(c8_path, snapshots / f"fresh_c8_{c8_path.name}")
    copy_snapshot(spec["case_snapshot"], snapshots / spec["case_snapshot"].name)

    merged = pd.concat([formal, c7, c8], ignore_index=True, sort=False)
    merged["condition_normalized"] = merged["_rail_condition"]
    merged = merged.drop(columns=["_rail_condition"])
    merged_dir = out_dir / "merged_for_eval"
    merged_dir.mkdir(parents=True, exist_ok=False)
    merged_path = merged_dir / spec["merged_name"]
    merged.to_csv(merged_path, index=False)

    manifest = {
        "target": args.target,
        "purpose": "Frozen C0-C4 + C7 + C8 profile-routing control dataset.",
        "sources": {
            "formal_c0_c4": str(spec["formal"]),
            "legacy_c7": str(spec["legacy_c7"]),
            "fresh_c8": str(c8_path),
        },
        "copied_snapshots": [str(p) for p in sorted(snapshots.iterdir())],
        "conditions": sorted(condition_series(merged).unique()),
        "rows_by_condition": {
            str(k): int(v) for k, v in merged.groupby("condition_normalized").size().items()
        },
        "merged_csv": str(merged_path),
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
