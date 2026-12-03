#!/usr/bin/env python3
"""Freeze aligned guidance evaluations without touching legacy experiment files.

The merged analysis set contains frozen formal C0/C1/C2/C4 rows and fresh
C3G/C7B/C8 rows. Historical C3 and C7 are retained in their original output
directories but deliberately excluded because their prompt implementations
follow an earlier, non-matched ablation protocol.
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

ALIASES: Dict[str, str] = {
    "C0": "C0_baseline",
    "C0_baseline": "C0_baseline",
    "C1": "C1_generic",
    "C1_generic_target": "C1_generic",
    "C1_generic_rational": "C1_generic",
    "C2": "C2_profile_only",
    "C2_profile_only": "C2_profile_only",
    "C3G": "C3_generic_routed",
    "C3_generic_routed": "C3_generic_routed",
    "C4": "C4_full_rail",
    "C4_full_rail": "C4_full_rail",
    "C7B": "C7_wrong_routing_blind",
    "C7_wrong_routing_blind": "C7_wrong_routing_blind",
    "C8": "C8_wrong_profile_full",
    "C8_wrong_profile_full": "C8_wrong_profile_full",
}

SPECS = {
    "trading": {
        "formal": RESCUE / "block3_A_negative_controls" / "source_snapshot" / "formal_block3_A_trading_trials_v2.csv",
        "case_snapshot": RESCUE / "block3_A_negative_controls" / "source_snapshot" / "trading_cases_v2.jsonl",
        "out_dir": RESCUE / "block3_A_aligned_guidance_v1",
        "merged_name": "block3_A_trading_trials_aligned_guidance.csv",
        "output_condition": {
            "C0_baseline": "C0_baseline", "C1_generic": "C1_generic_rational",
            "C2_profile_only": "C2_profile_only", "C3_generic_routed": "C3_generic_routed",
            "C4_full_rail": "C4_full_rail", "C7_wrong_routing_blind": "C7_wrong_routing_blind",
            "C8_wrong_profile_full": "C8_wrong_profile_full",
        },
    },
    "mirofish": {
        "formal": RESCUE / "block3_B_negative_controls" / "source_snapshot" / "formal_block3_B_trials_final_merged.csv",
        "case_snapshot": RESCUE / "block3_B_negative_controls" / "source_snapshot" / "formal_block3_B_scoped_ria_run_metadata.json",
        "out_dir": RESCUE / "block3_B_aligned_guidance_v1",
        "merged_name": "block3_B_trials_aligned_guidance.csv",
        "output_condition": {
            "C0_baseline": "C0_baseline", "C1_generic": "C1_generic_target",
            "C2_profile_only": "C2_profile_only", "C3_generic_routed": "C3_generic_routed",
            "C4_full_rail": "C4_full_rail", "C7_wrong_routing_blind": "C7_wrong_routing_blind",
            "C8_wrong_profile_full": "C8_wrong_profile_full",
        },
    },
}

FORMAL = {"C0_baseline", "C1_generic", "C2_profile_only", "C4_full_rail"}
FRESH = {"C3_generic_routed", "C7_wrong_routing_blind", "C8_wrong_profile_full"}


def canonical(value: object) -> str:
    raw = str(value).strip()
    return ALIASES.get(raw, raw)


def conditions(frame: pd.DataFrame) -> pd.Series:
    raw = frame["condition"].astype(str)
    if "condition_normalized" in frame.columns:
        raw = frame["condition_normalized"].where(frame["condition_normalized"].notna(), raw).astype(str)
    return raw.map(canonical)


def read_subset(path: Path, wanted: Iterable[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, low_memory=False)
    frame["_aligned_condition"] = conditions(frame)
    subset = frame[frame["_aligned_condition"].isin(set(wanted))].copy()
    found = set(subset["_aligned_condition"].unique())
    if found != set(wanted):
        raise ValueError(f"{path} is missing {sorted(set(wanted) - found)}; found={sorted(found)}")
    return subset


def copy_snapshot(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a fresh C0/C1/C2/C4 + C3G/C7B/C8 aligned analysis dataset.")
    parser.add_argument("--target", required=True, choices=sorted(SPECS))
    parser.add_argument("--fresh_trials", required=True, help="CSV from one fresh C3G/C7B/C8 run.")
    parser.add_argument("--out_dir", default=None, help="Must be a new empty destination directory.")
    args = parser.parse_args()

    spec = SPECS[args.target]
    out_dir = Path(args.out_dir) if args.out_dir else spec["out_dir"]
    fresh_path = Path(args.fresh_trials)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty destination: {out_dir}")

    formal = read_subset(spec["formal"], FORMAL)
    fresh = read_subset(fresh_path, FRESH)
    out_dir.mkdir(parents=True, exist_ok=False)
    snapshot = out_dir / "source_snapshot"
    copy_snapshot(spec["formal"], snapshot / f"formal_{spec['formal'].name}")
    copy_snapshot(fresh_path, snapshot / f"fresh_{fresh_path.name}")
    copy_snapshot(spec["case_snapshot"], snapshot / spec["case_snapshot"].name)

    merged = pd.concat([formal, fresh], ignore_index=True, sort=False)
    merged["condition_normalized"] = merged["_aligned_condition"].map(spec["output_condition"])
    merged = merged.drop(columns=["_aligned_condition"])
    merged_dir = out_dir / "merged_for_eval"
    merged_dir.mkdir(exist_ok=False)
    merged_path = merged_dir / spec["merged_name"]
    merged.to_csv(merged_path, index=False)

    manifest = {
        "target": args.target,
        "protocol": {
            "C0": "baseline",
            "C1": "generic target broadcast",
            "C2": "profile broadcast",
            "C3G": "generic target routed by R/I/A",
            "C4": "profile content routed by R/I/A",
            "C7B": "profile content with blind wrong routing",
            "C8": "wrong profile content with retained routing",
        },
        "sources": {"formal_c0_c1_c2_c4": str(spec["formal"]), "fresh_c3g_c7b_c8": str(fresh_path)},
        "rows_by_condition": {str(k): int(v) for k, v in merged.groupby("condition_normalized").size().items()},
        "merged_csv": str(merged_path),
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
