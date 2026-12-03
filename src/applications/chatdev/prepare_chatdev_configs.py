# -*- coding: utf-8 -*-
"""Create condition-specific ChatDev configs without modifying ChatDev source logic.

The script copies CompanyConfig/Default into CompanyConfig/RAIL_<condition>_<model_alias>
and changes only text/config fields needed for the experiment.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from rail_chatdev_prompts import condition_guidance


def load_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj, p: Path):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _append_phase_prefix(phase_cfg: dict, prefix: str):
    if not prefix:
        return phase_cfg
    for phase_name, cfg in phase_cfg.items():
        # Keep the original prompt intact. Add condition guidance at the top.
        cfg["phase_prompt"] = [prefix] + cfg.get("phase_prompt", [])
    return phase_cfg


def make_config(chatdev_root: Path, condition: str, model: str, block1_summary: str = "", block2_shapley: str = "",
                output_name: str | None = None, fast: bool = True, top_k_profile: int = 4) -> str:
    default_dir = chatdev_root / "CompanyConfig" / "Default"
    if not default_dir.exists():
        raise FileNotFoundError(f"Default ChatDev config not found: {default_dir}")
    cond = condition.upper()
    model_alias = model.replace("/", "_").replace(":", "_").replace(".", "_").replace("-", "_")
    if output_name is None:
        output_name = f"RAIL_{cond}_{model_alias}"
    out_dir = chatdev_root / "CompanyConfig" / output_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(default_dir, out_dir)

    info = condition_guidance(condition, model, block1_summary, block2_shapley, top_k_profile=top_k_profile)
    chat_cfg = load_json(out_dir / "ChatChainConfig.json")
    phase_cfg = load_json(out_dir / "PhaseConfig.json")
    role_cfg = load_json(out_dir / "RoleConfig.json")

    # Preserve the virtual company background; append experiment condition guidance.
    base_background = chat_cfg.get("background_prompt", "")
    condition_text = info["guidance"].strip()
    if condition_text:
        chat_cfg["background_prompt"] = base_background + "\n\n[RAIL experiment condition guidance]\n" + condition_text
    else:
        chat_cfg["background_prompt"] = base_background

    # MBPP product constraints: still ChatDev software company, but product is a Python module.
    mbpp_prefix = (
        "For this experiment, the customer's product must be a single-file Python utility module named main.py. "
        "Do not propose GUI, web, image, PowerPoint, document, game, or multi-file product features unless explicitly required. "
        "The exact function contract is determined by the task and public tests."
    )
    if condition_text:
        mbpp_prefix += "\n\nCondition guidance:\n" + condition_text
    phase_cfg = _append_phase_prefix(phase_cfg, mbpp_prefix)

    # Minimal changes to reduce irrelevant UI/artifacts and keep local deterministic evaluation clean.
    chat_cfg["gui_design"] = "False"
    chat_cfg["git_management"] = "False"
    chat_cfg["web_spider"] = "False"
    chat_cfg["self_improve"] = "False"
    chat_cfg["incremental_develop"] = "False"
    chat_cfg["with_memory"] = "False"

    if fast:
        # Keep original roles and phase order, but reduce expensive cycles for pilot runs.
        for item in chat_cfg.get("chain", []):
            if item.get("phase") == "CodeCompleteAll":
                item["cycleNum"] = 1
            if item.get("phase") == "CodeReview":
                item["cycleNum"] = 1
            if item.get("phase") == "Test":
                item["cycleNum"] = 1
        # Keep EnvironmentDoc/Manual by default? For pilot speed and single-file module, remove docs.
        # This is the only optional workflow shortening. Set --faithful to preserve docs and original cycles.
        chat_cfg["chain"] = [x for x in chat_cfg.get("chain", []) if x.get("phase") not in {"EnvironmentDoc", "Manual"}]

    dump_json(chat_cfg, out_dir / "ChatChainConfig.json")
    dump_json(phase_cfg, out_dir / "PhaseConfig.json")
    dump_json(role_cfg, out_dir / "RoleConfig.json")

    with open(out_dir / "rail_condition_manifest.json", "w", encoding="utf-8") as f:
        json.dump({
            "condition": condition,
            "condition_label": info["label"],
            "model": model,
            "fast_config": fast,
            "profile_items": info["profile_items"],
            "ria_items": info["ria_items"],
        }, f, indent=2, ensure_ascii=False)
    return output_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chatdev_root", required=True)
    ap.add_argument("--condition", required=True, choices=["C0", "C1", "C2", "C3", "C4", "C4E", "C5", "C6", "C7", "C8"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--block1_summary", default="")
    ap.add_argument("--block2_shapley", default="")
    ap.add_argument("--output_name", default=None)
    ap.add_argument("--faithful", action="store_true", help="Preserve original cycles and docs; slower.")
    args = ap.parse_args()
    name = make_config(Path(args.chatdev_root), args.condition, args.model, args.block1_summary, args.block2_shapley,
                       args.output_name, fast=not args.faithful)
    print(name)


if __name__ == "__main__":
    main()
