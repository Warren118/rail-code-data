# -*- coding: utf-8 -*-
"""Legacy/partial ChatDev execution wrapper.

This file does not generate the final aligned C0/C1/C2V/C3G/C4V/C7B/C8
protocol reported in Supplement Table 10. See the directory README and the
frozen structured outcomes under data/applications/ for the submitted evidence.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

from rail_chatdev_prompts import base_task_wrapper, condition_guidance
from prepare_chatdev_configs import make_config


def load_tasks(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def safe_name(s: str, max_len: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(s)).strip("_")
    return (s[:max_len] or "x")


def read_existing(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def append_csv(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    # Preserve stable field order.
    fields = [
        "run_id", "task_id", "benchmark", "model", "model_api_name", "condition", "condition_label", "repeat",
        "status", "returncode", "elapsed_seconds", "project_name", "org_name", "config_name", "software_dir",
        "log_path", "stdout_tail", "stderr_tail", "prompt_chars", "task_mode", "error"
    ]
    for k in row.keys():
        if k not in fields:
            fields.append(k)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row)


def latest_warehouse_dir(chatdev_root: Path, prefix: str, before: set[str]) -> Path | None:
    wh = chatdev_root / "WareHouse"
    if not wh.exists():
        return None
    candidates = []
    for p in wh.iterdir():
        if p.is_dir() and p.name.startswith(prefix) and p.name not in before:
            candidates.append(p)
    if not candidates:
        # fallback: any matching existing dir, newest first
        candidates = [p for p in wh.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def current_warehouse_names(chatdev_root: Path) -> set[str]:
    wh = chatdev_root / "WareHouse"
    wh.mkdir(exist_ok=True)
    return {p.name for p in wh.iterdir()}


def run_one(chatdev_root: Path, task: dict, model: str, model_api_name: str, condition: str, repeat: int,
            block1_summary: str, block2_shapley: str, out_dir: Path, faithful: bool, python_exe: str,
            run_timeout: int, task_mode: str = "public") -> dict:
    info = condition_guidance(condition, model, block1_summary, block2_shapley)
    config_name = make_config(chatdev_root, condition, model, block1_summary, block2_shapley,
                              fast=not faithful)
    task_prompt = base_task_wrapper(task, mode=task_mode)
    task_id = str(task["task_id"])
    project_name = safe_name(f"mbpp{task_id}_{condition}_r{repeat}", 42)
    org_name = safe_name(f"RAIL_{safe_name(model, 16)}", 32)
    prefix = f"{project_name}_{org_name}_"
    before = current_warehouse_names(chatdev_root)
    cmd = [
        python_exe,
        "run.py",
        "--config", config_name,
        "--org", org_name,
        "--task", task_prompt,
        "--name", project_name,
        "--model", "GPT_4O_MINI",  # actual API model can be overridden by RAIL_CHATDEV_MODEL_NAME patch/env
    ]
    env = os.environ.copy()
    # Force UTF-8 in the ChatDev child process so Windows GBK consoles do not crash on emoji.
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    if model_api_name:
        env["RAIL_CHATDEV_MODEL_NAME"] = model_api_name
    start = time.time()
    status = "success"
    error = ""
    try:
        cp = subprocess.run(cmd, cwd=str(chatdev_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace", env=env, timeout=run_timeout)
        returncode = cp.returncode
        if returncode != 0:
            status = "error"
            error = cp.stderr[-2000:] or cp.stdout[-2000:]
    except subprocess.TimeoutExpired as e:
        returncode = -999
        status = "timeout"
        error = f"timeout after {run_timeout}s"
        # Keep partial output for debugging.
        class _CP:
            stdout = (e.stdout or "") if isinstance(e.stdout, str) else ""
            stderr = (e.stderr or "") if isinstance(e.stderr, str) else ""
        cp = _CP()
    elapsed = time.time() - start
    software_dir = latest_warehouse_dir(chatdev_root, prefix, before)
    log_path = ""
    if software_dir:
        logs = sorted(software_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        log_path = str(logs[0]) if logs else ""
    return {
        "run_id": f"{task_id}_{safe_name(model,20)}_{condition}_r{repeat}",
        "task_id": task_id,
        "benchmark": task.get("benchmark", "mbpp_sanitized"),
        "model": model,
        "model_api_name": model_api_name or "",
        "condition": condition,
        "condition_label": info["label"],
        "repeat": repeat,
        "status": status,
        "returncode": returncode,
        "elapsed_seconds": f"{elapsed:.3f}",
        "project_name": project_name,
        "org_name": org_name,
        "config_name": config_name,
        "software_dir": str(software_dir) if software_dir else "",
        "log_path": log_path,
        "stdout_tail": getattr(cp, "stdout", "")[-4000:] if getattr(cp, "stdout", None) else "",
        "stderr_tail": getattr(cp, "stderr", "")[-4000:] if getattr(cp, "stderr", None) else "",
        "prompt_chars": len(task_prompt),
        "task_mode": task_mode,
        "error": error,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chatdev_root", required=True)
    ap.add_argument("--tasks", required=True, help="JSONL produced by make_mbpp_subset.py")
    ap.add_argument("--block1_summary", default="")
    ap.add_argument("--block2_shapley", default="")
    ap.add_argument("--models", nargs="+", default=["gpt-5.4-mini"])
    ap.add_argument("--model_api_names", nargs="*", default=None, help="Optional API model names aligned with --models; e.g. gpt-5.4-mini")
    ap.add_argument("--conditions", nargs="+", default=["C0", "C1", "C4"])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--faithful", action="store_true", help="Use original ChatDev cycles/docs; much slower.")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--run_timeout", type=int, default=300)
    ap.add_argument("--task_mode", default="public", choices=["public", "nl_hidden", "hidden", "requirement_only", "no_public_tests"], help="Prompt wrapper mode. nl_hidden hides public assert tests and evaluates externally with hidden tests.")
    ap.add_argument("--stop_after_errors", type=int, default=0, help="Stop after this many non-success runs; 0 means never stop.")
    args = ap.parse_args()

    chatdev_root = Path(args.chatdev_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(Path(args.tasks))
    if args.limit and args.limit > 0:
        tasks = tasks[:args.limit]
    model_api_names = args.model_api_names or args.models
    if len(model_api_names) != len(args.models):
        raise ValueError("--model_api_names must have same length as --models when provided")

    trials_path = out_dir / "block3D_chatdev_trials.csv"
    done = set()
    if args.resume:
        for r in read_existing(trials_path):
            if r.get("status") == "success":
                done.add((r.get("task_id"), r.get("model"), r.get("condition"), int(r.get("repeat", 0))))

    # Save manifest and task copy.
    with open(out_dir / "block3D_chatdev_manifest.json", "w", encoding="utf-8") as f:
        json.dump({
            "scenario": "Block 3D ChatDev Virtual Software Company Rational Validation",
            "design_principle": "Preserve ChatDev v1 application workflow; vary only condition guidance and MBPP customer tasks.",
            "chatdev_root": str(chatdev_root),
            "models": args.models,
            "model_api_names": model_api_names,
            "conditions": args.conditions,
            "repeats": args.repeats,
            "task_count": len(tasks),
            "faithful_config": args.faithful,
            "task_mode": args.task_mode,
            "task_mode_note": "public exposes MBPP assert tests; nl_hidden exposes only natural-language requirement plus callable name, then uses hidden evaluation.",
            "conditions_note": "C0 baseline, C1 generic software-quality, C2 profile-only, C3 R/I/A attribution-only, legacy C4 compact full RAIL, C4E explicit profile+RIA full RAIL, C6 attribution-only operator control, C7 explicit wrong-routing full control, and C8 explicit wrong-profile full control.",
        }, f, indent=2, ensure_ascii=False)
    with open(out_dir / "chatdev_tasks_used.jsonl", "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    total = len(tasks) * len(args.models) * len(args.conditions) * args.repeats
    idx = 0
    consecutive_errors = 0
    for model, api_name in zip(args.models, model_api_names):
        for cond in args.conditions:
            for t in tasks:
                for rep in range(args.repeats):
                    idx += 1
                    key = (str(t["task_id"]), model, cond, rep)
                    if key in done:
                        print(f"[{idx}/{total}] skip done {key}")
                        continue
                    print(f"[{idx}/{total}] model={model} api={api_name} condition={cond} task={t['task_id']} repeat={rep}", flush=True)
                    row = run_one(chatdev_root, t, model, api_name, cond, rep,
                                  args.block1_summary, args.block2_shapley, out_dir,
                                  args.faithful, args.python, args.run_timeout, args.task_mode)
                    append_csv(trials_path, row)
                    print(f"  -> {row['status']} elapsed={row['elapsed_seconds']}s dir={row['software_dir']}", flush=True)
                    if row.get("status") != "success":
                        consecutive_errors += 1
                        tail = (row.get("stderr_tail") or row.get("stdout_tail") or row.get("error") or "")[-1200:]
                        if tail:
                            print("  STDERR/STDOUT tail:\n" + tail, flush=True)
                        if args.stop_after_errors and consecutive_errors >= args.stop_after_errors:
                            print(f"Stopping after {consecutive_errors} consecutive errors (--stop_after_errors).", flush=True)
                            return
                    else:
                        consecutive_errors = 0


if __name__ == "__main__":
    main()
