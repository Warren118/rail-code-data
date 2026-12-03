# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple


def load_tasks(path: Path) -> Dict[str, dict]:
    tasks = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                tasks[str(r["task_id"])] = r
    return tasks


def read_trials(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("")
        return
    fields = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def candidate_code_from_dir(software_dir: Path) -> Tuple[str, List[str]]:
    py_files = []
    for p in software_dir.rglob("*.py"):
        # Skip caches and generated test files.
        if "__pycache__" in p.parts:
            continue
        py_files.append(p)
    if not py_files:
        return "", []
    preferred = []
    for name in ["main.py", "solution.py"]:
        preferred.extend([p for p in py_files if p.name.lower() == name])
    if preferred:
        files = preferred[:1]
    else:
        files = py_files[:1] if len(py_files) == 1 else py_files
    parts = []
    names = []
    for p in files:
        try:
            parts.append(f"\n# ===== file: {p.name} =====\n" + p.read_text(encoding="utf-8", errors="ignore"))
            names.append(str(p.relative_to(software_dir)))
        except Exception:
            pass
    return "\n".join(parts), names


def run_base_tests(code: str, task: dict, timeout: int = 8) -> dict:
    if not code.strip():
        return {"base_pass": 0, "base_passed": 0, "base_total": len(task.get("test_list", [])), "base_error": "no_code"}
    test_imports = task.get("test_imports", []) or []
    test_list = task.get("test_list", []) or []
    script = []
    script.append(code)
    script.append("\n# ===== public tests =====")
    for imp in test_imports:
        script.append(str(imp))
    for t in test_list:
        script.append(str(t))
    script.append("\nprint('RAIL_TESTS_PASSED')")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "eval_candidate.py"
        p.write_text("\n".join(script), encoding="utf-8")
        try:
            cp = subprocess.run([sys.executable, str(p)], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            return {"base_pass": 0, "base_passed": 0, "base_total": len(test_list), "base_error": "timeout"}
        ok = (cp.returncode == 0 and "RAIL_TESTS_PASSED" in cp.stdout)
        return {
            "base_pass": int(ok),
            "base_passed": len(test_list) if ok else 0,
            "base_total": len(test_list),
            "base_error": "" if ok else (cp.stderr[-1000:] or cp.stdout[-1000:]),
        }


def try_evalplus(task_id: str, code: str, timeout: int = 15) -> dict:
    """Optional MBPP+ evaluation.

    EvalPlus APIs have changed across versions. For robustness, this function is
    conservative: if a compatible API is not available, it returns NA rather than
    failing the whole experiment. The base tests are always the primary pilot eval.
    """
    if not code.strip():
        return {"plus_available": 0, "plus_pass": "", "plus_error": "no_code"}
    try:
        # Recent EvalPlus versions expose MBPP+ problems through evalplus.data.
        from evalplus.data import get_mbpp_plus  # type: ignore
        from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS  # noqa: F401
        from evalplus.eval import untrusted_check  # type: ignore
    except Exception as e:
        return {"plus_available": 0, "plus_pass": "", "plus_error": f"evalplus_api_unavailable: {e}"}
    try:
        dataset = get_mbpp_plus()
        # IDs may be int or strings depending on version.
        prob = dataset.get(int(task_id), dataset.get(str(task_id))) if hasattr(dataset, "get") else None
        if not prob:
            return {"plus_available": 0, "plus_pass": "", "plus_error": "task_not_in_evalplus"}
        # API variants are too unstable to rely on blindly. Keep this placeholder explicit.
        return {"plus_available": 0, "plus_pass": "", "plus_error": "evalplus_loaded_but_runner_not_enabled_in_this_safe_wrapper"}
    except Exception as e:
        return {"plus_available": 0, "plus_pass": "", "plus_error": f"evalplus_error: {e}"}


def parse_log_metrics(log_path: str) -> dict:
    p = Path(log_path) if log_path else None
    if not p or not p.exists():
        return {"prompt_tokens": "", "completion_tokens": "", "total_tokens": "", "num_utterances": ""}
    text = p.read_text(encoding="utf-8", errors="ignore")
    def sum_after(prefix):
        vals = []
        for line in text.splitlines():
            if line.startswith(prefix):
                try:
                    vals.append(int(line.split(":")[-1].strip()))
                except Exception:
                    pass
        return sum(vals) if vals else ""
    return {
        "prompt_tokens": sum_after("prompt_tokens:"),
        "completion_tokens": sum_after("completion_tokens:"),
        "total_tokens": sum_after("total_tokens:"),
        "num_utterances": text.count("<->") + text.count("**[Start Chat]**"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--run_evalplus", action="store_true")
    args = ap.parse_args()
    trials = read_trials(Path(args.trials))
    tasks = load_tasks(Path(args.tasks))
    rows = []
    for tr in trials:
        task_id = str(tr.get("task_id"))
        task = tasks.get(task_id, {})
        sd = Path(tr.get("software_dir", ""))
        code, code_files = candidate_code_from_dir(sd) if sd.exists() else ("", [])
        base = run_base_tests(code, task)
        plus = try_evalplus(task_id, code) if args.run_evalplus else {"plus_available": 0, "plus_pass": "", "plus_error": "not_requested"}
        logm = parse_log_metrics(tr.get("log_path", ""))
        rows.append({
            **tr,
            "code_files": json.dumps(code_files, ensure_ascii=False),
            "num_code_files_eval": len(code_files),
            **base,
            **plus,
            **logm,
        })
    out_dir = Path(args.out_dir)
    write_csv(out_dir / "block3D_chatdev_eval_rows.csv", rows)

    # Aggregate by condition/model.
    agg = {}
    for r in rows:
        key = (r.get("model"), r.get("condition_label") or r.get("condition"))
        a = agg.setdefault(key, {"n": 0, "success": 0, "base_pass": 0, "elapsed_seconds": 0.0,
                                 "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        a["n"] += 1
        a["success"] += int(r.get("status") == "success")
        a["base_pass"] += int(r.get("base_pass") or 0)
        try: a["elapsed_seconds"] += float(r.get("elapsed_seconds") or 0)
        except Exception: pass
        for k in ["prompt_tokens", "completion_tokens", "total_tokens"]:
            try: a[k] += int(r.get(k) or 0)
            except Exception: pass
    agg_rows = []
    for (model, cond), a in sorted(agg.items()):
        n = a["n"] or 1
        agg_rows.append({
            "model": model, "condition": cond, "n": a["n"],
            "run_success_rate": a["success"] / n,
            "base_pass_rate": a["base_pass"] / n,
            "mean_elapsed_seconds": a["elapsed_seconds"] / n,
            "mean_prompt_tokens": a["prompt_tokens"] / n if a["prompt_tokens"] else "",
            "mean_completion_tokens": a["completion_tokens"] / n if a["completion_tokens"] else "",
            "mean_total_tokens": a["total_tokens"] / n if a["total_tokens"] else "",
        })
    write_csv(out_dir / "block3D_chatdev_metrics_by_condition.csv", agg_rows)

    # Pairwise comparisons C4-C0/C1 if present.
    by_key = {(r.get("model"), r.get("task_id"), r.get("condition")): r for r in rows}
    comps = []
    conditions = sorted(set(r.get("condition") for r in rows))
    for model in sorted(set(r.get("model") for r in rows)):
        task_ids = sorted(set(r.get("task_id") for r in rows if r.get("model") == model), key=lambda x: int(x) if str(x).isdigit() else str(x))
        for base_cond in ["C0", "C1", "C2", "C3"]:
            gains = []
            for tid in task_ids:
                a = by_key.get((model, tid, base_cond))
                b = by_key.get((model, tid, "C4"))
                if a and b:
                    gains.append(int(b.get("base_pass") or 0) - int(a.get("base_pass") or 0))
            if gains:
                comps.append({
                    "model": model,
                    "comparison": f"C4_vs_{base_cond}",
                    "n_pairs": len(gains),
                    "mean_base_pass_gain": sum(gains) / len(gains),
                    "num_positive": sum(1 for g in gains if g > 0),
                    "num_negative": sum(1 for g in gains if g < 0),
                    "num_tie": sum(1 for g in gains if g == 0),
                })
        for base_cond in ["C6", "C7", "C8"]:
            gains = []
            for tid in task_ids:
                a = by_key.get((model, tid, base_cond))
                b = by_key.get((model, tid, "C4E"))
                if a and b:
                    gains.append(int(b.get("base_pass") or 0) - int(a.get("base_pass") or 0))
            if gains:
                comps.append({
                    "model": model,
                    "comparison": f"C4E_vs_{base_cond}",
                    "n_pairs": len(gains),
                    "mean_base_pass_gain": sum(gains) / len(gains),
                    "num_positive": sum(1 for g in gains if g > 0),
                    "num_negative": sum(1 for g in gains if g < 0),
                    "num_tie": sum(1 for g in gains if g == 0),
                })
    write_csv(out_dir / "block3D_chatdev_ablation_comparisons.csv", comps)
    print(f"Wrote analysis to {out_dir}")


if __name__ == "__main__":
    main()
