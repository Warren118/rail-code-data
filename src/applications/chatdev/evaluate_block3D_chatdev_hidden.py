# -*- coding: utf-8 -*-
"""Hidden/robustness evaluator for RAIL Block3D ChatDev MBPP runs.

This script does NOT rerun ChatDev. It reads existing trial rows, finds each
run's generated Python file in the WareHouse software_dir, and evaluates it on
additional tests that were not shown to ChatDev in the customer prompt.

Hidden sources:
  auto      : use EvalPlus MBPP+ plus_input if available; otherwise use
              reference-driven fuzz tests generated from public asserts.
  evalplus  : require EvalPlus MBPP+ data. If unavailable, rows are marked NA.
  fuzz      : use reference-driven fuzz tests only.

The fuzz fallback is not a replacement for official MBPP+, but it is useful for
checking whether public-test saturation hides brittle or hard-coded solutions.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def read_csv(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        if not fields:
            f.write("")
            return
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_tasks(path: Path) -> Dict[str, dict]:
    tasks: Dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                tasks[str(r["task_id"])] = r
    return tasks


def candidate_code_from_dir(software_dir: Path) -> Tuple[str, List[str]]:
    py_files: List[Path] = []
    if not software_dir.exists():
        return "", []
    for p in software_dir.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        # Exclude obvious generated docs/setup artifacts if present.
        if p.name.lower() in {"setup.py", "test.py", "tests.py"}:
            continue
        py_files.append(p)
    if not py_files:
        return "", []
    preferred: List[Path] = []
    for name in ["main.py", "solution.py"]:
        preferred.extend([p for p in py_files if p.name.lower() == name])
    files = preferred[:1] if preferred else (py_files[:1] if len(py_files) == 1 else py_files)
    parts: List[str] = []
    names: List[str] = []
    for p in files:
        try:
            parts.append(f"\n# ===== file: {p.name} =====\n" + p.read_text(encoding="utf-8", errors="ignore"))
            try:
                names.append(str(p.relative_to(software_dir)))
            except Exception:
                names.append(str(p))
        except Exception:
            pass
    return "\n".join(parts), names


def _call_func_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def parse_public_assert_calls(task: dict) -> Tuple[str, List[dict]]:
    """Parse public assert calls into [{args, kwargs, source}]."""
    calls: List[dict] = []
    entry = ""
    for src in task.get("test_list", []) or []:
        try:
            tree = ast.parse(str(src))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                test = node.test
                if isinstance(test, ast.Compare) and isinstance(test.left, ast.Call):
                    call = test.left
                elif isinstance(test, ast.Call):
                    call = test
                else:
                    continue
                fname = _call_func_name(call.func)
                if not fname:
                    continue
                if not entry:
                    entry = fname
                try:
                    args = [ast.literal_eval(a) for a in call.args]
                    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg}
                except Exception:
                    continue
                calls.append({"args": args, "kwargs": kwargs, "source": str(src)})
    if not entry:
        # Fallback: first function defined in reference code.
        try:
            ref_tree = ast.parse(task.get("code", "") or "")
            for node in ref_tree.body:
                if isinstance(node, ast.FunctionDef):
                    entry = node.name
                    break
        except Exception:
            pass
    return entry, calls


def freeze(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=repr)
    except Exception:
        return repr(obj)


def vary_value(x: Any) -> List[Any]:
    vals: List[Any] = []
    if isinstance(x, bool):
        vals.extend([not x])
    elif isinstance(x, int) and not isinstance(x, bool):
        vals.extend([x - 1, x + 1, x * 2, max(0, x // 2), 0, 1, 2, 3])
        vals = [v for v in vals if isinstance(v, int) and -100000 <= v <= 100000]
    elif isinstance(x, float):
        vals.extend([x - 1.0, x + 1.0, x * 2.0, 0.0, 1.0])
    elif isinstance(x, str):
        vals.extend(["", x[::-1], x + x[:1], x + "a", x.upper(), x.lower()])
    elif isinstance(x, list):
        vals.extend([[], x[::-1], x[:1], x[:-1] if x else [], x + x[:1], x + ([x[-1]] if x else [0])])
        # If it is a numeric list, perturb individual values.
        if x and all(isinstance(v, int) and not isinstance(v, bool) for v in x):
            vals.extend([x + [0], x + [max(x) + 1], [v + 1 for v in x], [v - 1 for v in x]])
    elif isinstance(x, tuple):
        lx = list(x)
        vals.extend([tuple(v) for v in vary_value(lx) if isinstance(v, list)])
    elif isinstance(x, set):
        vals.extend([set(), set(list(x)[:1]), set(list(x)) | {0}])
    # Deduplicate while preserving order.
    out: List[Any] = []
    seen = set()
    for v in vals:
        k = freeze(v)
        if k not in seen and k != freeze(x):
            seen.add(k)
            out.append(v)
    return out[:12]


def generate_fuzz_inputs(task: dict, max_tests: int = 40, seed: int = 13) -> Tuple[str, List[dict], str]:
    entry, public_calls = parse_public_assert_calls(task)
    if not entry or not public_calls:
        return entry, [], "no_parseable_public_calls"
    rng = random.Random(seed + int(task.get("task_id", 0) or 0))
    public_keys = {freeze({"args": c["args"], "kwargs": c.get("kwargs", {})}) for c in public_calls}
    candidates: List[dict] = []

    for c in public_calls:
        args = list(c["args"])
        kwargs = dict(c.get("kwargs", {}))
        # Single-argument perturbations.
        for i, arg in enumerate(args):
            for v in vary_value(arg):
                na = list(args)
                na[i] = v
                candidates.append({"args": na, "kwargs": kwargs, "origin": "arg_perturb"})
        # Keyword perturbations.
        for k, arg in list(kwargs.items()):
            for v in vary_value(arg):
                nk = dict(kwargs)
                nk[k] = v
                candidates.append({"args": args, "kwargs": nk, "origin": "kw_perturb"})
        # Pairwise simple perturbations for all-int signatures.
        if args and all(isinstance(a, int) and not isinstance(a, bool) for a in args):
            small_pool = [0, 1, 2, 3, 4, 5, 8, 10]
            for _ in range(16):
                na = [rng.choice(small_pool + [max(0, int(a)-1), int(a)+1]) for a in args]
                candidates.append({"args": na, "kwargs": kwargs, "origin": "int_combo"})
        # Preserve shapes for list + scalar signatures.
        if args and any(isinstance(a, list) for a in args):
            for _ in range(8):
                na = []
                for a in args:
                    if isinstance(a, list) and a and all(isinstance(v, int) for v in a):
                        n = rng.randint(0, max(1, min(8, len(a) + 3)))
                        na.append([rng.randint(-5, 10) for _ in range(n)])
                    elif isinstance(a, int):
                        na.append(rng.randint(0, max(10, abs(a) + 5)))
                    else:
                        na.append(a)
                candidates.append({"args": na, "kwargs": kwargs, "origin": "list_shape"})

    # Deduplicate and remove exact public calls.
    uniq: List[dict] = []
    seen = set()
    for t in candidates:
        key = freeze({"args": t["args"], "kwargs": t.get("kwargs", {})})
        if key in seen or key in public_keys:
            continue
        seen.add(key)
        uniq.append(t)
    rng.shuffle(uniq)
    return entry, uniq[:max_tests], "reference_fuzz_from_public_asserts"


def load_evalplus_hidden(task_id: str) -> Tuple[str, str, List[dict], str, str]:
    """Return entry, reference_code, hidden_inputs, source, error."""
    try:
        from evalplus.data import get_mbpp_plus  # type: ignore
    except Exception as e:
        return "", "", [], "evalplus_mbpp_plus", f"evalplus_unavailable: {e}"
    try:
        ds = get_mbpp_plus()
    except Exception as e:
        return "", "", [], "evalplus_mbpp_plus", f"get_mbpp_plus_failed: {e}"
    keys = [task_id, int(task_id) if str(task_id).isdigit() else task_id,
            f"Mbpp/{task_id}", f"MBPP/{task_id}", f"mbpp/{task_id}"]
    prob = None
    for k in keys:
        try:
            if isinstance(ds, dict) and k in ds:
                prob = ds[k]
                break
        except Exception:
            pass
    if prob is None:
        return "", "", [], "evalplus_mbpp_plus", "task_not_found_in_evalplus"
    entry = prob.get("entry_point") or ""
    ref_code = prob.get("canonical_solution") or ""
    if entry and f"def {entry}" not in ref_code and prob.get("prompt"):
        ref_code = str(prob.get("prompt")) + "\n" + ref_code
    plus_inputs = prob.get("plus_input") or prob.get("plus_inputs") or []
    hidden: List[dict] = []
    for item in plus_inputs:
        if isinstance(item, dict):
            if "args" in item or "kwargs" in item:
                args = item.get("args", [])
                kwargs = item.get("kwargs", {}) or {}
            else:
                # Some datasets store kwargs directly.
                args = []
                kwargs = dict(item)
        elif isinstance(item, (list, tuple)):
            args = list(item)
            kwargs = {}
        else:
            args = [item]
            kwargs = {}
        hidden.append({"args": args, "kwargs": kwargs, "origin": "evalplus_plus_input"})
    if not entry:
        return "", ref_code, hidden, "evalplus_mbpp_plus", "missing_entry_point"
    if not ref_code:
        return entry, ref_code, hidden, "evalplus_mbpp_plus", "missing_reference_code"
    if not hidden:
        return entry, ref_code, hidden, "evalplus_mbpp_plus", "missing_plus_input"
    return entry, ref_code, hidden, "evalplus_mbpp_plus", ""


def run_hidden_tests(candidate_code: str, reference_code: str, entry: str, hidden_inputs: List[dict],
                     test_imports: List[str], timeout: int = 25) -> dict:
    if not candidate_code.strip():
        return {"hidden_pass": 0, "hidden_passed": 0, "hidden_total": len(hidden_inputs), "hidden_error": "no_code"}
    if not reference_code.strip():
        return {"hidden_pass": "", "hidden_passed": "", "hidden_total": len(hidden_inputs), "hidden_error": "no_reference_code"}
    if not entry:
        return {"hidden_pass": "", "hidden_passed": "", "hidden_total": len(hidden_inputs), "hidden_error": "no_entry_point"}
    if not hidden_inputs:
        return {"hidden_pass": "", "hidden_passed": "", "hidden_total": 0, "hidden_error": "no_hidden_inputs"}
    imports_code = "\n".join(str(x) for x in (test_imports or []))
    runner = r'''
import copy, json, math, sys, traceback
IMPORTS_CODE = __IMPORTS_CODE__
CANDIDATE_CODE = __CANDIDATE_CODE__
REFERENCE_CODE = __REFERENCE_CODE__
ENTRY = __ENTRY__
TESTS = __TESTS__

def eq(a, b, atol=1e-6):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=atol)
        except Exception:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(eq(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(eq(a[k], b[k], atol) for k in a)
    if isinstance(a, set) and isinstance(b, set):
        return a == b
    return a == b

try:
    glob = {}
    if IMPORTS_CODE.strip():
        exec(IMPORTS_CODE, glob)
    cns = dict(glob)
    rns = dict(glob)
    exec(CANDIDATE_CODE, cns)
    exec(REFERENCE_CODE, rns)
    if ENTRY not in cns:
        print(json.dumps({"ok": False, "passed": 0, "total": len(TESTS), "error": "candidate_missing_entry"}))
        sys.exit(0)
    if ENTRY not in rns:
        print(json.dumps({"ok": False, "passed": 0, "total": len(TESTS), "error": "reference_missing_entry"}))
        sys.exit(0)
    cf = cns[ENTRY]
    rf = rns[ENTRY]
    passed = 0
    failures = []
    valid = 0
    for idx, t in enumerate(TESTS):
        args = t.get("args", [])
        kwargs = t.get("kwargs", {}) or {}
        try:
            exp = rf(*copy.deepcopy(args), **copy.deepcopy(kwargs))
        except Exception:
            # Out-of-domain for reference; skip this fuzz item.
            continue
        valid += 1
        try:
            got = cf(*copy.deepcopy(args), **copy.deepcopy(kwargs))
            if eq(got, exp):
                passed += 1
            else:
                failures.append({"idx": idx, "args": args, "kwargs": kwargs, "expected": repr(exp)[:200], "got": repr(got)[:200]})
        except Exception as e:
            failures.append({"idx": idx, "args": args, "kwargs": kwargs, "expected": repr(exp)[:200], "error": repr(e)[:200]})
    ok = (valid > 0 and passed == valid)
    print(json.dumps({"ok": ok, "passed": passed, "total": valid, "failures": failures[:5]}))
except Exception as e:
    print(json.dumps({"ok": False, "passed": 0, "total": len(TESTS), "error": traceback.format_exc()[-2000:]}))
'''
    runner = runner.replace("__IMPORTS_CODE__", repr(imports_code))
    runner = runner.replace("__CANDIDATE_CODE__", repr(candidate_code))
    runner = runner.replace("__REFERENCE_CODE__", repr(reference_code))
    runner = runner.replace("__ENTRY__", repr(entry))
    runner = runner.replace("__TESTS__", repr(hidden_inputs))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hidden_runner.py"
        p.write_text(runner, encoding="utf-8")
        try:
            cp = subprocess.run([sys.executable, str(p)], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"hidden_pass": 0, "hidden_passed": 0, "hidden_total": len(hidden_inputs), "hidden_error": "timeout"}
        out = (cp.stdout or "").strip().splitlines()[-1:] or [""]
        try:
            res = json.loads(out[0])
        except Exception:
            return {"hidden_pass": 0, "hidden_passed": 0, "hidden_total": len(hidden_inputs),
                    "hidden_error": (cp.stderr[-1000:] or cp.stdout[-1000:] or "invalid_runner_output")}
        total = int(res.get("total") or 0)
        passed = int(res.get("passed") or 0)
        ok = bool(res.get("ok"))
        err = "" if ok else json.dumps({k: res.get(k) for k in ["error", "failures"] if res.get(k)}, ensure_ascii=False)[:1500]
        if total == 0:
            ok = False
            err = err or "all_hidden_inputs_skipped_by_reference"
        return {"hidden_pass": int(ok), "hidden_passed": passed, "hidden_total": total, "hidden_error": err}


def build_hidden_for_task(task: dict, hidden_source: str, max_fuzz_tests: int) -> Tuple[str, str, List[dict], str, str]:
    tid = str(task.get("task_id"))
    # Try official EvalPlus first when requested or auto.
    if hidden_source in {"auto", "evalplus"}:
        entry, ref_code, inputs, src, err = load_evalplus_hidden(tid)
        if not err:
            return entry, ref_code, inputs, src, ""
        if hidden_source == "evalplus":
            return entry, ref_code, inputs, src, err
    # Fallback: reference-driven fuzz using the reference solution in sanitized MBPP.
    if hidden_source in {"auto", "fuzz"}:
        entry, inputs, src = generate_fuzz_inputs(task, max_tests=max_fuzz_tests)
        ref_code = task.get("code", "") or ""
        err = "" if inputs else src
        return entry, ref_code, inputs, src, err
    return "", "", [], hidden_source, "unknown_hidden_source"


def aggregate(rows: List[dict], metric_prefix: str = "hidden") -> Tuple[List[dict], List[dict]]:
    agg: Dict[Tuple[str, str], dict] = {}
    for r in rows:
        cond = r.get("condition_label") or r.get("condition")
        key = (r.get("model", ""), cond)
        a = agg.setdefault(key, {"n": 0, "success": 0, "hidden_available": 0, "hidden_pass": 0,
                                 "hidden_passed": 0, "hidden_total": 0, "elapsed_seconds": 0.0,
                                 "total_tokens": 0})
        a["n"] += 1
        a["success"] += int(r.get("status") == "success")
        try:
            hp = r.get("hidden_pass")
            ht = int(r.get("hidden_total") or 0)
            if hp != "" and ht > 0:
                a["hidden_available"] += 1
                a["hidden_pass"] += int(hp)
                a["hidden_passed"] += int(r.get("hidden_passed") or 0)
                a["hidden_total"] += ht
        except Exception:
            pass
        try:
            a["elapsed_seconds"] += float(r.get("elapsed_seconds") or 0)
        except Exception:
            pass
        try:
            a["total_tokens"] += int(float(r.get("total_tokens") or 0))
        except Exception:
            pass
    agg_rows: List[dict] = []
    for (model, cond), a in sorted(agg.items()):
        n = a["n"] or 1
        avail = a["hidden_available"] or 0
        agg_rows.append({
            "model": model,
            "condition": cond,
            "n": a["n"],
            "run_success_rate": a["success"] / n,
            "hidden_available_n": avail,
            "hidden_pass_rate": (a["hidden_pass"] / avail) if avail else "",
            "hidden_case_accuracy": (a["hidden_passed"] / a["hidden_total"]) if a["hidden_total"] else "",
            "hidden_passed": a["hidden_passed"],
            "hidden_total": a["hidden_total"],
            "mean_elapsed_seconds": a["elapsed_seconds"] / n,
            "mean_total_tokens": a["total_tokens"] / n if a["total_tokens"] else "",
        })

    by_key = {(r.get("model"), str(r.get("task_id")), r.get("condition")): r for r in rows}
    comps: List[dict] = []
    models = sorted(set(r.get("model") for r in rows))
    for model in models:
        task_ids = sorted(set(str(r.get("task_id")) for r in rows if r.get("model") == model),
                          key=lambda x: int(x) if str(x).isdigit() else str(x))
        for base_cond in ["C0", "C1", "C2", "C3"]:
            pass_gains: List[int] = []
            case_acc_gains: List[float] = []
            for tid in task_ids:
                a = by_key.get((model, tid, base_cond))
                b = by_key.get((model, tid, "C4"))
                if not a or not b:
                    continue
                if a.get("hidden_pass") == "" or b.get("hidden_pass") == "":
                    continue
                try:
                    pass_gains.append(int(b.get("hidden_pass") or 0) - int(a.get("hidden_pass") or 0))
                    at = int(a.get("hidden_total") or 0); bt = int(b.get("hidden_total") or 0)
                    if at > 0 and bt > 0:
                        aa = int(a.get("hidden_passed") or 0) / at
                        ba = int(b.get("hidden_passed") or 0) / bt
                        case_acc_gains.append(ba - aa)
                except Exception:
                    pass
            if pass_gains:
                comps.append({
                    "model": model,
                    "comparison": f"C4_vs_{base_cond}",
                    "n_pairs": len(pass_gains),
                    "mean_hidden_pass_gain": sum(pass_gains) / len(pass_gains),
                    "mean_hidden_case_accuracy_gain": sum(case_acc_gains) / len(case_acc_gains) if case_acc_gains else "",
                    "num_positive": sum(1 for g in pass_gains if g > 0),
                    "num_negative": sum(1 for g in pass_gains if g < 0),
                    "num_tie": sum(1 for g in pass_gains if g == 0),
                })
        for base_cond in ["C6", "C7", "C8"]:
            pass_gains: List[int] = []
            case_acc_gains: List[float] = []
            for tid in task_ids:
                a = by_key.get((model, tid, base_cond))
                b = by_key.get((model, tid, "C4E"))
                if not a or not b:
                    continue
                if a.get("hidden_pass") == "" or b.get("hidden_pass") == "":
                    continue
                try:
                    pass_gains.append(int(b.get("hidden_pass") or 0) - int(a.get("hidden_pass") or 0))
                    at = int(a.get("hidden_total") or 0); bt = int(b.get("hidden_total") or 0)
                    if at > 0 and bt > 0:
                        aa = int(a.get("hidden_passed") or 0) / at
                        ba = int(b.get("hidden_passed") or 0) / bt
                        case_acc_gains.append(ba - aa)
                except Exception:
                    pass
            if pass_gains:
                comps.append({
                    "model": model,
                    "comparison": f"C4E_vs_{base_cond}",
                    "n_pairs": len(pass_gains),
                    "mean_hidden_pass_gain": sum(pass_gains) / len(pass_gains),
                    "mean_hidden_case_accuracy_gain": sum(case_acc_gains) / len(case_acc_gains) if case_acc_gains else "",
                    "num_positive": sum(1 for g in pass_gains if g > 0),
                    "num_negative": sum(1 for g in pass_gains if g < 0),
                    "num_tie": sum(1 for g in pass_gains if g == 0),
                })
    return agg_rows, comps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", required=True, help="block3D_chatdev_trials.csv from an existing ChatDev run")
    ap.add_argument("--tasks", required=True, help="chatdev_tasks_used.jsonl from the same run")
    ap.add_argument("--out_dir", required=True, help="directory for hidden-analysis CSVs")
    ap.add_argument("--hidden_source", choices=["auto", "evalplus", "fuzz"], default="auto")
    ap.add_argument("--max_fuzz_tests", type=int, default=40)
    ap.add_argument("--timeout", type=int, default=25, help="seconds per candidate hidden evaluation subprocess")
    args = ap.parse_args()

    trials = read_csv(Path(args.trials))
    tasks = load_tasks(Path(args.tasks))
    hidden_cache: Dict[str, Tuple[str, str, List[dict], str, str]] = {}
    rows: List[dict] = []
    for tr in trials:
        tid = str(tr.get("task_id"))
        task = tasks.get(tid, {})
        if tid not in hidden_cache:
            hidden_cache[tid] = build_hidden_for_task(task, args.hidden_source, args.max_fuzz_tests)
        entry, ref_code, hidden_inputs, source, prep_error = hidden_cache[tid]
        sd = Path(tr.get("software_dir", ""))
        code, code_files = candidate_code_from_dir(sd)
        if prep_error:
            hidden = {"hidden_pass": "", "hidden_passed": "", "hidden_total": len(hidden_inputs), "hidden_error": prep_error}
        else:
            hidden = run_hidden_tests(code, ref_code, entry, hidden_inputs, task.get("test_imports", []) or [], timeout=args.timeout)
        rows.append({
            **tr,
            "code_files": json.dumps(code_files, ensure_ascii=False),
            "num_code_files_eval": len(code_files),
            "hidden_source": source,
            "hidden_entry_point": entry,
            "hidden_num_inputs_prepared": len(hidden_inputs),
            **hidden,
        })
        print(f"task={tid} cond={tr.get('condition')} source={source} hidden={hidden.get('hidden_pass')} {hidden.get('hidden_passed')}/{hidden.get('hidden_total')}")

    out = Path(args.out_dir)
    write_csv(out / "block3D_chatdev_hidden_eval_rows.csv", rows)
    agg_rows, comps = aggregate(rows)
    write_csv(out / "block3D_chatdev_hidden_metrics_by_condition.csv", agg_rows)
    write_csv(out / "block3D_chatdev_hidden_ablation_comparisons.csv", comps)
    print(f"Wrote hidden analysis to {out}")


if __name__ == "__main__":
    main()
