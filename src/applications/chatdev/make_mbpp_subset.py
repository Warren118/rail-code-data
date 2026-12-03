# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_PILOT15_IDS = [69, 101, 125, 131, 160, 167, 229, 245, 247, 283, 304, 407, 408, 427, 438]
DEFAULT_PILOT8_IDS = [101, 125, 131, 160, 167, 229, 407, 427]
# Static harder subsets selected before running the hard-task experiment.
# Excludes task 160/229 from the first pilot because they showed runtime instability.
DEFAULT_HARD8_IDS = [239, 245, 247, 286, 291, 304, 306, 408]
DEFAULT_HARD12_IDS = [239, 245, 247, 255, 283, 286, 291, 304, 306, 407, 408, 438]


def load_mbpp(path: Path):
    if path.suffix == ".jsonl":
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbpp", required=True, help="Path to sanitized-mbpp.json or mbpp.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="pilot15", choices=["pilot15", "pilot8", "hard8", "hard12"])
    ap.add_argument("--ids", default="", help="Comma-separated task ids; overrides preset.")
    args = ap.parse_args()
    rows = load_mbpp(Path(args.mbpp))
    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
    elif args.preset == "pilot15":
        ids = DEFAULT_PILOT15_IDS
    elif args.preset == "pilot8":
        ids = DEFAULT_PILOT8_IDS
    elif args.preset == "hard8":
        ids = DEFAULT_HARD8_IDS
    elif args.preset == "hard12":
        ids = DEFAULT_HARD12_IDS
    else:
        raise ValueError(args.preset)
    by_id = {int(r["task_id"]): r for r in rows}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"Missing task ids in dataset: {missing}")
    out_rows = []
    for i in ids:
        r = dict(by_id[i])
        r["benchmark"] = "mbpp_sanitized"
        r["selection_preset"] = args.preset
        out_rows.append(r)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(out_rows)} tasks to {out}")


if __name__ == "__main__":
    main()
