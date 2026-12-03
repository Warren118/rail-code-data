"""Fast schema, privacy, and frozen-value checks for the submission archive."""

from __future__ import annotations

import csv
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def fields(path: Path) -> set[str]:
    if path.suffix == ".gz":
        handle = gzip.open(path, mode="rt", encoding="utf-8", newline="")
    else:
        handle = path.open(mode="r", encoding="utf-8-sig", newline="")
    with handle:
        return set(csv.DictReader(handle).fieldnames or [])


def main() -> None:
    forbidden_controlled = {"raw_response", "parsed_json", "timestamp"}
    for name in ("block1_trials_sanitized.csv.gz", "block2_trials_sanitized.csv.gz"):
        assert fields(ROOT / "data/controlled" / name).isdisjoint(forbidden_controlled)
    forbidden_human = {"answered_at", "duration_ms", "reason", "agent_name"}
    assert fields(ROOT / "data/human_validation/ratings_anonymized.csv").isdisjoint(forbidden_human)
    assert fields(ROOT / "data/human_validation/item_key_anonymized.csv").isdisjoint(forbidden_human)

    forbidden_application = {
        "agent_name",
        "brief_reason",
        "raw_judge_response",
        "role_guidance_applied",
        "final_reason",
        "revision_reason",
        "market_analyst",
        "news_analyst",
        "fundamental_analyst",
        "risk_manager",
        "trader_raw",
    }
    for name in (
        "mirofish_pairwise_judge_rows.csv",
        "mirofish_aligned_pairwise_judge_rows.csv",
        "trading_negative_case_metrics.csv",
        "chatdev_hidden_eval_rows.csv",
    ):
        assert fields(ROOT / "data/applications" / name).isdisjoint(forbidden_application)

    chatdev_data = ROOT / "src/applications/chatdev/data"
    assert not list(chatdev_data.glob("*.jsonl")), "Benchmark task content must not be bundled."
    subsets = json.loads((chatdev_data / "task_subsets.json").read_text(encoding="utf-8"))
    assert subsets["hard8"] == [239, 245, 247, 286, 291, 304, 306, 408]

    private_patterns = (
        re.compile(r"[A-Za-z]:[\\\\/]"),
        re.compile(r"(?:answered_at|duration_ms|brief_reason|raw_judge_response)"),
    )
    for path in (ROOT / "data").rglob("*"):
        if not path.is_file() or path.suffix == ".gz":
            continue
        text = path.read_text(encoding="utf-8-sig", errors="ignore")
        for pattern in private_patterns:
            assert not pattern.search(text), f"Private marker {pattern.pattern!r} remains in {path}"

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify_reported_values.py")],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    print(result.stdout.strip())

    application_result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify_application_results.py")],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    if application_result.returncode:
        raise RuntimeError(application_result.stdout + application_result.stderr)
    print(application_result.stdout.strip())
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
