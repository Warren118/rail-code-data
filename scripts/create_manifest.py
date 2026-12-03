"""Create a deterministic file manifest for the upload archive."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "MANIFEST.csv"
EXCLUDED_PARTS = {"__pycache__", ".git", ".pytest_cache", "reproduced"}
EXCLUDED_NAMES = {"MANIFEST.csv"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def category(relative: Path) -> str:
    head = relative.parts[0] if relative.parts else "root"
    return {
        "configs": "configuration",
        "data": "data",
        "environment": "environment",
        "expected_results": "expected result",
        "prompts": "prompt catalog",
        "scripts": "reproduction script",
        "src": "source code",
        "tests": "test",
    }.get(head, "documentation")


def license_for(relative: Path) -> str:
    if relative.parts and relative.parts[0] in {"data", "expected_results"}:
        return "CC BY 4.0, subject to THIRD_PARTY.md"
    if relative.suffix.lower() in {".py", ".json", ".toml", ".yaml", ".yml"}:
        return "MIT, subject to THIRD_PARTY.md"
    return "See LICENSE_CODE, LICENSE_DATA, and THIRD_PARTY.md"


rows = []
for path in sorted(ROOT.rglob("*")):
    if not path.is_file():
        continue
    relative = path.relative_to(ROOT)
    if relative.name in EXCLUDED_NAMES or any(part in EXCLUDED_PARTS for part in relative.parts):
        continue
    rows.append(
        {
            "path": relative.as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "category": category(relative),
            "license": license_for(relative),
        }
    )

with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle, fieldnames=["path", "bytes", "sha256", "category", "license"]
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} entries to {OUTPUT}")
