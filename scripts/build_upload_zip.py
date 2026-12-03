"""Build the anonymous Code and Data Supplement ZIP from MANIFEST.csv."""

from __future__ import annotations

import csv
import hashlib
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.csv"
UPLOAD = ROOT.parent / "upload" / "RAIL_Code_Data_Supplement.zip"
ARCHIVE_ROOT = "RAIL_Code_Data_Supplement"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


with MANIFEST.open("r", encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))

for row in rows:
    path = ROOT / row["path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != int(row["bytes"]):
        raise RuntimeError(f"Size changed after manifest generation: {row['path']}")
    if sha256(path) != row["sha256"]:
        raise RuntimeError(f"Hash changed after manifest generation: {row['path']}")

UPLOAD.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(UPLOAD, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for row in rows:
        relative = Path(row["path"])
        archive.write(ROOT / relative, f"{ARCHIVE_ROOT}/{relative.as_posix()}")
    archive.write(MANIFEST, f"{ARCHIVE_ROOT}/MANIFEST.csv")

print(f"Wrote {UPLOAD} ({UPLOAD.stat().st_size} bytes)")
