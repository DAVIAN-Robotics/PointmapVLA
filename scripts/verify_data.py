#!/usr/bin/env python
"""Check a downloaded dataset directory against its MANIFEST.json.

Every PointmapVLA dataset repository ships a MANIFEST.json listing each file's
size and, for all but the small metadata files, its SHA-256 as recorded by Hugging
Face at upload time. By default only sizes are compared, which catches truncated or
missing files in seconds; --sha256 also hashes every file that has a SHA-256 in the
list, which takes about as long as reading the dataset once.

The dataset card (README.md) is not checked: it can be edited after the data were uploaded.

Usage:
    python scripts/verify_data.py playground/Datasets/robocasa-MG_300-pointmap
    python scripts/verify_data.py playground/Datasets/libero_r6 --sha256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def check(root: Path, sha256: bool = False) -> tuple[list[str], str]:
    """Compare ``root`` with its MANIFEST.json. Returns (problems, summary of what was checked)."""
    entries = [e for e in json.loads((root / "MANIFEST.json").read_text())["files"]
               if e["path"] not in ("README.md", ".gitattributes")]
    problems, hashed = [], 0
    for entry in entries:
        path = root / entry["path"]
        if not path.exists():
            problems.append(f"MISSING  {entry['path']}")
        elif path.stat().st_size != entry["size"]:
            problems.append(f"SIZE     {entry['path']}: {path.stat().st_size} != {entry['size']}")
        elif sha256 and entry.get("sha256"):
            hashed += 1
            if sha256_of(path) != entry["sha256"]:
                problems.append(f"SHA256   {entry['path']}")
    return problems, f"size of {len(entries)} files" + (f", sha256 of {hashed}" if sha256 else "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="dataset directory containing MANIFEST.json")
    parser.add_argument("--sha256", action="store_true", help="also verify content hashes")
    args = parser.parse_args()

    if not (args.root / "MANIFEST.json").exists():
        print(f"no MANIFEST.json in {args.root}", file=sys.stderr)
        return 2
    problems, summary = check(args.root, args.sha256)
    print("\n".join(problems + [f"FAIL: {len(problems)} files differ" if problems else f"OK: verified the {summary}"]))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
