"""Save the remote output-file list of every backed-up Phase-3 notebook version (read-only query on Kaggle).

    .venv/bin/python scripts/fetch_phase3_remote_lists.py

Writes results/kaggle_backup/<tag>/remote_file_list.json (all result pages) for the completeness check of
scripts/build_phase3_backup_manifest.py. Existing lists are not overwritten. The Kaggle CLI uses its own configured
token; this script does not read it.
"""
from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results" / "kaggle_backup"
CLI = Path(sys.executable).parent / "kaggle"


def pages(ref: str) -> tuple[list[dict], int]:
    files, token, n = [], None, 0
    while True:
        cmd = [str(CLI), "kernels", "files", ref, "-v", "--page-size", "200"] + (["--page-token", token] if token else [])
        text = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300).stdout
        n += 1
        lines = text.splitlines()
        token = None
        for line in lines:
            m = re.match(r"\s*Next Page Token\s*=\s*(\S+)", line, re.I)
            if m:
                token = m[1]
        start = next((i for i, line in enumerate(lines) if line.startswith("name,")), None)
        if start is not None:
            files += list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
        if not token:
            return files, n


def main() -> int:
    for base in sorted(ROOT.glob("phase3_*")):
        target = base / "remote_file_list.json"
        if target.exists():
            print(f"[skip] {target.relative_to(REPO)} exists")
            continue
        m = re.search(r"(notebook[0-9a-f]+)_v(\d+)", base.name)
        files, n = pages(f"leonhirschpeck/{m[1]}/{m[2]}")
        target.write_text(json.dumps([{"name": f["name"], "creationDate": f.get("creationDate")} for f in files], indent=1))
        print(f"{base.name}: {len(files)} remote files in {n} page(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
