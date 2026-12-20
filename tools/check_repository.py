"""Repository quality gate (no private data, no GPU, no network).

Checks, from the repository root:
  1. relative links and paths in README.md and the folder READMEs point to existing files;
  2. every notebook is valid nbformat-4 JSON without outputs, and the code archives embedded in it (base64 ZIP blobs) are scanned too;
  3. no file is larger than 5 MB and no checkpoint, archive, pickle or array file is tracked;
  4. no credential patterns, e-mail addresses or absolute local paths in any text file.

Usage: python tools/check_repository.py   (exit code 1 if a check fails)
"""
from __future__ import annotations

import base64
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 5 * 1024 * 1024
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".ckpt", ".npy", ".npz", ".pkl", ".pickle", ".zip", ".tar", ".gz", ".h5", ".onnx", ".safetensors"}
LINK_DOCS = ["README.md", "DATA_LICENSE.md", "docs/README.md", "scripts/README.md", "tests/README.md", "notebooks/README.md",
             "results/README.md", "paper_assets/README.md"]
SECRET = re.compile(
    r"KGAT_[0-9a-f]{20,}|ghp_[A-Za-z0-9]{30,}|gho_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[bpas]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{32,}|AIza[0-9A-Za-z_-]{35}|"
    r"\"key\"\s*:\s*\"[A-Za-z0-9]{24,}\"|(?i:authorization:\s*bearer\s+[A-Za-z0-9._-]{20,})")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
LOCAL_PATH = re.compile(r"/Users/[A-Za-z0-9._-]+|/home/[a-z][A-Za-z0-9._-]+/|C:\\Users\\|/private/tmp/")
EMAIL_ALLOWED = ("noreply@", "git@github.com")  # no personal addresses; anything else must be reviewed
BASE64_BLOB = re.compile(r"[A-Za-z0-9+/=]{2000,}")


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / p for p in out.decode().split("\0") if p]


def is_text(path: Path) -> bool:
    return path.suffix.lower() not in {".png", ".pdf", ".svg", ".jpg", ".jpeg", ".gif", ".ico", ".docx"}


def check_links(errors: list[str]) -> int:
    n = 0
    pattern = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
    for doc in LINK_DOCS:
        f = ROOT / doc
        if not f.is_file():
            continue
        text = re.sub(r"```.*?```", "", f.read_text(encoding="utf-8"), flags=re.S)
        for target in pattern.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = target.split("#")[0]
            if "*" in path or not path:
                continue
            n += 1
            if not (f.parent / path).exists():
                errors.append(f"{doc}: broken link {target}")
    return n


def scan_text(label: str, text: str, errors: list[str]) -> None:
    for rx, what in ((SECRET, "credential pattern"), (LOCAL_PATH, "absolute local path")):
        m = rx.search(text)
        if m:
            errors.append(f"{label}: {what} ({m.group(0)[:12]}...)")
    for m in EMAIL.finditer(text):
        if not any(a in m.group(0) for a in EMAIL_ALLOWED):
            errors.append(f"{label}: e-mail address")
            break


def check_notebook(path: Path, errors: list[str]) -> None:
    rel = path.relative_to(ROOT).as_posix()
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        errors.append(f"{rel}: invalid JSON ({e})")
        return
    if nb.get("nbformat") != 4:
        errors.append(f"{rel}: nbformat is not 4")
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") == "code" and (cell.get("outputs") or cell.get("execution_count")):
            errors.append(f"{rel}: cell {i} carries outputs or an execution count")
        src = "".join(cell.get("source", []))
        for blob in BASE64_BLOB.findall(src):
            try:
                archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(blob)))
            except Exception:  # not a zip archive (e.g. a plain data blob): nothing to unpack
                continue
            for name in archive.namelist():
                if name.endswith(".py"):
                    scan_text(f"{rel} (embedded {name})", archive.read(name).decode("utf-8", "replace"), errors)


def main() -> int:
    errors: list[str] = []
    files = tracked_files()
    n_links = check_links(errors)
    n_nb = 0
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        if f.stat().st_size > MAX_BYTES:
            errors.append(f"{rel}: larger than 5 MB")
        if f.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"{rel}: forbidden file type")
        if f.suffix == ".ipynb":
            n_nb += 1
            check_notebook(f, errors)
        if is_text(f) and f.name != "check_repository.py":
            scan_text(rel, f.read_text(encoding="utf-8", errors="replace"), errors)
    total = sum(f.stat().st_size for f in files)
    print(f"{len(files)} tracked files, {total / 1e6:.1f} MB, {n_links} relative links, {n_nb} notebooks")
    for e in errors:
        print("FAIL", e)
    print("repository checks:", "FAILED" if errors else "all passed")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
