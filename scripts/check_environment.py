"""Verify the runtime environment and the dataset instead of assuming it.

Prints library versions, available devices/GPUs, the /kaggle/input layout,
the detected training folder, the class distribution, the test folder and
image format statistics on a sample. Writes everything to a JSON file.

    python scripts/check_environment.py --out outputs/environment_check.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

from PIL import Image

from plant_seedlings.data.discovery import (
    EXPECTED_CLASSES,
    KAGGLE_INPUT,
    class_distribution,
    index_image_folder,
    is_image_file,
    resolve_train_dir,
)
from plant_seedlings.utils.env import environment_info


def list_tree(root: Path, max_depth: int = 3, max_entries: int = 15) -> list[str]:
    lines = []

    def walk(p: Path, depth: int):
        if depth > max_depth:
            return
        try:
            children = sorted(p.iterdir())
        except (PermissionError, NotADirectoryError):
            return
        dirs = [c for c in children if c.is_dir()]
        files = [c for c in children if c.is_file()]
        for d in dirs[:max_entries]:
            lines.append("  " * depth + f"{d.name}/")
            walk(d, depth + 1)
        if len(dirs) > max_entries:
            lines.append("  " * depth + f"... ({len(dirs) - max_entries} more dirs)")
        for f in files[:3]:
            lines.append("  " * depth + f.name)
        if len(files) > 3:
            lines.append("  " * depth + f"... ({len(files)} files)")

    walk(root, 0)
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", default=None, help="explicit train folder (else auto-detect)")
    ap.add_argument("--sample", type=int, default=200, help="images to open for format statistics")
    ap.add_argument("--out", default="outputs/environment_check.json")
    args = ap.parse_args()

    report: dict = {"environment": environment_info()}
    print("== Environment ==")
    for k, v in report["environment"].items():
        print(f"  {k}: {v}")

    if KAGGLE_INPUT.exists():
        tree = list_tree(KAGGLE_INPUT)
        report["kaggle_input_tree"] = tree
        print(f"\n== {KAGGLE_INPUT} (depth 3) ==")
        print("\n".join(tree))

    try:
        train_dir = resolve_train_dir(args.train_dir)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        report["error"] = str(e)
        _write(report, args.out)
        return 1

    print(f"\n== Detected train folder ==\n  {train_dir}")
    report["train_dir"] = str(train_dir)
    df = index_image_folder(train_dir, warn_unexpected=False)
    dist = class_distribution(df)
    print(f"\n== Class distribution ({len(df)} images, {len(dist)} classes) ==")
    print(dist.to_string(index=False))
    found = set(dist["label"])
    report["n_train_images"] = int(len(df))
    report["class_distribution"] = dist.to_dict(orient="records")
    report["classes_match_expected"] = found == set(EXPECTED_CLASSES)
    report["missing_expected_classes"] = sorted(set(EXPECTED_CLASSES) - found)
    report["unexpected_classes"] = sorted(found - set(EXPECTED_CLASSES))
    print(f"  classes match expected Kaggle classes: {report['classes_match_expected']}")
    if not report["classes_match_expected"]:
        print(f"  missing: {report['missing_expected_classes']}  unexpected: {report['unexpected_classes']}")
    print(f"  min/max per class: {dist['count'].min()} / {dist['count'].max()}")

    test_dir = train_dir.parent / "test"
    if test_dir.is_dir():
        n_test = sum(1 for p in test_dir.iterdir() if is_image_file(p))
        report["test_dir"] = str(test_dir)
        report["n_test_images"] = n_test
        print(f"\n== Test folder ==\n  {test_dir}: {n_test} images")
    for extra in ("sample_submission.csv",):
        p = train_dir.parent / extra
        if p.exists():
            header = p.read_text().splitlines()[0]
            report[extra] = {"path": str(p), "header": header}
            print(f"  {extra}: header = {header}")

    sample = df.sample(n=min(args.sample, len(df)), random_state=0)
    modes, exts, widths, heights = Counter(), Counter(), [], []
    for rel in sample["filepath"]:
        with Image.open(train_dir / rel) as im:
            modes[im.mode] += 1
            widths.append(im.width)
            heights.append(im.height)
        exts[Path(rel).suffix.lower()] += 1
    report["image_sample"] = {
        "n": len(sample),
        "modes": dict(modes),
        "extensions": dict(exts),
        "width_min_max": [min(widths), max(widths)],
        "height_min_max": [min(heights), max(heights)],
    }
    print(f"\n== Image sample (n={len(sample)}) ==\n  {json.dumps(report['image_sample'])}")
    _write(report, args.out)
    return 0


def _write(report: dict, out: str) -> None:
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    sys.exit(main())
