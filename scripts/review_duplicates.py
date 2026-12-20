"""Second-stage review of all duplicate candidates (incl. label conflicts).

    python scripts/review_duplicates.py --hashes outputs/duplicates/hashes.pkl --out outputs/duplicate_review

Inputs: hashes.pkl written by check_duplicates.py (base split).
Outputs:
    candidate_pairs.csv        every candidate pair with ncc/mae, auto_verdict and an
                               empty manual_verdict column for the human decision
    threshold_sensitivity.csv  train-val candidates for Hamming thresholds 0..12
    label_conflicts.png        all candidate pairs whose labels differ (review these first)
    cross_split_pairs.png      all candidate pairs between train and val
    all_pairs_XX.png           every candidate pair, 8 per page
    summary.json

Nothing is relabelled or removed. Images are shown at full resolution, the
right column shows |a - aligned(b)| at 128 px.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from plant_seedlings.data.dataset import load_rgb  # noqa: E402
from plant_seedlings.data.discovery import resolve_train_dir  # noqa: E402
from plant_seedlings.data.duplicate_review import (  # noqa: E402
    align_to,
    candidate_edges,
    edges_digest,
    review_edges,
    threshold_sensitivity,
)
from plant_seedlings.data.group_split import groups_from_edges  # noqa: E402


def pair_sheet(pairs: pd.DataFrame, root: Path, path: Path, title: str) -> None:
    if pairs.empty:
        return
    fig, axes = plt.subplots(len(pairs), 3, figsize=(9, 3.1 * len(pairs)), squeeze=False)
    for i, r in enumerate(pairs.itertuples()):
        a, b = load_rgb(root / r.filepath_a), load_rgb(root / r.filepath_b)
        b_al = align_to(a, b)
        size = (128, 128)
        diff = np.abs(np.asarray(a.resize(size), dtype=np.float32) - np.asarray(b_al.resize(size), dtype=np.float32))
        panels = [
            (a, f"A [{r.split_a}] {r.label_a}\n{Path(r.filepath_a).name} {r.size_a}"),
            (b, f"B [{r.split_b}] {r.label_b}\n{Path(r.filepath_b).name} {r.size_b}"),
            (Image.fromarray(diff.astype(np.uint8)),
             f"|A - aligned B|  {r.method} d={r.hamming}\nncc={r.ncc:.3f} mae={r.mae:.3f} -> {r.auto_verdict}"),
        ]
        for j, (img, label) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_title(label, fontsize=7, color="crimson" if r.label_conflict and j < 2 else "black")
            ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hashes", default="outputs/duplicates/hashes.pkl")
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--threshold", type=int, default=4)
    ap.add_argument("--out", default="outputs/duplicate_review")
    ap.add_argument("--per-page", type=int, default=8)
    args = ap.parse_args()

    train_dir = resolve_train_dir(args.train_dir)
    hashed = pd.read_pickle(args.hashes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    edges = candidate_edges(hashed, threshold=args.threshold)
    reviewed = review_edges(edges, train_dir)
    reviewed.to_csv(out / "candidate_pairs.csv", index=False)
    sens = threshold_sensitivity(hashed)
    sens.to_csv(out / "threshold_sensitivity.csv", index=False)

    group_of = groups_from_edges(hashed["filepath"], reviewed)
    sizes = pd.Series(group_of).value_counts()
    conflicts = reviewed[reviewed["label_conflict"]]
    cross = reviewed[reviewed["cross_split"]]
    pair_sheet(conflicts, train_dir, out / "label_conflicts.png", "Candidate pairs with DIFFERENT labels")
    pair_sheet(cross, train_dir, out / "cross_split_pairs.png", "Candidate pairs between train and val")
    for k, start in enumerate(range(0, len(reviewed), args.per_page)):
        pair_sheet(reviewed.iloc[start:start + args.per_page], train_dir, out / f"all_pairs_{k:02d}.png",
                   f"All candidate pairs ({start + 1}-{min(start + args.per_page, len(reviewed))} of {len(reviewed)})")

    summary = {
        "threshold_hamming": args.threshold,
        "n_candidate_pairs": int(len(reviewed)),
        "n_cross_split_pairs": int(len(cross)),
        "n_val_images_in_cross_pairs": int(len(set(cross.loc[cross["split_a"] == "val", "filepath_a"])
                                              | set(cross.loc[cross["split_b"] == "val", "filepath_b"]))),
        "n_label_conflict_pairs": int(len(conflicts)),
        "auto_verdicts": reviewed["auto_verdict"].value_counts().to_dict(),
        "auto_verdicts_label_conflicts": conflicts["auto_verdict"].value_counts().to_dict(),
        "n_groups_size_gt1": int((sizes > 1).sum()),
        "n_images_in_groups": int(sizes[sizes > 1].sum()),
        "largest_group": int(sizes.max()),
        "edges_digest_sha256": edges_digest(reviewed),
        "label_conflicts": conflicts[["filepath_a", "label_a", "split_a", "filepath_b", "label_b", "split_b",
                                      "method", "hamming", "ncc", "mae", "auto_verdict"]].to_dict(orient="records"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "label_conflicts"}, indent=2))
    print("\nLabel-conflict pairs (inspect label_conflicts.png, labels are NOT changed):")
    print(conflicts[["filepath_a", "label_a", "filepath_b", "label_b", "hamming", "ncc", "mae", "auto_verdict"]]
          .to_string(index=False) if len(conflicts) else "  none")
    print("\nThreshold sensitivity (train-val):")
    print(sens.to_string(index=False))
    print(f"\n[saved] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
