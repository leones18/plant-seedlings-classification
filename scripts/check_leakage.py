"""Further leakage diagnostics for a split (no training).

    python scripts/check_leakage.py --split-dir splits/v2_grouped --out outputs/leakage \
        --edges configs/duplicate_pairs.csv [--model vit_small_patch14_dinov2.lvd142m] [--skip-embeddings]

1. file-name patterns and PNG/EXIF metadata (could they identify plant/box/time?)
2. image-size shortcut: class predictable from the original size alone? (fit on train, eval on val)
3. embedding neighbours (pretrained frozen backbone, needs Internet on Kaggle to download the
   weights): val images whose nearest train image is very similar -> candidates for repeated
   recordings of the same plant. Pairs already in the duplicate edge list are marked.

All outputs are diagnostics for visual inspection and the report's limitation
section - the split is not changed by this script.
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
from plant_seedlings.data.leakage import filename_patterns, png_metadata, size_shortcut  # noqa: E402
from plant_seedlings.data.splits import load_split  # noqa: E402
from plant_seedlings.data.transforms import build_eval_transform  # noqa: E402
from plant_seedlings.device import get_device  # noqa: E402

THRESHOLDS = (0.95, 0.90, 0.85, 0.80, 0.75)


def image_sizes(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    w, h = [], []
    for p in df["filepath"]:
        with Image.open(root / p) as im:  # header only, no decoding
            w.append(im.width)
            h.append(im.height)
    return df.assign(width=w, height=h)


def neighbor_sheet(pairs: pd.DataFrame, root: Path, path: Path, title: str) -> None:
    if pairs.empty:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(6, 3 * len(pairs)), squeeze=False)
    for i, r in enumerate(pairs.itertuples()):
        for j, (fp, lbl, side) in enumerate(((r.val_filepath, r.val_label, "val"),
                                             (r.train_filepath, r.train_label, "train"))):
            ax = axes[i, j]
            ax.imshow(load_rgb(root / fp))
            ax.set_title(f"{side}: {lbl}\n{Path(fp).name}  cos={r.cosine:.3f}", fontsize=7,
                         color="crimson" if r.val_label != r.train_label else "black")
            ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def run_embeddings(args, train_df, val_df, train_dir, out, known_pairs) -> dict:
    import timm

    from plant_seedlings.data.similarity import (
        component_stats,
        components_above,
        compute_embeddings,
        neighbor_table,
        threshold_table,
        topk_neighbors,
    )

    kwargs = {"img_size": args.image_size} if "vit" in args.model else {}
    try:
        model = timm.create_model(args.model, pretrained=not args.no_pretrained, num_classes=0, **kwargs)
    except Exception as e:  # noqa: BLE001 - surface any download problem with a clear hint
        raise SystemExit(f"[ERROR] could not create {args.model} with pretrained weights ({e}).\n"
                         "On Kaggle: Settings -> Internet ON, or use --skip-embeddings.")
    cfg = timm.data.resolve_data_config({}, model=model)
    tf = build_eval_transform(args.image_size, list(cfg["mean"]), list(cfg["std"]))
    device = get_device(args.device)
    all_df = pd.concat([train_df, val_df], ignore_index=True)
    emb = compute_embeddings(model, all_df, train_dir, tf, device, args.batch_size, args.workers)
    np.save(out / "embeddings.npy", emb)
    all_df[["filepath", "label", "split"]].to_csv(out / "embeddings_index.csv", index=False)

    is_val = (all_df["split"] == "val").to_numpy()
    tr_emb, va_emb = emb[~is_val], emb[is_val]
    tr_df, va_df = all_df[~is_val].reset_index(drop=True), all_df[is_val].reset_index(drop=True)

    sims, idx = topk_neighbors(va_emb, tr_emb, k=5)
    table = neighbor_table(va_df, tr_df, sims, idx)
    table["known_duplicate_pair"] = [tuple(sorted((a, b))) in known_pairs
                                     for a, b in zip(table["val_filepath"], table["train_filepath"])]
    table.to_csv(out / "val_train_neighbors.csv", index=False)
    nn1 = table[table["rank"] == 1].reset_index(drop=True)
    ref_sims, _ = topk_neighbors(tr_emb, tr_emb, k=1, exclude_self=True)
    thr = threshold_table(nn1, ref_sims[:, 0], THRESHOLDS)
    thr.to_csv(out / "similarity_thresholds.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(min(nn1["cosine"].min(), ref_sims.min()), 1, 50)
    ax.hist(ref_sims[:, 0], bins=bins, alpha=0.5, density=True, label="train -> nearest other train")
    ax.hist(nn1["cosine"], bins=bins, alpha=0.5, density=True, label="val -> nearest train")
    ax.set_xlabel(f"cosine similarity ({args.model})")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "similarity_hist.png", dpi=130)
    plt.close(fig)

    top = nn1[~nn1["known_duplicate_pair"]].sort_values("cosine", ascending=False).head(args.top)
    for k, start in enumerate(range(0, len(top), 8)):
        neighbor_sheet(top.iloc[start:start + 8], train_dir, out / f"top_val_train_neighbors_{k:02d}.png",
                       "Most similar val/train pairs NOT flagged as duplicates - same plant?")

    comps = {}
    for t in (0.95, 0.90, 0.85):
        comp = components_above(emb, all_df["filepath"], t)
        comps[str(t)] = component_stats(comp, all_df["split"].to_numpy(), all_df["label"].to_numpy())
    return {
        "model": args.model,
        "pretrained": not args.no_pretrained,
        "image_size": args.image_size,
        "val_nn1_cosine_quantiles": {q: float(nn1["cosine"].quantile(q)) for q in (0.5, 0.9, 0.99, 1.0)},
        "train_nn1_cosine_quantiles": {q: float(np.quantile(ref_sims[:, 0], q)) for q in (0.5, 0.9, 0.99, 1.0)},
        "val_nn1_same_label_fraction": float((nn1["val_label"] == nn1["train_label"]).mean()),
        "thresholds": thr.to_dict(orient="records"),
        "components_knn10": comps,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--split-dir", default="splits/v2_grouped")
    ap.add_argument("--edges", default=None, help="duplicate candidate pairs, marked in the neighbour table")
    ap.add_argument("--out", default="outputs/leakage")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--top", type=int, default=48)
    ap.add_argument("--skip-embeddings", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="tests only - random weights are meaningless")
    args = ap.parse_args()

    train_dir = resolve_train_dir(args.train_dir)
    train_df, val_df, manifest = load_split(args.split_dir, train_dir=train_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"split_fingerprint": manifest["fingerprint_sha256"]}

    all_paths = [train_dir / p for p in pd.concat([train_df, val_df])["filepath"]]
    test_dir = train_dir.parent / "test"
    report["filenames_train"] = filename_patterns(pd.concat([train_df, val_df])["filepath"])
    if test_dir.is_dir():
        report["filenames_test"] = filename_patterns([p.name for p in test_dir.iterdir()])
    report["png_metadata"] = png_metadata(all_paths)

    tr_s, va_s = image_sizes(train_df, train_dir), image_sizes(val_df, train_dir)
    report["size_shortcut"] = size_shortcut(tr_s, va_s)
    pd.DataFrame(report["size_shortcut"]["per_class_size"]).to_csv(out / "per_class_image_size.csv", index=False)

    known = set()
    if args.edges:
        e = pd.read_csv(args.edges, keep_default_na=False)
        known = {tuple(sorted((a, b))) for a, b in zip(e["filepath_a"], e["filepath_b"])}
    if not args.skip_embeddings:
        report["embeddings"] = run_embeddings(args, train_df, val_df, train_dir, out, known)
    else:
        report["embeddings"] = "skipped"

    (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    short = {k: v for k, v in report.items() if k not in ("png_metadata",)}
    short["size_shortcut"] = {k: v for k, v in report["size_shortcut"].items() if k != "per_class_size"}
    print(json.dumps(short, indent=2, ensure_ascii=False, default=str))
    print(f"[saved] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
