"""Pin the pairs for the original-resolution review: 28 priority duplicate pairs, the 15 not yet
inspected DINOv2 pairs (v2b, cos >= 0.95) and the LSB scene pair that pair D61 holds together.

Writes configs/review_pairs.csv (read by scripts/render_review_originals.py on Kaggle and by
scripts/build_review_page.py locally). Run from the repository root with `python -I`.
"""
from pathlib import Path

import pandas as pd

R = Path("results/phase1_run2"); A = R / "analysis"
side = {}
for name, d in (("v1", R / "raw/splits/v1"), ("v2b", R / "candidates/v2b")):
    df = pd.concat([pd.read_csv(d / f"{s}.csv") for s in ("train", "val")])
    side[name] = dict(zip(df.filepath, df.split))
label = dict(zip(*[pd.read_csv(R / "raw/leakage/embeddings_index.csv")[c] for c in ("filepath", "label")]))

COLS = ["review_id", "kind", "filepath_a", "label_a", "split_v1_a", "split_v2b_a", "filepath_b", "label_b",
        "split_v1_b", "split_v2b_b", "candidate_pair_id", "hamming", "ncc", "mae", "size_a", "size_b", "cosine",
        "auto_verdict", "prior_category", "prior_finding", "suggested_verdict", "suggested_label_action", "reasoning"]
rows = []
t = pd.read_csv(A / "duplicate_review_table.csv", keep_default_na=False)
for r in t[t.priority <= 3].sort_values(["priority", "pair_id"]).itertuples():
    rows.append({"review_id": f"D{r.pair_id:02d}", "kind": "duplicate_candidate", "filepath_a": r.filepath_a,
                 "filepath_b": r.filepath_b, "candidate_pair_id": r.pair_id, "hamming": r.hamming, "ncc": r.ncc,
                 "mae": r.mae, "size_a": r.size_a, "size_b": r.size_b, "auto_verdict": r.auto_verdict,
                 "prior_category": r.visual_category, "prior_finding": r.visual_finding,
                 "suggested_verdict": r.suggested_verdict, "suggested_label_action": r.suggested_label_action,
                 "reasoning": r.reasoning})
hi = pd.read_csv(A / "v2b_val_train_pairs_cos095.csv")
top = pd.read_csv(A / "embedding_neighbors_top48.csv")
unseen = hi[~hi.val_filepath.isin(top.val_filepath)].sort_values(["cos", "val_filepath"], ascending=[False, True])
assert len(unseen) == 15
for k, r in enumerate(unseen.itertuples(), 1):
    rows.append({"review_id": f"E{k:02d}", "kind": "embedding_neighbor", "filepath_a": r.val_filepath,
                 "filepath_b": r.nn_train, "cosine": r.cos, "prior_category": "nicht gesichtet",
                 "prior_finding": "Val-Bild mit Train-Nachbar cos >= 0,95 in v2b; auf keinem Kaggle-Bogen enthalten."})
rows.append({"review_id": "X01", "kind": "scene_check", "filepath_a": "Loose Silky-bent/1c0f5cdf6.png",
             "filepath_b": "Loose Silky-bent/30512e18a.png", "cosine": 0.891,
             "prior_category": "wahrscheinliche Wiederholungsaufnahme",
             "prior_finding": "Gleicher Rahmen, horizontaler Barcode, diagonaler Halm. Nur über D60/D61 zum Bild 5684aa726 verbunden; "
                              "entscheidet mit, ob D61 als not_duplicate markiert werden darf."})
out = pd.DataFrame(rows, columns=COLS)
for s in ("a", "b"):
    out[f"label_{s}"] = out[f"filepath_{s}"].map(label)
    out[f"split_v1_{s}"] = out[f"filepath_{s}"].map(side["v1"])
    out[f"split_v2b_{s}"] = out[f"filepath_{s}"].map(side["v2b"])
out["candidate_pair_id"] = out["candidate_pair_id"].astype("Int64")
assert out.review_id.is_unique and not out[[c for c in COLS if c.startswith(("filepath", "label", "split"))]].isna().any().any()
out.to_csv("configs/review_pairs.csv", index=False)
print(out.kind.value_counts().to_dict(), "| unique images:", len(set(out.filepath_a) | set(out.filepath_b)))
