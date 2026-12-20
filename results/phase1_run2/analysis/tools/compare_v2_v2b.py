"""v2 vs v2b: moved images, remaining similar cross-split pairs, evaluation impact (offline, embeddings only)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

R = Path("results/phase1_run2"); A = R / "analysis"
emb = np.load(R / "raw/leakage/embeddings.npy", allow_pickle=False).astype(np.float32)
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
idx = pd.read_csv(R / "raw/leakage/embeddings_index.csv")
pos = {f: i for i, f in enumerate(idx.filepath)}
lab = dict(zip(idx.filepath, idx.label))


def load(d):
    df = pd.concat([pd.read_csv(d / f"{s}.csv") for s in ("train", "val")])
    return dict(zip(df.filepath, df.split))


v1, v2, v2b = load(R / "raw/splits/v1"), load(R / "raw/splits/v2_grouped"), load(R / "candidates/v2b")


def nn_other_side(fp, side):
    other = [f for f, s in side.items() if s != side[fp]]
    sims = emb[[pos[f] for f in other]] @ emb[pos[fp]]
    j = int(sims.argmax())
    return float(sims[j]), other[j]


top = pd.read_csv(A / "embedding_neighbors_top48.csv")
cat_of = dict(zip(top.val_filepath, top.category))
rows = []
for fp in sorted(f for f in v2 if v2[f] != v2b[f]):
    c2, n2 = nn_other_side(fp, v2)
    c2b, n2b = nn_other_side(fp, v2b)
    rows.append({"filepath": fp, "label": lab[fp], "v1": v1[fp], "v2": v2[fp], "v2b": v2b[fp],
                 "role": "nur in v2 getauscht" if v1[fp] != v2[fp] else "nur in v2b getauscht",
                 "v2_max_cos_other_side": round(c2, 4), "v2_nn": n2,
                 "v2b_max_cos_other_side": round(c2b, 4), "v2b_nn": n2b,
                 "top48_category": cat_of.get(fp, "")})
moved = pd.DataFrame(rows).sort_values(["role", "v2_max_cos_other_side"], ascending=[True, False])
moved.to_csv(A / "v2_vs_v2b_moved.csv", index=False)


def val_nn(side):
    tr = [f for f, s in side.items() if s == "train"]; va = sorted(f for f, s in side.items() if s == "val")
    S = emb[[pos[f] for f in va]] @ emb[[pos[f] for f in tr]].T
    j = S.argmax(1)
    return pd.DataFrame({"val_filepath": va, "label": [lab[f] for f in va], "nn_train": [tr[k] for k in j],
                         "cos": S[np.arange(len(va)), j].round(4)})


summary = {}
for name, side in (("v1", v1), ("v2", v2), ("v2b", v2b)):
    t = val_nn(side)
    summary[name] = {f">={th}": int((t.cos >= th).sum()) for th in (0.90, 0.95, 0.97, 0.98)}
    if name == "v2b":
        hi = t[t.cos >= 0.95].copy()
        hi["same_label"] = [lab[a] == lab[b] for a, b in zip(hi.val_filepath, hi.nn_train)]
        hi["top48_category"] = hi.val_filepath.map(cat_of).fillna("nicht gesichtet (Rang > 48 oder nicht 1-NN)")
        hi = hi.sort_values("cos", ascending=False)
        hi.to_csv(A / "v2b_val_train_pairs_cos095.csv", index=False)
        summary["v2b_cos095_by_category"] = hi.top48_category.value_counts().to_dict()
        summary["v2b_cos095_by_class"] = hi.label.value_counts().to_dict()
        summary["v2b_val_per_class"] = t.label.value_counts().to_dict()
summary["moved_between_v2_and_v2b"] = int(len(moved))
print(json.dumps(summary, indent=1))
print(moved.to_string(index=False))
(A / "v2_vs_v2b_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
