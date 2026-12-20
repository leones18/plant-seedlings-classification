"""Append the grouping edges from the manually reviewed E/X pairs to the reviewed candidate pairs.

    .venv/bin/python results/phase1_run3/analysis/tools/build_manual_edges.py \
        --reviewed-pairs results/phase1_run3/candidates/reviewed_candidate_pairs.csv \
        --out results/phase1_run3/candidates/edges_v2d.csv

`reviewed_candidate_pairs.csv` comes from scripts/apply_review.py (68 dHash/md5 candidates with the
28 manual verdicts). From decisions_44.csv every E/X pair with a grouping category is appended as
one row (method `manual_embedding_review`): bestätigtes Duplikat -> duplicate,
wahrscheinliche Wiederholungsaufnahme -> same_scene, unklar -> unsure. Pairs judged
"bloße visuelle Ähnlichkeit" add no edge. Labels are never changed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[4]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviewed-pairs", required=True)
    ap.add_argument("--decisions", default=str(REPO / "results/phase1_run3/analysis/decisions_44.csv"))
    ap.add_argument("--base-split", default=str(REPO / "results/phase1_run3/raw/splits/v1"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    edges = pd.read_csv(args.reviewed_pairs, keep_default_na=False)
    dec = pd.read_csv(args.decisions, keep_default_na=False)
    v1 = pd.concat([pd.read_csv(Path(args.base_split) / f"{s}.csv").assign(split=s) for s in ("train", "val")])
    side = dict(zip(v1.filepath, v1.split))
    new = dec[(dec.kind != "duplicate_candidate") & dec.grouping_edge.astype(str).eq("True")]
    known = {frozenset(p) for p in zip(edges.filepath_a, edges.filepath_b)}
    rows = []
    for r in new.itertuples():
        if frozenset((r.filepath_a, r.filepath_b)) in known:
            continue
        rows.append({"filepath_a": r.filepath_a, "label_a": r.label_a, "split_a": side[r.filepath_a],
                     "filepath_b": r.filepath_b, "label_b": r.label_b, "split_b": side[r.filepath_b],
                     "method": "manual_embedding_review", "hamming": "", "ncc": "", "mae": "", "size_a": "",
                     "size_b": "", "cross_split": side[r.filepath_a] != side[r.filepath_b],
                     "label_conflict": r.label_a != r.label_b, "auto_verdict": "",
                     "manual_verdict": r.manual_decision,
                     "notes": f"{r.review_id}: {r.category} (Originalreview Lauf 3, cos {r.cosine_run2})"})
    out = pd.concat([edges, pd.DataFrame(rows, columns=edges.columns)], ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"[saved] {args.out}: {len(edges)} candidate pairs + {len(rows)} edges from the E/X review")
    print(out.manual_verdict.replace("", "(leer = Gruppierung, ungeprüft)").value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
