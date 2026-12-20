"""Sensitivity variant only (NOT a proposal): add the v2b val/train pairs that were pre-assessed on
290 px crops as "likely repeat recording" or "unclear" - never confirmed in the original-resolution
review - as grouping edges (manual_verdict `unsure`).

    .venv/bin/python results/phase1_run3/analysis/tools/build_sensitivity_edges.py \
        --edges results/phase1_run3/candidates/edges_v2d.csv --out results/phase1_run3/candidates/edges_v2e_sensitivity.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[4]
CATS = {"2_likely_repeat_recording", "4_unclear"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edges", required=True)
    ap.add_argument("--prior", default=str(REPO / "results/phase1_run2/analysis/v2b_val_train_pairs_cos095.csv"))
    ap.add_argument("--base-split", default=str(REPO / "results/phase1_run3/raw/splits/v1"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    edges = pd.read_csv(args.edges, keep_default_na=False)
    prior = pd.read_csv(args.prior, keep_default_na=False)
    v1 = pd.concat([pd.read_csv(Path(args.base_split) / f"{s}.csv").assign(split=s) for s in ("train", "val")])
    side, label = dict(zip(v1.filepath, v1.split)), dict(zip(v1.filepath, v1.label))
    rows = [{"filepath_a": r.val_filepath, "label_a": label[r.val_filepath], "split_a": side[r.val_filepath],
             "filepath_b": r.nn_train, "label_b": label[r.nn_train], "split_b": side[r.nn_train],
             "method": "sensitivity_290px_prior", "cross_split": side[r.val_filepath] != side[r.nn_train],
             "label_conflict": label[r.val_filepath] != label[r.nn_train], "manual_verdict": "unsure",
             "notes": f"Sensitivität: 290-px-Vorprüfung {r.top48_category}, cos {r.cos}"}
            for r in prior[prior.top48_category.isin(CATS)].itertuples()]
    out = pd.concat([edges, pd.DataFrame(rows).reindex(columns=edges.columns, fill_value="")], ignore_index=True)
    out.to_csv(args.out, index=False)
    print(f"[saved] {args.out}: {len(edges)} + {len(rows)} sensitivity edges "
          f"({sum(r['label_conflict'] for r in rows)} with different labels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
