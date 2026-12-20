"""Compare split v2b (run 2) with candidate v2d (run 3, manual decisions applied).

    .venv/bin/python -I results/phase1_run3/analysis/tools/compare_v2b_v2d.py

Read-only with respect to all inputs. Writes to results/phase1_run3/analysis/:
  v2b_vs_v2d_moved.csv            every image whose side differs between v2b and v2d, with the cause
  class_distribution_v1_v2b_v2d.csv
  cross_split_by_category.csv     reviewed/unreviewed pairs that cross train/val in v2b and v2d
  decision_effects.csv            counterfactual: does reverting a single decision change v2d?
  v2d_val_train_cos095.csv        v2d val images with a train neighbour at cos >= 0.95 + review status
  comparison_summary.json
Embeddings are loaded with allow_pickle=False.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))

from plant_seedlings.data.duplicate_review import active_edges, edges_digest  # noqa: E402
from plant_seedlings.data.group_split import crossing_groups, groups_from_edges, repair_split  # noqa: E402
from plant_seedlings.data.similarity import strict_val_subset  # noqa: E402
from plant_seedlings.data.splits import load_split, split_fingerprint  # noqa: E402

RUN2, RUN3 = REPO / "results/phase1_run2", REPO / "results/phase1_run3"
OUT = RUN3 / "analysis"
THRESHOLD = 0.95
SEED = 42


def sides(train, val):
    return {**dict.fromkeys(train.filepath, "train"), **dict.fromkeys(val.filepath, "val")}


def build(v1_train, v1_val, edges, exclusions):
    files = pd.concat([v1_train.filepath, v1_val.filepath])
    group_of = groups_from_edges(files, active_edges(edges))
    tr, va, _ = repair_split(v1_train, v1_val, group_of, seed=SEED, swap_exclusions=exclusions)
    return tr, va, group_of


def main() -> int:
    v1_tr, v1_va, _ = load_split(RUN3 / "raw/splits/v1", verify_files=False)
    b_tr, b_va, b_man = load_split(RUN2 / "candidates/v2b", verify_files=False)
    d_tr, d_va, d_man = load_split(RUN3 / "candidates/v2d", verify_files=False)
    v1s, bs, ds = sides(v1_tr, v1_va), sides(b_tr, b_va), sides(d_tr, d_va)
    label = dict(zip(pd.concat([v1_tr, v1_va]).filepath, pd.concat([v1_tr, v1_va]).label))
    edges_b = pd.read_csv(RUN3 / "raw/duplicate_review/candidate_pairs.csv", keep_default_na=False)
    edges_d = pd.read_csv(RUN3 / "candidates/edges_v2d.csv", keep_default_na=False)
    excl = sorted(pd.read_csv(RUN3 / "raw/leakage/swap_exclusions_recomputed.csv").filepath)
    dec = pd.read_csv(OUT / "decisions_44.csv", keep_default_na=False)
    summary = {}

    # --- reproducibility -------------------------------------------------------------------
    tr1, va1, group_d = build(v1_tr, v1_va, edges_d, excl)
    tr2, va2, _ = build(v1_tr, v1_va, edges_d, excl)
    trb, vab, group_b = build(v1_tr, v1_va, edges_b, excl)
    summary["fingerprint_v2d"] = d_man["fingerprint_sha256"]
    summary["fingerprint_v2b"] = b_man["fingerprint_sha256"]
    summary["v2d_rebuilt_twice_identical"] = split_fingerprint(tr1, va1) == split_fingerprint(tr2, va2) == d_man["fingerprint_sha256"]
    summary["v2b_rebuilt_from_run3_inputs_identical"] = split_fingerprint(trb, vab) == b_man["fingerprint_sha256"]
    summary["edges_digest_v2d"] = edges_digest(edges_d)
    summary["n_edges_v2d_total"], summary["n_edges_v2d_used"] = len(edges_d), len(active_edges(edges_d))

    # --- data integrity --------------------------------------------------------------------
    all_d = pd.concat([d_tr, d_va])
    summary["n_images"] = {"v1": len(v1s), "v2b": len(bs), "v2d": len(ds)}
    summary["same_image_set_and_labels"] = (set(v1s) == set(bs) == set(ds)
                                            and all(label[f] == l for f, l in zip(all_d.filepath, all_d.label)))
    summary["no_test_images"] = all(f.split("/")[0] in set(label[x] for x in label) for f in ds) and \
        not any(f.startswith("test") for f in ds)
    summary["sizes"] = {"v2b": [len(b_tr), len(b_va)], "v2d": [len(d_tr), len(d_va)]}

    # --- class distribution ----------------------------------------------------------------
    rows = []
    for c in sorted(set(label.values())):
        r = {"label": c, "total": sum(1 for f in label if label[f] == c)}
        for name, s in (("v1", v1s), ("v2b", bs), ("v2d", ds)):
            r[f"val_{name}"] = sum(1 for f in s if label[f] == c and s[f] == "val")
        r["val_fraction_v2d"] = round(r["val_v2d"] / r["total"], 4)
        rows.append(r)
    dist = pd.DataFrame(rows)
    dist.to_csv(OUT / "class_distribution_v1_v2b_v2d.csv", index=False)
    summary["class_val_counts_equal_v1_v2b_v2d"] = bool((dist.val_v1 == dist.val_v2b).all() and (dist.val_v1 == dist.val_v2d).all())

    # --- groups ----------------------------------------------------------------------------
    members = pd.Series(group_d).groupby(pd.Series(group_d)).apply(lambda s: sorted(s.index))
    multi = members[members.map(len) > 1]
    summary["v2d_groups"] = int(len(multi))
    summary["v2d_images_in_groups"] = int(multi.map(len).sum())
    summary["v2d_largest_group"] = int(multi.map(len).max())
    summary["v2d_multi_class_groups"] = [g for g in multi.index if len({label[f] for f in multi[g]}) > 1]
    summary["v2d_crossing_groups"] = len(crossing_groups(d_tr, d_va, group_d))
    # pairs judged "not the same" that still end up in one group through other edges (transitivity)
    nd = dec[dec.category == "bloße visuelle Ähnlichkeit"]
    summary["similar_pairs_grouped_transitively"] = [r.review_id for r in nd.itertuples()
                                                     if group_d[r.filepath_a] == group_d[r.filepath_b]]

    # --- cross-split pairs by category -----------------------------------------------------
    pairs = [{"source": r.review_id, "category": r.category, "a": r.filepath_a, "b": r.filepath_b} for r in dec.itertuples()]
    reviewed = {frozenset((r.filepath_a, r.filepath_b)) for r in dec.itertuples()}
    for r in edges_b.itertuples():
        if frozenset((r.filepath_a, r.filepath_b)) not in reviewed:
            pairs.append({"source": "Kandidat P4/5", "category": "ungeprüft (P4/5, gruppiert)",
                          "a": r.filepath_a, "b": r.filepath_b})
    cp = pd.DataFrame(pairs)
    cp["crosses_v2b"] = [bs[a] != bs[b] for a, b in zip(cp.a, cp.b)]
    cp["crosses_v2d"] = [ds[a] != ds[b] for a, b in zip(cp.a, cp.b)]
    tab = cp.groupby("category").agg(pairs=("a", "size"), crossing_v2b=("crosses_v2b", "sum"),
                                     crossing_v2d=("crosses_v2d", "sum")).reset_index()
    tab.to_csv(OUT / "cross_split_by_category.csv", index=False)
    summary["cross_split_by_category"] = tab.to_dict(orient="records")
    summary["crossing_pairs_v2b"] = cp[cp.crosses_v2b & ~cp.category.eq("bloße visuelle Ähnlichkeit")][
        ["source", "category", "a", "b"]].to_dict(orient="records")

    # --- moved images v2b -> v2d with cause ------------------------------------------------
    moved = sorted(f for f in ds if ds[f] != bs[f])
    gb, gd = group_b, group_d
    rows = []
    for f in moved:
        size_d = int((pd.Series(gd) == gd[f]).sum())
        size_b = int((pd.Series(gb) == gb[f]).sum())
        if size_d > 1 and ds[f] != v1s[f]:
            cause = "Gruppe in v2d auf Mehrheitsseite verschoben (neue/geänderte Gruppe)"
        elif size_b > 1 and bs[f] != v1s[f] and ds[f] == v1s[f]:
            cause = "in v2b nur wegen einer jetzt entfernten Kante verschoben -> zurück auf v1-Seite"
        else:
            cause = "Ausgleichstausch (gleiche Klasse, Klassenzahlen konstant)"
        rows.append({"filepath": f, "label": label[f], "v1": v1s[f], "v2b": bs[f], "v2d": ds[f],
                     "group_size_v2b": size_b, "group_size_v2d": size_d, "cause": cause})
    mv = pd.DataFrame(rows)
    mv.to_csv(OUT / "v2b_vs_v2d_moved.csv", index=False)
    summary["moved_v2b_to_v2d"] = int(len(mv))
    summary["moved_by_cause"] = mv.cause.value_counts().to_dict() if len(mv) else {}
    summary["moved_by_class"] = mv.label.value_counts().to_dict() if len(mv) else {}

    # --- counterfactual effect of each decision -------------------------------------------
    eff = []
    ref = split_fingerprint(d_tr, d_va)
    for r in dec.itertuples():
        key = frozenset((r.filepath_a, r.filepath_b))
        hit = [frozenset(p) == key for p in zip(edges_d.filepath_a, edges_d.filepath_b)]
        alt = edges_d.copy()
        if r.kind == "duplicate_candidate":
            if r.manual_decision != "not_duplicate":
                eff.append({"review_id": r.review_id, "category": r.category, "edge_change_vs_v2b": "keine (Kante bleibt)",
                            "images_changed_if_reverted": 0})
                continue
            alt.loc[hit, "manual_verdict"] = ""            # revert: edge active again (as in v2b)
            change = "Kante entfernt"
        else:
            if not r.grouping_edge or str(r.grouping_edge) == "False":
                eff.append({"review_id": r.review_id, "category": r.category, "edge_change_vs_v2b": "keine (keine Kante)",
                            "images_changed_if_reverted": 0})
                continue
            alt = alt[[not h for h in hit]]                # revert: no edge (as in v2b)
            change = "Kante hinzugefügt"
        tr, va, _ = build(v1_tr, v1_va, alt, excl)
        s = sides(tr, va)
        diff = [f for f in s if s[f] != ds[f]]
        own = {r.label_a, r.label_b}
        eff.append({"review_id": r.review_id, "category": r.category, "edge_change_vs_v2b": change,
                    "images_changed_if_reverted": len(diff),
                    "changed_in_own_classes": sum(label[f] in own for f in diff),
                    "changed_in_other_classes_rng_cascade": sum(label[f] not in own for f in diff)})
    ef = pd.DataFrame(eff)
    ef = ef.fillna(0)
    summary["decisions_changing_split"] = ef[ef.images_changed_if_reverted > 0].review_id.tolist()
    summary["decisions_changing_own_classes"] = ef[ef.changed_in_own_classes > 0].review_id.tolist()
    ef.to_csv(OUT / "decision_effects.csv", index=False)
    summary["decisions_changing_edges_only"] = ef[(ef.images_changed_if_reverted == 0)
                                                  & ef.edge_change_vs_v2b.str.startswith("Kante")].review_id.tolist()

    # --- embedding leakage ----------------------------------------------------------------
    idx = pd.read_csv(RUN3 / "raw/leakage/embeddings_index.csv")
    emb = np.load(RUN3 / "raw/leakage/embeddings.npy", allow_pickle=False).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
    sb = strict_val_subset(emb, idx.filepath, b_tr, b_va, THRESHOLD)
    sd = strict_val_subset(emb, idx.filepath, d_tr, d_va, THRESHOLD)
    summary["val_with_train_nn_ge_095"] = {"v2b": int((~sb.strict).sum()), "v2d": int((~sd.strict).sum())}
    summary["strict_val_size"] = {"v2b": int(sb.strict.sum()), "v2d": int(sd.strict.sum())}
    prior = pd.read_csv(RUN2 / "analysis/v2b_val_train_pairs_cos095.csv", keep_default_na=False)
    prior_cat = {frozenset((r.val_filepath, r.nn_train)): r.top48_category for r in prior.itertuples()}
    man_cat = {frozenset((r.filepath_a, r.filepath_b)): f"{r.review_id}: {r.category}" for r in dec.itertuples()}
    hi = sd[~sd.strict].copy()
    hi["status"] = [man_cat.get(frozenset((a, b))) or
                    (f"nur 290-px-Vorprüfung: {prior_cat[frozenset((a, b))]}" if frozenset((a, b)) in prior_cat
                     else "ungeprüft (neues Nachbarpaar)")
                    for a, b in zip(hi.filepath, hi.nn_train_filepath)]
    hi["same_label"] = [label[a] == label[b] for a, b in zip(hi.filepath, hi.nn_train_filepath)]
    hi.sort_values("nn_train_cos", ascending=False).to_csv(OUT / "v2d_val_train_cos095.csv", index=False)
    summary["v2d_cos095_status"] = hi.status.str.replace(r"^E\d+: |^X\d+: |^D\d+: ", "manuell: ", regex=True) \
        .value_counts().to_dict()
    summary["v2b_cos095_still_present_in_v2d"] = int(len(set(sb[~sb.strict].filepath) & set(hi.filepath)))

    (OUT / "comparison_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "crossing_pairs_v2b"}, indent=2, ensure_ascii=False,
                     default=str))
    print("\ncrossing in v2b (excluding mere similarity):")
    for p in summary["crossing_pairs_v2b"]:
        print(" ", p)
    print("\n", tab.to_string(index=False))
    print("\n", ef[ef.edge_change_vs_v2b.str.startswith("Kante")].to_string(index=False))
    print("\n", mv.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
