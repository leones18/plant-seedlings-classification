"""Validate the two manual-review exports of run 3 and build one overview of all 44 decisions.

    .venv/bin/python results/phase1_run3/analysis/tools/validate_manual_review.py

Reads (never writes) the exported CSVs, configs/review_pairs.csv, the run-2 review table and the
run-3 originals manifest. Writes manual_review_validation.json/.md and decisions_44.csv to
results/phase1_run3/analysis/. Exit code 1 if any check fails.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[4]
RUN3 = REPO / "results/phase1_run3"
MANUAL = RUN3 / "raw/manual_review"
OUT = RUN3 / "analysis"
sys.path.insert(0, str(REPO / "src"))

from plant_seedlings.data.duplicate_review import MANUAL_VERDICTS  # noqa: E402
from plant_seedlings.data.review_export import sha256_file  # noqa: E402

CATEGORIES = ("bestätigtes Duplikat", "wahrscheinliche Wiederholungsaufnahme", "bloße visuelle Ähnlichkeit", "unklar")
VERDICT_TO_CATEGORY = {"duplicate": CATEGORIES[0], "same_scene": CATEGORIES[1],
                       "not_duplicate": CATEGORIES[2], "unsure": CATEGORIES[3]}
# category of an E/X pair -> verdict of the grouping edge it adds (None = no edge)
CATEGORY_TO_VERDICT = {CATEGORIES[0]: "duplicate", CATEGORIES[1]: "same_scene", CATEGORIES[2]: None,
                       CATEGORIES[3]: "unsure"}
MANUAL_COLS = ["manual_verdict", "manual_label_action", "notes"]


def main() -> int:
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})

    pairs = pd.read_csv(REPO / "configs/review_pairs.csv", keep_default_na=False)
    orig = pd.read_csv(REPO / "results/phase1_run2/analysis/duplicate_review_table.csv", keep_default_na=False)
    dup = pd.read_csv(MANUAL / "duplicate_review_table_reviewed.csv", keep_default_na=False)
    emb = pd.read_csv(MANUAL / "embedding_pairs_reviewed.csv", keep_default_na=False)
    manifest = pd.read_csv(RUN3 / "raw/review_originals/manifest_images.csv", keep_default_na=False)
    summary = json.loads((RUN3 / "raw/review_originals/summary.json").read_text())

    # --- duplicate table -------------------------------------------------------------------
    check("Duplikat-Tabelle: gleiche Spalten wie die Review-Tabelle aus Lauf 2", list(dup.columns) == list(orig.columns),
          f"{len(dup.columns)} Spalten")
    check("Duplikat-Tabelle: 68 Zeilen, pair_id eindeutig", len(dup) == len(orig) == 68 and dup.pair_id.is_unique,
          f"{len(dup)} Zeilen")
    fixed = [c for c in orig.columns if c not in MANUAL_COLS and c != "pair_id"]
    a, b = orig.set_index("pair_id")[fixed].sort_index(), dup.set_index("pair_id")[fixed].sort_index()
    same = a.astype(str).eq(b.astype(str)).all(axis=1) if a.index.equals(b.index) else pd.Series(False, index=a.index)
    check("Duplikat-Tabelle: alle Nicht-Entscheidungsspalten unverändert (Dateipfade, Klassen, Splits, Kennzahlen)",
          bool(same.all()), f"abweichende pair_id: {sorted(same[~same].index.tolist())}")
    d_ids = set(pairs.loc[pairs.kind == "duplicate_candidate", "candidate_pair_id"].astype(int))
    prio = dup[dup.pair_id.isin(d_ids)]
    rest = dup[~dup.pair_id.isin(d_ids)]
    check("Duplikat-Tabelle: die 28 D-Paare = Prioritäten 1–3", set(dup.loc[dup.priority.isin([1, 2, 3]), "pair_id"]) == d_ids,
          f"{len(d_ids)} Paare")
    check("Alle 28 D-Paare haben ein gültiges manual_verdict",
          prio.manual_verdict.isin(MANUAL_VERDICTS).all(), prio.manual_verdict.value_counts().to_dict())
    check("Alle 28 D-Paare haben eine Labelentscheidung (keep/check)",
          prio.manual_label_action.isin(["keep", "check"]).all(), prio.manual_label_action.value_counts().to_dict())
    check("Prioritäten 4–5 (40 Paare): keine manuellen Einträge (nicht Teil dieser Review)",
          (rest[MANUAL_COLS] == "").all().all(), f"{int((rest[MANUAL_COLS] != '').any(axis=1).sum())} Zeilen mit Eintrag")

    # --- embedding / scene table ----------------------------------------------------------
    ex = pairs[pairs.kind != "duplicate_candidate"]
    check("DINOv2/Szene-Tabelle: 16 Zeilen, review_id eindeutig = E01–E15 + X01",
          len(emb) == 16 and emb.review_id.is_unique and set(emb.review_id) == set(ex.review_id), sorted(emb.review_id))
    m = emb.merge(ex[["review_id", "filepath_a", "filepath_b", "label_a", "label_b"]], on="review_id", suffixes=("", "_cfg"))
    ok = all((m[c] == m[f"{c}_cfg"]).all() for c in ("filepath_a", "filepath_b", "label_a", "label_b"))
    check("DINOv2/Szene-Tabelle: Dateipfade und Klassen = festgelegte Paarliste", ok and len(m) == 16)
    check("Alle 16 E/X-Paare haben eine gültige Kategorie", emb.manual_category.isin(CATEGORIES).all(),
          emb.manual_category.value_counts().to_dict())

    # --- link to the verified originals ---------------------------------------------------
    check("Paarliste unverändert seit dem Kaggle-Export (Digest)",
          sha256_file(REPO / "configs/review_pairs.csv") == summary["review_pairs_digest_sha256"],
          summary["review_pairs_digest_sha256"][:16])
    ver = json.loads((RUN3 / "raw/review_originals/verification.json").read_text())
    check("Zuordnungsprüfung der Originale (build_review_page.py)", ver["overall"] == "PASS", ver["overall"])
    mf = manifest.set_index(["review_id", "role"])["filepath"]
    rows = []
    for r in pairs.itertuples():
        if r.kind == "duplicate_candidate":
            t = dup.set_index("pair_id").loc[int(r.candidate_pair_id)]
            fa, fb = t.filepath_a, t.filepath_b
            decision, label_action, notes = t.manual_verdict, t.manual_label_action, t.notes
            category = VERDICT_TO_CATEGORY[decision]
            prior, suggestion = t.visual_category, t.suggested_verdict
            edge = decision != "not_duplicate"
            edge_source = "Kandidatenpaar (dHash)"
        else:
            t = emb.set_index("review_id").loc[r.review_id]
            fa, fb = t.filepath_a, t.filepath_b
            category, label_action, notes = t.manual_category, "", t.notes
            decision = CATEGORY_TO_VERDICT[category] or ""
            prior, suggestion = t.prior_category, ""
            edge = CATEGORY_TO_VERDICT[category] is not None
            edge_source = "neue Kante aus der Review" if edge else ""
        rows.append({"review_id": r.review_id, "kind": r.kind, "filepath_a": fa, "label_a": r.label_a,
                     "split_v2b_a": r.split_v2b_a, "filepath_b": fb, "label_b": r.label_b, "split_v2b_b": r.split_v2b_b,
                     "crosses_v2b": r.split_v2b_a != r.split_v2b_b, "label_conflict": r.label_a != r.label_b,
                     "cosine_run2": r.cosine, "ncc_run2": r.ncc, "prior_assessment": prior,
                     "suggested_verdict": suggestion, "manual_decision": decision, "category": category,
                     "differs_from_suggestion": bool(suggestion) and decision != suggestion,
                     "manual_label_action": label_action, "grouping_edge": edge, "edge_source": edge_source,
                     "notes": notes,
                     "matches_originals": mf.get((r.review_id, "a")) == fa and mf.get((r.review_id, "b")) == fb})
    dec = pd.DataFrame(rows)
    check("Jede der 44 Entscheidungen gehört zu genau den exportierten Originalbildern A/B",
          len(dec) == 44 and dec.matches_originals.all(), f"{int(dec.matches_originals.sum())}/44")
    check("Keine widersprüchlichen Entscheidungen für dasselbe Bildpaar",
          not dec.assign(k=dec.apply(lambda x: frozenset((x.filepath_a, x.filepath_b)), axis=1)).k.duplicated().any())

    dec.drop(columns="matches_originals").to_csv(OUT / "decisions_44.csv", index=False)
    overall = "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL"
    (OUT / "manual_review_validation.json").write_text(json.dumps({"overall": overall, "checks": checks}, indent=2,
                                                                  ensure_ascii=False))
    lines = [f"# Prüfung der manuellen Review-Exporte (Lauf 3): {overall}", "",
             "| Status | Prüfung | Detail |", "|---|---|---|"]
    lines += [f"| {c['status']} | {c['check']} | {c['detail'].replace('|', '/')} |" for c in checks]
    (OUT / "manual_review_validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
