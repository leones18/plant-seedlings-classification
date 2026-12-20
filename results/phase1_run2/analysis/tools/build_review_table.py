"""Build the prioritised manual review table for the 68 duplicate candidates (no label changes)."""
import pandas as pd
from plant_seedlings.data.duplicate_review import active_edges
from plant_seedlings.data.group_split import groups_from_edges

R = "results/phase1_run2"
e = pd.read_csv(f"{R}/raw/duplicate_review/candidate_pairs.csv", keep_default_na=False)
e.insert(0, "pair_id", range(len(e)))
for c in ("cross_split", "label_conflict"):
    e[c] = e[c].astype(str) == "True"
files = pd.concat([pd.read_csv(f"{R}/raw/splits/v1/{s}.csv")["filepath"] for s in ("train", "val")])
g = groups_from_edges(files, active_edges(e))
gs = pd.Series(g).value_counts()
e["group_v2"] = e["filepath_a"].map(g)
e["group_size_v2"] = e["group_v2"].map(gs)
v2b = pd.concat([pd.read_csv(f"{R}/candidates/v2b/{s}.csv") for s in ("train", "val")])
side = dict(zip(v2b.filepath, v2b.split))
e["split_v2b_a"] = e.filepath_a.map(side)
e["split_v2b_b"] = e.filepath_b.map(side)
short = lambda p: p.split("/")[1][:9]
HUB = "Loose Silky-bent/5684aa726.png"


def assess(r):
    a, b = short(r.filepath_a), short(r.filepath_b)
    if r.label_conflict:
        prio = 1 if r.cross_split else 2
        vis = ("gesichtet (label_conflicts.png): sichtbar verschiedene Pflanzen; dHash-Treffer stammt von "
               "Kistenrahmen/Barcode-Streifen")
        why = f"ncc {r.ncc:.2f} (< 0.95), mae {r.mae:.3f}; Klassen verschieden, Pflanzen verschieden"
        if r.auto_verdict == "uncertain":
            why += "; ncc im Graubereich -> bitte in Originalgröße prüfen"
        return prio, "gesichtet", vis, "not_duplicate", "keep", why
    if r.cross_split:
        if r.auto_verdict == "likely_duplicate":
            return (3, "gesichtet", "gesichtet (cross_split_pairs.png): gleiches Foto bzw. Re-Crop derselben Pflanze",
                    "duplicate", "keep",
                    f"ncc {r.ncc:.3f}, mae {r.mae:.3f}, Größen {r.size_a}/{r.size_b} fast gleich; in v1 über "
                    "train/val verteilt -> v2-Gruppierung nötig")
        return (3, "gesichtet",
                "verschiedene Pflanzen, aber gleiche Kiste/gleicher Rahmen (Loose Silky-bent, Kiste 55/56)",
                "same_scene", "keep",
                f"ncc {r.ncc:.2f}; gleiche Klasse -> Gruppierung kostet nichts. Über den Knoten {short(HUB)} "
                "bleiben 1c0f5cdf6 (val) und 30512e18a (train), die dieselbe Szene zeigen (cos 0.891), "
                "auf derselben Seite")
    if r.auto_verdict == "uncertain":
        if r.label_a == "Common Chickweed":
            return (4, "gesichtet", "gleiche Pflanze, leicht verschobener Ausschnitt", "duplicate", "keep",
                    f"ncc {r.ncc:.3f}, mae {r.mae:.3f}; knapp unter der likely_duplicate-Schwelle")
        if HUB in (r.filepath_a, r.filepath_b):
            return (4, "gesichtet", "gleiche Kiste (Loose Silky-bent), anderer Pflanzenausschnitt", "same_scene",
                    "keep", f"ncc {r.ncc:.2f}; Gruppierung beibehalten (konservativ)")
        return (4, "gesichtet", "Black-grass Kiste 49: gleiche Kiste, andere Ausschnitte; mögliche "
                "Wiederholungsaufnahme", "same_scene", "keep",
                f"ncc {r.ncc:.2f}; Wiederholungsaufnahme nicht auszuschließen -> gruppiert lassen")
    if r.auto_verdict == "identical":
        return (5, "Hash", "byte-identische Datei", "duplicate", "keep",
                "file_md5 identisch; beide in train -> kein Leak, aber Mehrfachgewicht im Training")
    if r.auto_verdict == "likely_duplicate":
        return (5, "Stichprobe", "Stichprobe gesichtet (all_pairs_*.png): gleiches Foto/Re-Crop", "duplicate", "keep",
                f"ncc {r.ncc:.3f}, mae {r.mae:.3f}; innerhalb {r.split_a} -> kein Leak")
    return (5, "gesichtet", "verschiedene Pflanzen, gleiche Kiste/Rahmen", "same_scene", "keep",
            f"ncc {r.ncc:.2f}; gleiche Klasse, gleiche Seite -> ohne Einfluss auf den Split")


cols = ["priority", "visual_check", "visual_finding", "suggested_verdict", "suggested_label_action", "reasoning"]
e[cols] = e.apply(lambda r: pd.Series(assess(r)), axis=1)
e["manual_verdict"] = ""
e["manual_label_action"] = ""
e["notes"] = ""
out = e[["priority", "pair_id", "filepath_a", "label_a", "split_a", "split_v2b_a", "filepath_b", "label_b",
         "split_b", "split_v2b_b", "method", "hamming", "ncc", "mae", "size_a", "size_b", "cross_split",
         "label_conflict", "auto_verdict", "group_v2", "group_size_v2", "visual_check", "visual_finding",
         "suggested_verdict", "suggested_label_action", "reasoning", "manual_verdict", "manual_label_action",
         "notes"]].rename(columns={"split_a": "split_v1_a", "split_b": "split_v1_b", "cross_split": "cross_split_v1"})
out["ncc"] = out["ncc"].round(3)
out["mae"] = out["mae"].round(4)
out = out.sort_values(["priority", "label_a", "pair_id"]).reset_index(drop=True)
out.to_csv(f"{R}/analysis/duplicate_review_table.csv", index=False)
print(out.groupby(["priority", "suggested_verdict"]).size())
print(out.groupby("visual_check").size())
