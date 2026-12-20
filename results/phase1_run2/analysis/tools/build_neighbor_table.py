"""Top-48 val->train DINOv2 neighbours (known duplicate pairs excluded) with a preliminary visual category."""
import pandas as pd

R = "results/phase1_run2"
t = pd.read_csv(f"{R}/raw/leakage/val_train_neighbors.csv")
nn1 = t[t["rank"] == 1]
nn2 = t[t["rank"] == 2].set_index("val_filepath")["cosine"]
top = nn1[~nn1.known_duplicate_pair].sort_values("cosine", ascending=False).head(48).reset_index(drop=True)
top.insert(0, "no", top.index + 1)
top["margin_to_2nd"] = (top.cosine - top.val_filepath.map(nn2)).round(4)
top["cosine"] = top.cosine.round(4)
top["same_label"] = top.val_label == top.train_label
top["sheet"] = [f"top_val_train_neighbors_{(n - 1) // 8:02d}.png, Feld {(n - 1) % 8 + 1}" for n in top.no]
ch = pd.read_csv(f"{R}/raw/splits/v2_grouped/split_changes.csv")
moved = set(ch[(ch.reason == "rebalance") & (ch.new_split == "val")].filepath)
top["val_image_moved_by_v2_swap"] = top.val_filepath.isin(moved)
v2b = pd.concat([pd.read_csv(f"{R}/candidates/v2b/{s}.csv") for s in ("train", "val")])
side = dict(zip(v2b.filepath, v2b.split))
top["pair_crosses_in_v2b"] = [side[a] != side[b] for a, b in zip(top.val_filepath, top.train_filepath)]

CAT = {1: "1_confirmed_duplicate", 2: "2_likely_repeat_recording", 3: "3_similar_plants_only", 4: "4_unclear"}
CAT2 = {
    1: "nahezu gleiche Pflanze und Ausschnitt; vermutlich Wiederholungsaufnahme (größter Abstand zum 2. Nachbarn)",
    18: "gleiche Pflanzenform und Lage, leicht verändert",
    28: "Kiste 52, gleiche Hardware/Position; Pflanze ähnlich",
    33: "Kiste 28, gleiche Position; Pflanze erkennbar gewachsen",
    36: "gleicher weißer Kiesel neben der Pflanze",
    37: "gleiche Anordnung, leicht anderes Wachstumsstadium",
    38: "gleiche Pflanze, anderes Stadium wahrscheinlich",
    47: "gleiche Pflanzenform und Lage",
}
CAT4 = {2, 3, 6, 9, 11, 17, 20, 23, 25, 26, 34, 43, 44}
CROSS_LABEL = {8, 10, 15}


def classify(n):
    if n in CAT2:
        return 2, CAT2[n]
    if n in CAT4:
        return 4, "ähnliche Pflanze und Ausschnitt; auf verkleinertem Kontaktabzug nicht entscheidbar"
    if n in CROSS_LABEL:
        return 3, ("verschiedene Klassen (Loose Silky-bent / Black-grass); Ähnlichkeit durch Boden und dünne Halme; "
                   "bei einer Art pro Kiste keine gleiche Pflanze, außer bei Fehllabel")
    return 3, "verschiedene Pflanzen; Ähnlichkeit vor allem durch Boden/Hintergrund bzw. dünne Grashalme"


top[["category_id", "visual_finding"]] = [classify(n) for n in top.no]
top["category"] = top.category_id.map(CAT)
top["evidence"] = "vorläufig: verkleinerter Kontaktabzug, keine Originalauflösung"
top["manual_category"] = ""
top["notes"] = ""
top = top.drop(columns=["rank", "known_duplicate_pair", "category_id"])
top.to_csv(f"{R}/analysis/embedding_neighbors_top48.csv", index=False)
print(top.category.value_counts().sort_index())
print(top[top.val_image_moved_by_v2_swap][["no", "val_filepath", "cosine", "pair_crosses_in_v2b"]])
print("same_label:", top.same_label.sum(), "/ 48; crossing in v2b:", top.pair_crosses_in_v2b.sum())
