"""Second visual pass (2026-11-08): refine the 28 priority pairs and the top-48 embedding neighbours."""
import pandas as pd

A = "results/phase1_run2/analysis"
t = pd.read_csv(f"{A}/duplicate_review_table.csv", keep_default_na=False)
SIM = "bloße visuelle Ähnlichkeit"
DUP = "bestätigtes Duplikat"
REP = "wahrscheinliche Wiederholungsaufnahme"
UNC = "unklar"
LC = {
    9: "A: Black-grass, Kiste 52 (Etikett lesbar), einzelne Halme. B: Loose Silky-bent, vertikaler Barcode mit Styropor-Ecke, ein Halm. Andere Kistenstelle, andere Pflanze.",
    11: "A: Black-grass, Kiste 52 – fast dieselbe Stelle wie bac2710a2 (Paar 9). B: 5684aa726 wie in Paar 9. Andere Szene, andere Pflanze.",
    55: "A: Common wheat, Kiste 8, breites Weizenblatt. B: Loose Silky-bent, horizontaler Barcode, dünner Halm. Verschieden.",
    2: "A: Black-grass-Büschel mit mehreren Halmen neben vertikalem Barcode. B: Loose Silky-bent, ein einzelner Halm. Ähnlich nur durch die Anordnung von Barcode und Rahmen (deshalb ncc 0,77). Verschieden. (Im Ausschnitt B überlagert der Bogentitel den oberen Rand.)",
    3: "A wie Paar 2. B: horizontaler Barcode mit Schraube, einzelner Halm. Verschieden.",
    4: "A: Black-grass, horizontaler Barcode, Halme. B: 5684aa726 (vertikaler Barcode). Verschieden.",
    6: "A: Black-grass mit Klemme/Kabel am Kistenrand. B: 5684aa726. Verschieden.",
    7: "A: Black-grass, Kiste 49 – fast nur Rahmen und Etikett, kaum Pflanze sichtbar. B: Small-flowered Cranesbill, Kiste 42, deutliche Storchschnabelpflanze. Eindeutig verschieden. Hinweis: A trägt kaum Pflanzeninformation (Etikett-Shortcut-Risiko).",
    8: "A: Black-grass, Kiste 49, ein Halm. B: 5684aa726. Verschieden.",
    10: "A: Black-grass, Kiste 52. B: Loose Silky-bent 30512e18a, horizontaler Barcode. Verschieden.",
    12: "A: Black-grass, Kiste 52, Halme. B: Common wheat, horizontales Etikett, breites Blatt. Verschieden.",
    52: "A: Common wheat, breites Blatt, horizontales Etikett. B: Fat Hen, Kiste 39, breitblättrige Pflanze. Eindeutig verschieden.",
    56: "A: Common wheat, Kiste 8 (wie Paar 55). B: Loose Silky-bent, horizontaler Barcode. Verschieden.",
    58: "A: Common wheat, Etikett 05. B: Loose Silky-bent, breiter vertikaler Barcode, Halm. Verschieden.",
}
CW_EXTRA = {28: " Barcode-Streifen unten in beiden Bildern.", 35: " Differenzbild zeigt nur einen kleinen hellen Fleck.",
            36: " Barcode-Streifen rechts in beiden Bildern."}
LSB = {
    59: (SIM, "unsure", "A: 19c867cbf, Kiste 56, horizontaler Barcode, ein Halm. B: 5684aa726, vertikaler Barcode. Andere Kistenstelle; die Ähnlichkeit kommt nur vom Barcode.",
         "Gleiche Klasse: Gruppieren kostet nichts. Ob die Kiste von 5684aa726 dieselbe ist (Loose Silky-bent liegt in Kiste 55/56), ist nicht erkennbar. Deshalb konservativ gruppiert lassen; visuell wäre auch not_duplicate vertretbar."),
    61: (SIM, "unsure", "A: 30512e18a, horizontaler Barcode, diagonaler Halm. B: 5684aa726. Die Ähnlichkeit kommt nur vom Barcode.",
         "Diese Kante ist die einzige Verbindung, die 30512e18a (Train in v1) und 1c0f5cdf6 (Val in v1) in einer Gruppe hält. Die beiden zeigen sehr wahrscheinlich dieselbe Kistenstelle (cos 0,891, siehe Vergleich). Wird sie als not_duplicate markiert, landen sie auf verschiedenen Seiten."),
    62: (UNC, "unsure", "A: 501d5f235, vertikaler Barcode, Ziffer oben, diagonaler Halm. B: dd4251469, vertikaler Barcode mit SDU-Etikett, Halm im ähnlichen Winkel. Die Anordnung ist gleich; ob es dieselbe Kistenstelle oder Pflanze ist, lässt sich bei ~280 px nicht entscheiden.",
         "Mögliche Wiederholungsaufnahme. Gleiche Klasse, deshalb gruppiert lassen. Am Original prüfen."),
    64: (SIM, "unsure", "A: 5684aa726. B: 9c46a8faf, horizontaler Barcode, Halme. Andere Kistenstelle; die Ähnlichkeit kommt nur vom Barcode.",
         "Gleiche Klasse: Gruppieren kostet nichts, konservativ gruppiert lassen. Visuell wäre auch not_duplicate vertretbar."),
}
if "visual_category" not in t.columns:
    t.insert(t.columns.get_loc("visual_finding"), "visual_category", "")
for i, r in t.iterrows():
    pid = int(r.pair_id)
    if pid in LC:
        t.loc[i, ["visual_category", "visual_check", "visual_finding"]] = [SIM, "gesichtet (2. Durchgang)", LC[pid]]
    elif pid in LSB:
        cat, sug, find, why = LSB[pid]
        t.loc[i, ["visual_category", "visual_check", "visual_finding", "suggested_verdict", "reasoning"]] = \
            [cat, "gesichtet (2. Durchgang)", find, sug, why + f" (ncc {r.ncc})"]
    elif r.priority == 3:
        t.loc[i, ["visual_category", "visual_check", "visual_finding"]] = [
            DUP, "gesichtet (2. Durchgang)",
            "Gleiches Foto: identisches Kiesmuster und gleiche Blattlage, nur um wenige Pixel verschoben bzw. anders beschnitten; Differenzbild fast schwarz." + CW_EXTRA.get(pid, "")]
    elif r.auto_verdict == "identical":
        t.loc[i, "visual_category"] = DUP + " (byte-identisch)"
    elif r.priority == 4 and r.label_a == "Common Chickweed":
        t.loc[i, "visual_category"] = "wahrscheinliches Duplikat"
    elif r.priority == 4 and r.suggested_verdict == "same_scene" and r.label_a == "Black-grass":
        t.loc[i, "visual_category"] = REP + " (Kistenstelle)"
    elif r.auto_verdict == "likely_duplicate":
        t.loc[i, "visual_category"] = "wahrscheinliches Duplikat (nur Stichprobe gesichtet)"
    else:
        t.loc[i, "visual_category"] = SIM + " (nicht im Detail gesichtet)" if r.visual_check != "gesichtet" else SIM
t.to_csv(f"{A}/duplicate_review_table.csv", index=False)
print(t[t.priority <= 3].groupby(["visual_category", "suggested_verdict"]).size())

n = pd.read_csv(f"{A}/embedding_neighbors_top48.csv", keep_default_na=False)
CAT = {1: "1_confirmed_duplicate", 2: "2_likely_repeat_recording", 3: "3_similar_plants_only", 4: "4_unclear"}
REV = {
    1: (1, "Gleiches Foto: identisches Kiesmuster und gleiche Blattlage, leicht verschoben. dHash hat das Paar übersehen."),
    20: (2, "Gleiche Storchschnabelpflanze, Blattanordnung leicht verändert (gewachsen)."),
    34: (3, "Kiesmuster deutlich verschieden, nur ähnliche Keimblätter."),
    43: (3, "Blattform und Kiesmuster verschieden."),
    37: (4, "Zwei Keimblätter in ähnlicher Lage; Kiesmuster bei dieser Auflösung nicht sicher vergleichbar."),
    18: (2, "Gleiche Keimblattform und -lage, Kies ähnlich. Möglicherweise sogar dieselbe Aufnahme."),
    28: (2, "Kiste 52, gleiche Schrauben- und Etikettposition; die Halme unterscheiden sich. Gleiche Kistenstelle, ob dieselbe Pflanze, ist nicht erkennbar."),
    33: (2, "Kiste 28, gleiche Stelle und gleiches Kiesmuster; die Pflanze ist sichtbar gewachsen. Sehr wahrscheinlich dieselbe Pflanze."),
    36: (2, "Gleicher weißer Kiesel rechts, ähnliche Anordnung, Pflanze verändert."),
    38: (2, "Gleiche Blattform, Kistenrand an derselben Seite."),
    47: (2, "Gleiche Pflanzenform, rechts mit zusätzlichen Laubblättern (gewachsen)."),
}
n["category_prelim"] = n["category"]
for i, r in n.iterrows():
    if r.no in REV:
        c, f = REV[r.no]
        n.loc[i, ["category", "visual_finding"]] = [CAT[c], f]
    if r.category_prelim[:1] in "24" or r.no in REV:
        n.loc[i, "evidence"] = "2. Durchgang: Ausschnitt ~290 px aus dem Kaggle-Bogen, keine Originalauflösung"
n.to_csv(f"{A}/embedding_neighbors_top48.csv", index=False)
print(n.category.value_counts().sort_index())
print(n.groupby(["category", "pair_crosses_in_v2b"]).size())
