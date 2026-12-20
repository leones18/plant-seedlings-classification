# Phase 1 – Abschluss der Duplikat-Review und Split-Vorschlag v2d

Stand 2026-11-08. Grundlage: Kaggle-Lauf 3 (Originalexport, Zuordnungsprüfung PASS) und deine manuelle
Review (`raw/manual_review/*.csv`). **Nichts ist gepinnt**, Labels und Rohdaten sind unverändert, kein
Training. Alle Zahlen sind mit den Skripten unter `tools/` reproduzierbar (Befehle am Ende).

## 1. Prüfung der beiden Review-Exporte: PASS (14/14)

Details: `manual_review_validation.md`, alle 44 Entscheidungen in einer Tabelle: `decisions_44.csv`.

- 28 D-Paare: jedes hat ein gültiges `manual_verdict` und eine Labelentscheidung. Die übrigen 40 Zeilen
  (Prioritäten 4–5) sind leer, und alle Nicht-Entscheidungsspalten sind identisch mit der Tabelle aus Lauf 2.
- 16 E/X-Paare: jedes hat eine der vier Kategorien; Dateipfade und Klassen = `configs/review_pairs.csv`.
- Jede Entscheidung gehört zu genau den exportierten Originalen A/B (44/44, Digest der Paarliste unverändert).
- Kein Bildpaar wurde doppelt oder widersprüchlich entschieden.

## 2. Ergebnis der 44 Entscheidungen

| Kategorie | Anzahl | Paare | in v2b über Train/Val verteilt |
|---|---|---|---|
| Bestätigtes Duplikat | 13 | D25 D28 D29 D32 D33 D35 D36 D42 D45 D50 (Chickweed), E08 E10 (Loose Silky-bent), E15 (Scentless Mayweed) | **3** (E08, E10, E15) |
| Wahrscheinliche Wiederholungsaufnahme | 5 | E03 E05 E12 E14 (Small-flowered Cranesbill), X01 (Loose Silky-bent) | **4** (E03, E05, E12, E14) |
| Bloße visuelle Ähnlichkeit | 23 | 14 Label-Konflikt-Paare (D02–D12, D52, D55, D56, D58), D59, E01 E02 E04 E06 E07 E09 E11 E13 | 8 (unbedenklich) |
| Unklar | 3 | D61, D62, D64 (`unsure`, bleiben gruppiert) | 0 |

- **Abweichung vom Vorschlag:** nur D59. Vorgeschlagen war `unsure`, du hast `not_duplicate` gewählt. Alle
  anderen 27 D-Verdikte entsprechen dem Vorschlag. X01 bestätigt die vermutete Wiederholungsaufnahme.
- **Labels:** 28 × `keep`, kein `check`. Alle 16 Paare mit verschiedenen Klassen (14 D-Paare, E06, E07)
  sind bloße Ähnlichkeit. Es gibt also **keinen bestätigten Labelkonflikt und keine erkannte Fehlklassifikation**.
  Kein Label wird geändert.
- Hinweis (keine Labelfrage): `Black-grass/93f68d1a9` (D07) zeigt fast nur Rahmen und Etikett –
  ein Beispiel für das Etikett-Shortcut-Risiko, das in Phase 2 per Grad-CAM geprüft werden sollte.

## 3. Bewertung von v2b

v2b (`45b8289f…c4ffc7`) **enthält noch Leakage**: 3 bestätigte Duplikate und 4 wahrscheinliche
Wiederholungsaufnahmen aus der Originalreview liegen auf verschiedenen Seiten (Tabelle oben). Alle 7 stammen
aus den 15 DINOv2-Paaren, die dHash nicht gefunden hatte. v2b ist deshalb nicht pin-fähig.

## 4. Vorschlag v2d

Derselbe Algorithmus und dieselben Eingaben wie v2b (Basis v1, Seed 42, 419 Ausschlüsse `d77d2dc4…`),
aber mit dem Kantensatz aus deinen Entscheidungen (`candidates/edges_v2d.csv`):

- 68 dHash/md5-Kandidaten mit deinen 28 Verdikten über `scripts/apply_review.py`: 15 × `not_duplicate`
  entfernen eine Kante, 13 × `duplicate`/`unsure` behalten sie, die 40 ungeprüften Paare (Prioritäten 4–5)
  bleiben konservativ gruppiert.
- Plus 8 neue Kanten aus der E/X-Review: Duplikat → `duplicate`, Wiederholung → `same_scene`. Die 8 Paare mit
  bloßer Ähnlichkeit bekommen keine Kante.
- Insgesamt sind 61 von 76 Kanten aktiv (Digest `560e3e70…`). Gruppen werden transitiv gebildet (Union-Find).

| | v2b | **v2d** |
|---|---|---|
| Fingerprint | `45b8289f…c4ffc7` | **`d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1`** |
| Train / Val | 3800 / 950 | 3800 / 950 |
| Bilder / Labels | 4750, unverändert | 4750, unverändert |
| Val je Klasse | = v1 | = v1 (alle 12 Klassen, Val-Anteil 19,9–20,2 %) |
| Gruppen (> 1 Bild) | 50 / 116 Bilder | 53 / 112 Bilder, größte 6, keine Gruppe mit 2 Klassen |
| Kreuzende Gruppen | 0 (nach alter Kantenliste) | 0 |
| Bestätigte Duplikate über Train/Val | 3 | **0** |
| Wiederholungsaufnahmen über Train/Val | 4 | **0** |
| Unklare Paare über Train/Val | 0 | 0 |
| Val-Bilder mit Train-Nachbar cos ≥ 0,95 | 61 | 54 |
| Strikte Val-Teilmenge (cos < 0,95) | 889 | 896 (`42b32185…`) |
| Bilder geändert gegenüber v1 | 30 | 36 |

**Reproduzierbarkeit:** Ein zweiter Lauf ergibt ein byte-identisches Ergebnis, und `--expected-fingerprint`
meldet OK. v2b lässt sich aus den Eingaben von Lauf 3 exakt reproduzieren. Kaggle-Testbilder werden nicht
verwendet; nur die 4750 Trainingsbilder gehen ein. Der Probelauf von `pin_split.py` meldet 0 offene
Pflichtpaare und hat nichts geschrieben.

## 5. Welche Entscheidungen haben tatsächlich etwas geändert?

38 Bilder liegen in v2d auf einer anderen Seite als in v2b (`v2b_vs_v2d_moved.csv`):

- **7 Bilder** wandern als Gruppenmitglied zu ihrem Partner, damit die neuen Gruppen geschlossen bleiben:
  E03, E05, E12, E14 (je 1 Cranesbill), E08, E10 (je 1 Loose Silky-bent) und E15 (1 Mayweed).
- **4 Bilder** wandern zurück auf ihre v1-Seite. v2b hatte sie nur wegen der jetzt entfernten Kanten verschoben:
  - `Black-grass/bac2710a2` (D09)
  - `Black-grass/ebd2350df` (D10/D11)
  - `Loose Silky-bent/8bfc50c8e` (D55)
  - `Loose Silky-bent/19c867cbf` (D59)
- **27 Bilder** sind Ausgleichstausche innerhalb derselben Klasse, damit die Klassenzahlen exakt gleich bleiben:
  - 18 davon sind Common Chickweed, obwohl **keine** Chickweed-Entscheidung den Split ändert.
  - Ursache: `repair_split` zieht alle Tauschpartner aus **einem** Zufallsgenerator, Klasse für Klasse in
    alphabetischer Reihenfolge.
  - In v2b brauchte Black-grass noch Tausche, in v2d nicht mehr. Ab Common Chickweed zieht der Generator
    deshalb andere, ebenso zulässige Partner. Das sind Bilder ohne nahen Partner (Ausschlussliste);
    für Leakage ist es neutral.

**Kontrafaktisch:** Jede Entscheidung wurde einzeln auf den v2b-Zustand zurückgesetzt und v2d neu berechnet
(`decision_effects.csv`):

| Wirkung | Entscheidungen |
|---|---|
| Ändert den Split (eigene Klassen) | D07, D09, D10, D11, D55, D59, E03, E05, E08, E10, E12, E14, E15 |
| Ändert nur die Kantenliste, kein Bild wechselt | D02, D03, D04, D06, D08, D12, D52, D56, D58, X01 |
| Bestätigt den bisherigen Zustand (Kante bleibt / keine Kante) | 10 Chickweed-Duplikate, D61, D62, D64, 8 E-Paare mit bloßer Ähnlichkeit |

X01 ändert nichts, weil die beiden Bilder über D61/D60 schon gruppiert sind. Die Kante macht diese Gruppierung
aber unabhängig von D61.

## 6. Offene Risiken

1. **Ungeprüfte Nachbarpaare.** 54 Val-Bilder in v2d haben einen Train-Nachbarn mit cos ≥ 0,95 (`v2d_val_train_cos095.csv`):
   - 8 sind von dir als bloße Ähnlichkeit bestätigt.
   - 46 sind nur auf 290-px-Ausschnitten vorgeprüft: 29 Ähnlichkeit, 10 unklar, 7 „wahrscheinliche Wiederholung“.

   Diese 17 sind **nicht** von dir bestätigt und deshalb nicht gruppiert. Obergrenze ihres Effekts auf die
   Val-Accuracy: 1,8 Prozentpunkte (17/950); alle 54 zusammen 5,7 Prozentpunkte. Die strikte Teilmenge (896)
   schließt alle 54 aus und ist damit frei von jedem bekannten Restverdacht.

   *Sensitivität (kein Vorschlag):* Würden die 17 zusätzlich gruppiert (`candidates/v2e_sensitivity`,
   `0a33ab1b…`), wechselten gegenüber v2d 56 weitere Bilder die Seite, und es blieben 39 Bilder mit cos ≥ 0,95.
2. **Prioritäten 4–5 (40 Paare)** sind nicht in Originalgröße gesichtet. Sie bleiben gruppiert (konservativ),
   kreuzen nicht und haben keinen Labelkonflikt. Der Einfluss auf den Split ist gering.
3. **Keine Pflanzen-IDs.** Wiederholungsaufnahmen derselben Pflanze mit cos < 0,95 sind nicht erkennbar.
   Absolute Generalisierungsaussagen bleiben deshalb eingeschränkt; der Modellvergleich ist davon nicht betroffen.
4. **Prüfung im Final-Lauf.** Die Prüfung „Duplicate check v2: train/val free of candidates“ zählt jedes
   dHash-Paar, das Train/Val kreuzt, auch die von dir als `not_duplicate` markierten. In v2d kreuzen genau 5
   solche Paare (D09, D10, D11, D55, D59). Der Final-Lauf würde diese Prüfung daher mit FAIL melden, obwohl
   der Split korrekt ist.

   Vor dem Final-Lauf muss `src/plant_seedlings/verification.py` manuell verworfene Paare herausrechnen und
   als INFO auflisten. Das ist eine kleine Änderung mit Test und wurde **noch nicht** gemacht.
5. **Unabhängigkeit der Ausgleichstausche.** Die Tausche hängen über den gemeinsamen Zufallsgenerator von
   anderen Klassen ab (Punkt 5). Das ist reproduzierbar und für Leakage neutral, aber weniger lokal als nötig.
   Eine Umstellung auf einen Generator je Klasse wäre möglich; sie würde alle Fingerprints ändern. Ich empfehle
   sie nicht, weil v2d bereits mit dem getesteten Algorithmus reproduzierbar ist.

## 7. Empfehlung

- **v2d** als finalen Split freigeben. Er enthält keine bestätigten Duplikate und keine von dir bestätigten
  Wiederholungsaufnahmen über Train/Val. Größe, Klassenverteilung und Labels sind unverändert, und er ist
  reproduzierbar.
- Die **strikte Val-Teilmenge (896)** als zweite, vorab registrierte Auswertung beibehalten.
- Phase 1 erst abschließen, wenn diese Schritte erledigt sind:
  1. deine Freigabe von v2d,
  2. die Anpassung der v2-Duplikatprüfung (Risiko 4),
  3. `pin_split.py --apply`,
  4. ein Kaggle-Final-Lauf, der den Fingerprint `d98495d8…` und alle Prüfungen mit PASS bestätigt.
- Danach kann das vollständige CNN-Baseline-Training beginnen. **Vorher nicht**, weil Ergebnisse auf einem
  ungepinnten Split nicht vergleichbar wären.

## Reproduktion

```bash
.venv/bin/python results/phase1_run3/analysis/tools/validate_manual_review.py
.venv/bin/python scripts/apply_review.py --pairs results/phase1_run3/raw/duplicate_review/candidate_pairs.csv --review results/phase1_run3/raw/manual_review/duplicate_review_table_reviewed.csv --out results/phase1_run3/candidates/reviewed_candidate_pairs.csv
.venv/bin/python results/phase1_run3/analysis/tools/build_manual_edges.py --reviewed-pairs results/phase1_run3/candidates/reviewed_candidate_pairs.csv --out results/phase1_run3/candidates/edges_v2d.csv
.venv/bin/python scripts/make_group_split.py --offline --base-split results/phase1_run3/raw/splits/v1 --edges results/phase1_run3/candidates/edges_v2d.csv --swap-exclusions results/phase1_run3/raw/leakage/swap_exclusions_recomputed.csv --out results/phase1_run3/candidates/v2d --force --expected-fingerprint d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1
.venv/bin/python scripts/build_strict_val_subset.py --split-dir results/phase1_run3/candidates/v2d --embeddings results/phase1_run3/raw/leakage/embeddings.npy --index results/phase1_run3/raw/leakage/embeddings_index.csv --threshold 0.95
.venv/bin/python -I results/phase1_run3/analysis/tools/compare_v2b_v2d.py
```

Tests: 100/100 lokal bestanden. Die manuellen CSV-Dateien, Lauf 2 und die Rohdaten von Lauf 3 sind
nachweislich unverändert (SHA-256 bzw. Änderungszeit geprüft).
