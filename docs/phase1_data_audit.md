# Phase 1 – Daten-Audit (Duplikate, Split, Leakage-Risiken)

Stand: 2026-11-08. Abschnitt 1 enthält die Zahlen des **ersten Kaggle-Laufs** (Code v0.1). Die übrigen
Tabellen sind mit dem **zweiten Lauf** (Verifikationslauf, Code v0.2) gefüllt. Details, Split-Varianten
und offene Entscheidungen stehen in [`phase1_report.md`](phase1_report.md). Es gibt hier keine geschätzten
oder erfundenen Werte.

## 1. Ergebnisse des ersten Kaggle-Laufs (v0.1)

| Prüfung | Ergebnis |
|---|---|
| Umgebung | Python 3.13.16, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, timm 1.0.30, 2× Tesla T4 |
| Daten | 4.750 Trainingsbilder, 12 Klassen |
| Basis-Split v1 | 3.800 / 950, Fingerprint `e4d01c843ef6e4cee0aa60af8075deb560cf15a559880333af05a4eb7b2c0328` |
| Exakte Duplikate Train/Val (Datei / Pixel) | 0 / 0 |
| Near-Duplicate-Paare Train/Val (dHash ≤ 4) | 14 Paare, 13 betroffene Val-Bilder |
| davon mit unterschiedlichem Label | 3 Paare |
| Duplikatgruppen (> 1 Bild, inkl. innerhalb Train bzw. Val) | 49 Gruppen, 108 Bilder |
| Unit-Tests | 51/52. `test_resolve_missing_raises` schlug fehl, weil auf Kaggle echte Daten gefunden wurden (Testisolierung, kein Fehler der Erkennung) |
| GPU-Smoke-Test | lief durch (60/60 Bilder, 2 Epochen, CUDA AMP). **Nicht wissenschaftlich verwertbar** |

## 2. Bewertung und Maßnahmen

### 2.1 Mögliche False Positives der Duplikatprüfung

dHash vergleicht nur ein 9×8-Graustufen-Thumbnail. Bei Keimlingsbildern dominiert oft die Erde. Zwei
verschiedene kleine Pflanzen auf ähnlichem Untergrund können deshalb ähnliche Hashes haben. Drei
Treffer mit unterschiedlichem Label sind entweder:

- **(a) Falsch-Positive** der Hash-Methode (verschiedene Pflanzen), oder
- **(b) echte Duplikate mit widersprüchlichem Label** (Label-Rauschen im Datensatz), oder
- **(c) Aufnahmen derselben Stelle**, auf der unterschiedliche Pflanzen wachsen (z. B. Unkraut neben der
  Kulturpflanze).

Ohne Sichtprüfung lässt sich das nicht entscheiden. Deshalb gibt es jetzt eine **zweite Prüfstufe**
(`scripts/review_duplicates.py`):

- Jedes Paar wird nach der besten Rotation/Spiegelung ausgerichtet und auf 64×64 verglichen
  (Korrelation `ncc`, mittlere Abweichung `mae`, Differenzbild).
- Daraus folgt ein `auto_verdict` als Orientierung. Die Schwellen sind nicht kalibriert.
- Die drei Label-Konflikt-Paare erscheinen zusätzlich auf einem eigenen Bogen `label_conflicts.png` mit
  Originalgröße, Dateiname und Größe.
- `threshold_sensitivity.csv` zeigt, wie viele Train/Val-Paare bei Schwellen 0–12 entstehen. Daran
  lässt sich ablesen, ob die Schwelle 4 an einer „Kante“ liegt.

**Es werden keine Labels geändert und keine Bilder entfernt.** Bestätigte Label-Konflikte werden im Report
als mögliches Label-Rauschen dokumentiert. Ob man sie später gesondert behandelt (z. B. eine Sensitivitäts-
analyse ohne diese Bilder), ist eine eigene Entscheidung und gehört nicht zu Phase 1.

Lauf 2 mit symmetrischer Suche: **14 Label-Konflikt-Paare**, 3 davon über Train/Val verteilt. Die
vollständige Liste steht in `results/phase1_run2/analysis/duplicate_review_table.csv` (Prioritäten 1 und 2).

| Label-Konflikt-Paare | auto_verdict | Sichtprüfung (vorläufig) | Entscheidung |
|---|---|---|---|
| 11 Paare | likely_false_positive (ncc 0,20–0,59) | verschiedene Pflanzen; Treffer durch Kistenrahmen/Barcode | Vorschlag `not_duplicate`, Labels behalten – **deine Freigabe ausstehend** |
| 3 Paare | uncertain (ncc 0,66–0,77) | verschiedene Pflanzen; in Originalgröße nachprüfen | Vorschlag `not_duplicate`, Labels behalten – **deine Freigabe ausstehend** |

Die frühere Fassung zählte 14 Train/Val-Paare und 3 Konflikte, weil die Suche nur in eine Richtung lief.
Seit v0.2 ist sie symmetrisch: 17 Paare, 13 Val-Bilder. Die 14 Konflikte enthalten zusätzlich die Paare
innerhalb von Train bzw. Val.

### 2.2 Gruppenbewusster Split v2

Ein gruppenbewusster Split ist gerechtfertigt: 13 Val-Bilder (1,4 % des Val-Sets) haben einen
Near-Duplicate-Kandidaten im Training.

- **Policy (konservativ):** Jedes Kandidatenpaar wird gruppiert, außer es ist bei der Sichtprüfung als
  `not_duplicate` markiert. Begründung: Ein gruppiertes Falsch-Positiv verschiebt nur ein Bild und
  kostet nichts. Ein übersehenes echtes Duplikat ist ein Leck.
- **Verfahren:** minimale Reparatur von v1 (`src/plant_seedlings/data/group_split.py`):
  1. Kreuzende Gruppen wandern vollständig auf die Seite ihrer Mehrheit (bei Gleichstand ins Training).
  2. Für jedes verschobene Bild wird ein gruppenfreies Bild derselben Klasse mit festem Seed (42) in die
     Gegenrichtung getauscht.
- **Garantien** (im Code geprüft und getestet): Keine Gruppe kreuzt den Split, Train/Val-Größe und alle
  Klassenzahlen sind exakt wie in v1, und jede Änderung steht in `split_changes.csv`.
- **Alternative**, verworfen: v2 komplett neu mit `StratifiedGroupKFold` ziehen. Das ändert fast alle
  Zuordnungen, ist mit v1 nicht vergleichbar und hält die Klassenzahlen nur ungefähr.

| Vergleich v1 → v2 | Wert |
|---|---|
| kreuzende Gruppen vorher / nachher | 13 / 0 |
| Bilder mit Seitenwechsel (Gruppenmitglieder + Ausgleichstausch) | 30 (17 + 13) |
| Train / Val | 3.800 / 950, Klassenzahlen identisch zu v1 |
| Fingerprint v2 (Kaggle, lokal bit-genau reproduziert) | `521837d12dd10f1dcb7189ab99721593af410d1d579d8a77f35502b0c3bf9987` |
| Duplikat-Check auf v2 (Train/Val-Kandidaten) | 0 |
| Empfohlene Variante v2b (Tausch ohne Bilder mit cos ≥ 0,95 zu einem anderen Bild) | `45b8289feb3fff33ce94a3799958392c189815668088c473ff0a3a2641b4ffc7`, noch nicht gepinnt |

**Nachtrag Lauf 2:** Der zufällige Ausgleichstausch hat in v2 zwei auffällig ähnliche Chickweed-Bilder ins
Val-Set gebracht (cos 0,981 bzw. 0,957 zu einem Train-Bild). Deshalb gibt es jetzt eine eingefrorene
Ausschlussliste `configs/swap_exclusions.csv` für den Tausch. Sie wird beim Pin geschrieben und von
`scripts/build_swap_exclusions.py` erzeugt.

Damit v2 später reproduzierbar bleibt, unabhängig von PIL-Versionen, die die Hashes minimal verändern
könnten, wird die geprüfte Paarliste als `configs/duplicate_pairs.csv` eingefroren. v2 ist danach eine
reine Funktion von v1 und dieser Datei.

## 3. Weitere Leakage-Risiken

### 3.1 Mehrfachaufnahmen derselben Pflanze (größtes Restrisiko)

Laut Datensatz-Paper (Giselsson et al., 2017, arXiv:1711.05458):

- Der Datensatz enthält etwa **960 einzelne Pflanzen** aus 12 Arten.
- Jede Styroporbox (eine Art pro Box) wurde über rund 20 Tage **alle 2–3 Tage erneut fotografiert**.
- Laut Datensatz-Webseite wurde die Version V1 für den Kaggle-Wettbewerb verwendet.
- Pflanzen-IDs sind nicht dokumentiert, nur Box-IDs als Ordnernamen im Originaldatensatz. Ob die
  Kaggle-Dateinamen irgendetwas davon enthalten, prüft `check_leakage.py`.

Grobe eigene Rechnung, unter der Annahme, dass alle 5.544 Kaggle-Bilder (4.750 Train + 794 Test) aus
diesen ~960 Pflanzen stammen: rund 5–6 Bilder pro Pflanze. Bei einem zufälligen Split auf Bildebene
landen Aufnahmen derselben Pflanze dann sehr wahrscheinlich in Train **und** Val. Die Val-Werte messen
damit teilweise das **Wiedererkennen einer Pflanze** und nicht nur die Generalisierung auf neue Pflanzen.

Diese Aufnahmen sind keine Pixel-Duplikate (die Pflanze ist gewachsen), deshalb findet dHash sie nicht.
`scripts/check_leakage.py` liefert dazu Diagnosen:

- **Embedding-Nachbarn** mit einem vortrainierten, eingefrorenen DINOv2-ViT-S/14. Das ist ein
  selbstüberwachtes Modell, das gut für Instanz-Ähnlichkeit ist. Für jedes Val-Bild wird das
  ähnlichste Trainingsbild bestimmt. Die Verteilung wird mit der Ähnlichkeit von Trainingsbildern
  untereinander verglichen.
- Bildbögen der ähnlichsten Val/Train-Paare, die **nicht** schon Duplikatkandidaten sind, zur
  Sichtprüfung („dieselbe Pflanze?“).
- Zusammenhangskomponenten im k-NN-Graphen bei Kosinus ≥ 0,85/0,90/0,95: Wie viele solcher
  „Cluster“ kreuzen den Split?

**Grenzen:** Hohe Ähnlichkeit passt zu „gleiche Pflanze“, ist aber kein Beweis. Junge Keimlinge einer Art
auf ähnlicher Erde sehen sich ähnlich. Niedrige Ähnlichkeit schließt dieselbe Pflanze nicht aus, weil sich
eine Pflanze zwischen zwei Aufnahmen stark verändern kann. **Das Risiko ist daher nicht automatisch
ausschließbar und nicht exakt quantifizierbar.** Der Split wird deshalb nicht automatisch nach
Embeddings umgebaut.

Optionen nach Sichtprüfung der Bögen (Entscheidung mit dem Betreuer, nicht Teil von Phase 1):

1. v2 beibehalten und das Risiko im Report als Limitation benennen. Bei Modellvergleichen gilt das
   Risiko für alle Modelle gleich: Die Rangfolge bleibt vergleichbar, die Absolutwerte sind
   wahrscheinlich optimistisch.
2. Einen zusätzlichen, strengeren Split (Embedding-Cluster gruppiert) als Robustheitsprüfung für die
   finalen Modelle verwenden.
3. Das Kaggle-Testset (anderer Zufallsschnitt der Organisatoren, Labels nur über Submission) als
   unabhängige Zweitmessung heranziehen. Ob es pflanzendisjunkt zum Training ist, ist **nicht** bekannt.

### 3.2 Übersicht

| Risiko | Prüfung | Status | Restrisiko |
|---|---|---|---|
| Byte-/Pixelidentische Bilder in Train und Val | MD5 Datei/Pixel | 0 gefunden (v0.1) | keins |
| Nahezu identische Bilder (skaliert, rotiert, gespiegelt) | dHash + 2. Prüfstufe, Gruppen-Split v2 | v2 hält Gruppen zusammen | Ausschnitte/Zoom werden nicht erkannt |
| Dieselbe Pflanze, andere Aufnahme | Embedding-Nachbarn (Diagnose) | Val→Train-Ähnlichkeit wie Train→Train; 8 der Top-48 wahrscheinliche Wiederholungsaufnahmen, 13 unklar | **nicht ausschließbar** ohne Pflanzen-IDs; strikte Val-Teilmenge als Zusatzauswertung |
| Label-Rauschen (Duplikate mit verschiedenen Labels) | 2. Prüfstufe + Sichtprüfung | 14 Konfliktpaare, alle sichtbar verschiedene Pflanzen | kein Hinweis auf Fehllabel; nichts geändert |
| Metadaten/Dateinamen mit Box- oder Zeitinformation | `filename_patterns`, PNG/EXIF | 9-stelliges Hex, keine PNG-Metadaten | keins gefunden |
| Shortcut über Originalbildgröße | Entscheidungsbaum nur auf (Breite, Höhe), fit auf Train | Accuracy 0,193 vs. 0,138 Mehrheitsklasse | schwacher Confounder |
| Kisten-Etikett / Barcode im Bild | Sichtprüfung der Bögen | Etiketten oft sichtbar, eine Art pro Kiste | möglicher Shortcut in allen Splits; erst mit Modellen prüfbar (Phase 6) |
| Modellauswahl auf dem Val-Set (Early Stopping) | Protokoll | bekannt | Val-Werte leicht optimistisch; im Report angeben |
| Normalisierung | feste ImageNet-Statistik | kein Leck | – |
| Sampler-/Klassengewichte (Phase 4) | müssen nur aus dem Train-Split berechnet werden | Regel für Phase 4 | – |

## 4. Abschluss-Verifikation Phase 1 (Checkliste)

Wird von `scripts/phase1_verification.py` automatisch als PASS / FAIL / PENDING ausgegeben.

- [x] Basis-Split v1 reproduziert `e4d01c84…0328` (Lauf 2)
- [x] v2: keine kreuzende Gruppe, Größen und Klassenzahlen = v1 (Lauf 2)
- [x] Duplikat-Check auf v2: 0 Train/Val-Kandidaten (Lauf 2)
- [x] Label-Konflikt-Paare in Originalauflösung manuell geprüft (Lauf 3): alle 14 bloße Ähnlichkeit, Labels `keep`
- [x] Leakage-Diagnosen erzeugt (Embeddings, Metadaten, Größen-Shortcut) (Lauf 2)
- [x] Unit-Tests auf Kaggle: Lauf 3 99/100 bestanden, 1 übersprungen. Seit v0.3.0 lokal und aus dem Paket 120/120, nichts übersprungen
- [x] GPU-Smoke-Test auf v2 (CUDA, nur Pipeline-Check) (Lauf 2)
- [x] v2-Fingerprint `d98495d8…5fd1` (v2d), `configs/duplicate_pairs.csv`, `configs/swap_exclusions.csv` und
      `configs/val_strict_subset.csv` (896/950) gepinnt (2026-11-08, nach deiner Freigabe)
- [ ] Kaggle-Final-Lauf bestätigt den Fingerprint und meldet OVERALL PASS. **Phase 1 bleibt bis dahin offen.**

Der finale Stand ist in [phase1_report.md](phase1_report.md), Abschnitt 0, dokumentiert.

## Quellen

- T. M. Giselsson et al., *A Public Image Database for Benchmark of Plant Seedling Classification
  Algorithms*, arXiv:1711.05458, 2017. https://arxiv.org/abs/1711.05458
- Aarhus University, Plant Seedlings Dataset. https://vision.eng.au.dk/plant-seedlings-dataset/
