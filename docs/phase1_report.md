# Phase 1 – Ergebnisbericht, Leakage-Audit und offene Entscheidungen

Abschnitte 1–8: Stand 2026-11-08, Code v0.2. Grundlage ist der **zweite Kaggle-Lauf** (`results/phase1_run2/phase1_results.zip`,
2× Tesla T4). Alle Zahlen stammen aus diesem Lauf oder sind lokal und offline aus seinen CSV- und
`.npy`-Dateien nachgerechnet. Die lokale Nachrechnung nutzt keine Bilddaten, und `hashes.pkl` wird nicht
geladen. Die Sichtbefunde stammen aus den Kontaktabzügen des Laufs und sind als **vorläufig** markiert.

**Status (Stand 2026-11-08, Code v0.3.0): Review freigegeben, Split v2d gepinnt. Phase 1 bleibt offen,
bis der Kaggle-Final-Lauf erfolgreich war.** Erledigt sind die manuelle Review in Originalauflösung
(Lauf 3) und der Pin. Es fehlt nur noch der Final-Lauf, der den Fingerprint auf Kaggle bestätigt.

Bis dahin wurde **kein Modell trainiert**. Es gibt nur den Pipeline-Smoke-Test.

Abschnitt 0 beschreibt den finalen Stand. Die Abschnitte 1–8 dokumentieren den Weg dorthin (Lauf 2,
Varianten v2/v2b/v2c) und bleiben als Nachweis unverändert.

---

## 0. Finaler Split v2d (gepinnt)

### 0.1 Konfiguration

| | |
|---|---|
| **Fingerprint v2d** | **`d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1`** |
| Basis-Split v1 | `e4d01c843ef6e4cee0aa60af8075deb560cf15a559880333af05a4eb7b2c0328` (stratifiziert 80/20, Seed 42) |
| Verfahren | minimale Reparatur von v1 (`make_group_split.py`, Seed 42): kreuzende Gruppen auf ihre Mehrheitsseite, Ausgleich durch Tausch innerhalb derselben Klasse |
| Kantenliste | `configs/duplicate_pairs.csv`: 76 Paare, davon 61 aktiv. Digest `560e3e705f013c92303df3ed1bbff3dea2f085201a7cf28191d9406f5f4c3dd3` |
| Tausch-Ausschlüsse | `configs/swap_exclusions.csv`: 419 Bilder mit einem Partner bei cos ≥ 0,95. Digest `d77d2dc4…b6b77d` |
| Größen | 3.800 Train / 950 Val, alle 4.750 Bilder, Labels unverändert, Val-Anteil je Klasse 19,9–20,2 % (= v1) |
| Gruppen | 53 Gruppen mit 112 Bildern, größte 6, keine Gruppe mit zwei Klassen, 0 kreuzende Gruppen |
| Gepinnt in | `configs/base.yaml` (`expected_split_fingerprint`), `configs/split_pin.json`, `splits/v2_grouped/`, Notebook (`EXPECTED_V2_FINGERPRINT`) |

Jeder Trainingslauf lädt `splits/v2_grouped` und bricht ab, wenn der Fingerprint abweicht
(`require_existing_split: true`). Der Split ist lokal byte-identisch reproduziert, auch allein aus dem
Code-Paket und den gepinnten Dateien. Kaggle-Testbilder werden nicht verwendet.

### 0.2 Die 44 manuellen Entscheidungen (Originalauflösung, Lauf 3)

Details: `results/phase1_run3/analysis/phase1_final_review_report.md` und `decisions_44.csv`.

| Kategorie | Anzahl | Paare | Wirkung im Split |
|---|---|---|---|
| bestätigtes Duplikat | 13 | 10 Common-Chickweed-Paare (D25–D50), E08, E10, E15 | gruppiert (Kante `duplicate`) |
| wahrscheinliche Wiederholungsaufnahme | 5 | E03, E05, E12, E14 (Cranesbill), X01 (Loose Silky-bent) | gruppiert (Kante `same_scene`) |
| bloße visuelle Ähnlichkeit | 23 | 14 Labelkonflikt-Paare, D59, 8 E-Paare | keine Kante (`not_duplicate` bzw. keine) |
| unklar | 3 | D61, D62, D64 | konservativ gruppiert (`unsure`) |

- **Labels:** 28 × `keep`. Kein Labelkonflikt wurde bestätigt, und es wurde keine Fehlklassifikation
  gefunden. Kein Label wurde geändert.
- **Was v2b noch falsch machte:** In v2b lagen 3 bestätigte Duplikate (E08, E10, E15) und 4
  Wiederholungsaufnahmen (E03, E05, E12, E14) über Train/Val verteilt. dHash hatte sie nicht erkannt;
  gefunden wurden sie erst über DINOv2.
- **Was sich gegenüber v2b geändert hat:** 38 Bilder.
  - 7 wandern zu ihrem Partner.
  - 4 kehren auf ihre v1-Seite zurück, weil die Kanten aus D09, D10/D11, D55 und D59 entfernt wurden.
  - 27 sind Ausgleichstausche innerhalb derselben Klasse. 18 davon betreffen Chickweed; das liegt am
    gemeinsamen Zufallsgenerator der Tausche und ist für Leakage neutral.
- **Kontrafaktische Prüfung:** 13 Entscheidungen ändern den Split, 10 nur die Kantenliste
  (`decision_effects.csv`).

### 0.3 Leakage-Verifikation

| Prüfung | v2b | **v2d** |
|---|---|---|
| bestätigte Duplikate über Train/Val | 3 | **0** |
| bestätigte Wiederholungsaufnahmen über Train/Val | 4 | **0** |
| unklare Paare über Train/Val | 0 | 0 |
| dHash-Kandidaten über Train/Val | 0 | 5, alle manuell als `not_duplicate` geprüft (D09, D10, D11, D55, D59) |
| Val-Bilder mit Train-Nachbar bei cos ≥ 0,95 | 61 | 54 |

Die Verifikation (`scripts/phase1_verification.py --reviewed-pairs configs/duplicate_pairs.csv`) prüft:

- **Duplikat-Check v2:** Ein dHash-Paar, das Train/Val kreuzt, ist nur erlaubt, wenn **genau dieses**
  ungeordnete Bildpaar in der gepinnten Liste als `not_duplicate` steht. Es gibt keinen
  Ähnlichkeitsschwellenwert, und byte- oder pixelidentische Paare sind nie ausgenommen.
- **Gruppierte Paare:** Alle 61 übrigen Paare (Duplikat, Wiederholung, unklar, ungeprüft) müssen in
  `splits/v2_grouped` auf derselben Seite liegen.
- **Labelkonflikte:** PASS, sobald alle Konfliktpaare ein manuelles Verdikt haben.

Die lokale Simulation des Final-Laufs aus dem Code-Paket ergibt OVERALL PASS (Smoke-Training nicht
ausgeführt, siehe Abschnitt 0.6). Die Bestätigung auf Kaggle steht aus.

### 0.4 Strikte Validierungs-Teilmenge (vorab registriert)

`configs/val_strict_subset.csv`: **896 von 950** Val-Bildern haben keinen Train-Nachbarn mit DINOv2-Kosinus
≥ 0,95. Digest `42b321856bc45b0188917c497f19d6d87dbdd1ea7d952c916d31e45bfd7a884a`. Die Schwelle 0,95 wurde
vor jeder Modellauswertung festgelegt. Je Klasse (strikt / Val):

| Klasse | strikt / Val | Klasse | strikt / Val |
|---|---|---|---|
| Black-grass | 49 / 53 | Loose Silky-bent | 113 / 131 |
| Charlock | 78 / 78 | Maize | 44 / 44 |
| Cleavers | 57 / 58 | Scentless Mayweed | 103 / 103 |
| Common Chickweed | 114 / 122 | Shepherds Purse | 42 / 46 |
| Common wheat | 43 / 44 | Small-flowered Cranesbill | 92 / 99 |
| Fat Hen | 90 / 95 | Sugar beet | 71 / 77 |

Jedes Modell wird auf der vollen Val-Menge **und** auf der strikten Teilmenge berichtet. Die strikte
Teilmenge schließt alle 54 Val-Bilder mit cos ≥ 0,95 aus, also auch alle bekannten, nicht bestätigten
Restverdachtsfälle.

### 0.5 Verbleibende wissenschaftliche Einschränkungen

1. **Keine Pflanzen-IDs.** Der Datensatz enthält rund 960 Pflanzen, die wiederholt fotografiert wurden.
   Wiederholungsaufnahmen unterhalb von cos 0,95 sind nicht erkennbar. Absolute Accuracy-Werte können
   deshalb optimistisch sein; der Modellvergleich auf demselben Split ist davon nicht betroffen.
2. **17 Paare sind nur vorgeprüft.** Diese Val/Train-Paare (7 „wahrscheinliche Wiederholung“, 10 unklar)
   wurden nur auf 290-px-Ausschnitten angesehen, nicht in Originalgröße, und sind deshalb nicht gruppiert.
   Ihr Effekt auf die Val-Accuracy beträgt höchstens 1,8 Prozentpunkte; alle 54 Bilder mit cos ≥ 0,95
   zusammen höchstens 5,7 Prozentpunkte. Am stärksten betroffen ist Loose Silky-bent (18 von 131 Val-Bildern).
3. **40 Kandidatenpaare der Prioritäten 4–5** sind nicht in Originalgröße geprüft. Sie bleiben gruppiert
   (konservativ) und verursachen kein Leakage.
4. **Schwellen sind Konventionen.** dHash ≤ 4 und cos 0,95 sind festgelegt und begründet, aber nicht
   optimal im statistischen Sinn.
5. **Shortcuts.** Möglich sind Etiketten und Barcodes (z. B. `Black-grass/93f68d1a9` zeigt fast nur
   Rahmen und Etikett) sowie die Bildgröße (0,193 Accuracy allein aus der Größe gegenüber 0,138 für die
   Mehrheitsklasse). Das wird in Phase 2 per Grad-CAM bzw. Größen-Kontrolle geprüft.
6. **Byte-identische Bilder in Train** (Common wheat dreifach, Sugar beet doppelt) bleiben erhalten. Sie
   erhöhen das Gewicht dieser Bilder im Training, beeinflussen die Validierung aber nicht.
7. **Labelfehler** sind nur für die geprüften Paare ausgeschlossen, nicht für den gesamten Datensatz.
8. **Kaggle-Testset:** Auch dort ist nicht belegt, dass es keine Pflanzen aus dem Trainingsset enthält.
   Es dient nur als Zweitmessung der finalen Modelle.

### 0.6 Nachweise

- **Tests:** lokal 120/120, ohne übersprungene Tests. Aus dem entpackten Code-Paket mit simuliertem
  Kaggle-Mount ebenfalls 120/120, ohne übersprungene Tests, mit nachweislich geladenem Paket-Code.
- **Testisolation:** Synthetische Tests nutzen `tests/configs/synthetic_smoke.yaml`; nur dort ist der
  Fingerprint `null`.
- **Wächter:** Ein Sitzungs-Wächter in `tests/conftest.py` lässt den Testlauf fehlschlagen, sobald ein Test
  `configs/` oder `splits/` verändert. Gegenprobe: Ein absichtlich manipulierender Test wird erkannt.
- **Regressionstest:** `tests/test_production_config.py` prüft, dass die Produktionskonfiguration den
  freigegebenen Fingerprint enthält. Ein falscher Fingerprint und ein veränderter Split (auch mit
  angepasstem Manifest) werden im echten Validierungsweg abgelehnt.
- **Simulation der Final-Pipeline:** mit dem Code-Paket und den Daten aus Lauf 3, ohne Training.
  - Notebook-Zellen 1–2: `mode: FINAL (pinned split)`.
  - v2 byte-identisch zum gepinnten Split; strikte Teilmenge 896 = 896.
  - Verifikation OVERALL PASS.
  - Nachgebildet wurden nur die bildabhängige v2-Duplikatprüfung (aus den nachweislich identischen
    Kandidatenpaaren) und die Smoke-Metriken.

---

## 1. Zusammenfassung

| Prüfung (Lauf 2) | Ergebnis |
|---|---|
| Umgebung | 2× Tesla T4, torch 2.11.0+cu130, torchvision 0.26.0+cu130, timm 1.0.30 – PASS |
| Daten | 4.750 Bilder, 12 Klassen, Klassennamen wie erwartet – PASS |
| Basis-Split v1 | `e4d01c84…0328` reproduziert – PASS |
| Duplikat-Check v1 (Referenz) | 0 exakte Paare, 17 Near-Duplicate-Paare Train/Val (13 Val-Bilder, 3 mit Label-Konflikt) |
| Duplikat-Review | 68 Kandidatenpaare: 37 likely_duplicate, 18 likely_false_positive, 9 uncertain, 4 identical. Daraus 50 Gruppen mit 116 Bildern, größte Gruppe 12 |
| Split v2 | 13 → 0 kreuzende Gruppen, 3.800 / 950, Klassenzahlen = v1, 30 Bilder gewechselt – PASS |
| Duplikat-Check v2 | 0 Train/Val-Kandidaten – PASS |
| v2-Fingerprint | `521837d12dd10f1dcb7189ab99721593af410d1d579d8a77f35502b0c3bf9987`, lokal bit-genau reproduziert, noch **nicht gepinnt** |
| DINOv2-Diagnose | 632 / 950 Val-Bilder mit Train-Nachbar bei cos ≥ 0,90, 63 bei cos ≥ 0,95 (Einordnung in Abschnitt 3.2) |
| Größen-Shortcut | Accuracy 0,193 nur aus der Bildgröße vs. 0,138 Mehrheitsklasse |
| Unit-Tests auf Kaggle | 77/78. Der eine Fehlschlag war ein Testfehler und ist behoben (Abschnitt 2) |
| GPU-Smoke-Test | cuda:0, v2-Split, 2 Epochen – PASS (**kein Ergebnis**) |

## 2. Behobene Fehler

| Fehler | Ursache | Behebung |
|---|---|---|
| `test_e2e_smoke::test_phase1_pipeline_with_planted_duplicates` schlug auf Kaggle fehl (`assert 'PASS' == 'FAIL'`, Zeile 148) | Der Test erwartete fest `GPU available == FAIL`, also einen Rechner ohne GPU. Auf Kaggle ist eine GPU da, und die Prüfung meldet korrekt PASS. Die Produktionslogik war richtig. | Der Test leitet die Erwartung jetzt aus der `environment_check.json` des Laufs ab. Die Verifikationslogik liegt in `src/plant_seedlings/verification.py`. Neu ist `tests/test_verification.py`: Es mockt `torch.cuda` und deckt drei Szenarien ab: Kaggle-T4, Laptop ohne CUDA, und GPU vorhanden, aber Smoke-Test auf CPU. |
| `threshold_sensitivity.csv` meldete bei Hamming 4 nur 14 Train/Val-Paare, der Duplikat-Check 17 | Die Sensitivitätstabelle verglich nur die Varianten der Val-Bilder gegen die Originale der Train-Bilder, also nur eine Richtung. Die Detektion selbst ist symmetrisch. | Die Tabelle nimmt jetzt das Minimum über beide Richtungen. Ein Test sichert die Gleichheit mit dem Duplikat-Check für die Schwellen 0, 4 und 8. Die Datei aus Lauf 2 ist noch die alte Version. |
| Der Ausgleichstausch in v2 hat zwei auffällige Paare **erzeugt** | Der Tausch wählt zufällig aus allen gruppenfreien Bildern derselben Klasse. So kamen `Common Chickweed/10c956c81.png` (cos 0,981 zum Train-Bild `b0b543038`) und `7c933aa92.png` (cos 0,957) von Train nach Val. | `repair_split(..., swap_exclusions=...)` und `make_group_split.py --swap-exclusions`. Die Ausschlussliste stammt aus `build_swap_exclusions.py`. Daraus ergibt sich Variante **v2b** (Abschnitt 4). |

## 3. Daten-Leakage-Audit

### 3.1 Duplikatkandidaten (68 Paare)

Die priorisierte Review-Tabelle liegt in `results/phase1_run2/analysis/duplicate_review_table.csv`. Sie hat
je eine leere Spalte `manual_verdict`, `manual_label_action` und `notes` für deine Entscheidung.

| Priorität | Inhalt | Paare | Vorschlag |
|---|---|---|---|
| 1 | Label-Konflikt **und** über Train/Val verteilt (in v1) | 3 | `not_duplicate`, Labels behalten |
| 2 | weitere Label-Konflikte | 11 | `not_duplicate`, Labels behalten |
| 3 | gleiche Klasse, über Train/Val verteilt | 14 | 10× `duplicate` (Chickweed), 4× `unsure` (Loose Silky-bent, bleibt gruppiert) |
| 4 | `uncertain`, gleiche Klasse, gleiche Seite | 6 | 3× `duplicate` (Chickweed), 3× `same_scene` |
| 5 | Rest: identical, likely_duplicate bzw. likely_false_positive innerhalb einer Seite | 34 | 31× `duplicate`, 3× `same_scene` |

Bedeutung der Verdikte (`MANUAL_VERDICTS`):

- `duplicate`: gleiches Foto, Re-Crop oder gleiche Pflanze.
- `same_scene`: verschiedene Pflanzen, aber gleiche Kiste oder mögliche Wiederholungsaufnahme. Bleibt gruppiert.
- `unsure`: bleibt gruppiert.
- `not_duplicate`: Nur dieses Verdikt entfernt die Kante aus der Gruppierung.

**Label-Konflikte (14 Paare)**

- Black-grass ↔ Loose Silky-bent: 11 Paare.
- Common wheat ↔ Loose Silky-bent: 3 Paare.
- Black-grass ↔ Common wheat: 1 Paar.
- Black-grass ↔ Small-flowered Cranesbill: 1 Paar.
- Common wheat ↔ Fat Hen: 1 Paar.

Alle 14 sind auf `label_conflicts.png` gesichtet. Jedes Paar zeigt **sichtbar verschiedene Pflanzen**. Der
dHash-Treffer kommt vom Kistenrahmen und vom Barcode-Streifen, die bei kleinen Pflanzen das 9×8-Thumbnail
dominieren. Die Pixelkorrelation bestätigt das: ncc 0,20–0,59 bei den 11 `likely_false_positive`-Paaren,
0,66–0,77 bei den drei `uncertain`-Paaren.

- Die drei `uncertain`-Paare solltest du in Originalgröße noch einmal prüfen:
  - `Black-grass/2aa60045d` ~ `Loose Silky-bent/95b1c779f` (ncc 0,77)
  - `Black-grass/f47390401` ~ `Common wheat/7d87648c2` (ncc 0,68)
  - `Common wheat/926be1c1b` ~ `Loose Silky-bent/e616fd2f3` (ncc 0,66)
- **Kein Hinweis auf Fehllabel.** Es wird keine Labeländerung vorgeschlagen.

**Echte Duplikate**

- 36 Common-Chickweed-Paare und 1 Small-flowered-Cranesbill-Paar: ncc 0,957–1,0, mae ≤ 0,013, kleine
  Bilder (97–226 px). Es handelt sich um das gleiche Foto oder einen leicht verschobenen Ausschnitt.
- 10 davon lagen in v1 über Train/Val verteilt. Der gruppenbewusste Split war also notwendig.
- 4 byte-identische Dateien liegen alle in Train:
  - Common wheat `629176d9d` / `78e98a1ea` / `91f32c678` (dreifach),
  - Sugar beet `4fd1fe7ac` / `9af73f331`.
  - Das ist kein Leck, gibt diesen Bildern aber mehrfaches Gewicht im Training.

**Gruppenverkettung.** Die 12er-Gruppe um `Black-grass/675a6956e` besteht aus 5 Black-grass- und
7 Loose-Silky-bent-Bildern. Sie entsteht nur über Barcode-Falschtreffer am Knoten `Loose Silky-bent/5684aa726`.
Die Verkettung hat aber einen Nutzen: `Loose Silky-bent/1c0f5cdf6` (Val) und `30512e18a` (Train) zeigen
offenbar dieselbe Szene (cos 0,891), sind aber nur über diesen Knoten verbunden. Entfernt man nur die
14 Label-Konflikt-Kanten, bleibt die Loose-Silky-bent-Teilgruppe mit 7 Bildern zusammen, und beide Bilder
liegen weiter auf derselben Seite (nachgerechnet, Variante v2c in Abschnitt 4).

### 3.2 Mehrfachaufnahmen derselben Pflanze (DINOv2 ViT-S/14, eingefroren)

**Einordnung der 632 / 63.** Der Wert misst vor allem das allgemeine Ähnlichkeitsniveau des Datensatzes und
ist für sich **kein Leck-Indikator**. Entscheidend ist der Vergleich mit Trainingsbildern untereinander:

| Nächster Nachbar | Median | 90 % | 99 % | Anteil ≥ 0,90 | Anteil ≥ 0,95 |
|---|---|---|---|---|---|
| Val → Train | 0,915 | 0,947 | 0,963 | 66,5 % | 6,6 % (63) |
| Train → Train | 0,916 | 0,948 | 0,974 | 67,3 % | 8,1 % |

- Der Abstand zwischen 1. und 2. Nachbarn ist bei Val → Train im Median 0,0067 und bei Train → Train
  0,007. Eindeutige „Partner“ sind also selten.
- Der k-NN-Graph perkoliert bei cos 0,90 (größte Komponente 2.908 Bilder) und bei 0,85 (4.436 Bilder).
- Ein Umgruppieren nach Embedding-Clustern würde deshalb fast den ganzen Datensatz zu einer Gruppe
  verketten. Das ist **nicht sinnvoll** und wurde verworfen.
- Bei cos ≥ 0,95 gibt es 123 Komponenten mit 419 Bildern. 38 davon kreuzen den Split und betreffen 67 Val-Bilder.
- Der nächste Nachbar hat in 86,7 % der Fälle dasselbe Label, bei cos ≥ 0,95 in 92 %.

**Top-48-Paare** (Val → Train, bekannte Duplikatpaare ausgenommen). Die Tabelle liegt in
`results/phase1_run2/analysis/embedding_neighbors_top48.csv` und hat eine leere Spalte `manual_category`.
Die Einstufung ist vorläufig, weil sie auf verkleinerten Kontaktabzügen beruht:

| Kategorie | Anzahl | Beispiele |
|---|---|---|
| 1 bestätigtes Duplikat | 1 | #1 Chickweed `10c956c81`~`b0b543038` (0,981): gleiches Foto, von dHash übersehen |
| 2 wahrscheinliche Wiederholungsaufnahme | 7 | #18, #20, #36 Cranesbill (#36: gleicher weißer Kiesel); #28 Black-grass Kiste 52; #33 Cleavers Kiste 28 (Pflanze gewachsen); #38 Sugar beet; #47 Chickweed |
| 3 nur ähnliche Pflanzen | 29 | meist Erde oder dünne Grashalme; #8, #10, #15 sind Loose Silky-bent ↔ Black-grass, also verschiedene Klassen |
| 4 unklar | 11 | #2, 3, 6, 9, 11, 17, 23, 25, 26, 37, 44 |

Stand nach dem 2. Sichtdurchgang (Kategorien 2 und 4 erneut gesichtet). Wichtigstes Kriterium ist das Kiesmuster
um die Pflanze: Gleicher Kies und gleiche Pflanze bedeuten dasselbe Foto. Gleicher Kies und veränderte Pflanze
bedeuten eine Wiederholungsaufnahme. Anderer Kies bedeutet eine andere Pflanze.

**Wichtig:** Hohe Embedding-Ähnlichkeit ist **kein Beweis** für dieselbe Pflanze. Junge Keimlinge einer Art
auf gleicher Erde sehen sich sehr ähnlich. Umgekehrt kann dieselbe Pflanze nach 2–3 Tagen deutlich anders
aussehen. Laut Datensatz-Paper gibt es etwa 960 Pflanzen in ~5.500 Bildern, die wiederholt fotografiert
wurden. **Mehrfachaufnahmen derselben Pflanze in Train und Val sind deshalb wahrscheinlich, aber ohne
Pflanzen-IDs weder ausschließbar noch exakt quantifizierbar.** Das ist das größte Restrisiko.

### 3.3 Shortcuts

- **Bildgröße.** Ein Entscheidungsbaum nur auf Breite, Höhe, Seitenverhältnis und Fläche erreicht auf Val
  eine Accuracy von 0,193 (Macro-F1 0,116), gegenüber 0,138 für die Mehrheitsklasse. Das ist ein schwaches,
  aber messbares Signal.
  - Mediane Breite je Klasse: Scentless Mayweed 123 px, Common Chickweed 156 px, Black-grass 586 px.
  - Nach dem Resize auf 224 px kann die Bildgröße über Hochskalier-Artefakte (Unschärfe) oder die
    relative Pflanzengröße indirekt sichtbar bleiben. Das ist kein Leck, aber ein Confounder.
- **Kistennummern und Barcodes.** Auf vielen Bildern sind Kisten-Etiketten zu sehen, und sie passen zu
  „eine Art pro Kiste“:
  - Black-grass 49 / 51 / 52, Loose Silky-bent 55 / 56, Common wheat 5 / 8, Sugar beet 10,
    Cleavers 28, Fat Hen 39, Small-flowered Cranesbill 42.
  - Ein Modell kann Etikett, Rahmen oder Barcode statt der Pflanze lernen. Das betrifft Train, Val und den
    Kaggle-Test gleichermaßen und wird daher in den Metriken **nicht** sichtbar.
  - Quantifizieren lässt es sich erst mit trainierten Modellen, etwa über Grad-CAM oder einen Vergleich
    auf Bildern mit und ohne Etikett (Phase 6).
- **Dateinamen und Metadaten.** Alle Dateinamen sind 9-stelliges Hex in Kleinbuchstaben. Kein PNG enthält
  Metadaten (24 Bilder sind RGBA). Es lassen sich weder Kisten- noch Pflanzen-IDs extrahieren.

### 3.4 Restrisiken

| Risiko | Status |
|---|---|
| Exakte und Near-Duplicates über Train/Val | behoben (v2/v2b: 0 Kandidaten) |
| Wiederholungsaufnahmen derselben Pflanze | **bleibt**, nicht ausschließbar. Abgeschwächt durch die strikte Teilmenge (Abschnitt 6) und als Limitation zu benennen |
| Ausschnitte bzw. Zoom derselben Aufnahme, die dHash nicht findet | teilweise. DINOv2 findet einige (Kategorie 2), aber nicht vollständig |
| Kisten-Etikett / Barcode als Shortcut | **bleibt**, betrifft alle Splits und den Kaggle-Test |
| Bildgröße als Confounder | schwach (0,193 vs. 0,138), wird dokumentiert |
| Label-Rauschen | kein Hinweis aus den 14 Konfliktpaaren |
| Modellauswahl auf Val (Early Stopping) | bekannt, Val-Werte leicht optimistisch. Daher zusätzlich eine Kaggle-Submission |

## 4. Split-Varianten

Alle Varianten haben gemeinsam:

- 3.800 / 950 Bilder, Klassenzahlen wie v1, 0 kreuzende Duplikatgruppen.
- Sie werden offline aus den v1-CSVs berechnet (`make_group_split.py --offline`).
- Zwei Läufe ergeben bit-genau denselben Fingerprint.

| | **A: v2 wie Kaggle** | **B: v2b (empfohlen)** | C: v2c |
|---|---|---|---|
| Kanten | alle 68 | alle 68 | 54 (Label-Konflikte `not_duplicate`) |
| Tausch-Ausschlussliste | – | 419 Bilder (cos ≥ 0,95 zu irgendeinem Bild), Digest `d77d2dc4…` | wie B |
| Gruppen / Bilder | 50 / 116 | 50 / 116 | 46 / 99 |
| kreuzend vorher → nachher | 13 → 0 | 13 → 0 | 12 → 0 |
| gewechselte Bilder | 30 (17 Gruppe + 13 Tausch) | 30 (17 + 13) | 26 (14 + 12) |
| Val-Bilder mit Train-NN ≥ 0,95 / ≥ 0,97 / ≥ 0,98 | 63 / 2 / 1 | **61 / 1 / 0** | – |
| Strikte Val-Teilmenge (NN < 0,95) | 887 | **889** | 889 |
| Fingerprint | `521837d12dd10f1dcb7189ab99721593af410d1d579d8a77f35502b0c3bf9987` | `45b8289feb3fff33ce94a3799958392c189815668088c473ff0a3a2641b4ffc7` | `48cde0437caefaf7d96855f312669d3cef63083f9992d85fbb1c4ced3bd875f1` |

Zum Vergleich v1: 71 / 7 / 2.

**Empfehlung B.** B behebt den Tauschfehler und behält die konservative Gruppierung bei. Der Unterschied zu A
ist zahlenmäßig klein, aber B erzeugt keine neuen Verdachtspaare. Nach der Sichtprüfung ist #1
(`10c956c81`~`b0b543038`) dasselbe Foto. A enthält damit ein bestätigtes Duplikat über Train/Val, B nicht.

C entspricht den Sichtbefunden genauer, weil die Label-Konflikt-Kanten Falschtreffer sind. Ein Vorteil
gegenüber B entsteht dadurch nicht: Die Gruppierung eines Falschtreffers kostet nur Verschiebungen innerhalb
einer Klasse.

Trägst du die Verdikte in die Review-Tabelle ein, ändert sich der Kantensatz. Nur das Verdikt
`not_duplicate` ändert ihn, und damit auch den Fingerprint. Das Pin-Skript erzwingt dann eine Neuberechnung.

**Reicht v2b?** Für den **Modellvergleich** ja: Alle Modelle sehen denselben Split, und das Restrisiko trifft
alle gleich. Die Rangfolge bleibt aussagekräftig. Für **absolute** Generalisierungsaussagen reicht kein
bildbasierter Split, weil Pflanzen-IDs fehlen. Darum gibt es zusätzlich die Evaluation in Abschnitt 6
(keine neue Gruppierung).

## 4b. Visuelle Review und Vergleich v2 ↔ v2b

Die Review-Seite liegt lokal unter `results/phase1_run2/analysis/review/index.html`. Sie wird nicht versioniert,
weil sie Bilder der Wettbewerbsdaten enthält. Sie zeigt alle 28 Paare der Prioritäten 1–3 nebeneinander, mit
Differenzbild, Kennzahlen, Befund, Vorschlag und Entscheidungsfeldern; die Entscheidungen lassen sich als CSV
exportieren. Die Bilder sind Ausschnitte (~290 px) aus den Kaggle-Bögen. Originale erzeugt Schritt 7c des
Notebooks (`scripts/render_review_originals.py`).

**Review in Originalauflösung (Lauf 3).** `configs/review_pairs.csv` legt 44 Paare fest (75 verschiedene Bilder):
die 28 D-Paare sind die Duplikatpaare der Prioritäten 1–3 (Nummer = `pair_id` der Review-Tabelle), E01–E15 die 15 noch nicht gesichteten v2b-Paare mit
cos ≥ 0,95 (A = Val, B = Train), X01 ist die Szenenprüfung `1c0f5cdf6`/`30512e18a`. Auf Kaggle kopiert Schritt 7c
jede Quelldatei byte-identisch nach `review_originals/images/` und schreibt SHA-256, Größe und ncc/mae bzw. Kosinus
dieses Laufs ins Manifest. Lokal prüft `scripts/build_review_page.py`:

- dieselbe Paarliste (Digest),
- je Paar genau ein Bild A und ein Bild B aus der festgelegten Quelldatei und Klasse, keine fehlenden oder zusätzlichen Bilder,
- unveränderte Bytes (SHA-256), Bildgrößen wie in Lauf 2,
- ncc/mae (±0,005) und DINOv2-Kosinus (±0,01) wie in Lauf 2,
- optional die Übereinstimmung mit den bereits gesichteten Bogenausschnitten.

Erst bei PASS ist die Seite eine verlässliche Grundlage. Sie exportiert `duplicate_review_table_reviewed.csv` (gleiche
Spalten wie die Review-Tabelle, Verdikte nur für die 28 Paare) und `embedding_pairs_reviewed.csv` (Kategorie je
E-/X-Paar). Labels werden nicht verändert, gepinnt wird erst nach deiner Freigabe.

- **28 Paare:** 10 bestätigte Duplikate (Chickweed, gleiches Foto), 17 bloße visuelle Ähnlichkeit (14 Label-Konflikte,
  3 Loose-Silky-bent-Barcode-Treffer), 1 unklar (Paar 62, mögliche Wiederholungsaufnahme).
- Für die 4 Loose-Silky-bent-Paare lautet der Vorschlag jetzt `unsure` statt `same_scene`, also gruppiert lassen.
  Paar 61 ist die einzige Verbindung zwischen `1c0f5cdf6` und `30512e18a`, die sehr wahrscheinlich dieselbe
  Kistenstelle zeigen.
- **v2 ↔ v2b:** 16 Bilder sind unterschiedlich zugeordnet, nur durch den Ausgleichstausch. v2 enthält ein
  bestätigtes Duplikat über Train/Val (#1), v2b keins.
- In v2b haben 61 Val-Bilder einen Train-Nachbarn bei cos ≥ 0,95:
  - 7 wahrscheinliche Wiederholungsaufnahmen,
  - 10 unklar,
  - 29 bloße Ähnlichkeit,
  - 15 noch nicht gesichtet.
- **Obergrenze** des Effekts auf die Accuracy: 6,4 Prozentpunkte (alle 61 Bilder) bzw. 0,7 Prozentpunkte (nur die
  7 wahrscheinlichen Wiederholungsaufnahmen). Je Klasse ist Loose Silky-bent mit bis zu 15,3 Prozentpunkten
  Recall am stärksten betroffen. Das sind Obergrenzen, keine Schätzungen.

## 5. Erforderliche manuelle Entscheidungen

1. **Review-Tabelle ausfüllen:** `results/phase1_run2/analysis/duplicate_review_table.csv`.
   - Pflicht sind die 28 Paare der Prioritäten 1–3. Das Pin-Skript verweigert sonst den Pin.
   - Besonders wichtig: die drei `uncertain`-Label-Konflikte in Originalgröße.
2. **Labelfrage:** Ist irgendein Bild falsch gelabelt? Vorschlag: nein, für alle 14 Konfliktpaare.
   Labels werden ohnehin nie automatisch geändert.
3. **Split-Variante wählen:** A, B (empfohlen) oder C bzw. das Ergebnis deiner Verdikte.
4. **Strikte Val-Teilmenge** mit der Schwelle cos < 0,95 als zweite, vorab registrierte Auswertung freigeben.
5. **Byte-identische Dateien in Train** (Wheat dreifach, Sugar beet doppelt): behalten und dokumentieren
   (Vorschlag) oder für das Training deduplizieren. Das hat keinen Einfluss auf die Validierung.
6. **Pin freigeben.** Danach folgt ein letzter Kaggle-Lauf im Final-Modus, der den Fingerprint bestätigt.
7. **Optional mit dem Betreuer** abstimmen, ob die Limitation „Wiederholungsaufnahmen“ so akzeptabel ist.

## 6. Evaluationsempfehlung (vorab festgelegt, vor jedem Modelltraining)

1. **Primär:** der gepinnte Split, berichtet mit Accuracy, Macro-F1, Precision und Recall je Klasse und
   Konfusionsmatrix.
2. **Strikte Teilmenge:** dieselben Metriken auf den Val-Bildern ohne Train-Nachbar bei cos ≥ 0,95
   (`configs/val_strict_subset.csv`, **896 von 950 Bildern bei v2d**; 889 bei v2b). Eine große Lücke zwischen voller und
   strikter Val-Menge weist auf Wiedererkennung hin.
3. **Stratifiziert nach Ähnlichkeit** (Phase 6): Accuracy je Bin des nächsten Train-Kosinus, z. B.
   < 0,90, 0,90–0,93, 0,93–0,95, ≥ 0,95.
4. **Drei Seeds** pro Modell, berichtet als Mittelwert ± Standardabweichung. Seed-Effekte sind sonst nicht
   von Modell-Effekten zu trennen.
5. **Kaggle-Testset** nur für die finalen Modelle (wenige Submissions, nicht zur Modellwahl). Das ist eine
   unabhängige Zweitmessung, aber auch dort ist eine Pflanzendisjunktheit nicht belegt.
6. **Limitation im Bericht:** Wiederholungsaufnahmen, Kisten-Etiketten und die Bildgröße werden ausdrücklich
   benannt.

## 7. Ablauf bis zum Pin

*Historisch (Stand Lauf 2).* Ausgeführt wurde der Ablauf mit den Daten aus Lauf 3 und den Dateien unter
`results/phase1_run3/` (Befehle in `results/phase1_run3/analysis/phase1_final_review_report.md`). Gepinnt
ist v2d (Abschnitt 0).

```bash
R=results/phase1_run2; C=$R/candidates
# 1. Verdikte aus der Review-Tabelle übernehmen (nur manual_verdict/notes, keine Labels)
python scripts/apply_review.py --pairs $R/raw/duplicate_review/candidate_pairs.csv \
    --review $R/analysis/duplicate_review_table.csv --out $C/reviewed_pairs.csv
# 2. Split aus den geprüften Paaren berechnen (offline, ohne Bilder)
python scripts/make_group_split.py --offline --base-split $R/raw/splits/v1 --edges $C/reviewed_pairs.csv \
    --swap-exclusions $C/swap_exclusions.csv --out $C/v2_final
python scripts/build_strict_val_subset.py --split-dir $C/v2_final \
    --embeddings $R/raw/leakage/embeddings.npy --index $R/raw/leakage/embeddings_index.csv
# 3. Probelauf, danach erst nach Freigabe mit --apply
python scripts/pin_split.py --split-dir $C/v2_final --edges $C/reviewed_pairs.csv \
    --swap-exclusions $C/swap_exclusions.csv
```

Mit `--apply` schreibt `pin_split.py`:

- `configs/duplicate_pairs.csv`, `configs/swap_exclusions.csv`, `configs/val_strict_subset.csv`,
  `configs/split_pin.json`, `splits/v2_grouped/*`,
- `expected_split_fingerprint` in `configs/base.yaml`,
- `EXPECTED_V2_FINGERPRINT` im Notebook.

Danach Code neu bündeln und den letzten Kaggle-Lauf starten.

## 8. Dateien

| Datei | Inhalt |
|---|---|
| `results/phase1_run2/analysis/duplicate_review_table.csv` | 68 Paare, priorisiert, Vorschläge, leere Entscheidungsfelder |
| `results/phase1_run2/analysis/embedding_neighbors_top48.csv` | Top-48-DINOv2-Paare, Kategorien 2–4, leeres Feld `manual_category` |
| `results/phase1_run2/candidates/swap_exclusions.csv` (+ `.json`) | 419 Bilder, Digest `d77d2dc44663a7055c1e874d10d5ad276156a470319ad31d3f8016e42db6b77d` |
| `results/phase1_run2/candidates/v2_repro/` | v2 lokal reproduziert (Variante A) |
| `results/phase1_run2/candidates/v2b/` | Variante B inkl. `val_strict.csv` |
| `results/phase1_run2/candidates/v2c_lc_removed/` | Variante C inkl. `val_strict.csv` |
| `results/phase1_run2/candidates/v2_strict/val_strict.csv` | strikte Teilmenge für Variante A |
| `docs/phase1_data_audit.md` | Daten-Audit mit Methodik |
| `docs/phase2_plan.md` | Plan für Phase 2 (nicht umgesetzt) |
