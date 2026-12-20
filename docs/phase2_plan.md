# Phase 2 – Plan und Ergebnisse: Baseline und Transfer Learning (E1, E2 gelaufen)

Stand: 2026-11-15. Phase 1 ist abgeschlossen (Kaggle-Final-Lauf: OVERALL PASS, 120/120 Tests, gepinnter Split v2d
`d98495d8…5fd1`, strikte Teilmenge 896/950). E1 (CNN) und E2 (ResNet18) sind auf Kaggle gelaufen und verifiziert
(Abschnitt 8). E3/E4 sind weiter offen.

## 1. Ziel

Vier Ansätze sollen unter identischen Bedingungen vergleichbar gemessen werden:

1. ein von Grund auf trainiertes kleines CNN als Untergrenze,
2. Transfer Learning mit ResNet18,
3. Transfer Learning mit EfficientNet-B0,
4. optional ConvNeXt-Tiny.

Die Fragen dahinter: Wie viel bringt ImageNet-Pretraining auf diesem kleinen, unbalancierten Datensatz, und
welche Klassen bleiben schwierig? Erwartet wird Black-grass gegen Loose Silky-bent. Das ist eine Vermutung,
die die Konfusionsmatrix prüfen soll.

## 2. Feste Bedingungen für alle Experimente

| Größe | Festlegung |
|---|---|
| Split | gepinnter Split **v2d** (`d98495d8…5fd1`, in `configs/base.yaml`). Jeder Lauf bricht ab, wenn der Fingerprint abweicht (`require_existing_split: true`). Zusätzlich wird auf der strikten Teilmenge berichtet (896/950, `configs/val_strict_subset.csv`) |
| Seeds | 0, 1, 2 für jedes Modell. Berichtet wird Mittelwert ± Standardabweichung |
| Eingabe | 224 × 224, ImageNet-Mittelwert und -Standardabweichung, gleicher Eval-Transform ohne Augmentation |
| Augmentation | `policy: standard` aus `base.yaml` für alle Modelle gleich. MixUp/CutMix erst in Phase 5 |
| Balancing | keins. Sampler und Klassengewichte erst in Phase 4, damit der Effekt isoliert messbar ist |
| Optimierer | AdamW, Weight Decay 1e-4, Cosine-Schedule, Batch 32, AMP auf CUDA |
| Budget | max. 30 Epochen, Early Stopping auf `val_macro_f1` mit Patience 7, bester Checkpoint |
| Hardware | 1 × T4 pro Lauf; die zweite T4 kann einen zweiten Lauf parallel rechnen (`CUDA_VISIBLE_DEVICES`) |
| Bibliotheken | Versionen aus dem Final-Lauf von Phase 1, protokolliert in `environment.json` |

**Lernrate.** Eine einzige Lernrate für alle Modelle wäre unfair, denn ein Training von Grund auf und ein
Fine-Tuning brauchen sehr verschiedene Werte.

- Kleiner, für alle gleich großer Sweep: {1e-3, 3e-4, 1e-4} mit Seed 0.
- Gewählt wird nach Val-Macro-F1.
- Danach 3 Seeds mit der gewählten Rate.

Der Sweep nutzt das Val-Set zur Auswahl. Das ist im Bericht als leicht optimistische Verzerrung anzugeben,
gilt aber für alle Modelle gleich.

## 3. Experimente

| ID | Modell | Init | Parameter (zu messen) | Bemerkung |
|---|---|---|---|---|
| E1 | `simple_cnn` (vorhanden) | zufällig | wird geloggt | Untergrenze |
| E2 | ResNet18 (timm `resnet18`) | ImageNet | wird geloggt | volles Fine-Tuning |
| E3 | EfficientNet-B0 (timm `efficientnet_b0`) | ImageNet | wird geloggt | volles Fine-Tuning |
| E4 (optional) | ConvNeXt-Tiny (timm `convnext_tiny`) | ImageNet | wird geloggt | nur wenn das GPU-Kontingent reicht |

Die genauen timm-Gewichtsnamen werden beim Implementieren festgelegt und in den Configs eingetragen.

Optionale Ablation, falls Zeit bleibt: ResNet18 mit eingefrorenem Backbone (Linear Probe). Damit lässt sich
der Nutzen des Fine-Tunings vom Nutzen der Features trennen.

## 4. Metriken und Artefakte

Diese Artefakte schreibt `fit()` bereits pro Lauf: `history.csv`, `metrics.json`, `per_class_report.csv`,
`confusion_matrix.csv/.png`, `val_predictions.csv`, `curves.png`.

- **Accuracy, Macro-F1** (primäre Kennzahl wegen der Klassenungleichheit), Micro-F1.
- **Precision und Recall je Klasse**, Konfusionsmatrix (Rohzahlen und zeilennormiert).
- **Train- und Val-Loss je Epoche**, zur Erkennung von Overfitting.
- **Trainingszeit** (Wanduhr gesamt und je Epoche), Parameterzahl, beste Epoche.
- **Neu: strikte Val-Teilmenge.** Dieselben Metriken auf `configs/val_strict_subset.csv`, also auf
  Val-Bildern ohne Train-Nachbar bei cos ≥ 0,95. Sie werden nachträglich aus `val_predictions.csv`
  berechnet, ohne neues Training. Die Lücke zwischen voller und strikter Menge wird je Modell berichtet.
- **Aggregation** über 3 Seeds: Mittelwert ± Standardabweichung je Modell. Je Klasse wird der Recall über
  die Seeds gemittelt.

## 5. Umsetzung (E1, E2)

1. `models/factory.py`: `resnet18` über timm (`resnet18.a1_in1k`, `model.pretrained` steuert die ImageNet-Gewichte,
   kein stilles Zurückfallen auf Zufallsgewichte). Test: Forward-Shape, Parameterzahl, weitergereichte Flags.
2. `configs/phase2/e1_simple_cnn.yaml` und `e2_resnet18.yaml` (`_base_: ../base.yaml`, nur Modell und Learning Rate
   unterscheiden sich; ein Test sichert das).
3. `scripts/evaluate_subset.py` (`training/subset_eval.py`): Metriken auf der strikten Teilmenge aus `val_predictions.csv`.
4. `scripts/aggregate_runs.py` (`phase2.py`): LR-Wahl, Mittelwert ± Std über Seeds, Tabellen und Abbildungen.
5. `scripts/verify_phase2.py`: prüft jeden Lauf (gepinnter Fingerprint, volle 3800/950, kein `max_samples_per_class`,
   keine NaN, `best.pt`, unabhängige Neuberechnung von Accuracy und Macro-F1 ohne scikit-learn, Konfusionsmatrix,
   strikte Teilmenge, identische Bedingungen über alle Läufe und Modelle) und `scripts/check_pinned_split.py` (Gate vor dem Training).
6. `notebooks/phase2/kaggle_phase2.ipynb`: Smoke-Stufe (1 Epoche je Modell, Verifikation), dann Sweep und Seeds.
   Der Phase-2-Code liegt als per SHA-256 geprüfter Overlay im Notebook, das Code-Dataset `plant-seedlings-code`
   (Version 4) bleibt unverändert.
7. Tests: `tests/test_phase2.py`, `tests/test_models.py` (136 Tests lokal und aus dem entpackten Paket).

## 6. Ablauf und Rechenbudget

1. Smoke-Lauf je Modell, 1 Epoche auf wenigen Bildern: Pipeline, Speicher, Zeit pro Epoche.
2. Aus der gemessenen Zeit pro Epoche das Budget hochrechnen: 4 Modelle × (3 LR + 2 weitere Seeds).
   Das wird mit dem Kaggle-GPU-Wochenkontingent abgeglichen, das im Account zu prüfen ist. Reicht es
   nicht, fällt zuerst E4 weg, danach der LR-Sweep für E1.
3. LR-Sweep (Seed 0), dann Seeds 1 und 2.
4. Auswertung: Tabelle volle vs. strikte Val-Menge, Konfusionsmatrizen, Kurven, Zeiten.

## 7. Entscheidungspunkte für dich

- Ist ConvNeXt-Tiny (E4) in Phase 2 dabei, oder erst in Phase 3 wie in der ursprünglichen Roadmap?
- Akzeptierst du den kleinen LR-Sweep, oder soll für alle Modelle eine feste Literatur-Lernrate gelten?
- Sollen die byte-identischen Train-Duplikate für das Training dedupliziert werden (siehe Phase-1-Bericht,
  Entscheidung 5)?
- Wann sollen Kaggle-Test-Submissions erfolgen? Vorschlag: nur für die finalen Modelle in Phase 6.

## 8. Ergebnisse E1 und E2 (Kaggle, Notebook `notebooke07d2b60b8`, Version 1)

Lauf: 2 h 26 min auf GPU T4 x2 (eine GPU je Lauf, AMP), 10 Läufe, Status Success. Verifikation (`verify_phase2.py`):
**148/148 Prüfungen PASS** (Smoke-Stufe davor 36/36). Alle Läufe: gepinnter Fingerprint, 3800 Train / 950 Val, kein
`max_samples_per_class`, keine NaN, `best.pt` vorhanden, Accuracy und Macro-F1 unabhängig nachgerechnet, identische
Bedingungen. Es wurden keine Kaggle-Testbilder gelesen und nichts eingereicht.

Mittelwert ± Std (n−1) über die Seeds 0, 1, 2 bei der gewählten Learning Rate, in Prozent:

| Modell | LR | Val-Acc | Val-Macro-F1 | Strikt-Acc | Strikt-Macro-F1 | Lücke Acc. (Pkt.) | Lücke F1 (Pkt.) | Ø beste Epoche | Zeit je Lauf |
|---|---|---|---|---|---|---|---|---|---|
| E1 `simple_cnn` (1,18 M Param., Zufallsinit) | 3e-4 | 93,26 ± 0,28 | 92,14 ± 0,38 | 92,93 ± 0,28 | 91,62 ± 0,45 | 0,33 ± 0,06 | 0,53 ± 0,10 | 27 | ≈ 869 s |
| E2 `resnet18` (11,18 M Param., ImageNet) | 1e-3 | 97,37 ± 0,21 | 97,11 ± 0,24 | 97,25 ± 0,17 | 96,92 ± 0,22 | 0,12 ± 0,05 | 0,19 ± 0,06 | 27 | ≈ 833 s |

Learning-Rate-Sweep (Seed 0, Auswahl nach Val-Macro-F1): CNN 1e-3 → 89,82, **3e-4 → 91,79**, 1e-4 → 80,72;
ResNet18 **1e-3 → 96,93**, 3e-4 → 96,88, 1e-4 → 94,56.

Recall je Klasse (Mittel über die Seeds, volle Val-Menge, %): schwächste Klassen sind Black-grass (ResNet18 81,8 /
CNN 65,4) und beim CNN zusätzlich Shepherds Purse (65,9; ResNet18 99,3). Alle anderen Klassen liegen bei ResNet18 ≥ 94,4.

### Einordnung und Einschränkungen

- **Transfer Learning bringt +4,1 Pkt. Accuracy und +5,0 Pkt. Macro-F1** gegenüber dem CNN von Grund auf. Der Abstand ist
  mehr als zehnmal so groß wie die Seed-Streuung. Er stammt allerdings aus einem Vergleich mit je **einem** gewählten LR je
  Modell; ein Hyperparameter-Feintuning (Gewichtsabnahme, Epochen) wurde nicht gemacht.
- **Volle gegen strikte Val-Menge:** Die Lücke ist klein (≤ 0,5 Pkt.) und für das CNN etwas größer als für ResNet18.
  Die 54 ausgeschlossenen Bilder verändern das Ergebnis also kaum. Das ist **kein Beweis**, dass keine Wiederholungsaufnahmen
  mit cos < 0,95 vorliegen (keine Pflanzen-IDs).
- **Beste Epochen liegen meist am Ende** (Ø 27 von 30, mehrere Läufe 29–30): Die Cosine-Schedule endet bei 30 Epochen, beide
  Modelle waren vermutlich noch nicht ganz ausgelernt. Mehr Epochen könnten vor allem das CNN verbessern.
- **ResNet18-LR:** 1e-3 und 3e-4 liegen im Sweep nur 0,05 Pkt. Macro-F1 auseinander (Seed 0). Die Wahl ist nicht robust, und der
  Rand des Gitters (1e-3) wurde gewählt. Höhere Raten wurden nicht getestet.
- **Optimismus:** LR-Wahl, Early Stopping und Checkpoint-Wahl nutzen das Val-Set. Die Werte sind leicht optimistisch, bei beiden
  Modellen gleichartig. Eine unabhängige Zweitmessung gibt es erst mit dem Testset in Phase 6.
- Die Konfusionspartner von Black-grass und Shepherds Purse wurden hier **nicht** aus den Matrizen ausgewertet.

### Ablageorte (Kaggle, privat)

- Notebook `notebooke07d2b60b8`, Version 1 (Output: 163 Dateien), Code-Dataset `plant-seedlings-code` Version 4 (unverändert)
  plus SHA-256-geprüfter Overlay im Notebook.
- Checkpoints: `/kaggle/working/outputs/runs/<modell>/lr<lr>_seed<seed>/best.pt` (`simple_cnn/lr0.0003_seed{0,1,2}`,
  `resnet18/lr0.001_seed{0,1,2}` sowie die Sweep-Läufe).
- Je Lauf: `metrics.json`, `history.csv`, `curves.png`, `confusion_matrix.csv/.png`, `per_class_report.csv`,
  `val_predictions.csv`, `strict_metrics.json`, `config.yaml`, `environment.json`.
- Vergleich: `/kaggle/working/outputs/comparison/` (`summary.md`, `runs_table.csv`, `lr_sweep.csv`, `summary_by_model.csv`,
  `per_class_recall.csv`, `comparison.png`, `phase2_verification.md/.json`); Archiv ohne Checkpoints: `/kaggle/working/phase2_results.zip` (3,0 MB).

## 9. E3 (EfficientNet-B0) und E4 (ConvNeXt-Tiny) – Umsetzung, Plan und Ergebnisse

Lokal implementiert und getestet (142 Tests, Notebook-Probelauf auf CPU mit synthetischen Daten). Der echte Kaggle-Lauf ist
abgeschlossen (Abschnitt „Ergebnisse E3/E4“ unten).

- **Modelle** (`models/factory.py`): `efficientnet_b0` (timm-Tag `efficientnet_b0.ra_in1k`, 4,02 M Parameter) und `convnext_tiny`
  (`convnext_tiny.fb_in1k`, 27,83 M). Bewusst der reine ImageNet-1k-Tag: timms Standard für ConvNeXt-Tiny (`in12k_ft_in1k`) hat
  zusätzliche Vortrainingsdaten gesehen und wäre mit ResNet18/EfficientNet nicht vergleichbar. Voll-Fine-Tuning mit neuem
  12-Klassen-Kopf; `dropout 0.0` wie bei E2 (timms Standard 0,2 für EfficientNet wird nicht verwendet), keine Stochastic Depth.
- **Configs** `configs/phase2/e3_efficientnet_b0.yaml`, `e4_convnext_tiny.yaml`: erben `base.yaml`; Test stellt sicher, dass sie sich
  von E2 nur in Modell und LR unterscheiden (Daten, Augmentation, AdamW, Cosine, Batch 32, 30 Epochen, Early Stopping, AMP gleich).
- **Methodik** wie E1/E2: LR-Sweep {1e-3, 3e-4, 1e-4} mit Seed 0, Auswahl nach Val-Macro-F1 (Gleichstand → kleinere LR), danach
  Seeds 1 und 2 mit der gewählten LR; Mittelwert ± Std (n−1). E1/E2 werden **nicht neu trainiert**: Das Notebook liest deren
  Ausgabe (`notebooke07d2b60b8`, Version 1) nur lesend als Input und baut daraus den Vier-Modell-Vergleich.
- **Auswertung neu** (`phase2.py`): Precision je Klasse, häufigste Verwechslungen (`true->pred` / `pred<-true`) für Black-grass und
  die drei schwächsten Klassen (`top_confusions.csv`, Abschnitt in `summary.md`). Kurven, Konfusionsmatrizen, beste Epochen,
  Trainingszeiten, Strikt-Teilmenge und `best.pt` je Lauf wie bisher.
- **Prüfung**: `verify_phase2.py` unverändert in der Logik; für den Vier-Modell-Vergleich prüft sie alle 20 Läufe inkl. E1/E2
  (gepinnter Fingerprint, 3800/950, keine Testbilder, kein NaN, Checkpoints, unabhängige Metrik-Nachrechnung, identische Bedingungen
  über alle vier Modelle).
- **Rechen-/Speicherprobe** (`scripts/probe_model.py`, `training/probe.py`): ein Trainingsschritt mit Batch 32 auf Zufallsdaten
  (Speicherspitze, Zeit je Schritt) vor den Läufen. Danach 1-Epochen-Smoke-Läufe auf dem vollen Split; aus der gemessenen
  Epochenzeit schätzt das Notebook den Worst Case (5 Läufe × 30 Epochen × Modell). Überschreitet er das Budget (10,5 h), **bricht das
  Notebook ab und erklärt es**, statt das Experiment selbst zu verkleinern.
- **Notebook-Varianten:** `kaggle_phase2b_e3_e4_smoke.ipynb` führt nur Prüfungen, E1/E2-Ladetest, Probe und 1-Epochen-Smoke-Läufe aus und
  stoppt dann; `kaggle_phase2b_e3_e4.ipynb` ist das volle Experiment (wird erst nach ausdrücklicher Freigabe gestartet).
- **Notebook** `notebooks/phase2/kaggle_phase2b_e3_e4.ipynb` (neues, privates Notebook; das erfolgreiche Phase-2-Notebook bleibt
  unangetastet). Code-Dataset `plant-seedlings-code` bleibt Version 4, die neuen Dateien kommen wie bei Phase 2 über einen
  SHA-256-geprüften Overlay im Notebook. Inputs: Wettbewerb, Code-Dataset v4, Output von `notebooke07d2b60b8`. Einstellungen: GPU T4 x2,
  Internet an.

### Bekannte Grenzen vor dem Lauf

- Das LR-Gitter ist für ConvNeXt-Tiny mit AdamW grob (1e-3 ist für Fine-Tuning dieses Modells vermutlich zu hoch, 1e-4 ist die untere
  Gitterkante). Wird 1e-4 gewählt, ist die Wahl am Rand und nicht abgesichert; das wird dann berichtet, nicht stillschweigend erweitert.
- Die Epochenzahl bleibt 30 (wie E1/E2), auch wenn größere Modelle mehr bräuchten.
- Val-Set dient wie bisher für LR-Wahl, Early Stopping und Checkpoint-Wahl (leicht optimistisch, für alle vier Modelle gleich).

### Smoke-Lauf auf Kaggle (Notebook `notebook3ea7077983`, Version 1, 267 s, GPU T4 x2) – gemessen, keine Ergebnisse

- Overlay (15 Dateien), Fingerprint `d98495d8…5fd1`, 3800/950, strikte Teilmenge 896: bestätigt. ImageNet-Gewichte
  `timm/efficientnet_b0.ra_in1k` und `timm/convnext_tiny.fb_in1k` geladen. Die 10 E1/E2-Läufe des früheren Notebooks wurden gefunden
  und verifiziert (148/148 PASS); der Vergleich reproduziert die bestätigten Werte (CNN 93,26 / 92,14, ResNet18 97,37 / 97,11).
- Probe (Batch 32, AMP, ein Trainingsschritt): EfficientNet-B0 1,53 GB Spitze, 0,085 s/Schritt; ConvNeXt-Tiny 2,45 GB, 0,169 s/Schritt
  (GPU 15,6 GB) – Speicher ist kein Problem.
- 1-Epochen-Smoke auf dem vollen Split: EfficientNet-B0 64 s, ConvNeXt-Tiny 46 s je Epoche (erste Epoche inkl. Warm-up); Verifikation 36/36 PASS.
  Worst-Case-Schätzung für 5 Läufe × 30 Epochen: EfficientNet-B0 2,93 h, ConvNeXt-Tiny 2,11 h, zusammen ≈ 5,0 h (Budget 10,5 h, Kontingent ≈ 26 h).
  Die 1-Epochen-Metriken sind Smoke-Werte und werden nicht berichtet.


### Ergebnisse E3/E4 (Kaggle, Notebook `notebook428cc7fd3f`, Version 1, GPU T4 x2, Gesamtdauer 2,47 h)

Verifikation auf Kaggle: Smoke 36/36, E3/E4-Läufe 148/148, Vier-Modell-Vergleich (alle 20 Läufe, inkl. der unveränderten E1/E2) 292/292
PASS. Gepinnter Split (Fingerprint `d98495d8…5fd1`, 3800/950), keine Testbilder, E1/E2 nicht neu trainiert.
Mittelwert ± Std (n−1) über die Seeds 0, 1, 2 der gewählten LR, in Prozent:

| Modell | LR | Val-Acc | Val-Macro-F1 | Strikt-Acc | Strikt-Macro-F1 | Lücke F1 (Pkt.) | beste Epoche | Zeit/Lauf | Parameter |
|---|---|---|---|---|---|---|---|---|---|
| E1 CNN | 3e-4 | 93,26 ± 0,28 | 92,14 ± 0,38 | 92,93 ± 0,28 | 91,62 ± 0,45 | 0,53 | 27,0 | 869 s | 1,18 M |
| E2 ResNet18 | 1e-3 | 97,37 ± 0,21 | 97,11 ± 0,24 | 97,25 ± 0,17 | 96,92 ± 0,22 | 0,19 | 27,0 | 833 s | 11,18 M |
| E3 EfficientNet-B0 | 1e-3 | 98,18 ± 0,16 | 97,92 ± 0,17 | 98,07 ± 0,17 | 97,77 ± 0,19 | 0,15 | 29,7 | 877 s | 4,02 M |
| E4 ConvNeXt-Tiny | 1e-4 | **98,46 ± 0,06** | **98,37 ± 0,05** | **98,36 ± 0,06** | **98,25 ± 0,05** | 0,12 | 24,3 | 891 s | 27,83 M |

LR-Sweep (Seed 0, Val-Macro-F1 %): EfficientNet-B0 1e-3 **97,93**, 3e-4 97,34, 1e-4 96,19; ConvNeXt-Tiny 1e-3 96,45, 3e-4 98,10, 1e-4 **98,34**.
Einzelläufe EfficientNet-B0 (1e-3, Seeds 0/1/2): Acc 98,21/98,00/98,32, F1 97,93/97,75/98,09; ConvNeXt-Tiny (1e-4): Acc 98,42/98,53/98,42,
F1 98,34/98,34/98,42. Checkpoints `best.pt`: EfficientNet-B0 16,4 MB, ConvNeXt-Tiny 111,4 MB je Lauf.

Recall je Klasse (Mittel über Seeds, volle Val-Menge, %): schwierigste Klasse bleibt **Black-grass**: CNN 65,4 → ResNet18 81,8 →
EfficientNet-B0 88,1 → ConvNeXt-Tiny 89,9 (Precision 86,0 / 84,4 / 91,7 / 95,4). Fast der gesamte Fehler ist die Verwechslung mit
**Loose Silky-bent** (mittlere Anzahl je Lauf bei 53 Black-grass-Bildern: CNN 17,3; ResNet18 8,3; EfficientNet-B0 5,3; ConvNeXt-Tiny 4,3; dazu
1,0–1,3 als Common wheat). Shepherds Purse (CNN 65,9) wird ab ResNet18 ≥ 97,8 erkannt; der CNN-Fehler ist Scentless Mayweed (7,3) und
Common Chickweed (7,0). Cleavers (96,0–96,6) wird in 1,0 Bild je Lauf als Common Chickweed und in 1,0 als Common wheat verwechselt.
Alle anderen Klassen liegen bei E3/E4 bei ≥ 96,7 %.

### Einordnung und Einschränkungen (E3/E4)

- **Rangfolge** nach Val-Macro-F1: ConvNeXt-Tiny > EfficientNet-B0 > ResNet18 >> CNN. Die Abstände zwischen den drei vortrainierten Modellen sind
  klein: ConvNeXt vs. EfficientNet +0,45 Pkt. Macro-F1 (+0,28 Pkt. Accuracy), EfficientNet vs. ResNet18 +0,81 Pkt. Alle drei ConvNeXt-Seeds
  (F1 ≥ 98,34) liegen über allen EfficientNet-Seeds (≤ 98,09), mit nur drei Seeds und dem Val-Set zugleich für Auswahl und Bewertung ist das
  aber nur ein Hinweis, kein Signifikanznachweis. Der Sprung CNN → vortrainiert (+5 Pkt. F1) ist dagegen sehr deutlich.
- **Parameter und Zeit sind entkoppelt:** ConvNeXt hat 7× mehr Parameter als EfficientNet-B0, die Laufzeit je Lauf ist aber ähnlich (≈ 830–890 s).
  Die Laufzeit ist vermutlich von Datenladen/Augmentation (4 Worker) mitbestimmt, das wurde nicht getrennt gemessen.
- **LR-Wahl am Gitterrand:** EfficientNet-B0 wählte 1e-3 (obere Kante, beste Epoche 29–30 von 30), ConvNeXt-Tiny 1e-4 (untere Kante; 3e-4 liegt
  mit 0,24 Pkt. F1 knapp dahinter). Höhere LR für EfficientNet bzw. niedrigere für ConvNeXt wurden nicht getestet; EfficientNet-B0 war mit
  30 Epochen vermutlich noch nicht ausgelernt. Das Ergebnis für EfficientNet ist deshalb eher eine Unter- als Obergrenze.
- Strikt-Lücke bei E3/E4 ≤ 0,15 Pkt. (Acc ≤ 0,11): kein Hinweis, dass die Modelle von nahen Train-Nachbarn profitieren; kein Beweis für
  Wiederholungsaufnahmen unter cos 0,95 (keine Pflanzen-IDs).
- Val-Set dient für LR-Wahl, Early Stopping und Checkpoint-Wahl (leicht optimistisch, für alle vier Modelle gleich). Testset nicht verwendet.
- Keine fehlgeschlagenen Läufe; Früh gestoppt wurden ConvNeXt 1e-3 (nach 19 Epochen), EfficientNet 1e-4 (26) und ConvNeXt 1e-4 Seed 2 (25); die Tabellen weisen die Flags je Lauf aus.

### Ablageorte E3/E4 (Kaggle, privat)

- Notebook `notebook428cc7fd3f`, Version 1; Checkpoints `/kaggle/working/outputs_e3_e4/runs/<modell>/lr<lr>_seed<seed>/best.pt`
  (efficientnet_b0: lr0.001 Seeds 0–2, lr0.0003/0.0001 Seed 0; convnext_tiny: lr0.0001 Seeds 0–2, lr0.0003/0.001 Seed 0).
- Vergleich nur E3/E4: `outputs_e3_e4/comparison_e3_e4/`; Vier-Modell-Vergleich: `outputs_e3_e4/comparison_all_four/`
  (`summary.md`, `per_class_recall.csv`, `per_class_precision.csv`, `top_confusions.csv`, `comparison.png`, `phase2_verification.md/.json`);
  Archiv ohne Checkpoints `/kaggle/working/phase2b_results.zip` (3,0 MB). E1/E2-Läufe unverändert in `notebooke07d2b60b8`.
- Smoke-only-Notebook `notebook3ea7077983` (Version 1) bleibt als Beleg des Vorab-Tests bestehen.
