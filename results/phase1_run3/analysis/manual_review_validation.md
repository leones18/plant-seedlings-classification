# Prüfung der manuellen Review-Exporte (Lauf 3): PASS

| Status | Prüfung | Detail |
|---|---|---|
| PASS | Duplikat-Tabelle: gleiche Spalten wie die Review-Tabelle aus Lauf 2 | 30 Spalten |
| PASS | Duplikat-Tabelle: 68 Zeilen, pair_id eindeutig | 68 Zeilen |
| PASS | Duplikat-Tabelle: alle Nicht-Entscheidungsspalten unverändert (Dateipfade, Klassen, Splits, Kennzahlen) | abweichende pair_id: [] |
| PASS | Duplikat-Tabelle: die 28 D-Paare = Prioritäten 1–3 | 28 Paare |
| PASS | Alle 28 D-Paare haben ein gültiges manual_verdict | {'not_duplicate': 15, 'duplicate': 10, 'unsure': 3} |
| PASS | Alle 28 D-Paare haben eine Labelentscheidung (keep/check) | {'keep': 28} |
| PASS | Prioritäten 4–5 (40 Paare): keine manuellen Einträge (nicht Teil dieser Review) | 0 Zeilen mit Eintrag |
| PASS | DINOv2/Szene-Tabelle: 16 Zeilen, review_id eindeutig = E01–E15 + X01 | ['E01', 'E02', 'E03', 'E04', 'E05', 'E06', 'E07', 'E08', 'E09', 'E10', 'E11', 'E12', 'E13', 'E14', 'E15', 'X01'] |
| PASS | DINOv2/Szene-Tabelle: Dateipfade und Klassen = festgelegte Paarliste |  |
| PASS | Alle 16 E/X-Paare haben eine gültige Kategorie | {'bloße visuelle Ähnlichkeit': 8, 'wahrscheinliche Wiederholungsaufnahme': 5, 'bestätigtes Duplikat': 3} |
| PASS | Paarliste unverändert seit dem Kaggle-Export (Digest) | f85048f34b3cd0e1 |
| PASS | Zuordnungsprüfung der Originale (build_review_page.py) | PASS |
| PASS | Jede der 44 Entscheidungen gehört zu genau den exportierten Originalbildern A/B | 44/44 |
| PASS | Keine widersprüchlichen Entscheidungen für dasselbe Bildpaar |  |
