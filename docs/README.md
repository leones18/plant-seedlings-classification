# Documentation index

All documents are Markdown. Numbers in them come from the verified result files in [`../results`](../results) and the tables in
[`../paper_assets`](../paper_assets).

## Naming conventions (phases and arms)

| Phase | Topic | Arms | Code / folder names |
|---|---|---|---|
| 1 | Dataset audit, duplicate-aware split | – | `phase1_*`, `splits/v2_grouped` |
| 2 | Architecture comparison | E1 Simple CNN, E2 ResNet18, E3 EfficientNet-B0, E4 ConvNeXt-Tiny | `configs/phase2`, `phase2.py` |
| 3 | Class balancing (weighted loss, weighted sampler); extension to ten seeds | B0 baseline, B1 weighted loss, B2 weighted sampler (EfficientNet-B0); C0 baseline, B3 weighted loss, B4 weighted sampler (ConvNeXt-Tiny) | `phase3*`, `extension.py` |
| 4 (4a) | MixUp and CutMix | A1–A4 | `phase4`, `configs/phase4` |
| 4b | Label Smoothing | L1–L4 | `phase4ls`, `phase4_ls` (`ls` = label smoothing) |
| 4c | Classifier Dropout | D1–D4 | `phase4do`, `phase4_do` (`do` = dropout) |
| 4d | Weight Decay | W1–W4 | `phase4wd`, `phase4_wd` (`wd` = weight decay) |
| 5 (planned) | Robustness, calibration and final evaluation protocol | – | proposal only, no runs |

## Documents

| Document | Content |
|---|---|
| [`phase1_report.md`](phase1_report.md), [`phase1_data_audit.md`](phase1_data_audit.md) | Dataset audit, near-duplicate investigation, split v2d |
| [`phase2_plan.md`](phase2_plan.md) | Architecture comparison: plan, gates, decisions |
| [`phase3_plan.md`](phase3_plan.md), [`phase3_extension_plan.md`](phase3_extension_plan.md) | Class balancing and the ten-seed extension |
| [`phase4_plan.md`](phase4_plan.md), [`phase4_label_smoothing_plan.md`](phase4_label_smoothing_plan.md), [`phase4_dropout_plan.md`](phase4_dropout_plan.md), [`phase4_weight_decay_plan.md`](phase4_weight_decay_plan.md) | MixUp/CutMix, Label Smoothing, Classifier Dropout, Weight Decay |
| `paper_ready_results*.md` | Condensed results per phase, written for a paper |
| `Phase_*_Verification_Report.md` | Independent re-computation of every run of a 60-run phase |
| `literature_claims_phase4b.json`, `literature_claims_phase4c.json`, `literature_claims_phase4d.json` | Source-checked literature claims cited in the Phase 4b/4c/4d material |
| [`PUBLICATION_NOTES.md`](PUBLICATION_NOTES.md) | How this repository was derived from the research workspace, checks, quality review |
| `export_file_list.txt`, `export_path_normalised.txt` | Output of `tools/export_from_workspace.py` (provenance of the copied files) |

DOCX and PDF versions of the reports are not published; the Markdown documents above carry the same results.
