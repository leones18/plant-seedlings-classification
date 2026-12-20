# Phase 4c: classifier dropout - plan and preparation report (validation only)

Status: preparation; nothing uploaded or run on Kaggle.

## 1. Actual regularisation of the selected configurations (checked in code, configs and model instances)

Model construction (`src/plant_seedlings/models/factory.py`): `timm.create_model(timm_name, pretrained, num_classes=12,
drop_rate=model.dropout)`; no `drop_path_rate` is passed. timm keeps the architecture's own classifier position and
replaces only the final linear layer (new 12-class head; the pretrained classifier weights are not loaded because the class
count differs).

| | A2: EfficientNet-B0 + CutMix | C0: ConvNeXt-Tiny |
|---|---|---|
| timm tag | `efficientnet_b0.ra_in1k` | `convnext_tiny.fb_in1k` |
| config value `model.dropout` | **0.0** (`configs/phase2/e3_efficientnet_b0.yaml`: "timm's default of 0.2 is not used"; same in `configs/phase3/reference/B0_seed0.yaml`) | **0.0** (`configs/phase2/e4_convnext_tiny.yaml`, `configs/phase3/reference/C0_seed0.yaml`) |
| classifier dropout placement | functional `F.dropout(p=drop_rate)` in `EfficientNet.forward_head`, after global average pooling, before `classifier` (Linear 1280->12); active only if `drop_rate > 0` | `head.drop` (`nn.Dropout(drop_rate)`) in `NormMlpClassifierHead`, after pooling + LayerNorm + flatten, before `head.fc` (Linear 768->12) |
| stochastic depth (drop path) | none: `drop_path_rate` not passed, timm default 0; 0 `DropPath` modules in the instance | none: 0 `DropPath` modules; block MLP dropouts `mlp.drop1/drop2` exist with p = 0 |
| evaluation | `model.eval()` -> dropout is the identity (inverted dropout scales by 1/(1-p) during training) | same |

Checked with timm 1.0.31 (local) and the Kaggle sessions ran timm 1.0.30 (`environment_check.json` of Phase 4b);
the two code paths above are identical in both versions (verified by the tests of Phase 4c).

**Consequence:** the assumed reference value p = 0.20 for A2 is wrong; A2 has p = 0.0. The proposed arm "D1: p = 0.00"
would be an exact copy of A2. Corrected matrix below.

## 2. Final experiment matrix (corrected; seeds 0-9 everywhere)

| Arm | Architecture | Treatment | classifier dropout p | Runs |
|---|---|---|---|---|
| A2 | EfficientNet-B0 | CutMix (alpha 1.0, p 0.5), reference, reused | 0.00 | 10 reused |
| D1 | EfficientNet-B0 | A2 + classifier dropout | **0.20** (timm / EfficientNet-B0 default) | 10 new |
| D2 | EfficientNet-B0 | A2 + classifier dropout | 0.40 | 10 new |
| C0 | ConvNeXt-Tiny | baseline, reference, reused | 0.00 | 10 reused |
| D3 | ConvNeXt-Tiny | C0 + classifier dropout | 0.20 | 10 new |
| D4 | ConvNeXt-Tiny | C0 + classifier dropout | 0.40 | 10 new |

Dropout uses the existing timm classifier-dropout position (`drop_rate`); no additional layer is added, so nothing is stacked.
Stochastic depth stays 0, label smoothing 0, no class balancing, no MC dropout at validation/inference. Everything else is
the reference config (split v2d, strict subset, weights, LR 1e-3 / 1e-4, AdamW wd 1e-4, 224 px, batch 32, augmentation,
CutMix for EfficientNet only, 30 epochs, early stopping patience 7 on val macro-F1, best checkpoint, seeds and determinism).

Interfaces: arms D1-D4, `src/plant_seedlings/phase4do.py`, configs `configs/phase4_do/`, results `results/phase4_do/`,
notebook output folder `outputs_p4do`, backups `results/kaggle_backup_phase4do/<model>_do_v<K>/`, notebooks
`notebooks/phase4_do/`, Kaggle slugs `psc-p4do-efficientnet-b0-cutmix-dropout`, `psc-p4do-convnext-tiny-dropout`.
Assets: tables from 66, figures from 53. Reference logits: reused from the Phase-4b backup (no new inference) after hash checks.

## 3. Literature-based justification (claims checked against the original sources: docs/literature_claims_phase4c.json, 27 of 29 verified, 2 not found, 0 contradicted)

* **Why dropout can reduce overfitting.** Srivastava et al. (2014, JMLR) drop units at random during training, which prevents
  co-adaptation of units and can be read as approximately averaging an exponential number of thinned networks. Their p is the
  *retention* probability (p = 0.5 described as close to optimal for hidden units; Appendix A.4: 0.5-0.8 for hidden units,
  0.8 for real-valued inputs); at test time the weights are scaled by p. timm and PyTorch use *inverted* dropout with drop
  probability q = 1 - p and scale by 1/(1 - q) during training, so evaluation is the identity. Our q = 0.2 / 0.4 corresponds to
  retention 0.8 / 0.6, inside the range Srivastava et al. report as useful.
* **Why excessive dropout can underfit.** Srivastava et al. (Sec. 7.3, Fig. 9a) show training and test error rising for small
  retention at fixed width, with a flat region for 0.4 <= p <= 0.8; they also report 2-3x longer training. Here the dropout acts
  only on the 1280-d (EfficientNet-B0) / 768-d (ConvNeXt-Tiny) pooled features in front of a single linear layer, so the main
  risk is a noisier, slower-converging head rather than loss of capacity; q = 0.4 is the deliberately strong setting.
* **Interaction with CutMix (EfficientNet-B0).** CutMix regularises the input and the target; classifier dropout perturbs the
  feature vector. The CutMix paper discusses dropout-type regularisers (Cutout, DropBlock) only as related work and reports no
  combination with standard dropout (claim not found = no such experiment). Both act at different places and can add up; with
  A2 already regularised, the expected gain is small and under-regularisation is unlikely, while over-regularisation is possible.
* **Classifier dropout vs stochastic depth.** Dropout zeroes individual feature units; stochastic depth (Huang et al. 2016) drops
  whole residual blocks, replacing them by the identity skip ("shorter instead of thinner"), with a linearly decaying survival
  probability. Our references use neither (both 0); only classifier dropout is varied, stochastic depth stays 0.
* **Choice of probabilities.** EfficientNet (Tan & Le 2019, Sec. 5.1) raises dropout linearly from 0.2 (B0) to 0.5 (B7) and uses
  stochastic depth with survival 0.8; torchvision's efficientnet_b0 also uses dropout 0.2 and stochastic depth 0.2. So q = 0.2 is
  the architecture's own published value for B0 and q = 0.4 a strong value inside the published range. The ConvNeXt recipe lists
  no dropout (the paper never mentions dropout; ConvNeXt-T uses stochastic depth 0.1); torchvision's convnext_tiny has no
  classifier dropout. For ConvNeXt-Tiny q = 0.2 / 0.4 are therefore not a reproduction of a recipe but the same two values as for
  EfficientNet-B0, chosen for symmetry. The study tests these specific values on two fixed configurations; it does not search
  for an optimal dropout rate and no further values will be tried.
* Note on the user's draft matrix: "A2 p = 0.20, D1 p = 0.00" assumed timm's default; our configs disable it (p = 0.0), so D1 =
  0.00 would duplicate A2. Corrected to D1 = 0.20 (published B0 value), D2 = 0.40. **Needs the user's approval.**

## 4. Predefined evaluation (locked: configs/phase4_do/selection_criteria.yaml, SHA-256 315cce72...)

Identical to Phase 4b: mean macro-F1 gain >= +0.25 points, >= 7/10 positive paired seeds, accuracy drop <= 0.5 points, mean
strict-subset macro-F1 not lower; tie: higher Black-grass F1 then smaller p; fragility flag and leave-one-seed-out; 95 % t-intervals
not adjusted for multiple comparisons; validation-based selection is optimistically biased. Secondary (never decisive): ECE with
15 equal-width bins, NLL, multiclass Brier, reliability diagrams, confidence of correct/wrong predictions, over/underconfidence
(mean confidence minus accuracy, 0.5-point reporting tolerance), paired against the reference. Over/underfitting: validation-loss
trajectory, best epoch, early-stopping counts, convergence; training metrics are measured in train mode (dropout active, CutMix
on half the EfficientNet batches), so they are not compared across arms of EfficientNet-B0 and the train-minus-validation gap is
reported for ConvNeXt only, with that caveat.

## 5. Reference logits: reuse instead of new inference

The A2 and C0 validation logits recovered in Phase 4b are reused (`scripts/check_phase4do_reference_logits.py`,
`results/phase4_do/preparation/reference_logits_reuse.json`): **20 / 20 PASS** - logits SHA-256 equal the Phase-4b manifest,
checkpoint SHA-256 recorded at recovery = local best.pt = backup manifest, saved-prediction hashes equal, shape 950 x 12 finite
float32, sample order and class order identical, 0 label flips against the saved predictions (largest top-probability difference
recorded in Phase 4b: 2.04e-3). No reference inference is repeated; the new notebooks contain no recovery stage.

## 6. Implementation summary

* `src/plant_seedlings/models/factory.py`: `get_classifier_dropout` validates `model.dropout` (finite number in [0, 1); bool,
  None, str, NaN, inf, < 0, >= 1 rejected; default 0.0) and passes it as timm `drop_rate`; no layer added, `drop_path_rate` not
  passed. Trainer and `scripts/train.py` unchanged; the effective value is recorded as `model.dropout` in each run's config.yaml.
* `src/plant_seedlings/phase4do.py`, `configs/phase4_do/` (d1-d4, locked criteria), `scripts/phase4do_run.py` (gates / run /
  verify), `scripts/phase4do_preflight.py`, `scripts/build_phase4do_notebook.py`.
* Analysis/verification/report chain: `scripts/phase4do_analysis.py`, `verify_phase4do_results.py` (independent),
  `build_phase4do_assets.py` (tables 66-85, figures 53-63), `backup_phase4do_kaggle.sh`, `build_phase4do_backup_manifest.py`,
  `make_phase4do_literature_file.py`, `build_phase4do_report.cjs`, `build_phase4do_pdf.cjs`, `verify_phase4do_report.py`,
  `build_phase4do_verification_report.py`, `check_phase4do_reference_logits.py`.
* Files of the Phase-4b snapshot changed on purpose: `src/plant_seedlings/models/factory.py`, the staleness checks in three
  historical notebook tests and `tests/test_phase4ls_analysis.py` (asset numbers of later phases tolerated); the previous versions
  are archived byte-identically in `results/phase4_do/preparation/code_before_phase4c/` and the historical tests accept only
  that archived copy.

## 7. Verification before training (local, synthetic, CPU)

* **Complete local test suite: 638 passed, 0 failed** (13 min; `results/phase4_do/preparation/full_test_suite_log.txt`; 503 before Phase 4c).
* Targeted tests: `test_dropout.py` 47, `test_phase4do.py` 51, `test_phase4do_notebooks.py` 14, `test_phase4do_analysis.py` 23.
* Mutation testing: 26 / 27 mutants detected; the survivor (removing the isfinite check) is equivalent, because NaN / inf already
  fail the range check -> 26 / 26 non-equivalent mutants detected.
* Baseline compatibility: PASS - with dropout absent, 0.0, and 0.0 + logits flag the new code reproduces history, predictions and
  every weight of the archived pre-change code bit for bit for the A2 and C0 configurations (seeds 0 and 3); negative controls
  (other seed, p = 0.2) differ.
* Smoke runs D1-D4 through the unchanged `scripts/train.py`: PASS (run checks, strict checkpoint reload with the right drop rate,
  0 DropPath modules, val_loss = hard-label NLL of the logits).
* Notebook rehearsals (final notebooks): PASS for both - pass 1 with an injected failure and a SIGKILL, pass 2 resumed (4 resumed,
  16 new, 20 verified); preflight 46/46 (EfficientNet-B0) and 44/44 (ConvNeXt-Tiny): placement, exactly one active classifier
  dropout, 0 DropPath, scaling 1/(1-q), train-mode randomness, eval identity, float32 at 1e-5, AMP step at 2e-3.
* Analysis chain dry run on a stand-in tree: run verifier 1841/1841, report verifier 46/46, 14 / 14 injected corruptions caught,
  20-page stand-in PDF inspected, 0 of 4835 earlier files changed.

## 8. Kaggle preparation (nothing uploaded)

Notebooks: `notebooks/phase4_do/kaggle_phase4do_efficientnet_b0_cutmix_dropout.ipynb` (SHA-256 680e16e0...) and
`kaggle_phase4do_convnext_tiny_dropout.ipynb` (0aa815be...), launch folders `results/phase4_do/launch/<model>/` (private, T4,
slugs `psc-p4do-efficientnet-b0-cutmix-dropout`, `psc-p4do-convnext-tiny-dropout`; inputs: code dataset, competition data,
`notebook428cc7fd3f`). GPU quota (CLI, 2026-12-20): **10.11 h of 30 h used, 19.89 h left**, reset 2026-12-26 00:00 UTC; 12 h per
session, 20 GB output, at most 2 concurrent GPU sessions. Runtime (`runtime_estimate.json`): per session expected 5.7 h
(EfficientNet-B0) / 4.7 h (ConvNeXt-Tiny), conservative 6.3 h / 6.0 h; total GPU about 10.4 h expected, 12.4 h conservative
(fits into 19.9 h with 7.5 h margin conservatively); wall clock about 6 h in parallel, up to about 11 h with a 4.5-h queue, up to
about 21 h sequentially.

## 9. Risks and limitations

1. The corrected matrix (D1 = 0.20 instead of 0.00) is a deviation from the user's draft and needs approval.
2. Real-GPU behaviour (T4, float16 autocast, real images, pretrained weights) is checked only by the notebook gates on Kaggle.
3. Quota: the conservative need (12.4 h) leaves about 7.5 h of this week's 19.9 h; a failed session that must be repeated may not
   fit before the reset on 2026-12-26.
4. Validation only, 950 images (+0.25 points about two images); four comparisons, no multiplicity correction; references come from
   earlier sessions; ConvNeXt values are not from a published recipe.
5. Training metrics are not comparable across dropout rates (train mode); the fitting analysis therefore relies on validation
   loss and early stopping.

## 10. GO / NO-GO

**GO** for launching both notebooks once the corrected matrix is approved. Pre-run snapshot of the project: `results/phase4_do/preparation/files_before_the_runs_sha256.json`. Not started: Kaggle upload/run, weight decay, Phase 5.
