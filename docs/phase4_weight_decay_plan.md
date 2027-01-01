# Phase 4d: weight decay - plan (written and locked before any run; validation only)

## 1. What the selected configurations really do (checked in code, configs, library source and model instances)

`src/plant_seedlings/training/trainer.py: build_optimizer` creates `torch.optim.AdamW(params, lr, weight_decay=train.weight_decay)` with **one
parameter group that holds every trainable parameter**: weight matrices and filters, biases, normalisation scales and, for ConvNeXt-Tiny, the layer-scale
parameters. Nothing is excluded from the decay. The value comes from `configs/base.yaml` (`weight_decay: 0.0001`) and was never tuned;
it is neither PyTorch's default (0.01) nor an architecture-specific value, and without the key the trainer would use 0.

PyTorch's AdamW is decoupled (Loshchilov & Hutter, 2019) and multiplies every parameter by `1 - lr_t * weight_decay` before the Adam update
(claim 2a). `lr_t` is the scheduled rate: cosine from the initial rate over 30 epochs, stepped once per epoch. The strength of the decay
therefore depends on the **product** lr * weight_decay. A run has at most 30 x 119 = 3,570 steps (3,800 images, batch size 32).

| | A2: EfficientNet-B0 + CutMix | C0: ConvNeXt-Tiny |
|---|---|---|
| initial learning rate | 1e-3 | 1e-4 |
| weight decay (all 20 reference runs) | 1e-4 | 1e-4 |
| initial decay per step, lr * wd | 1e-7 | 1e-8 |
| shrinkage of a parameter by the decay alone over 30 epochs | 0.018 % | 0.0018 % |

**Consequence: both references were trained practically without weight decay.** The study asks whether an effective weight decay helps, not whether a
little more of an already active regulariser helps. The same nominal value acts ten times more weakly on ConvNeXt-Tiny, because its learning rate
is ten times smaller.

## 2. Experiment matrix (seeds 0-9 everywhere)

| Arm | Architecture | weight_decay | lr * wd per step (initial) | shrinkage by decay alone, 30 epochs | normalised decay (Sec. 3) | Runs |
|---|---|---|---|---|---|---|
| A2 | EfficientNet-B0 | 0.0001 | 1e-7 | 0.018 % | 6e-6 | 10 reused |
| W1 | EfficientNet-B0 | 0.05 | 5e-5 | 8.8 % | 0.003 | 10 new |
| W2 | EfficientNet-B0 | 0.5 | 5e-4 | 60 % | 0.030 | 10 new |
| C0 | ConvNeXt-Tiny | 0.0001 | 1e-8 | 0.0018 % | 6e-7 | 10 reused |
| W3 | ConvNeXt-Tiny | 0.5 | 5e-5 | 8.8 % | 0.003 | 10 new |
| W4 | ConvNeXt-Tiny | 5.0 | 5e-4 | 60 % | 0.030 | 10 new |

EfficientNet-B0 arms keep CutMix (alpha 1.0, probability 0.5) as in A2. The design is **matched by treatment strength**: a moderate (5e-5 per step) and a
strong level (5e-4 per step) for both architectures. Only `train.weight_decay` and the output flag for the validation logits differ from the reference; split
v2d, strict subset, pretrained weights, learning rates, schedule, batch size, augmentation, dropout 0, stochastic depth 0, label smoothing 0, early
stopping (patience 7 on validation macro-F1), best-checkpoint rule, seeds and library versions are unchanged. No further value will be tried.

## 3. Why these values (docs/literature_claims_phase4d.json: 23 claims checked against the original sources)

* **Conversion between conventions.** In Loshchilov & Hutter's Algorithm 2 the decay is multiplied by the schedule multiplier but not by the learning
  rate (1c); PyTorch multiplies it by the learning rate (2a). So lambda(paper) = lr * weight_decay(PyTorch). A published number cannot be copied without
  this conversion.
* **Strong level.** Their normalised decay is lambda = lambda_norm * sqrt(b / (B T)) (1d); 0.025 and 0.05 are named as examples of optimal
  lambda_norm on CIFAR-10 and ImageNet32x32 (1e). With b = 32, B = 3,800, T = 30 the root is 0.01675, so lambda_norm 0.025-0.05 corresponds to lr * wd
  = 4.2e-4 to 8.4e-4, i.e. weight_decay 0.42-0.84 at lr 1e-3 and 4.2-8.4 at lr 1e-4. W2 = 0.5 and W4 = 5.0 (both lambda_norm 0.030) lie at
  the lower end of this range. The range comes from training from scratch, not from fine-tuning.
* **Moderate level.** 0.05 is the published AdamW value of the ConvNeXt ImageNet training (3a) and is used for EfficientNet-B0 as W1. W3 = 0.5 gives
  ConvNeXt-Tiny the same decay per step. The peak decay per step of the published ConvNeXt training (lr 4e-3, wd 0.05) is 2e-4 and lies between our
  two levels.
* **Why not 0.05 for ConvNeXt-Tiny.** At lr 1e-4 the value 0.05 shrinks a parameter by only 0.9 % over the full schedule; ten runs would mainly measure seed
  noise, and a null result could not be interpreted. This option was considered and rejected before any run.
* **Evidence against a benefit.** The ConvNeXt authors fine-tune with weight decay 1e-8 (3b), i.e. practically without decay. Li et al. (2018) argue that
  decay toward zero is not an adequate reference in transfer learning and obtain better results with decay toward the pretrained weights (5a, 5b). D'Angelo et al. (2024) conclude
  that weight decay is seldom valuable as an explicit regulariser (13a).
* **Evidence for a possible benefit.** Krogh & Hertz (1991) show for linear networks that a well-sized decay suppresses irrelevant weight components and part of the
  effect of target noise (9a). With normalisation layers the decay mainly raises the effective learning rate through smaller weight norms (7a, 8a). In fine-tuning with SGD the best
  decay depends on the learning rate and on the similarity of source and target (6a, 10a).
* **Limits of the evidence.** No checked source tests AdamW weight decay for fine-tuning pretrained CNNs on a small data set. The EfficientNet
  value (1e-5) was used with RMSProp (4a) and does not transfer. Our values are extrapolations, fixed in advance.

## 4. Hypotheses (fixed before the runs)

* **H1 (moderate level, W1 and W3):** little change of the primary metric, |mean paired difference| < 0.25 points. The decay removes about 9 % of the weight norm, which a network with
  normalisation layers largely compensates.
* **H2 (strong level, W2 and W4):** the strong decay pulls the network away from the pretrained solution. Expected direction: macro-F1 not better or lower and a higher
  minimum validation loss. The opposite result would indicate that the references are under-regularised.
* **H3 (calibration, secondary):** smaller weights, in particular in the classifier, give smaller logits and lower confidence; ECE and NLL may improve even if macro-F1 does not.
* **H4 (interaction):** A2 is already regularised by CutMix, C0 is not. If an effective decay helps at all, we expect it rather for ConvNeXt-Tiny. This is not a clean
  interaction test, because architecture and CutMix are confounded.

The hypotheses do not change the decision rule. Every outcome, including no effect or harm, is reported.

## 5. Evaluation (locked: configs/phase4_wd/selection_criteria.yaml, SHA-256 1a085388...)

Identical to Phases 3-4c: an arm replaces its reference only if the mean paired macro-F1 gain is >= 0.25 points, at least 7 of 10 paired seeds are better, mean accuracy
falls by at most 0.5 points and mean strict-subset macro-F1 does not fall. Two qualifying values: the higher mean wins if they differ by >= 0.25 points, otherwise the
higher Black-grass F1, then the smaller value. Reported next to the rule: median, 95 % paired t-intervals (n = 10, not adjusted for the four comparisons),
leave-one-seed-out range, fragility flag, balanced accuracy, per-class precision / recall / F1, confusion matrices. Secondary: ECE (15 equal-width bins), NLL, multiclass Brier, confidence of correct and wrong
predictions. Fitting rules as in Phase 4c (validation-loss rise, minimum validation loss).

**Treatment check (new, fixed here).** For each run: shrinkage by the decay alone up to the best and the last epoch (from the learning rates in history.csv) and the
L2 norm of backbone weights, classifier weights, normalisation scales, biases and layer scale in the best checkpoint. The independent verifier requires that the norm of
the backbone weights is smaller than in the reference of the same seed in all 40 runs. Between seeds this norm varies by about 0.4 % or less in the references, so a
decay that did not reach the weights would be detected. A failed check means that the experiment did not apply its treatment; it is not an outcome.

## 6. Reuse of the references

The 20 reference runs are not retrained. Their validation logits recovered in Phase 4b are reused after hash checks (`reference_logits_reuse.json`: 20/20, 0 label flips).
Phase 4d changes **no existing source file**; the only new package file is `src/plant_seedlings/phase4wd.py` (plan, gates, checks, analysis).
One historical test (`tests/test_phase4do_notebooks.py`) was changed before the runs, because the new module would otherwise enter a rebuild of the Phase-4c notebooks; the old version and the reason are archived in
`results/phase4_wd/preparation/` (`code_before_phase4d/`, `changed_earlier_files.json`).
`baseline_compatibility.json` compares today's code with the code embedded in the Kaggle notebooks that trained A2 (Phase 4) and C0 (Phase-3 extension).

## 7. Verification before training

Results are stored in `results/phase4_wd/preparation/`: unit and regression tests (`full_test_suite_log.txt`), mutation test, reference compatibility, synthetic smoke runs of W1-W4, two-pass
notebook rehearsals with an injected failure and a SIGKILL, stand-in run of the analysis and of the independent verifier, runtime estimate and the SHA-256 snapshot of all project files
(`files_before_the_runs_sha256.json`). On Kaggle the library, weight, configuration and re-evaluation gates and the GPU pre-flight (optimiser group, pure decay, decoupled update on real gradients,
cosine scaling, skipped steps of the gradient scaler) must pass before the first run starts.

The report generator (tables, figures, Word/PDF, Markdown) is adapted while the runs are executing. Criteria, analysis, independent verifier and hypotheses are in the snapshot and are not changed afterwards.

## 8. Limitations known in advance

1. **Decay on all parameters.** Biases, normalisation scales and layer scale are decayed as well. The official ConvNeXt code and timm exclude them (3c, 11a). This keeps the comparison with the
   references a single-factor comparison and is the more aggressive variant; the strong level is affected most. A negative result for W2 or W4 does not show that strong decay on weight matrices only would be harmful.
2. Decay acts toward zero, not toward the pretrained weights.
3. Two levels per architecture, no dose-response curve, no joint tuning with the learning rate. The literature reports that both interact (6a, 10a).
4. Early stopping selects the best epoch, so the decay actually applied differs between runs; it is reported per run.
5. The gradient scaler may skip single steps (float16 overflow); skipped steps do not decay and are not recorded. The reported shrinkage is therefore an upper bound.
6. Validation only: 950 images, which also drive early stopping, checkpoint choice and the selection in all earlier phases; +0.25 points correspond to about two images. Any selected value is
   optimistically biased. Four comparisons, no multiplicity correction. References come from earlier sessions.
7. Architecture, learning rate and CutMix are confounded in comparisons between the two architectures.

## 9. Kaggle

Two private T4 notebooks with 20 runs each (`psc-p4wd-efficientnet-b0-cutmix-wd`, `psc-p4wd-convnext-tiny-wd`), launch folders `results/phase4_wd/launch/<model>/`. Expected GPU time 11.0 h, conservative 12.7 h
(`runtime_estimate.json`). Quota on 2027-01-01: 0 h used, 30 h available, next refresh 2027-01-02 00:00 UTC. The launch without a further approval was authorised by the user for the case that preparation and GPU pre-flight
pass and the quota is sufficient.
