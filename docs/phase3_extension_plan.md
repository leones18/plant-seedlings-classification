# Phase 3 extension: ten seeds per configuration (supplementary analysis)

**Status: launched on 2026-11-29 after approval; see `results/phase3_extension/launch/launch_record.md`.**

The extension was decided **after** the three-seed results (seeds 0–2) had been observed, to estimate training
variability more reliably. It is a **supplementary analysis**: not preregistered, not confirmatory, validation only. The
original three-seed analysis, report, paper assets, selection criteria and decisions stay unchanged.

## 1. Experiment matrix

| Arm | Architecture | Balancing | Learning rate | Existing seeds (kept) | New seeds | New runs |
|---|---|---|---|---|---|---:|
| B0 | EfficientNet-B0 | none (baseline) | 1e-3 | 0–2 | 3–9 | 7 |
| B1 | EfficientNet-B0 | weighted cross-entropy | 1e-3 | 0–2 | 3–9 | 7 |
| B2 | EfficientNet-B0 | weighted random sampling | 1e-3 | 0–2 | 3–9 | 7 |
| C0 | ConvNeXt-Tiny | none (baseline) | 1e-4 | 0–2 | 3–9 | 7 |
| B3 | ConvNeXt-Tiny | weighted cross-entropy | 1e-4 | 0–2 | 3–9 | 7 |
| B4 | ConvNeXt-Tiny | weighted random sampling | 1e-4 | 0–2 | 3–9 | 7 |

42 new runs (21 per architecture); 60 runs in the complete comparison.

## 2. Controls

| Control | How it is ensured |
|---|---|
| Configurations | every new run resolves to the original seed-0 configuration of its arm except the seed (`configs/phase3/reference/`, copied from the original run outputs; local test and notebook gate); the new baseline configuration is also compared with the three original Phase-2 runs |
| Command | same `scripts/train.py` call and overrides (`seed`, `train.lr`, `data.num_workers=4`, `device`) as in Phase 2 and Phase 3 |
| Training code | unchanged. Phase 2 → 3 changes concern the balancing option and logging only; for strategy "none" the Phase-2 code and today's code give bit-identical results (section 3) |
| Split, preprocessing, augmentation, strict subset | pinned fingerprint `d98495d8…fbc5fd1`; unchanged files |
| Library versions | gate: python, torch, torchvision, timm, numpy, scikit-learn, CUDA and cuDNN equal to the original baseline runs, otherwise no training |
| GPU | gate: Tesla T4 |
| Pretrained weights | gate: SHA-256 and repository commit of `model.safetensors` (Hugging Face repositories last modified 2025-01-21, before Phase 2) |
| End-to-end reproduction | gate: the three original baseline checkpoints are re-evaluated; at most 2 of 950 labels may differ and the top probability by at most 0.01 |
| Pre-flight | the verified `scripts/phase3_preflight.py`, unchanged |
| Tuning | none; no comparison or selection is computed on Kaggle |

New in this extension (no change to training): `src/plant_seedlings/extension.py`, `ext_stats.py`,
`scripts/phase3_ext.py`, `phase3_ext_analysis.py`, `build_phase3_ext_notebook.py`, the reference configurations, the
extended criteria file and `tests/test_phase3_extension.py`.

**Not controllable:** new runs come from a new Kaggle session and possibly a different container image (the original
baselines and the Phase-3 runs already used two different images with identical library versions); cuDNN is
non-deterministic. For seeds 3–9 each baseline and its balanced arms share one session.

## 3. Baseline equivalence of the training code

The Phase-2 effective code (dataset version 4 plus the overlay embedded in the Phase-2 notebook) equals the local
snapshot taken before Phase 3, byte for byte (`src/`). Since then only `data/dataloaders.py` (optional sampler),
`training/engine.py` (counts the drawn classes), `training/trainer.py` (optional class weights and balancing files) and
the version string changed; configurations, split files and `train.py` are unchanged.

Test (CPU, synthetic data, deterministic, 4 data-loader workers, 3 epochs): old and new code, EfficientNet-B0 and
ConvNeXt-Tiny without balancing, seeds 0 and 3 – history, predictions and **all weights bit-identical in 4 of 4
cases** (360 / 182 tensors); a different seed gives different weights (negative control). The test uses random
initialisation and small images; it shows equal behaviour of the code path, not of the GPU environment (covered by the
notebook gates). Record: `results/phase3_extension/preparation/`.

## 4. Extended selection rule (fixed before any new run)

File `configs/phase3/selection_criteria_extension.yaml`, fixed 2026-11-29T00:52Z, SHA-256
`5439ef94e0dedbc5f2c21a5050a5fe979ef7fec9b80abb92b1d6535a1900869b` (locked in `.sha256`; checked by the notebooks and
the analysis). Applied per architecture to **all ten seeds**; a balanced arm qualifies only if all four hold:

1. mean paired macro-F1 gain at least **+0.25 points**;
2. macro-F1 higher than the baseline in **at least 7 of 10** seeds;
3. mean accuracy not more than **0.5 points** lower;
4. mean strict-subset macro-F1 **not lower**.

If both arms qualify, the original tie rule applies (primary difference below 0.25 points → higher Black-grass F1, then
weighted loss). No decision is taken on incomplete seeds. The thresholds will not be changed after seeing new results.
The rule is not a significance test, and the 95 % intervals are not part of it.

## 5. Analysis plan (fixed before any new run; `ext_stats.py`)

For three seed sets – original 0–2, new 3–9 and all 0–9:

- per arm and metric: mean, sample SD, median, minimum, maximum (macro-F1, accuracy, balanced accuracy, the three strict
  scores, minority-class recall, Black-grass precision / recall / F1, both grass confusions, best epoch, epochs, time);
- per-class precision, recall and F1;
- paired per-seed differences to the baseline of the same architecture;
- two-sided **95 % t-interval** of the mean paired difference, d̄ ± t(0.975, n−1) · s / √n (t = 2.262 for n = 10);
- selection decisions (original rule on 0–2, extended rule on 0–9) and a table comparing both analyses.

Assumptions and limitations of the intervals: differences independent across seeds and roughly normal (not testable with
n ≤ 10); a seed varies only head initialisation, data order or sampling, augmentation and GPU non-determinism, while
split and validation images are fixed – the interval does not describe performance on new images; no multiplicity
adjustment across arms and metrics; the extension was chosen after seeing seeds 0–2, which are part of the ten-seed
estimate (the seeds-3–9 results are the sensitivity analysis not affected by that choice); checkpoints selected on the
same validation set; for seeds 0–2 baseline and balanced runs come from different sessions; pairing is tight for
weighted loss (same sample order as the baseline) and looser for sampling.

## 6. Execution

Notebooks (generated; self-contained code overlay):

| Notebook | Content |
|---|---|
| `notebooks/phase3/extension/kaggle_phase3_ext_efficientnet_b0_seeds3-9.ipynb` | B0, B1, B2 × seeds 3–9 |
| `notebooks/phase3/extension/kaggle_phase3_ext_convnext_tiny_seeds3-9.ipynb` | C0, B3, B4 × seeds 3–9 |

Each: private, GPU T4 x2, Internet on, inputs `plant-seedlings-classification`, `plant-seedlings-code` v4, output of
`notebook428cc7fd3f` v1.

- **Immediate saving:** each run directory receives checkpoint, metrics, predictions, configuration, history, strict
  metrics and `train.log`; after checking them a marker `run_complete.json` with SHA-256 of every file is written.
- **Failures:** a failed, hung (45 min limit) or invalid run is moved to `failed/` (nothing deleted) and the next one
  starts. After three consecutive failures no further run starts.
- **Order:** interleaved by seed, so an incomplete session still contains complete paired seeds.
- **Time budget:** no new run starts if it might not finish within 11 h (Kaggle limit 12 h).
- **Resume:** attach the output of the earlier version as an input and run again; runs whose marker, files,
  configuration, libraries and predictions verify are copied, the others trained. The earlier output is not modified.
  A run interrupted in the middle is repeated from its first epoch. If Kaggle does not offer a notebook its own output
  as input, import the file into a new notebook and attach the old notebook's output there.
- **No overwriting:** seeds 0–2 are rejected by the code; every notebook version has its own output; local backups go
  into new folders.
- **Residual risk:** if Kaggle itself destroys a session (infrastructure failure, hard time limit), the output of that
  version may be lost; resumption then starts from the last saved version.

## 7. Kaggle limits and estimates (checked 2026-11-29)

| Limit | Value | Source |
|---|---|---|
| GPU quota | 30 h per week; 3.51 h used, **26.49 h free**; reset 2026-12-05 00:00 UTC | `kaggle quota` |
| Runtime per GPU session | 12 h; "Save & Run All" must finish within it | Kaggle docs "Notebooks" |
| Saved output | 20 GB in `/kaggle/working` | Kaggle docs "Notebooks" |
| Concurrent GPU batch sessions | 2 (plus 1 interactive) | Kaggle staff announcement, several years old; not restated in current docs – confirm at launch |
| Output file count | an unofficial figure of about 500 exists; not confirmed. Each notebook stored 346 files in the rehearsal | community report |

Quota accounting: the 3.51 h used equal the summed wall time of the six earlier Phase-3 sessions, so a T4 x2 session
counts its wall time once; queued sessions did not count.

| | EfficientNet-B0 | ConvNeXt-Tiny | Both |
|---|---:|---:|---:|
| Expected session time | 6.3 h | 5.4 h | **11.6 h of quota** |
| Upper bound (all 30 epochs, slowest epoch time, 25 % slower session) | 8.3 h | 7.9 h | 16.2 h |
| New checkpoints | 0.34 GB | 2.34 GB | |

Basis: epoch times and epoch counts of the earlier runs (29–37 s per epoch, 20 s overhead per run) plus 10 minutes of
setup, gates and verification (`results/phase3_extension/preparation/runtime_estimate.json`). If both run at once, wall-clock time is that of the longer session.

## 8. Verification before launch

| Check | Result |
|---|---|
| Complete local test suite (CPU) | **253 / 253** passed (207 earlier, 38 extension, 8 notebook tests) |
| Do the extension tests detect faults? | 16 deliberately broken versions of the orchestrator and statistics: 16 detected (one only after adding a test for a run whose follow-up evaluation crashes) |
| Baseline equivalence, Phase-2 code vs. current code | bit-identical in 4 of 4 cases (section 3) |
| Configurations of seeds 3–9 vs. original runs | all six arms: only the seed differs |
| Reference configurations | byte-identical to the original run files |
| Notebook code | both carry the same overlay, equal to the repository; every file that the executed Phase-3 notebooks embedded is unchanged |
| Rehearsal of both notebooks (CPU, synthetic data, two passes) | PASS for both: pass 1 with one injected failure ends normally with 8 verified runs and reports "incomplete"; pass 2 copies those 8, trains the other 13, all 21 complete and verified; pass-1 output unchanged; unit tests inside the notebook 102 passed, 1 skipped (needs the local backup) |
| Re-evaluation gate in the rehearsal | reproduced the three stand-in baseline checkpoints |
| Ten-seed analysis on the existing three seeds | reproduces the published means, SDs (90 values) and paired differences; interval equals scipy; 108 / 108 condition checks; no extended decision without all seeds |

**Not testable before launch:** the Tesla T4 environment itself; the pretrained-weight gate on a real download (logic
unit-tested only; expected hashes read from the Hugging Face API); the tolerance of the re-evaluation gate on the GPU;
whether Kaggle still allows two concurrent GPU batch sessions; whether the current container image has the same library
versions. Each of the first four checks that fails stops before training (cost: about ten minutes of quota).

In the rehearsal the gates ran in report-only mode and the GPU, environment, pinned-split and baseline-score checks and
the data paths were replaced; the failures reported there (no T4, synthetic data paths, no pretrained weights, noisy
sampler statistics on the tiny data set) are expected.

**Recommendation: GO**, with these conditions at launch: (1) watch both sessions until "gates passed" (about 10
minutes) before leaving them overnight; (2) if the library gate fails, do not relax it – create the notebook as a copy
of the earlier full notebook with its original environment, after approval; (3) if Kaggle refuses the second session,
run the two notebooks one after the other.

### Launch procedure

1. For each notebook file: new private Kaggle notebook, *File → Import Notebook*.
2. Inputs: competition `plant-seedlings-classification`, dataset `plant-seedlings-code` (version 4), notebook output
   `notebook428cc7fd3f` (version 1). Accelerator *GPU T4 x2*, Internet on.
3. After approval: *Save Version → Save & Run All* with GPU for both.

## 9. After the runs

1. Check both final `RUN STATUS` lines; if incomplete, resume.
2. Download both outputs with the Kaggle CLI into **new** folders `results/kaggle_backup/phase3ext_*`, write a manifest.
3. `scripts/phase3_ext_analysis.py --extension <eff> --extension <conv> --out results/phase3_extension/analysis`.
4. Independent re-check of the numbers, then a supplementary report; the three-seed report stays as it is.
