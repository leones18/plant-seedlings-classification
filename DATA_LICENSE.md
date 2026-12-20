# License of dataset-derived files

This repository does **not** contain any Plant Seedlings images. It does contain files that were derived from the dataset's annotations
(image file names together with class labels, split membership or per-image outcomes of the experiments).

The Plant Seedlings Dataset (Aarhus University; used in the Kaggle competition *Plant Seedlings Classification*) states on its
[dataset page](https://vision.eng.au.dk/plant-seedlings-dataset/): *"The images and annotations are distributed under the Creative Commons
BY-SA license. All use of the data and derived work, including, but not limited to, trained algorithms and machine learning models requires
full citation."*

Accordingly, the dataset-derived files listed below are made available under the
[Creative Commons Attribution-ShareAlike 4.0 International license (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/legalcode),
with attribution to the dataset authors:

> T. M. Giselsson, R. N. Jørgensen, P. K. Jensen, M. Dyrmann, H. S. Midtiby, *A Public Image Database for Benchmark of Plant Seedling
> Classification Algorithms*, arXiv:1711.05458, 2017. Dataset: https://vision.eng.au.dk/plant-seedlings-dataset/

## Files covered by CC BY-SA 4.0

Every file that names individual dataset images, in particular:

- `splits/v2_grouped/*.csv` (split lists) and `splits/v2_grouped/split_manifest.json`
- `configs/duplicate_pairs.csv`, `configs/review_pairs.csv`, `configs/swap_exclusions.csv`, `configs/val_strict_subset.csv`
- `results/phase1_run2/**` and `results/phase1_run3/**` (duplicate candidates, review tables, alternative split proposals)
- `results/*/analysis/misclassified_images.csv`, `results/*/analysis/image_changes.csv` (per-image outcomes)
- `paper_assets/tables/*_error_images.csv`, `paper_assets/figures/*persistent_errors_data.csv`
- `docs/phase1_report.md` (lists individual image names)

Derivatives of these files must carry the same license and the attribution above.

## Everything else

All other files (source code, scripts, tests, notebooks, configuration files, aggregated result tables without image names, figures and
documentation) are covered by the MIT license in [`LICENSE`](LICENSE).

## Not redistributed

The images, the Kaggle test set, the competition sample submission and pretrained model weights are not part of this repository. Use of the
competition data is governed by the [Kaggle competition rules](https://www.kaggle.com/competitions/plant-seedlings-classification/rules),
which every user has to accept before downloading the data.
