# Phase 4b launch folders (prepared, NOT pushed)

Each folder holds the notebook and the `kernel-metadata.json` (private, GPU, internet on, inputs: dataset `plant-seedlings-code`, the
reference outputs listed under `kernel_sources` (`notebook428cc7fd3f` = original Phase-2 baselines, plus the output of the notebook that holds
the reference runs of that architecture), the competition, the pinned Docker image of the earlier sessions). Nothing has been uploaded or run.

CLI route (only after approval): `kaggle kernels push -p results/phase4_ls/launch/<model> --accelerator NvidiaTeslaT4`
(one session per architecture; Kaggle allows two concurrent batch GPU sessions, but queued sessions can wait for hours - Phase 4: up to
about 4.5 h). Browser route: Kaggle > New Notebook > File > Import notebook > the `.ipynb`; Settings: GPU T4 x2, Internet on, add the inputs of
`kernel-metadata.json`, Save Version > Save & Run All. Read the final line `RUN STATUS:` of each notebook.
`kernel_sources` without a version use the latest version of that notebook: `psc-p4-efficientnet-b0-mixup-cutmix` must resolve to version 3
(the only version with output), `psc-p3ext-convnext-tiny-seeds-3-9` to version 1.
