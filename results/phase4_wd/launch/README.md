# Phase 4d launch folders (prepared, NOT pushed)

Each folder holds the notebook and the `kernel-metadata.json` (private, GPU T4, internet on, inputs: dataset `plant-seedlings-code`, the
output of `notebook428cc7fd3f` (original Phase-2 baselines, read by the original-baseline and re-evaluation gates), the competition, the
pinned Docker image of the earlier sessions). The reference runs A2 / C0 are not attached: they are not retrained, and their validation
logits recovered in Phase 4b are reused locally. Nothing has been uploaded or run.

CLI route (after all local checks): `kaggle kernels push -p results/phase4_wd/launch/<model> --accelerator NvidiaTeslaT4`
(one session per architecture; Kaggle allows two concurrent batch GPU sessions, but queued sessions can wait for hours - Phase 4: up to
about 4.5 h). Browser route: Kaggle > New Notebook > File > Import notebook > the `.ipynb`; Settings: GPU T4 x2, Internet on, add the inputs of
`kernel-metadata.json`, Save Version > Save & Run All. Read the final line `RUN STATUS:` of each notebook.
