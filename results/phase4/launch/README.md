# Phase 4 launch folders (prepared, NOT pushed)

Each folder holds the notebook and the `kernel-metadata.json` (private, GPU, internet on, inputs `plant-seedlings-code`,
`notebook428cc7fd3f`, competition, the pinned Docker image of the Phase-3 sessions). Nothing has been uploaded or run.

Browser route (as in Phase 3): Kaggle > New Notebook > File > Import notebook > the `.ipynb`; Settings: Accelerator GPU T4 x2,
Internet on, add the three inputs above, Save Version > Save & Run All. CLI route (as the Phase-3 extension, only after approval):
`kaggle kernels push -p results/phase4/launch/<model> --accelerator NvidiaTeslaT4`.
Start the second notebook only after the first has finished.
