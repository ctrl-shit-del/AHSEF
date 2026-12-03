# Review-round experiments (second locked evaluation)

`AHSEF_revision_kaggle.ipynb` runs the experiments added in the review round on Kaggle (GPU T4 x2), one stage per
session: `inventory` → `prepare` → `train` → `fit` → `lock` → `test` → `report`, plus the exploratory `asr` stage and `pvalues`, which recomputes the bootstrap and Holm-adjusted
p-values for H1–H4 from the frozen routers and test exports (`results/revision2/test2_pvalues.csv`).
Set `STAGE` in the first cell; each session's output is attached as input to the next. `revision_lib.py` is the
library the notebook writes at run time, kept here so its SHA-256 can be checked against `FREEZE2.json`.

The hypotheses, seeds and checksums were fixed in `results/revision2/FREEZE2.json` and deposited on Zenodo
(doi:10.5281/zenodo.24683982) before the test split was read; the read is logged in `TEST_READ_LOG2.jsonl`.
Aggregate results are in `results/revision2/`.

No raw data, features or manifests are included. IEMOCAP is distributed by USC SAIL under a licence that forbids
redistribution; CMU-MOSEI, MELD and CREMA-D must be obtained from their own sources.
