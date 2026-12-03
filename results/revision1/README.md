# First design record (first locked evaluation, seeds 42–44)

- `BASELINES_LOCKED_v3.json`: model selection, encoders, environment and source-tree checksum, fixed before any test read.
- `FREEZE.json`: the confirmatory design (primary metric, router, budgets) and SHA-256 of every model and router.
- `TEST_READ_LOG.jsonl`: the recorded test reads, the first of which is the confirmatory one.

The frozen routers themselves are not included: they are models fitted on features of the licensed corpora.
The second design record is in `../revision2/FREEZE2.json` (doi:10.5281/zenodo.24683982).
