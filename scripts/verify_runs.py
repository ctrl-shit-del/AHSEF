"""Verify finished runs before any of their numbers are used.

For every run directory given (glob patterns allowed), checks:
  1. training finished: run_summary.json + checkpoints/best.pt exist
  2. the recorded config matches what was requested (fusion, dropout, flags)
  3. no test artefact exists unless the run is in the frozen test-read set
  4. the validation export exists, has one row per (sample, subset) for every
     subset, no duplicates, finite logits, and its full-modality subset agrees
     with the trainer's own validation predictions (argmax >= 0.995)
Exits non-zero on any failure, printing every failure.

    python scripts/verify_runs.py --expect fusion=husformer --expect modality_dropout=0.3 \
        'results/hsen/*/fus_husformer_mask30_seed*'
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FROZEN = Path("results/hsen/cp_freeze/FREEZE.json")


def check(run: Path, expect: dict) -> list[str]:
    problems = []
    summary_path = run / "run_summary.json"
    if not summary_path.exists() or not (run / "checkpoints/best.pt").exists():
        return [f"{run}: training did not finish (summary or best.pt missing)"]
    summary = json.loads(summary_path.read_text())
    flat = {**summary.get("trainer_config", {}), **summary.get("loss_config", {}),
            **summary.get("model_config", {})}
    for key, value in expect.items():
        got = flat.get(key)
        if str(got) != value:
            problems.append(f"{run}: {key}={got!r}, expected {value!r}")

    frozen_runs = {e["run"] for e in json.loads(FROZEN.read_text())["entries"]} if FROZEN.exists() else set()
    tests = [p for p in run.rglob("*test*") if p.is_file()]
    if tests and str(run) not in frozen_runs:
        problems.append(f"{run}: unexpected test artefacts {[p.name for p in tests][:3]}")

    export = run / "subset_predictions_validation.parquet"
    if not export.exists():
        return problems + [f"{run}: no validation export"]
    frame = pd.read_parquet(export)
    modalities = tuple(summary["model_config"]["modalities"])
    expected_subsets = {"+".join(c) for r in range(1, len(modalities) + 1)
                        for c in itertools.combinations(modalities, r)}
    if set(frame["subset"]) != expected_subsets:
        problems.append(f"{run}: subsets {sorted(set(frame['subset']))} != {sorted(expected_subsets)}")
    if frame.duplicated(["sample_id", "subset"]).any():
        problems.append(f"{run}: duplicated (sample, subset) rows")
    logits = frame[[c for c in frame.columns if c.startswith("logit_")]].to_numpy()
    if not np.isfinite(logits).all():
        problems.append(f"{run}: non-finite logits in export")
    full = frame[frame["subset"] == "+".join(modalities)].set_index("sample_id")
    trainer = pd.read_parquet(run / "validation_predictions.parquet").set_index("sample_id")
    shared = trainer.index.intersection(full.index)
    if len(shared) < 0.97 * len(trainer):
        problems.append(f"{run}: export covers {len(shared)}/{len(trainer)} validation samples")
    agree = (full.loc[shared, "predicted_id"].to_numpy() == trainer.loc[shared, "predicted_id"].to_numpy()).mean()
    if agree < 0.995:
        problems.append(f"{run}: export vs trainer argmax agreement {agree:.4f} < 0.995")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--expect", action="append", default=[], help="key=value (repeatable)")
    args = parser.parse_args()
    expect = dict(item.split("=", 1) for item in args.expect)
    runs = sorted({Path(p) for pattern in args.patterns for p in glob.glob(pattern)})
    if not runs:
        print("no runs matched"); return 1
    failures = [p for run in runs for p in check(run, expect)]
    print(f"checked {len(runs)} runs: {'ALL OK' if not failures else f'{len(failures)} problem(s)'}")
    for line in failures:
        print("  FAIL", line)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
