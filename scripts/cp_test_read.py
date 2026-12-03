"""Apply the FROZEN routers, unchanged, to the test exports. Run once.

Every router is loaded from its frozen pickle after its SHA-256 is checked
against FREEZE.json; nothing is refitted. Outputs go next to the freeze.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.hsen.routing import (  # noqa: E402
    apply_routers, build_pair, cluster_bootstrap_advantage, evaluate, ranking_quality,
)

FREEZE = Path("results/hsen/cp_freeze/FREEZE.json")


def main() -> int:
    freeze = json.loads(FREEZE.read_text())
    primary_router = freeze["primary_router"].split()[0]
    evals, ranks, cis = [], [], []
    for entry in freeze["entries"]:
        router_file = Path(entry["router_file"])
        if hashlib.sha256(router_file.read_bytes()).hexdigest() != entry["router_sha256"]:
            raise SystemExit(f"Frozen router changed: {router_file}")
        fitted = pickle.loads(router_file.read_bytes())
        test = pd.read_parquet(Path(entry["run"]) / "subset_predictions_test.parquet")
        pair = build_pair(test, entry["anchor"], entry["target"], entry["protocol"])
        scores = apply_routers(fitted, pair)
        tag = {k: entry[k] for k in ("dataset", "arm", "seed")}
        evals.append(evaluate(pair, scores, budgets=tuple(freeze["budgets"]),
                              draws=freeze["random_draws"], seed=entry["seed"]).assign(**tag))
        ranks.append(ranking_quality(pair, scores).assign(**tag))
        lo, hi = cluster_bootstrap_advantage(pair, scores[primary_router], budget=0.25,
                                             resamples=1000, seed=entry["seed"])
        cis.append(dict(**tag, anchor=entry["anchor"], target=entry["target"],
                        router=primary_router, ci_low=lo, ci_high=hi))
        print(f"  {entry['dataset']} {entry['arm']} {entry['seed']} {entry['anchor']}->{entry['target']}",
              flush=True)
    out = FREEZE.parent
    pd.concat(evals).to_csv(out / "TEST_routing_per_seed.csv", index=False)
    pd.concat(ranks).to_csv(out / "TEST_ranking_per_seed.csv", index=False)
    pd.DataFrame(cis).to_csv(out / "TEST_primary_ci_per_seed.csv", index=False)
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
