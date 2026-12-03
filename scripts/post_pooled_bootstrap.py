"""Re-analysis of the confirmatory test outputs: one 95% interval per pair,
pooled over seeds.

Uses only what the confirmatory read already produced (the frozen masked-arm
routers, SHA-checked against FREEZE.json, applied to the same test exports).
Nothing is refitted and no new score is introduced. Each bootstrap resample
draws source recordings with replacement ONCE and applies that same resample
to all three seeds; the statistic is the seed-mean advantage of the primary
router at the primary budget, so the interval covers seed variation and
recording sampling together.
"""
import hashlib, json, pickle, sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.hsen.routing import Pair, apply_routers, build_pair, evaluate  # noqa: E402

FREEZE = Path("results/hsen/cp_freeze/FREEZE.json")
LOG = FREEZE.parent / "TEST_READ_LOG.jsonl"
import os
RESAMPLES, DRAWS = int(os.environ.get("RESAMPLES", 1000)), 200
DRY = os.environ.get("DRY") == "1"          # smoke test: no log entry, no output file
# ACTOR=1: CREMA-D only, clustered by ACTOR (the split's independent unit; the
# default group is actor x sentence x emotion), plus per-seed actor-clustered
# intervals with the same resample count and seeds as cp_test_read.py.
ACTOR = os.environ.get("ACTOR") == "1"
from src.hsen.routing import cluster_bootstrap_advantage  # noqa: E402
freeze = json.loads(FREEZE.read_text())
router, budget = freeze["primary_router"].split()[0], 0.25
entries = [e for e in freeze["entries"] if e["arm"] == "masked" and (not ACTOR or e["dataset"] == "cremad")]


def actor_of(sample_id: str) -> str:
    parts = sample_id.split("_")             # CREMA-D_<actor>_<sentence>_<emotion>_<level>
    assert parts[0] == "CREMA-D" and parts[1].isdigit(), sample_id
    return parts[1]

with (open(os.devnull, "w") if DRY else LOG.open("a")) as log:
    log.write(json.dumps({"event": "RE-ANALYSIS of confirmatory outputs (post-registration): pooled-seed cluster " +
                                   ("bootstrap CI for the frozen primary router; no refit, no new score" + ("; CREMA-D clustered by actor" if ACTOR else "")),
                          "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).isoformat(timespec="seconds")}) + "\n")

rows, per_seed = [], []
for (ds, anchor, target), group in pd.DataFrame(entries).groupby(["dataset", "anchor", "target"], sort=False):
    tables = []
    for e in group.sort_values("seed").to_dict("records"):
        blob = Path(e["router_file"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == e["router_sha256"], e["router_file"]
        pair = build_pair(pd.read_parquet(Path(e["run"]) / "subset_predictions_test.parquet"),
                          anchor, target, e["protocol"])
        score = apply_routers(pickle.loads(blob), pair)[router]
        table = pair.table.assign(_score=score).reset_index(drop=True)
        if ACTOR:
            table["group"] = table["sample_id"].map(actor_of)
            lo_s, hi_s = cluster_bootstrap_advantage(Pair(anchor, target, table.drop(columns="_score")), score,
                                                     budget=budget, resamples=RESAMPLES, seed=e["seed"])
            per_seed.append(dict(dataset=ds, anchor=anchor, target=target, seed=e["seed"], router=router,
                                 ci_low=lo_s, ci_high=hi_s, actors=table["group"].nunique()))
            print(per_seed[-1], flush=True)
        tables.append((e["seed"], table))
    point = np.mean([evaluate(Pair(anchor, target, t), {"r": t["_score"].to_numpy()}, budgets=(budget,),
                              draws=freeze["random_draws"], seed=s)["advantage"].iloc[0] for s, t in tables])
    labels = sorted(set.intersection(*(set(t["group"]) for _, t in tables)))
    members = [{g: idx.to_numpy() for g, idx in t.groupby("group").groups.items()} for _, t in tables]
    rng = np.random.default_rng(12345)
    values = []
    for _ in range(RESAMPLES):
        chosen = [labels[i] for i in rng.integers(0, len(labels), size=len(labels))]
        seed_values = []
        for (s, t), m in zip(tables, members):
            sample = t.iloc[np.concatenate([m[g] for g in chosen])].reset_index(drop=True)
            seed_values.append(evaluate(Pair(anchor, target, sample), {"r": sample["_score"].to_numpy()},
                                        budgets=(budget,), draws=DRAWS,
                                        seed=int(rng.integers(1 << 30)))["advantage"].iloc[0])
        values.append(float(np.mean(seed_values)))
    lo, hi = np.percentile(values, [2.5, 97.5])
    rows.append(dict(dataset=ds, anchor=anchor, target=target, router=router, budget=budget,
                     advantage_seed_mean=point, ci_low=lo, ci_high=hi, recordings=len(labels),
                     seeds=len(tables), resamples=RESAMPLES))
    print(rows[-1], flush=True)

suffix = "_cremad_actor" if ACTOR else ""
out = Path(os.devnull) if DRY else FREEZE.parent / f"TEST_primary_ci_pooled{suffix}.csv"
if ACTOR:
    pd.DataFrame(per_seed).to_csv(Path(os.devnull) if DRY else FREEZE.parent / "TEST_primary_ci_per_seed_cremad_actor.csv",
                                  index=False)
pd.DataFrame(rows).to_csv(out, index=False)
print("written", out)
