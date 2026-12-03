"""Pooled 95% intervals for confidence routing in the cascade control (review,
exploratory re-analysis of the cascade test outputs; no new model or score).

Same design as post_pooled_bootstrap.py: each resample draws clusters once (the
14 test actors for CREMA-D, dialogues for IEMOCAP and MELD, videos for CMU-MOSEI)
and averages the three seeds inside it. The random baseline is the exact expected
accuracy of a uniform random selection of the same number of available samples,
so no random draws are needed. Writes results/hsen/post_cascade_pooled_ci.csv.
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp3_benchmark import PLAN, SEEDS  # noqa: E402
from post_cascade_knn import STANDALONE, cascade_pair  # noqa: E402
from src.hsen.routing import _buy_mask, build_pair  # noqa: E402

ROOT, BUDGET, RESAMPLES = Path("results/hsen"), 0.25, 1000
LOG = ROOT / "cp_freeze" / "TEST_READ_LOG.jsonl"


def advantage(t: pd.DataFrame, seed: int) -> float:
    a, g, av = t["anchor_correct"].to_numpy(float), (t["target_correct"] - t["anchor_correct"]).to_numpy(float), t["available"].to_numpy()
    k = min(int(round(BUDGET * len(t))), int(av.sum()))
    mask = _buy_mask(1.0 - t["max_probability"].to_numpy(), av, BUDGET, np.random.default_rng(seed + 1))
    routed = (a + g * mask).mean()
    expected_random = a.mean() + (k / av.sum()) * g[av].sum() / len(t)
    return routed - expected_random


def cluster_of(ds, t):
    return t["sample_id"].str.split("_").str[1].to_numpy() if ds == "cremad" else t["group"].to_numpy()


with LOG.open("a") as log:
    log.write(json.dumps({"event": "RE-ANALYSIS of the cascade-control test outputs (review): pooled-seed cluster "
                          "bootstrap intervals for confidence routing; no new model or score",
                          "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).isoformat(timespec="seconds")}) + "\n")
rows = []
for ds, (exp, masked, control, protocol, pairs) in PLAN.items():
    for anchor, target in pairs:
        for setup, pat in (("cascade_masked_full", masked), ("cascade_unmasked_full", control), ("joint_masked (paper)", masked)):
            tables = []
            for s in SEEDS:
                full = pd.read_parquet(ROOT / exp / pat.format(s) / "subset_predictions_test.parquet")
                if setup.startswith("cascade"):
                    stand = pd.read_parquet(ROOT / exp / STANDALONE[(ds, anchor)].format(s) / "subset_predictions_test.parquet")
                    tables.append((s, cascade_pair(stand, full, anchor, target, protocol).table))
                else:
                    tables.append((s, build_pair(full, anchor, target, protocol).table))
            point = np.mean([advantage(t, s) for s, t in tables])
            clusters = [cluster_of(ds, t) for _, t in tables]
            labels = sorted(set.intersection(*(set(c) for c in clusters)))
            members = [{g: np.flatnonzero(c == g) for g in labels} for c in clusters]
            rng, boots = np.random.default_rng(12345), []
            for _ in range(RESAMPLES):
                pick = [labels[i] for i in rng.integers(0, len(labels), len(labels))]
                boots.append(np.mean([advantage(t.iloc[np.concatenate([m[g] for g in pick])].reset_index(drop=True), s)
                                      for (s, t), m in zip(tables, members)]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(dict(dataset=ds, anchor=anchor, target=target, setup=setup, advantage_points=point * 100,
                             ci_low=lo * 100, ci_high=hi * 100, clusters=len(labels), excludes_zero=bool(lo > 0 or hi < 0)))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "post_cascade_pooled_ci.csv", index=False)
print("written")
