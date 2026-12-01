"""Deterministic actor-disjoint split for CREMA-D (no official split exists).

91 actors -> 63 train / 14 validation / 14 test, stratified by sex, seed 42.
Written once to a JSON file that the manifest builder reads, so the split is a
recorded artefact rather than something recomputed (and silently changed).
"""
import json, sys
import numpy as np, pandas as pd
demo = pd.read_csv(sys.argv[1]); out = sys.argv[2]
rng = np.random.default_rng(42)
split = {}
for sex, group in demo.groupby("Sex"):
    actors = rng.permutation(group["ActorID"].astype(str).to_numpy())
    n_val = int(round(len(actors) * 14 / 91)); n_test = int(round(len(actors) * 14 / 91))
    for i, actor in enumerate(actors):
        split[actor] = "validation" if i < n_val else "test" if i < n_val + n_test else "train"
counts = pd.Series(split).value_counts().to_dict()
json.dump({"seed": 42, "policy": "actor-disjoint, stratified by sex, 63/14/14 target",
           "counts": counts, "actors": dict(sorted(split.items()))}, open(out, "w"), indent=1)
print(counts, {s: demo.assign(sp=demo.ActorID.astype(str).map(split)).query("sp==@s").Sex.value_counts().to_dict() for s in ("train","validation","test")})
