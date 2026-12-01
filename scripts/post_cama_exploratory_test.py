"""EXPLORATORY TEST CHECK of CAMA-style vs confidence (post-registration; labels never used by the scores)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cp3_benchmark import PLAN, SEEDS  # noqa: E402
from src.hsen.imputation_acquisition import imputation_scores  # noqa: E402
from src.hsen.routing import build_pair, evaluate, router_scores, ranking_quality  # noqa: E402

split = "test"  # EXPLORATORY: post-registration, not part of the frozen read
print("EXPLORATORY TEST CHECK (post-registration)", flush=True)
evals, ranks = [], []
for ds, (exp, masked, control, protocol, pairs) in PLAN.items():
    for arm, pat in (("masked", masked), ("unmasked_control", control)):
        for s in SEEDS:
            run = Path("results/hsen") / exp / pat.format(s)
            frame = pd.read_parquet(run / f"subset_predictions_{split}.parquet")
            for a, t in pairs:
                pair = build_pair(frame, a, t, protocol)
                imp = imputation_scores(run, split, a, t, k=10)
                m = pd.DataFrame({"sample_id": imp["sample_id"],
                                  "cama_gain": imp["imputed_confidence_gain"],
                                  "cama_disagree": imp["imputed_disagreement"]}).set_index("sample_id")
                m = m.reindex(pair.table["sample_id"])
                assert m.notna().all().all(), (ds, a, t, "imputation missing samples")
                base = router_scores(pair, seed=s)
                scores = {"uncertainty_maxprob": base["uncertainty_maxprob"], "gain_logistic": base["gain_logistic"],
                          "cama_gain": m["cama_gain"].to_numpy(), "cama_disagree": m["cama_disagree"].to_numpy(),
                          "oracle": base["oracle"]}
                tag = dict(dataset=ds, arm=arm, seed=s)
                evals.append(evaluate(pair, scores, seed=s).assign(**tag))
                ranks.append(ranking_quality(pair, scores).assign(**tag))
                print("done", ds, arm, s, a, "->", t, flush=True)
pd.concat(evals).to_csv("results/hsen/post_cama_EXPLORATORY_test_eval.csv", index=False)
pd.concat(ranks).to_csv("results/hsen/post_cama_EXPLORATORY_test_rank.csv", index=False)
print("written")
