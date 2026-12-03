"""EXPLORATORY TEST CHECK: routing across fusion architectures. Learned routers are
fitted on VALIDATION and applied unchanged; CAMA scores use no labels."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cp3_benchmark import PLAN, SEEDS  # noqa: E402
from src.hsen.imputation_acquisition import imputation_scores  # noqa: E402
from src.hsen.routing import apply_routers, build_pair, evaluate, fit_routers, ranking_quality  # noqa: E402

evals, ranks = [], []
for fusion in ("husformer", "self_attention"):
    for ds, (exp, _, _, protocol, pairs) in PLAN.items():
        for s in SEEDS:
            run = Path("results/hsen") / exp / f"fus_{fusion}_mask30_seed{s}"
            V = pd.read_parquet(run / "subset_predictions_validation.parquet")
            T = pd.read_parquet(run / "subset_predictions_test.parquet")
            for a, t in pairs:
                pv, pt = build_pair(V, a, t, protocol), build_pair(T, a, t, protocol)
                imp = imputation_scores(run, "test", a, t, k=10)
                dis = pd.Series(imp["imputed_disagreement"], index=imp["sample_id"]).reindex(pt.table["sample_id"])
                assert dis.notna().all(), (fusion, ds, a, t)
                frozen_like = apply_routers(fit_routers(pv, seed=s), pt)
                scores = {"uncertainty_maxprob": frozen_like["uncertainty_maxprob"], "gain_logistic": frozen_like["gain_logistic"],
                          "cama_disagree": dis.to_numpy(), "oracle": frozen_like["oracle"]}
                tag = dict(fusion=fusion, dataset=ds, seed=s)
                evals.append(evaluate(pt, scores, seed=s).assign(**tag))
                ranks.append(ranking_quality(pt, scores).assign(**tag))
                print("done", fusion, ds, s, a, "->", t, flush=True)
pd.concat(evals).to_csv("results/hsen/post_fusion_EXPLORATORY_test_eval.csv", index=False)
pd.concat(ranks).to_csv("results/hsen/post_fusion_EXPLORATORY_test_rank.csv", index=False)
print("written")
