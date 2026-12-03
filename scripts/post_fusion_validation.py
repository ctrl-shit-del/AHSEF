"""Post-registration: do the routing conclusions hold across fusion architectures? VALIDATION only."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cp3_benchmark import PLAN, SEEDS  # noqa: E402
from src.hsen.imputation_acquisition import imputation_scores  # noqa: E402
from src.hsen.routing import build_pair, evaluate, ranking_quality, router_scores  # noqa: E402

evals, ranks = [], []
for fusion in ("husformer", "self_attention"):
    for ds, (exp, _, _, protocol, pairs) in PLAN.items():
        for s in SEEDS:
            run = Path("results/hsen") / exp / f"fus_{fusion}_mask30_seed{s}"
            frame = pd.read_parquet(run / "subset_predictions_validation.parquet")
            for a, t in pairs:
                pair = build_pair(frame, a, t, protocol)
                imp = imputation_scores(run, "validation", a, t, k=10)
                dis = pd.Series(imp["imputed_disagreement"], index=imp["sample_id"]).reindex(pair.table["sample_id"])
                assert dis.notna().all(), (fusion, ds, a, t)
                base = router_scores(pair, seed=s)
                scores = {"uncertainty_maxprob": base["uncertainty_maxprob"], "gain_logistic": base["gain_logistic"],
                          "cama_disagree": dis.to_numpy(), "oracle": base["oracle"]}
                tag = dict(fusion=fusion, dataset=ds, seed=s)
                evals.append(evaluate(pair, scores, seed=s).assign(**tag))
                ranks.append(ranking_quality(pair, scores).assign(**tag))
                print("done", fusion, ds, s, a, "->", t, flush=True)
pd.concat(evals).to_csv("results/hsen/post_fusion_validation_eval.csv", index=False)
pd.concat(ranks).to_csv("results/hsen/post_fusion_validation_rank.csv", index=False)
print("written")
