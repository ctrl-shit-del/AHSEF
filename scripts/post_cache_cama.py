"""Cache per-sample CAMA-style scores (validation + EXPLORATORY test) for curves and multi-choice."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cp3_benchmark import PLAN, SEEDS  # noqa: E402
from src.hsen.imputation_acquisition import imputation_scores  # noqa: E402

EXTRA = {"meld": [("text", "audio+text"), ("text", "video+text"), ("text", "audio+video+text")]}
rows = []
for ds, (exp, masked, control, protocol, pairs) in PLAN.items():
    for arm, pat in (("masked", masked), ("unmasked_control", control)):
        for s in SEEDS:
            run = Path("results/hsen") / exp / pat.format(s)
            for split in ("validation", "test"):
                for a, t in sorted(set(pairs) | set(EXTRA.get(ds, []))):
                    r = imputation_scores(run, split, a, t, k=10)
                    rows.append(pd.DataFrame({"dataset": ds, "arm": arm, "seed": s, "split": split, "anchor": a,
                                              "target": t, "sample_id": r["sample_id"],
                                              "cama_gain": r["imputed_confidence_gain"],
                                              "cama_disagree": r["imputed_disagreement"]}))
                    print("cached", ds, arm, s, split, a, "->", t, flush=True)
pd.concat(rows).to_parquet("results/hsen/post_cama_scores_cache.parquet", index=False)
print("written")
