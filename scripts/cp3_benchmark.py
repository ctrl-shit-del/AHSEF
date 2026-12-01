"""CP3: evaluate every acquisition router on every pre-declared anchor -> target pair.

Reads only ``subset_predictions_validation.parquet`` exports. The primary metric,
declared before any result was seen, is the advantage over a random spend at a
25% budget; everything else is secondary.

    python scripts/cp3_benchmark.py --out results/hsen/cp3_benchmark
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.hsen.routing import (  # noqa: E402
    DEFAULT_BUDGETS, build_pair, cluster_bootstrap_advantage, evaluate, ranking_quality,
    router_scores,
)

SEEDS = (42, 43, 44)
PRIMARY_BUDGET = 0.25

#: dataset -> (experiment, masked run pattern, unmasked control pattern, protocol, pairs)
PLAN = {
    "iemocap": ("iemocap_erc6", "cp3_iemocap_mask30_seed{}", "iemocap_audio_text_stable_seed{}",
                "classification", [("text", "audio+text"), ("audio", "audio+text")]),
    "meld": ("meld_emotion7", "cp3_meld_mask30_seed{}", "meld_audio_video_text_noweights_seed{}",
             "classification", [("text", "audio+text"), ("text", "video+text"),
                                ("text", "audio+video+text"), ("audio+text", "audio+video+text")]),
    "mosei": ("mosei_sentiment", "cp3_mosei_mask30_seed{}", "mosei_rbp_audio_video_text_seed{}",
              "sign", [("text", "audio+text"), ("text", "video+text"),
                       ("audio+text", "audio+video+text")]),
    "cremad": ("cremad_emotion6", "cp3_cremad_mask30_seed{}", "cremad_audio_video_base_seed{}",
               "classification", [("audio", "audio+video"), ("video", "audio+video")]),
}


def load_export(experiment: str, run: str) -> pd.DataFrame | None:
    path = Path("results/hsen") / experiment / run / "subset_predictions_validation.parquet"
    if not path.exists():
        return None
    meta_path = path.with_name("subset_predictions_validation.meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta.get("split") != "validation":
        raise SystemExit(f"{path} is not a validation export")
    return pd.read_parquet(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/hsen/cp3_benchmark"))
    parser.add_argument("--datasets", nargs="*", default=list(PLAN))
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    all_eval, all_rank, all_ci = [], [], []
    for dataset in args.datasets:
        experiment, masked, control, protocol, pairs = PLAN[dataset]
        for arm, pattern in (("masked", masked), ("unmasked_control", control)):
            for seed in SEEDS:
                frame = load_export(experiment, pattern.format(seed))
                if frame is None:
                    print(f"  [skip] {dataset} {arm} seed {seed}: no export")
                    continue
                for anchor, target in pairs:
                    pair = build_pair(frame, anchor, target, protocol)
                    scores = router_scores(pair, seed=seed)
                    tag = dict(dataset=dataset, arm=arm, seed=seed)
                    all_eval.append(evaluate(pair, scores, budgets=DEFAULT_BUDGETS, seed=seed).assign(**tag))
                    all_rank.append(ranking_quality(pair, scores).assign(**tag))
                    if arm == "masked":
                        for router in ("uncertainty_maxprob", "class_rule", "gain_logistic"):
                            lo, hi = cluster_bootstrap_advantage(
                                pair, scores[router], budget=PRIMARY_BUDGET,
                                resamples=args.bootstrap, seed=seed)
                            all_ci.append(dict(**tag, anchor=anchor, target=target,
                                               router=router, ci_low=lo, ci_high=hi))
                print(f"  done {dataset} {arm} seed {seed}")

    evals = pd.concat(all_eval, ignore_index=True)
    ranks = pd.concat(all_rank, ignore_index=True)
    cis = pd.DataFrame(all_ci)
    evals.to_csv(args.out / "evaluation_per_seed.csv", index=False)
    ranks.to_csv(args.out / "ranking_per_seed.csv", index=False)
    cis.to_csv(args.out / "bootstrap_ci_per_seed.csv", index=False)

    keys = ["dataset", "arm", "anchor", "target", "router", "budget"]
    summary = (evals.groupby(keys)
               .agg(accuracy=("accuracy", "mean"), advantage=("advantage", "mean"),
                    advantage_sd=("advantage", "std"), z=("z", "mean"), kept=("kept", "mean"),
                    fixes=("fixes", "mean"), harms=("harms", "mean"),
                    never=("never", "mean"), always=("always", "mean"),
                    seeds=("seed", "nunique"),
                    positive_seeds=("advantage", lambda v: int((v > 0).sum())))
               .reset_index())
    summary.to_csv(args.out / "summary.csv", index=False)
    rank_summary = (ranks.groupby(["dataset", "arm", "anchor", "target", "router"])
                    [["fix_auroc_among_wrong", "harm_auroc_among_right"]].mean().reset_index())
    rank_summary.to_csv(args.out / "ranking_summary.csv", index=False)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
