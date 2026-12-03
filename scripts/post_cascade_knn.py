"""Post-registration controls requested in review (exploratory).

1. CASCADE control. The paper's anchor prediction comes from the joint fusion
   model with the candidate removed. The realistic alternative is a cascade: a
   standalone model of the anchor modalities, then the full model. For every
   pair and seed this builds the pair from a standalone anchor export plus the
   full model's target export (masked or unmasked), and evaluates the
   pre-registered routers exactly as cp3_benchmark / cp_test_read do: out of
   fold on validation; fitted on the whole validation pair and applied
   unchanged on test. The paper's own joint setups are re-evaluated through the
   same code path for a like-for-like comparison.

2. ANCHOR-EMBEDDING control for the imputation router. The imputation router
   finds neighbours by the pooled anchor embedding; the anchor-side routers see
   only confidence, entropy and the predicted class. This router uses the same
   embedding but no candidate information at scoring time: a sample's score is
   the mean realised gain of its k nearest LABELLED neighbours (masked joint
   models, the paper's primary arm). Validation: out of fold, five folds
   stratified and grouped exactly as the fitted routers. Test: the neighbours
   are all validation samples of the same model. k = 10 (matched to the
   imputation router) and k = 50.

Run on validation first; the test run appends one entry to TEST_READ_LOG.jsonl
before it reads anything.

    python scripts/post_cascade_knn.py --split validation
    python scripts/post_cascade_knn.py --split test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp3_benchmark import PLAN, SEEDS  # noqa: E402
from src.hsen.experiment import build_experiment, run_feature_root  # noqa: E402
from src.hsen.export_subsets import load_run  # noqa: E402
from src.hsen.imputation_acquisition import _pooled  # noqa: E402
from src.hsen.routing import (  # noqa: E402
    Pair, apply_routers, build_pair, evaluate, fit_routers, ranking_quality, router_scores,
)

ROOT = Path("results/hsen")
LOG = ROOT / "cp_freeze" / "TEST_READ_LOG.jsonl"
BUDGETS = (0.10, 0.25, 0.50)
DRAWS = 2000
STANDALONE = {
    ("cremad", "audio"): "cremad_audio_base_seed{}", ("cremad", "video"): "cremad_video_base_seed{}",
    ("iemocap", "audio"): "iemocap_audio_stable_seed{}", ("iemocap", "text"): "iemocap_text_stable_seed{}",
    ("meld", "text"): "meld_t_noweights_seed{}", ("meld", "audio+text"): "meld_at_noweights_seed{}",
    ("mosei", "text"): "mosei_rbp_text_seed{}", ("mosei", "audio+text"): "mosei_rbp_audio_text_seed{}",
}
ROUTERS = ("uncertainty_maxprob", "uncertainty_entropy", "class_rule", "gain_logistic", "gain_forest", "oracle")
KS = (10, 50)


def export(run: Path, split: str) -> pd.DataFrame:
    path = run / f"subset_predictions_{split}.parquet"
    if not path.exists():
        raise SystemExit(f"missing export {path}")
    return pd.read_parquet(path)


def cascade_pair(standalone: pd.DataFrame, full: pd.DataFrame, anchor: str, target: str, protocol: str) -> Pair:
    """Anchor rows from the standalone model, target rows from the full model."""
    a = standalone[standalone["subset"] == anchor]
    t = full[full["subset"] == target]
    if a.empty or t.empty:
        raise SystemExit(f"empty subset: anchor {anchor} ({len(a)}), target {target} ({len(t)})")
    return build_pair(pd.concat([a, t], ignore_index=True), anchor, target, protocol)


def scores_for(split: str, pair_split: Pair, pair_val: Pair, seed: int) -> dict:
    if split == "validation":
        return router_scores(pair_split, seed=seed)
    return apply_routers(fit_routers(pair_val, seed=seed), pair_split)


def knn_gain(query_vecs, pool_vecs, pool_gain, k):
    sims = query_vecs @ pool_vecs.T
    nn = np.argpartition(-sims, kth=min(k, sims.shape[1] - 1), axis=1)[:, :k]
    return pool_gain[nn].mean(axis=1)


def anchor_vectors(run: Path, anchor_mods: tuple[str, ...], splits: tuple[str, ...]) -> dict:
    summary = load_run(run)
    trainer, mc = summary["trainer_config"], summary["model_config"]
    bundle = build_experiment(
        experiment=trainer["experiment"], modalities=tuple(mc["modalities"]), fusion=mc.get("fusion", "concat"),
        include_test=("test" in splits), feature_root=run_feature_root(summary),
        standardize=tuple(trainer.get("standardize") or ()))
    out = {}
    for split in splits:
        ds = bundle.datasets[split]
        idx = [i for i in range(len(ds)) if all(bool(ds._availability[m][i]) for m in anchor_mods)]
        ids = [str(ds[i].sample_id) for i in idx]
        out[split] = pd.DataFrame(_pooled(ds, anchor_mods, idx), index=ids)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    split = args.split
    if split == "test" and os.environ.get("LOGGED") != "1":   # LOGGED=1: entry written before the exports
        with LOG.open("a") as log:
            log.write(json.dumps({
                "event": "EXPLORATORY TEST CHECK (post-registration, review controls): test exports of the "
                         "standalone anchor models (24 runs) for a cascade control, and an anchor-embedding "
                         "kNN realised-gain router on the masked models' test exports; no model trained, "
                         "routers fitted on validation only",
                "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).isoformat(timespec="seconds")}) + "\n")

    cas_eval, cas_rank, knn_eval, knn_rank = [], [], [], []
    for ds, (exp, masked, control, protocol, pairs) in PLAN.items():
        vec_cache = {}
        for seed in SEEDS:
            frames = {name: {sp: export(ROOT / exp / pat.format(seed), sp) for sp in {"validation", split}}
                      for name, pat in (("masked", masked), ("unmasked", control))}
            for anchor, target in pairs:
                sa = ROOT / exp / STANDALONE[(ds, anchor)].format(seed)
                stand = {sp: export(sa, sp) for sp in {"validation", split}}
                setups = {
                    "joint_masked (paper)": lambda sp: build_pair(frames["masked"][sp], anchor, target, protocol),
                    "joint_unmasked (paper control)": lambda sp: build_pair(frames["unmasked"][sp], anchor, target, protocol),
                    "cascade_masked_full": lambda sp: cascade_pair(stand[sp], frames["masked"][sp], anchor, target, protocol),
                    "cascade_unmasked_full": lambda sp: cascade_pair(stand[sp], frames["unmasked"][sp], anchor, target, protocol),
                }
                tag = dict(dataset=ds, anchor_pair=anchor, target_pair=target, seed=seed, split=split)
                for setup, make in setups.items():
                    p_val, p_split = make("validation"), make(split)
                    sc = scores_for(split, p_split, p_val, seed)
                    sc = {r: sc[r] for r in ROUTERS}
                    cas_eval.append(evaluate(p_split, sc, budgets=BUDGETS, draws=DRAWS, seed=seed).assign(setup=setup, n=len(p_split.table), **tag))
                    cas_rank.append(ranking_quality(p_split, sc).assign(setup=setup, **tag))

                # ---- anchor-embedding kNN realised-gain router (masked joint models)
                anchor_mods = tuple(anchor.split("+"))
                if anchor_mods not in vec_cache:
                    vec_cache[anchor_mods] = anchor_vectors(ROOT / exp / masked.format(seed), anchor_mods,
                                                            tuple(sorted({"validation", split})))
                vecs = vec_cache[anchor_mods]
                p_val = build_pair(frames["masked"]["validation"], anchor, target, protocol)
                p_split = p_val if split == "validation" else build_pair(frames["masked"][split], anchor, target, protocol)
                gv = (p_val.table["target_correct"] - p_val.table["anchor_correct"]).to_numpy(float)
                Vv = vecs["validation"].loc[p_val.table["sample_id"]].to_numpy()
                Vs = vecs[split].loc[p_split.table["sample_id"]].to_numpy()
                base = scores_for(split, p_split, p_val, seed)
                knn = {}
                for k in KS:
                    if split == "validation":
                        from sklearn.model_selection import StratifiedGroupKFold
                        s = np.full(len(gv), np.nan)
                        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                        for tr, te in folds.split(Vv, (gv > 0).astype(int), p_val.table["group"]):
                            s[te] = knn_gain(Vv[te], Vv[tr], gv[tr], k)
                        knn[f"knn_gain_k{k}"] = s
                    else:
                        knn[f"knn_gain_k{k}"] = knn_gain(Vs, Vv, gv, k)
                sc = {"uncertainty_maxprob": base["uncertainty_maxprob"], "gain_logistic": base["gain_logistic"],
                      "oracle": base["oracle"], **knn}
                knn_eval.append(evaluate(p_split, sc, budgets=BUDGETS, draws=DRAWS, seed=seed).assign(**tag))
                knn_rank.append(ranking_quality(p_split, sc).assign(**tag))
            print(f"{ds} seed {seed} done", flush=True)

    pd.concat(cas_eval).to_csv(ROOT / f"post_cascade_{split}_eval.csv", index=False)
    pd.concat(cas_rank).to_csv(ROOT / f"post_cascade_{split}_rank.csv", index=False)
    pd.concat(knn_eval).to_csv(ROOT / f"post_knn_gain_{split}_eval.csv", index=False)
    pd.concat(knn_rank).to_csv(ROOT / f"post_knn_gain_{split}_rank.csv", index=False)
    print("written", split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
