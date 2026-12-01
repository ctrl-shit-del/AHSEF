"""Post-registration: full cost curves and cost-aware multi-choice, from cached scores.

Validation numbers are the development results; test numbers are EXPLORATORY.
On test, every learned score is fitted on validation and applied unchanged.
Costs are measured CPU encoder latencies (results/hsen/post_latency.json).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cp3_benchmark import PLAN, SEEDS  # noqa: E402
from src.hsen.routing import (  # noqa: E402
    allocate, apply_routers, build_multi, build_pair, evaluate, fit_routers, multi_accuracy,
    option_gains_oof, router_scores,
)

lat = json.loads(Path("results/hsen/post_latency.json").read_text())
COST_MS = {"audio": lat["audio_cpu"]["median_ms"], "video": lat["video_cpu"]["median_ms"],
           "text": lat["text_cpu"]["median_ms"]}
cache = pd.read_parquet("results/hsen/post_cama_scores_cache.parquet")
CURVE_BUDGETS = tuple(np.round(np.linspace(0.05, 1.0, 20), 2))


def cama(ds, arm, s, split, a, t, ids, column="cama_disagree"):
    c = cache[(cache.dataset == ds) & (cache.arm == arm) & (cache.seed == s) & (cache.split == split)
              & (cache.anchor == a) & (cache.target == t)].set_index("sample_id")[column]
    out = c.reindex(ids)
    assert out.notna().all(), (ds, arm, s, split, a, t, "missing cached scores")
    return out.to_numpy()


curves = []
for ds, (exp, masked, control, protocol, pairs) in PLAN.items():
    for arm, pat in (("masked", masked), ("unmasked_control", control)):
        for s in SEEDS:
            run = Path("results/hsen") / exp / pat.format(s)
            V = pd.read_parquet(run / "subset_predictions_validation.parquet")
            T = pd.read_parquet(run / "subset_predictions_test.parquet")
            for a, t in pairs:
                pv, pt = build_pair(V, a, t, protocol), build_pair(T, a, t, protocol)
                cand = [m for m in t.split("+") if m not in a.split("+")]
                cost = sum(COST_MS[m] for m in cand)
                val_scores = router_scores(pv, seed=s)
                val = {"uncertainty_maxprob": val_scores["uncertainty_maxprob"], "gain_logistic": val_scores["gain_logistic"],
                       "cama_disagree": cama(ds, arm, s, "validation", a, t, pv.table.sample_id), "oracle": val_scores["oracle"]}
                test_scores = apply_routers(fit_routers(pv, seed=s), pt)
                test = {"uncertainty_maxprob": test_scores["uncertainty_maxprob"], "gain_logistic": test_scores["gain_logistic"],
                        "cama_disagree": cama(ds, arm, s, "test", a, t, pt.table.sample_id), "oracle": test_scores["oracle"]}
                for split, pair, scores in (("validation", pv, val), ("test_EXPLORATORY", pt, test)):
                    r = evaluate(pair, scores, budgets=CURVE_BUDGETS, draws=300, seed=s)
                    r["cost_ms_per_clip"] = r["budget"] * cost
                    curves.append(r.assign(dataset=ds, arm=arm, seed=s, split=split, candidate_cost_ms=cost))
            print("curves", ds, arm, s, flush=True)
pd.concat(curves).to_csv("results/hsen/post_cost_curves.csv", index=False)

# ---- cost-aware choice of WHICH modality (MELD, text anchor)
opts = {"audio": "audio+text", "video": "video+text", "both": "audio+video+text"}
costs = {"audio": COST_MS["audio"], "video": COST_MS["video"], "both": COST_MS["audio"] + COST_MS["video"]}
ms_budgets = (25.0, 50.0, 100.0, 200.0)                      # average extra ms per clip
rows = []
for arm, pat in (("masked", PLAN["meld"][1]), ("unmasked_control", PLAN["meld"][2])):
    for s in SEEDS:
        run = Path("results/hsen/meld_emotion7") / pat.format(s)
        for split in ("validation", "test"):
            frame = pd.read_parquet(run / f"subset_predictions_{split}.parquet")
            table = build_multi(frame, "text", opts, "classification")
            avail = {o: table[f"{o}_available"].to_numpy(bool) for o in opts}
            unc = 1 - table["max_probability"].to_numpy()
            if split == "validation":
                learned = option_gains_oof(table, list(opts), seed=s)
            else:                                            # fitted on validation, applied unchanged
                vt = build_multi(pd.read_parquet(run / "subset_predictions_validation.parquet"), "text", opts, "classification")
                learned = {}
                for o in opts:
                    from src.hsen.routing import Pair
                    fv = fit_routers(Pair("text", o, vt.assign(target_correct=vt[f"{o}_correct"], available=vt[f"{o}_available"])), seed=s)
                    learned[o] = apply_routers(fv, Pair("text", o, table.assign(target_correct=table[f"{o}_correct"], available=table[f"{o}_available"])))["gain_logistic"]
            camas = {o: cama("meld", arm, s, split, "text", opts[o], table.sample_id) for o in opts}
            cama_gains = {o: cama("meld", arm, s, split, "text", opts[o], table.sample_id, "cama_gain") for o in opts}
            # Calibrated CAMA: imputation scores as extra label-free features of the
            # paired gain estimator -> an estimate of GAIN, not of change.
            from src.hsen.routing import Pair
            def with_extra(tab, sp, o):
                return Pair("text", o, tab.assign(
                    target_correct=tab[f"{o}_correct"], available=tab[f"{o}_available"],
                    extra_disagree=cama("meld", arm, s, sp, "text", opts[o], tab.sample_id),
                    extra_gain=cama("meld", arm, s, sp, "text", opts[o], tab.sample_id, "cama_gain")))
            if split == "validation":
                calibrated = {o: router_scores(with_extra(table, "validation", o), seed=s)["gain_logistic"] for o in opts}
            else:
                vt2 = build_multi(pd.read_parquet(run / "subset_predictions_validation.parquet"), "text", opts, "classification")
                calibrated = {o: apply_routers(fit_routers(with_extra(vt2, "validation", o), seed=s),
                                               with_extra(table, "test", o))["gain_logistic"] for o in opts}
            policies = {"unsure_audio": {"audio": unc}, "unsure_video": {"video": unc},
                        "learned_per_option": learned, "cama_per_option": camas,
                        "learned_stop": learned, "cama_gain_stop": cama_gains, "cama_calibrated_stop": calibrated,
                        "oracle": {o: (table[f"{o}_correct"] - table["anchor_correct"]).to_numpy(float) for o in opts}}
            STOP = {"learned_stop", "cama_gain_stop", "cama_calibrated_stop"}
            rng = np.random.default_rng(s)
            for ms in ms_budgets:
                budget = ms / 1.0                              # allocate() budget is average cost per sample
                rand = np.mean([multi_accuracy(table, allocate({o: rng.random(len(table)) for o in opts}, avail, costs, budget, rng)) for _ in range(300)])
                for name, gains in policies.items():
                    chosen = allocate(gains, {o: avail[o] for o in gains}, {o: costs[o] for o in gains}, budget,
                                      np.random.default_rng(s), min_gain=0.0 if name in STOP else None)
                    acc = multi_accuracy(table, chosen)
                    mix = pd.Series([c for c in chosen if c is not None]).value_counts().to_dict()
                    spent = sum(costs[c] for c in chosen if c is not None) / len(table)
                    rows.append(dict(arm=arm, seed=s, split=split if split == "validation" else "test_EXPLORATORY",
                                     budget_ms=ms, policy=name, accuracy=acc, advantage=acc - rand, spent_ms=spent,
                                     never=table["anchor_correct"].mean(), **{f"n_{o}": int(mix.get(o, 0)) for o in opts}))
        print("multichoice", arm, s, flush=True)
pd.DataFrame(rows).to_csv("results/hsen/post_multichoice_costaware.csv", index=False)
print("written")
