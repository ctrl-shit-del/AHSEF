"""Re-analyses of the confirmatory test outputs requested in review (no new model,
no new score; frozen routers and cached imputation scores only). Appends one
RE-ANALYSIS entry to TEST_READ_LOG.jsonl.

Outputs (results/hsen/):
  post_review_router_differences.csv  paired cluster-bootstrap 95% intervals on
      routed-accuracy differences at 25% (learned - confidence, imputation -
      confidence, imputation - learned), clusters resampled once per resample and
      the three seeds averaged inside it (models treated as fixed)
  post_review_fix_breakdown.csv       where acquisitions land: anchor errors
      acquired, fix rate among them, anchor-correct acquired, harm rate among them
  post_review_pair_summary.csv        per pair: availability, always-never, kept
      as ratio of seed means, per-pair fix AUROC (confidence, learned, imputation),
      the originally planned per-seed intervals, MELD macro-F1
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.hsen.routing import _buy_mask, apply_routers, build_pair  # noqa: E402

ROOT = Path("results/hsen")
FREEZE = ROOT / "cp_freeze" / "FREEZE.json"
LOG = ROOT / "cp_freeze" / "TEST_READ_LOG.jsonl"
import os
DRY = os.environ.get("DRY") == "1"   # smoke test: no log entry, no output files
BUDGET, RESAMPLES = 0.25, (5 if DRY else 1000)
NAMES = {"uncertainty_maxprob": "confidence", "gain_logistic": "learned", "cama_disagree": "imputation"}


def cluster_of(dataset: str, table: pd.DataFrame) -> np.ndarray:
    if dataset == "cremad":   # actor-disjoint split: the actor is the independent unit
        return table["sample_id"].str.split("_").str[1].to_numpy()
    return table["group"].to_numpy()  # dialogue (IEMOCAP, MELD) or video (CMU-MOSEI)


def routed_correct(table: pd.DataFrame, score: np.ndarray, seed: int) -> np.ndarray:
    mask = _buy_mask(score, table["available"].to_numpy(), BUDGET, np.random.default_rng(seed + 1))
    return np.where(mask, table["target_correct"], table["anchor_correct"]).astype(float), mask


def auroc(score, positive):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(positive, score)) if 0 < positive.sum() < positive.size else np.nan


def main() -> int:
    with (open(os.devnull, "w") if DRY else LOG.open("a")) as log:
        log.write(json.dumps({
            "event": "RE-ANALYSIS of confirmatory and exploratory test outputs (review): router-difference "
                     "intervals, fix breakdown, per-pair summaries; frozen routers and cached imputation "
                     "scores only, no new model or score",
            "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).isoformat(timespec="seconds")}) + "\n")
    freeze = json.loads(FREEZE.read_text())
    cache = pd.read_parquet(ROOT / "post_cama_scores_cache.parquet")
    cache = cache[(cache.split == "test") & (cache.arm == "masked")]
    planned = pd.read_csv(ROOT / "cp_freeze" / "TEST_primary_ci_per_seed.csv")
    planned = planned[planned.arm == "masked"]

    per_pair = {}
    for e in freeze["entries"]:
        if e["arm"] != "masked":
            continue
        blob = Path(e["router_file"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == e["router_sha256"], e["router_file"]
        frame = pd.read_parquet(Path(e["run"]) / "subset_predictions_test.parquet")
        pair = build_pair(frame, e["anchor"], e["target"], e["protocol"])
        t = pair.table
        frozen = apply_routers(pickle.loads(blob), pair)
        c = cache[(cache.dataset == e["dataset"]) & (cache.seed == e["seed"]) & (cache.anchor == e["anchor"])
                  & (cache.target == e["target"])].set_index("sample_id")["cama_disagree"]
        disagree = c.reindex(t["sample_id"]).to_numpy()
        assert np.isfinite(disagree).all(), "missing cached imputation scores"
        scores = {"uncertainty_maxprob": frozen["uncertainty_maxprob"], "gain_logistic": frozen["gain_logistic"],
                  "cama_disagree": disagree}
        a_pred = frame[frame.subset == e["anchor"]].set_index("sample_id").loc[t["sample_id"], "predicted_id"].to_numpy()
        t_pred = frame[frame.subset == e["target"]].set_index("sample_id").loc[t["sample_id"], "predicted_id"].to_numpy()
        truth = frame[frame.subset == e["anchor"]].set_index("sample_id").loc[t["sample_id"], "true_id"].to_numpy()
        per_pair.setdefault((e["dataset"], e["anchor"], e["target"]), []).append(
            dict(seed=e["seed"], table=t, scores=scores, a_pred=a_pred, t_pred=t_pred, truth=truth))

    diff_rows, fix_rows, sum_rows = [], [], []
    for (ds, anchor, target), seeds in per_pair.items():
        # ---- correctness vectors per router and seed, plus cluster membership
        corr = {s["seed"]: {r: routed_correct(s["table"], sc, s["seed"]) for r, sc in s["scores"].items()} for s in seeds}
        clusters = [cluster_of(ds, s["table"]) for s in seeds]
        labels = sorted(set.intersection(*(set(c) for c in clusters)))
        members = [{g: np.flatnonzero(c == g) for g in labels} for c in clusters]
        rng = np.random.default_rng(12345)
        for a_r, b_r in (("gain_logistic", "uncertainty_maxprob"), ("cama_disagree", "uncertainty_maxprob"),
                         ("cama_disagree", "gain_logistic")):
            point = np.mean([corr[s["seed"]][a_r][0].mean() - corr[s["seed"]][b_r][0].mean() for s in seeds])
            boots = []
            for _ in range(RESAMPLES):
                pick = [labels[i] for i in rng.integers(0, len(labels), len(labels))]
                vals = []
                for s, m in zip(seeds, members):
                    ix = np.concatenate([m[g] for g in pick])
                    vals.append(corr[s["seed"]][a_r][0][ix].mean() - corr[s["seed"]][b_r][0][ix].mean())
                boots.append(np.mean(vals))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            diff_rows.append(dict(dataset=ds, anchor=anchor, target=target, comparison=f"{NAMES[a_r]} - {NAMES[b_r]}",
                                  diff_points=point * 100, ci_low=lo * 100, ci_high=hi * 100, clusters=len(labels),
                                  excludes_zero=bool(lo > 0 or hi < 0)))
        # ---- fix breakdown
        for r in NAMES:
            rows = []
            for s in seeds:
                t, (cr, mask) = s["table"], corr[s["seed"]][r]
                wrong = t["anchor_correct"].to_numpy() == 0
                fixes = mask & wrong & (t["target_correct"].to_numpy() == 1)
                harms = mask & ~wrong & (t["target_correct"].to_numpy() == 0)
                rows.append(dict(acquired=mask.sum(), acquired_errors=(mask & wrong).sum(), fixes=fixes.sum(),
                                 acquired_correct=(mask & ~wrong).sum(), harms=harms.sum()))
            m = pd.DataFrame(rows).mean()
            fix_rows.append(dict(dataset=ds, anchor=anchor, target=target, router=NAMES[r], **m.round(1).to_dict(),
                                 fix_rate_among_acquired_errors=m.fixes / m.acquired_errors,
                                 harm_rate_among_acquired_correct=m.harms / max(m.acquired_correct, 1e-9)))
        # ---- per-pair summary
        nev = np.mean([s["table"]["anchor_correct"].mean() for s in seeds])
        alw = np.mean([s["table"]["target_correct"].mean() for s in seeds])
        routed = np.mean([corr[s["seed"]]["uncertainty_maxprob"][0].mean() for s in seeds])
        row = dict(dataset=ds, anchor=anchor, target=target, n=len(seeds[0]["table"]),
                   candidate_available=float(np.mean([s["table"]["available"].mean() for s in seeds])),
                   never=nev * 100, always=alw * 100, routed_conf=routed * 100,
                   kept_ratio_of_means=(routed - nev) / (alw - nev) if alw - nev >= 0.005 else np.nan)
        for r in NAMES:
            vals = []
            for s in seeds:
                t = s["table"]; wrong = t["anchor_correct"].to_numpy() == 0
                ok = wrong & t["available"].to_numpy()
                vals.append(auroc(s["scores"][r][ok], t["target_correct"].to_numpy()[ok] == 1))
            row[f"fix_auroc_{NAMES[r]}"] = np.nanmean(vals)
        p = planned[(planned.dataset == ds) & (planned.anchor == anchor) & (planned.target == target)].sort_values("seed")
        row["planned_seed_ci_points"] = "; ".join(f"s{int(x.seed)} [{x.ci_low*100:+.2f}, {x.ci_high*100:+.2f}]" for x in p.itertuples())
        row["planned_seeds_excluding_zero"] = int((p.ci_low > 0).sum())
        if ds == "meld":
            f = lambda y, pr: f1_score(y, pr, average="macro", labels=list(range(7)), zero_division=0) * 100
            row["macro_f1_never"] = np.mean([f(s["truth"], s["a_pred"]) for s in seeds])
            row["macro_f1_always"] = np.mean([f(s["truth"], np.where(s["table"]["available"], s["t_pred"], s["a_pred"])) for s in seeds])
            row["macro_f1_routed_conf"] = np.mean([f(s["truth"], np.where(corr[s["seed"]]["uncertainty_maxprob"][1], s["t_pred"], s["a_pred"])) for s in seeds])
            rr = []
            for s in seeds:
                g = np.random.default_rng(s["seed"])
                for _ in range(300):
                    m = _buy_mask(np.zeros(len(s["truth"])), s["table"]["available"].to_numpy(), BUDGET, g)
                    rr.append(f(s["truth"], np.where(m, s["t_pred"], s["a_pred"])))
            row["macro_f1_random_mean"] = np.mean(rr)
        sum_rows.append(row)
        print(ds, anchor, "->", target, "done", flush=True)

    out = (lambda n: os.devnull) if DRY else (lambda n: ROOT / n)
    pd.DataFrame(diff_rows).to_csv(out("post_review_router_differences.csv"), index=False)
    pd.DataFrame(fix_rows).to_csv(out("post_review_fix_breakdown.csv"), index=False)
    pd.DataFrame(sum_rows).to_csv(out("post_review_pair_summary.csv"), index=False)
    print("written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
