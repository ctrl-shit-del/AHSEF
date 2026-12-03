"""Post-registration analyses on existing exports (label-free routing only).
(b) threshold transfer val->test; (c) per-class fixes/harms of the frozen primary router; (d) cross-dataset thresholds."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cp3_benchmark import PLAN, SEEDS  # noqa: E402
from src.hsen.routing import build_pair  # noqa: E402
CLASSES = {"iemocap": ("neutral","happy","sad","angry","excited","frustrated"),
           "meld": ("neutral","happy","surprise","angry","sad","disgust","fear"),
           "cremad": ("neutral","happy","sad","angry","fear","disgust")}
rng = np.random.default_rng(0)
thr_rows, cls_rows, val_thr = [], [], {}
for ds, (exp, masked, _, protocol, pairs) in PLAN.items():
    for s in SEEDS:
        run = Path("results/hsen") / exp / masked.format(s)
        V = pd.read_parquet(run / "subset_predictions_validation.parquet"); T = pd.read_parquet(run / "subset_predictions_test.parquet")
        for a, t in pairs:
            pv, pt = build_pair(V, a, t, protocol).table, build_pair(T, a, t, protocol).table
            uv, ut = 1 - pv.max_probability.to_numpy(), 1 - pt.max_probability.to_numpy()
            thr = np.quantile(uv[pv.available], 1 - 0.25 * len(pv) / pv.available.sum())   # spends 25% of traffic on val
            val_thr[(ds, a, t, s)] = thr
            buy = (ut >= thr) & pt.available.to_numpy()
            acc = np.where(buy, pt.target_correct, pt.anchor_correct).mean()
            k = int(buy.sum()); av = np.flatnonzero(pt.available.to_numpy())
            rnd = np.mean([np.where(np.isin(np.arange(len(pt)), rng.choice(av, k, replace=False)), pt.target_correct, pt.anchor_correct).mean() for _ in range(500)])
            thr_rows.append(dict(dataset=ds, anchor=a, target=t, seed=s, realised_budget=buy.mean(), advantage_at_realised=acc - rnd))
            if ds in CLASSES:                                  # (c) frozen primary router, exact 25% budget
                n_buy = min(int(round(0.25 * len(pt))), int(pt.available.sum()))
                order = np.argsort(-np.where(pt.available, ut, -np.inf), kind="stable")[:n_buy]
                b = np.zeros(len(pt), bool); b[order] = True
                true = T[T.subset == a].set_index("sample_id").loc[pt.sample_id, "true_id"].to_numpy()
                for c, name in enumerate(CLASSES[ds]):
                    m = true == c
                    cls_rows.append(dict(dataset=ds, anchor=a, target=t, seed=s, cls=name, n=int(m.sum()),
                        bought=int((b & m).sum()), fixes=int((b & m & (pt.anchor_correct == 0) & (pt.target_correct == 1)).sum()),
                        harms=int((b & m & (pt.anchor_correct == 1) & (pt.target_correct == 0)).sum())))
pd.DataFrame(thr_rows).to_csv("results/hsen/post_threshold_transfer_EXPLORATORY_test.csv", index=False)
pd.DataFrame(cls_rows).to_csv("results/hsen/post_per_class_primary_test.csv", index=False)
# (d) cross-dataset: apply each dataset's mean val threshold for a same-anchor pair to another dataset's test
cx = []
for (ds, a, t, s), thr in val_thr.items():
    for ds2, (exp2, masked2, _, protocol2, pairs2) in PLAN.items():
        if ds2 == ds or (a, t) not in pairs2: continue
        pt = build_pair(pd.read_parquet(Path("results/hsen") / exp2 / masked2.format(s) / "subset_predictions_test.parquet"), a, t, protocol2).table
        cx.append(dict(source=ds, target_dataset=ds2, pair=f"{a}->{t}", seed=s,
                       realised_budget=(((1 - pt.max_probability) >= thr) & pt.available).mean()))
pd.DataFrame(cx).to_csv("results/hsen/post_cross_dataset_threshold_EXPLORATORY_test.csv", index=False)
print("written")
