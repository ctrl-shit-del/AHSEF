"""Per-sample modality acquisition, evaluated on exported subset predictions.

Input is the ``subset_predictions_<split>.parquet`` that
:mod:`src.hsen.export_subsets` writes: one row per (sample, subset), every row
from the same trained weights. An *acquisition pair* is an anchor subset A and a
target subset A + {candidate}. A router scores each sample from what is known
**before** the candidate is paid for -- the anchor's own prediction and
confidence -- and buys the candidate for the top fraction ``budget`` of samples
that can actually receive it.

What is measured, per budget:

accuracy      system accuracy: target prediction where bought, anchor elsewhere
advantage     accuracy minus the mean accuracy of a RANDOM spend of the same
              budget (2,000 draws) -- the router's value over luck
z             advantage in standard deviations of the random spend
kept          share of the full benefit (always-buy minus never-buy) retained
fixes/harms   anchor wrong -> target right, and anchor right -> target wrong,
              among bought samples; reported separately because a net figure
              hides a router that buys a good ratio rather than avoiding harm

A sample whose effective target subset is incomplete (e.g. a MELD clip with no
usable face) cannot be bought: its cost is zero and its outcome is the anchor's.

Learned routers are fitted out of fold with folds grouped by source recording
(:func:`src.ahsef.stage3.hsig_model.source_groups`), so no estimator is scored on
a recording it was fitted on. Nothing here reads the test split's labels unless
the caller passes a test export; the CP6 discipline is the caller's to keep.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.ahsef.stage3.hsig_model import source_groups

DEFAULT_BUDGETS = (0.10, 0.25, 0.50)
RANDOM_DRAWS = 2000
#: "Share of the full benefit kept" is reported only when always-buy beats
#: never-buy by at least this much accuracy (0.5 percentage points).
MIN_BENEFIT_FOR_KEPT = 0.005


# ----------------------------------------------------------------- outcomes

def correctness(frame: pd.DataFrame, protocol: str) -> pd.Series:
    """Per-row correctness, with NaN where a row is not scored.

    ``classification``: predicted class equals the true class.
    ``sign``: regression protocols (CMU-MOSEI) -- the predicted score has the
    true score's sign, on non-neutral samples only (Acc2, non-neutral). Neutral
    samples (true score exactly 0) have no correct sign and are NaN.
    """
    if protocol == "classification":
        return (frame["predicted_id"] == frame["true_id"]).astype(float)
    if protocol == "sign":
        truth = frame["true_score"].astype(float)
        out = ((frame["predicted_score"] > 0) == (truth > 0)).astype(float)
        return out.where(truth != 0)
    raise ValueError(f"Unknown protocol {protocol!r}")


@dataclass
class Pair:
    """One acquisition decision, aligned sample by sample."""

    anchor: str
    target: str
    table: pd.DataFrame   # sample_id, group, anchor_correct, target_correct, available, features

    @property
    def candidate(self) -> str:
        return "+".join(m for m in self.target.split("+") if m not in self.anchor.split("+"))


def build_pair(frame: pd.DataFrame, anchor: str, target: str, protocol: str) -> Pair:
    """Join the anchor and target rows of one export into a pair table."""
    if not set(anchor.split("+")) < set(target.split("+")):
        raise ValueError(f"{target!r} must strictly contain {anchor!r}")
    frame = frame.assign(_correct=correctness(frame, protocol))
    a = frame[frame["subset"] == anchor].set_index("sample_id")
    t = frame[frame["subset"] == target].set_index("sample_id")
    if a.index.duplicated().any() or t.index.duplicated().any():
        raise ValueError("Duplicate sample ids within a subset")
    # Score only samples whose anchor input is complete: the anchor must be the
    # state the router actually starts from.
    a = a[a["subset_complete"] == 1]
    ids = a.index.intersection(t.index)
    a, t = a.loc[ids], t.loc[ids]
    scored = a["_correct"].notna() & t["_correct"].notna()
    a, t = a[scored], t[scored]

    logit_cols = sorted((c for c in a.columns if c.startswith("logit_")),
                        key=lambda c: int(c.split("_")[1]))
    table = pd.DataFrame({
        "sample_id": a.index.astype(str),
        "group": source_groups(a.index.astype(str)),
        "anchor_correct": a["_correct"].to_numpy(int),
        "target_correct": t["_correct"].to_numpy(int),
        "available": t["subset_complete"].to_numpy(int) == 1,
        "max_probability": a["max_probability"].to_numpy(float),
        "softmax_entropy": a["softmax_entropy"].to_numpy(float),
        "predicted_id": a["predicted_id"].to_numpy(int),
    })
    for column in logit_cols:
        table[f"anchor_{column}"] = a[column].to_numpy(float)
    if "predicted_score" in a and a["predicted_score"].notna().all():
        table["anchor_abs_score"] = a["predicted_score"].abs().to_numpy(float)
    # Unavailable candidates cannot change anything.
    table.loc[~table["available"], "target_correct"] = table.loc[~table["available"], "anchor_correct"]
    return Pair(anchor=anchor, target=target, table=table.reset_index(drop=True))


# ------------------------------------------------------------------ routers

def _features(table: pd.DataFrame, k: int) -> np.ndarray:
    """Anchor-side, label-free features: confidence, entropy, predicted class."""
    onehot = np.eye(k)[table["predicted_id"].to_numpy()]
    parts = [table[["max_probability", "softmax_entropy"]].to_numpy(), onehot]
    if "anchor_abs_score" in table:
        parts.append(table[["anchor_abs_score"]].to_numpy())
    # Optional label-free extra features (e.g. imputation scores), any column
    # named extra_*, in a fixed (sorted) order so fit and apply agree.
    extra = sorted(c for c in table.columns if c.startswith("extra_"))
    if extra:
        parts.append(table[extra].to_numpy(dtype=float))
    return np.hstack(parts)


def _oof(table: pd.DataFrame, fit_predict, folds: int, seed: int) -> np.ndarray:
    from sklearn.model_selection import StratifiedGroupKFold

    gain = (table["target_correct"] - table["anchor_correct"]).to_numpy()
    stratum = (gain > 0).astype(int)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    out = np.full(len(table), np.nan)
    for train, test in splitter.split(np.zeros(len(table)), stratum, table["group"]):
        out[test] = fit_predict(train, test, gain)
    return out


def router_scores(pair: Pair, seed: int = 42, folds: int = 5) -> dict[str, np.ndarray]:
    """Higher score = buy first. Every learned score is out of fold."""
    table = pair.table
    k = int(sum(c.startswith("anchor_logit_") for c in table.columns)) or \
        int(table["predicted_id"].max()) + 1
    X = _features(table, k)
    scores = {
        "uncertainty_maxprob": 1.0 - table["max_probability"].to_numpy(),
        "uncertainty_entropy": table["softmax_entropy"].to_numpy(),
    }

    def class_rule(train, test, gain):
        # Expected gain per anchor-predicted class, estimated on the fold.
        classes = table["predicted_id"].to_numpy()
        means = pd.Series(gain[train]).groupby(classes[train]).mean()
        return np.array([means.get(c, gain[train].mean()) for c in classes[test]])

    def logistic(train, test, gain):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        # Paired estimator: P(target right) - P(anchor right), each fitted on the fold.
        out = np.zeros(len(test))
        for column, sign in (("target_correct", 1.0), ("anchor_correct", -1.0)):
            y = table[column].to_numpy()[train]
            if len(np.unique(y)) < 2:
                out += sign * y.mean()
                continue
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
            out += sign * model.fit(X[train], y).predict_proba(X[test])[:, 1]
        return out

    def forest(train, test, gain):
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=20,
                                      random_state=seed, n_jobs=4)
        return model.fit(X[train], gain[train]).predict(X[test])

    scores["class_rule"] = _oof(table, class_rule, folds, seed)
    scores["gain_logistic"] = _oof(table, logistic, folds, seed)
    scores["gain_forest"] = _oof(table, forest, folds, seed)
    # Oracle: knows the outcome. The ceiling, never a deployable policy.
    scores["oracle"] = (table["target_correct"] - table["anchor_correct"]).to_numpy(float)
    return scores


# ---------------------------------------------------------------- evaluation

def _buy_mask(score: np.ndarray, available: np.ndarray, budget: float, rng) -> np.ndarray:
    """Buy the top ``budget`` fraction of ALL samples, among those available.

    The budget is a fraction of traffic, so it is fixed across routers; ties are
    broken at random so a constant score behaves like a random spend.
    """
    n_buy = min(int(round(budget * len(score))), int(available.sum()))
    order = np.lexsort((rng.random(len(score)), -np.where(available, score, -np.inf)))
    mask = np.zeros(len(score), dtype=bool)
    mask[order[:n_buy]] = True
    return mask & available


def evaluate(pair: Pair, scores: dict[str, np.ndarray], budgets=DEFAULT_BUDGETS,
             draws: int = RANDOM_DRAWS, seed: int = 0) -> pd.DataFrame:
    table = pair.table
    a = table["anchor_correct"].to_numpy()
    t = table["target_correct"].to_numpy()
    available = table["available"].to_numpy()
    never, always = a.mean(), np.where(available, t, a).mean()
    rng = np.random.default_rng(seed)
    rows = []
    for budget in budgets:
        random_acc = np.array([
            np.where(_buy_mask(np.zeros(len(a)), available, budget, rng), t, a).mean()
            for _ in range(draws)])
        for name, score in scores.items():
            mask = _buy_mask(score, available, budget, np.random.default_rng(seed + 1))
            acc = np.where(mask, t, a).mean()
            rows.append({
                "anchor": pair.anchor, "target": pair.target, "router": name, "budget": budget,
                "bought": int(mask.sum()), "accuracy": acc,
                "advantage": acc - random_acc.mean(),
                "z": (acc - random_acc.mean()) / max(random_acc.std(), 1e-12),
                # Only meaningful when buying everywhere is actually worth
                # something; a ratio over a ~0 or negative benefit is noise.
                "kept": ((acc - never) / (always - never)
                         if always - never >= MIN_BENEFIT_FOR_KEPT else np.nan),
                "fixes": int(((a == 0) & (t == 1) & mask).sum()),
                "harms": int(((a == 1) & (t == 0) & mask).sum()),
                "never": never, "always": always, "random_mean": random_acc.mean(),
            })
    return pd.DataFrame(rows)


def ranking_quality(pair: Pair, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """Does a score find FIXES among the anchor's errors, not just the errors?

    ``fix_auroc_among_wrong``: among available anchor-wrong samples, AUROC of the
    score for "the candidate fixes it" vs "it stays wrong". An error detector
    with no knowledge of the candidate scores 0.5 here, which is the point:
    an overall gain AUROC rewards plain error detection.
    """
    from sklearn.metrics import roc_auc_score

    table = pair.table
    wrong = (table["anchor_correct"] == 0) & table["available"]
    right = (table["anchor_correct"] == 1) & table["available"]
    fixed = table.loc[wrong, "target_correct"].to_numpy()
    harmed = 1 - table.loc[right, "target_correct"].to_numpy()
    rows = []
    for name, score in scores.items():
        row = {"anchor": pair.anchor, "target": pair.target, "router": name}
        row["fix_auroc_among_wrong"] = (roc_auc_score(fixed, score[wrong.to_numpy()])
                                        if 0 < fixed.sum() < len(fixed) else np.nan)
        row["harm_auroc_among_right"] = (roc_auc_score(harmed, score[right.to_numpy()])
                                         if 0 < harmed.sum() < len(harmed) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_bootstrap_advantage(pair: Pair, score: np.ndarray, budget: float = 0.25,
                                resamples: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the advantage over random, resampling source recordings."""
    table = pair.table.assign(_score=score).reset_index(drop=True)
    members = [idx.to_numpy() for _, idx in table.groupby("group").groups.items()]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        chosen = rng.integers(0, len(members), size=len(members))
        sample = table.iloc[np.concatenate([members[c] for c in chosen])].reset_index(drop=True)
        boot = Pair(pair.anchor, pair.target, sample)
        result = evaluate(boot, {"r": sample["_score"].to_numpy()}, budgets=(budget,), draws=200,
                          seed=int(rng.integers(1 << 30)))
        values.append(float(result["advantage"].iloc[0]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


# ------------------------------------------------------------ frozen policies

def fit_routers(validation: Pair, seed: int = 42) -> dict:
    """Fit every deployable router on the WHOLE validation pair, for freezing.

    Out-of-fold scores (:func:`router_scores`) are what validation results are
    reported from; this is what a frozen policy applies to unseen data. No test
    information is used: the fitted objects carry only validation statistics.
    """
    table = validation.table
    k = int(sum(c.startswith("anchor_logit_") for c in table.columns)) or \
        int(table["predicted_id"].max()) + 1
    X = _features(table, k)
    gain = (table["target_correct"] - table["anchor_correct"]).to_numpy()
    classes = table["predicted_id"].to_numpy()
    fitted = {"k": k, "class_means": pd.Series(gain).groupby(classes).mean().to_dict(),
              "gain_mean": float(gain.mean())}

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    logistic = {}
    for column in ("target_correct", "anchor_correct"):
        y = table[column].to_numpy()
        logistic[column] = (float(y.mean()) if len(np.unique(y)) < 2 else
                            make_pipeline(StandardScaler(),
                                          LogisticRegression(max_iter=2000, random_state=seed)).fit(X, y))
    fitted["logistic"] = logistic
    fitted["forest"] = RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=20,
                                             random_state=seed, n_jobs=4).fit(X, gain)
    return fitted


def apply_routers(fitted: dict, pair: Pair) -> dict[str, np.ndarray]:
    """Score an unseen pair with routers fitted by :func:`fit_routers`."""
    table = pair.table
    X = _features(table, fitted["k"])
    classes = table["predicted_id"].to_numpy()

    def prob(model):
        return np.full(len(table), model) if isinstance(model, float) else model.predict_proba(X)[:, 1]

    return {
        "uncertainty_maxprob": 1.0 - table["max_probability"].to_numpy(),
        "uncertainty_entropy": table["softmax_entropy"].to_numpy(),
        "class_rule": np.array([fitted["class_means"].get(c, fitted["gain_mean"]) for c in classes]),
        "gain_logistic": prob(fitted["logistic"]["target_correct"]) - prob(fitted["logistic"]["anchor_correct"]),
        "gain_forest": fitted["forest"].predict(X),
        "oracle": (table["target_correct"] - table["anchor_correct"]).to_numpy(float),
    }


# ------------------------------------------------- choosing WHICH modality

def build_multi(frame: pd.DataFrame, anchor: str, options: dict[str, str], protocol: str) -> pd.DataFrame:
    """One row per sample: anchor outcome plus each option's outcome and availability.

    ``options`` maps an option name to its target subset, e.g.
    {"audio": "audio+text", "video": "video+text", "both": "audio+video+text"}.
    """
    base = build_pair(frame, anchor, next(iter(options.values())), protocol).table
    table = base.drop(columns=["target_correct", "available"]).copy()
    for name, target in options.items():
        pair = build_pair(frame, anchor, target, protocol).table.set_index("sample_id")
        pair = pair.loc[table["sample_id"]]
        table[f"{name}_correct"] = pair["target_correct"].to_numpy()
        table[f"{name}_available"] = pair["available"].to_numpy()
    return table.reset_index(drop=True)


def option_gains_oof(table: pd.DataFrame, options, seed: int = 42, folds: int = 5) -> dict[str, np.ndarray]:
    """Per-option out-of-fold gain estimates (paired logistic), one array per option."""
    out = {}
    for name in options:
        pair = Pair("anchor", name, table.assign(target_correct=table[f"{name}_correct"],
                                                 available=table[f"{name}_available"]))
        out[name] = router_scores(pair, seed=seed, folds=folds)["gain_logistic"]
    return out


def allocate(gains: dict[str, np.ndarray], available: dict[str, np.ndarray],
             costs: dict[str, float], budget: float, rng, min_gain: float | None = None) -> np.ndarray:
    """Greedy gain-per-cost allocation, at most one option per sample.

    Returns an object array of chosen option names (``None`` = buy nothing).
    ``budget`` is average cost per sample. Ties broken at random. With
    ``min_gain`` set, an option is never bought when its estimated gain is at
    or below it -- the budget is a ceiling, not a target.
    """
    n = len(next(iter(gains.values())))
    total = budget * n
    candidates = []
    for name, gain in gains.items():
        ok = np.asarray(available[name], bool)
        jitter = rng.random(n) * 1e-12
        for i in np.flatnonzero(ok):
            if min_gain is not None and gain[i] <= min_gain:
                continue
            candidates.append((-(gain[i] + jitter[i]) / costs[name], i, name))
    candidates.sort()
    chosen = np.full(n, None, dtype=object)
    spent = 0.0
    for _, i, name in candidates:
        if chosen[i] is not None or spent + costs[name] > total + 1e-9:
            continue
        chosen[i] = name
        spent += costs[name]
    return chosen


def multi_accuracy(table: pd.DataFrame, chosen: np.ndarray) -> float:
    correct = table["anchor_correct"].to_numpy().astype(float).copy()
    for i, name in enumerate(chosen):
        if name is not None:
            correct[i] = table[f"{name}_correct"].iloc[i]
    return float(correct.mean())


def evaluate_multi(table: pd.DataFrame, options, costs, budgets=DEFAULT_BUDGETS,
                   seed: int = 42, draws: int = 500) -> pd.DataFrame:
    """Compare allocation policies for choosing which modality to buy."""
    rng = np.random.default_rng(seed)
    n = len(table)
    avail = {o: table[f"{o}_available"].to_numpy(bool) for o in options}
    uncertainty = 1.0 - table["max_probability"].to_numpy()
    learned = option_gains_oof(table, options, seed=seed)
    oracle = {o: (table[f"{o}_correct"] - table["anchor_correct"]).to_numpy(float) for o in options}
    policies = {f"uncertainty_fixed_{o}": {o: uncertainty} for o in options}
    policies["learned_per_option"] = learned
    policies["oracle"] = oracle
    rows = []
    for budget in budgets:
        random_acc = []
        for _ in range(draws):
            gains = {o: rng.random(n) for o in options}           # random sample AND option
            random_acc.append(multi_accuracy(table, allocate(gains, avail, costs, budget, rng)))
        random_acc = np.array(random_acc)
        for name, gains in policies.items():
            chosen = allocate(gains, {o: avail[o] for o in gains}, costs, budget, np.random.default_rng(seed))
            acc = multi_accuracy(table, chosen)
            mix = pd.Series([c for c in chosen if c is not None]).value_counts().to_dict()
            rows.append({"policy": name, "budget": budget, "accuracy": acc,
                         "advantage": acc - random_acc.mean(),
                         "z": (acc - random_acc.mean()) / max(random_acc.std(), 1e-12),
                         "never": table["anchor_correct"].mean(), "random_mean": random_acc.mean(),
                         **{f"bought_{o}": int(mix.get(o, 0)) for o in options}})
    return pd.DataFrame(rows)
