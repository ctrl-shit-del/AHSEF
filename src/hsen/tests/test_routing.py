"""Acquisition-routing evaluation on synthetic exports with known structure."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.hsen.routing import (
    Pair, build_pair, correctness, evaluate, ranking_quality, router_scores,
)


def _export(n=3000, seed=0, fix_signal=True, unavailable=0.0):
    """Anchor 'text', target 'audio+text'. Low-confidence anchor errors get fixed."""
    rng = np.random.default_rng(seed)
    K = 4
    truth = rng.integers(0, K, n)
    confidence = rng.uniform(0.3, 1.0, n)
    anchor_right = rng.random(n) < confidence              # confident -> usually right
    if fix_signal:
        fix = (~anchor_right) & (rng.random(n) < (1.0 - confidence))   # unsure errors get fixed
    else:
        fix = (~anchor_right) & (rng.random(n) < 0.3)
    harm = anchor_right & (rng.random(n) < 0.03)
    target_right = (anchor_right & ~harm) | fix
    complete = rng.random(n) >= unavailable
    rows = []
    for i in range(n):
        sid = f"CMU-MOSEI_v{i // 5}_{i % 5}"
        for subset, right, comp in (("text", anchor_right[i], True),
                                    ("audio+text", target_right[i], complete[i])):
            pred = truth[i] if right else (truth[i] + 1) % K
            rows.append({"sample_id": sid, "subset": subset, "subset_complete": int(comp),
                         "predicted_id": pred, "true_id": truth[i],
                         "max_probability": confidence[i],
                         "softmax_entropy": 1.0 - confidence[i],
                         **{f"logit_{k}": float(k == pred) for k in range(K)}})
    return pd.DataFrame(rows)


def test_sign_protocol_scores_only_non_neutral():
    frame = pd.DataFrame({"predicted_score": [0.5, -0.2, 0.1], "true_score": [0.3, 0.4, 0.0]})
    out = correctness(frame, "sign")
    assert out.tolist()[:2] == [1.0, 0.0] and np.isnan(out.iloc[2])


def test_oracle_dominates_and_random_score_is_luck():
    pair = build_pair(_export(), "text", "audio+text", "classification")
    scores = router_scores(pair, seed=0)
    scores["constant"] = np.zeros(len(pair.table))
    result = evaluate(pair, scores, budgets=(0.25,), draws=300)
    by = result.set_index("router")
    assert by.loc["oracle", "accuracy"] >= by["accuracy"].max() - 1e-12
    assert abs(by.loc["constant", "z"]) < 3.0                     # a constant is a random spend
    assert by.loc["uncertainty_maxprob", "advantage"] > 0.02     # planted signal is found
    assert by.loc["uncertainty_maxprob", "z"] > 3.0
    assert by.loc["oracle", "harms"] == 0


def test_learned_routers_are_out_of_fold_and_complete():
    pair = build_pair(_export(), "text", "audio+text", "classification")
    scores = router_scores(pair, seed=0)
    for name in ("class_rule", "gain_logistic", "gain_forest"):
        assert np.isfinite(scores[name]).all(), name


def test_unavailable_candidates_are_never_bought_and_cost_nothing():
    pair = build_pair(_export(unavailable=0.4), "text", "audio+text", "classification")
    table = pair.table
    assert (table.loc[~table["available"], "target_correct"]
            == table.loc[~table["available"], "anchor_correct"]).all()
    result = evaluate(pair, {"oracle": router_scores(pair)["oracle"]}, budgets=(0.9,), draws=50)
    assert result["bought"].iloc[0] <= table["available"].sum()


def test_fix_auroc_separates_fix_finding_from_error_detection():
    # Fixes independent of confidence among errors: an error detector must sit
    # at ~0.5 on fix-among-wrong even though it detects errors well.
    pair = build_pair(_export(fix_signal=False, n=6000), "text", "audio+text", "classification")
    q = ranking_quality(pair, {"uncertainty_maxprob": 1 - pair.table["max_probability"].to_numpy()})
    assert abs(q["fix_auroc_among_wrong"].iloc[0] - 0.5) < 0.04


def test_pair_requires_strict_superset():
    with pytest.raises(ValueError):
        build_pair(_export(n=50), "audio+text", "text", "classification")


def test_kept_is_undefined_when_full_deployment_does_not_help():
    frame = _export(n=1000)
    pair = build_pair(frame, "text", "audio+text", "classification")
    pair.table["target_correct"] = pair.table["anchor_correct"]      # candidate changes nothing
    result = evaluate(pair, {"u": 1 - pair.table["max_probability"].to_numpy()},
                      budgets=(0.25,), draws=20)
    assert np.isnan(result["kept"].iloc[0])


def test_frozen_routers_fit_on_validation_and_transfer():
    from src.hsen.routing import apply_routers, fit_routers
    val = build_pair(_export(seed=0), "text", "audio+text", "classification")
    test = build_pair(_export(seed=1), "text", "audio+text", "classification")
    fitted = fit_routers(val, seed=0)
    before = {k: v.copy() for k, v in apply_routers(fitted, test).items()}
    test.table["target_correct"] = 1 - test.table["target_correct"]   # test labels must not matter
    after = apply_routers(fitted, test)
    for name in ("uncertainty_maxprob", "class_rule", "gain_logistic", "gain_forest"):
        np.testing.assert_allclose(before[name], after[name], rtol=0, atol=1e-12)
    result = evaluate(build_pair(_export(seed=1), "text", "audio+text", "classification"),
                      apply_routers(fitted, build_pair(_export(seed=1), "text", "audio+text", "classification")),
                      budgets=(0.25,), draws=200)
    assert result.set_index("router").loc["gain_logistic", "z"] > 3.0       # planted signal transfers


def test_allocate_respects_budget_costs_and_one_option_per_sample():
    from src.hsen.routing import allocate
    rng = np.random.default_rng(0)
    gains = {"a": np.array([0.9, 0.1, 0.5, 0.0]), "b": np.array([0.8, 0.95, 0.0, 0.0])}
    avail = {"a": np.ones(4, bool), "b": np.array([1, 1, 1, 0], bool)}
    chosen = allocate(gains, avail, {"a": 1.0, "b": 2.0}, budget=0.75, rng=rng)   # 3 cost units
    spent = sum({"a": 1.0, "b": 2.0}[c] for c in chosen if c is not None)
    assert spent <= 3.0 + 1e-9
    assert chosen[0] == "a"                       # 0.9/1 beats 0.8/2
    assert chosen[3] is None or chosen[3] == "a"  # b unavailable for sample 3
    assert len([c for c in chosen if c is not None]) == len(set(i for i, c in enumerate(chosen) if c is not None))


def test_multi_choice_learns_which_option_helps():
    from src.hsen.routing import evaluate_multi
    rng = np.random.default_rng(3)
    n, K = 3000, 3
    conf = rng.uniform(0.3, 1.0, n)
    anchor = rng.random(n) < conf
    cls = rng.integers(0, K, n)                    # class 0 fixed by A, class 1 by B
    table = pd.DataFrame({"sample_id": [f"CMU-MOSEI_v{i//4}_{i%4}" for i in range(n)],
                          "group": [f"v{i//4}" for i in range(n)],
                          "anchor_correct": anchor.astype(int), "max_probability": conf,
                          "softmax_entropy": 1 - conf, "predicted_id": cls})
    table["A_correct"] = (anchor | ((cls == 0) & (rng.random(n) < 0.8))).astype(int)
    table["B_correct"] = (anchor | ((cls == 1) & (rng.random(n) < 0.8))).astype(int)
    table["A_available"] = True
    table["B_available"] = True
    r = evaluate_multi(table, ["A", "B"], {"A": 1.0, "B": 1.0}, budgets=(0.25,), draws=100).set_index("policy")
    assert r.loc["learned_per_option", "accuracy"] > r.loc["uncertainty_fixed_A", "accuracy"]
    assert r.loc["oracle", "accuracy"] >= r["accuracy"].max() - 1e-12


def test_allocate_stop_rule_never_buys_non_positive_gain():
    from src.hsen.routing import allocate
    gains = {"a": np.array([0.3, -0.1, 0.0, 0.2])}
    chosen = allocate(gains, {"a": np.ones(4, bool)}, {"a": 1.0}, budget=1.0,
                      rng=np.random.default_rng(0), min_gain=0.0)
    assert list(chosen) == ["a", None, None, "a"]          # budget allowed 4, gain allowed 2


def test_extra_features_are_used_consistently_by_fit_and_apply():
    from src.hsen.routing import _features, apply_routers, fit_routers
    val = build_pair(_export(seed=0), "text", "audio+text", "classification")
    test = build_pair(_export(seed=1), "text", "audio+text", "classification")
    base = _features(val.table, 4).shape[1]
    val.table["extra_b"] = 1.0; val.table["extra_a"] = 2.0
    test.table["extra_a"] = 2.0; test.table["extra_b"] = 1.0
    assert _features(val.table, 4).shape[1] == base + 2
    np.testing.assert_array_equal(_features(val.table, 4)[:, -2:], [[2.0, 1.0]] * len(val.table))
    scores = apply_routers(fit_routers(val, seed=0), test)
    assert np.isfinite(scores["gain_logistic"]).all()
