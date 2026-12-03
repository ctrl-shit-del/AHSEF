"""Every metric this phase reports, computed in the declared class order.

Section 11 is explicit that aggregate accuracy must not be allowed to hide a
weak class, so every categorical result carries per-class precision, recall,
F1 and support alongside the aggregates, and the confusion matrix is indexed by
the label space's declared order rather than by whatever order the labels
happened to appear in.

Three metric families, because there are three tasks:

single-label
    Accuracy, weighted F1 (IEMOCAP's primary), macro F1, per-class F1,
    confusion matrix.

multi-label
    Micro-F1 and macro-F1, plus the exact-set-match accuracy LDDU and CARAT
    report as "accuracy" -- which is a much harsher number than per-sample
    top-1 and must never be printed under the same heading.

regression
    CCC, MAE, RMSE and Pearson r.  CCC is first because it is the one that
    catches a model predicting the mean: such a model has respectable MAE and a
    CCC near zero.

CMU-MOSEI's sentiment protocol additionally reports Acc7, Acc2 and a binary F1,
and the two Acc2 conventions in the literature differ on whether neutral clips
are excluded.  Both are computed and both are named, because quoting one as the
other is the most common way MOSEI numbers stop being comparable.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.hsen.evidential import alpha_from_logits, dirichlet_mean, uncertainty_decomposition
from src.hsen.labels.base import MISSING_CLASS_ID


def _to_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


# ======================================================================
# Categorical
# ======================================================================

def classification_metrics(
    logits, targets, class_names: tuple[str, ...], prefix: str = "",
) -> dict:
    """Accuracy, weighted/macro F1, per-class detail and the confusion matrix."""
    logits, targets = _to_numpy(logits), _to_numpy(targets).astype(np.int64)
    valid = targets != MISSING_CLASS_ID
    labels = list(range(len(class_names)))

    if not valid.any():
        empty = {f"{prefix}{name}": float("nan")
                 for name in ("accuracy", "weighted_f1", "macro_f1")}
        return empty | {f"{prefix}per_class": {}, f"{prefix}confusion_matrix": [],
                        f"{prefix}support": 0}

    predictions = logits[valid].argmax(axis=-1)
    truth = targets[valid]

    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=labels, zero_division=0,
    )
    per_class = {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(class_names)
    }
    return {
        f"{prefix}accuracy": float(accuracy_score(truth, predictions)),
        f"{prefix}weighted_f1": float(
            f1_score(truth, predictions, labels=labels, average="weighted", zero_division=0)
        ),
        f"{prefix}macro_f1": float(
            f1_score(truth, predictions, labels=labels, average="macro", zero_division=0)
        ),
        f"{prefix}per_class": per_class,
        f"{prefix}confusion_matrix": confusion_matrix(
            truth, predictions, labels=labels
        ).tolist(),
        f"{prefix}support": int(valid.sum()),
    }


def multilabel_metrics(
    logits, targets, class_names: tuple[str, ...], threshold: float = 0.5, prefix: str = "",
) -> dict:
    """Micro/macro F1, per-label F1, and exact-set-match accuracy."""
    logits, targets = _to_numpy(logits), _to_numpy(targets)
    valid = np.isfinite(targets).all(axis=-1)
    if not valid.any():
        return {f"{prefix}{name}": float("nan")
                for name in ("accuracy", "micro_f1", "macro_f1")} | {f"{prefix}support": 0}

    probabilities = 1.0 / (1.0 + np.exp(-logits[valid]))
    predictions = (probabilities >= threshold).astype(np.int64)
    truth = targets[valid].astype(np.int64)

    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, average=None, labels=list(range(len(class_names))), zero_division=0,
    )
    return {
        # The LDDU/CARAT convention: a sample counts as correct only when the
        # whole predicted label set matches. Reporting per-label accuracy under
        # this name would inflate it by tens of points.
        f"{prefix}accuracy": float((predictions == truth).all(axis=1).mean()),
        f"{prefix}micro_f1": float(
            f1_score(truth, predictions, average="micro", zero_division=0)
        ),
        f"{prefix}macro_f1": float(
            f1_score(truth, predictions, average="macro", zero_division=0)
        ),
        f"{prefix}per_class": {
            name: {
                "precision": float(precision[index]), "recall": float(recall[index]),
                "f1": float(f1[index]), "support": int(support[index]),
            }
            for index, name in enumerate(class_names)
        },
        f"{prefix}support": int(valid.sum()),
    }


# ======================================================================
# Regression
# ======================================================================

def concordance_correlation(prediction: np.ndarray, target: np.ndarray) -> float:
    """Lin's concordance correlation coefficient."""
    if prediction.size < 2:
        return float("nan")
    prediction_mean, target_mean = prediction.mean(), target.mean()
    prediction_var, target_var = prediction.var(), target.var()
    covariance = ((prediction - prediction_mean) * (target - target_mean)).mean()
    denominator = prediction_var + target_var + (prediction_mean - target_mean) ** 2
    return float(2 * covariance / denominator) if denominator > 1e-12 else float("nan")


def regression_metrics(prediction, target, prefix: str = "") -> dict:
    """CCC, MAE, RMSE and Pearson r over the finitely-supervised rows."""
    prediction, target = _to_numpy(prediction).ravel(), _to_numpy(target).ravel()
    valid = np.isfinite(prediction) & np.isfinite(target)
    if valid.sum() < 2:
        return {f"{prefix}{name}": float("nan")
                for name in ("ccc", "mae", "rmse", "pearson")} | {f"{prefix}support": int(valid.sum())}

    prediction, target = prediction[valid], target[valid]
    correlation = (
        float(np.corrcoef(prediction, target)[0, 1])
        if prediction.std() > 1e-12 and target.std() > 1e-12 else float("nan")
    )
    return {
        f"{prefix}ccc": concordance_correlation(prediction, target),
        f"{prefix}mae": float(np.abs(prediction - target).mean()),
        f"{prefix}rmse": float(np.sqrt(((prediction - target) ** 2).mean())),
        f"{prefix}pearson": correlation,
        f"{prefix}support": int(valid.sum()),
    }


# ======================================================================
# CMU-MOSEI sentiment protocol
# ======================================================================

def sentiment_metrics(logits, class_ids, valence_prediction=None, valence_target=None) -> dict:
    """Acc7, both Acc2 conventions, and the binary F1 that accompanies them.

    The class ids are the seven ordinal buckets, so a continuous score is
    recovered as ``bucket - 3`` for the binary split.  ``acc2_non_neutral``
    excludes neutral clips (the older Zadeh convention); ``acc2_non_negative``
    keeps them on the positive side (the convention most recent papers use).
    Both appear because the difference between them is worth several points.
    """
    logits, class_ids = _to_numpy(logits), _to_numpy(class_ids).astype(np.int64)
    valid = class_ids != MISSING_CLASS_ID
    if not valid.any():
        return {}

    predicted_bucket = logits[valid].argmax(axis=-1)
    true_bucket = class_ids[valid]
    predicted_score = predicted_bucket.astype(np.float64) - 3.0
    # The binary truth must come from the continuous annotation, not the
    # rounded bucket: bucket - 3 puts a clip scored -0.4 on the non-negative
    # side and drops every |score| <= 0.5 from the non-neutral split, which
    # is not the convention the published Acc2 numbers use.
    true_score = true_bucket.astype(np.float64) - 3.0
    if valence_target is not None:
        continuous = _to_numpy(valence_target).astype(np.float64).ravel()[valid] * 3.0
        true_score = np.where(np.isfinite(continuous), continuous, true_score)

    metrics = {"acc7": float(accuracy_score(true_bucket, predicted_bucket))}

    non_neutral = true_score != 0
    if non_neutral.any():
        truth = (true_score[non_neutral] > 0).astype(np.int64)
        predictions = (predicted_score[non_neutral] > 0).astype(np.int64)
        metrics["acc2_non_neutral"] = float(accuracy_score(truth, predictions))
        metrics["f1_non_neutral"] = float(f1_score(truth, predictions, zero_division=0))

    truth = (true_score >= 0).astype(np.int64)
    predictions = (predicted_score >= 0).astype(np.int64)
    metrics["acc2_non_negative"] = float(accuracy_score(truth, predictions))
    metrics["f1_non_negative"] = float(f1_score(truth, predictions, zero_division=0))

    # The regression head predicts the same quantity on a [-1, 1] scale, so its
    # MAE and correlation are directly comparable with the published MOSEI
    # numbers once rescaled back to [-3, 3].
    if valence_prediction is not None and valence_target is not None:
        scaled = regression_metrics(
            _to_numpy(valence_prediction) * 3.0, _to_numpy(valence_target) * 3.0,
            prefix="score_",
        )
        metrics.update(scaled)
        metrics.update(score_sentiment_metrics(valence_prediction, valence_target))
    return metrics


def score_sentiment_metrics(valence_prediction, valence_target) -> dict:
    """Acc7 / Acc2 / F1 from the regression head's continuous score.

    This is the convention the published MOSEI numbers use: the model emits a
    score in [-3, 3], Acc7 rounds both sides after clipping, and Acc2 thresholds
    both sides at zero. Only meaningful when the head was trained
    (``lambda_valence > 0``); with an untrained head these are noise.
    """
    predicted = _to_numpy(valence_prediction).astype(np.float64).ravel() * 3.0
    truth = _to_numpy(valence_target).astype(np.float64).ravel() * 3.0
    valid = np.isfinite(predicted) & np.isfinite(truth)
    if not valid.any():
        return {}
    predicted, truth = predicted[valid], truth[valid]

    metrics = {"reg_acc7": float(np.mean(
        np.rint(np.clip(predicted, -3, 3)) == np.rint(np.clip(truth, -3, 3))
    ))}
    non_neutral = truth != 0
    if non_neutral.any():
        t, p = truth[non_neutral] > 0, predicted[non_neutral] > 0
        metrics["reg_acc2_non_neutral"] = float(accuracy_score(t, p))
        metrics["reg_f1_non_neutral"] = float(f1_score(t, p, average="weighted", zero_division=0))
    t, p = truth >= 0, predicted >= 0
    metrics["reg_acc2_non_negative"] = float(accuracy_score(t, p))
    metrics["reg_f1_non_negative"] = float(f1_score(t, p, average="weighted", zero_division=0))
    return metrics


# ======================================================================
# Calibration and evidential uncertainty
# ======================================================================

def _binned_calibration(confidence: np.ndarray, correct: np.ndarray,
                        bins: int = 15) -> tuple[float, float]:
    """Expected and maximum calibration error over equal-width bins.

    Equal-width rather than equal-count: the literature this is compared
    against uses equal-width, and the two differ by enough that quoting one as
    the other would be misleading. Empty bins contribute nothing rather than
    zero, which is not the same thing when the bins are averaged.
    """
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(confidence)
    if total == 0:
        return float("nan"), float("nan")
    expected, maximum = 0.0, 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        inside = (confidence > lower) & (confidence <= upper)
        if lower == 0.0:
            inside |= confidence == 0.0
        count = int(inside.sum())
        if not count:
            continue
        gap = abs(float(confidence[inside].mean()) - float(correct[inside].mean()))
        expected += (count / total) * gap
        maximum = max(maximum, gap)
    return float(expected), float(maximum)


def _error_detection_auroc(uncertainty: np.ndarray, correct: np.ndarray) -> float:
    """AUROC for ranking errors above correct predictions by uncertainty.

    The question a routing policy actually asks -- "is this one I should not
    trust?" -- is a ranking question, and ECE cannot answer it: a model can be
    perfectly calibrated in aggregate and still rank its own errors no better
    than chance. Both are reported for that reason.
    """
    errors = ~correct.astype(bool)
    if errors.sum() == 0 or errors.sum() == len(errors):
        return float("nan")
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(errors.astype(np.int64), uncertainty))


def confidence_report(uncertainty: np.ndarray, correct: np.ndarray,
                      name: str, bins: int = 15) -> dict:
    """One uncertainty measure scored as both a calibrator and a ranker."""
    confidence = 1.0 - np.clip(uncertainty, 0.0, 1.0)
    expected, maximum = _binned_calibration(confidence, correct, bins)
    return {
        f"{name}_ece": expected,
        f"{name}_mce": maximum,
        f"{name}_auroc": _error_detection_auroc(uncertainty, correct),
        f"{name}_mean": float(np.mean(uncertainty)),
        f"{name}_mean_when_correct": float(np.mean(uncertainty[correct.astype(bool)]))
                                     if correct.any() else float("nan"),
        f"{name}_mean_when_wrong": float(np.mean(uncertainty[~correct.astype(bool)]))
                                   if (~correct.astype(bool)).any() else float("nan"),
    }


def evidential_metrics(logits, targets, bins: int = 15, prefix: str = "") -> dict:
    """Every H4 number, from one model's own outputs.

    Four confidence scores from the SAME predictions, so the comparison is
    between measures rather than between models:

        softmax   the max softmax probability -- the incumbent
        entropy   1 - normalised entropy of the Dirichlet mean
        vacuity   1 - K/S, evidence mass
        composite 1 - (vacuity + (1 - vacuity) * dissonance)

    The predicted class is identical under all four, so accuracy is identical
    and only the ordering and the calibration of confidence differ. That is
    precisely the comparison H4 claims to win, and running it inside one model
    removes the obvious confound.
    """
    logits_tensor = logits if isinstance(logits, torch.Tensor) else torch.as_tensor(logits)
    logits_tensor = logits_tensor.detach().float().cpu()
    truth = _to_numpy(targets).astype(np.int64)

    valid = truth != MISSING_CLASS_ID
    if valid.sum() < 2:
        return {}
    logits_tensor, truth = logits_tensor[valid], truth[valid]

    predictions = logits_tensor.argmax(dim=-1).numpy()
    correct = (predictions == truth)

    alpha = alpha_from_logits(logits_tensor.double())
    pieces = uncertainty_decomposition(alpha)
    softmax_confidence = torch.softmax(logits_tensor.double(), dim=-1).max(dim=-1).values
    # The evidential head is trained through alpha = softplus(f) + 1, never
    # through softmax(f), so softmax(f) is not a probability this model was
    # taught to calibrate -- comparing against it alone flatters every
    # Dirichlet measure. max(alpha / S) is this head's own expected-probability
    # confidence and is the fair within-model incumbent.
    dirichlet_confidence = dirichlet_mean(alpha).max(dim=-1).values

    report = {"accuracy_check": float(correct.mean()), "n": int(correct.size)}
    report |= confidence_report(
        1.0 - softmax_confidence.numpy(), correct, "softmax", bins)
    report |= confidence_report(
        1.0 - dirichlet_confidence.numpy(), correct, "dirichlet_maxprob", bins)
    report |= confidence_report(
        pieces["dirichlet_entropy"].numpy(), correct, "entropy", bins)
    report |= confidence_report(pieces["vacuity"].numpy(), correct, "vacuity", bins)
    report |= confidence_report(pieces["composite"].numpy(), correct, "composite", bins)
    report |= {
        "dissonance_mean": float(pieces["dissonance"].mean()),
        "evidence_total_mean": float(pieces["evidence_total"].mean()),
        "evidence_total_min": float(pieces["evidence_total"].min()),
        "evidence_total_max": float(pieces["evidence_total"].max()),
    }
    return {f"{prefix}{key}": value for key, value in report.items()}


# ======================================================================
# Driver
# ======================================================================

def evaluate_predictions(
    outputs: dict, targets: dict, class_names: tuple[str, ...], task: str = "single_label",
    dataset: str | None = None, head: str = "softmax",
) -> dict:
    """Every metric appropriate to one task, from stacked epoch predictions."""
    if task == "multi_label":
        metrics = multilabel_metrics(outputs["logits"], targets["multilabel"], class_names)
    else:
        metrics = classification_metrics(outputs["logits"], targets["class_id"], class_names)

    for name in ("valence", "arousal"):
        if name in outputs and name in targets:
            metrics.update(regression_metrics(outputs[name], targets[name], prefix=f"{name}_"))

    if head == "evidential" and task == "single_label":
        metrics["evidential"] = evidential_metrics(
            outputs["logits"], targets["class_id"],
        )

    if dataset == "CMU-MOSEI" and task == "single_label":
        metrics["sentiment"] = sentiment_metrics(
            outputs["logits"], targets["class_id"],
            outputs.get("valence"), targets.get("valence"),
        )
    return metrics


def primary_metric_name(dataset: str, task: str) -> str:
    """Which validation number selects the best checkpoint.

    Section 16 fixes IEMOCAP's as weighted F1.  CMU-MOSEI's multi-label protocol
    is ranked by micro-F1, matching LDDU's headline; its sentiment protocol is
    ranked by weighted F1 for consistency with the categorical head being
    trained, with Acc7 and both Acc2 conventions reported alongside.
    """
    if task == "multi_label":
        return "micro_f1"
    return "weighted_f1"
