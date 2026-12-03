"""Imputation-based acquisition scores (CAMA-style), for a head-to-head with
confidence routing.

Cohort-based Active Modality Acquisition (Rheude et al., arXiv 2505.16791)
scores a sample for acquiring a missing modality by *imputing* that modality,
running the full model on the imputation, and buying where the imputed outcome
promises most. CAMA uses learned generative imputers; this module uses a
nonparametric stand-in that needs no extra training and cannot leak labels:

    for each sample, find its k nearest TRAINING samples by the anchor
    modalities' pooled features, borrow each neighbour's real candidate-modality
    features, and run the frozen model on (own anchor, borrowed candidate).

Two scores come out of the k imputed predictions:

``imputed_confidence_gain``  mean imputed max-probability minus the anchor's
``imputed_disagreement``     share of imputations whose argmax differs from
                             the anchor's prediction

Neither uses any label. The pool is the training split only, so validation and
test samples never see each other. ``self_check`` replaces the neighbours with
the sample's own real candidate features, which must reproduce the exported
target predictions exactly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.hsen.data import collate_hsen
from src.hsen.experiment import build_experiment, run_feature_root
from src.hsen.export_subsets import load_run, restore_model


def _pooled(dataset, modalities, indices) -> np.ndarray:
    """L2-normalised concatenation of mean-pooled features per modality."""
    rows = []
    for index in indices:
        sample = dataset[index]
        parts = []
        for modality in modalities:
            frames = sample.features.get(modality)
            vector = frames.mean(0) if frames is not None else np.zeros(dataset.feature_dims[modality])
            vector = vector / max(np.linalg.norm(vector), 1e-12)
            parts.append(vector)
        rows.append(np.concatenate(parts))
    return np.asarray(rows, dtype=np.float32)


def _forward(model, samples, modalities, feature_dims, device):
    batch = collate_hsen(samples, modalities=modalities, feature_dims=feature_dims)
    with torch.no_grad():
        out = model({k: v.to(device) for k, v in batch["features"].items()},
                    {k: v.to(device) for k, v in batch["masks"].items()},
                    {k: v.to(device) for k, v in batch["available"].items()})
    return torch.softmax(out["logits"].float(), -1).cpu().numpy()


def _with(sample, keep: tuple[str, ...], borrowed: dict):
    """A copy of ``sample`` with only ``keep`` modalities plus ``borrowed`` ones."""
    features = {m: sample.features[m] for m in keep if m in sample.features}
    features.update(borrowed)
    available = {m: (m in features) for m in sample.available}
    return type(sample)(sample.sample_id, features, available, sample.class_id,
                        sample.valence, sample.arousal, sample.multilabel)


def imputation_scores(run_dir: Path, split: str, anchor: str, target: str, k: int = 10,
                      self_check: bool = False, device_name: str = "cuda") -> dict:
    """CAMA-style scores for one anchor -> target pair of one frozen run."""
    run_dir = Path(run_dir)
    summary = load_run(run_dir)
    trainer = summary.get("trainer_config", {})
    model_config = summary.get("model_config", {})
    modalities = tuple(model_config.get("modalities"))
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    bundle = build_experiment(
        experiment=trainer["experiment"], modalities=modalities,
        fusion=model_config.get("fusion", "concat"),
        model_overrides={key: model_config[key] for key in
                         ("model_dim", "num_layers", "num_heads", "ffn_multiplier", "conv_kernel",
                          "dropout", "attention_dropout", "modality_heads", "predict_valence",
                          "predict_arousal", "max_length") if key in model_config},
        include_test=(split == "test"), feature_root=run_feature_root(summary),
        standardize=tuple(trainer.get("standardize") or ()))
    model, _ = restore_model(run_dir, summary, bundle, device)
    model.eval()

    anchor_mods = tuple(anchor.split("+"))
    candidate_mods = tuple(m for m in target.split("+") if m not in anchor_mods)
    pool, query = bundle.datasets["train"], bundle.datasets[split]
    dims = {m: int(pool.feature_dims[m]) for m in modalities}

    def complete(dataset, index, mods):
        return all(bool(dataset._availability[m][index]) for m in mods)

    pool_idx = [i for i in range(len(pool)) if complete(pool, i, anchor_mods + candidate_mods)]
    query_idx = [i for i in range(len(query)) if complete(query, i, anchor_mods)]
    pool_vecs = _pooled(pool, anchor_mods, pool_idx)
    query_vecs = _pooled(query, anchor_mods, query_idx)
    neighbours = np.argsort(-(query_vecs @ pool_vecs.T), axis=1)[:, :k]

    sample_ids, gain, disagreement, self_probs = [], [], [], []
    for row, qi in enumerate(query_idx):
        sample = query[qi]
        anchor_prob = _forward(model, [_with(sample, anchor_mods, {})], modalities, dims, device)[0]
        if self_check:
            if not complete(query, qi, candidate_mods):
                continue
            own = {m: sample.features[m] for m in candidate_mods}
            self_probs.append(_forward(model, [_with(sample, anchor_mods, own)], modalities, dims, device)[0])
        imputed = [_with(sample, anchor_mods, {m: pool[pool_idx[j]].features[m] for m in candidate_mods})
                   for j in neighbours[row]]
        probs = _forward(model, imputed, modalities, dims, device)
        sample_ids.append(sample.sample_id)
        gain.append(float(probs.max(1).mean() - anchor_prob.max()))
        disagreement.append(float((probs.argmax(1) != anchor_prob.argmax()).mean()))

    result = {"sample_id": sample_ids, "imputed_confidence_gain": np.array(gain),
              "imputed_disagreement": np.array(disagreement), "k": k,
              "pool_size": len(pool_idx)}
    if self_check:
        result["self_probs"] = np.array(self_probs)
    return result
