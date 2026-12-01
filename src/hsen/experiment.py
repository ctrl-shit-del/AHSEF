"""Assemble a runnable HSEN experiment from manifests, caches and a config.

This is the join between everything built separately: the audited manifests, the
label adapters, the three feature caches, the architecture and the trainer.  Both
execution profiles come through :func:`build_experiment`, so a profile can only
change what :class:`~src.hsen.training.hsen_trainer.TrainerConfig` exposes.  It
cannot reach past this function to build a different model.

The data fraction applies to **training only**.  Validation and test are always
whole, because the point of the 25% profile is a fast estimate of what the full
run will do, and an estimate measured on a quarter of the validation set is
noisier for no gain in speed that matters -- validation is a fraction of the cost
of training.  It also keeps every run's numbers computed on the same evaluation
samples, which is what makes the fast profile's ranking of two configurations
mean anything for the slow one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.hsen.audit import SPLITS, assert_clean, audit_manifests, render
from src.hsen.data import HSENDataset, stratified_subset
from src.hsen.extract import cache_dir
from src.hsen.features.store import SequenceFeatureStore
from src.hsen.labels.base import label_set_from_manifest, resolve_label_adapter
from src.hsen.manifests import EXPERIMENTS, MODALITY_PAYLOADS, SPEAKER_VERIFIED_DATASETS, load_all
from src.hsen.models.hsen import DEFAULT_INPUT_DIMS, HSENConfig
from src.hsen.training.hsen_trainer import HSENTrainer, TrainerConfig
from src.hsen.training.losses import LossConfig

#: Which label protocol and dataset each experiment trains under.  Mirrors
#: :data:`src.hsen.manifests.EXPERIMENTS` deliberately -- an experiment that can
#: be trained must first be an experiment whose manifests exist.
EXPERIMENT_DATASETS = {name: config.dataset for name, config in EXPERIMENTS.items()}


class ExperimentError(RuntimeError):
    """Raised when an experiment cannot be assembled."""


@dataclass
class ExperimentBundle:
    """Everything a trainer needs, plus the provenance of how it was built."""

    experiment: str
    dataset: str
    datasets: dict[str, HSENDataset]
    manifests: dict[str, pd.DataFrame]
    class_names: tuple[str, ...]
    model_config: HSENConfig
    audit: dict = field(default_factory=dict)


def open_feature_sources(
    experiment: str, split: str, modalities: tuple[str, ...], feature_root: Path | None = None,
) -> dict[str, SequenceFeatureStore]:
    """Open one cache per modality for one split.

    A modality with no cache is reported as a missing extraction step rather
    than skipped: silently training audio+text under the name audio+video+text
    would put a wrong row in the ablation table.
    """
    sources: dict[str, SequenceFeatureStore] = {}
    missing: list[str] = []
    for modality in modalities:
        root = cache_dir(experiment, modality, split, feature_root)
        index = root / "index.json"
        if not index.exists():
            missing.append(f"{modality}/{split}")
            continue
        record = json.loads(index.read_text(encoding="utf-8"))
        sources[modality] = SequenceFeatureStore.open(
            root, record["fingerprint"], modality, int(record["feature_dim"]),
        )
    if missing:
        commands = "\n".join(
            f"    python -m src.hsen.extract --experiment {experiment} "
            f"--modality {item.split('/')[0]} --split {item.split('/')[1]}"
            for item in missing
        )
        raise ExperimentError(
            f"No feature cache for {missing}. Extract them first:\n{commands}"
        )
    return sources


def infer_input_dims(sources: dict[str, SequenceFeatureStore]) -> dict[str, int]:
    """Take each modality's width from its cache, not from a hardcoded default.

    CMU-MOSEI's provided features are 74-d audio and 35-d vision, nothing like
    IEMOCAP's 768-d emotion2vec frames, and the projection layer is what makes
    that irrelevant to the trunk.  Reading the width from the cache is what lets
    one model config serve both without a per-dataset special case.
    """
    return dict(DEFAULT_INPUT_DIMS) | {
        modality: int(source.feature_dim) for modality, source in sources.items()
    }


def run_feature_root(summary: dict) -> Path | None:
    """The feature root a finished run actually trained on.

    Anything that rebuilds a run's inputs -- subset export, scoring -- must read
    the same caches, or it silently evaluates the model on different features.
    Newer runs record ``trainer_config.feature_dir``; runs from before that field
    record it in the audit's feature provenance. A run with neither used the
    default root.
    """
    explicit = summary.get("trainer_config", {}).get("feature_dir")
    if explicit:
        return Path(explicit)

    def find(node):
        if isinstance(node, dict):
            features = node.get("features")
            if isinstance(features, dict) and "feature_root" in features:
                return features["feature_root"]
            for value in node.values():
                found = find(value)
                if found:
                    return found
        return None

    recorded = find(summary.get("audit", {})) or find(summary)
    if recorded and recorded != "experiments/hsen":
        return Path(recorded)
    return None


#: Floor for a per-dimension standard deviation. A dimension that is constant
#: on the training split is centred but not divided, rather than blown up.
STANDARDIZE_MIN_STD = 1e-6


class StandardizedSource:
    """A feature source whose frames are z-scored per dimension.

    The statistics are fitted once, on the training split, and applied
    unchanged to every split -- so no validation or test frame ever informs
    the transform. This is for container features whose dimensions live on
    unrelated scales (CMU-MOSEI's COVAREP spans roughly -52 to +500), which a
    per-frame LayerNorm alone does not equalise.
    """

    def __init__(self, source, mean, std):
        self.source = source
        self.feature_dim = source.feature_dim
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    def __contains__(self, sample_id: str) -> bool:
        return sample_id in self.source

    def load(self, sample_ids):
        return [((np.asarray(array, dtype=np.float32) - self.mean) / self.std)
                for array in self.source.load(sample_ids)]


def fit_standardization(source, sample_ids) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-dimension mean and std over every frame of the given (training) ids."""
    total, total_sq, frames = None, None, 0
    for start in range(0, len(sample_ids), 512):
        for array in source.load(sample_ids[start:start + 512]):
            array = np.asarray(array, dtype=np.float64)
            if total is None:
                total = np.zeros(array.shape[1])
                total_sq = np.zeros(array.shape[1])
            total += array.sum(0)
            total_sq += (array ** 2).sum(0)
            frames += array.shape[0]
    if not frames:
        raise ExperimentError("Cannot fit standardization: no training frames")
    mean = total / frames
    std = np.sqrt(np.maximum(total_sq / frames - mean ** 2, 0.0))
    std = np.where(std < STANDARDIZE_MIN_STD, 1.0, std)
    return mean, std, frames


def build_experiment(
    experiment: str,
    modalities: tuple[str, ...] = ("audio", "video", "text"),
    data_fraction: float = 1.0,
    seed: int = 42,
    fusion: str = "husformer",
    model_overrides: dict | None = None,
    feature_root: Path | None = None,
    include_test: bool = True,
    strict_features: bool = True,
    subset_seed: int | None = None,
    standardize: tuple[str, ...] = (),
) -> ExperimentBundle:
    """Build the datasets and the architecture for one experiment.

    ``subset_seed`` seeds the stratified training-fraction draw and defaults to
    ``seed``.  A study that varies ``seed`` while holding ``subset_seed`` fixed
    is measuring initialisation and batch-order variance on one fixed training
    set; one that lets both move is also measuring which quarter of the data
    was drawn.
    """
    subset_seed = seed if subset_seed is None else subset_seed
    if experiment not in EXPERIMENT_DATASETS:
        raise ExperimentError(
            f"Unknown experiment {experiment!r}; expected one of "
            f"{sorted(EXPERIMENT_DATASETS)}"
        )
    dataset_name = EXPERIMENT_DATASETS[experiment]
    protocol = EXPERIMENTS[experiment].label_protocol
    adapter = resolve_label_adapter(protocol)
    space = adapter.label_space()

    manifests = load_all(experiment)
    wanted = [split for split in SPLITS if include_test or split != "test"]
    manifests = {split: manifests[split] for split in wanted}

    # The audit runs again here, over the manifests as they are on disk right
    # now, rather than trusting the audit.json written when they were built. A
    # manifest edited after the fact is exactly the case a stored verdict misses.
    report = audit_manifests(
        experiment=experiment,
        frames=manifests,
        class_names=space.classes,
        modalities=MODALITY_PAYLOADS.get(dataset_name),
        speaker_check_required=dataset_name in SPEAKER_VERIFIED_DATASETS,
        cache_root=(Path(feature_root) if feature_root else Path("experiments/hsen"))
        / experiment / "features",
        speaker_overlap_declared=EXPERIMENTS[experiment].speaker_overlap_declared,
    )
    print(render(report))
    assert_clean(report)

    if data_fraction < 1.0:
        selected = stratified_subset(manifests["train"], data_fraction, subset_seed)
        manifests["train"] = manifests["train"].iloc[selected].reset_index(drop=True)
        print(
            f"Training fraction {data_fraction:.0%}: "
            f"{len(manifests['train']):,} of {len(selected):,} selected rows "
            f"(stratified, subset seed {subset_seed}). Validation and test are complete."
        )

    datasets: dict[str, HSENDataset] = {}
    input_dims: dict[str, int] = dict(DEFAULT_INPUT_DIMS)
    # Which caches a run read is part of its provenance: two runs with the same
    # flags but different --feature_dir trained on different inputs.
    feature_provenance: dict = {
        "feature_root": str(feature_root) if feature_root else "experiments/hsen",
        "caches": {},
        "standardize": {},
    }
    unknown = set(standardize) - set(modalities)
    if unknown:
        raise ExperimentError(f"--standardize names modalities not in this run: {sorted(unknown)}")
    statistics = {}
    if standardize:
        # Fitted on the full training manifest, before any data_fraction draw,
        # and only on rows that actually carry the modality.
        train_frame = load_all(experiment)["train"]
        for modality in standardize:
            flag = f"has_{modality}"
            rows = train_frame[train_frame[flag].fillna(False).astype(bool)] \
                if flag in train_frame.columns else train_frame
            source = open_feature_sources(experiment, "train", (modality,), feature_root)[modality]
            mean, std, frames = fit_standardization(source, rows["sample_id"].astype(str).tolist())
            statistics[modality] = (mean, std)
            feature_provenance["standardize"][modality] = {
                "fit_split": "train", "frames": int(frames),
                "stats_sha256": hashlib.sha256(
                    np.concatenate([mean, std]).astype(np.float64).tobytes()).hexdigest(),
            }
    for split, frame in manifests.items():
        sources = open_feature_sources(experiment, split, modalities, feature_root)
        sources = {m: StandardizedSource(s, *statistics[m]) if m in statistics else s
                   for m, s in sources.items()}
        for modality in modalities:
            root = cache_dir(experiment, modality, split, feature_root)
            index = json.loads((root / "index.json").read_text(encoding="utf-8"))
            feature_provenance["caches"][f"{modality}/{split}"] = {
                "fingerprint": index["fingerprint"],
                "feature_dim": int(index["feature_dim"]),
                "resolved_path": str(root.resolve()),
            }
        input_dims |= infer_input_dims(sources)
        datasets[split] = HSENDataset(
            manifest=frame,
            sources=sources,
            labels=label_set_from_manifest(frame, space, adapter.build(frame.head(0)).provenance),
            modalities=modalities,
            strict=strict_features,
        )

    config = HSENConfig(
        modalities=tuple(modalities),
        num_classes=space.num_classes,
        label_space=space.name,
        task="multi_label" if protocol == "mosei_emotion6" else "single_label",
        fusion=fusion,
        input_dims=input_dims,
        **(model_overrides or {}),
    )

    return ExperimentBundle(
        experiment=experiment,
        dataset=dataset_name,
        datasets=datasets,
        manifests=manifests,
        class_names=space.classes,
        model_config=config,
        audit=report.to_dict() | {"split_policy": EXPERIMENTS[experiment].split_policy,
                                  "features": feature_provenance},
    )


def run_experiment(
    trainer_config: TrainerConfig,
    modalities: tuple[str, ...] = ("audio", "video", "text"),
    fusion: str = "husformer",
    loss_config: LossConfig | None = None,
    model_overrides: dict | None = None,
    feature_root: Path | None = None,
    standardize: tuple[str, ...] = (),
) -> dict:
    """Build and train one experiment.  The single entry point both profiles use."""
    bundle = build_experiment(
        experiment=trainer_config.experiment,
        modalities=modalities,
        data_fraction=trainer_config.data_fraction,
        seed=trainer_config.seed,
        fusion=fusion,
        model_overrides=model_overrides,
        feature_root=feature_root,
        include_test=trainer_config.evaluate_test,
        subset_seed=trainer_config.subset_seed,
        standardize=tuple(standardize),
    )
    trainer_config.dataset = bundle.dataset
    trainer = HSENTrainer(
        config=trainer_config,
        model_config=bundle.model_config,
        loss_config=loss_config or LossConfig(),
        datasets=bundle.datasets,
        manifests=bundle.manifests,
        class_names=bundle.class_names,
        audit=bundle.audit,
    )
    return trainer.run()
