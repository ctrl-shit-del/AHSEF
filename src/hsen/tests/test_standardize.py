"""Train-only per-dimension standardization, and rebuilding a run's inputs."""
from __future__ import annotations

import numpy as np

from src.hsen.experiment import StandardizedSource, fit_standardization, run_feature_root


class ArraySource:
    def __init__(self, arrays: dict[str, np.ndarray]):
        self.arrays = arrays
        self.feature_dim = next(iter(arrays.values())).shape[1]

    def __contains__(self, sample_id):
        return sample_id in self.arrays

    def load(self, sample_ids):
        return [self.arrays[sample_id] for sample_id in sample_ids]


def _source(seed, n=40, scale=(1.0, 500.0, 0.0)):
    rng = np.random.default_rng(seed)
    arrays = {}
    for index in range(n):
        frames = rng.integers(3, 30)
        x = rng.normal(size=(frames, 3)) * np.array(scale) + np.array([0.0, 100.0, 7.0])
        arrays[f"s{index}"] = x.astype(np.float32)
    return ArraySource(arrays)


def test_train_frames_become_zero_mean_unit_std():
    train = _source(0)
    mean, std, frames = fit_standardization(train, list(train.arrays))
    out = np.concatenate(StandardizedSource(train, mean, std).load(list(train.arrays)))
    assert frames == out.shape[0]
    np.testing.assert_allclose(out[:, :2].mean(0), 0.0, atol=1e-4)
    np.testing.assert_allclose(out[:, :2].std(0), 1.0, atol=1e-3)


def test_constant_dimension_is_centred_not_divided():
    train = _source(0)
    mean, std, _ = fit_standardization(train, list(train.arrays))
    assert std[2] == 1.0 and abs(mean[2] - 7.0) < 1e-5
    out = np.concatenate(StandardizedSource(train, mean, std).load(list(train.arrays)))
    assert np.isfinite(out).all()


def test_statistics_depend_on_training_data_only():
    train, validation = _source(0), _source(1)
    before = fit_standardization(train, list(train.arrays))
    for key in validation.arrays:          # wildly change every validation frame
        validation.arrays[key] = validation.arrays[key] * 1000 + 1e6
    after = fit_standardization(train, list(train.arrays))
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    # and validation is transformed with the *training* statistics
    wrapped = StandardizedSource(validation, before[0], before[1])
    first = next(iter(validation.arrays))
    np.testing.assert_allclose(
        wrapped.load([first])[0], (validation.arrays[first] - before[0]) / before[1], rtol=1e-5)


def test_run_feature_root_prefers_explicit_then_provenance_then_default():
    assert run_feature_root({"trainer_config": {"feature_dir": "experiments/x"}}).as_posix() == "experiments/x"
    nested = {"trainer_config": {}, "audit": {"features": {"feature_root": "experiments/hsen_v2"}}}
    assert run_feature_root(nested).as_posix() == "experiments/hsen_v2"
    assert run_feature_root({"trainer_config": {}, "audit": {"features": {"feature_root": "experiments/hsen"}}}) is None
    assert run_feature_root({"trainer_config": {}}) is None
