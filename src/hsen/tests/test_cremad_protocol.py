"""CREMA-D integration: label protocol, recorded actor split, video gating."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from src.hsen.labels.base import MISSING_CLASS_ID, resolve_label_adapter
from src.hsen.manifests import (
    ACTOR_SPLIT_FILES, EXPERIMENTS, SPEAKER_VERIFIED_DATASETS, ManifestError, recorded_actor_splits,
)
from src.preprocessing.adapters.cremad import CREMADAdapter


def test_label_protocol_order():
    adapter = resolve_label_adapter("cremad_emotion6")
    assert adapter.label_space().classes == ("neutral", "happy", "sad", "angry", "fear", "disgust")
    frame = pd.DataFrame({"sample_id": list("abcdefg"),
                          "emotion": ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]})
    assert adapter.build(frame).class_id.tolist() == [0, 1, 2, 3, 4, 5, MISSING_CLASS_ID]


def test_cremad_speakers_are_verified_not_asserted():
    assert EXPERIMENTS["cremad_emotion6"].dataset in SPEAKER_VERIFIED_DATASETS
    assert not EXPERIMENTS["cremad_emotion6"].speaker_overlap_declared


def test_recorded_split_is_actor_disjoint_and_complete():
    record = json.loads(ACTOR_SPLIT_FILES["cremad_emotion6"].read_text())
    actors = record["actors"]
    assert len(actors) == 91 and set(actors.values()) == {"train", "validation", "test"}
    assert record["counts"] == {"train": 63, "validation": 14, "test": 14}


def test_recorded_split_refuses_unlisted_actors():
    config = EXPERIMENTS["cremad_emotion6"]
    ok = recorded_actor_splits(pd.DataFrame({"speaker": ["1001", "1002"]}), config)
    assert ok.notna().all()
    with pytest.raises(ManifestError):
        recorded_actor_splits(pd.DataFrame({"speaker": ["9999"]}), config)


def test_adapter_gates_video_on_face_scan(tmp_path, monkeypatch):
    import src.preprocessing.core.base_adapter as base

    root = tmp_path / "datasets"
    crema = root / "CREMA-D"
    (crema / "AudioWAV").mkdir(parents=True)
    (crema / "VideoFlash").mkdir()
    names = ["1001_DFA_ANG_XX", "1001_DFA_HAP_XX", "1001_DFA_SAD_XX"]
    for name in names:
        (crema / "AudioWAV" / f"{name}.wav").write_bytes(b"\0" * 100)
        (crema / "VideoFlash" / f"{name}.flv").write_bytes(b"x")
    (crema / "VideoFlash_faces.json").write_text(json.dumps({
        names[0]: {"readable": True, "faces": 16},
        names[1]: {"readable": True, "faces": 0},
        names[2]: {"readable": False, "faces": 0}}))
    monkeypatch.setattr(base, "DATASETS_DIR", root)
    adapter = CREMADAdapter()
    adapter.dataset_dir = crema
    records = {r.extras["emotion_code"]: r for r in adapter.scan()}
    assert set(records["ANG"].modalities) == {"audio", "video"} and records["ANG"].video_path
    assert records["HAP"].modalities == ["audio"] and records["HAP"].video_path is None
    assert records["SAD"].modalities == ["audio"]
