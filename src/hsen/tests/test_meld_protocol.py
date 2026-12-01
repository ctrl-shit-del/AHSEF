"""MELD integration: transcript repair, label protocol, declared speaker overlap,
video availability from the face scan, and the HSEmotion encoder's spec."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.hsen.audit import check_speaker_independence
from src.hsen.labels.base import MISSING_CLASS_ID, resolve_label_adapter
from src.hsen.manifests import EXPERIMENTS
from src.preprocessing.adapters.meld import MELDAdapter, repair_meld_text


@pytest.mark.parametrize("raw, fixed", [
    ("company\x92s", "company’s"),
    ("Let's\x97 I", "Let's— I"),
    ("wait\x85", "wait…"),
    ("\x93hi\x94", "“hi”"),
    ("x\x81y", "x\x81y"),          # undefined in cp1252: kept, not dropped
    ("café", "café"),    # real Latin-1 letters are untouched
    ("plain", "plain"),
])
def test_transcript_repair(raw, fixed):
    assert repair_meld_text(raw) == fixed


def test_label_protocol_order_and_coverage():
    adapter = resolve_label_adapter("meld_emotion7")
    assert adapter.label_space().classes == (
        "neutral", "happy", "surprise", "angry", "sad", "disgust", "fear")
    frame = pd.DataFrame({"sample_id": list("abcdefgh"),
                          "emotion": ["neutral", "happy", "surprise", "angry",
                                      "sad", "disgust", "fear", "excited"]})
    assert adapter.selects(frame).tolist() == [True] * 7 + [False]
    labels = adapter.build(frame)
    assert labels.class_id.tolist() == [0, 1, 2, 3, 4, 5, 6, MISSING_CLASS_ID]
    assert labels.valence is None and labels.arousal is None


def test_speaker_overlap_passes_only_when_declared_and_keeps_evidence():
    frames = {"train": pd.DataFrame({"speaker_id": ["Joey", "Ross"]}),
              "validation": pd.DataFrame({"speaker_id": ["Joey"]}),
              "test": pd.DataFrame({"speaker_id": ["Kim"]})}
    assert not check_speaker_independence(frames).passed
    declared = check_speaker_independence(frames, overlap_declared=True)
    assert declared.passed and declared.evidence["declared_overlap"]
    assert declared.evidence["overlaps"] == {"train|validation": ["Joey"]}
    assert "DECLARED EXCEPTION" in declared.detail


def test_only_meld_declares_speaker_overlap():
    declared = {name for name, config in EXPERIMENTS.items() if config.speaker_overlap_declared}
    assert declared == {"meld_emotion7"}


@pytest.fixture
def meld_root(tmp_path, monkeypatch):
    import src.preprocessing.core.base_adapter as base

    root = tmp_path / "datasets"
    meld = root / "MELD"
    (meld / "train_splits").mkdir(parents=True)
    (meld / "train_splits_wav").mkdir()
    rows = []
    for utt, text in enumerate(["it\x92s fine", "hello", "no face here", "unreadable"]):
        rows.append({"Sr No.": utt, "Utterance": text, "Speaker": "Joey", "Emotion": "joy",
                     "Sentiment": "positive", "Dialogue_ID": 0, "Utterance_ID": utt,
                     "Season": 1, "Episode": 1, "StartTime": "00:00:01,000",
                     "EndTime": "00:00:02,000"})
        (meld / "train_splits" / f"dia0_utt{utt}.mp4").write_bytes(b"x")
    pd.DataFrame(rows).to_csv(meld / "train_sent_emo.csv", index=False)
    (meld / "train_splits_wav" / "dia0_utt0.wav").write_bytes(b"\0" * 100)
    scan = {"dia0_utt0": {"readable": True, "faces": 12},
            "dia0_utt1": {"readable": True, "faces": 3},
            "dia0_utt2": {"readable": True, "faces": 0},
            "dia0_utt3": {"readable": False, "faces": 0}}
    (meld / "train_splits_faces.json").write_text(json.dumps(scan))
    monkeypatch.setattr(base, "DATASETS_DIR", root)
    return root


def test_adapter_gates_video_on_face_scan_and_attaches_audio(meld_root):
    adapter = MELDAdapter()
    adapter.dataset_dir = meld_root / "MELD"
    records = {r.sample_id: r for r in adapter.scan()}
    assert set(records) == {f"train_dia0_utt{i}" for i in range(4)}
    assert records["train_dia0_utt0"].text == "it’s fine"
    assert adapter.text_repairs == 1
    has = {sid: set(r.modalities) for sid, r in records.items()}
    assert has["train_dia0_utt0"] == {"audio", "video", "text"}
    assert has["train_dia0_utt1"] == {"video", "text"}      # no WAV
    assert has["train_dia0_utt2"] == {"text"}               # no face
    assert has["train_dia0_utt3"] == {"text"}               # unreadable


def test_hsemotion_fingerprint_tracks_outputs_not_speed(tmp_path):
    from src.hsen.features.video_hsemotion import HSEmotionVideoEncoder

    model, detector = tmp_path / "m.onnx", tmp_path / "d.onnx"
    model.write_bytes(b"model-a")
    detector.write_bytes(b"detector")
    base = HSEmotionVideoEncoder(model, detector).spec.fingerprint
    assert HSEmotionVideoEncoder(model, detector, num_threads=2).spec.fingerprint == base
    assert HSEmotionVideoEncoder(model, detector, score_threshold=0.5).spec.fingerprint != base
    model.write_bytes(b"model-b")
    assert HSEmotionVideoEncoder(model, detector).spec.fingerprint != base
