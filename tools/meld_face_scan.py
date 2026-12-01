"""Decide MELD video availability before feature extraction.

Runs HSEmotionVideoEncoder.scan -- the exact decoding and YuNet detection that
extraction uses -- over every labelled clip, and writes
``<video_dir>_faces.json``: {clip: {readable, frames_total, frames_sampled,
faces}}. The MELD adapter marks a clip's video available only if it is readable
and at least one sampled frame contains a face, so the extractor never meets a
clip it cannot encode.

    python meld_face_scan.py --root datasets/MELD/MELD.Raw --repo AHSEF --jobs 16
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

SPLITS = {
    "train": ("train_sent_emo.csv", "train_splits"),
    "validation": ("dev_sent_emo.csv", "dev_splits_complete"),
    "test": ("test_sent_emo.csv", "output_repeated_splits_test"),
}
_encoder = None


def _init(repo: str, model: str, detector: str) -> None:
    global _encoder
    sys.path.insert(0, repo)
    import cv2
    cv2.setNumThreads(1)
    from src.hsen.features.video_hsemotion import HSEmotionVideoEncoder
    _encoder = HSEmotionVideoEncoder(model, detector)


def _scan(path: str) -> dict:
    if not Path(path).exists():
        return {"readable": False, "frames_total": 0, "frames_sampled": 0, "faces": 0,
                "missing": True}
    return _encoder.scan(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--detector", required=True)
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()

    with ProcessPoolExecutor(args.jobs, initializer=_init,
                             initargs=(args.repo, args.model, args.detector)) as pool:
        for split, (csv_name, video_dir) in SPLITS.items():
            table = pd.read_csv(args.root / csv_name, encoding="utf-8")
            names = [f"dia{d}_utt{u}" for d, u in zip(table.Dialogue_ID, table.Utterance_ID)]
            paths = [str(args.root / video_dir / f"{name}.mp4") for name in names]
            results = dict(zip(names, pool.map(_scan, paths, chunksize=8)))
            (args.root / f"{video_dir}_faces.json").write_text(json.dumps(results, indent=1))
            usable = sum(r["readable"] and r["faces"] > 0 for r in results.values())
            print(f"{split:10} clips={len(names):5} usable={usable:5} "
                  f"unreadable={sum(not r['readable'] for r in results.values())} "
                  f"no_face={sum(r['readable'] and r['faces'] == 0 for r in results.values())}",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
