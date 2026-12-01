"""Extract 16 kHz mono WAV audio from every labelled MELD clip.

MELD ships utterance-level .mp4 only; emotion2vec needs a waveform. Only clips
named by a split's CSV are converted (the release carries unused extras and
macOS '._' files). Writes <split_dir>_wav/dia{D}_utt{U}.wav next to the video
directory and a JSON report of failures, missing videos and near-silent clips.

    python meld_extract_audio.py --root datasets/MELD/MELD.Raw --jobs 16
"""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SPLITS = {  # csv, video directory
    "train": ("train_sent_emo.csv", "train_splits"),
    "validation": ("dev_sent_emo.csv", "dev_splits_complete"),
    "test": ("test_sent_emo.csv", "output_repeated_splits_test"),
}
SAMPLE_RATE = 16000
SILENCE_RMS = 1e-4


def convert(ffmpeg: str, source: Path, target: Path) -> str | None:
    """Return None on success, else the ffmpeg error tail."""
    if target.exists() and target.stat().st_size > 44:
        return None
    partial = target.with_suffix(".part.wav")
    result = subprocess.run(
        [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
         "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(partial)],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not partial.exists():
        return (result.stderr or "no output").strip()[-300:]
    partial.rename(target)
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()

    report = {}
    for split, (csv_name, video_dir) in SPLITS.items():
        table = pd.read_csv(args.root / csv_name, encoding="utf-8")
        out_dir = args.root / f"{video_dir}_wav"
        out_dir.mkdir(exist_ok=True)
        names = [f"dia{d}_utt{u}" for d, u in zip(table.Dialogue_ID, table.Utterance_ID)]
        missing = [n for n in names if not (args.root / video_dir / f"{n}.mp4").exists()]
        todo = [n for n in names if n not in set(missing)]

        with ThreadPoolExecutor(args.jobs) as pool:
            errors = dict(zip(todo, pool.map(
                lambda n: convert(args.ffmpeg, args.root / video_dir / f"{n}.mp4",
                                  out_dir / f"{n}.wav"), todo)))
        failed = {n: e for n, e in errors.items() if e}

        durations, silent = [], []
        for n in todo:
            if n in failed:
                continue
            audio, rate = sf.read(out_dir / f"{n}.wav", dtype="float32")
            assert rate == SAMPLE_RATE, (n, rate)
            durations.append(len(audio) / rate)
            if len(audio) == 0 or float(np.sqrt(np.mean(audio ** 2))) < SILENCE_RMS:
                silent.append(n)

        report[split] = {
            "labelled": len(names), "missing_video": missing,
            "converted": len(todo) - len(failed), "failed": failed, "near_silent": silent,
            "duration_s": ({"min": float(np.min(durations)), "median": float(np.median(durations)),
                            "max": float(np.max(durations)), "total_h": float(np.sum(durations) / 3600)}
                           if durations else {}),
        }
        print(split, {k: (len(v) if isinstance(v, (list, dict)) else v)
                      for k, v in report[split].items() if k != "duration_s"},
              report[split]["duration_s"], flush=True)

    (args.root / "audio_extraction_report.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
