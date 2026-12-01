"""Post-registration (review): cost and quality of automatic speech recognition (ASR).

A text anchor in deployment comes from ASR, which needs the audio already
captured. This times Whisper on the SAME 100 MELD validation clips as
post_latency.py (one clip at a time, after five warm-up clips, path to
transcript), on GPU and on CPU with 8 threads, and reports the word error rate
(WER) against MELD's gold transcripts. Writes results/hsen/post_asr_latency.json.
"""
import json
import re
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.paths import DATASETS_DIR  # noqa: E402
from src.hsen.features.audio_emotion2vec import load_waveform  # noqa: E402

MODELS = ("openai/whisper-tiny", "openai/whisper-small")
rows = pd.read_parquet("metadata/hsen/meld_emotion7/validation.parquet")
rows = rows[rows.has_audio.astype(bool) & rows.has_video.astype(bool)].sample(100, random_state=0)
paths = [DATASETS_DIR / p for p in rows.audio_path]
refs = rows.text.astype(str).tolist()


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("’", "'")).split()


def wer(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    d = np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return int(d[-1]), len(ref)


def timeit(fn, items, warm=5):
    for x in items[:warm]:
        fn(x)
    out, results = [], []
    for x in items:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter(); results.append(fn(x))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1000)
    return {"median_ms": st.median(out), "p90_ms": float(np.percentile(out, 90)), "n": len(out)}, results


result = {"clips": len(paths), "sample": "MELD validation, has_audio & has_video, sample(100, random_state=0)",
          "cpu_threads": 8, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402
for name in MODELS:
    processor = WhisperProcessor.from_pretrained(name)
    for device in ("cuda", "cpu"):
        if device == "cpu":
            torch.set_num_threads(8)
        model = WhisperForConditionalGeneration.from_pretrained(name).to(device).eval()

        def transcribe(path):
            audio = load_waveform(path)
            feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            with torch.no_grad():
                ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=128)
            return processor.batch_decode(ids, skip_special_tokens=True)[0]

        timing, hyps = timeit(transcribe, paths)
        errs = [wer(words(r), words(h)) for r, h in zip(refs, hyps)]
        result[f"{name.split('/')[1]}_{device}"] = {**timing, "wer": sum(e for e, _ in errs) / sum(n for _, n in errs)}
        print(name, device, result[f"{name.split('/')[1]}_{device}"], flush=True)
        del model
Path("results/hsen/post_asr_latency.json").write_text(json.dumps(result, indent=1))
print("written")
