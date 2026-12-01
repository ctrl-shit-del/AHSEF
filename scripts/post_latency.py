"""Post-registration: real per-clip encoder latency, to express budgets as cost."""
import json, os, statistics as st, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.paths import DATASETS_DIR  # noqa: E402
from src.hsen.features.text_roberta import RoBERTaTextEncoder  # noqa: E402
from src.hsen.features.audio_emotion2vec import Emotion2VecEncoder  # noqa: E402
from src.hsen.features.video_hsemotion import HSEmotionVideoEncoder  # noqa: E402

M = Path(os.environ.get("AHSEF_MODELS_DIR", "models"))   # holds the two ONNX files
rows = pd.read_parquet("metadata/hsen/meld_emotion7/validation.parquet")
rows = rows[rows.has_audio.astype(bool) & rows.has_video.astype(bool)].sample(100, random_state=0)

def timeit(fn, items, warm=5):
    for x in items[:warm]:
        fn(x)
    out = []
    for x in items:
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t = time.perf_counter(); fn(x)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1000)
    return {"median_ms": st.median(out), "p90_ms": float(np.percentile(out, 90)), "n": len(out)}

result = {}
for device in ("cuda", "cpu"):
    text = RoBERTaTextEncoder(model_name="roberta-base", max_tokens=64, device=device, batch_size=1)
    result[f"text_{device}"] = timeit(lambda s: text.encode([s]), rows.text.astype(str).tolist())
    audio = Emotion2VecEncoder(repo="emotion2vec/emotion2vec_base", model_dir=None, max_seconds=10.0,
                               device=device, num_threads=8)
    result[f"audio_{device}"] = timeit(lambda p: audio.encode([p]), [DATASETS_DIR / p for p in rows.audio_path])
video = HSEmotionVideoEncoder(M / "enet_b0_8_va_mtl.onnx", M / "face_detection_yunet_2023mar.onnx", num_threads=8)
result["video_cpu"] = timeit(lambda p: video.encode([p]), [DATASETS_DIR / p for p in rows.video_path])
result["clip_seconds_median"] = float(rows.duration.median()) if rows.duration.notna().any() else None
Path("results/hsen/post_latency.json").write_text(json.dumps(result, indent=1))
for k, v in result.items(): print(k, v)
