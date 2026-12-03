"""Face-scan every CREMA-D clip with the extractor's own decoding + YuNet.
Writes datasets/CREMA-D/VideoFlash_faces.json (same schema as the MELD scan)."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, sys.argv[1]); _enc = None
def init(model, det):
    global _enc
    import cv2; cv2.setNumThreads(1)
    from src.hsen.features.video_hsemotion import HSEmotionVideoEncoder
    _enc = HSEmotionVideoEncoder(model, det)
def scan(p): return _enc.scan(p)
if __name__ == "__main__":
    repo, model, det, root = sys.argv[1:5]
    files = sorted(Path(root, "VideoFlash").glob("*.flv"))
    with ProcessPoolExecutor(24, initializer=init, initargs=(model, det)) as pool:
        res = dict(zip([f.stem for f in files], pool.map(scan, map(str, files), chunksize=16)))
    Path(root, "VideoFlash_faces.json").write_text(json.dumps(res, indent=1))
    print("clips", len(res), "usable", sum(r["readable"] and r["faces"] > 0 for r in res.values()),
          "unreadable", sum(not r["readable"] for r in res.values()),
          "no_face", sum(r["readable"] and r["faces"] == 0 for r in res.values()))
