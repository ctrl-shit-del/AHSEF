"""Frozen video branch with an expression-trained face encoder.

The default video encoder (:mod:`src.hsen.features.video_face`) is an ImageNet
MobileNetV3 behind a Haar cascade. Neither has ever seen a facial expression,
and on TV footage the cascade misses turned and partly lit faces. Video is the
*candidate* modality in several of the benchmark's acquisition pairs, so a weak
video encoder would bias every "is video worth buying?" result towards no.

This encoder keeps the same contract -- 16 deterministic, uniformly spaced
frames; the largest face per frame, with a 20% margin; ``[T, D]`` per clip --
and swaps both stages:

detection
    OpenCV's YuNet (``cv2.FaceDetectorYN``), shipped with OpenCV itself and run
    from the opencv_zoo ONNX model. No extra dependency and no torch pin.
embedding
    HSEmotion EfficientNet-B0 ``enet_b0_8_va_mtl`` (Savchenko; Apache-2.0),
    trained on AffectNet for eight expressions plus valence/arousal. Run from
    the authors' ONNX export, so nothing is unpickled. The cached feature is
    the 1,280-d globally pooled embedding that feeds the classifier, not the
    ten output logits.

Both model files are pinned by SHA-256 in the spec, so a changed checkpoint
changes the cache fingerprint instead of silently mixing features.

Clip-level availability is decided *before* extraction by :meth:`scan` -- the
same decoding and detection code :meth:`encode` uses -- so a clip with no
readable frame or no face is recorded in the manifest as video-unavailable and
never reaches the extractor. :meth:`encode` still raises on such a clip, as a
consistency check.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

from src.hsen.features.base import EncoderSpec
from src.hsen.features.video_face import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    VideoEncodingError,
    uniform_frame_indices,
)

MODEL_NAME = "hsemotion_enet_b0_8_va_mtl"
FEATURE_DIM = 1280
CROP_SIZE = 224
DEFAULT_MAX_FRAMES = 16
#: OpenCV's own default for FaceDetectorYN; not tuned on any of our data.
DEFAULT_SCORE_THRESHOLD = 0.9
#: The flattened GlobalAveragePool output that feeds the classifier Gemm.
EMBEDDING_TENSOR = "onnx::Gemm_952"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class HSEmotionVideoEncoder:
    """Frozen HSEmotion embedding over YuNet face crops, cached as ``[T, 1280]``."""

    def __init__(
        self,
        model_path: str | Path,
        detector_path: str | Path,
        max_frames: int = DEFAULT_MAX_FRAMES,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        num_threads: int = 8,
    ):
        self.model_path, self.detector_path = Path(model_path), Path(detector_path)
        for path in (self.model_path, self.detector_path):
            if not path.exists():
                raise FileNotFoundError(f"Model file not found: {path}")
        self.max_frames = int(max_frames)
        self.score_threshold = float(score_threshold)
        self.num_threads = int(num_threads)
        self._session = None
        self._detector = None
        self.frames_without_face = 0
        self.spec = EncoderSpec(
            modality="video",
            model=MODEL_NAME,
            feature_dim=FEATURE_DIM,
            max_frames=self.max_frames,
            layer=-1,
            options={
                "embedding": "global-average-pooled, pre-classifier",
                "model_sha256": sha256_of(self.model_path),
                "detector": "yunet_2023mar",
                "detector_sha256": sha256_of(self.detector_path),
                "score_threshold": self.score_threshold,
                "face_choice": "largest box",
                "crop_margin": 0.2,
                "crop_size": CROP_SIZE,
                "normalisation": "imagenet",
                "frame_selection": "uniform, deterministic",
            },
        )

    # ------------------------------------------------------------------ load

    def _load(self) -> None:
        if self._session is not None:
            return
        import onnx
        import onnxruntime as ort

        graph = onnx.load(str(self.model_path))
        if EMBEDDING_TENSOR not in {output for node in graph.graph.node for output in node.output}:
            raise VideoEncodingError(f"{EMBEDDING_TENSOR} not found in {self.model_path.name}")
        graph.graph.output.append(onnx.helper.make_tensor_value_info(
            EMBEDDING_TENSOR, onnx.TensorProto.FLOAT, ["batch_size", FEATURE_DIM]))
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.num_threads
        self._session = ort.InferenceSession(
            graph.SerializeToString(), options, providers=["CPUExecutionProvider"])

    def _get_detector(self, width: int, height: int):
        import cv2

        if self._detector is None:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.detector_path), "", (width, height), self.score_threshold)
        self._detector.setInputSize((width, height))
        return self._detector

    # ---------------------------------------------------------------- frames

    def _sampled_crops(self, path: Path) -> tuple[list[np.ndarray], dict]:
        """Decode the sampled frames and crop the largest face in each."""
        import cv2

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            return [], {"readable": False, "frames_total": 0, "frames_sampled": 0, "faces": 0}
        try:
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            wanted = set(uniform_frame_indices(total, self.max_frames))
            crops, sampled, position = [], 0, 0
            while wanted and position <= max(wanted):
                ok, frame = capture.read()
                if not ok:
                    break
                if position in wanted:
                    sampled += 1
                    crop = self._crop(frame)
                    if crop is None:
                        self.frames_without_face += 1
                    else:
                        crops.append(crop)
                position += 1
        finally:
            capture.release()
        return crops, {"readable": sampled > 0, "frames_total": total,
                       "frames_sampled": sampled, "faces": len(crops)}

    def _crop(self, frame: np.ndarray) -> np.ndarray | None:
        import cv2

        height, width = frame.shape[:2]
        _, faces = self._get_detector(width, height).detect(frame)
        if faces is None or len(faces) == 0:
            return None
        left, top, box_width, box_height = faces[np.argmax(faces[:, 2] * faces[:, 3]), :4]
        margin_x, margin_y = 0.2 * box_width, 0.2 * box_height
        x0, y0 = int(max(0, left - margin_x)), int(max(0, top - margin_y))
        x1 = int(min(width, left + box_width + margin_x))
        y1 = int(min(height, top + box_height + margin_y))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        return cv2.resize(frame[y0:y1, x0:x1], (CROP_SIZE, CROP_SIZE),
                          interpolation=cv2.INTER_AREA)

    def scan(self, path: str | Path) -> dict:
        """Readability and face count for one clip, without embedding anything."""
        _, report = self._sampled_crops(Path(path))
        return report

    # ---------------------------------------------------------------- encode

    def embed_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """BGR uint8 ``[N, 224, 224, 3]`` crops to ``[N, 1280]`` embeddings."""
        self._load()
        stack = np.stack(crops).astype(np.float32)[..., ::-1] / 255.0   # BGR -> RGB
        stack = (stack - IMAGENET_MEAN) / IMAGENET_STD
        batch = np.ascontiguousarray(stack.transpose(0, 3, 1, 2), dtype=np.float32)
        embedding = self._session.run([EMBEDDING_TENSOR], {"input": batch})[0]
        return np.ascontiguousarray(embedding, dtype=np.float32)

    def encode(self, payloads: Sequence[Path | str]) -> list[np.ndarray]:
        out = []
        for payload in payloads:
            path = Path(payload)
            if not path.exists():
                raise VideoEncodingError(f"Video file not found: {path}")
            crops, report = self._sampled_crops(path)
            if not crops:
                raise VideoEncodingError(
                    f"{path.name}: no usable face ({report}). The manifest should "
                    f"have marked this clip video-unavailable from the face scan."
                )
            out.append(self.embed_crops(crops))
        return out

    def describe(self) -> dict:
        return self.spec.describe() | {
            "class": "HSEmotionVideoEncoder",
            "frames_without_face": int(self.frames_without_face),
            "frozen": True,
            "trained_by_this_project": False,
            "pretraining": "AffectNet expressions + valence/arousal (HSEmotion, Savchenko)",
        }
