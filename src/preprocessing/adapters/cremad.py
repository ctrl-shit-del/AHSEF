from pathlib import Path

from src.common.models import EmotionRecord
from src.preprocessing.core.base_adapter import BaseAdapter
from src.preprocessing.emotion_mapping import CREMAD_EMOTIONS


class CREMADAdapter(BaseAdapter):

    DATASET_NAME = "CREMA-D"

    def scan(self) -> list[EmotionRecord]:

        self.clear()

        if not self.dataset_exists():

            raise FileNotFoundError(
                f"Dataset directory not found:\n{self.dataset_dir}"
            )

        audio_dir = self.dataset_dir / "AudioWAV"

        if not audio_dir.exists():

            raise FileNotFoundError(
                f"Missing AudioWAV directory:\n{audio_dir}"
            )

        # Video is the FLV beside each WAV, offered only when the face scan
        # (ahsef_data/tools/cremad_face_scan.py, the extractor's own decoding
        # and detector) found it readable with at least one face.
        import json
        scan_path = self.dataset_dir / "VideoFlash_faces.json"
        face_scan = json.loads(scan_path.read_text()) if scan_path.exists() else {}
        if not face_scan:
            self.logger.warning(f"No face scan at {scan_path}; CREMA-D video unavailable")

        for wav_file in sorted(audio_dir.glob("*.wav")):

            parts = wav_file.stem.split("_")

            if len(parts) != 4:
                continue

            actor_id, sentence, emotion_code, level = parts

            emotion = CREMAD_EMOTIONS.get(
                emotion_code,
                "unknown",
            )
            video_file = self.dataset_dir / "VideoFlash" / f"{wav_file.stem}.flv"
            scan = face_scan.get(wav_file.stem)
            video_ok = (video_file.exists() and scan is not None
                        and scan.get("readable") and scan.get("faces", 0) >= 1)

            sample = EmotionRecord(

                sample_id=self.make_sample_id(
                    wav_file.stem,
                ),

                dataset="CREMA-D",

                split=None,

                modalities=["audio", "video"] if video_ok else ["audio"],

                raw_emotion=emotion_code,

                emotion=CREMAD_EMOTIONS.get(
                    emotion_code,
                    "unknown",
                ),
            
                valence=None,

                arousal=None,

                dominance=None,

                audio_path=self.relative_path(wav_file),

                video_path=self.relative_path(video_file) if video_ok else None,

                image_path=None,

                text=None,

                physiology_path=None,

                speaker=actor_id,

                gender=None,

                duration=None,

                extras={

                    "sentence": sentence,

                    "emotion_code": emotion_code,

                    "level": level,

                },
            )

            self.add(sample)

        return self.samples