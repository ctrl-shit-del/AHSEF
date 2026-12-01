"""
MELD Dataset Adapter

Phase 1

- Parses MELD utterance-level emotion annotations
- Links utterance-level MP4 video
- Preserves transcript text
- Preserves speaker information
- Preserves sentiment
- Preserves dialogue/episode/season metadata
- Computes utterance duration from StartTime/EndTime

Dataset structure:

datasets/MELD/
├── train_sent_emo.csv
├── dev_sent_emo.csv
├── test_sent_emo.csv
├── train_splits/
│   ├── dia0_utt0.mp4
│   ├── dia0_utt1.mp4
│   └── ...
├── dev_splits_complete/
│   ├── dia0_utt0.mp4
│   └── ...
└── output_repeated_splits_test/
    ├── dia0_utt0.mp4
    └── ...
"""

import csv
from pathlib import Path
from typing import List, Optional

from src.common.models import EmotionRecord
from src.preprocessing.core.base_adapter import BaseAdapter
from src.preprocessing.emotion_mapping import MELD_EMOTIONS


def repair_meld_text(text: str) -> str:
    """Restore Windows-1252 punctuation that MELD's CSVs store as C1 controls.

    The release is valid UTF-8, but about a quarter of its transcripts carry
    U+0080-U+009F where cp1252 punctuation belongs ("company\\x92s" for
    "company's"; \\x97 an em dash, \\x85 an ellipsis). A tokenizer drops or
    mangles those controls. Each is decoded as the cp1252 byte it was; the five
    code points cp1252 leaves undefined are kept unchanged.
    """
    repaired = []
    for character in text:
        if "\x80" <= character <= "\x9f":
            try:
                character = bytes([ord(character)]).decode("cp1252")
            except UnicodeDecodeError:
                pass
        repaired.append(character)
    return "".join(repaired)


class MELDAdapter(BaseAdapter):

    DATASET_NAME = "MELD"

    SPLIT_FILES = {
        "train": "train_sent_emo.csv",
        "validation": "dev_sent_emo.csv",
        "test": "test_sent_emo.csv",
    }

    VIDEO_DIRECTORIES = {
        "train": "train_splits",
        "validation": "dev_splits_complete",
        "test": "output_repeated_splits_test",
    }

    def _parse_time(self, value: str) -> Optional[float]:
        """
        Convert MELD timestamp to seconds.

        MELD uses timestamps such as:

            00:20:57,256

        Returns:
            Seconds as float.
        """

        if not value:
            return None

        value = value.strip()

        try:
            hours, minutes, seconds = value.split(":")

            seconds = seconds.replace(",", ".")

            return (
                int(hours) * 3600
                + int(minutes) * 60
                + float(seconds)
            )

        except (ValueError, TypeError):

            return None

    def _find_video(
        self,
        split: str,
        dialogue_id: str,
        utterance_id: str,
    ) -> Optional[Path]:
        """
        Locate the MELD MP4 corresponding to one utterance.

        Expected filename:

            dia{Dialogue_ID}_utt{Utterance_ID}.mp4
        """

        video_directory_name = self.VIDEO_DIRECTORIES[split]

        video_directory = (
            self.dataset_dir
            / video_directory_name
        )

        filename = (
            f"dia{dialogue_id}_utt{utterance_id}.mp4"
        )

        video_file = video_directory / filename

        if not video_file.exists():
            return None

        # Usable video means readable with at least one detected face, decided
        # by ahsef_data/tools/meld_face_scan.py with the extractor's own
        # decoding and detector. Without the scan, availability is unknown, so
        # the clip is not offered as video rather than offered and then failed.
        scan = self._face_scan(split)
        entry = scan.get(f"dia{dialogue_id}_utt{utterance_id}") if scan else None
        if entry is None or not entry.get("readable") or entry.get("faces", 0) < 1:
            return None
        return video_file

    def _face_scan(self, split: str) -> dict:
        cache = self.__dict__.setdefault("_face_scans", {})
        if split not in cache:
            import json

            path = self.dataset_dir / f"{self.VIDEO_DIRECTORIES[split]}_faces.json"
            cache[split] = json.loads(path.read_text()) if path.exists() else {}
            if not cache[split]:
                self.logger.warning(f"No face scan at {path}; MELD {split} video unavailable")
        return cache[split]

    def _find_audio(
        self,
        split: str,
        dialogue_id: str,
        utterance_id: str,
    ) -> Optional[Path]:
        """The 16 kHz mono WAV extracted from the utterance's MP4, if present.

        MELD ships no separate audio; the WAVs are written next to each video
        directory as ``<video_dir>_wav/`` by ahsef_data/tools/meld_extract_audio.py.
        A clip whose MP4 is missing or unreadable has no WAV and so no audio.
        """
        audio_file = (
            self.dataset_dir
            / f"{self.VIDEO_DIRECTORIES[split]}_wav"
            / f"dia{dialogue_id}_utt{utterance_id}.wav"
        )
        if audio_file.exists() and audio_file.stat().st_size > 44:
            return audio_file
        return None

    def scan(self) -> List[EmotionRecord]:

        self.clear()
        self.text_repairs = 0

        if not self.dataset_exists():

            raise FileNotFoundError(
                f"MELD dataset directory not found:\n"
                f"{self.dataset_dir}"
            )

        for split, csv_filename in self.SPLIT_FILES.items():

            annotation_file = (
                self.dataset_dir
                / csv_filename
            )

            if not annotation_file.exists():

                self.logger.warning(
                    f"Annotation file missing: "
                    f"{annotation_file}"
                )

                continue

            self.logger.info(
                f"Processing {split}: "
                f"{annotation_file.name}"
            )

            with open(
                annotation_file,
                "r",
                encoding="utf-8",
                # Strict: the release is valid UTF-8, and errors="ignore" would
                # silently delete characters from transcripts if it ever wasn't.
                errors="strict",
                newline="",
            ) as f:

                reader = csv.DictReader(f)

                for row in reader:

                    # -----------------------------------------
                    # Basic fields
                    # -----------------------------------------

                    dialogue_id = (
                        row.get("Dialogue_ID", "")
                        .strip()
                    )

                    utterance_id = (
                        row.get("Utterance_ID", "")
                        .strip()
                    )

                    raw_utterance = (
                        row.get("Utterance", "")
                        .strip()
                    )
                    utterance = repair_meld_text(raw_utterance)
                    if utterance != raw_utterance:
                        self.text_repairs += 1

                    speaker = (
                        row.get("Speaker", "")
                        .strip()
                    )

                    raw_emotion = (
                        row.get("Emotion", "")
                        .strip()
                        .lower()
                    )

                    sentiment = (
                        row.get("Sentiment", "")
                        .strip()
                        .lower()
                    )

                    # -----------------------------------------
                    # Emotion mapping
                    # -----------------------------------------

                    emotion = MELD_EMOTIONS.get(
                        raw_emotion,
                        raw_emotion,
                    )

                    # -----------------------------------------
                    # Timing
                    # -----------------------------------------

                    start_time = self._parse_time(
                        row.get("StartTime", "")
                    )

                    end_time = self._parse_time(
                        row.get("EndTime", "")
                    )

                    duration = None

                    if (
                        start_time is not None
                        and end_time is not None
                    ):

                        duration = end_time - start_time

                        if duration < 0:
                            duration = None

                    # -----------------------------------------
                    # Video
                    # -----------------------------------------

                    video_file = self._find_video(
                        split=split,
                        dialogue_id=dialogue_id,
                        utterance_id=utterance_id,
                    )

                    video_path = None

                    if video_file is not None:

                        video_path = self.relative_path(
                            video_file
                        )

                    # -----------------------------------------
                    # Sample ID
                    # -----------------------------------------

                    sample_id = f"{split}_dia{dialogue_id}_utt{utterance_id}"

                    # -----------------------------------------
                    # Modalities
                    # -----------------------------------------

                    audio_file = self._find_audio(
                        split=split,
                        dialogue_id=dialogue_id,
                        utterance_id=utterance_id,
                    )
                    audio_path = (
                        self.relative_path(audio_file)
                        if audio_file is not None else None
                    )

                    modalities = []

                    if audio_path is not None:
                        modalities.append("audio")

                    if video_path is not None:
                        modalities.append("video")

                    if utterance:
                        modalities.append("text")

                    # -----------------------------------------
                    # Create record
                    # -----------------------------------------

                    record = self.create_record(

                        sample_id=sample_id,

                        split=split,

                        modalities=modalities,

                        raw_emotion=raw_emotion,

                        emotion=emotion,

                        valence=None,

                        arousal=None,

                        dominance=None,

                        audio_path=audio_path,

                        video_path=video_path,

                        text=utterance,

                        speaker=speaker,

                        duration=duration,

                        segment_start=start_time,

                        segment_end=end_time,

                        extras={

                            "dialogue_id": dialogue_id,

                            "utterance_id": utterance_id,

                            "sentiment": sentiment,

                            "season": row.get(
                                "Season",
                                "",
                            ).strip(),

                            "episode": row.get(
                                "Episode",
                                "",
                            ).strip(),

                            "sr_no": row.get(
                                "Sr No.",
                                "",
                            ).strip(),

                        },
                    )

                    self.add(record)

        return self.samples