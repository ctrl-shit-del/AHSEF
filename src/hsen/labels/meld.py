"""MELD label adapter: the seven-way utterance emotion protocol.

MELD annotates every utterance with one of seven emotions and a three-way
sentiment. The emotion protocol is what MELD results are reported against
(weighted F1), so it is the one built here. The standardized metadata already
carries MELD's emotions under the project's names (joy -> happy, anger ->
angry, sadness -> sad; see ``src.preprocessing.emotion_mapping``), so the
mapping below is an identity over those names and exists to fix the class
order, which is a scientific contract.

MELD has no dimensional annotation, so valence and arousal stay absent (NaN)
rather than being derived from the sentiment label: deriving them would invent
a regression target the corpus does not have.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.labels import LabelSpace, get_label_space
from src.hsen.labels.base import MISSING_CLASS_ID, LabelSet

PROTOCOL_MAPPINGS: dict[str, dict[str, str]] = {
    "emotion7": {
        "neutral": "neutral",
        "happy": "happy",
        "surprise": "surprise",
        "angry": "angry",
        "sad": "sad",
        "disgust": "disgust",
        "fear": "fear",
    },
}

PROTOCOL_SPACES: dict[str, str] = {"emotion7": "meld_emotion7"}

#: ``emotion`` in the standardized metadata, ``source_emotion`` in a manifest.
EMOTION_COLUMNS: tuple[str, ...] = ("emotion", "source_emotion")


@dataclass
class MELDLabelAdapter:
    """Build MELD targets under the seven-way emotion protocol."""

    protocol: str = "emotion7"
    emotion_column: str | None = None

    def __post_init__(self) -> None:
        if self.protocol not in PROTOCOL_MAPPINGS:
            raise ValueError(
                f"Unknown MELD protocol {self.protocol!r}; "
                f"expected one of {sorted(PROTOCOL_MAPPINGS)}"
            )
        self.name = f"meld_{self.protocol}"

    @property
    def mapping(self) -> dict[str, str]:
        return PROTOCOL_MAPPINGS[self.protocol]

    def resolve_emotion_column(self, frame: pd.DataFrame) -> str:
        candidates = [self.emotion_column] if self.emotion_column else EMOTION_COLUMNS
        for column in candidates:
            if column in frame.columns:
                return column
        raise ValueError(f"No MELD emotion column found; looked for {candidates}")

    def label_space(self) -> LabelSpace:
        return get_label_space(PROTOCOL_SPACES[self.protocol])

    def selects(self, frame: pd.DataFrame) -> pd.Series:
        """Rows carrying one of the seven protocol emotions."""
        emotions = frame[self.resolve_emotion_column(frame)].astype("string")
        return emotions.isin(list(self.mapping)).fillna(False)

    def build(self, frame: pd.DataFrame) -> LabelSet:
        space = self.label_space()
        column = self.resolve_emotion_column(frame)
        emotions = frame[column].astype("string")

        class_id = np.full(len(frame), MISSING_CLASS_ID, dtype=np.int64)
        for source, target in self.mapping.items():
            class_id[(emotions == source).to_numpy(dtype=bool)] = space.id_of(target)

        return LabelSet(
            sample_ids=frame["sample_id"].astype(str).to_numpy(),
            label_space=space,
            class_id=class_id,
            provenance={
                "adapter": "MELDLabelAdapter",
                "protocol": self.protocol,
                "emotion_column": column,
                "class_mapping": dict(self.mapping),
                "dimensional_targets": "none -- MELD has no valence/arousal annotation",
            },
        )
