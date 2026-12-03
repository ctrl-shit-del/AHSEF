"""CREMA-D label adapter: six acted emotions, by the actor's intended label.

The standardized metadata already carries CREMA-D's file-name codes mapped to
the project's names (ANG -> angry, DIS -> disgust, FEA -> fear, HAP -> happy,
NEU -> neutral, SAD -> sad; see ``src.preprocessing.emotion_mapping``). The
mapping below is an identity over those names and fixes the class order.

CREMA-D has no dimensional annotation, so valence and arousal stay absent.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.labels import LabelSpace, get_label_space
from src.hsen.labels.base import MISSING_CLASS_ID, LabelSet

PROTOCOL_MAPPINGS: dict[str, dict[str, str]] = {
    "emotion6": {name: name for name in ("neutral", "happy", "sad", "angry", "fear", "disgust")},
}
PROTOCOL_SPACES: dict[str, str] = {"emotion6": "cremad_emotion6"}
EMOTION_COLUMNS: tuple[str, ...] = ("emotion", "source_emotion")


@dataclass
class CREMADLabelAdapter:
    """Build CREMA-D targets under the six-way intended-emotion protocol."""

    protocol: str = "emotion6"
    emotion_column: str | None = None

    def __post_init__(self) -> None:
        if self.protocol not in PROTOCOL_MAPPINGS:
            raise ValueError(f"Unknown CREMA-D protocol {self.protocol!r}")
        self.name = f"cremad_{self.protocol}"

    @property
    def mapping(self) -> dict[str, str]:
        return PROTOCOL_MAPPINGS[self.protocol]

    def resolve_emotion_column(self, frame: pd.DataFrame) -> str:
        for column in ([self.emotion_column] if self.emotion_column else EMOTION_COLUMNS):
            if column in frame.columns:
                return column
        raise ValueError("No CREMA-D emotion column found")

    def label_space(self) -> LabelSpace:
        return get_label_space(PROTOCOL_SPACES[self.protocol])

    def selects(self, frame: pd.DataFrame) -> pd.Series:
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
            label_space=space, class_id=class_id,
            provenance={"adapter": "CREMADLabelAdapter", "protocol": self.protocol,
                        "emotion_column": column, "class_mapping": dict(self.mapping),
                        "label_source": "intended (file-name code)",
                        "dimensional_targets": "none"},
        )
