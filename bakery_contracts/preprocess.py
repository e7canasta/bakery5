"""Typed preprocessing metadata shared across runtime and contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class PreprocessMetadata:
    """Encodes ORIGINAL_SPACE -> MODEL_INPUT_SPACE letterbox transform."""

    ratio: float
    pad_w: float
    pad_h: float
    orig_h: int
    orig_w: int
    input_shape: Tuple[int, int]

    def __getitem__(self, key: str):
        return getattr(self, key)

    def to_dict(self) -> Dict[str, object]:
        return {
            "ratio": self.ratio,
            "pad_w": self.pad_w,
            "pad_h": self.pad_h,
            "orig_h": self.orig_h,
            "orig_w": self.orig_w,
            "input_shape": self.input_shape,
        }

    @classmethod
    def from_dict(cls, meta: dict) -> "PreprocessMetadata":
        return cls(
            ratio=meta["ratio"],
            pad_w=meta["pad_w"],
            pad_h=meta["pad_h"],
            orig_h=meta["orig_h"],
            orig_w=meta["orig_w"],
            input_shape=tuple(meta["input_shape"]),
        )


__all__ = ["PreprocessMetadata"]
