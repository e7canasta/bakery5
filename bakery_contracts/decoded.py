"""Tier 1 -> Tier 2 boundary DTOs (MODEL_INPUT_SPACE)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SegmentationDecoded:
    """Segmentation tensors in MODEL_INPUT_SPACE."""

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    masks: np.ndarray


@dataclass(frozen=True)
class PoseDecoded:
    """Pose tensors in MODEL_INPUT_SPACE."""

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    keypoints: np.ndarray


__all__ = ["SegmentationDecoded", "PoseDecoded"]
