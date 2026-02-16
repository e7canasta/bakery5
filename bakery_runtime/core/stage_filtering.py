"""
Internal stage-filter strategy registry for NModelInference.

Keeps role-specific filtering behavior out of the orchestration loop.
"""

from __future__ import annotations

from typing import Mapping, Protocol, TYPE_CHECKING

import numpy as np

from bakery_runtime.filtering import (
    filter_detections,
    filter_keypoints,
    filter_pose_detections,
)
from bakery_runtime.processing.postprocessors import SegmentationDecoded, PoseDecoded

if TYPE_CHECKING:
    from bakery_runtime.filtering.policy import FilterPolicy

DecodedOutput = SegmentationDecoded | PoseDecoded


class StageFilterStrategy(Protocol):
    """Strategy contract for role-based decoded-output filtering."""

    def apply(self, output: DecodedOutput, policy: "FilterPolicy") -> DecodedOutput:
        ...


class SegmentationStageFilter:
    """Filtering strategy for segmentation outputs."""

    def apply(self, output: DecodedOutput, policy: "FilterPolicy") -> DecodedOutput:
        if not isinstance(output, SegmentationDecoded):
            raise TypeError("Segmentation stage must return SegmentationDecoded")
        boxes, scores, class_ids, masks = filter_detections(
            output.boxes,
            output.scores,
            output.class_ids,
            output.masks,
            policy,
        )
        return SegmentationDecoded(
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            masks=masks,
        )


class PoseStageFilter:
    """Filtering strategy for pose outputs."""

    def apply(self, output: DecodedOutput, policy: "FilterPolicy") -> DecodedOutput:
        if not isinstance(output, PoseDecoded):
            raise TypeError("Pose stage must return PoseDecoded")
        keypoints, boxes, scores = filter_pose_detections(
            output.keypoints,
            output.boxes,
            output.scores,
            policy,
        )
        if len(keypoints) > 0 and policy.has_keypoint_filter:
            keypoints, boxes, scores = filter_keypoints(
                keypoints,
                boxes,
                scores,
                policy,
            )
        return PoseDecoded(
            boxes=boxes,
            scores=scores,
            class_ids=np.zeros(len(boxes), dtype=np.int64),
            keypoints=keypoints,
        )


class StageFilterRegistry:
    """Resolver from stage role to filtering strategy."""

    __slots__ = ("_by_role",)

    def __init__(
        self,
        by_role: Mapping[str, StageFilterStrategy] | None = None,
    ) -> None:
        self._by_role = dict(by_role or {})

    def resolve(self, role: str) -> StageFilterStrategy | None:
        return self._by_role.get(role)


def default_stage_filter_registry() -> StageFilterRegistry:
    return StageFilterRegistry(
        by_role={
            "segmentation": SegmentationStageFilter(),
            "pose": PoseStageFilter(),
        }
    )
