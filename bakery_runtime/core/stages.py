"""
Base contracts for stage-oriented orchestration.

These contracts are a compatibility-safe foundation for a future
NModelInference orchestrator. DualModelInference remains the active runtime path.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

import numpy as np

from bakery_runtime.core.dependencies import StageDependency
from bakery_runtime.core.protocols import InferenceInstance
from bakery_runtime.core.scheduled_model import ScheduledInferResult
from bakery_runtime.core.scheduling import InferenceContext
from bakery_runtime.processing.image import PreprocessMetadata


@runtime_checkable
class StageDecoded(Protocol):
    """Marker protocol for decoded stage outputs."""


class StageRole(StrEnum):
    SEGMENTATION = "segmentation"
    POSE = "pose"
    DETECTION = "detection"
    CLASSIFICATION = "classification"
    TRACKING = "tracking"
    GENERIC = "generic"


@dataclass(frozen=True)
class ScheduledStage:
    """
    Named orchestration stage bound to one ScheduledModel.

    `name` is the unique node identifier in the DAG.
    `role` captures semantic stage behavior for filtering/projection.
    """

    name: str
    role: StageRole | str
    model: InferenceInstance
    dependencies: tuple[StageDependency, ...] = ()

    def __post_init__(self) -> None:
        normalized_role = self._normalize_role(self.role)
        if normalized_role is not self.role:
            object.__setattr__(self, "role", normalized_role)
        if not isinstance(self.dependencies, tuple):
            object.__setattr__(self, "dependencies", tuple(self.dependencies))

    @staticmethod
    def _normalize_role(role: StageRole | str) -> StageRole:
        if isinstance(role, StageRole):
            return role
        try:
            return StageRole(role)
        except ValueError:
            return StageRole.GENERIC

    @property
    def inference_instance(self) -> InferenceInstance:
        return self.model

    def infer(
        self,
        tensor_or_context: InferenceContext | np.ndarray,
        metadata: PreprocessMetadata | dict[str, object] | None = None,
        frame_id: int | None = None,
    ) -> ScheduledInferResult:
        if isinstance(tensor_or_context, InferenceContext):
            return self.model.infer(tensor_or_context)
        if frame_id is None:
            raise TypeError("frame_id is required when using legacy infer signature")
        return self.model.infer(tensor_or_context, metadata, frame_id)
