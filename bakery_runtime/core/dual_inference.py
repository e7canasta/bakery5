"""
DualModelInference — Symmetric dual-model inference orchestrator.

Combines two ScheduledModel instances (seg + pose) with:
- Shared preprocessing (avoids double letterbox when shapes match)
- Transparent scheduling via ScheduledModel proxy (both models)
- Optional FilterPolicy for post-NMS filtering
- Clean DTO output (no domain entity knowledge)

Both models are ScheduledModel. Pose uses FixedInterval(1) by default
(every-frame behavior), but can be scheduled less frequently for heavy models.

The runtime layer takes np.ndarray + frame_id.
It does NOT know about Frame, Segmentation, or PoseEstimation (luna concepts).
"""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import numpy as np

from bakery_runtime.core.types import (
    SegmentationOutput,
    PoseOutput,
    DualInferenceOutput,
    InferenceEnvelope,
)
from bakery_runtime.core.metrics import RuntimeMetrics
from bakery_runtime.core.health import RuntimeHealth
from bakery_runtime.core.scheduling import FixedInterval
from bakery_runtime.core.scheduled_model import ScheduledModel
from bakery_runtime.core.nmodel_inference import NModelInference
from bakery_runtime.core.stages import ScheduledStage
from bakery_runtime.core.manifest import (
    DependencyDescriptor,
    PipelineManifest,
    StageDescriptor,
    ScheduleDescriptor,
    ModelManifest,
    FilterPolicyDescriptor,
)
from bakery_runtime.processing.postprocessors import SegmentationDecoded, PoseDecoded

if TYPE_CHECKING:
    from bakery_runtime.model_instance import ModelInstance
    from bakery_runtime.filtering.policy import FilterPolicy

_SEG_STAGE = "seg"
_POSE_STAGE = "pose"


class DualModelInference:
    """
    Orchestrates dual-model (segmentation + pose) inference.

    Both models are ScheduledModel — the orchestrator treats them identically.
    Pose defaults to FixedInterval(1) (every frame) but can be scheduled
    at any interval for resource-constrained or heavy-model scenarios.

    Responsibilities:
    - Preprocessing (shared — avoids double letterbox)
    - Scheduling (both via ScheduledModel proxy — transparent)
    - Filtering (optional FilterPolicy)
    - DTO construction (SegmentationOutput + PoseOutput)

    NOT responsible for:
    - Video I/O, annotation, visualization
    - Domain entity construction (Segmentation, PoseEstimation)
    - Focus lens / coordinate mapping (crop → full-frame)
    - Rendering / display (use .manifest for introspection)

    Introspection:
    - .manifest → PipelineManifest (serializable topology descriptor)
    - console.print(runtime.manifest) for Rich rendering
    - runtime.manifest.to_dict() for JSON/YAML export
    """

    __slots__ = ("_nmodel",)

    def __init__(
        self,
        seg: ScheduledModel,
        pose: ScheduledModel,
        filter_policy: Optional[FilterPolicy] = None,
    ) -> None:
        self._nmodel = NModelInference(
            stages=[
                ScheduledStage(name=_SEG_STAGE, role="segmentation", model=seg),
                ScheduledStage(name=_POSE_STAGE, role="pose", model=pose),
            ],
            filter_policy=filter_policy,
        )

    # ── Manifest (Pipeline Introspection) ─────────────────────────────

    @property
    def manifest(self) -> PipelineManifest:
        """
        Serializable topology descriptor for this pipeline.

        Returns a PipelineManifest — an immutable value object that
        describes the full orchestration graph: stages, models, schedules,
        and filter policies.

        The manifest is data, not behavior. It can be:
        - Rendered: console.print(runtime.manifest)
        - Serialized: json.dumps(runtime.manifest.to_dict())
        - Compared: manifest_a.to_dict() == manifest_b.to_dict()
        - Persisted: save to YAML for declarative pipeline definitions
        """
        stage_descriptors = []
        for stage in self._nmodel.stages:
            stage_descriptors.append(
                StageDescriptor(
                    name=stage.name,
                    role=str(stage.role),
                    schedule=ScheduleDescriptor.from_policy(stage.inference_instance.schedule),  # type: ignore[attr-defined]
                    model=ModelManifest.from_model_instance(stage.inference_instance.instance),  # type: ignore[attr-defined]
                    dependencies=[
                        DependencyDescriptor(
                            upstream_stage=dep.upstream_stage,
                            policy=dep.policy.value,
                        )
                        for dep in stage.dependencies
                    ],
                )
            )

        return PipelineManifest(
            pipeline_type="DualModelInference",
            stages=stage_descriptors,
            filter_policy=FilterPolicyDescriptor.from_policy(
                self._nmodel.filter_policy
            ),
        )

    def process(
        self,
        image: np.ndarray,
        frame_id: int,
    ) -> DualInferenceOutput:
        """
        Process image through both models.

        Flow:
        1. Shared preprocessing (PreprocessCache — avoids double letterbox)
        2. Seg inference (ScheduledModel proxy handles scheduling transparently)
        3. Pose inference (ScheduledModel proxy — same API as seg)
        4. FilterPolicy (if configured)
        5. Build DTOs

        Args:
            image: BGR image (np.ndarray, OpenCV format)
            frame_id: Frame number (used for scheduling)

        Returns:
            DualInferenceOutput with:
            - segmentation: MODEL_INPUT_SPACE arrays
            - pose: MODEL_INPUT_SPACE arrays

        Coordinate-space chain:
            1. MODEL_INPUT_SPACE (output DTO arrays)
            2. ORIGINAL_SPACE via InferenceMetadata.unscale_*(...)
            3. FULL_FRAME_SPACE via bakery-lens mapping (outside bakery-runtime)
        """
        n_out = self._nmodel.process(image, frame_id)
        seg_stage = n_out.by_stage[_SEG_STAGE]
        pose_stage = n_out.by_stage[_POSE_STAGE]

        seg_boxes, seg_scores, seg_class_ids, seg_masks = self._unpack_seg(
            seg_stage.output.value
        )
        pose_boxes, pose_scores, pose_keypoints = self._unpack_pose(
            pose_stage.output.value
        )

        seg_metadata = seg_stage.metadata
        pose_metadata = pose_stage.metadata

        seg_output = (
            SegmentationOutput(
                frame_id=seg_stage.source_frame_id,
                metadata=seg_metadata,
                boxes=seg_boxes,
                scores=seg_scores,
                class_ids=seg_class_ids,
                masks=seg_masks,
            )
            if len(seg_boxes) > 0 and seg_boxes.size > 0
            else SegmentationOutput.empty(seg_stage.source_frame_id, seg_metadata)
        )

        pose_output = (
            PoseOutput(
                frame_id=pose_stage.source_frame_id,
                metadata=pose_metadata,
                boxes=pose_boxes,
                scores=pose_scores,
                keypoints=pose_keypoints,
            )
            if len(pose_boxes) > 0 and pose_boxes.size > 0
            else PoseOutput.empty(pose_stage.source_frame_id, pose_metadata)
        )

        return DualInferenceOutput(
            segmentation=seg_output,
            pose=pose_output,
            frame_id=frame_id,
            _seg_freshness=seg_stage.output.freshness,
            _pose_freshness=pose_stage.output.freshness,
        )

    def process_envelope(
        self,
        image: np.ndarray,
        frame_id: int,
    ) -> InferenceEnvelope:
        """Process image and return runtime enrichment envelope."""
        return self._nmodel.process_envelope(image, frame_id)

    # ── Output unpacking ──────────────────────────────────────────────

    @staticmethod
    def _unpack_seg(raw: SegmentationDecoded):
        if not isinstance(raw, SegmentationDecoded):
            raise TypeError("Expected SegmentationDecoded output for segmentation stage")
        return raw.boxes, raw.scores, raw.class_ids, raw.masks

    @staticmethod
    def _unpack_pose(raw: PoseDecoded):
        if not isinstance(raw, PoseDecoded):
            raise TypeError("Expected PoseDecoded output for pose stage")
        return raw.boxes, raw.scores, raw.keypoints

    # ── Lifecycle ─────────────────────────────────────────────────────

    def reset(self) -> None:
        """Reset cached seg/pose results and preprocessing. Use on scene cuts."""
        self._nmodel.reset()

    # ── Metrics ───────────────────────────────────────────────────────

    @property
    def seg_runs(self) -> int:
        return self._nmodel.stage_runs[_SEG_STAGE]

    @property
    def pose_runs(self) -> int:
        return self._nmodel.stage_runs[_POSE_STAGE]

    @property
    def total_frames(self) -> int:
        return self._nmodel.total_frames

    def reset_metrics(self) -> None:
        self._nmodel.reset_metrics()

    def get_metrics(self) -> RuntimeMetrics:
        return self._nmodel.get_metrics()

    def validate(self) -> list[str]:
        return self._nmodel.validate()

    def get_health(self) -> RuntimeHealth:
        return self._nmodel.get_health()

    def is_ready(self) -> bool:
        return self._nmodel.is_ready()

    # ── Factory ───────────────────────────────────────────────────────

    @classmethod
    def from_instances(
        cls,
        seg_instance: ModelInstance,
        pose_instance: ModelInstance,
        seg_interval: int = 5,
        pose_interval: int = 1,
        filter_policy: Optional[FilterPolicy] = None,
    ) -> DualModelInference:
        """
        Create from two ModelInstance objects.

        Both instances are wrapped in ScheduledModel:
        - seg: FixedInterval(seg_interval) — default every 5 frames
        - pose: FixedInterval(pose_interval) — default every 1 frame (always runs)

        pose_interval=1 is equivalent to AlwaysRun() in behavior but uses
        the same ScheduledModel infrastructure as seg — one unified code path.

        Args:
            seg_instance: Segmentation ModelInstance
            pose_instance: Pose ModelInstance
            seg_interval: Run segmentation every N frames (default: 5)
            pose_interval: Run pose every N frames (default: 1)
            filter_policy: Optional post-NMS FilterPolicy

        Returns:
            Configured DualModelInference
        """
        scheduled_seg = ScheduledModel(seg_instance, FixedInterval(seg_interval))
        scheduled_pose = ScheduledModel(pose_instance, FixedInterval(pose_interval))
        return cls(
            seg=scheduled_seg,
            pose=scheduled_pose,
            filter_policy=filter_policy,
        )
