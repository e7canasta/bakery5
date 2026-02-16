"""
Data Transfer Objects for inference results.

These are value objects that cross the runtime → application boundary.
They carry raw model outputs (MODEL_INPUT_SPACE coordinates) plus the metadata
needed to undo the letterbox transformation.

Naming convention: "Output" not "Result" — the runtime produces outputs,
the application layer converts them to domain entities.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Dict, Generic, List, Optional, TYPE_CHECKING, TypeAlias, TypeVar

import numpy as np

if TYPE_CHECKING:
    from bakery_runtime.processing.image import PreprocessMetadata
    from bakery_runtime.core.scheduled_model import ScheduledInferResult


#
# Coordinate Space Type Aliases (documentational, no runtime enforcement)
#
# MODEL_INPUT_SPACE:
#   Coordinates in the letterboxed tensor consumed/produced by the model.
# ORIGINAL_SPACE:
#   Coordinates in the original input image (after unscale_*).
# FULL_FRAME_SPACE:
#   Coordinates in full-frame video space. This mapping is handled outside
#   bakery-runtime (typically in bakery-luna/bakery-lens).
#
ModelInputBoxes: TypeAlias = np.ndarray
ModelInputKeypoints: TypeAlias = np.ndarray
ModelInputMasks: TypeAlias = np.ndarray

OriginalSpaceBoxes: TypeAlias = np.ndarray
OriginalSpaceKeypoints: TypeAlias = np.ndarray

FullFrameBoxes: TypeAlias = np.ndarray
FullFrameKeypoints: TypeAlias = np.ndarray

T = TypeVar("T")


class Freshness(StrEnum):
    """Freshness metadata derived from ScheduledInferResult.did_run."""

    FRESH = "fresh"
    CACHED = "cached"


@dataclass(frozen=True)
class StageOutput(Generic[T]):
    """
    Typed immutable envelope for stage outputs.

    Freshness is derived from proxy-level execution provenance (`did_run`).
    """

    value: T
    source_frame_id: int
    freshness: Freshness
    produced_at: float

    @classmethod
    def fresh(cls, value: T, frame_id: int) -> "StageOutput[T]":
        return cls(
            value=value,
            source_frame_id=frame_id,
            freshness=Freshness.FRESH,
            produced_at=time.monotonic(),
        )

    @classmethod
    def cached(cls, previous: "StageOutput[T]") -> "StageOutput[T]":
        return cls(
            value=previous.value,
            source_frame_id=previous.source_frame_id,
            freshness=Freshness.CACHED,
            produced_at=previous.produced_at,
        )

    @classmethod
    def from_infer_result(
        cls,
        result: "ScheduledInferResult",
        produced_at: float | None = None,
    ) -> "StageOutput":
        return cls(
            value=result.output,
            source_frame_id=result.source_frame_id,
            freshness=Freshness.FRESH if result.did_run else Freshness.CACHED,
            produced_at=time.monotonic() if produced_at is None else produced_at,
        )


@dataclass(frozen=True)
class StageEnvelope(Generic[T]):
    """Stage output plus operational metadata."""

    name: str
    role: str
    output: StageOutput[T]
    latency_ms: float
    dependencies_freshness: Dict[str, Freshness]

    @property
    def value(self) -> T:
        return self.output.value

    @property
    def freshness(self) -> Freshness:
        return self.output.freshness

    @property
    def source_frame_id(self) -> int:
        return self.output.source_frame_id

    @property
    def did_run(self) -> bool:
        return self.freshness == Freshness.FRESH


@dataclass(frozen=True)
class InferenceEnvelope:
    """Aggregate runtime output with stage-level metadata."""

    frame_id: int
    timestamp: float
    stages: Dict[str, StageEnvelope[Any]]
    total_latency_ms: float
    stages_executed: int
    stages_cached: int

    def stage(self, name: str) -> StageEnvelope[Any]:
        if name not in self.stages:
            raise KeyError(f"Stage '{name}' not found in envelope")
        return self.stages[name]

    def output(self, name: str) -> StageOutput[Any]:
        return self.stage(name).output

    def value(self, name: str) -> Any:
        return self.stage(name).value

    def is_fresh(self, name: str) -> bool:
        return self.stage(name).did_run

    @property
    def cache_hit_rate(self) -> float:
        total = self.stages_executed + self.stages_cached
        return self.stages_cached / total if total > 0 else 0.0

    @property
    def stage_names(self) -> List[str]:
        return list(self.stages.keys())


@dataclass(frozen=True)
class InferenceMetadata:
    """
    Letterbox geometry used to convert coordinates between spaces.

    Coordinate spaces:
    - Input to unscale_*: MODEL_INPUT_SPACE (letterboxed tensor space)
    - Output from unscale_*: ORIGINAL_SPACE (original image space)

    This object is stored with every inference output so consumers can
    undo preprocessing deterministically.
    """

    ratio: float               # Letterbox scale factor
    pad_w: float               # Horizontal padding (each side)
    pad_h: float               # Vertical padding (each side)
    orig_w: int                # Original image width
    orig_h: int                # Original image height
    input_shape: tuple[int, int]  # Model input (H, W)

    # ── Coordinate transforms ────────────────────────────────────────

    def unscale_boxes(self, boxes: ModelInputBoxes) -> OriginalSpaceBoxes:
        """
        Transform boxes from MODEL_INPUT_SPACE to ORIGINAL_SPACE.

        Args:
            boxes: [N, 4] xyxy in MODEL_INPUT_SPACE

        Returns:
            [N, 4] xyxy in ORIGINAL_SPACE, clipped to frame boundaries
        """
        out = boxes.copy()
        out[:, [0, 2]] = (out[:, [0, 2]] - self.pad_w) / self.ratio
        out[:, [1, 3]] = (out[:, [1, 3]] - self.pad_h) / self.ratio
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, self.orig_w)
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, self.orig_h)
        return out

    def unscale_keypoints(
        self,
        keypoints: ModelInputKeypoints,
    ) -> OriginalSpaceKeypoints:
        """
        Transform keypoints from MODEL_INPUT_SPACE to ORIGINAL_SPACE.

        Args:
            keypoints: [N, K, 3] with (x, y, confidence) in MODEL_INPUT_SPACE

        Returns:
            [N, K, 3] in ORIGINAL_SPACE, x/y clipped, confidence unchanged
        """
        out = keypoints.copy()
        out[:, :, 0] = (out[:, :, 0] - self.pad_w) / self.ratio
        out[:, :, 1] = (out[:, :, 1] - self.pad_h) / self.ratio
        out[:, :, 0] = np.clip(out[:, :, 0], 0, self.orig_w)
        out[:, :, 1] = np.clip(out[:, :, 1], 0, self.orig_h)
        return out

    # ── Factory ──────────────────────────────────────────────────────

    @classmethod
    def from_preprocess(cls, meta: "PreprocessMetadata | dict") -> InferenceMetadata:
        """Build from typed or dict preprocess metadata.

        Both PreprocessMetadata and dict support [] access, so a single path
        handles both. PreprocessMetadata.__getitem__ proxies to getattr.
        """
        return cls(
            ratio=meta["ratio"],
            pad_w=meta["pad_w"],
            pad_h=meta["pad_h"],
            orig_w=meta["orig_w"],
            orig_h=meta["orig_h"],
            input_shape=meta["input_shape"],
        )

    @classmethod
    def from_preprocess_dict(cls, meta: dict) -> InferenceMetadata:
        """Backwards-compatible alias for dict preprocess metadata."""
        return cls.from_preprocess(meta)


@dataclass(frozen=True)
class SegmentationOutput:
    """
    Public DTO returned by DualModelInference for segmentation.

    Coordinate-space contract:
    - boxes, masks: MODEL_INPUT_SPACE (letterboxed tensor space)
    - to original image: metadata.unscale_boxes(boxes)
    - to full frame (if crop/lens was used): map in bakery-luna/bakery-lens

    Internal pipeline:
        SegmentationPostprocessor -> SegmentationDecoded (internal)
        DualModelInference -> SegmentationOutput (public)
    """

    frame_id: int
    metadata: InferenceMetadata
    boxes: ModelInputBoxes  # [N, 4] xyxy in MODEL_INPUT_SPACE
    scores: np.ndarray      # [N]
    class_ids: np.ndarray   # [N]
    masks: ModelInputMasks  # [N, H, W] float masks in MODEL_INPUT_SPACE

    @property
    def num_detections(self) -> int:
        return len(self.boxes) if self.boxes.size > 0 else 0

    @classmethod
    def empty(cls, frame_id: int, metadata: InferenceMetadata) -> SegmentationOutput:
        return cls(
            frame_id=frame_id,
            metadata=metadata,
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty(0, dtype=np.float32),
            class_ids=np.empty(0, dtype=np.int64),
            masks=np.empty((0, 0, 0), dtype=np.float32),
        )

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other


@dataclass(frozen=True)
class PoseOutput:
    """
    Public DTO returned by DualModelInference for pose.

    Coordinate-space contract:
    - boxes, keypoints: MODEL_INPUT_SPACE (letterboxed tensor space)
    - to original image: metadata.unscale_boxes(boxes), metadata.unscale_keypoints(keypoints)
    - to full frame (if crop/lens was used): map in bakery-luna/bakery-lens

    Internal pipeline:
        PosePostprocessor -> PoseDecoded (internal)
        DualModelInference -> PoseOutput (public)
    """

    frame_id: int
    metadata: InferenceMetadata
    boxes: ModelInputBoxes  # [N, 4] xyxy in MODEL_INPUT_SPACE
    scores: np.ndarray      # [N]
    keypoints: ModelInputKeypoints  # [N, 17, 3] COCO format (x, y, confidence)

    @property
    def num_detections(self) -> int:
        return len(self.boxes) if self.boxes.size > 0 else 0

    @classmethod
    def empty(cls, frame_id: int, metadata: InferenceMetadata) -> PoseOutput:
        return cls(
            frame_id=frame_id,
            metadata=metadata,
            boxes=np.empty((0, 4), dtype=np.float32),
            scores=np.empty(0, dtype=np.float32),
            keypoints=np.empty((0, 17, 3), dtype=np.float32),
        )

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other


@dataclass(frozen=True)
class DualInferenceOutput:
    """
    Combined output from dual-model inference.

    This is the single return type from DualModelInference.process().
    Contains both segmentation and pose outputs for a single frame.
    """

    segmentation: SegmentationOutput
    pose: PoseOutput
    frame_id: int
    _seg_freshness: Freshness = field(default=Freshness.FRESH, repr=False)
    _pose_freshness: Freshness = field(default=Freshness.FRESH, repr=False)

    @property
    def segmentation_freshness(self) -> Freshness:
        return self._seg_freshness

    @property
    def pose_freshness(self) -> Freshness:
        return self._pose_freshness

    def __rich__(self):
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        from rich.console import Group

        # 1. Main Summary (Counts)
        summary_table = Table(box=None, padding=(0, 2), show_header=False)
        summary_table.add_column("Key", style="cyan bold")
        summary_table.add_column("Value", style="yellow")

        seg_count = self.segmentation.num_detections
        pose_count = self.pose.num_detections

        summary_table.add_row("Segmentation", f"{seg_count} detections")
        summary_table.add_row("Pose", f"{pose_count} skeletons")

        # 2. Metadata (Transformation context)
        meta = self.segmentation.metadata
        
        meta_text = Text.assemble(
            ("Input: ", "dim"), (f"{meta.input_shape}", "dim bold"),
            (" | Original: ", "dim"), (f"{meta.orig_w}x{meta.orig_h}", "dim bold"),
            ("\nScaling: ", "dim"), 
            (f"ratio={meta.ratio:.3f}, pad=({meta.pad_w:.1f}, {meta.pad_h:.1f})", "dim italic")
        )

        elements = [summary_table, Text(""), meta_text]

        # 3. Sample Box (Visual verification of coordinate space)
        if seg_count > 0:
            box = self.segmentation.boxes[0]
            sample_text = Text.from_markup(
                f"\n[dim italic]Sample Box (Model Space): "
                f"[{box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}][/dim italic]"
            )
            elements.append(sample_text)

        return Panel(
            Group(*elements),
            title=f"[bold blue]Frame {self.frame_id}[/bold blue]",
            subtitle="[dim]DualInference Output (Model Space)[/dim]",
            border_style="blue",
            expand=False,
        )
