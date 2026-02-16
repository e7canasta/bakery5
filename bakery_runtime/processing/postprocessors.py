"""
Postprocessor strategy — pluggable postprocessing for model outputs.

Replaces the enum dispatch in ModelInstance.postprocess() with an injected
Strategy. Adding a new model architecture (RT-DETR, YOLOv10, YOLO-World)
means creating a new Postprocessor dataclass — ModelInstance never changes.

All implementations are @dataclass(frozen=True) value objects: no state,
pure (outputs, metadata, confidence) → tuple transformations.

Usage:
    # Injected at ModelInstance construction (via from_info factory)
    instance = ModelInstance(info, engine, SegmentationPostprocessor())

    # Or directly for custom architectures:
    instance = ModelInstance(info, engine, RTDETRPostprocessor())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Protocol, Tuple, cast, runtime_checkable, TYPE_CHECKING

import numpy as np

from bakery_runtime_contracts.decoded import PoseDecoded, SegmentationDecoded

from bakery_runtime.processing.results import postprocess_segmentation, postprocess_pose

if TYPE_CHECKING:
    from bakery_runtime_contracts.preprocess import PreprocessMetadata


@dataclass(frozen=True)
class OutputSpec:
    """
    Declarative output selection contract for postprocessors.

    Attributes:
        rank: Expected tensor rank.
        name_hints: Preferred output names (or substrings) for ranking.
        channel_hint: Optional expected channel size on axis 1.
        required: If True, selector raises when this output cannot be resolved.
    """

    rank: int
    name_hints: tuple[str, ...] = field(default_factory=tuple)
    channel_hint: int | None = None
    required: bool = True

    def matches(self, name: str, tensor_shape: tuple[int, ...]) -> bool:
        if len(tensor_shape) != self.rank:
            return False
        if self.channel_hint is not None:
            if len(tensor_shape) <= 1 or tensor_shape[1] != self.channel_hint:
                return False
        return True

    def score(self, name: str, tensor_shape: tuple[int, ...]) -> int:
        if not self.matches(name, tensor_shape):
            return 0

        score = 50
        if self.name_hints:
            hints = tuple(h.lower() for h in self.name_hints)
            lower_name = name.lower()
            if lower_name in hints:
                score += 30
            elif any(h in lower_name for h in hints):
                score += 15
        if self.channel_hint is not None:
            score += 20
        return score


_SEGMENTATION_OUTPUT_SPECS: tuple[OutputSpec, ...] = (
    OutputSpec(rank=3, name_hints=("output0", "boxes", "output"), required=True),
    OutputSpec(rank=4, name_hints=("output1", "masks", "protos"), required=True),
)

_POSE_OUTPUT_SPECS: tuple[OutputSpec, ...] = (
    OutputSpec(
        rank=3,
        name_hints=("output0", "output", "pose"),
        channel_hint=56,
        required=True,
    ),
)


def _format_output_shapes(raw_outputs: Dict[str, np.ndarray]) -> str:
    parts = []
    for key, value in raw_outputs.items():
        shape = getattr(value, "shape", None)
        parts.append(f"{key}={shape}")
    return ", ".join(parts)


def _get_input_shape(metadata: "PreprocessMetadata | dict") -> Tuple[int, int]:
    """Resolve input_shape from typed or dict metadata.
    Both PreprocessMetadata (via __getitem__) and dict support key-based access.
    """
    return metadata["input_shape"]


def _select_outputs_by_specs(
    raw_outputs: Dict[str, np.ndarray],
    specs: list[OutputSpec],
) -> list[np.ndarray | None]:
    """
    Select outputs according to declared OutputSpec list.

    Selection is score-based: rank match is mandatory, then name/channel hints
    improve ranking. One output name is used at most once.
    """
    selected: list[np.ndarray | None] = []
    used_names: set[str] = set()

    for spec in specs:
        best_name: str | None = None
        best_score = 0
        tied_names: list[str] = []

        for name, tensor in raw_outputs.items():
            if name in used_names:
                continue
            score = spec.score(name, tuple(tensor.shape))
            if score == 0:
                continue
            if score > best_score:
                best_name = name
                best_score = score
                tied_names = [name]
            elif score == best_score:
                tied_names.append(name)

        if best_name is None:
            if spec.required:
                raise ValueError(
                    "No matching tensor found for OutputSpec("
                    f"rank={spec.rank}, name_hints={spec.name_hints}, "
                    f"channel_hint={spec.channel_hint}). "
                    f"Available outputs: {_format_output_shapes(raw_outputs)}"
                )
            selected.append(None)
            continue

        if len(tied_names) > 1:
            raise ValueError(
                "Ambiguous tensor match for OutputSpec("
                f"rank={spec.rank}, name_hints={spec.name_hints}, "
                f"channel_hint={spec.channel_hint}). "
                f"Tied outputs: {sorted(tied_names)}. "
                f"Available outputs: {_format_output_shapes(raw_outputs)}"
            )

        selected.append(raw_outputs[best_name])
        used_names.add(best_name)

    return selected


def _select_segmentation_outputs(
    raw_outputs: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resolve segmentation tensors robustly from raw outputs.

    Contract expected by postprocess_segmentation:
    - output_boxes: rank-3 tensor, e.g. [1, 116, 2100]
    - output_masks: rank-4 tensor, e.g. [1, 32, 160, 160]
    """
    selected = _select_outputs_by_specs(raw_outputs, list(_SEGMENTATION_OUTPUT_SPECS))
    return cast(np.ndarray, selected[0]), cast(np.ndarray, selected[1])


def _select_pose_output(raw_outputs: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Resolve pose tensor robustly from raw outputs.

    Contract expected by postprocess_pose:
    - output_data: rank-3 tensor, typically shape containing 56.
    """
    selected = _select_outputs_by_specs(raw_outputs, list(_POSE_OUTPUT_SPECS))
    return cast(np.ndarray, selected[0])


@runtime_checkable
class Postprocessor(Protocol):
    """
    Strategy for decoding raw model outputs into structured tuples.

    Stateless: no model state, no frame state.
    Pure: (outputs, metadata, confidence) → tuple.

    Any frozen dataclass with this method satisfies the protocol.
    """

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: "PreprocessMetadata | dict",
        confidence: float,
    ) -> "SegmentationDecoded | PoseDecoded":
        """
        Decode raw model outputs.

        Args:
            raw_outputs: Dict from engine.infer_tensor() — keys are output layer names
            metadata: Preprocess metadata (ratio, pad_w, pad_h, orig_w, orig_h, input_shape)
            confidence: Detection confidence threshold

        Returns:
            Typed decoded output:
            - SegmentationDecoded(boxes, scores, class_ids, masks)
            - PoseDecoded(boxes, scores, class_ids, keypoints)
        """
        ...


@dataclass(frozen=True)
class SegmentationPostprocessor:
    """
    YOLOv8/11-seg postprocessor.

    Expects two outputs:
    - output0: [1, 116, 2100]  (4 box + 80 cls + 32 mask coeff)
    - output1: [1, 32, H, W]   (prototype masks)

    Returns: (boxes[N,4], scores[N], class_ids[N], masks[N,H,W])
    """

    verbose: bool = False

    def output_specs(self) -> list[OutputSpec]:
        return list(_SEGMENTATION_OUTPUT_SPECS)

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: "PreprocessMetadata | dict",
        confidence: float,
    ) -> SegmentationDecoded:
        selected = _select_outputs_by_specs(raw_outputs, self.output_specs())
        output_boxes = cast(np.ndarray, selected[0])
        output_masks = cast(np.ndarray, selected[1])
        boxes, scores, class_ids, masks = postprocess_segmentation(
            output_boxes,
            output_masks,
            _get_input_shape(metadata),
            conf_threshold=confidence,
            verbose=self.verbose,
        )
        return SegmentationDecoded(
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            masks=masks,
        )


@dataclass(frozen=True)
class PosePostprocessor:
    """
    YOLOv8/11-pose postprocessor.

    Expects one output:
    - output0: [1, 56, 2100]  (4 box + 1 conf + 51 kp = 17×3)

    Returns: (boxes[N,4], scores[N], class_ids[N]=[0]*N, keypoints[N,17,3])
    """

    def output_specs(self) -> list[OutputSpec]:
        return list(_POSE_OUTPUT_SPECS)

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: "PreprocessMetadata | dict",
        confidence: float,
    ) -> PoseDecoded:
        selected = _select_outputs_by_specs(raw_outputs, self.output_specs())
        output_data = cast(np.ndarray, selected[0])
        boxes, scores, class_ids, keypoints = postprocess_pose(
            output_data,
            _get_input_shape(metadata),
            conf_threshold=confidence,
        )
        return PoseDecoded(
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            keypoints=keypoints,
        )
