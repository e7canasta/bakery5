"""
ScheduledModel — Transparent caching proxy for model inference.

Implements the Proxy pattern: wraps a ProcessingBackend and transparently
caches postprocessed results based on a SchedulePolicy. The caller
never knows if inference actually ran — like a JPA lazy-loaded entity.

Accepts any ProcessingBackend (has infer_tensor + postprocess + get_input_shape).
ModelInstance satisfies this protocol. So does any MockModelInstance in tests.

The proxy accepts either:
- legacy infer signature: infer(tensor, metadata, frame_id)
- contextual signature: infer(context: InferenceContext)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple, overload

import numpy as np

from bakery_runtime.core.protocols import ProcessingBackend
from bakery_runtime.core.scheduling import (
    ConditionalSchedule,
    InferenceContext,
    SchedulePolicy,
    should_run_with_context,
)
from bakery_runtime.processing.image import PreprocessMetadata
PreprocessMetadataLike = PreprocessMetadata | dict[str, object] | None


@dataclass(frozen=True)
class ScheduledInferResult:
    """
    Value object returned by ScheduledModel.infer().

    Carries the postprocessed output alongside provenance metadata:
    - `output`: Postprocessed model result (SegmentationDecoded, PoseDecoded, or any backend output).
    - `source_frame_id`: The frame at which this output was computed. May differ from the
      current frame_id when returning a cached result.
    - `did_run`: True if fresh inference ran this call; False if cached result was returned.
      Prefer `did_run` over `(source_frame_id == frame_id)` — the latter breaks for
      non-monotonic frame sequences (loops, replays).
    """

    output: Any
    source_frame_id: int
    did_run: bool


class ScheduledModel:
    """
    Transparent caching proxy over a ProcessingBackend.

    Wraps the infer cycle with a schedule policy.
    When the policy says "skip", returns the last cached output.
    When the policy says "run" (or no cache exists), runs fresh inference.

    The caller never checks the schedule — it just calls .infer() and
    gets results. The proxy is invisible.
    """

    __slots__ = ("_instance", "_schedule", "_cached_result")

    def __init__(
        self,
        instance: ProcessingBackend,
        schedule: SchedulePolicy | ConditionalSchedule,
    ) -> None:
        self._instance = instance
        self._schedule = schedule
        self._cached_result: Optional[ScheduledInferResult] = None

    @overload
    def infer(self, context: InferenceContext) -> ScheduledInferResult:
        ...

    @overload
    def infer(
        self,
        tensor: np.ndarray,
        metadata: PreprocessMetadataLike,
        frame_id: int,
    ) -> ScheduledInferResult:
        ...

    def infer(
        self,
        tensor_or_context: InferenceContext | np.ndarray,
        metadata: PreprocessMetadataLike = None,
        frame_id: int | None = None,
    ) -> ScheduledInferResult:
        """
        Run inference or return cached results.

        Calls instance.infer_tensor() then instance.postprocess().
        No hasattr checks — ProcessingBackend guarantees both methods.

        Args:
            tensor_or_context: InferenceContext or preprocessed tensor [1, 3, H, W]
            metadata: PreprocessMetadata (legacy signature)
            frame_id: Current frame number (legacy signature)

        Returns:
            ScheduledInferResult with output, source_frame_id, and did_run flag.
            Use result.did_run to determine if fresh inference ran — do not compare
            source_frame_id == frame_id, which breaks for non-monotonic frame sequences.
        """
        context = self._to_context(tensor_or_context, metadata, frame_id)
        if context.tensor is None:
            raise ValueError("InferenceContext.tensor is required")
        if context.metadata is None:
            raise ValueError("InferenceContext.metadata is required")

        should_run = (
            self._cached_result is None
            or should_run_with_context(self._schedule, context)
        )

        if should_run:
            raw_outputs = self._instance.infer_tensor(context.tensor)
            decoded = self._instance.postprocess(raw_outputs, context.metadata)
            self._cached_result = ScheduledInferResult(
                output=decoded,
                source_frame_id=context.frame_id,
                did_run=True,
            )
            return self._cached_result

        assert self._cached_result is not None
        return ScheduledInferResult(
            output=self._cached_result.output,
            source_frame_id=self._cached_result.source_frame_id,
            did_run=False,
        )

    @staticmethod
    def _to_context(
        tensor_or_context: InferenceContext | np.ndarray,
        metadata: PreprocessMetadataLike,
        frame_id: int | None,
    ) -> InferenceContext:
        if isinstance(tensor_or_context, InferenceContext):
            return tensor_or_context
        if frame_id is None:
            raise TypeError("frame_id is required when using legacy infer signature")
        return InferenceContext(
            frame_id=frame_id,
            tensor=tensor_or_context,
            metadata=metadata,
            upstream_outputs={},
            elapsed_since_last_run_ms=0.0,
            last_output=None,
        )

    def get_input_shape(self) -> Tuple[int, int]:
        """Return the model's input resolution (H, W).

        Preferred over .instance.get_input_shape() in orchestration code —
        keeps the proxy opaque for routine configuration queries.
        """
        return self._instance.get_input_shape()

    def reset(self) -> None:
        """Clear cached output. Useful for scene changes."""
        self._cached_result = None

    @property
    def instance(self) -> ProcessingBackend:
        """Access the underlying model backend.

        Retained for advanced use cases (benchmarking, introspection).
        Prefer get_input_shape() over .instance.get_input_shape() in
        orchestration code.
        """
        return self._instance

    @property
    def schedule(self) -> SchedulePolicy | ConditionalSchedule:
        """Current scheduling policy."""
        return self._schedule
