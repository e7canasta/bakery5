"""
Scheduling policies for inference orchestration.

Supports:
- legacy frame-based policies (`should_run(frame_id)`)
- contextual policies (`should_run(context)`) with upstream outputs and elapsed time
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Tuple, runtime_checkable, TYPE_CHECKING

import numpy as np

from bakery_runtime.core.types import Freshness, StageOutput

if TYPE_CHECKING:
    from bakery_runtime.processing.image import PreprocessMetadata


@runtime_checkable
class SchedulePolicy(Protocol):
    """
    Determines whether a model should run on a given frame.

    Think of this as a gate: the ScheduledModel proxy asks the policy
    before deciding to run inference or return cached results.
    """

    def should_run(self, frame_id: int) -> bool:
        """Return True if inference should run for this frame."""
        ...


@dataclass(frozen=True)
class ScheduleContext:
    """Context available to contextual scheduling policies."""

    frame_id: int
    elapsed_since_last_run_ms: float
    upstream_outputs: dict[str, StageOutput]
    last_output: StageOutput | None = None

    def upstream(self, name: str) -> StageOutput | None:
        return self.upstream_outputs.get(name)

    def upstream_is_fresh(self, name: str) -> bool:
        out = self.upstream(name)
        return out is not None and out.freshness == Freshness.FRESH


@dataclass(frozen=True)
class InferenceContext(ScheduleContext):
    """End-to-end stage context (scheduling + inference inputs)."""

    tensor: np.ndarray | None = None
    metadata: "PreprocessMetadata | dict[str, object] | None" = None


@runtime_checkable
class ConditionalSchedule(Protocol):
    """
    Contextual schedule contract.

    Policies may expose `uses_context = True` for direct dispatch.
    """

    uses_context: bool

    def should_run(self, context: ScheduleContext) -> bool:
        ...


def should_run_with_context(
    schedule: SchedulePolicy | ConditionalSchedule,
    context: ScheduleContext,
) -> bool:
    """
    Evaluate either legacy (`frame_id`) or contextual (`context`) schedules.

    The fallback call supports custom contextual schedules that do not expose
    `uses_context=True`.
    """
    if getattr(schedule, "uses_context", False):
        return bool(schedule.should_run(context))  # type: ignore[arg-type]

    try:
        return bool(schedule.should_run(context.frame_id))  # type: ignore[arg-type]
    except (TypeError, AttributeError):
        return bool(schedule.should_run(context))  # type: ignore[arg-type]


@dataclass(frozen=True)
class LegacyScheduleAdapter:
    """Adapter from legacy frame-based schedule to contextual schedule."""

    policy: SchedulePolicy
    uses_context: bool = True

    def should_run(self, context: ScheduleContext) -> bool:
        return bool(self.policy.should_run(context.frame_id))

    def manifest_params(self) -> dict[str, Any]:
        params = getattr(self.policy, "manifest_params", None)
        if callable(params):
            return params()
        return {}


@dataclass(frozen=True)
class FixedInterval:
    """
    Run inference every N frames.

    This is the default scheduling policy. frame_id 0 always runs.

    Example:
        >>> schedule = FixedInterval(interval=5)
        >>> [schedule.should_run(i) for i in range(11)]
        [True, False, False, False, False, True, False, False, False, False, True]
    """

    interval: int = 5

    def __post_init__(self) -> None:
        if self.interval < 1:
            raise ValueError(f"Interval must be >= 1, got {self.interval}")

    def should_run(self, frame_id: int) -> bool:
        return frame_id % self.interval == 0

    def manifest_params(self) -> dict[str, Any]:
        """Serializable params for manifest export."""
        return {"interval": self.interval}


@dataclass(frozen=True)
class AlwaysRun:
    """
    Run inference on every frame. No caching.

    Useful for pose estimation which needs every-frame results,
    or for debugging/benchmarking.
    """

    def should_run(self, frame_id: int) -> bool:
        return True

    def manifest_params(self) -> dict[str, Any]:
        """Serializable params for manifest export."""
        return {}


@dataclass(frozen=True)
class TimeBasedSchedule:
    """Run if enough elapsed time passed since the last execution."""

    min_interval_ms: float
    uses_context: bool = True

    def __post_init__(self) -> None:
        if self.min_interval_ms < 0:
            raise ValueError(
                f"min_interval_ms must be >= 0, got {self.min_interval_ms}"
            )

    def should_run(self, context: ScheduleContext) -> bool:
        return context.elapsed_since_last_run_ms >= self.min_interval_ms

    def manifest_params(self) -> dict[str, Any]:
        return {"min_interval_ms": self.min_interval_ms}


@dataclass(frozen=True)
class UpstreamTriggeredSchedule:
    """Run if upstream output exists and satisfies the configured condition."""

    upstream_stage: str
    condition: Callable[[StageOutput], bool]
    uses_context: bool = True

    def should_run(self, context: ScheduleContext) -> bool:
        upstream = context.upstream(self.upstream_stage)
        if upstream is None:
            return False
        return bool(self.condition(upstream))

    def manifest_params(self) -> dict[str, Any]:
        condition_name = getattr(self.condition, "__name__", type(self.condition).__name__)
        return {
            "upstream_stage": self.upstream_stage,
            "condition": condition_name,
        }


@dataclass(frozen=True)
class CompositeSchedule:
    """Compose schedules with OR (`any`) or AND (`all`) semantics."""

    policies: Tuple[SchedulePolicy | ConditionalSchedule, ...]
    mode: str = "any"
    uses_context: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"any", "all"}:
            raise ValueError(f"mode must be 'any' or 'all', got {self.mode!r}")
        if len(self.policies) == 0:
            raise ValueError("CompositeSchedule requires at least one policy")

    def should_run(self, context: ScheduleContext) -> bool:
        decisions = [should_run_with_context(policy, context) for policy in self.policies]
        if self.mode == "any":
            return any(decisions)
        return all(decisions)

    def manifest_params(self) -> dict[str, Any]:
        policy_descriptors: list[dict[str, Any]] = []
        for policy in self.policies:
            params = getattr(policy, "manifest_params", None)
            policy_descriptors.append(
                {
                    "policy_type": type(policy).__name__,
                    "params": params() if callable(params) else {},
                }
            )
        return {"mode": self.mode, "policies": policy_descriptors}
