"""
bakery_runtime.core — Dual-model inference orchestration.

Public API:
    DualModelInference    — Orchestrator for seg + pose with scheduling and caching
    NModelInference       — Generic stage-oriented orchestrator
    ScheduledModel        — Transparent caching proxy (Proxy pattern)
    ScheduledInferResult  — Value object returned by ScheduledModel.infer()
    SegmentationOutput    — DTO from segmentation inference
    PoseOutput            — DTO from pose inference
    DualInferenceOutput   — Combined DTO
    InferenceMetadata     — Letterbox geometry for coordinate unscaling
    SchedulePolicy        — Protocol for pluggable scheduling
    FixedInterval         — Run every N frames
    AlwaysRun             — Run every frame
    PipelineManifest      — Serializable pipeline topology descriptor
    StageDescriptor       — Stage-level manifest entry
    ModelDescriptor       — Model-level manifest entry
    ScheduleDescriptor    — Schedule-level manifest entry

Internal (not exported):
    ScheduledStage, StageDecoded — available via bakery_runtime.core.stages
"""

from bakery_runtime.core.types import (
    InferenceMetadata,
    Freshness,
    StageEnvelope,
    InferenceEnvelope,
    SegmentationOutput,
    PoseOutput,
    DualInferenceOutput,
)
from bakery_runtime.core.metrics import StageMetrics, RuntimeMetrics
from bakery_runtime.core.health import HealthStatus, StageHealth, RuntimeHealth
from bakery_runtime.core.scheduling import (
    SchedulePolicy,
    ConditionalSchedule,
    ScheduleContext,
    InferenceContext,
    LegacyScheduleAdapter,
    FixedInterval,
    AlwaysRun,
    TimeBasedSchedule,
    UpstreamTriggeredSchedule,
    CompositeSchedule,
)
from bakery_runtime.core.scheduled_model import ScheduledModel, ScheduledInferResult
from bakery_runtime.core.dual_inference import DualModelInference
from bakery_runtime.core.nmodel_inference import NModelInference
from bakery_runtime.core.protocols import (
    InferenceBackend,
    ProcessingBackend,
    InferenceInstance,
)
from bakery_runtime.core.manifest import (
    PipelineManifest,
    StageDescriptor,
    ModelManifest,
    ScheduleDescriptor,
    DependencyDescriptor,
    FilterPolicyDescriptor,
)

__all__ = [
    "DualModelInference",
    "NModelInference",
    "ScheduledModel",
    "ScheduledInferResult",
    "InferenceBackend",
    "ProcessingBackend",
    "InferenceMetadata",
    "Freshness",
    "StageEnvelope",
    "InferenceEnvelope",
    "SegmentationOutput",
    "PoseOutput",
    "DualInferenceOutput",
    "StageMetrics",
    "RuntimeMetrics",
    "HealthStatus",
    "StageHealth",
    "RuntimeHealth",
    "SchedulePolicy",
    "ConditionalSchedule",
    "ScheduleContext",
    "InferenceContext",
    "LegacyScheduleAdapter",
    "FixedInterval",
    "AlwaysRun",
    "TimeBasedSchedule",
    "UpstreamTriggeredSchedule",
    "CompositeSchedule",
    # Manifest (pipeline introspection)
    "PipelineManifest",
    "StageDescriptor",
    "ModelManifest",
    "ScheduleDescriptor",
    "DependencyDescriptor",
    "FilterPolicyDescriptor",
    "InferenceInstance",
]

# Stability matrix for bakery_runtime.core import surface.
# - stable: exported here and supported with semver guarantees.
# - experimental: available but not promoted from root API.
# - internal: not exported here.
STABILITY_MATRIX = {
    "stable": tuple(__all__),
    "experimental": (),
    "internal": (
        "ScheduledStage",  # bakery_runtime.core.stages
        "StageDecoded",  # bakery_runtime.core.stages
        "StageFilterStrategy",  # bakery_runtime.core.stage_filtering
        "StageFilterRegistry",  # bakery_runtime.core.stage_filtering
    ),
}
