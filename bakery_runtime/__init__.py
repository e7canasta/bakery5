"""
Bakery Runtime - Model Inference Abstraction Layer.
====================================================

The "mecánico" (mechanic) — takes model artifacts from the catalog,
compiles them for the target device, and delivers ready-to-use instances.

Usage:
    from bakery_runtime import ModelInstance, Device
    from bakery_runtime import DualModelInference
    from bakery_runtime.filtering import FilterPolicy

    # Single model
    instance = ModelInstance.from_info(model_info, device=Device.GPU)
    outputs = instance.infer(tensor)

    # Dual-model orchestration
    inference = DualModelInference.from_instances(seg_instance, pose_instance)
    output = inference.process(image, frame_id=0)
"""

from bakery_runtime.model_instance import ModelInstance, Device
from bakery_runtime.benchmark import BenchmarkRunner, BenchmarkResult, CPUMonitor
from bakery_runtime.filtering import FilterPolicy
from bakery_runtime.core import (
    DualModelInference,
    NModelInference,
    ScheduledModel,
    ScheduledInferResult,
    SegmentationOutput,
    PoseOutput,
    DualInferenceOutput,
    Freshness,
    StageEnvelope,
    InferenceEnvelope,
    StageMetrics,
    RuntimeMetrics,
    HealthStatus,
    StageHealth,
    RuntimeHealth,
    InferenceMetadata,
    ConditionalSchedule,
    ScheduleContext,
    InferenceContext,
    LegacyScheduleAdapter,
    FixedInterval,
    AlwaysRun,
    TimeBasedSchedule,
    UpstreamTriggeredSchedule,
    CompositeSchedule,
    InferenceBackend,
    ProcessingBackend,
    InferenceInstance,
    PipelineManifest,
    ModelManifest,
)
from bakery_runtime.processing.image import PreprocessResult, PreprocessMetadata
from bakery_runtime.processing.postprocessors import (
    Postprocessor,
    OutputSpec,
    SegmentationPostprocessor,
    PosePostprocessor,
)

__all__ = [
    "ModelInstance",
    "Device",
    "FilterPolicy",
    "BenchmarkRunner",
    "BenchmarkResult",
    "CPUMonitor",
    # Core orchestration
    "DualModelInference",
    "NModelInference",
    "ScheduledModel",
    "ScheduledInferResult",
    "SegmentationOutput",
    "PoseOutput",
    "DualInferenceOutput",
    "Freshness",
    "StageEnvelope",
    "InferenceEnvelope",
    "StageMetrics",
    "RuntimeMetrics",
    "HealthStatus",
    "StageHealth",
    "RuntimeHealth",
    "InferenceMetadata",
    "ConditionalSchedule",
    "ScheduleContext",
    "InferenceContext",
    "LegacyScheduleAdapter",
    "FixedInterval",
    "AlwaysRun",
    "TimeBasedSchedule",
    "UpstreamTriggeredSchedule",
    "CompositeSchedule",
    # Protocols
    "InferenceBackend",
    "ProcessingBackend",
    "InferenceInstance",
    # Manifest (pipeline introspection)
    "PipelineManifest",
    # Preprocessing
    "PreprocessResult",
    "PreprocessMetadata",
    # Postprocessors
    "Postprocessor",
    "OutputSpec",
    "SegmentationPostprocessor",
    "PosePostprocessor",
]

STABILITY_MATRIX = {
    "stable": tuple(__all__),
    "experimental": (),
    "internal": (
        "ScheduledStage",  # bakery_runtime.core.stages
        "StageDecoded",  # bakery_runtime.core.stages
    ),
}
