"""Hardware-neutral contracts and boundary DTOs for bakery-runtime."""

from bakery_runtime_contracts.protocols import InferenceBackend, ProcessingBackend
from bakery_runtime_contracts.decoded import SegmentationDecoded, PoseDecoded
from bakery_runtime_contracts.preprocess import PreprocessMetadata

__all__ = [
    "InferenceBackend",
    "ProcessingBackend",
    "SegmentationDecoded",
    "PoseDecoded",
    "PreprocessMetadata",
]
