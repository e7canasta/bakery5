"""Tier 1/2 hardware-neutral protocol contracts."""

from __future__ import annotations

from typing import Dict, Protocol, Tuple, runtime_checkable

import numpy as np

from bakery_runtime_contracts.decoded import PoseDecoded, SegmentationDecoded
from bakery_runtime_contracts.preprocess import PreprocessMetadata


@runtime_checkable
class InferenceBackend(Protocol):
    """Tier 1: raw tensor inference contract implemented by engine adapters."""

    def infer_tensor(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """Run inference on preprocessed tensor [1, 3, H, W]."""
        ...

    def get_input_shape(self) -> Tuple[int, int]:
        """Get model input resolution (H, W)."""
        ...


@runtime_checkable
class ProcessingBackend(Protocol):
    """Tier 2: processing contract implemented by ModelInstance-like wrappers."""

    def infer_tensor(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """Run raw inference on preprocessed tensor [1, 3, H, W]."""
        ...

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: PreprocessMetadata | dict,
    ) -> SegmentationDecoded | PoseDecoded:
        """Decode raw outputs into typed boundary output."""
        ...

    def get_input_shape(self) -> Tuple[int, int]:
        """Get model input resolution (H, W)."""
        ...


__all__ = ["InferenceBackend", "ProcessingBackend"]
