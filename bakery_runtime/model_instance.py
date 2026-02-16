"""
Bakery Runtime - Model Instance
================================

Opaque, ready-to-use inference wrapper. Satisfies ProcessingBackend protocol.

The "mecánico" (mechanic) — takes model artifacts from the catalog,
compiles them for the target device, and delivers ready-to-use instances.

ModelInstance combines:
- ModelInfo from the catalog (WHAT the model is)
- Runtime config (WHERE to run it — device, confidence)
- An InferenceBackend (HOW to run it — OpenVINO, future ONNX/TRT)
- A Postprocessor strategy (HOW to decode outputs — injected, not dispatched by enum)

Adding a new model architecture = new Postprocessor. ModelInstance never changes.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings
from enum import Enum
from types import MappingProxyType
from typing import Dict, Tuple, Type

import numpy as np

from bakery_catalog import ModelRepository
from bakery_catalog.model_info import ModelInfo, ModelType
from bakery_catalog.constants import FormatType
from bakery_runtime.processing.image import preprocess_with_metadata, PreprocessMetadata
from bakery_runtime.processing.postprocessors import (
    Postprocessor,
    SegmentationPostprocessor,
    PosePostprocessor,
    SegmentationDecoded,
    PoseDecoded,
)
from bakery_runtime.core.manifest import ModelManifest


class Device(Enum):
    """Target inference device."""

    GPU = "GPU"
    CPU = "CPU"
    AUTO = "AUTO"


def _normalize_model_type(model_type: ModelType | str) -> str:
    """Normalize ModelType-like values to lowercase registry keys."""
    if isinstance(model_type, str):
        return model_type.lower()
    if hasattr(model_type, "value"):
        return str(model_type.value).lower()
    return str(model_type).lower()


@dataclass(frozen=True)
class PostprocessorRegistryPolicy:
    """Registry governance toggles for overwrite behavior."""

    allow_overwrite: bool = True
    warn_on_overwrite: bool = True


class _PostprocessorRegistry:
    """Mutable registry with explicit policy for overwrite and test isolation."""

    __slots__ = ("_registry", "_policy")

    def __init__(
        self,
        defaults: Dict[str, Type[Postprocessor]],
        policy: PostprocessorRegistryPolicy | None = None,
    ) -> None:
        self._registry: Dict[str, Type[Postprocessor]] = dict(defaults)
        self._policy = policy or PostprocessorRegistryPolicy()

    @property
    def mapping(self) -> Dict[str, Type[Postprocessor]]:
        return self._registry

    def register(self, key: str, postprocessor_class: Type[Postprocessor]) -> None:
        existing = self._registry.get(key)
        if existing is postprocessor_class:
            return

        if existing is not None:
            if not self._policy.allow_overwrite:
                raise ValueError(
                    f"register_postprocessor: overwrite blocked by policy for '{key}'."
                )
            if self._policy.warn_on_overwrite:
                warnings.warn(
                    f"register_postprocessor: overwriting existing postprocessor for "
                    f"'{key}' ({existing.__name__} → {postprocessor_class.__name__}). "
                    "Pass the same class to silence this warning.",
                    UserWarning,
                    stacklevel=3,
                )

        self._registry[key] = postprocessor_class

    def get(self, key: str) -> Type[Postprocessor] | None:
        return self._registry.get(key)

    def list_names(self) -> dict[str, str]:
        return {key: pp_cls.__name__ for key, pp_cls in self._registry.items()}

    def create(self, key: str) -> Postprocessor:
        postprocessor_class = self.get(key)
        if postprocessor_class is None:
            registered = ", ".join(sorted(self._registry.keys()))
            raise ValueError(
                f"No postprocessor registered for model_type='{key}'. "
                f"Registered types: [{registered}]. "
                "Use ModelInstance.register_postprocessor() to add one."
            )
        return postprocessor_class()

    def snapshot(self) -> Dict[str, Type[Postprocessor]]:
        return dict(self._registry)

    def restore(self, snapshot: Dict[str, Type[Postprocessor]]) -> None:
        self._registry.clear()
        self._registry.update(snapshot)


_DEFAULT_POSTPROCESSOR_REGISTRY: Dict[str, Type[Postprocessor]] = {
    "segmentation": SegmentationPostprocessor,
    "pose": PosePostprocessor,
}
_POSTPROCESSOR_REGISTRY_STATE = _PostprocessorRegistry(_DEFAULT_POSTPROCESSOR_REGISTRY)
# Backward-compatible read-only view for legacy introspection.
_POSTPROCESSOR_REGISTRY = MappingProxyType(_POSTPROCESSOR_REGISTRY_STATE.mapping)


class ModelInstance:
    """
    Opaque model inference instance — the output of the "mecánico".

    Satisfies the ProcessingBackend protocol:
    - infer_tensor(tensor) → Dict
    - postprocess(raw_outputs, metadata) → typed decoded output
    - get_input_shape() → tuple

    Usage:
        # From a ModelInfo (primary factory — selects postprocessor automatically)
        instance = ModelInstance.from_info(info, device=Device.GPU)

        # Full cycle (simplest)
        detections = instance.infer_image(frame)

        # Granular cycle (for shared preprocessing in DualModelInference)
        tensor, metadata = instance.preprocess(frame)
        raw_outputs = instance.infer_tensor(tensor)
        detections = instance.postprocess(raw_outputs, metadata)

        # Custom architecture (inject postprocessor directly)
        instance = ModelInstance(info, engine, RTDETRPostprocessor())
    """

    def __init__(
        self,
        info: ModelInfo,
        engine,  # InferenceBackend — has infer_tensor + get_input_shape
        postprocessor: Postprocessor,
        device: Device = Device.GPU,
        confidence: float = 0.25,
    ):
        self._info = info
        self._engine = engine
        self._postprocessor = postprocessor
        self._device = device
        self.confidence = confidence

    @classmethod
    def from_info(
        cls,
        info: ModelInfo,
        device: Device = Device.GPU,
        confidence: float = 0.25,
    ) -> "ModelInstance":
        """
        Create a ModelInstance from a ModelInfo.

        Selects the engine and postprocessor automatically based on model format
        and type via the postprocessor registry. This is the primary factory —
        use it unless you need direct postprocessor injection.
        """
        engine = cls._create_engine(info, device)
        postprocessor = cls._create_postprocessor(info.model_type)
        return cls(
            info=info,
            engine=engine,
            postprocessor=postprocessor,
            device=device,
            confidence=confidence,
        )

    @classmethod
    def from_catalog(
        cls,
        repo: ModelRepository,
        model_name: str,
        resolution: int,
        format: FormatType = "fp16",
        device: Device = Device.GPU,
        confidence: float = 0.25,
    ) -> "ModelInstance":
        """
        One-step factory: fetch from catalog and compile.

        Raises:
            FileNotFoundError: If model not found in catalog.
        """
        info = repo.get(model_name, resolution, format)
        if info is None:
            raise FileNotFoundError(
                f"Model not found in catalog: {model_name} @ {resolution}px ({format})"
            )
        return cls.from_info(info, device=device, confidence=confidence)

    # ── Postprocessor registry ───────────────────────────────────────

    @classmethod
    def register_postprocessor(
        cls,
        model_type: ModelType | str,
        postprocessor_class: Type[Postprocessor],
    ) -> None:
        """
        Register or overwrite the postprocessor class for a model type.

        The registration is process-global and used by from_info()/from_catalog().

        Warns:
            UserWarning: If a postprocessor is already registered for this
                model_type and is being replaced. Suppress with
                ``warnings.filterwarnings("ignore", ..., UserWarning)``.
        """
        key = _normalize_model_type(model_type)
        _POSTPROCESSOR_REGISTRY_STATE.register(key, postprocessor_class)

    @classmethod
    def get_registered_postprocessor(
        cls,
        model_type: ModelType | str,
    ) -> Type[Postprocessor] | None:
        """Return registered postprocessor class for model_type, if any."""
        key = _normalize_model_type(model_type)
        return _POSTPROCESSOR_REGISTRY_STATE.get(key)

    @classmethod
    def list_registered_postprocessors(cls) -> dict[str, str]:
        """List registered model_type keys mapped to postprocessor class names."""
        return _POSTPROCESSOR_REGISTRY_STATE.list_names()

    @classmethod
    def _snapshot_postprocessor_registry(cls) -> Dict[str, Type[Postprocessor]]:
        """Internal helper for deterministic registry isolation in tests."""
        return _POSTPROCESSOR_REGISTRY_STATE.snapshot()

    @classmethod
    def _restore_postprocessor_registry(
        cls,
        snapshot: Dict[str, Type[Postprocessor]],
    ) -> None:
        """Internal helper for deterministic registry isolation in tests."""
        _POSTPROCESSOR_REGISTRY_STATE.restore(snapshot)

    # ── ProcessingBackend protocol methods ────────────────────────────

    def infer_tensor(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Run inference on preprocessed tensor.

        Args:
            tensor: Preprocessed input tensor [1, 3, H, W].

        Returns:
            Dictionary mapping output_name → output_array.
        """
        return self._engine.infer_tensor(tensor)

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: PreprocessMetadata | dict,
    ) -> SegmentationDecoded | PoseDecoded:
        """
        Decode raw model outputs using the injected Postprocessor strategy.

        Delegates entirely to self._postprocessor — no enum dispatch here.
        """
        return self._postprocessor.postprocess(raw_outputs, metadata, self._confidence)

    def get_input_shape(self) -> Tuple[int, int]:
        """Get model input resolution (H, W)."""
        return self._engine.get_input_shape()

    # ── Full Cycle API ────────────────────────────────────────────────

    def infer_image(self, image: np.ndarray) -> SegmentationDecoded | PoseDecoded:
        """
        Full inference cycle: Preprocess → Infer → Postprocess.

        Args:
            image: Input image (BGR, OpenCV format).
        """
        tensor, metadata = self.preprocess(image)
        raw_outputs = self.infer_tensor(tensor)
        return self.postprocess(raw_outputs, metadata)

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, PreprocessMetadata]:
        """
        Preprocess image for inference.

        Returns:
            (tensor [1,3,H,W], PreprocessMetadata with ratio/pad_w/pad_h/orig_w/orig_h/input_shape)
        """
        input_shape = self.get_input_shape()
        tensor, ratio, (pad_w, pad_h) = preprocess_with_metadata(image, input_shape)
        metadata = PreprocessMetadata(
            ratio=ratio,
            pad_w=pad_w,
            pad_h=pad_h,
            orig_h=image.shape[0],
            orig_w=image.shape[1],
            input_shape=input_shape,
        )
        return tensor, metadata

    # ── Deprecated alias ─────────────────────────────────────────────

    def infer(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """Deprecated: use infer_tensor() directly. Will be removed in a future release."""
        import warnings
        warnings.warn(
            "ModelInstance.infer() is deprecated and will be removed. "
            "Use infer_tensor() directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.infer_tensor(tensor)

    # ── Properties ───────────────────────────────────────────────────

    def get_output_shapes(self) -> Dict[str, Tuple]:
        """Get all output shapes."""
        return self._engine.get_output_shapes()

    def get_num_outputs(self) -> int:
        """Get number of model outputs."""
        return self._engine.get_num_outputs()

    @property
    def info(self) -> ModelInfo:
        return self._info

    @property
    def device(self) -> Device:
        return self._device

    @property
    def active_device(self) -> str:
        return self._engine.device

    @property
    def confidence(self) -> float:
        return self._confidence

    @confidence.setter
    def confidence(self, value: float) -> None:
        if not 0 <= value <= 1:
            raise ValueError(f"Confidence must be in [0, 1], got {value}")
        self._confidence = value

    @property
    def resolution(self) -> int:
        return self._info.resolution

    @property
    def model_type(self):
        return self._info.model_type

    def get_summary(self) -> Dict:
        return {
            "model_name": self._info.model_name,
            "model_path": str(self._info.model_path),
            "model_type": self._info.model_type.value,
            "resolution": self._info.resolution,
            "precision": self._info.precision.value,
            "requested_device": self._device.value,
            "active_device": self.active_device,
            "confidence": self._confidence,
            "input_shape": self.get_input_shape(),
            "num_outputs": self.get_num_outputs(),
            "postprocessor": type(self._postprocessor).__name__,
        }

    @property
    def manifest(self) -> ModelManifest:
        """
        Serializable descriptor of this model instance.

        Returns a ModelManifest value object that describes the model's
        configuration and state. Renders nicely in console/notebooks.
        """
        return ModelManifest.from_model_instance(self)

    # ── Private factories ─────────────────────────────────────────────

    @staticmethod
    def _create_engine(info: ModelInfo, device: Device):
        """Select and instantiate the appropriate engine for the model format."""
        if info.is_openvino:
            try:
                from bakery_engine_openvino import OpenVINOEngine
            except ImportError as exc:
                raise RuntimeError(
                    "bakery-engine-openvino is required for OpenVINO models. "
                    "Install bakery-engine-openvino in this environment."
                ) from exc
            return OpenVINOEngine(info, device=device.value)
        if info.is_onnx:
            try:
                from bakery_engine_onnx import ONNXEngine
            except ImportError as exc:
                raise RuntimeError(
                    "bakery-engine-onnx is required for ONNX models. "
                    "Install bakery-engine-onnx in this environment."
                ) from exc
            return ONNXEngine(info, device=device.value)
        raise ValueError(
            f"No engine available for model format: {info.model_path.suffix}"
        )

    @staticmethod
    def _create_postprocessor(model_type: ModelType | str) -> Postprocessor:
        """
        Create postprocessor instance from the global registry.

        Raises ValueError when model_type has no registered postprocessor.
        """
        key = _normalize_model_type(model_type)
        return _POSTPROCESSOR_REGISTRY_STATE.create(key)
