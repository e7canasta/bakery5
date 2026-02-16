"""ONNX Runtime-specific engine adapter implementing InferenceBackend."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from bakery_catalog.model_info import ModelInfo


class ONNXEngine:
    """ONNX Runtime inference engine adapter for CPU/CUDA targets."""

    def __init__(self, model_info: ModelInfo, device: str = "CPU", optimization_level: int = 99):
        if not model_info.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_info.model_path}")

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is not installed. Install bakery-engine-onnx to use ONNXEngine."
            ) from exc

        self._ort = ort
        self._model_info = model_info
        self._device, self._providers, self._provider_options = self._resolve_device(device)

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = self._map_graph_optimization_level(
            optimization_level
        )

        self._session = ort.InferenceSession(
            str(model_info.model_path),
            sess_options=session_options,
            providers=self._providers,
            provider_options=self._provider_options,
        )

        self._input_name = self._session.get_inputs()[0].name

    def _resolve_device(self, device: str) -> tuple[str, list[str], list[dict[str, str]]]:
        normalized = str(device).upper()
        available = set(self._ort.get_available_providers())

        if normalized in {"CPU"}:
            return "CPU", ["CPUExecutionProvider"], [{}]

        if normalized in {"GPU", "CUDA", "AUTO"}:
            if "CUDAExecutionProvider" in available:
                return "CUDA", ["CUDAExecutionProvider", "CPUExecutionProvider"], [{}, {}]
            if normalized == "AUTO":
                return "CPU", ["CPUExecutionProvider"], [{}]
            raise RuntimeError(
                "CUDAExecutionProvider is not available in this environment. "
                "Install onnxruntime-gpu or use device='CPU'."
            )

        if normalized.startswith("CUDA:"):
            if "CUDAExecutionProvider" not in available:
                raise RuntimeError(
                    "CUDAExecutionProvider is not available in this environment. "
                    "Install onnxruntime-gpu or use device='CPU'."
                )
            try:
                device_id = int(normalized.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid CUDA device string: {device!r}. Expected format 'CUDA:<index>'."
                ) from exc
            return "CUDA", ["CUDAExecutionProvider", "CPUExecutionProvider"], [
                {"device_id": str(device_id)},
                {},
            ]

        raise ValueError(
            f"Unsupported ONNX device: {device!r}. Use CPU, GPU, AUTO, CUDA, or CUDA:<index>."
        )

    def _map_graph_optimization_level(self, level: int):
        ort = self._ort
        if level <= 0:
            return ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if level == 1:
            return ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        if level == 2:
            return ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        return ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def infer_tensor(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        outputs = self._session.run(None, {self._input_name: tensor})
        names = [o.name for o in self._session.get_outputs()]

        result: Dict[str, np.ndarray] = {}
        for idx, value in enumerate(outputs):
            name = names[idx] if idx < len(names) and names[idx] else f"output{idx}"
            result[name] = value
        return result

    def get_input_shape(self) -> Tuple[int, int]:
        shape = self._session.get_inputs()[0].shape
        if len(shape) < 4:
            raise RuntimeError(f"Unexpected ONNX input shape: {shape}")
        h = shape[2]
        w = shape[3]
        if not isinstance(h, int) or not isinstance(w, int):
            raise RuntimeError(
                f"Dynamic ONNX input shape is not supported for runtime preprocessing: {shape}"
            )
        return (h, w)

    def get_output_shapes(self) -> Dict[str, Tuple]:
        out: Dict[str, Tuple] = {}
        for idx, output in enumerate(self._session.get_outputs()):
            name = output.name if output.name else f"output{idx}"
            out[name] = tuple(output.shape)
        return out

    def get_num_outputs(self) -> int:
        return len(self._session.get_outputs())

    @property
    def device(self) -> str:
        return self._device

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info
