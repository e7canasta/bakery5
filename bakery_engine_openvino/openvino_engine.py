"""OpenVINO-specific engine adapter implementing InferenceBackend."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from bakery_catalog.model_info import ModelInfo


class OpenVINOEngine:
    """OpenVINO inference engine adapter for Intel CPU/iGPU targets."""

    def __init__(self, model_info: ModelInfo, device: str = "GPU"):
        if not model_info.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_info.model_path}")

        try:
            import openvino as ov
        except ImportError as exc:
            raise RuntimeError(
                "openvino is not installed. Install bakery-engine-openvino to use OpenVINOEngine."
            ) from exc

        self._ov = ov
        self._model_info = model_info
        self._core = ov.Core()
        self._compiled_model = None
        self._active_device: str = ""

        self._compile(device)

    def _compile(self, target_device: str) -> None:
        model = self._core.read_model(str(self._model_info.model_path))
        available_devices = self._core.available_devices

        if target_device == "GPU" and "GPU" in available_devices:
            try:
                self._compiled_model = self._core.compile_model(model, "GPU")
                self._active_device = "GPU"
                return
            except RuntimeError:
                pass

        self._compiled_model = self._core.compile_model(model, "CPU")
        self._active_device = "CPU"

    def infer_tensor(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        result = self._compiled_model([tensor])

        outputs: Dict[str, np.ndarray] = {}
        for idx, output_layer in enumerate(self._compiled_model.outputs):
            try:
                output_name = output_layer.get_any_name()
            except RuntimeError:
                output_name = f"output{idx}"
            outputs[output_name] = result[output_layer]

        return outputs

    def get_input_shape(self) -> Tuple[int, int]:
        input_layer = self._compiled_model.input(0)
        _, _, h, w = input_layer.shape
        return (h, w)

    def get_output_shapes(self) -> Dict[str, Tuple]:
        shapes = {}
        for idx, output in enumerate(self._compiled_model.outputs):
            try:
                name = output.get_any_name()
            except RuntimeError:
                name = f"output{idx}"
            shapes[name] = tuple(output.shape)
        return shapes

    def get_num_outputs(self) -> int:
        return len(self._compiled_model.outputs)

    @property
    def device(self) -> str:
        return self._active_device

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info
