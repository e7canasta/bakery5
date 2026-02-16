from dataclasses import dataclass
from typing import Dict, Hashable, Optional, Tuple

import cv2
import numpy as np

from bakery_runtime_contracts.preprocess import PreprocessMetadata


def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """
    Resize image maintaining aspect ratio (letterbox).

    Coordinate spaces:
    - Input image: ORIGINAL/FULL-FRAME space (raw frame pixels)
    - Output image: MODEL_INPUT_SPACE (letterboxed image)

    Returns:
        img: Letterboxed image in MODEL_INPUT_SPACE
        ratio: Scale ratio from original -> model-input
        (dw, dh): Horizontal/vertical padding per side in model-input pixels
    """
    shape = img.shape[:2]  # current shape [height, width]

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )

    return img, r, (dw, dh)


def preprocess_with_metadata(
    img: np.ndarray,
    input_shape: Tuple[int, int],
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """
    Pre-process image for YOLO inference.

    Steps: letterbox → BGR→RGB → normalize [0,1] → HWC→CHW → add batch dim.
    Spatially, this transforms ORIGINAL/FULL-FRAME space into MODEL_INPUT_SPACE.

    Args:
        img: BGR Image (OpenCV)
        input_shape: (height, width) of model input

    Returns:
        (tensor [1,3,H,W], ratio, (pad_w, pad_h)):
        - tensor: image content in MODEL_INPUT_SPACE
        - ratio/pad_*: transform parameters for unscale in InferenceMetadata
    """
    img_resized, ratio, (dw, dh) = letterbox(img, new_shape=input_shape)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    img_chw = np.transpose(img_norm, (2, 0, 1))
    img_batch = np.expand_dims(img_chw, axis=0)
    return img_batch, ratio, (dw, dh)


@dataclass(frozen=True)
class PreprocessResult:
    """
    Immutable output of one preprocessing pass.

    Carries both the tensor and the typed metadata so they always travel
    together and can never get out of sync.

    Identity-based equality — two results computed from the same frame
    with the same shape may be the same object when shapes match
    (PreprocessCache reuses the reference), but are never compared by value.
    """

    tensor: np.ndarray                # [1, 3, H, W] float32
    metadata: PreprocessMetadata      # typed preprocessing metadata
    shape: Tuple[int, int]            # the input_shape this was computed for

    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)


@dataclass
class _StreamCacheEntry:
    frame_id: int = -1
    seg: Optional[PreprocessResult] = None
    pose: Optional[PreprocessResult] = None


class PreprocessCache:
    """
    Stream+frame keyed memoization for preprocessing.

    Default usage remains single-stream (`stream_id=0`).
    When both models share input shape, the same PreprocessResult object
    is returned for both — zero extra allocation, same tensor reference.
    """

    def __init__(self) -> None:
        self._entries: Dict[Hashable, _StreamCacheEntry] = {}

    def get_or_compute(
        self,
        frame: np.ndarray,
        frame_id: int,
        seg_shape: Tuple[int, int],
        pose_shape: Tuple[int, int],
        stream_id: Hashable = 0,
    ) -> Tuple[PreprocessResult, PreprocessResult]:
        """
        Return cached PreprocessResult pair or compute fresh results.

        If seg_shape == pose_shape, returns the same PreprocessResult
        object for both (same tensor reference — no copy).

        Args:
            frame: Input frame (BGR, OpenCV)
            frame_id: Current frame ID (used for invalidation)
            seg_shape: (H, W) for segmentation model input
            pose_shape: (H, W) for pose model input
            stream_id: Optional stream key for multi-stream pipelines

        Returns:
            (seg_result, pose_result) — may be the same object if shapes match
        """
        entry = self._entries.get(stream_id)
        if entry is None:
            entry = _StreamCacheEntry()
            self._entries[stream_id] = entry

        orig_h, orig_w = frame.shape[:2]

        if seg_shape == pose_shape:
            if (
                entry.frame_id != frame_id
                or entry.seg is None
                or entry.seg.shape != seg_shape
            ):
                entry.seg = self._compute(frame, seg_shape, orig_w, orig_h)
                entry.pose = entry.seg
                entry.frame_id = frame_id
            return entry.seg, entry.pose

        if (
            entry.frame_id != frame_id
            or entry.seg is None
            or entry.seg.shape != seg_shape
        ):
            entry.seg = self._compute(frame, seg_shape, orig_w, orig_h)
        if (
            entry.frame_id != frame_id
            or entry.pose is None
            or entry.pose.shape != pose_shape
        ):
            entry.pose = self._compute(frame, pose_shape, orig_w, orig_h)
        entry.frame_id = frame_id
        return entry.seg, entry.pose

    def get_or_compute_single(
        self,
        frame: np.ndarray,
        frame_id: int,
        shape: Tuple[int, int],
        stream_id: Hashable = 0,
    ) -> "PreprocessResult":
        """
        Return cached PreprocessResult for a single input shape.

        Convenience over get_or_compute for callers that operate on one shape
        at a time (e.g. NModelInference iterating stages grouped by input shape).

        Args:
            frame: Input frame (BGR, OpenCV)
            frame_id: Current frame ID
            shape: (H, W) for model input
            stream_id: Optional stream key for multi-stream pipelines

        Returns:
            PreprocessResult for the given shape
        """
        result, _ = self.get_or_compute(frame, frame_id, shape, shape, stream_id)
        return result

    def invalidate(self, stream_id: Optional[Hashable] = None) -> None:
        """
        Explicitly clear cache entries.

        Args:
            stream_id: If provided, clear only that stream.
                       If None, clear all streams.
        """
        if stream_id is None:
            self._entries.clear()
            return
        self._entries.pop(stream_id, None)

    @staticmethod
    def _compute(
        frame: np.ndarray,
        shape: Tuple[int, int],
        orig_w: int,
        orig_h: int,
    ) -> PreprocessResult:
        tensor, ratio, (pad_w, pad_h) = preprocess_with_metadata(frame, shape)
        metadata = PreprocessMetadata(
            ratio=ratio,
            pad_w=pad_w,
            pad_h=pad_h,
            orig_h=orig_h,
            orig_w=orig_w,
            input_shape=shape,
        )
        return PreprocessResult(tensor=tensor, metadata=metadata, shape=shape)
