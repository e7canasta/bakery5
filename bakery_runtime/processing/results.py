"""
YOLO postprocessing for OpenVINO inference.

Extracted from run_lens.py - handles postprocessing of YOLO segmentation and
pose outputs including NMS, mask generation, and keypoint parsing.
"""

import logging
import cv2
import numpy as np
from typing import Tuple
from bakery_runtime.processing.geometry import xywh2xyxy, nms

logger = logging.getLogger(__name__)


def process_mask(
    protos: np.ndarray,
    mask_coef: np.ndarray,
    box: np.ndarray,
    input_shape: Tuple[int, int],
    upsample: bool = True,
) -> np.ndarray:
    """
    Generate segmentation mask from prototypes and coefficients.

    Process:
    1. Matrix multiplication: prototypes @ coefficients
    2. Sigmoid activation to [0, 1]
    3. Upsample to input resolution
    4. Crop to bounding box

    Args:
        protos: Mask prototypes [mask_dim, mask_h, mask_w] (e.g., [32, 80, 80])
        mask_coef: Mask coefficients [mask_dim] (e.g., [32])
        box: Bounding box [x1, y1, x2, y2] in input coordinates
        input_shape: (height, width) of model input
        upsample: If True, upsample mask to input_shape

    Returns:
        Binary mask [H, W] in range [0, 1], in **MODEL_INPUT_SPACE**.

    Example:
        >>> protos = np.random.randn(32, 80, 80)
        >>> coef = np.random.randn(32)
        >>> bbox = np.array([100, 100, 200, 200])
        >>> mask = process_mask(protos, coef, bbox, (640, 640))
        >>> mask.shape
        (640, 640)
        >>> 0 <= mask.max() <= 1
        True
    """
    # Step 1: Matrix multiplication [mask_dim] @ [mask_dim, mask_h, mask_w] -> [mask_h, mask_w]
    mask = np.einsum("i,ijk->jk", mask_coef, protos)

    # Step 2: Sigmoid activation to [0, 1]
    mask = 1 / (1 + np.exp(-mask))

    # Step 3: Upsample to input shape if needed
    if upsample:
        mask = cv2.resize(
            mask, (input_shape[1], input_shape[0]), interpolation=cv2.INTER_LINEAR
        )

    # Step 4: Crop mask to bounding box
    x1, y1, x2, y2 = box.astype(int)
    # Clamp coordinates to valid range
    x1 = max(0, min(x1, mask.shape[1] - 1))
    y1 = max(0, min(y1, mask.shape[0] - 1))
    x2 = max(0, min(x2, mask.shape[1]))
    y2 = max(0, min(y2, mask.shape[0]))

    # Create empty mask and fill only bbox region
    mask_bbox = np.zeros_like(mask)
    if x2 > x1 and y2 > y1:
        mask_bbox[y1:y2, x1:x2] = mask[y1:y2, x1:x2]

    return mask_bbox


def postprocess_segmentation(
    output_boxes: np.ndarray,
    output_masks: np.ndarray,
    input_shape: Tuple[int, int],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Postprocess YOLO segmentation output.

    Pipeline:
    1. Parse boxes, class scores, mask coefficients
    2. Filter by confidence threshold
    3. Convert boxes from xywh to xyxy
    4. Apply NMS (Non-Maximum Suppression)
    5. Generate masks from prototypes

    Note: Class-level and per-class confidence filtering is handled
    by FilterPolicy in the pipeline layer.

    Args:
        output_boxes: Detection output [batch, 4 + num_classes + mask_dim, num_anchors]
        output_masks: Mask prototypes [batch, mask_dim, mask_h, mask_w]
        input_shape: (height, width) of model input
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        verbose: Print debug information

    Returns:
        Tuple with arrays in **MODEL_INPUT_SPACE** (letterboxed tensor coordinates).
        Use ``InferenceMetadata.unscale_boxes()`` to convert to ORIGINAL_SPACE.

        - boxes: [N, 4] in format [x1, y1, x2, y2]
        - scores: [N] confidence scores
        - class_ids: [N] class identifiers
        - masks: [N, H, W] binary masks

    Raises:
        ValueError: If output tensor dimensions are invalid or incompatible.

    Example:
        >>> output_boxes = np.random.rand(1, 116, 2100)
        >>> output_masks = np.random.rand(1, 32, 80, 80)
        >>> boxes, scores, class_ids, masks = postprocess_segmentation(
        ...     output_boxes, output_masks, (640, 640)
        ... )
    """
    if output_masks.ndim != 4:
        raise ValueError(
            "output_masks must have 4 dimensions [batch, mask_dim, h, w], "
            f"got shape: {output_masks.shape}"
        )
    if output_boxes.ndim != 3:
        raise ValueError(
            "output_boxes must have 3 dimensions [batch, channels, anchors], "
            f"got shape: {output_boxes.shape}"
        )

    # Derive dimensions directly from model outputs.
    mask_dim = output_masks.shape[1]

    # Normalize output_boxes to [anchors, channels].
    squeezed_boxes = output_boxes.squeeze(0)  # Remove batch dimension.
    axis0_classes = squeezed_boxes.shape[0] - 4 - mask_dim
    axis1_classes = squeezed_boxes.shape[1] - 4 - mask_dim

    if axis0_classes > 0 and axis1_classes <= 0:
        output_boxes = squeezed_boxes.T
    elif axis1_classes > 0 and axis0_classes <= 0:
        output_boxes = squeezed_boxes
    elif axis0_classes > 0 and axis1_classes > 0:
        # Ambiguous orientation: choose the smaller dimension as channel axis.
        output_boxes = (
            squeezed_boxes.T
            if squeezed_boxes.shape[0] <= squeezed_boxes.shape[1]
            else squeezed_boxes
        )
    else:
        raise ValueError(
            "Incompatible segmentation output shapes: could not infer channel axis "
            f"from output_boxes={output_boxes.shape} and output_masks={output_masks.shape}."
        )

    total_channels = output_boxes.shape[1]
    num_classes = total_channels - 4 - mask_dim
    if num_classes <= 0:
        raise ValueError(
            "Incompatible segmentation output shapes: "
            f"output_boxes has {total_channels} channels and output_masks "
            f"has mask_dim={mask_dim}, yielding num_classes={num_classes}. "
            "Expected num_classes > 0."
        )

    if verbose:
        logger.debug(
            "[postprocess_segmentation] Derived num_classes=%d, mask_dim=%d",
            num_classes,
            mask_dim,
        )

    # Extract components
    boxes = output_boxes[:, :4]  # Box coordinates [x, y, w, h]
    class_scores = output_boxes[:, 4 : 4 + num_classes]
    mask_coefs = output_boxes[:, 4 + num_classes :]
    if mask_coefs.shape[1] != mask_dim:
        raise ValueError(
            "Incompatible segmentation output shapes: "
            f"mask coefficients dim={mask_coefs.shape[1]} but mask_dim={mask_dim}."
        )

    # Get class IDs and scores
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(class_ids)), class_ids]

    # Filter by confidence threshold
    mask = scores > conf_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]
    mask_coefs = mask_coefs[mask]

    # Early return if no detections
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    # Convert boxes from xywh to xyxy
    boxes = xywh2xyxy(boxes)

    # Apply NMS
    indices = nms(boxes, scores, iou_threshold)
    boxes = boxes[indices]
    scores = scores[indices]
    class_ids = class_ids[indices]
    mask_coefs = mask_coefs[indices]

    # Generate masks
    output_masks = output_masks.squeeze(0)  # [1, 32, 80, 80] -> [32, 80, 80]

    # Verify mask dimensions match
    if len(mask_coefs) > 0:
        if mask_coefs.shape[1] != output_masks.shape[0]:
            raise ValueError(
                "Incompatible segmentation output shapes: "
                f"mask_coefs={mask_coefs.shape}, output_masks={output_masks.shape}"
            )

    # Generate mask for each detection
    masks = []
    for box, coef in zip(boxes, mask_coefs):
        mask = process_mask(output_masks, coef, box, input_shape, upsample=True)
        masks.append(mask)

    masks = np.array(masks) if masks else np.array([])

    return boxes, scores, class_ids, masks


def postprocess_pose(
    output_data: np.ndarray,
    input_shape: Tuple[int, int],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Postprocess YOLO pose output.

    Pipeline:
    1. Parse boxes, person confidence, keypoints
    2. Filter by confidence threshold
    3. Convert boxes from xywh to xyxy
    4. Apply NMS
    5. Return structured keypoints [N, 17, 3]

    Args:
        output_data: Pose output [1, num_classes + 4 + num_keypoints*3, num_anchors]
                     E.g., [1, 56, 2100] = [1, 1 + 4 + 17*3, 2100] for COCO pose
        input_shape: (height, width) of model input
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS

    Returns:
        Tuple with arrays in **MODEL_INPUT_SPACE** (letterboxed tensor coordinates).
        Use ``InferenceMetadata.unscale_keypoints()`` / ``unscale_boxes()`` to
        convert to ORIGINAL_SPACE.

        - boxes: [N, 4] in format [x1, y1, x2, y2]
        - scores: [N] person confidence scores
        - class_ids: [N] class identifiers (always 0 for person)
        - keypoints: [N, num_keypoints, 3] (x, y, confidence)

    Example:
        >>> output_data = np.random.rand(1, 56, 2100)
        >>> boxes, scores, class_ids, keypoints = postprocess_pose(
        ...     output_data, (640, 640)
        ... )
        >>> keypoints.shape[-2:]  # Should be (17, 3)
        (17, 3)
    """
    # Parse output: [1, 56, 2100] -> [2100, 56]
    output_data = output_data.squeeze(0)

    # If features dimension is first, transpose
    if output_data.shape[0] < output_data.shape[1]:
        output_data = output_data.T  # [56, 2100] -> [2100, 56]

    # Extract components
    # For COCO pose: 56 = 4 (box) + 1 (class score) + 51 (17 keypoints * 3)
    boxes = output_data[:, :4]  # Box coordinates [x, y, w, h]
    scores = output_data[:, 4]  # Person confidence

    # Keypoints: 17 points × 3 values (x, y, confidence)
    num_keypoints = 17
    keypoints_data = output_data[:, 5 : 5 + num_keypoints * 3]
    keypoints = keypoints_data.reshape(-1, num_keypoints, 3)

    # Filter by confidence threshold
    mask = scores > conf_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    keypoints = keypoints[mask]

    # Early return if no detections
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    # Convert boxes from xywh to xyxy
    boxes = xywh2xyxy(boxes)

    # Apply NMS
    indices = nms(boxes, scores, iou_threshold)
    boxes = boxes[indices]
    scores = scores[indices]
    keypoints = keypoints[indices]

    # Class ID is always 0 (person) for pose
    class_ids = np.zeros(len(boxes), dtype=int)

    return boxes, scores, class_ids, keypoints
