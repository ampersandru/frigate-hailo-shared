"""SCRFD decoding and five-point alignment for the pinned Hailo face models."""

import cv2
import numpy as np

from frigate.data_processing.common.face.detector import (
    MAX_LANDMARK_FIT_ERROR,
    landmark_fit_error,
)

ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def validate_image(image: np.ndarray) -> None:
    """Reject malformed images before any Hailo buffers are changed."""
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 2
        or max(image.shape[:2]) > 8192
    ):
        raise ValueError("Expected a nonempty uint8 HWC three-channel image")


def prepare_scrfd(
    bgr: np.ndarray, content_size: int = 640
) -> tuple[np.ndarray, tuple[int, int]]:
    """Preserve aspect ratio and pad bottom/right on the fixed 640px input."""
    validate_image(bgr)
    if content_size not in (320, 640):
        raise ValueError("Unsupported SCRFD content size")
    height, width = bgr.shape[:2]
    ratio = content_size / max(height, width)
    resized_height = max(1, int(height * ratio))
    resized_width = max(1, int(width * ratio))
    canvas = np.zeros((640, 640, 3), np.uint8)
    canvas[:resized_height, :resized_width] = cv2.cvtColor(
        cv2.resize(bgr, (resized_width, resized_height)), cv2.COLOR_BGR2RGB
    )
    return canvas, (resized_height, resized_width)


def restore_scrfd(
    faces: np.ndarray, image_shape: tuple[int, ...], resized_shape: tuple[int, int]
) -> np.ndarray:
    """Restore boxes and all landmarks, discarding detections wholly in padding."""
    faces = faces.copy()
    if not len(faces):
        return faces
    height, width = image_shape[:2]
    resized_height, resized_width = resized_shape
    faces[:, [0, 2, 5, 7, 9, 11, 13]] *= width / resized_width
    faces[:, [1, 3, 6, 8, 10, 12, 14]] *= height / resized_height
    faces[:, [0, 2]] = faces[:, [0, 2]].clip(0, width)
    faces[:, [1, 3]] = faces[:, [1, 3]].clip(0, height)
    return faces[(faces[:, 2] > faces[:, 0]) & (faces[:, 3] > faces[:, 1])]


def decode_scrfd(outputs: list[np.ndarray], threshold: float) -> np.ndarray:
    """Decode HWC bbox/score/landmark maps into x1,y1,x2,y2,score,10 points."""
    groups: dict[int, dict[int, np.ndarray]] = {}
    for output in outputs:
        if output.ndim != 3 or output.shape[0] != output.shape[1]:
            raise ValueError("Expected square HWC SCRFD maps")
        size, _, channels = output.shape
        group = groups.setdefault(size, {})
        if channels in group or channels not in (8, 2, 20):
            raise ValueError("Unexpected or duplicate SCRFD map")
        group[channels] = output
    if set(groups) != {80, 40, 20}:
        raise ValueError("Expected the pinned 640px SCRFD model")
    found = []
    for size in (80, 40, 20):
        group = groups[size]
        if set(group) != {8, 2, 20}:
            raise ValueError("Missing SCRFD output")
        stride = 640 // size
        scores = group[2].reshape(-1)
        indices = np.flatnonzero(scores >= threshold)
        distances = group[8].reshape(-1, 4)[indices] * stride
        landmarks = group[20].reshape(-1, 5, 2)[indices] * stride
        # Two anchors at each pixel, not two score classes.
        centers = np.stack(np.mgrid[:size, :size][::-1], axis=-1).reshape(-1, 2)
        centers = np.repeat(centers, 2, axis=0)[indices] * stride
        boxes = np.column_stack(
            (centers - distances[:, :2], centers + distances[:, 2:])
        )
        landmarks += centers[:, None, :]
        found.append(
            np.column_stack((boxes, scores[indices], landmarks.reshape(-1, 10)))
        )
    faces = np.concatenate(found).astype(np.float32)
    faces = faces[np.isfinite(faces).all(axis=1)]
    faces = faces[(faces[:, 2] > faces[:, 0]) & (faces[:, 3] > faces[:, 1])]
    if not len(faces):
        return np.empty((0, 15), np.float32)
    boxes = faces[:, :4].copy()
    boxes[:, 2:] -= boxes[:, :2]
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), faces[:, 4].tolist(), threshold, 0.4)
    return faces[np.asarray(keep, dtype=int).reshape(-1)]


def scrfd_landmark_error(landmarks: np.ndarray) -> float:
    """Score SCRFD points with the same plausibility gate as native face detection."""
    if landmarks.shape != (5, 2) or not np.isfinite(landmarks).all():
        return float("inf")
    if np.sum((landmarks - landmarks.mean(axis=0)) ** 2) < 1e-6:
        return float("inf")
    error = landmark_fit_error(tuple(map(tuple, landmarks)))
    return error if np.isfinite(error) else float("inf")


def select_scrfd_face(faces: np.ndarray) -> np.ndarray | None:
    """Choose the largest plausible face, skipping bad candidates first."""
    usable = [
        face
        for face in faces
        if scrfd_landmark_error(face[5:].reshape(5, 2)) <= MAX_LANDMARK_FIT_ERROR
    ]
    return (
        max(usable, key=lambda row: (row[2] - row[0]) * (row[3] - row[1]))
        if usable
        else None
    )


def align_scrfd(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Map ordered SCRFD landmarks to the standard ArcFace 112 template."""
    if landmarks.shape != (5, 2) or not np.isfinite(landmarks).all():
        raise ValueError("Expected five finite face landmarks")
    # Deterministic least-squares similarity transform, without random RANSAC.
    source = landmarks.astype(np.float64)
    target = ARCFACE_TEMPLATE.astype(np.float64)
    src_mean, dst_mean = source.mean(axis=0), target.mean(axis=0)
    src, dst = source - src_mean, target - dst_mean
    variance = np.sum(src * src) / 5
    if variance < 1e-6:
        raise ValueError("Degenerate face landmarks")
    u, singular, vt = np.linalg.svd(dst.T @ src / 5)
    correction = np.eye(2)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = np.sum(singular * np.diag(correction)) / variance
    matrix = np.column_stack((scale * rotation, dst_mean - scale * rotation @ src_mean))
    return cv2.warpAffine(image, matrix, (112, 112), flags=cv2.INTER_LINEAR)
