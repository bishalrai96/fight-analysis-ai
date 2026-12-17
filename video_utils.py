"""Use one fixed time scale for training, tracking and inference."""
import math
from pathlib import Path
from collections import deque

import numpy as np
from config import NUM_FRAMES, TARGET_FPS, IMAGE_SIZE, CROP_MARGIN


def iter_frames(path):
    """Yield (resampled frame index, RGB frame). Constant-frame-rate inputs only."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video FPS: {fps}")
        source_index = 0
        output_index = 0
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # Select the source frame covering each target timestamp.
            while output_index / TARGET_FPS < (source_index + 1) / fps - 1e-9:
                yield output_index, rgb
                output_index += 1
            source_index += 1
    finally:
        capture.release()


def square_resize(frame):
    """Preserve aspect ratio using black padding, then resize."""
    import cv2

    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Empty crop")
    scale = IMAGE_SIZE / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    x, y = (IMAGE_SIZE - nw) // 2, (IMAGE_SIZE - nh) // 2
    out[y:y + nh, x:x + nw] = resized
    return out


def validate_frames(frames):
    array = np.asarray(frames)
    if array.ndim != 4 or array.shape[0] != NUM_FRAMES or array.shape[-1] != 3 or array.dtype != np.uint8:
        raise ValueError(f"Expected {NUM_FRAMES} RGB uint8 frames, got {array.shape}, {array.dtype}")
    return array


def prepare_frames(frames):
    return np.stack([square_resize(frame) for frame in validate_frames(frames)])


def union_box(boxes, width, height, margin=CROP_MARGIN):
    """A stable crop around the target over the complete window."""
    boxes = np.asarray(boxes, dtype=float)
    if boxes.shape != (NUM_FRAMES, 4) or not np.isfinite(boxes).all():
        raise ValueError("Invalid or incomplete actor track")
    if np.any(boxes[:, 2] <= boxes[:, 0]) or np.any(boxes[:, 3] <= boxes[:, 1]):
        raise ValueError("Invalid bounding box")
    x1, y1 = boxes[:, :2].min(axis=0)
    x2, y2 = boxes[:, 2:].max(axis=0)
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(0, math.floor(x1-dx)), max(0, math.floor(y1-dy))
    x2, y2 = min(width, math.ceil(x2+dx)), min(height, math.ceil(y2+dy))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Actor outside image")
    return x1, y1, x2, y2


def crop_actor(frames, boxes):
    frames = validate_frames(frames)
    h, w = frames.shape[1:3]
    x1, y1, x2, y2 = union_box(boxes, w, h)
    return prepare_frames(frames[:, y1:y2, x1:x2])


def load_video(path):
    """Read a centred fixed-duration window from an action-centred labelled clip.

    Long clips must be trimmed around the intended action by the user.
    Short clips are rejected rather than changing their time scale.
    """
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return validate_frames(np.load(path, allow_pickle=False))
    count = sum(1 for _ in iter_frames(path))
    if count < NUM_FRAMES:
        raise ValueError(f"{path}: need at least {NUM_FRAMES / TARGET_FPS:.2f}s of footage")
    start = (count - NUM_FRAMES) // 2
    frames = []
    for i, frame in iter_frames(path):
        if start <= i < start + NUM_FRAMES:
            frames.append(frame)
        if len(frames) == NUM_FRAMES:
            break
    return validate_frames(frames)


def rolling_windows(samples, stride):
    """Yield overlapping windows of (index, RGB, track boxes)."""
    if stride < 1:
        raise ValueError("stride must be positive")
    buffer = deque(maxlen=NUM_FRAMES)
    for sample in samples:
        if buffer and sample[0] != buffer[-1][0] + 1:
            buffer.clear()
        buffer.append(sample)
        if len(buffer) == NUM_FRAMES and buffer[0][0] % stride == 0:
            yield list(buffer)
