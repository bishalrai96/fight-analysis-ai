"""What a fighter looks like: shorts, gloves and a learned embedding.

A descriptor is a dict {part: vector}. Parts that are not visible in a frame
(e.g. a glove hidden behind the body) are simply absent, and distances are
computed over the parts both descriptors share, weighted by PART_WEIGHTS.

Regions come from pose keypoints (COCO order) when available, so "shorts"
really is the hip/thigh area and "gloves" the area just past the wrists.
Without keypoints only a box-based shorts estimate (plus the embedding) is used.
"""
from pathlib import Path
import os
from tempfile import NamedTemporaryFile

import numpy as np

from config import KEYPOINT_MIN_CONF, PART_WEIGHTS

APPEARANCE_VERSION = 3
HIST_PARTS = ("shorts", "gloves")
EMBEDDING_PARTS = ("reid",)
PARTS = HIST_PARTS + EMBEDDING_PARTS
HIST_BINS = (8, 4, 4)  # H, S, V
MIN_PIXELS = 16

# COCO keypoint indices
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE = 11, 12, 13, 14


# --- regions -------------------------------------------------------------------

def _square(center, half, shape):
    h, w = shape[:2]
    half = max(2.0, float(half))
    x, y = center
    rect = (int(max(0, x - half)), int(max(0, y - half)),
            int(min(w, x + half)), int(min(h, y + half)))
    return rect if rect[2] > rect[0] and rect[3] > rect[1] else None


def body_regions(box, keypoints, keypoint_conf, shape, min_conf=KEYPOINT_MIN_CONF):
    """Return {part: [rects]} for shorts and gloves."""
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    regions = {part: [] for part in HIST_PARTS}

    def ok(i):
        return (keypoints is not None and keypoint_conf is not None
                and i < len(keypoints) and i < len(keypoint_conf)
                and keypoint_conf[i] >= min_conf and np.isfinite(keypoints[i]).all()
                and np.any(keypoints[i] != 0))

    def point(i):
        return np.asarray(keypoints[i], dtype=float)

    # Shorts: from the hips down to about mid-thigh.
    if ok(L_HIP) and ok(R_HIP):
        hips = np.stack([point(L_HIP), point(R_HIP)])
        hip_y = hips[:, 1].mean()
        thigh = (np.mean([point(i)[1] for i in (L_KNEE, R_KNEE) if ok(i)]) - hip_y
                 if ok(L_KNEE) or ok(R_KNEE) else 0.25 * bh)
        thigh = max(thigh, 0.1 * bh)
        pad = max(0.3 * abs(hips[0, 0] - hips[1, 0]), 0.08 * bw)
        rect = (int(max(0, hips[:, 0].min() - pad)), int(max(0, hip_y - 0.15 * thigh)),
                int(min(w, hips[:, 0].max() + pad)), int(min(h, hip_y + 0.5 * thigh)))
        if rect[2] > rect[0] and rect[3] > rect[1]:
            regions["shorts"].append(rect)
    elif keypoints is None:
        # No pose model: rough box-based estimate.
        rect = (int(max(0, x1 + 0.25 * bw)), int(max(0, y1 + 0.45 * bh)),
                int(min(w, x2 - 0.25 * bw)), int(min(h, y1 + 0.65 * bh)))
        if rect[2] > rect[0] and rect[3] > rect[1]:
            regions["shorts"].append(rect)

    # Gloves: just beyond each wrist, along the forearm direction.
    for elbow, wrist in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
        if not ok(wrist):
            continue
        if ok(elbow):
            forearm = point(wrist) - point(elbow)
            center = point(wrist) + 0.35 * forearm
            half = 0.45 * np.linalg.norm(forearm)
        else:
            center, half = point(wrist), 0.06 * bh
        rect = _square(center, half, shape)
        if rect:
            regions["gloves"].append(rect)

    return regions


def region_histogram(rgb, rects):
    """Normalised HSV histogram over all pixels of the given rects, or None."""
    import cv2

    pixels = [rgb[y1:y2, x1:x2].reshape(-1, 3) for x1, y1, x2, y2 in rects]
    pixels = np.concatenate(pixels) if pixels else np.zeros((0, 3), np.uint8)
    if len(pixels) < MIN_PIXELS:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(pixels[None]), cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(HIST_BINS),
                        [0, 180, 0, 256, 0, 256]).flatten()
    total = hist.sum()
    return (hist / total).astype(np.float32) if total > 0 else None


def describe(rgb, box, keypoints=None, keypoint_conf=None, embedding=None):
    """Full descriptor for one detected person. Returns (descriptor, regions)."""
    regions = body_regions(box, keypoints, keypoint_conf, rgb.shape)
    descriptor = {}
    for part in HIST_PARTS:
        hist = region_histogram(rgb, regions[part])
        if hist is not None:
            descriptor[part] = hist
    if embedding is not None:
        vector = normalise_vector("reid", embedding)
        if vector is not None:
            descriptor["reid"] = vector
    return descriptor, regions


# --- comparing -------------------------------------------------------------------

def normalise_vector(part, vector):
    """Ignore invalid/all-zero vectors, normalise valid histograms and embeddings."""
    v = np.asarray(vector, dtype=np.float32)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        return None
    if part in EMBEDDING_PARTS:
        norm = np.linalg.norm(v)
    else:
        if np.any(v < 0):
            return None
        norm = v.sum()
    return v / norm if norm > 0 else None


def part_distance(part, p, q):
    """0 = identical, 1 = unrelated; invalid or incompatible vectors return None."""
    p, q = normalise_vector(part, p), normalise_vector(part, q)
    if p is None or q is None or p.shape != q.shape:
        return None
    if part in EMBEDDING_PARTS:
        return float(np.clip(1.0 - np.dot(p, q), 0.0, 1.0))
    coefficient = float(np.sum(np.sqrt(p * q)))
    return float(np.sqrt(max(0.0, 1.0 - min(1.0, coefficient))))


def shared_weights(*descriptors, weights=None):
    """Only compare cues present and valid in every supplied descriptor."""
    weights = PART_WEIGHTS if weights is None else weights
    if not descriptors or any(not d for d in descriptors):
        return {}
    result = {}
    for part, weight in weights.items():
        if weight <= 0 or any(part not in d for d in descriptors):
            continue
        vectors = [normalise_vector(part, d[part]) for d in descriptors]
        if any(v is None for v in vectors) or len({v.shape for v in vectors}) != 1:
            continue
        result[part] = float(weight)
    return result


def appearance_distance(p, q, weights=None):
    weights = shared_weights(p, q, weights=weights)
    if not weights:
        return None
    return sum(w * part_distance(part, p[part], q[part])
               for part, w in weights.items()) / sum(weights.values())


def mean_descriptor(descriptors, weights=None):
    descriptors = list(descriptors)
    weights = np.ones(len(descriptors)) if weights is None else np.asarray(weights, float)
    result = {}
    for part in PARTS:
        values = [(normalise_vector(part, d[part]), wt)
                  for d, wt in zip(descriptors, weights) if d and part in d and wt > 0]
        values = [(v, wt) for v, wt in values if v is not None]
        if not values:
            continue
        mean = np.average([v for v, _ in values], axis=0, weights=[wt for _, wt in values])
        value = normalise_vector(part, mean)
        if value is not None:
            result[part] = value
    return result or None


# --- storage ---------------------------------------------------------------------

def appearance_path(tracks_path):
    tracks_path = Path(tracks_path)
    return tracks_path.with_name(tracks_path.stem + ".appearance.npz")


def save_appearance(path, source_hash, tracks_hash, records):
    """records: list of (frame_index, track_id, descriptor dict)."""
    arrays = {
        "version": np.array(APPEARANCE_VERSION),
        "source_sha256": np.array(source_hash),
        "tracks_sha256": np.array(tracks_hash),
        "frames": np.array([r[0] for r in records], dtype=np.int32),
        "tracks": np.array([int(r[1]) for r in records], dtype=np.int64),
    }
    for part in PARTS:
        present = [part in r[2] for r in records]
        size = next((len(r[2][part]) for r in records if part in r[2]), 0)
        values = np.zeros((len(records), size), np.float16)
        for k, r in enumerate(records):
            if part in r[2]:
                values[k] = r[2][part]
        arrays[part] = values
        arrays[f"{part}_present"] = np.array(present, dtype=bool)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
            temp = Path(file.name)
            np.savez_compressed(file, **arrays)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_appearance(path, source_hash, tracks_hash):
    with np.load(path, allow_pickle=False) as data:
        if "version" not in data or int(data["version"]) != APPEARANCE_VERSION:
            raise ValueError(f"{path} was made by an older version; re-run the track command")
        if str(data["source_sha256"]) != source_hash:
            raise ValueError("Appearance file does not match this video; re-run track")
        if "tracks_sha256" not in data or str(data["tracks_sha256"]) != tracks_hash:
            raise ValueError("Appearance file belongs to a different tracking run; re-run track")
        parts = {part: (data[part].astype(np.float32), data[f"{part}_present"]) for part in PARTS}
        result = {}
        for k, (frame, track) in enumerate(zip(data["frames"], data["tracks"])):
            descriptor = {}
            for part, (values, present) in parts.items():
                if present[k]:
                    vector = normalise_vector(part, values[k])
                    if vector is not None:
                        descriptor[part] = vector
            if descriptor:
                result[(int(frame), str(track))] = descriptor
        return result
