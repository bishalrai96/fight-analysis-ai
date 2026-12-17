"""Track every detected person; a human chooses the two fighters."""
import json
import hashlib
import os
from uuid import uuid4
from tempfile import NamedTemporaryFile
from pathlib import Path
from collections import Counter
from config import (DETECTOR_MODEL, DETECTION_CONFIDENCE, REID_EVERY, TARGET_FPS,
                    TRACKER_CONFIG, REID_MODEL, REID_REVISION, OVERLAP_IOU)
from embedding_cache import file_hash
from video_utils import iter_frames
from appearance import appearance_path, describe, save_appearance
from reid import embed_people
from fighter_identity import iou

REGION_COLOURS = {"shorts": (255, 0, 255), "gloves": (0, 0, 255)}  # BGR


def atomic_json(path, data):
    content = json.dumps(data, allow_nan=False).encode("utf-8")
    atomic_bytes(path, content)
    return content


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(content)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def track_video(video_path, tracks_path, preview_path, detector=DETECTOR_MODEL):
    import cv2
    from ultralytics import YOLO

    video_path, tracks_path, preview_path = map(Path, (video_path, tracks_path, preview_path))
    sidecar = appearance_path(tracks_path)
    if len({p.resolve() for p in (video_path, tracks_path, preview_path, sidecar)}) != 4:
        raise ValueError("Video, tracks, preview and appearance output must be distinct")
    if not TRACKER_CONFIG.is_file():
        raise FileNotFoundError(f"Missing tracker configuration: {TRACKER_CONFIG}")
    tracks_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    source_hash = file_hash(video_path)
    model = YOLO(detector)
    counts = Counter()
    tracked_frames = []
    appearance = []  # (frame, track_id, descriptor) for fighter_identity.py
    writer = None
    try:
        for index, rgb in iter_frames(video_path):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if writer is None:
                h, w = bgr.shape[:2]
                writer = cv2.VideoWriter(
                    str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"), TARGET_FPS, (w, h)
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot write preview: {preview_path}")
            result = model.track(bgr, persist=True, tracker=str(TRACKER_CONFIG),
                                 classes=[0], conf=DETECTION_CONFIDENCE, verbose=False)[0]
            boxes = result.boxes
            people = {}
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxys = boxes.xyxy.cpu().tolist()
                # Pose keypoints (None when a plain detector is used)
                kps = getattr(result, "keypoints", None)
                kp_xy = kps.xy.cpu().numpy() if kps is not None else [None] * len(ids)
                kp_conf = (kps.conf.cpu().numpy() if kps is not None and kps.conf is not None
                           else [None] * len(ids))
                # Crowded crops can mix both fighters. Skip collecting appearance there.
                clean = [k for k, box in enumerate(xyxys)
                         if not any(iou(box, other) > OVERLAP_IOU
                                    for j, other in enumerate(xyxys) if j != k)]
                embeddings = {}
                if clean and index % REID_EVERY == 0:
                    vectors = embed_people(rgb, [xyxys[k] for k in clean])
                    if vectors is not None:
                        embeddings = dict(zip(clean, vectors))
                clean = set(clean)
                for k, (track_id, xyxy) in enumerate(zip(ids, xyxys)):
                    key = str(track_id)
                    people[key] = [float(v) for v in xyxy]
                    counts[key] += 1
                    descriptor, regions = ({}, {})
                    if k in clean:
                        descriptor, regions = describe(rgb, xyxy, kp_xy[k], kp_conf[k], embeddings.get(k))
                        if descriptor:
                            appearance.append((index, key, descriptor))
                    for part, rects in regions.items():
                        for rx1, ry1, rx2, ry2 in rects:
                            cv2.rectangle(bgr, (rx1, ry1), (rx2, ry2), REGION_COLOURS[part], 1)
                    x1, y1, x2, y2 = map(int, xyxy)
                    cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 220, 255), 2)
                    cv2.putText(bgr, f"ID {key}", (x1, max(18, y1-6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
            tracked_frames.append(people)
            cv2.putText(bgr, f"{index / TARGET_FPS:.2f}s", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            writer.write(bgr)
            if index % 250 == 0:
                print(f"Tracked {index / TARGET_FPS:.1f}s", flush=True)
    finally:
        if writer is not None:
            writer.release()

    if not tracked_frames:
        raise ValueError("Empty video")
    result = {"source_sha256": source_hash, "fps": TARGET_FPS, "detector": detector,
              "tracking_run_id": uuid4().hex, "tracker_config_sha256": file_hash(TRACKER_CONFIG),
              "detector_confidence": DETECTION_CONFIDENCE, "reid_model": REID_MODEL,
              "reid_revision": REID_REVISION, "reid_every": REID_EVERY,
              "appearance_overlap_iou": OVERLAP_IOU,
              "frame_count": len(tracked_frames), "track_counts": dict(counts), "frames": tracked_frames}
    content = json.dumps(result, allow_nan=False).encode("utf-8")
    # A new sidecar and an old JSON will fail validation if the process is interrupted.
    save_appearance(sidecar, source_hash, hashlib.sha256(content).hexdigest(), appearance)
    atomic_bytes(tracks_path, content)
    print(f"Tracks: {tracks_path}\nPreview: {preview_path}\nTrack ID frame counts: {dict(counts)}")
    return result


def load_tracks(path, video_path):
    data = json.loads(Path(path).read_text())
    if data["source_sha256"] != file_hash(video_path) or data["fps"] != TARGET_FPS:
        raise ValueError("Tracks do not match this video or resampling configuration")
    if len(data["frames"]) != data["frame_count"]:
        raise ValueError("Incomplete tracks file")
    return data


def tracked_samples(video_path, data):
    """Join saved tracking results to the same resampled source frames."""
    count = 0
    for i, frame in iter_frames(video_path):
        if i >= data["frame_count"]:
            raise ValueError("Video longer than saved tracks")
        yield i, frame, data["frames"][i]
        count += 1
    if count != data["frame_count"]:
        raise ValueError("Video shorter than saved tracks")
