"""Prototype window analysis, not verified strike counting."""
from collections import Counter
from pathlib import Path
import json
import math
import warnings
import numpy as np
from config import NUM_FRAMES, TARGET_FPS, STRIDE, MODEL_PATH
from video_utils import rolling_windows, crop_actor
from tracker import load_tracks, tracked_samples
from predict import load_classifier, predict_frames
from fighter_identity import IDENTITY_VERSION, OBSERVED_STATUSES


def safe_frames(data, allow_raw_tracks=False):
    """Exclude all inferred/unknown/estimated stable assignments before cropping."""
    identity = data.get("identity")
    if identity is None:
        if not allow_raw_tracks:
            raise ValueError("Use the assign command and fighters.json first. "
                             "For manually verified raw tracks only, pass --allow-raw-tracks.")
        warnings.warn("Using raw tracker IDs: manually verify no ID switch in each window.",
                      RuntimeWarning)
        return data["frames"]
    if identity.get("version") != IDENTITY_VERSION:
        raise ValueError("Legacy fighter assignments lack current identity quality; re-run track and assign")
    status = data.get("identity_status")
    if not isinstance(status, list) or len(status) != len(data["frames"]):
        raise ValueError("Missing or incomplete fighter identity status; re-run assign")
    result = []
    for boxes, quality in zip(data["frames"], status):
        if not isinstance(quality, dict):
            raise ValueError("Invalid identity status; re-run assign")
        observed = {}
        for f, box in boxes.items():
            entry = quality.get(f)
            if not isinstance(entry, dict) or "status" not in entry:
                raise ValueError(f"Missing status for fighter {f}; re-run assign")
            if entry["status"] in OBSERVED_STATUSES:
                if entry.get("source_track_id") is None:
                    raise ValueError(f"Missing source track for fighter {f}; re-run assign")
                observed[f] = box
        result.append(observed)
    return result


def safe_tracking_data(data, allow_raw_tracks=False):
    return {**data, "frames": safe_frames(data, allow_raw_tracks)}


def fighter_window(window, track_id):
    """Return None rather than silently switching fighters or filling missing boxes."""
    track_id = str(track_id)
    if len(window) != NUM_FRAMES or any(track_id not in row[2] for row in window):
        return None
    return crop_actor(np.stack([row[1] for row in window]), [row[2][track_id] for row in window])


def export_clip(video, tracks, track_id, start_s, output, allow_raw_tracks=False):
    if not math.isfinite(start_s) or start_s < 0:
        raise ValueError("start must be non-negative")
    start = round(start_s * TARGET_FPS)
    data = safe_tracking_data(load_tracks(tracks, video), allow_raw_tracks)
    frames = []
    for row in tracked_samples(video, data):
        if start <= row[0] < start + NUM_FRAMES:
            frames.append(row)
        if len(frames) == NUM_FRAMES:
            break
    clip = fighter_window(frames, track_id)
    if clip is None:
        raise ValueError("Target lacks an observed identity for the entire window; choose a different window or review tracking")
    output = Path(output)
    if output.suffix != ".npy":
        raise ValueError("Export path must end in .npy")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, clip, allow_pickle=False)
    print(f"Exported fighter {track_id}, {start / TARGET_FPS:.2f}s -> {output}")
    return clip


def merge_windows(windows, stride=STRIDE):
    """Merge consecutive same-class positive windows per fighter.

    These are candidate action runs, not exact action boundaries.
    Two consecutive same-class strikes can merge into one run.
    Missing tracking and unknown/no_action terminate a run.
    """
    events, active = [], {}
    for row in windows:
        track = row["track_id"]
        label = row["prediction"]
        previous = active.get(track)
        if label in {"no_action", "unknown", "untracked"}:
            active.pop(track, None)
            continue
        if (previous is not None and previous["technique"] == label
                and row["start_frame"] == previous["last_window_start"] + stride):
            previous["end_frame"] = row["end_frame"]
            previous["last_window_start"] = row["start_frame"]
            previous["peak_confidence"] = max(previous["peak_confidence"], row["confidence"])
            previous["window_count"] += 1
        else:
            event = {"track_id": track, "technique": label,
                     "start_frame": row["start_frame"], "end_frame": row["end_frame"],
                     "last_window_start": row["start_frame"], "window_count": 1,
                     "peak_confidence": row["confidence"]}
            events.append(event)
            active[track] = event
    for event in events:
        event.pop("last_window_start")
        event["start_s"] = event["start_frame"] / TARGET_FPS
        event["end_s"] = event["end_frame"] / TARGET_FPS
    return events


def analyse_video(video, tracks, fighter_ids, output, model_path=MODEL_PATH, threshold=0.60,
                  allow_raw_tracks=False):
    if Path(output).resolve() in {Path(video).resolve(), Path(tracks).resolve(), Path(model_path).resolve()}:
        raise ValueError("Analysis output must not overwrite an input file")
    fighter_ids = [str(i) for i in fighter_ids]
    if len(set(fighter_ids)) != 2:
        raise ValueError("Select two distinct fighter IDs from the preview")
    data = safe_tracking_data(load_tracks(tracks, video), allow_raw_tracks)
    if any(i not in data["track_counts"] for i in fighter_ids):
        raise ValueError("A selected ID is not in the track data")
    classifier = load_classifier(model_path)
    if "no_action" not in classifier.classes_:
        raise ValueError("Continuous analysis needs a no_action class")
    windows = []
    stats = {i: Counter() for i in fighter_ids}
    for window in rolling_windows(tracked_samples(video, data), STRIDE):
        start = window[0][0]
        for track_id in fighter_ids:
            clip = fighter_window(window, track_id)
            stats[track_id]["total_windows"] += 1
            if clip is None:
                result = {"prediction": "untracked", "confidence": None}
                stats[track_id]["untracked_windows"] += 1
            else:
                result = predict_frames(classifier, clip, threshold)
                stats[track_id]["classified_windows"] += 1
            windows.append({"track_id": track_id, "start_frame": start,
                            "end_frame": start + NUM_FRAMES, **result})
        if start % (STRIDE * 25) == 0:
            print(f"Analysed windows through {start / TARGET_FPS:.2f}s", flush=True)
    events = merge_windows(windows)
    payload = {
        "video": str(video), "fps": TARGET_FPS, "window_frames": NUM_FRAMES,
        "stride_frames": STRIDE, "threshold": threshold,
        "identity_policy": "manual_raw_override" if data.get("identity") is None else "anchor_and_matched_only",
        "coverage": {i: dict(stats[i]) for i in fighter_ids},
        "candidate_events": events, "windows": windows,
        "warning": "Candidate windows only. Untracked includes unknown, inferred and interpolated identity frames. Review the A/B preview; appearance matches are not verified identities."
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2))
    print(f"Saved {len(events)} candidate action runs to {output}")
    return payload
