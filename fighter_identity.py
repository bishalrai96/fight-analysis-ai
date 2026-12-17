"""Conservative offline association of raw tracker IDs to local fighter A/B.

Appearance matches are hypotheses, never verified identity. User-selected anchors
stay frozen. Ambiguous/conflicting segments remain unknown; overlap inheritance and
optional interpolation are explicitly marked and excluded from ML windows.
"""
import math
from pathlib import Path

import numpy as np

from appearance import (appearance_distance, appearance_path, load_appearance,
                        mean_descriptor, shared_weights)
from config import (
    IDENTITY_MAX_DISTANCE, IDENTITY_MIN_MARGIN, MIN_SHARED_WEIGHT,
    MAX_INTERP_GAP,
    OVERLAP_IOU,
    TARGET_FPS,
)

FIGHTERS = ("A", "B")
IDENTITY_VERSION = 3
OBSERVED_STATUSES = frozenset({"anchor", "matched"})


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# --- segmentation and assignment ---------------------------------------------

def _appearance_jump(seg, descriptor, max_distance):
    """True if this detection looks like a different person than the recent ones."""
    recent = seg["descriptors"][-10:]
    if not descriptor or not recent:
        return False
    reference = mean_descriptor(recent)
    weights = shared_weights(descriptor, reference)
    if sum(weights.values()) + 1e-9 < MIN_SHARED_WEIGHT:
        return False
    d = appearance_distance(descriptor, reference, weights)
    return d is not None and d > max_distance


def build_segments(frames, appearance, overlap_iou=OVERLAP_IOU,
                   max_distance=IDENTITY_MAX_DISTANCE):
    """Split each track at gaps, overlap boundaries and sudden appearance changes.

    The last case catches swaps where the detector saw the clinching fighters
    as one merged box, so no overlap between two boxes was ever visible.
    """
    segments, current = [], {}
    for i, people in enumerate(frames):
        ids = list(people)
        crowded = {
            t for t in ids
            if any(iou(people[t], people[o]) > overlap_iou for o in ids if o != t)
        }
        for t in ids:
            seg = current.get(t)
            state = t in crowded
            descriptor = appearance.get((i, t))
            if (seg is None or seg["end"] != i - 1 or seg["crowded"] != state
                    or (not state and _appearance_jump(seg, descriptor, max_distance))):
                seg = {"track_id": t, "start": i, "end": i, "crowded": state,
                       "descriptors": [], "label": None}
                segments.append(seg)
                current[t] = seg
            seg["end"] = i
            if descriptor and not state:
                seg["descriptors"].append(descriptor)
    for seg in segments:
        seg["descriptor"] = mean_descriptor(seg["descriptors"]) if seg["descriptors"] else None
        del seg["descriptors"]
    return segments


def _length(seg):
    return seg["end"] - seg["start"] + 1


def _free(occupied, seg):
    return all(seg["end"] < s or seg["start"] > e for s, e in occupied)


def _anchors(segments, track_a, track_b, at_frame=None):
    """Pick the segments the user meant by "ID a is A, ID b is B".

    A tracker ID can belong to different people before and after a swap, so
    the IDs are only meaningful at a particular moment: by default the first
    time both are visible and apart; with at_frame, the segments covering it.
    """
    usable = [s for s in segments if not s["crowded"] and s["descriptor"] is not None]
    seg_a = [s for s in usable if s["track_id"] == str(track_a)]
    seg_b = [s for s in usable if s["track_id"] == str(track_b)]
    pairs = [(x, y) for x in seg_a for y in seg_b
             if x["start"] <= y["end"] and y["start"] <= x["end"]]
    if at_frame is not None:
        pairs = [(x, y) for x, y in pairs
                 if max(x["start"], y["start"]) <= at_frame <= min(x["end"], y["end"])]
    if not pairs:
        where = f" at frame {at_frame}" if at_frame is not None else ""
        raise ValueError(
            f"IDs {track_a} and {track_b} are never both visible and apart{where}; "
            "pick IDs from a moment in the preview where both fighters are separate")
    return min(pairs, key=lambda p: max(p[0]["start"], p[1]["start"]))


def assign_segments(segments, anchor_a, anchor_b, max_distance=IDENTITY_MAX_DISTANCE,
                    at_frame=None, min_margin=IDENTITY_MIN_MARGIN, min_shared=MIN_SHARED_WEIGHT):
    """Use frozen anchor prototypes and reject ambiguous or conflicting candidates."""
    if not (0 <= max_distance <= 1 and 0 <= min_margin <= 1 and 0 < min_shared <= 1):
        raise ValueError("Identity thresholds must be bounded in [0, 1] with positive shared weight")
    if str(anchor_a) == str(anchor_b):
        raise ValueError("Fighter A and B must be different track IDs")
    first, second = _anchors(segments, anchor_a, anchor_b, at_frame)
    anchors = {"A": first, "B": second}
    prototypes = {f: anchors[f]["descriptor"] for f in FIGHTERS}
    occupied = {f: [] for f in FIGHTERS}

    for seg in segments:
        seg.update(label=None, status="unknown", reason="insufficient_appearance")
        for field in ("distance", "margin", "shared_weight"):
            seg.pop(field, None)
    for f, seg in anchors.items():
        seg.update(label=f, status="anchor", reason="user_selected_anchor")
        occupied[f].append((seg["start"], seg["end"]))

    candidates = []
    for seg in segments:
        if seg["label"] is not None:
            continue
        if seg["crowded"]:
            seg["reason"] = "overlap"
            continue
        # Use identical evidence for both comparisons; never compare incomparable distances.
        weights = shared_weights(seg["descriptor"], prototypes["A"], prototypes["B"])
        evidence = sum(weights.values())
        if evidence + 1e-9 < min_shared:
            continue
        distances = {f: appearance_distance(seg["descriptor"], prototypes[f], weights)
                     for f in FIGHTERS}
        if any(d is None for d in distances.values()):
            continue
        best, second = sorted(FIGHTERS, key=distances.get)
        d, margin = distances[best], distances[second] - distances[best]
        seg.update(distance=d, margin=margin, shared_weight=evidence)
        if d > max_distance:
            seg["reason"] = "appearance_too_distant"
        elif margin < min_margin or margin <= 0:
            seg["reason"] = "ambiguous_match"
        else:
            candidates.append((seg, best))

    # High-evidence, unambiguous matches first; never fall back to the other fighter.
    # Conflicting lower-ranked candidates are left unknown (anchors always have priority).
    candidates.sort(key=lambda pair: (pair[0]["margin"], pair[0]["shared_weight"],
                                       -pair[0]["distance"], _length(pair[0])), reverse=True)
    for seg, f in candidates:
        if not _free(occupied[f], seg):
            seg["reason"] = "identity_already_occupied"
            continue
        seg.update(label=f, status="matched", reason="appearance_match")
        occupied[f].append((seg["start"], seg["end"]))

    # A crowded segment inherits only when the SAME raw track is observed on both sides.
    by_track = {}
    for seg in segments:
        by_track.setdefault(seg["track_id"], []).append(seg)
    for chain in by_track.values():
        chain.sort(key=lambda s: s["start"])
        for k, seg in enumerate(chain):
            if not seg["crowded"] or k == 0 or k == len(chain)-1:
                continue
            before, after = chain[k-1], chain[k+1]
            if (before["end"] != seg["start"]-1 or after["start"] != seg["end"]+1
                    or before["status"] not in OBSERVED_STATUSES
                    or after["status"] not in OBSERVED_STATUSES
                    or before["label"] != after["label"]):
                continue
            f = before["label"]
            if _free(occupied[f], seg):
                seg.update(label=f, status="inferred_overlap", reason="matching_neighbours")
                occupied[f].append((seg["start"], seg["end"]))
    return segments


def fighter_frames(frames, segments, max_gap=MAX_INTERP_GAP):
    """Return boxes, interpolation counts, and per-frame identity provenance."""
    boxes = {f: [None] * len(frames) for f in FIGHTERS}
    qualities = [{f: {"status": "unknown", "source_track_id": None}
                  for f in FIGHTERS} for _ in frames]
    for seg in segments:
        f = seg["label"]
        if f is None:
            continue
        for i in range(seg["start"], seg["end"]+1):
            if boxes[f][i] is not None:
                raise ValueError("Conflicting assignments for a fighter in one frame")
            boxes[f][i] = frames[i][seg["track_id"]]
            qualities[i][f] = {"status": seg["status"], "source_track_id": seg["track_id"]}
            for field in ("distance", "margin", "shared_weight"):
                if field in seg:
                    qualities[i][f][field] = seg[field]

    interpolated = {f: 0 for f in FIGHTERS}
    if max_gap < 0:
        raise ValueError("max_gap cannot be negative")
    for f in FIGHTERS:
        series = boxes[f]
        known = [i for i, b in enumerate(series) if b is not None]
        for a, b in zip(known, known[1:]):
            gap = b-a-1
            # Interpolate only between observed matches; preview use only.
            if (0 < gap <= max_gap
                    and qualities[a][f]["status"] in OBSERVED_STATUSES
                    and qualities[b][f]["status"] in OBSERVED_STATUSES):
                start, end = np.asarray(series[a]), np.asarray(series[b])
                for i in range(a+1,b):
                    t = (i-a)/(b-a)
                    series[i] = [float(v) for v in start+(end-start)*t]
                    qualities[i][f] = {"status": "interpolated", "source_track_id": None}
                interpolated[f] += gap
    result = [{f: boxes[f][i] for f in FIGHTERS if boxes[f][i] is not None}
              for i in range(len(frames))]
    return result, interpolated, qualities


def assign_fighters(video_path, tracks_path, fighter_a, fighter_b, output_path,
                    preview_path=None, at_seconds=None):
    from tracker import load_tracks, atomic_json
    from embedding_cache import file_hash

    paths = [Path(video_path), Path(tracks_path), appearance_path(tracks_path), Path(output_path)]
    if preview_path is not None:
        paths.append(Path(preview_path))
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Input and output paths must be distinct")

    data = load_tracks(tracks_path, video_path)
    for track_id in (fighter_a, fighter_b):
        if str(track_id) not in data["track_counts"]:
            raise ValueError(f"Track ID {track_id} is not in {tracks_path}")
    if "tracking_run_id" not in data:
        raise ValueError("Legacy tracking data; re-run track using the updated code")
    source_tracks_hash = file_hash(tracks_path)
    appearance = load_appearance(appearance_path(tracks_path), data["source_sha256"], source_tracks_hash)
    if any(i < 0 or i >= len(data["frames"]) or track not in data["frames"][i]
           for i, track in appearance):
        raise ValueError("Appearance records do not match tracking frames")

    segments = build_segments(data["frames"], appearance)
    if at_seconds is not None and (not math.isfinite(at_seconds) or at_seconds < 0):
        raise ValueError("--at must be a finite, non-negative time")
    at_frame = None if at_seconds is None else round(at_seconds * TARGET_FPS)
    assign_segments(segments, fighter_a, fighter_b, at_frame=at_frame)
    anchor = {s["label"]: s for s in segments if s["status"] == "anchor"}
    anchor_frame = at_frame if at_frame is not None else max(anchor["A"]["start"], anchor["B"]["start"])
    frames, interpolated, quality = fighter_frames(data["frames"], segments)
    separation = appearance_distance(anchor["A"]["descriptor"], anchor["B"]["descriptor"])
    observed_counts = {f: sum(row[f]["status"] in OBSERVED_STATUSES for row in quality)
                       for f in FIGHTERS}
    counts = {f: sum(1 for row in frames if f in row) for f in FIGHTERS}
    total = len(frames)
    result = {
        "source_sha256": data["source_sha256"], "fps": data["fps"],
        "detector": data.get("detector"), "frame_count": total,
        "track_counts": counts, "frames": frames, "identity_status": quality,
        "identity": {
            "version": IDENTITY_VERSION,
            "source_tracks": str(tracks_path),
            "source_tracks_sha256": source_tracks_hash,
            "tracking_run_id": data["tracking_run_id"],
            "anchor_frame": anchor_frame,
            "anchor_seconds": anchor_frame / TARGET_FPS,
            "observed_frame_counts": observed_counts,
            "thresholds": {"max_distance": IDENTITY_MAX_DISTANCE, "min_margin": IDENTITY_MIN_MARGIN,
                           "min_shared_weight": MIN_SHARED_WEIGHT, "max_interp_gap": MAX_INTERP_GAP,
                           "overlap_iou": OVERLAP_IOU},
            "segments": [{k: v for k, v in seg.items() if k != "descriptor"} for seg in segments],
            "anchors": {"A": str(fighter_a), "B": str(fighter_b)},
            "tracker_ids": {
                f: sorted({s["track_id"] for s in segments if s["label"] == f}, key=int)
                for f in FIGHTERS
            },
            "unassigned_overlap_segments": sum(
                1 for s in segments if s["crowded"] and s["label"] is None),
            "interpolated_frames": interpolated,
            "appearance_separation": separation,
        },
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output_path, result)

    if separation is None or sum(shared_weights(anchor["A"]["descriptor"], anchor["B"]["descriptor"]).values()) + 1e-9 < MIN_SHARED_WEIGHT:
        print("Warning: insufficient shared appearance evidence between anchors; choose a clearer moment")
    if separation is not None:
        print(f"Appearance difference between A and B: {separation:.2f} (0 = identical)")
        if separation < 0.25:
            print("Warning: the fighters look alike to the model; check the fighter preview closely")
    print(f"Identities anchored at {anchor_frame / TARGET_FPS:.2f}s: "
          f"ID {fighter_a} = A, ID {fighter_b} = B (check this in the preview)")
    for f in FIGHTERS:
        print(f"Fighter {f}: observed assignment coverage {observed_counts[f] / total:.1%}, "
              f"including inferred/estimated boxes {counts[f] / total:.1%} "
              f"(tracker IDs {result['identity']['tracker_ids'][f]}, "
              f"{interpolated[f]} frames interpolated)")
    print(f"Saved {output_path}. Analyse with: --tracks {output_path} --fighters A B")

    if preview_path is not None:
        write_preview(video_path, frames, preview_path, quality)
    return result


def write_preview(video_path, frames, preview_path, quality):
    import cv2
    from video_utils import iter_frames

    colours = {"A": (40, 40, 230), "B": (230, 120, 30)}  # BGR: red, blue
    writer = None
    try:
        for i, rgb in iter_frames(video_path):
            if i >= len(frames):
                break
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if writer is None:
                h, w = bgr.shape[:2]
                Path(preview_path).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         TARGET_FPS, (w, h))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot write preview: {preview_path}")
            for f, box in frames[i].items():
                x1, y1, x2, y2 = map(int, box)
                status = quality[i][f]["status"]
                colour = colours[f] if status in OBSERVED_STATUSES else (0, 200, 255)
                cv2.rectangle(bgr, (x1, y1), (x2, y2), colour, 3)
                cv2.putText(bgr, f"Fighter {f} [{status}]", (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
            cv2.putText(bgr, f"{i / TARGET_FPS:.2f}s", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            writer.write(bgr)
    finally:
        if writer is not None:
            writer.release()
    print(f"Fighter preview: {preview_path}")
