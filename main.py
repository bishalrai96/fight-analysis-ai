"""CLI for tracking, exporting labelled windows, and full-video analysis."""
import argparse
from pathlib import Path
from config import MODEL_PATH, DETECTOR_MODEL
from tracker import track_video
from analysis import export_clip, analyse_video
from fighter_identity import assign_fighters


def main():
    parser = argparse.ArgumentParser(description="Muay Thai fighter analysis prototype")
    commands = parser.add_subparsers(dest="command", required=True)
    track = commands.add_parser("track", help="Generate a track ID preview and JSON")
    track.add_argument("video", type=Path)
    track.add_argument("--tracks", type=Path, required=True)
    track.add_argument("--preview", type=Path, required=True)
    track.add_argument("--detector", default=DETECTOR_MODEL)

    assign = commands.add_parser(
        "assign", help="Join broken/swapped tracker IDs into stable fighters A and B")
    assign.add_argument("video", type=Path)
    assign.add_argument("--tracks", type=Path, required=True, help="Output of the track command")
    assign.add_argument("--fighter-a", required=True, help="Tracker ID of fighter A at --at in the preview")
    assign.add_argument("--fighter-b", required=True, help="Tracker ID of fighter B at --at in the preview")
    assign.add_argument("--output", type=Path, required=True)
    assign.add_argument("--at", type=float, dest="at_seconds",
                        help="Time (s) in the preview where you read the two IDs; "
                             "default: first moment both are visible and apart")
    assign.add_argument("--preview", type=Path, help="Optional video with Fighter A/B boxes")

    export = commands.add_parser("export-clip", help="Export one manually labelled actor window")
    export.add_argument("video", type=Path)
    export.add_argument("--tracks", type=Path, required=True)
    export.add_argument("--fighter", required=True)
    export.add_argument("--start", type=float, required=True, help="Window start in seconds")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--allow-raw-tracks", action="store_true",
                        help="Only use when raw track identities were manually verified")

    analyse = commands.add_parser("analyse", help="Classify overlapping windows for two chosen IDs")
    analyse.add_argument("video", type=Path)
    analyse.add_argument("--tracks", type=Path, required=True)
    analyse.add_argument("--fighters", nargs=2, required=True)
    analyse.add_argument("--output", type=Path, required=True)
    analyse.add_argument("--model", type=Path, default=MODEL_PATH)
    analyse.add_argument("--threshold", type=float, default=0.60)
    analyse.add_argument("--allow-raw-tracks", action="store_true",
                         help="Opt in to unverified raw track IDs")

    args = parser.parse_args()
    if args.command == "track":
        track_video(args.video, args.tracks, args.preview, args.detector)
    elif args.command == "assign":
        assign_fighters(args.video, args.tracks, args.fighter_a, args.fighter_b,
                        args.output, args.preview, args.at_seconds)
    elif args.command == "export-clip":
        export_clip(args.video, args.tracks, args.fighter, args.start, args.output, args.allow_raw_tracks)
    else:
        analyse_video(args.video, args.tracks, args.fighters, args.output, args.model, args.threshold,
                      args.allow_raw_tracks)


if __name__ == "__main__":
    main()
