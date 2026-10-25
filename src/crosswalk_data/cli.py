"""Command-line entry points for data indexing and visual inspection."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .annotations import annotation_events
from .labels import official_index
from .locations import read_locations
from .media import preview_events, video_info


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No records to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})


def build_index(args) -> dict:
    rows = official_index(args.reference)
    gt_events, annotation_issues = annotation_events(args.annotations)
    locations, videos = {}, {}
    unmatched = []
    for row in rows:
        video_id, scene = row["video_id"], row["scene"]
        key = video_id, scene
        if key not in locations:
            part = "top" if scene == 0 else "bot"
            path = args.locations / f"{video_id}_woatt_{part}.txt"
            locations[key] = read_locations(path) if path.exists() else {}
        location = locations[key].get(row["track_id"])
        video_path = args.videos / f"{video_id}.avi"
        if video_path.exists() and video_id not in videos:
            videos[video_id] = video_info(video_path)
        row["video_path"] = video_path.as_posix()
        row["video_available"] = int(video_id in videos)
        row["location_available"] = int(location is not None)
        row.update(location or {"start_frame": None, "end_frame": None, "start_box": None, "end_box": None})
        if location is None:
            unmatched.append(row["clip_id"])
        elif video_id in videos and row["end_frame"] >= videos[video_id]["frame_count"]:
            raise ValueError(f"Event extends beyond video: {row['clip_id']}")
    sample_rows = [row for row in rows if row["video_available"] and row["location_available"]]
    write_csv(args.output / "official_clips.csv", rows)
    write_csv(args.output / "raw_annotation_events.csv", gt_events)
    if sample_rows:
        write_csv(args.output / "sample_events.csv", sample_rows)
    summary = {
        "official_clip_count": len(rows),
        "official_class_counts": dict(Counter(row["label_name"] for row in rows)),
        "official_splits": {
            protocol: {split: dict(Counter(row["label_name"] for row in rows if row[f"{protocol}_split"] == split))
                       for split in ("train", "test")}
            for protocol in ("cv1", "cs1")
        },
        "raw_json_files": len(list(args.annotations.glob("video_*/*.json"))),
        "raw_annotation_event_count": len(gt_events),
        "raw_annotation_class_counts": dict(Counter(row["label_name"] for row in gt_events)),
        "raw_annotation_issues": annotation_issues,
        "missing_event_locations": unmatched,
        "available_videos": videos,
        "readable_sample_count": len(sample_rows),
        "readable_sample_class_counts": dict(Counter(row["label_name"] for row in sample_rows)),
        "frame_indexing": "zero-based, both endpoints inclusive; released event text indices reduced by one",
        "sample_usage": "development checks only; source videos are not sufficient for independent train/validation/test evaluation",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="validate labels, annotations and event intervals")
    index.add_argument("--reference", type=Path, default=Path("data/reference/crosswalk"))
    index.add_argument("--annotations", type=Path, default=Path("data/raw/annotations"))
    index.add_argument("--locations", type=Path, default=Path("data/raw/filtering_woatt_summary"))
    index.add_argument("--videos", type=Path, default=Path("data/raw/videos"))
    index.add_argument("--output", type=Path, default=Path("manifests"))
    index.add_argument("--report", type=Path, default=Path("reports/data_audit.json"))
    preview = commands.add_parser("preview", help="export labeled clips and a frame contact sheet")
    preview.add_argument("--manifest", type=Path, default=Path("manifests/sample_events.csv"))
    preview.add_argument("--output", type=Path, default=Path("outputs/samples"))
    preview.add_argument("--per-class", type=int, default=2)
    args = parser.parse_args()
    if args.command == "index":
        result = build_index(args)
        print(json.dumps({key: value for key, value in result.items() if key not in ("raw_annotation_issues", "missing_event_locations")}, indent=2))
        print(f"Missing event locations: {len(result['missing_event_locations'])}; annotation issues: {len(result['raw_annotation_issues'])}")
    else:
        with args.manifest.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        print(json.dumps(preview_events(rows, args.output, args.per_class), indent=2))
