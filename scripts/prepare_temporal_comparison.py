"""Build the video-disjoint cohort and cache its frozen ordered frame features."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from crosswalk_data.cli import write_csv
from crosswalk_data.features import extract_features
from crosswalk_data.media import video_info
from crosswalk_data.splits import read_manifest
from crosswalk_data.validation import load_features


def select_rows(path: Path, split: str, videos: set[str]) -> list[dict]:
    rows = [row for row in read_manifest(path) if row["video_id"] in videos]
    if not videos or {row["video_id"] for row in rows} != videos:
        raise ValueError(f"Selected videos are outside the saved {split} assignment")
    if any(row["cv1_split"] != "train" or row["experiment_split"] != split or
           row["location_available"] != "1" for row in rows):
        raise ValueError(f"Unexpected official partition or missing localization in {split}")
    if set(row["label"] for row in rows) != {"0", "1"}:
        raise ValueError(f"Both classes must occur in the selected {split} cohort")
    return sorted(rows, key=lambda row: row["clip_id"])


def check_source_videos(rows: list[dict]) -> dict:
    reference_path = Path("data/reference/crosswalk/figshare_part1.json")
    published = {spec["name"]: spec for spec in json.loads(reference_path.read_text(encoding="utf-8"))["files"]}
    videos = {}
    for row in rows:
        video_id = row["video_id"]
        path = Path("data/raw/videos") / f"{video_id}.avi"
        if path != Path(row["video_path"]):
            raise ValueError(f"Source location differs from the saved manifest for {video_id}")
        if video_id not in videos:
            spec = published[path.name]
            size = path.stat().st_size
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "md5").hexdigest()
            if size != spec["size"] or checksum != spec["computed_md5"]:
                raise ValueError(f"File size or checksum differs from the official source: {video_id}")
            videos[video_id] = video_info(path) | {"bytes": size, "published_md5": checksum}
        if not 0 <= int(row["start_frame"]) < int(row["end_frame"]) < videos[video_id]["frame_count"]:
            raise ValueError(f"Localized event falls outside its source video: {row['clip_id']}")
    return videos


def cohort_summary(rows: list[dict]) -> dict:
    return {
        "events": len(rows),
        "classes": dict(Counter(row["label_name"] for row in rows)),
        "events_by_video": dict(sorted(Counter(row["video_id"] for row in rows).items())),
    }


def main() -> None:
    config = json.loads(Path("configs/temporal_comparison.json").read_text(encoding="utf-8"))
    train_videos, validation_videos = set(config["train_videos"]), set(config["validation_videos"])
    if config["benchmark"] != "cross-video" or config["decode_policy"] != "sequential_from_frame_zero":
        raise ValueError("The temporal comparison requires cross-video and sequential decoding")
    if train_videos & validation_videos:
        raise ValueError("A source video occurs in both training and validation")

    manifest_dir = Path("manifests")
    train = select_rows(manifest_dir / "cv1_train.csv", "train", train_videos)
    for row in train:
        row["video_available"] = "1"
    validation = read_manifest(manifest_dir / "cv1_validation_expanded.csv")
    expected_validation = select_rows(manifest_dir / "cv1_validation.csv", "validation", validation_videos)
    for row in expected_validation:
        row["video_available"] = "1"
    if validation != expected_validation:
        raise ValueError("The locked expanded validation differs from the saved video assignment")
    rows = train + validation
    if len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError("A clip occurs more than once in the comparison cohort")

    videos = check_source_videos(rows)
    output_dir = Path("outputs/temporal_preparation")
    train_path = manifest_dir / "cv1_temporal_train.csv"
    combined_path = output_dir / "input_manifest.csv"
    for path, records in ((train_path, train), (combined_path, rows)):
        if path.exists():
            if read_manifest(path) != records:
                raise ValueError(f"Existing comparison manifest differs: {path}")
        else:
            write_csv(path, records)
    print(f"INDEXED {len(train)} training and {len(validation)} validation events", flush=True)

    cache_path = output_dir / "features.npz"
    extract_features(rows, config, cache_path)
    features, metadata = load_features(cache_path, rows)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite values in frozen feature cache")

    result = {
        "benchmark": config["benchmark"],
        "training": cohort_summary(train),
        "validation": cohort_summary(validation),
        "source_video_overlap": False,
        "official_test_used": False,
        "features_shape": list(features.shape),
        "feature_metadata": metadata,
        "source_videos": videos,
    }
    report = Path("reports/third_progress_preparation/data_preparation.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"READY {tuple(features.shape)} frozen features; no parameter updates", flush=True)


if __name__ == "__main__":
    main()
