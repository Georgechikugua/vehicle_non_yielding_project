"""Preserve the official cross-video test set and create grouped validation splits."""

from collections import Counter
import csv
import json
from pathlib import Path

from .cli import write_csv


def read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def partition_rows(rows: list[dict], config: dict) -> dict[str, list[dict]]:
    if config["benchmark"] != "cross-video":
        raise ValueError("This experiment implements the cross-video protocol")
    validation_videos = set(config["full_validation_videos"])
    train_pool = {row["video_id"] for row in rows if row["cv1_split"] == "train"}
    if not validation_videos or not validation_videos < train_pool:
        raise ValueError("Validation videos must be a proper subset of official training videos")
    pilot_train, pilot_val = set(config["train_videos"]), set(config["validation_videos"])
    if not pilot_train or not pilot_val or pilot_train & pilot_val:
        raise ValueError("Pilot training and validation videos must be nonempty and disjoint")
    if not pilot_train <= train_pool - validation_videos or not pilot_val <= validation_videos:
        raise ValueError("Pilot videos do not respect the full grouped validation assignment")
    partitions = {name: [] for name in ("train", "validation", "test", "pilot_train", "pilot_validation")}
    for row in rows:
        video = row["video_id"]
        split = "test" if row["cv1_split"] == "test" else "validation" if video in validation_videos else "train"
        partitions[split].append(row | {"experiment_split": split})
        if video in pilot_train:
            partitions["pilot_train"].append(row | {"experiment_split": "train"})
        elif video in pilot_val:
            partitions["pilot_validation"].append(row | {"experiment_split": "validation"})
    video_sets = [{row["video_id"] for row in partitions[split]} for split in ("train", "validation", "test")]
    if any(video_sets[i] & video_sets[j] for i in range(3) for j in range(i)):
        raise ValueError("A source video crosses experiment partitions")
    for split in ("pilot_train", "pilot_validation"):
        if {int(row["label"]) for row in partitions[split]} != {0, 1}:
            raise ValueError(f"Both classes must be present in {split}")
    return partitions


def write_partitions(manifest: Path, config: dict, destination: Path, report: Path) -> dict:
    partitions = partition_rows(read_manifest(manifest), config)
    summary = {}
    for name, rows in partitions.items():
        write_csv(destination / f"cv1_{name}.csv", rows)
        summary[name] = {"events": len(rows), "videos": sorted({row["video_id"] for row in rows}),
                         "classes": dict(Counter(row["label_name"] for row in rows))}
    result = {"benchmark": "cross-video", "seed": config["seed"], "source_video_overlap": False,
              "official_test_unchanged": True, "partitions": summary}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
