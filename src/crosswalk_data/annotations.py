"""Validate Labelme event endpoints without assuming unannotated events are negative."""

from collections import defaultdict
import json
import math
from pathlib import Path

from .labels import LABEL_NAMES


def bounding_box(points) -> list[float]:
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("An event endpoint needs at least two box points")
    if any(not isinstance(point, list) or len(point) != 2 for point in points):
        raise ValueError("Box points must have x and y coordinates")
    xs, ys = zip(*points)
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (*xs, *ys)):
        raise ValueError("Invalid box coordinate")
    box = [min(xs), min(ys), max(xs), max(ys)]
    if box[0] < 0 or box[1] < 0 or box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("Invalid box extent")
    return box


def annotation_events(root: Path) -> tuple[list[dict], list[dict]]:
    endpoints = defaultdict(list)
    issues = []
    for path in sorted(root.glob("video_*/*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        image_stem = Path(data["imagePath"].replace("\\", "/")).stem
        if not image_stem.isdecimal() or image_stem != path.stem:
            issues.append({"file": path.as_posix(), "reason": "imagePath/frame mismatch"})
            continue
        frame = int(image_stem)
        for shape in data["shapes"]:
            group = shape.get("group_id")
            if group is None:
                issues.append({"file": path.as_posix(), "reason": "missing group_id"})
                continue
            if type(group) is not int or group < 0:
                raise ValueError(f"Invalid group_id in {path}")
            raw_label = str(shape["label"])
            if raw_label not in ("0", "1"):
                raise ValueError(f"Unknown annotation label in {path}: {raw_label}")
            box = bounding_box(shape["points"])
            if box[2] > data["imageWidth"] or box[3] > data["imageHeight"]:
                raise ValueError(f"Annotation box is outside image bounds in {path}")
            endpoints[(path.parent.name, group)].append(
                {"frame": frame, "label": int(raw_label), "box": box, "file": path.as_posix()}
            )
    events = []
    for (video_id, group_id), entries in sorted(endpoints.items()):
        entries.sort(key=lambda entry: entry["frame"])
        if len(entries) != 2 or entries[0]["frame"] >= entries[-1]["frame"]:
            issues.append({"video_id": video_id, "group_id": group_id, "reason": "expected two distinct endpoints", "endpoint_count": len(entries)})
            continue
        if entries[0]["label"] != entries[1]["label"]:
            issues.append({"video_id": video_id, "group_id": group_id, "reason": "conflicting endpoint labels"})
            continue
        start, end = entries
        label = start["label"]
        events.append({
            "event_id": f"{video_id}_event_{group_id}", "video_id": video_id,
            "group_id": group_id, "start_frame": start["frame"], "end_frame": end["frame"],
            "label": label, "label_name": LABEL_NAMES[label], "is_violation": int(label == 0),
            "start_box": start["box"], "end_box": end["box"],
            "start_annotation": start["file"], "end_annotation": end["file"],
        })
    return events, issues
