"""Read the released detector event endpoints (their class column is a placeholder)."""

from pathlib import Path

from .annotations import bounding_box


def read_locations(path: Path, frame_base: int = 1) -> dict[int, dict]:
    if frame_base not in (0, 1):
        raise ValueError("frame_base must be 0 or 1")
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    records = {}
    offset = 0
    while offset < len(lines):
        track_id = int(lines[offset])
        count = int(lines[offset + 1])
        if count != 2 or offset + count + 2 > len(lines):
            raise ValueError(f"Expected two endpoints for track {track_id} in {path}")
        endpoints = []
        for sequence, line in enumerate(lines[offset + 2:offset + 4], 1):
            fields = line.split()
            if len(fields) != 7 or int(fields[0]) != sequence:
                raise ValueError(f"Malformed endpoint for track {track_id} in {path}")
            frame = int(fields[1]) - frame_base
            coords = [float(value) for value in fields[3:]]
            box = bounding_box([coords[:2], coords[2:]])
            if frame < 0:
                raise ValueError(f"Negative frame for track {track_id} in {path}")
            endpoints.append((frame, box))
        if endpoints[0][0] >= endpoints[1][0] or track_id in records:
            raise ValueError(f"Invalid or duplicate event for track {track_id} in {path}")
        records[track_id] = {
            "start_frame": endpoints[0][0], "end_frame": endpoints[1][0],
            "start_box": endpoints[0][1], "end_box": endpoints[1][1],
        }
        offset += 4
    return records
