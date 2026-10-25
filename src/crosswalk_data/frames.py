"""Prepare lossless RGB model inputs independently of the training framework."""

from collections import defaultdict
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .features import crop_frame, sampled_frames


def frame_metadata(rows: list[dict], config: dict) -> dict:
    metadata = {"schema": "rgb-uint8-v1", "clip_ids": [row["clip_id"] for row in rows],
            "frame_count": config["frame_count"], "image_size": config["image_size"],
            "crop_policy": config["crop_policy"]}
    if "decode_policy" in config:
        metadata["decode_policy"] = config["decode_policy"]
    return metadata


def prepare_frames(rows: list[dict], config: dict, path: Path) -> dict:
    if config["crop_policy"] != "official_vr_scene_direction" or config["image_size"] != [224, 224]:
        raise ValueError("This preparation implements official VR regions at 224 by 224")
    if any(row["cv1_split"] != "train" for row in rows):
        raise ValueError("Official test frames are excluded from this pilot")
    # Missing policy preserves the recorded pilot recipe; new experiments select sequential explicitly.
    decode_policy = config.get("decode_policy", "legacy_adaptive_seek")
    if decode_policy not in ("legacy_adaptive_seek", "sequential_from_frame_zero"):
        raise ValueError("Unknown source-video decode policy")
    metadata = frame_metadata(rows, config)
    metadata_path = path.with_suffix(".json")
    if path.exists() and metadata_path.exists():
        if json.loads(metadata_path.read_text()) == metadata:
            print("Using verified RGB frame cache", flush=True)
            return metadata
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".npy.part")
    shape = (len(rows), config["frame_count"], 224, 224, 3)
    frames = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=shape)
    assigned = np.zeros(shape[:2], dtype=bool)
    by_video = defaultdict(list)
    for row_index, row in enumerate(rows):
        by_video[row["video_path"]].append((row_index, row))
    started = time.monotonic()
    for path_string, video_rows in sorted(by_video.items()):
        video_path = Path(path_string)
        requests = defaultdict(lambda: defaultdict(list))
        for row_index, row in video_rows:
            indices = sampled_frames(int(row["start_frame"]), int(row["end_frame"]), config["frame_count"])
            for time_index, frame_index in enumerate(indices):
                requests[frame_index][(int(row["scene"]), int(row["direction"]))].append((row_index, time_index))
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"Cannot open source video: {video_path}")
        position = 0
        try:
            for index, crops in sorted(requests.items()):
                if decode_policy == "legacy_adaptive_seek" and index - position > 48:
                    if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                        raise ValueError(f"Cannot seek to frame {index} in {video_path}")
                    position = index
                while position < index:
                    if not capture.grab():
                        raise ValueError(f"Cannot advance to frame {index} in {video_path}")
                    position += 1
                ok, image = capture.read(); position += 1
                if not ok:
                    raise ValueError(f"Cannot decode frame {index} in {video_path}")
                for crop_key, destinations in crops.items():
                    rgb = crop_frame(image, *crop_key)
                    for row_index, time_index in destinations:
                        frames[row_index, time_index] = rgb
                        assigned[row_index, time_index] = True
        finally:
            capture.release()
        print(f"FRAMES {video_path.stem}: {len(video_rows)} events; elapsed {time.monotonic()-started:.1f}s", flush=True)
    if not assigned.all():
        raise ValueError("Frame preparation is incomplete")
    frames.flush(); del frames
    partial.replace(path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
