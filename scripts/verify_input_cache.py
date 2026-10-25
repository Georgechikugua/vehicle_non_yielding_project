"""Compare every cached model RGB input against a sequential source-video decode."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from crosswalk_data.features import crop_frame, sampled_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/cv1_validation_added.csv"))
    parser.add_argument("--frames", type=Path, default=Path("outputs/validation_expansion/frames.npy"))
    parser.add_argument("--report", type=Path, default=Path("outputs/validation_expansion/sequential_input_audit.json"))
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    metadata = json.loads(args.frames.with_suffix(".json").read_text())
    if metadata["clip_ids"] != [r["clip_id"] for r in rows]:
        raise ValueError("Cache and manifest orders differ")
    frames = np.load(args.frames, mmap_mode="r", allow_pickle=False)
    requests = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        indices = sampled_frames(int(row["start_frame"]), int(row["end_frame"]), metadata["frame_count"])
        for t, index in enumerate(indices):
            requests[row["video_path"]][index].append((i, t, int(row["scene"]), int(row["direction"])))
    checked, mismatches, examples, per_video = 0, 0, [], {}
    for path, by_frame in sorted(requests.items()):
        capture = cv2.VideoCapture(path)
        count, different = 0, 0
        try:
            for index in range(max(by_frame)+1):
                if index not in by_frame:
                    if not capture.grab():
                        raise ValueError(f"Cannot decode source frame {index}: {path}")
                    continue
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"Cannot decode source frame {index}: {path}")
                crops = {}
                for i, t, scene, direction in by_frame[index]:
                    key = scene, direction
                    if key not in crops:
                        crops[key] = crop_frame(image, scene, direction)
                    match = np.array_equal(crops[key], frames[i, t])
                    count += 1
                    if not match:
                        different += 1
                        if len(examples) < 20:
                            difference = np.abs(crops[key].astype(np.int16)-frames[i, t].astype(np.int16))
                            examples.append({"clip_id": rows[i]["clip_id"], "sample_index": t,
                                             "source_frame": index, "mean_abs_pixel_difference": float(difference.mean()),
                                             "max_abs_pixel_difference": int(difference.max())})
        finally:
            capture.release()
        checked += count; mismatches += different
        per_video[Path(path).stem] = {"comparisons": count, "exact_matches": count-different, "mismatches": different}
        print(f"SEQUENTIAL {Path(path).stem}: {count-different}/{count} exact RGB matches", flush=True)
    result = {"reference": "sequential decode from source frame zero; no random seeks", "comparisons": checked,
              "exact_matches": checked-mismatches, "mismatches": mismatches, "per_video": per_video, "mismatch_examples": examples}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if mismatches:
        raise SystemExit(f"Input audit found {mismatches}/{checked} mismatched cached crops")


if __name__ == "__main__":
    main()
