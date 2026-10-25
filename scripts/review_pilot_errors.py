"""Export exact model-input sheets and source context for saved pilot errors.

This is a read-only review of an existing run: no model is loaded or optimized.
Source images and local review metadata stay under the ignored outputs folder.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from crosswalk_data.features import VR_CROPS, crop_frame, sampled_frames


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def intersection_fraction(box, region):
    x1, y1, x2, y2 = box
    a, b, c, d = region
    return max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b)) / ((x2-x1)*(y2-y1))


def source_image(capture, index, box, region, width=448):
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok:
        raise ValueError(f"Cannot decode source frame {index}")
    cv2.rectangle(frame, tuple(region[:2]), tuple(region[2:]), (255, 200, 0), 3)
    if box is not None:
        x1, y1, x2, y2 = [round(value) for value in box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 240, 255), 4)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return image.resize((width, round(image.height*width/image.width)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check source pixels and export denser missed-event views without rebuilding sheets")
    args = parser.parse_args()
    report = ROOT / "reports/baseline_pilot"
    out = ROOT / "outputs/baseline_pilot/error_review"
    out.mkdir(parents=True, exist_ok=True)
    errors = read_csv(report / "errors.csv")
    predictions = read_csv(report / "validation_predictions.csv")
    expected = {row["clip_id"] for row in predictions if row["correct"] == "0"}
    if expected != {row["clip_id"] for row in errors} or len(errors) != len(expected):
        raise ValueError("Error list does not exactly match saved predictions")
    rows = {row["clip_id"]: row for row in read_csv(ROOT / "manifests/cv1_pilot_validation.csv")}
    metadata = json.loads((ROOT / "outputs/baseline_pilot/frames.json").read_text())
    index_by_id = {clip_id: index for index, clip_id in enumerate(metadata["clip_ids"])}
    frames = np.load(ROOT / "outputs/baseline_pilot/frames.npy", mmap_mode="r", allow_pickle=False)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 13)
    audit = []
    checked = []
    for error in errors:
        row = rows[error["clip_id"]]
        if row["experiment_split"] != "validation" or row["cv1_split"] != "train":
            raise ValueError("Only pilot validation inputs may be reviewed")
        start, end = int(row["start_frame"]), int(row["end_frame"])
        indices = sampled_frames(start, end, metadata["frame_count"])
        region = VR_CROPS[int(row["scene"]), int(row["direction"])]
        start_box, end_box = json.loads(row["start_box"]), json.loads(row["end_box"])
        capture = cv2.VideoCapture(str(ROOT / row["video_path"]))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                raise ValueError(f"Invalid video rate: {row['video_id']}")
            for time_index in (0, 7, 15):
                source_index = indices[time_index]
                capture.set(cv2.CAP_PROP_POS_FRAMES, source_index)
                ok, source = capture.read()
                if not ok or not np.array_equal(crop_frame(source, int(row["scene"]), int(row["direction"])), frames[index_by_id[row["clip_id"]], time_index]):
                    raise ValueError(f"Source and cached model pixels differ: {row['clip_id']} frame {source_index}")
                checked.append({"clip_id": row["clip_id"], "sample_index": time_index, "source_frame": source_index, "exact_rgb_match": True})
            if error["error_type"] == "false_negative" and end-start > 300:
                step = min(30, max(1, round((end-start)/40)))
                dense = Image.new("RGB", (1344, 1470), "white")
                draw_dense = ImageDraw.Draw(dense)
                draw_dense.text((8, 8), row["clip_id"]+" | denser source RGB context (no box interpolation)", fill="black", font=font)
                for i in range(16):
                    source_index = start+i*step
                    capture.set(cv2.CAP_PROP_POS_FRAMES, source_index)
                    ok, source = capture.read()
                    if not ok:
                        raise ValueError(f"Cannot decode dense context: {source_index}")
                    a, b, c, d = region
                    image = Image.fromarray(cv2.cvtColor(source[b:d, a:c], cv2.COLOR_BGR2RGB)).resize((336, 336))
                    x, y = (i % 4)*336, 38+(i//4)*358
                    draw_dense.text((x+4, y), f"f{source_index} | +{i*step/fps:.2f}s", fill="black", font=font)
                    dense.paste(image, (x, y+22))
                dense.save(out / f"{row['clip_id']}_dense.jpg", quality=96)
            if args.verify_only:
                continue
            overview = [source_image(capture, start, start_box, region), source_image(capture, end, end_box, region)]
            height = 90 + overview[0].height + 16 + 4*248
            sheet = Image.new("RGB", (896, height), "white")
            draw = ImageDraw.Draw(sheet)
            draw.text((8, 5), f"{row['clip_id']} | {error['error_type']} | P(violation)={float(error['violation_score']):.3f}", fill="black", font=font)
            draw.text((8, 28), f"Source {start}-{end} | {(end-start)/fps:.2f}s | yellow: endpoint vehicle; cyan: model region", fill="black", font=small)
            for column, image in enumerate(overview):
                sheet.paste(image, (column*448, 70))
                draw.text((column*448+8, 50), f"{'START' if column == 0 else 'END'} frame {indices[0 if column == 0 else -1]}", fill="black", font=small)
            top = 90 + overview[0].height
            draw.text((8, top-17), "Exact 16 model RGB inputs, in time order; no annotations were provided to the classifier", fill="black", font=small)
            for i, (frame, source_index) in enumerate(zip(frames[index_by_id[row["clip_id"]]], indices)):
                x, y = (i % 4)*224, top+(i//4)*248
                sheet.paste(Image.fromarray(frame), (x, y+22))
                draw.text((x+4, y+3), f"{i+1:02d} | f{source_index} | +{(source_index-start)/fps:.2f}s", fill="black", font=small)
            sheet.save(out / f"{row['clip_id']}.jpg", quality=96)
            # Denser source context, including all road users outside the model region.
            context_indices = sampled_frames(start, end, 32)
            context = Image.new("RGB", (1600, 8*390+50), "white")
            draw_context = ImageDraw.Draw(context)
            draw_context.text((8, 8), f"{row['clip_id']} | 32 full-source context frames; only endpoint boxes are available", fill="black", font=font)
            for i, source_index in enumerate(context_indices):
                box = start_box if i == 0 else end_box if i == len(context_indices)-1 else None
                image = source_image(capture, source_index, box, region, width=400)
                x, y = (i % 4)*400, 50+(i//4)*390
                draw_context.text((x+4, y), f"f{source_index} | +{(source_index-start)/fps:.2f}s", fill="black", font=small)
                context.paste(image, (x, y+22))
            context.save(out / f"{row['clip_id']}_context.jpg", quality=94)
        finally:
            capture.release()
        audit.append({"clip_id": row["clip_id"], "error_type": error["error_type"],
                      "label": int(row["label"]), "violation_score": float(error["violation_score"]),
                      "video_id": row["video_id"], "track_id": int(row["track_id"]),
                      "scene": int(row["scene"]), "direction": int(row["direction"]),
                      "start_frame": start, "end_frame": end, "duration_s": (end-start)/fps,
                      "max_sample_gap_s": max(np.diff(indices))/fps,
                      "sampled_frames": indices, "vr_crop": region,
                      "start_box": start_box, "end_box": end_box,
                      "start_box_retained_fraction": intersection_fraction(start_box, region),
                      "end_box_retained_fraction": intersection_fraction(end_box, region)})
        print(f"REVIEW {row['clip_id']}: {(end-start)/fps:.2f}s, max gap {audit[-1]['max_sample_gap_s']:.2f}s", flush=True)
    if not args.verify_only:
        (out / "input_audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    (out / "cache_verification.json").write_text(json.dumps({"matches": len(checked), "checks": checked}, indent=2)+"\n", encoding="utf-8")
    print(f"Verified exact source-to-cache RGB matches: {len(checked)}", flush=True)


if __name__ == "__main__":
    main()
