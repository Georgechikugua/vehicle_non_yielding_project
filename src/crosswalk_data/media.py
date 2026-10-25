"""Inspect event video frames and create labeled development previews."""

import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw


def video_info(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        info = {
            "fps": capture.get(cv2.CAP_PROP_FPS),
            "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
        if min(info.values()) <= 0:
            raise ValueError(f"Invalid video metadata: {path}")
        return info
    finally:
        capture.release()


def preview_events(rows: list[dict], output: Path, per_class: int = 2) -> dict:
    if per_class < 1:
        raise ValueError("per_class must be positive")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("FFmpeg is required to export sample clips")
    selected = []
    for label in (0, 1):
        examples = [row for row in rows if int(row["label"]) == label]
        if len(examples) < per_class:
            raise ValueError(f"Need {per_class} readable events for class {label}")
        selected.extend(examples[:per_class])
    output.mkdir(parents=True, exist_ok=True)
    cell_width, cell_height, heading = 320, 294, 44
    sheet = Image.new("RGB", (cell_width * 4, (cell_height + heading) * len(selected)), "white")
    draw = ImageDraw.Draw(sheet)
    metadata = []
    for row_number, row in enumerate(selected):
        path = Path(row["video_path"])
        start, end = int(row["start_frame"]), int(row["end_frame"])
        info = video_info(path)
        if not 0 <= start < end < info["frame_count"]:
            raise ValueError(f"Event is outside video bounds: {row['clip_id']}")
        frame_indices = np.linspace(start, end, 4).round().astype(int).tolist()
        top = row_number * (cell_height + heading)
        draw.text((8, top + 5), f"{row['clip_id']} | {row['label_name']} (class {row['label']})", fill="black")
        draw.text((8, top + 23), f"source frames {start}-{end}; boxes show detector endpoints", fill="black")
        capture = cv2.VideoCapture(str(path))
        try:
            for column, index in enumerate(frame_indices):
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Cannot decode frame {index} in {path}")
                if column in (0, 3):
                    box = row["start_box"] if column == 0 else row["end_box"]
                    if isinstance(box, str):
                        box = json.loads(box)
                    x1, y1, x2, y2 = [round(value) for value in box]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 3)
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image.thumbnail((cell_width, cell_height - 18))
                sheet.paste(image, (column * cell_width, top + heading))
                draw.text((column * cell_width + 5, top + heading + cell_height - 17), f"frame {index}", fill="black")
        finally:
            capture.release()
        clip_path = output / f"{row['clip_id']}.mp4"
        subprocess.run([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{start / info['fps']:.9f}", "-i", str(path),
            "-frames:v", str(end - start + 1), "-vf", "scale=640:-2",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-an", str(clip_path),
        ], check=True, timeout=180)
        exported = video_info(clip_path)
        if exported["frame_count"] != end - start + 1:
            raise ValueError(f"Sample clip frame count differs for {row['clip_id']}")
        metadata.append({"clip_id": row["clip_id"], "label": int(row["label"]),
                         "source_video": path.as_posix(), "source_frames": [start, end],
                         "sampled_frames": frame_indices, "exported_frames": exported["frame_count"]})
    sheet.save(output / "contact_sheet.jpg", quality=92)
    result = {"usage": "development preview only; not an evaluation dataset", "events": metadata}
    (output / "preview_metadata.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
