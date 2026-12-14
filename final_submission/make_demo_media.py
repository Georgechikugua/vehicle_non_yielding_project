"""Render the single-clip demo as an MP4 and a GIF from the saved step-5 outputs.

For each demo clip: play the source interval with the official crop region marked, fill the grid of the 16
sampled crops as playback passes them, then show the decision that scripts/infer_clip.py printed
(outputs/final/step5/*.json). No model is run here. From the project root:
  python final_submission/make_demo_media.py      # needs ffmpeg on PATH
"""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from crosswalk_data.features import VR_CROPS, crop_frame, sampled_frames
from crosswalk_data.splits import read_manifest

OUT = Path("final_submission/demo")
W, H, FPS = 960, 540, 12
NAVY, PANEL, ORANGE, LIGHT, MUTED = (15, 30, 54), (22, 42, 72), (255, 172, 25), (230, 241, 255), (168, 193, 217)
RED, GREEN = (255, 120, 90), (110, 214, 150)
FRAME_BOX, TILE, PITCH = (28, 112, 540, 418), 68, 74
GRID_X, GRID_Y = 596, 128
FONTS = Path("C:/Windows/Fonts")


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


F_TITLE, F_BODY, F_SMALL, F_MONO, F_BIG = (font("segoeuib.ttf", 22), font("segoeui.ttf", 17), font("segoeui.ttf", 14),
                                           font("consola.ttf", 13), font("segoeuib.ttf", 28))
DEMOS = [
    {"json": "outputs/final/step5/demo1_clip_id_cuda.json", "clip_id": "V082I01298S1D0R0A0",
     "command": "python scripts/infer_clip.py --clip-id V082I01298S1D0R0A0"},
    {"json": "outputs/final/step5/demo2_video_path_cuda.json", "clip_id": "V020I00242S1D0R0A1",
     "command": "python scripts/infer_clip.py --video data/raw/videos/video_020.avi --start 2823 --end 2955 --scene 1 --direction 0"},
]


def read_frames(video, start, end, wanted):
    """Sequentially decode up to `end`; return full frames at `wanted` positions (BGR)."""
    capture = cv2.VideoCapture(str(video))
    frames, position = {}, 0
    try:
        while position <= end:
            if position in wanted:
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"Cannot decode frame {position}")
                frames[position] = image
            elif not capture.grab():
                raise ValueError(f"Video ends before frame {position}")
            position += 1
    finally:
        capture.release()
    return frames


def base_canvas(command, step):
    image = Image.new("RGB", (W, H), NAVY)
    draw = ImageDraw.Draw(image)
    draw.text((28, 16), "SINGLE-CLIP DEMO", font=F_SMALL, fill=ORANGE)
    draw.text((28, 34), "Did the vehicle yield?", font=F_TITLE, fill=LIGHT)
    draw.rounded_rectangle((28, 72, W - 28, 100), radius=6, fill=PANEL)
    draw.text((40, 79), "$ " + command, font=F_MONO, fill=MUTED)
    draw.text((W - 28, 22), step, font=F_SMALL, fill=MUTED, anchor="ra")
    return image, draw


def paste_fit(canvas, array_bgr, box):
    x1, y1, x2, y2 = box
    image = Image.fromarray(cv2.cvtColor(array_bgr, cv2.COLOR_BGR2RGB))
    image.thumbnail((x2 - x1, y2 - y1), Image.Resampling.LANCZOS)
    canvas.paste(image, (x1 + (x2 - x1 - image.width) // 2, y1 + (y2 - y1 - image.height) // 2))


def render_demo(demo, index):
    result = json.loads(Path(demo["json"]).read_text(encoding="utf-8"))
    source = result["input"]
    video, start, end = Path(source["video"]), source["start_frame"], source["end_frame"]
    scene, direction = source["scene"], source["direction"]
    sampled = sampled_frames(start, end, 16)
    playback = np.linspace(start, end, 48).round().astype(int).tolist()
    frames = read_frames(video, start, end, set(sampled) | set(playback))
    crops = [crop_frame(frames[i], scene, direction) for i in sampled]  # RGB, same function as the pipeline
    x1, y1, x2, y2 = VR_CROPS[(scene, direction)]
    violation = result["violation_score"] >= result["threshold"]
    truth = next(r["label_name"] for r in read_manifest(Path("manifests/cv1_test.csv")) if r["clip_id"] == demo["clip_id"])
    truth = truth.replace("_", "-")
    out = []
    step = f"clip {index} of 2"
    for n, position in enumerate(playback):
        canvas, draw = base_canvas(demo["command"], step)
        full = frames[position].copy()
        cv2.rectangle(full, (x1, y1), (x2, y2), (25, 172, 255), 8)
        paste_fit(canvas, full, FRAME_BOX)
        draw.text((28, 428), f"{demo['clip_id']}   source frame {position}  ({start}–{end})", font=F_SMALL, fill=MUTED)
        draw.text((GRID_X, 108), "16 sampled crops (official region)", font=F_SMALL, fill=MUTED)
        shown = sum(1 for s in sampled if s <= position)
        for k in range(16):
            gx, gy = GRID_X + (k % 4) * PITCH, GRID_Y + (k // 4) * PITCH
            if k < shown:
                canvas.paste(Image.fromarray(crops[k]).resize((TILE, TILE), Image.Resampling.LANCZOS), (gx, gy))
            else:
                draw.rectangle((gx, gy, gx + TILE - 1, gy + TILE - 1), outline=PANEL, width=2)
        out.append(canvas)
    canvas, draw = base_canvas(demo["command"], step)
    middle = frames[sampled[8]].copy()
    cv2.rectangle(middle, (x1, y1), (x2, y2), (25, 172, 255), 8)
    paste_fit(canvas, middle, FRAME_BOX)
    draw.text((GRID_X, 108), "16 sampled crops (official region)", font=F_SMALL, fill=MUTED)
    for k in range(16):
        gx, gy = GRID_X + (k % 4) * PITCH, GRID_Y + (k // 4) * PITCH
        canvas.paste(Image.fromarray(crops[k]).resize((TILE, TILE), Image.Resampling.LANCZOS), (gx, gy))
    draw.rounded_rectangle((28, 424, W - 28, 526), radius=8, fill=PANEL)
    color = RED if violation else GREEN
    decision = "NON-YIELDING (violation)" if violation else "YIELDED (non-violation)"
    draw.text((46, 432), decision, font=F_BIG, fill=color)
    relation = "≥" if violation else "<"
    draw.text((46, 472), f"violation score {result['violation_score']:.3f} {relation} locked threshold "
                         f"{result['threshold']:.3f}   ·   3-seed mean of "
                         + ", ".join(f"{s:.3f}" for s in result["seed_scores"]), font=F_BODY, fill=LIGHT)
    draw.text((46, 499), f"ground truth: {truth}   ·   ResNet18 + GRU, 3 seeds   ·   "
                         f"decode {result['seconds']['decode_and_crop']:.1f} s, encode + classify "
                         f"{result['seconds']['encode_and_classify']:.1f} s incl. model loading (GPU)", font=F_SMALL, fill=MUTED)
    out += [canvas] * (FPS * 3)
    return out


def main():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg is required")
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, demo in enumerate(DEMOS, 1):
        rendered = render_demo(demo, i)
        rendered[-1].save(OUT / f"demo_clip{i}_decision.png")
        frames += rendered
    with tempfile.TemporaryDirectory() as tmp:
        for n, frame in enumerate(frames):
            frame.save(Path(tmp) / f"f{n:04d}.png")
        pattern = str(Path(tmp) / "f%04d.png")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "20", str(OUT / "single_clip_demo.mp4")], check=True)
        palette = str(Path(tmp) / "palette.png")
        scale = "fps=10,scale=720:-1:flags=lanczos"
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern, "-vf",
                        f"{scale},palettegen=max_colors=128", palette], check=True)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern, "-i", palette,
                        "-lavfi", f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4", "-loop", "0",
                        str(OUT / "single_clip_demo.gif")], check=True)
    for path in sorted(OUT.iterdir()):
        print(f"{path.name}: {path.stat().st_size / 2**20:.2f} MB")
    print(f"frames: {len(frames)}, seconds: {len(frames) / FPS:.1f}")


if __name__ == "__main__":
    main()
