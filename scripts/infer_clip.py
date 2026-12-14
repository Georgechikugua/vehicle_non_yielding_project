"""Step 5: classify one localized crossing clip with the locked model and threshold.

  python scripts/infer_clip.py --clip-id V002I00001S0D1R0A1
  python scripts/infer_clip.py --video data/raw/videos/video_002.avi --start 0 --end 651 --scene 0 --direction 1

The clip goes through the same preprocessing as training: sequential decoding from frame zero,
16 uniformly sampled frames, the official VR crop for its scene/direction, 224 x 224, ImageNet
normalization, the locked frozen backbone, the stored training standardization and the locked head.
Output: 未礼让 (violation) if the violation score >= the locked threshold, otherwise 礼让 (non-violation).
"""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from crosswalk_data.features import BACKBONES, crop_frame, encode_frames, load_encoder, sampled_frames
from crosswalk_data.splits import read_manifest

LOCK = Path("configs/final_locked.json")
MANIFESTS = ("manifests/cv1_train.csv", "manifests/cv1_validation.csv", "manifests/cv1_test.csv")


def find_clip(clip_id: str) -> dict:
    for path in MANIFESTS:
        for row in read_manifest(Path(path)):
            if row["clip_id"] == clip_id:
                return row
    raise SystemExit(f"Clip {clip_id} is not in the cv1 manifests")


def decode_clip(video: Path, start: int, end: int, scene: int, direction: int, frame_count: int) -> np.ndarray:
    indices = sampled_frames(start, end, frame_count)
    wanted = {}
    for t, index in enumerate(indices):
        wanted.setdefault(index, []).append(t)
    frames = np.zeros((frame_count, 224, 224, 3), dtype=np.uint8)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    try:
        for position in range(max(wanted) + 1):
            if position not in wanted:
                if not capture.grab():
                    raise SystemExit(f"Video ends before frame {position}")
                continue
            ok, image = capture.read()
            if not ok:
                raise SystemExit(f"Cannot decode frame {position}")
            crop = crop_frame(image, scene, direction)
            for t in wanted[position]:
                frames[t] = crop
    finally:
        capture.release()
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip-id")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--scene", type=int, choices=[0, 1])
    parser.add_argument("--direction", type=int, choices=[0, 1])
    parser.add_argument("--device", choices=["cuda", "cpu"])
    args = parser.parse_args()
    import torch
    from crosswalk_data.temporal import build_model, violation_scores

    if bool(args.clip_id) == bool(args.video):
        parser.error("give either --clip-id or --video with --start --end --scene --direction")
    row = None
    if args.clip_id:
        row = find_clip(args.clip_id)
        video, start, end = Path(row["video_path"]), int(row["start_frame"]), int(row["end_frame"])
        scene, direction = int(row["scene"]), int(row["direction"])
    else:
        if None in (args.start, args.end, args.scene, args.direction):
            parser.error("--video requires --start, --end, --scene and --direction")
        video, start, end, scene, direction = args.video, args.start, args.end, args.scene, args.direction
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = [torch.load(path, map_location=device, weights_only=True) for path in locked["checkpoints"]]
    frame_count = checkpoints[0]["config"]["frame_count"]

    started = time.monotonic()
    frames = decode_clip(video, start, end, scene, direction, frame_count)
    decoded = time.monotonic()
    encoder = load_encoder(locked["backbone"], device)
    feature_size = BACKBONES[locked["backbone"]]
    features = encode_frames(frames, encoder, feature_size, frame_count, device)
    seed_scores = []
    for checkpoint in checkpoints:
        mean, std = checkpoint["feature_mean"].cpu().numpy(), checkpoint["feature_std"].cpu().numpy()
        x = torch.from_numpy(((features - mean) / std).astype(np.float32)[None]).to(device)
        model = build_model(locked["head"], checkpoint["config"], feature_size).to(device)
        model.load_state_dict(checkpoint["head"])
        model.eval()
        with torch.inference_mode():
            seed_scores.append(float(violation_scores(model(x), checkpoint["config"])[0].cpu()))
    score = float(np.mean(seed_scores))
    finished = time.monotonic()
    violation = score >= locked["threshold"]
    result = {"input": {"clip_id": args.clip_id, "video": str(video), "start_frame": start, "end_frame": end,
                        "scene": scene, "direction": direction},
              "model": f"{locked['backbone']} + {locked['head']}, seeds {locked['seeds']} (mean probability)",
              "device": device, "seed_scores": [round(s, 6) for s in seed_scores],
              "violation_score": round(score, 6), "threshold": locked["threshold"],
              "decision": "未礼让 (violation)" if violation else "礼让 (non-violation)",
              "seconds": {"decode_and_crop": round(decoded - started, 2), "encode_and_classify": round(finished - decoded, 2)}}
    if row is not None:
        result["ground_truth"] = row["label_name"]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
