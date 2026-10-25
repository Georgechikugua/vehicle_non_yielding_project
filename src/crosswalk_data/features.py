"""Extract frozen ResNet18 features from source pixels and official crosswalk crops."""

import json
from pathlib import Path
import time

import cv2
import numpy as np


VR_CROPS = {
    (0, 0): (480, 50, 1100, 470),
    (0, 1): (20, 50, 580, 470),
    (1, 0): (490, 250, 1040, 750),
    (1, 1): (200, 380, 790, 950),
}


def sampled_frames(start: int, end: int, count: int) -> list[int]:
    if not 0 <= start < end or count < 1:
        raise ValueError("Invalid frame interval or sampling count")
    return np.linspace(start, end, count).round().astype(int).tolist()


def crop_frame(frame: np.ndarray, scene: int, direction: int, size: int = 224) -> np.ndarray:
    x1, y1, x2, y2 = VR_CROPS[(scene, direction)]
    if frame.shape[0] < y2 or frame.shape[1] < x2:
        raise ValueError("Source video is smaller than the official VR crop coordinates")
    crop = frame[y1:y2, x1:x2]
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def extract_features(rows: list[dict], config: dict, cache_path: Path) -> dict:
    import torch
    import torchvision
    from torchvision.models import ResNet18_Weights, resnet18
    from .frames import prepare_frames

    if config["crop_policy"] != "official_vr_scene_direction" or config["image_size"] != [224, 224]:
        raise ValueError("This extractor implements the official VR crop with 224 by 224 output")
    if any(row["cv1_split"] != "train" for row in rows):
        raise ValueError("Official test features are excluded from this pilot")
    clip_ids = [row["clip_id"] for row in rows]
    metadata = {"backbone": "resnet18", "weights": "IMAGENET1K_V1", "frame_count": config["frame_count"],
                "image_size": config["image_size"], "crop_policy": config["crop_policy"],
                "normalization": "ImageNet mean/std", "torch": str(torch.__version__), "torchvision": str(torchvision.__version__)}
    if "decode_policy" in config:
        metadata["decode_policy"] = config["decode_policy"]
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if cached["clip_ids"].tolist() == clip_ids and json.loads(str(cached["metadata"])) == metadata:
                print("Using verified frozen feature cache", flush=True)
                return metadata
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this feature extraction run")
    torch.hub.set_dir(str(Path("weights/torch_hub")))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    encoder.fc = torch.nn.Identity()
    encoder.requires_grad_(False).eval().to("cuda")
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    frame_path = cache_path.with_name("frames.npy")
    prepare_frames(rows, config, frame_path)
    prepared = np.load(frame_path, mmap_mode="r", allow_pickle=False)
    flattened = prepared.reshape(-1, 224, 224, 3)
    features = np.empty((len(flattened), 512), dtype=np.float32)
    start_time = time.monotonic()
    for start in range(0, len(flattened), config["feature_batch_size"]):
        stop = min(start + config["feature_batch_size"], len(flattened))
        batch = torch.from_numpy(np.array(flattened[start:stop], copy=True)).to("cuda").permute(0, 3, 1, 2).float().div_(255)
        batch = (batch - mean) / std
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            features[start:stop] = encoder(batch).float().cpu().numpy()
        if stop % 512 == 0 or stop == len(flattened):
            print(f"FEATURES {stop}/{len(flattened)} frames; elapsed {time.monotonic()-start_time:.1f}s", flush=True)
    features = features.reshape(len(rows), config["frame_count"], 512)
    if not np.isfinite(features).all():
        raise ValueError("Incomplete or nonfinite feature cache")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=features, clip_ids=np.array(clip_ids),
                        labels=np.array([int(row["label"]) for row in rows]), metadata=json.dumps(metadata))
    return metadata
