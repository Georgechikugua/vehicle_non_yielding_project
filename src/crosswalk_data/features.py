"""Extract frozen image features (ResNet18 or DINOv2 ViT-S/14) from official crosswalk crops."""

import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np


# Frozen per-frame encoders. Both read 224 by 224 RGB crops normalized with ImageNet mean/std.
BACKBONES = {"resnet18": 512, "dinov2_vits14": 384}
DINOV2_REPO = "facebookresearch/dinov2"
DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINOV2_WEIGHTS_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"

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


def backbone_recipe(backbone: str) -> dict:
    """Recipe fields that identify a frozen encoder. ResNet18 keeps the fields of the earlier caches."""
    if backbone == "resnet18":
        return {"backbone": "resnet18", "weights": "IMAGENET1K_V1"}
    if backbone == "dinov2_vits14":
        return {"backbone": "dinov2_vits14", "weights": "LVD142M", "hub_repo": DINOV2_REPO,
                "hub_commit": DINOV2_COMMIT, "weights_sha256": DINOV2_WEIGHTS_SHA256,
                "output": "CLS token after the final norm"}
    raise ValueError(f"Unknown backbone: {backbone}")


def load_encoder(backbone: str, device: str = "cuda"):
    """Build a frozen, evaluation-mode encoder that maps normalized 224 by 224 RGB batches to vectors."""
    import torch

    backbone_recipe(backbone)
    torch.hub.set_dir(str(Path("weights/torch_hub")))
    if backbone == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        encoder.fc = torch.nn.Identity()
    else:
        local_repo = Path(torch.hub.get_dir()) / f"facebookresearch_dinov2_{DINOV2_COMMIT}"
        if local_repo.is_dir():
            encoder = torch.hub.load(str(local_repo), "dinov2_vits14", source="local")
        else:
            encoder = torch.hub.load(f"{DINOV2_REPO}:{DINOV2_COMMIT}", "dinov2_vits14",
                                     trust_repo=True, skip_validation=True)
        weights = Path(torch.hub.get_dir()) / "checkpoints" / "dinov2_vits14_pretrain.pth"
        with weights.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != DINOV2_WEIGHTS_SHA256:
                raise ValueError("DINOv2 ViT-S/14 weights differ from the pinned file")
    return encoder.requires_grad_(False).eval().to(device)


def encode_frames(frames: np.ndarray, encoder, feature_size: int, batch_size: int, device: str = "cuda") -> np.ndarray:
    """Encode uint8 RGB frames (N, 224, 224, 3) in order with ImageNet normalization and fp16 autocast."""
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    features = np.empty((len(frames), feature_size), dtype=np.float32)
    start_time = time.monotonic()
    for start in range(0, len(frames), batch_size):
        stop = min(start + batch_size, len(frames))
        batch = torch.from_numpy(np.array(frames[start:stop], copy=True)).to(device).permute(0, 3, 1, 2).float().div_(255)
        batch = (batch - mean) / std
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            features[start:stop] = encoder(batch).float().cpu().numpy()
        if stop % 512 == 0 or stop == len(frames):
            print(f"FEATURES {stop}/{len(frames)} frames; elapsed {time.monotonic()-start_time:.1f}s", flush=True)
    return features


def feature_metadata(config: dict, backbone: str) -> dict:
    import torch
    import torchvision

    metadata = backbone_recipe(backbone) | {
        "frame_count": config["frame_count"], "image_size": config["image_size"], "crop_policy": config["crop_policy"],
        "normalization": "ImageNet mean/std", "torch": str(torch.__version__), "torchvision": str(torchvision.__version__)}
    if "decode_policy" in config:
        metadata["decode_policy"] = config["decode_policy"]
    return metadata


def extract_features(rows: list[dict], config: dict, cache_path: Path, backbone: str = "resnet18") -> dict:
    import torch
    from .frames import prepare_frames

    if config["crop_policy"] != "official_vr_scene_direction" or config["image_size"] != [224, 224]:
        raise ValueError("This extractor implements the official VR crop with 224 by 224 output")
    if any(row["cv1_split"] != "train" for row in rows):
        raise ValueError("Official test features are excluded from this pilot")
    clip_ids = [row["clip_id"] for row in rows]
    metadata = feature_metadata(config, backbone)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if cached["clip_ids"].tolist() == clip_ids and json.loads(str(cached["metadata"])) == metadata:
                print("Using verified frozen feature cache", flush=True)
                return metadata
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this feature extraction run")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    encoder = load_encoder(backbone)
    frame_path = cache_path.with_name("frames.npy")
    prepare_frames(rows, config, frame_path)
    prepared = np.load(frame_path, mmap_mode="r", allow_pickle=False)
    feature_size = BACKBONES[backbone]
    features = encode_frames(prepared.reshape(-1, 224, 224, 3), encoder, feature_size, config["feature_batch_size"])
    features = features.reshape(len(rows), config["frame_count"], feature_size)
    if not np.isfinite(features).all():
        raise ValueError("Incomplete or nonfinite feature cache")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=features, clip_ids=np.array(clip_ids),
                        labels=np.array([int(row["label"]) for row in rows]), metadata=json.dumps(metadata))
    return metadata


def encode_frame_cache(frames_path: Path, rows: list[dict], config: dict, cache_path: Path, backbone: str) -> dict:
    """Encode an already prepared RGB frame cache in manifest order; refuses to overwrite a different cache."""
    import torch

    clip_ids = [row["clip_id"] for row in rows]
    frame_recipe = json.loads(frames_path.with_suffix(".json").read_text(encoding="utf-8"))
    if frame_recipe["clip_ids"] != clip_ids:
        raise ValueError("Frame cache order differs from the manifest")
    for key in ("frame_count", "image_size", "crop_policy", "decode_policy"):
        if frame_recipe[key] != config[key]:
            raise ValueError(f"Frame cache {key} differs from the configuration")
    metadata = feature_metadata(config, backbone)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if cached["clip_ids"].tolist() == clip_ids and json.loads(str(cached["metadata"])) == metadata:
                print("Using verified frozen feature cache", flush=True)
                return metadata
        raise ValueError(f"A different feature cache already exists: {cache_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this feature extraction run")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    encoder = load_encoder(backbone)
    prepared = np.load(frames_path, mmap_mode="r", allow_pickle=False)
    if prepared.shape != (len(rows), config["frame_count"], 224, 224, 3):
        raise ValueError("Frame cache has unexpected dimensions")
    feature_size = BACKBONES[backbone]
    features = encode_frames(prepared.reshape(-1, 224, 224, 3), encoder, feature_size, config["feature_batch_size"])
    features = features.reshape(len(rows), config["frame_count"], feature_size)
    if not np.isfinite(features).all():
        raise ValueError("Incomplete or nonfinite feature cache")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    partial = cache_path.with_name(cache_path.stem + ".part.npz")
    np.savez_compressed(partial, features=features, clip_ids=np.array(clip_ids),
                        labels=np.array([int(row["label"]) for row in rows]), metadata=json.dumps(metadata))
    partial.replace(cache_path)
    return metadata
