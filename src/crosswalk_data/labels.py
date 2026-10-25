"""Read official clip identifiers and data-only benchmark label files."""

from dataclasses import asdict, dataclass
import io
from pathlib import Path
import pickle
import re


CLIP_PATTERN = re.compile(
    r"V(?P<video>\d{3})I(?P<track>\d+)S(?P<scene>[01])"
    r"D(?P<direction>[01])R(?P<augmentation>\d+)A(?P<label>[01])"
)
LABEL_NAMES = {0: "violation", 1: "non_violation"}


@dataclass(frozen=True)
class Clip:
    clip_id: str
    video_id: str
    track_id: int
    scene: int
    direction: int
    augmentation: int
    label: int
    label_name: str
    is_violation: int


def parse_clip_id(clip_id: str) -> Clip:
    match = CLIP_PATTERN.fullmatch(clip_id)
    if match is None:
        raise ValueError(f"Invalid Crosswalk clip identifier: {clip_id!r}")
    values = {key: int(value) for key, value in match.groupdict().items()}
    label = values["label"]
    return Clip(
        clip_id=clip_id,
        video_id=f"video_{values['video']:03d}",
        track_id=values["track"],
        scene=values["scene"],
        direction=values["direction"],
        augmentation=values["augmentation"],
        label=label,
        label_name=LABEL_NAMES[label],
        is_violation=int(label == 0),
    )


class DataOnlyUnpickler(pickle.Unpickler):
    """The official files contain lists and integers, with no object globals."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Object globals are not allowed: {module}.{name}")

    def persistent_load(self, identifier):
        raise pickle.UnpicklingError("Persistent pickle references are not allowed")


def read_benchmark(path: Path) -> dict[str, Clip]:
    payload = DataOnlyUnpickler(io.BytesIO(path.read_bytes())).load()
    if not isinstance(payload, (list, tuple)) or len(payload) != 2:
        raise ValueError(f"Expected sample names and labels in {path}")
    names, labels = payload
    if not isinstance(names, (list, tuple)) or not isinstance(labels, (list, tuple)):
        raise ValueError(f"Expected two plain lists in {path}")
    if len(names) != len(labels):
        raise ValueError(f"Sample and label counts differ in {path}")
    records = {}
    for name, label in zip(names, labels):
        if not isinstance(name, str) or type(label) is not int:
            raise ValueError(f"Unexpected sample or label type in {path}")
        clip = parse_clip_id(name)
        if label != clip.label:
            raise ValueError(f"Label disagrees with clip identifier: {name}")
        if name in records:
            raise ValueError(f"Duplicate clip in {path}: {name}")
        records[name] = clip
    return records


def official_index(reference_root: Path) -> list[dict]:
    protocols = {}
    for protocol in ("cv1", "cs1"):
        records = {}
        for split in ("train", "test"):
            path = reference_root / "label" / protocol / f"{split}_labels.pkl"
            for name, clip in read_benchmark(path).items():
                if name in records:
                    raise ValueError(f"Clip appears in both {protocol} partitions: {name}")
                records[name] = (clip, split)
        protocols[protocol] = records
    if protocols["cv1"].keys() != protocols["cs1"].keys():
        raise ValueError("Official benchmark protocols contain different clip sets")
    rows = []
    for name in sorted(protocols["cv1"]):
        clip, cv_split = protocols["cv1"][name]
        _, cs_split = protocols["cs1"][name]
        if cv_split != ("train" if int(clip.video_id[-3:]) % 2 else "test"):
            raise ValueError(f"Unexpected cross-video partition: {name}")
        if cs_split != ("train" if clip.scene == 0 else "test"):
            raise ValueError(f"Unexpected cross-scene partition: {name}")
        rows.append(asdict(clip) | {"cv1_split": cv_split, "cs1_split": cs_split})
    return rows
