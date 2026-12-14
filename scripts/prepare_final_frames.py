"""Decode full cross-video cohorts into per-video RGB crop shards, then assemble one frame cache.

Stages (run from the project root):
  decode    decode every available source video in parallel; videos not yet on disk are listed and skipped
  audit     compare shards with the earlier sequential cache for clips present in both
  assemble  write frames_<cohort>.npy in manifest order once every shard exists, with a count report
  samples   export crop sheets for randomly chosen clips that were not in the earlier cache

The per-video decode loop mirrors crosswalk_data.frames.prepare_frames with the
sequential_from_frame_zero policy and reuses its sampled_frames and crop_frame helpers.
The official test cohort is refused until the model and threshold lock file exists.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np

from crosswalk_data.cli import write_csv
from crosswalk_data.features import crop_frame, sampled_frames
from crosswalk_data.splits import read_manifest


CONFIG_PATH = Path("configs/final_experiment.json")
SCHEMA = "rgb-uint8-v1"
COHORT_SPLITS = {"trainval": ("train", "validation"), "test": ("test",)}


def load_config() -> dict:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if (config["decode_policy"] != "sequential_from_frame_zero" or config["crop_policy"] != "official_vr_scene_direction"
            or config["image_size"] != [224, 224] or config["benchmark"] != "cross-video"):
        raise ValueError("The final experiment keeps sequential decoding, official VR crops and 224 by 224 inputs")
    return config


def recipe(config: dict) -> dict:
    return {"schema": SCHEMA, "frame_count": config["frame_count"], "image_size": config["image_size"],
            "crop_policy": config["crop_policy"], "decode_policy": config["decode_policy"]}


def published_files(config: dict) -> dict:
    files = {}
    for path in config["published_metadata"]:
        for spec in json.loads(Path(path).read_text(encoding="utf-8"))["files"]:
            files[spec["name"]] = spec
    return files


def cohort_rows(config: dict, cohort: str) -> list[dict]:
    if cohort == "test" and not Path(config["lock_file"]).exists():
        raise SystemExit("Official test frames are prepared only after the model and threshold are locked")
    rows, videos_by_split = [], {}
    for split in COHORT_SPLITS[cohort]:
        part = read_manifest(Path(config[f"{split}_manifest"]))
        official = "test" if split == "test" else "train"
        if any(row["cv1_split"] != official or row["experiment_split"] != split or row["location_available"] != "1"
               for row in part):
            raise ValueError(f"Unexpected partition or missing localization in the {split} manifest")
        expected = config["expected"][split]
        videos = {row["video_id"] for row in part}
        found = {"events": len(part), "violations": sum(row["label"] == "0" for row in part), "videos": len(videos)}
        if found != expected:
            raise ValueError(f"{split} manifest counts {found} differ from the expected {expected}")
        videos_by_split[split] = videos
        rows += part
    splits = list(videos_by_split.values())
    if any(a & b for i, a in enumerate(splits) for b in splits[i + 1:]):
        raise ValueError("A source video occurs in more than one split")
    if len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate clip in the cohort")
    return rows


def shard_paths(shard_dir: Path, video_id: str) -> tuple[Path, Path]:
    return shard_dir / f"{video_id}.npy", shard_dir / f"{video_id}.json"


def shard_is_current(shard_dir: Path, video_id: str, clip_ids: list[str], config: dict, size: int) -> bool:
    array_path, metadata_path = shard_paths(shard_dir, video_id)
    if not array_path.exists() or not metadata_path.exists():
        return False
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return (metadata.get("clip_ids") == clip_ids and metadata.get("recipe") == recipe(config)
            and metadata.get("source_bytes") == size)


def decode_video(video_id: str, video_path: str, clips: list[tuple], config: dict, spec: dict, shard_dir: str) -> dict:
    """Verify one source file, decode it from frame zero and save its ordered crops."""
    started = time.monotonic()
    path = Path(video_path)
    size = path.stat().st_size
    if size != spec["size"]:
        raise ValueError(f"{path.name}: {size} bytes instead of the published {spec['size']}")
    with path.open("rb") as stream:
        md5 = hashlib.file_digest(stream, "md5").hexdigest()
    if md5 != spec["computed_md5"]:
        raise ValueError(f"{path.name}: MD5 differs from the published file")
    frame_count = config["frame_count"]
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open source video: {path}")
    info = {"fps": capture.get(cv2.CAP_PROP_FPS), "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    requests = defaultdict(lambda: defaultdict(list))
    for row_index, (clip_id, start, end, scene, direction) in enumerate(clips):
        if not 0 <= start < end < info["frame_count"]:
            raise ValueError(f"Localized event falls outside its source video: {clip_id}")
        for time_index, frame_index in enumerate(sampled_frames(start, end, frame_count)):
            requests[frame_index][(scene, direction)].append((row_index, time_index))
    frames = np.zeros((len(clips), frame_count, 224, 224, 3), dtype=np.uint8)
    assigned = np.zeros((len(clips), frame_count), dtype=bool)
    position = 0
    try:
        for index, crops in sorted(requests.items()):
            while position < index:
                if not capture.grab():
                    raise ValueError(f"Cannot advance to frame {index} in {path}")
                position += 1
            ok, image = capture.read(); position += 1
            if not ok:
                raise ValueError(f"Cannot decode frame {index} in {path}")
            for crop_key, destinations in crops.items():
                rgb = crop_frame(image, *crop_key)
                for row_index, time_index in destinations:
                    frames[row_index, time_index] = rgb
                    assigned[row_index, time_index] = True
    finally:
        capture.release()
    if not assigned.all():
        raise ValueError(f"Frame preparation is incomplete for {video_id}")
    array_path, metadata_path = shard_paths(Path(shard_dir), video_id)
    partial = array_path.with_name(array_path.name + ".part")
    with partial.open("wb") as stream:
        np.save(stream, frames)
    partial.replace(array_path)
    elapsed = time.monotonic() - started
    metadata = {"video_id": video_id, "clip_ids": [clip[0] for clip in clips], "recipe": recipe(config),
                "source_bytes": size, "source_md5": md5, "video_info": info,
                "last_decoded_frame": position - 1, "elapsed_seconds": round(elapsed, 1)}
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {"video_id": video_id, "events": len(clips), "elapsed": elapsed, "frames": position}


def by_video(rows: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["video_id"]].append(row)
    return dict(sorted(grouped.items()))


def decode_stage(config: dict, cohort: str, rows: list[dict], shard_dir: Path, jobs: int) -> None:
    files = published_files(config)
    shard_dir.mkdir(parents=True, exist_ok=True)
    pending, missing, current = [], [], []
    for video_id, video_rows in by_video(rows).items():
        path = Path(video_rows[0]["video_path"])
        if {Path(row["video_path"]) for row in video_rows} != {path} or path != Path("data/raw/videos") / f"{video_id}.avi":
            raise ValueError(f"Unexpected source location for {video_id}")
        if not path.exists():
            missing.append(video_id)
            continue
        clips = [(row["clip_id"], int(row["start_frame"]), int(row["end_frame"]), int(row["scene"]), int(row["direction"]))
                 for row in video_rows]
        if shard_is_current(shard_dir, video_id, [clip[0] for clip in clips], config, path.stat().st_size):
            current.append(video_id)
            continue
        pending.append((video_id, str(path), clips, files[path.name]))
    print(f"DECODE {cohort}: {len(pending)} to decode, {len(current)} already done, {len(missing)} not on disk", flush=True)
    started, failures = time.monotonic(), []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(decode_video, video_id, path, clips, config, spec, str(shard_dir)): video_id
                   for video_id, path, clips, spec in pending}
        for future in as_completed(futures):
            try:
                result = future.result()
                print(f"FRAMES {result['video_id']}: {result['events']} events, {result['frames']} source frames read, "
                      f"{result['elapsed']:.1f}s; total elapsed {time.monotonic()-started:.1f}s", flush=True)
            except Exception as error:
                failures.append({"video_id": futures[future], "error": f"{type(error).__name__}: {error}"})
                print(f"FAILED {futures[future]}: {type(error).__name__}: {error}", flush=True)
    status = {"cohort": cohort, "decoded_now": len(pending) - len(failures), "already_done": len(current),
              "missing_videos": missing, "failures": failures, "elapsed_seconds": round(time.monotonic() - started, 1)}
    (shard_dir / "decode_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print("DECODE_DONE", json.dumps(status), flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} videos failed")


def load_shard(shard_dir: Path, video_id: str):
    array_path, metadata_path = shard_paths(shard_dir, video_id)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return np.load(array_path, mmap_mode="r", allow_pickle=False), metadata


def audit_stage(config: dict, rows: list[dict], shard_dir: Path, output_dir: Path, cohort: str) -> dict:
    legacy_path = Path(config["legacy_frame_cache"])
    legacy_ids = json.loads(legacy_path.with_suffix(".json").read_text(encoding="utf-8"))["clip_ids"]
    legacy_index = {clip_id: i for i, clip_id in enumerate(legacy_ids)}
    legacy = np.load(legacy_path, mmap_mode="r", allow_pickle=False)
    compared = matched = 0
    mismatched, per_video = [], {}
    for video_id in by_video(rows):
        if not shard_paths(shard_dir, video_id)[1].exists():
            continue
        frames, metadata = load_shard(shard_dir, video_id)
        overlap = [(i, legacy_index[c]) for i, c in enumerate(metadata["clip_ids"]) if c in legacy_index]
        if not overlap:
            continue
        same = sum(np.array_equal(frames[i], legacy[j]) for i, j in overlap)
        compared += len(overlap); matched += same
        per_video[video_id] = {"clips_compared": len(overlap), "identical": same}
        mismatched += [metadata["clip_ids"][i] for i, j in overlap if not np.array_equal(frames[i], legacy[j])][:5]
    result = {"reference": legacy_path.as_posix(), "clips_compared": compared, "identical_clips": matched,
              "mismatched_examples": mismatched, "per_video": per_video}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"step1_{cohort}_legacy_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"AUDIT {matched}/{compared} clips identical to the earlier sequential cache", flush=True)
    return result


def assemble_stage(config: dict, cohort: str, rows: list[dict], shard_dir: Path, output_dir: Path) -> None:
    groups = by_video(rows)
    missing = [video_id for video_id in groups if not shard_paths(shard_dir, video_id)[1].exists()]
    if missing:
        raise SystemExit(f"{len(missing)} videos have no shard yet: {' '.join(missing)}")
    target = output_dir / f"frames_{cohort}.npy"
    if target.exists():
        raise SystemExit(f"{target} already exists; it will not be overwritten")
    started = time.monotonic()
    shape = (len(rows), config["frame_count"], 224, 224, 3)
    partial = target.with_name(target.name + ".part")
    frames = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=shape)
    position = {row["clip_id"]: i for i, row in enumerate(rows)}
    filled = np.zeros(len(rows), dtype=bool)
    timings = {}
    for video_id in groups:
        shard, metadata = load_shard(shard_dir, video_id)
        if metadata["recipe"] != recipe(config) or set(metadata["clip_ids"]) != {r["clip_id"] for r in groups[video_id]}:
            raise ValueError(f"Shard for {video_id} does not match the manifest")
        for i, clip_id in enumerate(metadata["clip_ids"]):
            frames[position[clip_id]] = shard[i]
            filled[position[clip_id]] = True
        timings[video_id] = metadata["elapsed_seconds"]
    if not filled.all():
        raise ValueError("Assembled cache is incomplete")
    frames.flush(); del frames
    partial.replace(target)
    target.with_suffix(".json").write_text(json.dumps(recipe(config) | {"clip_ids": [r["clip_id"] for r in rows]}, indent=2) + "\n",
                                           encoding="utf-8")
    write_csv(output_dir / f"{cohort}_manifest.csv", rows)
    counts = {}
    for split in COHORT_SPLITS[cohort]:
        part = [row for row in rows if row["experiment_split"] == split]
        counts[split] = {"events": len(part), "violations": sum(row["label"] == "0" for row in part),
                         "videos": len({row["video_id"] for row in part}),
                         "matches_expected": None}
        expected = config["expected"][split]
        counts[split]["matches_expected"] = all(counts[split][k] == expected[k] for k in expected)
    cached = np.load(target, mmap_mode="r", allow_pickle=False)
    report = {"cohort": cohort, "frames_path": target.as_posix(), "shape": list(cached.shape), "counts": counts,
              "events_by_video": {v: len(g) for v, g in groups.items()},
              "violations_by_video": {v: sum(r["label"] == "0" for r in g) for v, g in groups.items()},
              "decode_seconds_by_video": timings, "decode_seconds_sum": round(sum(timings.values()), 1),
              "assemble_seconds": round(time.monotonic() - started, 1), "official_test_used": cohort == "test"}
    (output_dir / f"step1_{cohort}_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("ASSEMBLED", json.dumps({"shape": report["shape"], "counts": counts}), flush=True)


def samples_stage(config: dict, rows: list[dict], output_dir: Path, cohort: str, count: int) -> None:
    from PIL import Image, ImageDraw

    target = output_dir / f"frames_{cohort}.npy"
    frames = np.load(target, mmap_mode="r", allow_pickle=False)
    legacy_ids = set(json.loads(Path(config["legacy_frame_cache"]).with_suffix(".json").read_text(encoding="utf-8"))["clip_ids"])
    candidates = [i for i, row in enumerate(rows) if row["clip_id"] not in legacy_ids]
    chosen = sorted(random.Random(config["sample_seed"]).sample(candidates, count), key=lambda i: rows[i]["clip_id"])
    sample_dir = output_dir / "step1_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    thumb, header = 112, 22
    overview = Image.new("RGB", (thumb * 16, (thumb + header) * len(chosen)), "white")
    draw_overview = ImageDraw.Draw(overview)
    records = []
    for n, i in enumerate(chosen):
        row = rows[i]
        indices = sampled_frames(int(row["start_frame"]), int(row["end_frame"]), config["frame_count"])
        title = (f"{row['clip_id']} | {row['video_id']} | {row['experiment_split']} | {row['label_name']} | "
                 f"scene {row['scene']} dir {row['direction']} | frames {row['start_frame']}-{row['end_frame']}")
        sheet = Image.new("RGB", (224 * 4, 224 * 4 + 28), "white")
        ImageDraw.Draw(sheet).text((6, 7), title, fill="black")
        top = n * (thumb + header)
        draw_overview.text((4, top + 5), title, fill="black")
        for t in range(config["frame_count"]):
            image = Image.fromarray(np.asarray(frames[i, t]))
            sheet.paste(image, ((t % 4) * 224, 28 + (t // 4) * 224))
            overview.paste(image.resize((thumb, thumb), Image.Resampling.LANCZOS), (t * thumb, top + header))
        sheet.save(sample_dir / f"{row['clip_id']}.png")
        records.append({"clip_id": row["clip_id"], "video_id": row["video_id"], "split": row["experiment_split"],
                        "label_name": row["label_name"], "sampled_source_frames": indices})
    overview.save(sample_dir / "overview.png")
    (sample_dir / "samples.json").write_text(json.dumps({"seed": config["sample_seed"], "samples": records}, indent=2) + "\n",
                                             encoding="utf-8")
    print("SAMPLES", " ".join(r["clip_id"] for r in records), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["decode", "audit", "assemble", "samples"])
    parser.add_argument("--cohort", choices=sorted(COHORT_SPLITS), default="trainval")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    config = load_config()
    rows = cohort_rows(config, args.cohort)
    output_dir = Path(config["output_dir"])
    shard_dir = output_dir / "frame_shards" / args.cohort
    if args.stage == "decode":
        if not 1 <= args.jobs <= 16:
            parser.error("--jobs must be between 1 and 16")
        decode_stage(config, args.cohort, rows, shard_dir, args.jobs)
    elif args.stage == "audit":
        audit_stage(config, rows, shard_dir, output_dir, args.cohort)
    elif args.stage == "assemble":
        assemble_stage(config, args.cohort, rows, shard_dir, output_dir)
    else:
        samples_stage(config, rows, output_dir, args.cohort, args.samples)


if __name__ == "__main__":
    main()
