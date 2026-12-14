"""Bring finished downloads into data/raw/videos and run step 1 as train/validation videos arrive.

Every interval: a source file named video_XXX.avi whose size equals the published size and that has
not changed for --settle seconds is MD5-checked against Figshare metadata, then hard-linked into
data/raw/videos (same volume, no copy; the download folder is left untouched). New train/validation
videos trigger `prepare_final_frames.py decode`; once all train/validation shards exist the script
runs audit, assemble and samples. Test videos are only linked, never decoded. Stops when every
needed video is linked and step 1 is assembled, or after --hours.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from crosswalk_data.splits import read_manifest


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def run(*args: str) -> int:
    log("RUN " + " ".join(args))
    code = subprocess.run([sys.executable, "-u", "scripts/prepare_final_frames.py", *args]).returncode
    log(f"EXIT {code}: {' '.join(args)}")
    return code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--settle", type=int, default=30)
    parser.add_argument("--hours", type=float, default=10)
    args = parser.parse_args()
    config = json.loads(Path("configs/final_experiment.json").read_text(encoding="utf-8"))
    specs = {}
    for path in config["published_metadata"]:
        for spec in json.loads(Path(path).read_text(encoding="utf-8"))["files"]:
            specs[spec["name"]] = spec
    trainval = sorted({r["video_id"] for split in ("train", "validation")
                       for r in read_manifest(Path(config[f"{split}_manifest"]))})
    test = sorted({r["video_id"] for r in read_manifest(Path(config["test_manifest"]))})
    videos_dir = Path("data/raw/videos")
    shard_dir = Path(config["output_dir"]) / "frame_shards" / "trainval"
    assembled = Path(config["output_dir"]) / "frames_trainval.npy"
    rejected = {}
    deadline = time.monotonic() + args.hours * 3600
    log(f"WATCH {args.source} for {len(trainval)} train/validation and {len(test)} test videos")
    while time.monotonic() < deadline:
        linked = []
        for video_id in trainval + test:
            name = f"{video_id}.avi"
            target, source = videos_dir / name, args.source / name
            if target.exists() or not source.exists():
                continue
            stat = source.stat()
            if stat.st_size != specs[name]["size"] or time.time() - stat.st_mtime < args.settle:
                continue
            if rejected.get(name) == stat.st_mtime:
                continue
            with source.open("rb") as stream:
                md5 = hashlib.file_digest(stream, "md5").hexdigest()
            if md5 != specs[name]["computed_md5"]:
                rejected[name] = stat.st_mtime
                log(f"MD5_MISMATCH {name}: {md5} instead of the published {specs[name]['computed_md5']}")
                continue
            os.link(source, target)
            linked.append(video_id)
            log(f"LINKED {name} ({'test' if video_id in test else 'train/validation'}; size and MD5 match Figshare)")
        present_tv = [v for v in trainval if (videos_dir / f"{v}.avi").exists()]
        present_te = [v for v in test if (videos_dir / f"{v}.avi").exists()]
        if any(v in trainval for v in linked):
            run("decode", "--cohort", "trainval", "--jobs", "8")
            log(f"STATUS train/validation {len(present_tv)}/{len(trainval)} on disk, "
                f"{sum((shard_dir / f'{v}.json').exists() for v in trainval)}/{len(trainval)} decoded; "
                f"test {len(present_te)}/{len(test)} on disk")
        elif linked:
            log(f"STATUS test {len(present_te)}/{len(test)} on disk")
        all_decoded = all((shard_dir / f"{v}.json").exists() for v in trainval)
        if all_decoded and not assembled.exists():
            if run("audit", "--cohort", "trainval") == 0 and run("assemble", "--cohort", "trainval") == 0:
                run("samples", "--cohort", "trainval")
                log("STEP1_READY")
        if assembled.exists() and len(present_tv) == len(trainval) and len(present_te) == len(test):
            log("ALL_INPUTS_READY: every train/validation and test video is linked; step 1 assembled")
            return
        time.sleep(args.interval)
    log("STOPPED: time limit reached")


if __name__ == "__main__":
    main()
