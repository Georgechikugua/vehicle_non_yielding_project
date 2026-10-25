"""Fetch the pinned reference files, annotation archives and one development video."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.client import HTTPException
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from urllib.request import Request, urlopen


def download(url, target, limit, size=None, md5=None):
    if target.exists() and (size is None or target.stat().st_size == size):
        if md5 is None:
            return
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() == md5:
                return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    print(f"Downloading {target.as_posix()}", flush=True)
    total = 0
    with urlopen(Request(url, headers={"User-Agent": "Crosswalk-Course-Project/0.1"}), timeout=60) as response, partial.open("wb") as stream:
        while chunk := response.read(2 * 1024 * 1024):
            total += len(chunk)
            if total > limit:
                raise ValueError(f"Download exceeds configured size limit: {target}")
            stream.write(chunk)
    if size is not None and total != size:
        raise ValueError(f"Unexpected download size for {target}: {total} instead of {size}")
    if md5 is not None:
        with partial.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != md5:
                raise ValueError(f"Download checksum differs from the published file: {target}")
    partial.replace(target)


def download_ranged(url, target, limit, size, md5, chunk_size):
    """Resume a contiguous partial file; promote it only after the official MD5 passes."""
    if size > limit:
        raise ValueError(f"File exceeds the configured size limit: {target}")
    if target.exists() and target.stat().st_size == size:
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() == md5:
                return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    failures = 0
    while (start := partial.stat().st_size if partial.exists() else 0) < size:
        end = min(size-1, start+chunk_size-1)
        separator = "&" if "?" in url else "?"
        ranged_url = f"{url}{separator}crosswalk_range={start}-{end}"
        try:
            request = Request(ranged_url, headers={"User-Agent": "Crosswalk-Course-Project/0.1", "Range": f"bytes={start}-{end}"})
            with urlopen(request, timeout=40) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise ValueError(f"Server returned an unexpected byte range for {target.name}")
                remaining = end-start+1
                with partial.open("ab") as stream:
                    while remaining:
                        chunk = response.read(min(1024*1024, remaining))
                        if not chunk:
                            raise OSError("Incomplete ranged response")
                        stream.write(chunk)
                        remaining -= len(chunk)
            failures = 0
            print(f"RANGE {target.name}: {end+1}/{size} bytes", flush=True)
        except (OSError, HTTPException) as error:
            failures += 1
            if failures >= 3:
                raise
            print(f"Retrying {target.name} after {type(error).__name__}; preserving downloaded prefix", flush=True)
    if partial.stat().st_size != size:
        raise ValueError(f"Partial file has an unexpected size: {target}")
    with partial.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != md5:
            raise ValueError(f"Download checksum differs from the published file: {target}")
    partial.replace(target)


def extract_archive(archive, target, member_pattern):
    tar = shutil.which("tar")
    if tar is None:
        raise ValueError("A libarchive-based tar command with RAR support is required")
    names = subprocess.check_output([tar, "-tf", str(archive)], text=True).splitlines()
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not re.fullmatch(member_pattern, path.as_posix()):
            raise ValueError(f"Unexpected archive member: {name}")
    listing = subprocess.check_output([tar, "-tvf", str(archive)], text=True).splitlines()
    if any(line and line[0] not in ("-", "d") for line in listing):
        raise ValueError("Archive contains an unsupported member type")
    subprocess.run([tar, "-xf", str(archive), "-C", str(target)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data_sources.json"))
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--experiment", type=Path, help="experiment JSON with train_videos and validation_videos")
    parser.add_argument("--max-video-mib", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--range-mib", type=int, default=0, help="resume video downloads with HTTP byte ranges (0 uses full-file requests)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    reference = Path("data/reference/crosswalk")
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    for name in config["reference_files"]:
        url = f"https://raw.githubusercontent.com/Nanasaki-Ai/Crosswalk/{config['upstream_revision']}/{name}"
        download(url, reference / name, 3 * 1024 * 1024)
    for key in ("annotations", "event_locations"):
        spec = config[key]
        download(spec["url"], raw / spec["filename"], 25 * 1024 * 1024, size=spec["size"])
    extract_archive(raw / config["annotations"]["filename"], raw,
                    r"annotations(?:/video_\d{3}(?:/\d+\.json)?)?")
    extract_archive(raw / config["event_locations"]["filename"], raw,
                    r"filtering_woatt_summary(?:/video_\d{3}_woatt_(?:top|bot)\.txt)?")
    if not args.skip_video:
        metadata_path = reference / "figshare_part1.json"
        download(f"https://api.figshare.com/v2/articles/{config['figshare_article']}", metadata_path, 3 * 1024 * 1024)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        requested = [config["development_video"]]
        if args.experiment:
            experiment = json.loads(args.experiment.read_text(encoding="utf-8"))
            requested = [name + ".avi" for name in experiment["train_videos"] + experiment["validation_videos"]]
        by_name = {file["name"]: file for file in metadata["files"]}
        items = [by_name[name] for name in requested]
        limit = args.max_video_mib * 1024 * 1024
        if not 1 <= args.jobs <= 4 or limit <= 0 or not 0 <= args.range_mib <= 64:
            raise ValueError("Use 1–4 workers, a positive size limit and a range size of 0–64 MiB")
        if any(item["size"] > limit for item in items):
            raise ValueError("A requested video exceeds the configured per-file limit")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            fetch = download_ranged if args.range_mib else download
            extra = [args.range_mib*1024*1024] if args.range_mib else []
            pending = {pool.submit(fetch, item["download_url"], raw / "videos" / item["name"],
                                   limit, item["size"], item["computed_md5"], *extra): item for item in items}
            for future in as_completed(pending):
                future.result()
                print(f"Verified {pending[future]['name']}", flush=True)
    print("Requested data is ready; run crosswalk-data index next.")


if __name__ == "__main__":
    main()
