"""Step 4 test pipeline, run after configs/final_locked.json exists.

Waits until all 60 official test videos are in data/raw/videos, then runs, stopping at the first failure:
  prepare_final_frames.py decode/assemble --cohort test
  extract_final_features.py --cohort test --backbone <locked backbone>
  final_lock_and_test.py evaluate   (single evaluation; refuses if outputs/final/step4 exists)
"""

import json
from pathlib import Path
import subprocess
import sys
import time

from crosswalk_data.splits import read_manifest


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def run(*args: str) -> None:
    log("RUN " + " ".join(args))
    started = time.monotonic()
    code = subprocess.run([sys.executable, "-u", *args]).returncode
    log(f"EXIT {code} after {time.monotonic() - started:.1f}s: {' '.join(args)}")
    if code:
        raise SystemExit(f"Stopped: {' '.join(args)} failed")


def main() -> None:
    locked = json.loads(Path("configs/final_locked.json").read_text(encoding="utf-8"))
    videos = sorted({r["video_id"] for r in read_manifest(Path("manifests/cv1_test.csv"))})
    deadline = time.monotonic() + 4 * 3600
    while True:
        missing = [v for v in videos if not (Path("data/raw/videos") / f"{v}.avi").exists()]
        if not missing:
            break
        if time.monotonic() > deadline:
            raise SystemExit(f"Stopped: {len(missing)} test videos still missing")
        log(f"WAITING {len(videos) - len(missing)}/{len(videos)} test videos present")
        time.sleep(60)
    log(f"ALL {len(videos)} test videos present; locked {locked['backbone']} + {locked['head']} at {locked['threshold']:.6f}")
    run("scripts/prepare_final_frames.py", "decode", "--cohort", "test", "--jobs", "8")
    run("scripts/prepare_final_frames.py", "assemble", "--cohort", "test")
    run("scripts/extract_final_features.py", "--cohort", "test", "--backbone", locked["backbone"])
    run("scripts/final_lock_and_test.py", "evaluate")
    log("STEP4_DONE")


if __name__ == "__main__":
    main()
