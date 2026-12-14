"""Encode the assembled final frame cache with one frozen backbone (step 2).

  python scripts/extract_final_features.py --cohort trainval --backbone resnet18
  python scripts/extract_final_features.py --cohort trainval --backbone dinov2_vits14

Writes outputs/final/features_<cohort>_<backbone>.npz and a short report. The test cohort is
refused until the model and threshold lock file exists. For ResNet18 the clips shared with the
earlier temporal-comparison cache are compared with its stored features.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from crosswalk_data.features import BACKBONES, encode_frame_cache
from crosswalk_data.splits import read_manifest


def peak_memory() -> dict | None:
    """Peak private bytes (commit) and peak working set of this process on Windows. Pages of the
    memory-mapped frame cache count toward the working set but not toward private bytes."""
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return {"peak_private_gb": round(counters.PeakPagefileUsage / 2**30, 2),
                "peak_working_set_gb": round(counters.PeakWorkingSetSize / 2**30, 2)}
    except (AttributeError, OSError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", choices=["trainval", "test"], default="trainval")
    parser.add_argument("--backbone", choices=sorted(BACKBONES), required=True)
    args = parser.parse_args()
    config = json.loads(Path("configs/final_experiment.json").read_text(encoding="utf-8"))
    if args.cohort == "test" and not Path(config["lock_file"]).exists():
        raise SystemExit("Official test features are extracted only after the model and threshold are locked")
    output_dir = Path(config["output_dir"])
    rows = read_manifest(output_dir / f"{args.cohort}_manifest.csv")
    frames_path = output_dir / f"frames_{args.cohort}.npy"
    cache_path = output_dir / f"features_{args.cohort}_{args.backbone}.npz"
    started = time.monotonic()
    metadata = encode_frame_cache(frames_path, rows, config, cache_path, args.backbone)
    elapsed = time.monotonic() - started
    with np.load(cache_path, allow_pickle=False) as cache:
        features, labels = cache["features"], cache["labels"]
    report = {"cohort": args.cohort, "backbone": args.backbone, "cache": cache_path.as_posix(),
              "shape": list(features.shape), "finite": bool(np.isfinite(features).all()),
              "events": len(rows), "violations": int((labels == 0).sum()), "elapsed_seconds": round(elapsed, 1),
              "memory": peak_memory(), "frames_read": "np.load(mmap_mode='r'), 64-frame batches",
              "metadata": metadata, "official_test_used": args.cohort == "test"}
    if args.backbone == "resnet18" and args.cohort == "trainval":
        legacy_path = Path("outputs/temporal_preparation/features.npz")
        with np.load(legacy_path, allow_pickle=False) as legacy:
            legacy_index = {clip: i for i, clip in enumerate(legacy["clip_ids"].tolist())}
            shared = [(i, legacy_index[r["clip_id"]]) for i, r in enumerate(rows) if r["clip_id"] in legacy_index]
            new = features[[i for i, _ in shared]]
            old = legacy["features"][[j for _, j in shared]]
        difference = np.abs(new - old)
        report["legacy_resnet18_comparison"] = {
            "reference": legacy_path.as_posix(), "clips": len(shared),
            "bit_identical_clips": int(sum(np.array_equal(a, b) for a, b in zip(new, old))),
            "max_abs_difference": float(difference.max()), "mean_abs_difference": float(difference.mean()),
            "legacy_mean_abs_value": float(np.abs(old).mean())}
    (output_dir / f"step2_{args.cohort}_{args.backbone}_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                                               encoding="utf-8")
    print("FEATURES_DONE", json.dumps({k: v for k, v in report.items() if k != "metadata"}), flush=True)


if __name__ == "__main__":
    main()
