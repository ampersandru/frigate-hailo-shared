"""Build RGB NHWC uint8 calibration arrays from locally supplied images."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def make_calibration(
    directory: Path, size: int, limit: int, require_size: bool
) -> np.ndarray:
    """Use deterministic file order and the same RGB pixel range as the worker."""
    if size not in (112, 224, 640) or limit <= 0:
        raise ValueError("Use size 112, 224, or 640 and a positive image limit")
    images = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"Unable to read calibration image: {path}")
        if require_size and bgr.shape[:2] != (size, size):
            raise ValueError(f"Expected already-prepared {size}x{size} crop: {path}")
        if bgr.shape[:2] != (size, size):
            bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if len(images) >= limit:
            break
    if not images:
        raise ValueError("No calibration images found")
    return np.stack(images).astype(np.uint8)


def main() -> None:
    """Write a local calibration file; never download or publish input images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(112, 224, 640), required=True)
    parser.add_argument("--limit", type=int, default=1024)
    parser.add_argument("--require-size", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = make_calibration(args.images, args.size, args.limit, args.require_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, data, allow_pickle=False)
    print(
        f"Saved {args.output}: shape={data.shape}, dtype={data.dtype}, range=[{data.min()},{data.max()}]"
    )


if __name__ == "__main__":
    main()
