"""Probe SCRFD over existing MPS; compare old selection with the new host gate."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from frigate.data_processing.common.face.detector import MAX_LANDMARK_FIT_ERROR
from frigate.util.hailo_face import (
    ARCFACE_TEMPLATE,
    align_scrfd,
    scrfd_landmark_error,
    select_scrfd_face,
)
from frigate.util.hailo_models import HailoFaceModels
from frigate.util.hailo_mps import MPSModel


def main():
    """Run sequential detector-only requests without opening a gallery or database."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hef", required=True)
    parser.add_argument("--service-address", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-seconds", type=float, default=60)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or not 0 < args.max_seconds <= 300:
        parser.error("threshold must be (0,1]; max-seconds must be (0,300]")
    if len(args.images) > 100:
        parser.error("At most 100 images per run")
    output = Path(args.output)
    if output.exists():
        parser.error("Output already exists; use a new evidence path")
    # Never use direct-device inference, even in a container with /dev/hailo0.
    os.environ["HAILORT_SERVICE_ADDRESS"] = args.service_address
    os.environ["HAILO_CLIENT_NAME"] = "benchmark"
    os.environ["HAILO_MPS_ISOLATE_ENRICHMENT"] = "1"
    report = {
        "scope": "SCRFD plus host landmark rejection only; no identity/accuracy claim",
        "max_fit_error": MAX_LANDMARK_FIT_ERROR,
        "hef_sha256": hashlib.sha256(Path(args.hef).read_bytes()).hexdigest(),
        "fixtures": [],
        "complete": False,
    }
    # Controlled host-only mutation proves rejection; never sent to the NPU.
    malformed = ARCFACE_TEMPLATE.copy()
    malformed[3] = [38, 15]
    bad = np.array([0, 0, 300, 300, 0.99, *malformed.flatten()], np.float32)
    good = np.array([0, 0, 112, 112, 0.99, *ARCFACE_TEMPLATE.flatten()], np.float32)
    report["host_controls"] = {
        "collapsed_rejected": bool(np.isinf(scrfd_landmark_error(np.zeros((5, 2))))),
        "malformed_rejected": select_scrfd_face(np.array([bad])) is None,
        "valid_alternative_selected": bool(
            np.array_equal(select_scrfd_face(np.array([bad, good])), good)
        ),
    }
    model = None
    started = time.monotonic()
    try:
        model = MPSModel(args.hef, (640, 640, 3), "scrfd")
        owner = SimpleNamespace(detector=model)
        for filename in args.images:
            if time.monotonic() - started >= args.max_seconds:
                report["stopped_at_budget"] = True
                break
            path = Path(filename)
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable fixture: {path.name}")
            call = time.monotonic()
            # Exact production preprocessing, fallback, decoding and coordinate restoration.
            faces = HailoFaceModels.detect(owner, image, args.threshold)
            chosen = select_scrfd_face(faces)
            old = (
                max(faces, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
                if len(faces)
                else None
            )
            if chosen is not None:
                aligned = align_scrfd(image, chosen[5:].reshape(5, 2))
                assert aligned.shape == (112, 112, 3)
            report["fixtures"].append(
                {
                    "name": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "detector_and_host_ms": (time.monotonic() - call) * 1000,
                    "detections": len(faces),
                    "fit_errors": [
                        float(e) if np.isfinite(e) else None
                        for e in (
                            scrfd_landmark_error(r[5:].reshape(5, 2)) for r in faces
                        )
                    ],
                    "old_would_align": old is not None,
                    "new_would_align": chosen is not None,
                    "selection_changed": bool(
                        old is not None
                        and (chosen is None or not np.array_equal(old, chosen))
                    ),
                }
            )
        else:
            report["complete"] = True
    except Exception as error:
        report["error_type"] = type(error).__name__
        raise
    finally:
        # Persist results before SDK cleanup, which can be slow on HailoRT 4.21.
        report["elapsed_before_close_s"] = time.monotonic() - started
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if model is not None:
            model.close()
    if not all(report["host_controls"].values()):
        raise RuntimeError("Landmark rejection control failed")
    print(f"Evidence saved to {output}; complete={report['complete']}")


if __name__ == "__main__":
    main()
