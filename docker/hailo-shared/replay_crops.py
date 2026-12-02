"""Replay BGR crops through the worker or the matching official SCRFD ONNX."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from frigate.util.hailo_face import decode_scrfd, prepare_scrfd, restore_scrfd
from frigate.util.hailo_shared import HailoClient


def onnx_faces(session, image, mode, threshold):
    """Evaluate the exact ONNX with the HEF-equivalent normalization."""
    if mode == "stretch640":
        rgb = cv2.cvtColor(cv2.resize(image, (640, 640)), cv2.COLOR_BGR2RGB)
        resized_shape = (640, 640)
    else:
        rgb, resized_shape = prepare_scrfd(image, int(mode))
    tensor = ((rgb.astype(np.float32) - 127.5) / 128).transpose(2, 0, 1)[None]
    outputs = dict(
        zip(
            [output.name for output in session.get_outputs()],
            session.run(
                None, {session.get_inputs()[0].name: np.ascontiguousarray(tensor)}
            ),
            strict=True,
        )
    )
    maps = []
    max_score = 0.0
    for stride in (8, 16, 32):
        size = 640 // stride
        score = outputs[f"score_{stride}"]
        max_score = max(max_score, float(score.max()))
        maps.extend(
            [
                outputs[f"bbox_{stride}"].reshape(size, size, 8),
                score.reshape(size, size, 2),
                outputs[f"kps_{stride}"].reshape(size, size, 20),
            ]
        )
    faces = restore_scrfd(decode_scrfd(maps, threshold), image.shape, resized_shape)
    return faces, max_score


def main():
    """Write reproducible counts and annotated images, with an explicit backend."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", required=True, help="Directory containing crop*.png"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--onnx", help="Official scrfd_2.5g_bnkps.onnx for CPU comparison"
    )
    parser.add_argument("--endpoint", default="/run/hailo-shared/worker.sock")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--expect-faces", action="store_true")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("threshold must be in (0, 1]")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.inputs).glob("crop*.png"))
    if not files:
        parser.error("No crop*.png inputs found")
    session = None
    client = None
    if args.onnx:
        import onnxruntime as ort

        session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    else:
        client = HailoClient(args.endpoint)
    report = []
    failed = False
    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("Unable to read crop")
        modes = ("stretch640", "640", "320") if session else ("worker",)
        found = {}
        for mode in modes:
            if session:
                faces, max_score = onnx_faces(session, image, mode, args.threshold)
            else:
                # The face RPC contract is BGR, exactly as cv2.imread returns it.
                # The worker performs the only BGR-to-RGB conversion.
                faces = client.request("face", image, threshold=args.threshold)
                max_score = None  # RPC exposes post-NMS detections, not raw maxima.
            found[mode] = faces
            row = {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "backend": "onnx-fp32" if session else "hailo-worker",
                "mode": mode,
                "shape": list(image.shape),
                "threshold": args.threshold,
                "faces": len(faces),
                "max_raw_score": max_score,
                "detections": faces.tolist(),
            }
            report.append(row)
            print(json.dumps(row), flush=True)
            annotated = image.copy()
            for face in faces:
                x1, y1, x2, y2 = face[:4].astype(int)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 1)
                for x, y in face[5:].reshape(5, 2).astype(int):
                    cv2.circle(annotated, (int(x), int(y)), 1, (0, 0, 255), -1)
            cv2.imwrite(str(output / f"{path.stem}-{mode}.png"), annotated)
        expected = (
            found["640"]
            if session and len(found["640"])
            else found.get("320", found.get("worker"))
        )
        failed |= expected is None or not len(expected)
    (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.expect_faces and failed:
        raise SystemExit("At least one crop had no face at the fixed threshold")


if __name__ == "__main__":
    main()
