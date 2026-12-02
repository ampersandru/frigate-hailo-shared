"""Exercise the worker IPC with valid inputs, optionally a real BGR person crop."""

import argparse
import concurrent.futures
import time

import cv2
import numpy as np

from frigate.util.hailo_face import align_scrfd
from frigate.util.hailo_shared import HailoClient


def main():
    """Check outputs, input rejection, reconnection, and optional face data flow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="/run/hailo-shared/worker.sock")
    parser.add_argument("--person-image")
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    if not 0 < args.seconds <= 600:
        parser.error("seconds must be in (0, 600]")
    client = HailoClient(args.endpoint)
    person = np.zeros((640, 640, 3), np.uint8)
    if args.person_image:
        person = cv2.imread(args.person_image)
        if person is None:
            raise ValueError("Unable to read person image")
    faces = client.request("face", person, threshold=0.5)
    if faces.ndim != 2 or faces.shape[1] != 15:
        raise ValueError("Invalid face result")
    aligned = np.zeros((112, 112, 3), np.uint8)
    if len(faces):
        best = max(faces, key=lambda face: face[4])
        aligned_bgr = align_scrfd(person, best[5:].reshape(5, 2))
        cv2.imwrite("hailo-smoke-aligned.jpg", aligned_bgr)
        aligned = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        print("Real face -> landmarks -> aligned RGB -> embedding path", flush=True)
    elif args.person_image:
        print(
            "No face detected; only synthetic embedding input will be tested",
            flush=True,
        )
    model = client.control("status")["models"]["object"]
    object_input = np.zeros(tuple(model["input_shape"]), np.uint8)
    object_options = {
        "model_sha256": model["sha256"],
        "metadata_sha256": model.get("metadata_sha256"),
    }
    operations = [("object", object_input), ("face", person), ("embedding", aligned)]
    end = time.monotonic() + args.seconds

    def run(operation, image):
        count = 0
        while time.monotonic() < end:
            result = client.request(
                operation, image, **(object_options if operation == "object" else {})
            )
            if operation == "object" and result.shape != (20, 6):
                raise ValueError("Invalid object output")
            if operation == "embedding" and (
                result.shape != (512,)
                or not np.isfinite(result).all()
                or not np.isclose(np.linalg.norm(result), 1, atol=1e-4)
            ):
                raise ValueError("Invalid embedding output")
            count += 1
        return operation, count

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(run, *operation) for operation in operations]
        for future in futures:
            print(future.result(), flush=True)
    try:
        client.request("embedding", np.zeros((10, 10, 3), np.uint8))
    except RuntimeError:
        print("Malformed shape rejected", flush=True)
    else:
        raise AssertionError("Malformed shape was accepted")
    result = client.request("embedding", aligned)
    if result.shape != (512,):
        raise ValueError("Valid request failed after rejected request")
    print("PASS: valid embedding succeeds after rejected input", flush=True)


if __name__ == "__main__":
    main()
