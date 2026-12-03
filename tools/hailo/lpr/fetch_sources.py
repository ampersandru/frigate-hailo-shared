"""Download Frigate 0.18.3 LPR sources at recorded upstream commits."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

REVISIONS = {
    "hawkeye217/yolov9-license-plates": "e3bc34b068d558430fa893638494bef4772b8a18",
    "hawkeye217/paddleocr-onnx": "dd143338456fc8f68367f6257565287ba070dc10",
}

REPOSITORIES = {
    "hawkeye217/yolov9-license-plates": [
        "models/yolov9-256-license-plates.onnx",
    ],
    "hawkeye217/paddleocr-onnx": [
        "models/v5/detection_v5-small.onnx",
        "models/classification.onnx",
        "models/v4/recognition_v4.onnx",
        "models/v4/ppocr_keys_v1.txt",
    ],
}


def download(url: str) -> bytes:
    """Read a public source with a bounded timeout."""
    with urlopen(
        Request(url, headers={"User-Agent": "frigate-hailo-shared"}), timeout=90
    ) as response:
        return response.read()


def main() -> None:
    """Resolve immutable source URLs and record downloaded hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"models": [], "hardware_verified": False}
    for repo, paths in REPOSITORIES.items():
        revision = REVISIONS[repo]
        for path in paths:
            url = f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"
            target = args.output / Path(path).name
            if target.exists():
                raise FileExistsError(f"Use an empty output directory: {target}")
            data = download(url)
            target.write_bytes(data)
            entry = {
                "file": target.name,
                "url": url,
                "revision": revision,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            report["models"].append(entry)
            print(json.dumps(entry), flush=True)
    (args.output / "sources.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
