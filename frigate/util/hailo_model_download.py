"""Download optional pinned Hailo models without partial cache files."""

import hashlib
import logging
import os
import tempfile
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)
R50_PATH = "/config/model_cache/hailo/arcface_r50.hef"
R50_URL = (
    "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/"
    "ModelZoo/Compiled/v2.15.0/hailo8/arcface_r50.hef"
)
R50_SHA256 = "c22b2fea961251023068166dc26b02039b2556559d846f5a4cd7cf4c0d38b0c9"
MFN_PATH = "/config/model_cache/hailo/arcface_mobilefacenet.hef"
MFN_URL = (
    "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/"
    "ModelZoo/Compiled/v2.15.0/hailo8/arcface_mobilefacenet.hef"
)
MFN_SHA256 = "d177f1e5fdceb889a61f980425796398bd847b96ed1580a642989f7867b7209e"
SCRFD_PATH = "/config/model_cache/hailo/scrfd_2.5g-v2.15.hef"
SCRFD_URL = (
    "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/"
    "ModelZoo/Compiled/v2.15.0/hailo8/scrfd_2.5g.hef"
)
SCRFD_SHA256 = "7625b68b15655193ce129f292272c0a3948a443e87a93874ab4517d2103ac01a"
BIRD_PATH = "/config/model_cache/hailo/bird_species.hef"
BIRD_LABEL_PATH = "/config/model_cache/bird/birdmap.txt"
BIRD_RELEASE_URL = (
    "https://github.com/ampersandru/frigate-hailo-shared/"
    "releases/download/bird-species-hailo8-v1"
)
BIRD_SHA256 = "3aea941764840ee98bd65c60235827c82f2a32fec8d8d00e9532b7ad8cbb862f"
BIRD_LABEL_SHA256 = "a16108dfe3f8daff015b87a97ab6a17e717b9b1bccd719f6d8f747746d7b9277"


def file_sha256(path: Path) -> str:
    """Hash cached weights with bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_r50_model(path: str, model_type: str) -> None:
    """Fetch only the selected preset's default Hailo-8 artifact, never custom paths."""
    if model_type != "arcface_r50" or Path(path) != Path(R50_PATH):
        return
    download_pinned(path, R50_URL, R50_SHA256, "ArcFace R50 HEF")


def ensure_mobilefacenet_model(path: str, model_type: str) -> None:
    """Fetch only the selected Model Zoo MobileFaceNet preset at its default path."""
    if model_type == "arcface_mobilefacenet" and Path(path) == Path(MFN_PATH):
        download_pinned(path, MFN_URL, MFN_SHA256, "ArcFace MobileFaceNet HEF")


def ensure_scrfd_model(path: str) -> None:
    """Fetch the default SCRFD detector from its original Hailo distribution."""
    if Path(path) == Path(SCRFD_PATH):
        download_pinned(path, SCRFD_URL, SCRFD_SHA256, "SCRFD 2.5G HEF")


def ensure_bird_model(path: str, labels: str, output_kind: str) -> None:
    """Download only the bundled bird preset and its exact ordered label map."""
    if Path(path) != Path(BIRD_PATH) or Path(labels) != Path(BIRD_LABEL_PATH):
        return
    if output_kind != "logits":
        raise ValueError("The downloadable bird preset requires output_kind: logits")
    download_pinned(
        path, f"{BIRD_RELEASE_URL}/bird_species.hef", BIRD_SHA256, "Bird HEF"
    )
    download_pinned(
        labels, f"{BIRD_RELEASE_URL}/birdmap.txt", BIRD_LABEL_SHA256, "Bird label map"
    )


def download_pinned(
    path: str, url: str, expected: str, name: str, max_bytes: int = 40 * 1024 * 1024
) -> None:
    """Verify cached or newly downloaded bytes before exposing a complete asset."""
    target = Path(path)
    if target.exists():
        if file_sha256(target) != expected:
            raise ValueError(f"Cached {name} hash mismatch; refusing to load it")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    logger.info("Downloading %s from %s", name, url)
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".hailo-download-", suffix=".part", delete=False
        ) as output:
            temporary = Path(output.name)
            with urllib.request.urlopen(url, timeout=30) as response:
                size = 0
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError(f"{name} download exceeds expected size")
                    output.write(chunk)
        if file_sha256(temporary) != expected:
            raise ValueError(f"Downloaded {name} hash mismatch")
        os.replace(temporary, target)
        logger.info("%s download verified and cached", name)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
