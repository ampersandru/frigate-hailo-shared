"""Download the optional, pinned Model Zoo R50 encoder without partial cache files."""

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
    target = Path(path)
    if target.exists():
        if file_sha256(target) != R50_SHA256:
            raise ValueError(
                "Cached ArcFace R50 HEF hash mismatch; refusing to load it"
            )
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    logger.info("Downloading ArcFace R50 HEF from Hailo Model Zoo")
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".arcface-r50-", suffix=".part", delete=False
        ) as output:
            temporary = Path(output.name)
            with urllib.request.urlopen(R50_URL, timeout=30) as response:
                size = 0
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > 40 * 1024 * 1024:
                        raise ValueError("ArcFace R50 download exceeds expected size")
                    output.write(chunk)
        if file_sha256(temporary) != R50_SHA256:
            raise ValueError("Downloaded ArcFace R50 HEF hash mismatch")
        os.replace(temporary, target)
        logger.info("ArcFace R50 HEF download verified and cached")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
