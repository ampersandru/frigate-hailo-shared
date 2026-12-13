"""Digits-only Model Zoo LPRNet, using existing plate localization."""

from pathlib import Path

import numpy as np

from frigate.const import MODEL_CACHE_DIR
from frigate.util.hailo_experimental import decode_lprnet, fetch_asset, lpr_pixels
from frigate.util.hailo_mps import MPSModel


class HailoLPRNet:
    """Recognize a plate crop; this checkpoint cannot produce alphabetic letters."""

    def __init__(self) -> None:
        path = fetch_asset(
            Path(MODEL_CACHE_DIR) / "hailo" / "lprnet-v2.15", "lprnet.hef"
        )
        self.model = MPSModel(str(path), (75, 300, 3), "lpr")

    def recognize(self, image: np.ndarray) -> tuple[str, list[float]]:
        """Return CTC text and per-character confidence for the existing gates."""
        result = next(iter(self.model.run(lpr_pixels(image)).values()))
        return decode_lprnet(result)

    def close(self) -> None:
        """Release the native model client."""
        self.model.close()


class HailoPPOCR:
    """Optional reduced alphanumeric PP-OCRv6 recognizer with a pinned local HEF."""

    def __init__(self, path: str | None, sha256: str | None, profile: str = "full"):
        from frigate.util.hailo_model_download import file_sha256

        if not path or not sha256:
            raise ValueError("hailo_ppocr requires a HEF path and SHA256")
        if file_sha256(Path(path)) != sha256:
            raise ValueError("PP-OCR HEF SHA256 mismatch")
        self.profile = profile
        self.model = MPSModel(str(path), (48, 320, 3), "lpr_ppocr", native_outputs=True)

    def recognize(self, image: np.ndarray) -> tuple[str, list[float]]:
        """Keep Frigate's downstream confidence and known-plate matching gates."""
        from frigate.util.hailo_experimental import decode_ppocr, ppocr_pixels

        result = next(iter(self.model.run(ppocr_pixels(image, self.profile)).values()))
        return decode_ppocr(result)

    def close(self) -> None:
        """Release the native model client."""
        self.model.close()
