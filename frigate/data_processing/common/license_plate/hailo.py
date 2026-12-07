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
