"""Paired Model Zoo ViT-B/32 image/text encoders through native MPS."""

import numpy as np

from frigate.const import MODEL_CACHE_DIR
from frigate.util.hailo_experimental import (
    clip_image_pixels,
    fetch_asset,
    normalize_embedding,
)
from frigate.util.hailo_mps import MPSModel


class HailoCLIPEmbedding:
    """Experimental Hailo-8 CLIP pair; no Jina vectors or CPU neural fallback."""

    def __init__(self):
        from pathlib import Path

        from tokenizers import Tokenizer

        root = Path(MODEL_CACHE_DIR) / "hailo" / "clip-vit-b32-v2.17"
        paths = {
            name: fetch_asset(root, name)
            for name in (
                "clip_image.hef",
                "clip_text.hef",
                "clip_tokenizer.json",
                "token_embedding_lut.npy",
                "text_projection.npy",
            )
        }
        self.tokenizer = Tokenizer.from_file(str(paths["clip_tokenizer.json"]))
        self.tokenizer.enable_truncation(max_length=77)
        self.tokenizer.enable_padding(length=77, pad_id=0, pad_token="!")
        self.lut = np.load(
            paths["token_embedding_lut.npy"], allow_pickle=False, mmap_mode="r"
        )
        self.projection = np.load(paths["text_projection.npy"], allow_pickle=False)
        if self.lut.shape != (49408, 512) or self.projection.shape != (512, 512):
            raise ValueError("CLIP token/projection contract mismatch")
        self.image = MPSModel(
            str(paths["clip_image.hef"]), (224, 224, 3), "semantic_image"
        )
        try:
            self.text = MPSModel(
                str(paths["clip_text.hef"]),
                (1, 77, 512),
                "semantic_text",
                input_dtype="float32",
            )
        except Exception:
            self.image.close()
            raise

    def __call__(self, inputs, embedding_type="text"):
        """Compute one native request per item and preserve caller ordering."""
        results = []
        for value in inputs:
            if embedding_type == "vision":
                raw = next(iter(self.image.run(clip_image_pixels(value)).values()))
                results.append(normalize_embedding(raw))
            elif embedding_type == "text":
                ids = np.asarray(self.tokenizer.encode(str(value)).ids, np.int64)
                if ids.shape != (77,) or not np.any(ids == 49407):
                    raise ValueError(
                        "CLIP tokenizer must produce 77 tokens including EOT"
                    )
                tensor = np.asarray(self.lut[ids], np.float32)[None]
                states = next(iter(self.text.run(tensor).values())).reshape(77, 512)
                end = int(np.flatnonzero(ids == 49407)[0])
                # Official Hailo Apps assets store the projection in OpenAI orientation.
                results.append(normalize_embedding(states[end] @ self.projection))
            else:
                raise ValueError("Unknown CLIP embedding type")
        return results

    def close(self):
        """Release both process-local clients."""
        self.text.close()
        self.image.close()
