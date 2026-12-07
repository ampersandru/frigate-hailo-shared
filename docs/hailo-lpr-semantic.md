# Draft: Model Zoo LPR and semantic embeddings

This feature branch adds **optional experimental** backends. Defaults remain
PaddleOCR and Jina. No production deployment or Hailo hardware test has been
performed for these new models. Native `hailort_service` is unchanged; clients
use the same process-local MPS ownership pattern as face and bird.

## Settings

### License plate recognition

In Settings > License plate recognition, enable LPR and select
**Plate recognition backend > hailo_lprnet**, then save and restart.

```yaml
lpr:
  enabled: true
  recognition_backend: hailo_lprnet
```

**This Model Zoo checkpoint recognizes only digits 0-9.** Its 11 output classes
are ten digits and the CTC blank. It cannot read alphabetic plate strings such
as FGJ235. Do not enable it for general US plates. The UI displays this warning.
The existing plate locator still runs on its original backend; only the OCR
recognizer uses Hailo. The native PaddleOCR text detector/orientation stages are
bypassed for this whole-plate recognizer. Normal Frigate plate format, minimum
length, confidence, replacement and known-plate logic remain downstream.

On first use, it downloads **Model Zoo v2.15 Hailo-8 LPRNet** to
`/config/model_cache/hailo/lprnet-v2.15/lprnet.hef`, checks its SHA256 and configures
it through MPS. Input is a plate crop resized bicubically to RGB 75x300 with
normalization in the HEF. The decoder follows Model Zoo's height mean and greedy
CTC repeat/blank rules. The pinned v2.15 HEF was observed by the operator to
expose `lprnet/avgpool1` with shape **1x19x11**, already height-pooled. The adapter
also accepts source-style 5x19x11 outputs and averages their height dimension;
both produce the same decoder input after pooling. The initial draft's gate
incorrectly required 5x19x11 and rejected the pinned HEF; the regression test
covers the observed pooled output and invalid permutations. No fallback to CPU OCR occurs if
the selected Hailo recognizer fails. Return to `paddleocr` and restart to disable.

## Image and text semantic search

In Settings > Semantic search, enable search and choose
**Semantic search model > hailo_clip_vit_b32**. For a populated index, enable
**Reindex on startup** under advanced settings before saving/restarting.

```yaml
semantic_search:
  enabled: true
  model: hailo_clip_vit_b32
  reindex: true  # explicit consent to rebuild incompatible historical vectors
```

This downloads the paired **Model Zoo v2.17 Hailo-8 CLIP ViT-B/32 image and text
HEFs** plus Hailo's official tokenizer, token lookup table and text projection.
All six files are SHA256 pinned in
[hailo_experimental_assets.json](../frigate/util/hailo_experimental_assets.json).
Models come directly from Model Zoo; supporting tokenizer/NumPy assets come
from Hailo's official application resource bucket. Total download is about
291 MB (decimal). Files stay under
`/config/model_cache/hailo/clip-vit-b32-v2.17/` and are verified/reused offline.
There is no GitHub weight mirror, compiler requirement or custom download URL.

Image processing is RGB, short-side bicubic resize and center crop to 224x224;
normalization is baked into the image HEF. Text tokenization, token lookup, EOT
selection and projection run on CPU. The transformer encoders run through Hailo
MPS; input to the text HEF is **float32 token embeddings**, never image bytes.
Each native model has independent buffers; calls remain serial per adapter.
This does not add async semantic batching or change object batching settings.

Both encoders produce the same 512-D CLIP space. Normalized vectors are zero
padded to 768 dimensions for Frigate's existing sqlite-vec schema; padding does
not change cosine similarity. It does **not** make CLIP and Jina compatible.
The index marker `.semantic-search-model.json` prevents mixing across that
boundary. If incompatible historical vectors exist, selection without explicit
startup reindex is rejected. With consent, the old vector tables are cleared
and upstream startup reindex regenerates available historical events. Original
events/media are preserved. Changing back to Jina also requires reindexing.
Back up the database first and review the index coverage if old thumbnails are
no longer retained. Model size/device overrides do not apply to this preset.

## Hardware acceptance gates before merging

- Parse each exact HEF and verify HAILO8 target and all input/output contracts.
- Test actual loading/inference on the deployed HailoRT 4.21 service. v2.17
  availability is not proof of compatibility with this older runtime.
- Confirm CLIP token lookup/projection assets match the encoder using a clean
  CPU reference, then assess held-out image/text retrieval and quantization loss.
- Confirm LPRNet reads representative digits-only plates, blanks and repeats;
  do not infer regional plate coverage from a successful inference.
- Test mixed object/face/bird/Whisper loads, timeouts, disconnect recovery,
  memory/temperature and clean client shutdown. Model allocation may exceed
  capacity when all models are configured together.
- Exercise UI selection, downloads, cache reuse, failed downloads and index
  migration in both directions. No automatic CPU neural fallback is implemented.

Software tests cover decoder math, RGB geometry, 512-to-768 cosine preservation,
float text admission, config choices and index-boundary consent. They do not
establish model accuracy, hardware support or production readiness.

## Upstream contracts and usage terms

- [LPRNet config](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.15/hailo_model_zoo/cfg/networks/lprnet.yaml)
  and [digits-only decoder](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.15/hailo_model_zoo/core/postprocessing/ocr_postprocessing.py).
- [CLIP image recipe](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/networks/clip_vit_b_32_image_encoder.yaml)
  and [text recipe](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/networks/clip_vit_b_32_text_encoder.yaml).
- [Official Hailo Apps CLIP implementation](https://github.com/hailo-ai/hailo-apps/tree/main/hailo_apps/python/pipeline_apps/clip).

Review original weight and software licenses before use. Direct download and
HEF compilation do not alter those terms. No weights are added to this PR.
