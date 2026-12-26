# Optional alphanumeric PP-OCRv6 on Hailo-8

This backend recognizes digits and uppercase A-Z with a reduced 38-class head
(two blanks plus 36 characters). It is not the digits-only Model Zoo LPRNet,
and it does not support arbitrary scripts or multiline plates. PaddleOCR remains
the default. Frigate still supplies plate localization and retains its downstream
confidence, format, replacement-rule and known-plate matching gates.

## Prepare the model

Use the compiler setup in [the model build guide](building-hailo-models.md).
The recipe below targets DFC 3.31.0 and **Hailo-8**, not Hailo-8L. No Hailo-8L
compile or hardware validation is claimed. A GPU is needed for the level-4 recipe.

Download the [official PP-OCRv6-small export](https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/OCR/PaddleOCR/v6/2026-07-22/PP-OCRv6_small_rec_48x320_sim.zip).
Its SHA256 is `d806abd8744197894c0d4b82458d9fce3f52c53d44a8f5834f9cf0debc75288a`.
The preparation script checks the archive, ONNX and dictionary hashes before slicing.

```sh
python tools/hailo/prepare_ppocr.py PP-OCRv6_small_rec_48x320_sim.zip ppocr_plate.onnx
hailo parser onnx ppocr_plate.onnx --hw-arch hailo8 --har-path ppocr_plate.har --start-node-names x --end-node-names Add.204 -y
hailo optimize ppocr_plate.har --hw-arch hailo8 --calib-set-path plate_calibration.npy --model-script tools/hailo/ppocr.alls --output-har-path ppocr_plate.quantized.har
hailo compiler ppocr_plate.quantized.har --hw-arch hailo8 --output-dir output
```

The preparation script is recovered source logic; compilation commands are an
integration recipe, not a new compile reproduced for this PR. Verify your DFC
CLI help before running. Provide at least 1,024 representative **training-only**
plate crops as a uint8 BGR array `[N,48,320,3]`, prepared with
`frigate.util.hailo_experimental.ppocr_pixels`. Use the same `full` or `us_band`
profile for calibration and evaluation, and keep held-out evaluation plates out of
calibration. The original calibration corpus is not included, so neither identical
HEF bytes nor equivalent accuracy is guaranteed by these commands.

Check `hailortcli parse-hef` on the result: input uint8 NHWC `[48,320,3]`, output
raw logits `[1,40,38]`. Normalization is baked into the HEF. Compare the prepared
ONNX against the original model's retained head, then SDK_BIT_EXACT against hardware
on identical tensors, and verify decoded plate text. SDK_QUANTIZED alone is not an
exact hardware reference. No hardware accuracy claim is made by this PR.

## Enable in Frigate

Copy the compiled HEF into your model cache and compute its SHA256. There is no
public precompiled HEF download configured for this backend. In Settings > LPR,
select `hailo_ppocr`, fill the HEF path and hash, and restart. Equivalent YAML:

```yaml
lpr:
  enabled: true
  recognition_backend: hailo_ppocr
  hailo_recognition_model: /config/model_cache/hailo/ppocr_plate.hef
  hailo_recognition_sha256: REPLACE_WITH_64_LOWERCASE_HEX_CHARACTERS
  hailo_plate_profile: full
```

`full` retains the plate. `us_band` crops rows 22-80 percent, useful for some
single-line US plates but potentially destructive elsewhere. Neither profile
changes the existing PaddleOCR or LPRNet preprocessing. Scores are softmax over
38 classes and must not be assumed calibrated like stock PaddleOCR scores.
No face-gallery or semantic-index rebuild is required by this LPR setting.

## Bounded enrichment and optional fault containment

Persistent models remain configured across calls. A model admits one active call
and one waiter; further concurrent calls fail with TimeoutError. Queued requests
have a five-second admission deadline. Expired work never reaches the device.
`HAILO_MPS_QUEUE_TIMEOUT_SECONDS` adjusts that positive deadline. Optional
`HAILO_MPS_RATE_SCRFD`, `HAILO_MPS_RATE_EMBEDDING`, `HAILO_MPS_RATE_BIRD`,
`HAILO_MPS_RATE_LPR`, `HAILO_MPS_RATE_LPR_PPOCR`, `HAILO_MPS_RATE_SEMANTIC_IMAGE`
and `HAILO_MPS_RATE_SEMANTIC_TEXT` set maximum model calls per second; zero leaves
rate limiting disabled. These are per model client, not global service quotas or
whole face-pipeline rates. Object async scheduling is unchanged.

`HAILO_MPS_NATIVE_OUTPUTS=1` opts existing enrichment models into native UINT8/UINT16
output buffers and explicit `(code - zero_point) * scale` conversion. PP-OCR always
uses this path. NMS object outputs keep their existing FLOAT32 handling.

`HAILO_MPS_ISOLATE_ENRICHMENT=1` is an **experimental opt-in**: each enrichment model
owns its SDK handles in a spawned child. An SDK failure or 12-second IPC deadline
discards that child without native destructor calls; a later request can create a
fresh child after a five-second backoff. The failed request is never replayed.
Normal close also disconnects the child without native teardown, relying on the
vendor's disconnected-client/keepalive reclamation. This can delay device-memory
reclamation and is unsuitable for rapid model churn without hardware validation.
The parent Frigate enrichment process remains alive and becomes non-daemonic so
it can own SDK children. On Linux, children receive SIGKILL if their parent dies. Added IPC copies, process
memory, queue rejection behavior and throughput require measurement before enabling
it in production. Existing in-process ownership remains the default.

For explicit service-generation checking, enable isolation and choose one source:

- Bundled MPS: `HAILO_MPS_GENERATION_FILE=/run/hailort-service-generation`.
  The s6 service writes a new epoch before each native daemon start.
- External MPS with its dashboard enabled:
  `HAILO_MPS_GENERATION_URL=http://hailort-service:8080/api/generation`.
  The authenticated status response includes the service-wrapper epoch. Keep the
  existing `HAILO_DASHBOARD_TOKEN` when authentication is enabled. This does not
  bypass dashboard authentication or require publishing the port on the host.

When a configured epoch is unavailable, malformed or changes, the parent discards
its SDK child before submitting new work. A later request reconnects after backoff.
Epoch checks are opt-in and add a bounded status request to each model call for
external mode; their throughput cost requires measurement. A daemon restart not
managed by these wrappers cannot be detected through their epoch. Object detection
is outside this enrichment ownership path and still uses existing supervision.
The PR does not claim to fix the previously observed release hang or firmware-memory
pressure during repeated benchmark-client churn.

The external service healthcheck now calls the vendor version RPC without loading
a model. It distinguishes a responding daemon from an open TCP socket. It does not
prove inference progress. Model-call failures remain separate client diagnostics. Local model snapshots also
include `inference_stalled` when a published active call exceeds five seconds; an
idle configured model is not treated as stalled.

See [third-party notices](hailo-ppocr-notices.md).


## Validation for this PR

Portable tests cover CTC blanks/repeats, shape and hash/config admission, BGR
padding, native UINT16 dequantization, bounded queues, authenticated epochs, RPC
health, and SDK-child failure/recovery with a fake runtime. The new decoder also
returned all three expected synthetic strings from the supplied CPU ONNX and saved
bit-exact reference arrays. Those files were read locally, not added to the repo.
No Hailo execution, production deployment, general plate accuracy or memory-reclaim
stability test was performed for this PR. Hardware acceptance should exercise the
new recognizer alongside object, face, bird and Whisper clients and measure resource
reclamation through a controlled service restart before enabling isolation routinely.
