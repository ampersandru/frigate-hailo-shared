# frigate-hailo-shared installation and migration

This independent fork targets Frigate 0.18.3, upstream commit
`a19e23ae2dd3dd1082bf82a0ad5d2b62a5813676`. It adds a single-owner Hailo worker,
object detection with compatible Frigate+ model selection, SCRFD/MobileFaceNet face
recognition, optional bird classification, and chip/model telemetry.

LPR and custom object/state classification are native Frigate implementations.
There are no Hailo backend options for them. Semantic-search image/text embeddings
also retain their native backend. Models stay configured while the worker lives;
HailoRT schedules requests. The implementation submits one request at a time per
model, not a deep asynchronous object pipeline.

## Build

```bash
docker build -f docker/hailo-shared/Dockerfile \
  -t frigate-hailo-shared:0.18.3-v6 .
```

The Dockerfile builds the web UI and runs the shared-Hailo backend tests, config
translation generator, and API schema generator in the Linux base image. A manual
GitHub Actions check is supplied to build/test this image without publishing it.
No model binaries or keys are needed for the mocked build-time tests.

## Services and ownership

Use the two-service example in `docker/hailo-shared/compose.yaml` as a template,
not a replacement for an existing live stack. The worker alone receives
`/dev/hailo0`. Frigate receives the Unix socket volume and its normal video devices,
config, database, and media mounts. Both services must use the same fork image.
The worker's socket volume is writable and persists `models-state.json`; its
restart policy is required for settings-induced model changes.

Provide a manifest with the existing pinned `object`, `scrfd`, and `embedding`
models. The example manifest specifies paths and SHA256s, not downloads. Obtain
models under their own licenses; see `MODEL_LICENSES.md`. The defaults have been
exercised on a Hailo-8 with HailoRT/driver 4.21.0. Other devices/toolchains need
their own validation. Do not run a second process that independently owns the card.

Chip temperatures are actual supported device readings. Unsupported power/sensor
queries show unavailable; worker memory/CPU and per-model counters are distinct
from chip utilization. Changing model loading restarts the worker and briefly
interrupts detection. Historical native teardown crashes are not claimed fixed.

## Face settings

For a fresh installation, supply an already acquired, compatible object HEF as
the manifest's fallback `object` entry before starting the worker. Start from a
working stock Hailo installation or stage an authorized Frigate+ Hailo download
first; an empty cache cannot satisfy a missing fallback file. Do not expect the
worker to download that fallback or bypass its hash check.

For model preparation, see [building face and bird HEFs](building-hailo-models.md).

Settings > Face recognition has one model selector: **Small**, **Large**, **Hailo**.
Small and Large select the native backends. Hailo reveals advanced socket settings:

```yaml
face_recognition:
  enabled: true
  model_size: hailo
  hailo:
    endpoint: /run/hailo-shared/worker.sock
```

`model_size: hailo` supplies the default socket when the advanced block is omitted.
Face model keys and hashes are fixed by the worker's `scrfd` and `embedding`
manifest entries, rather than duplicated in the face UI. The worker must load both.
Keep thresholds and gallery unchanged during an image upgrade. The face backend
uses its model-specific in-memory embeddings and existing enrollment images.

The v5 syntax with `hailo: {endpoint: ...}` and `model_size: small/large` is accepted
and normalized to `model_size: hailo`. Switching the UI back to Small/Large clears
the advanced Hailo block. Restart Frigate after changing backend or socket.

## Bird settings

Bird classification is disabled by default. Once enabled, the UI displays **Use
Hailo for bird classification**, off by default. Turning it on reveals advanced
socket, worker model key, and SHA256 settings. Selecting an available worker model
fills its SHA256; users can also preconfigure a model manually.

```yaml
classification:
  bird:
    enabled: true
    threshold: 0.9
    background_index: 964
    hailo:
      endpoint: /run/hailo-shared/worker.sock
      model: bird_species
      sha256: YOUR_REAL_64_CHARACTER_LOWERCASE_HEF_SHA256
      input_layout: nhwc
```

Remove/set `hailo: null` to use native bird classification. Native custom
classifiers under `classification.custom` are unaffected. Advanced fields are
not mandatory for native bird classification.

The worker's bird entry uses `kind: tensor`, `input_shape: [224,224,3]`,
`input_dtype: uint8`, ordered `labels`, and `output_kind: logits` or `probabilities`.
It is the compiled output's actual semantics that choose output_kind; the bird
adapter applies softmax only for logits. Its normalization must be baked into the
HEF for RGB uint8 input. Arbitrary float32/OCR tensor contracts are not supported.
Background index 964 is for the demonstrated 965-class model; use the correct
index or null for another label set. A score of 0.88 is rejected by threshold 0.9.

Restart the sole worker after changing the manifest, then restart Frigate after
changing its backend settings. Refresh the bind mount by recreating the worker if
the manifest was atomically replaced as a single-file bind mount. Bird inference
runs only on tracked `bird` objects; an idle counter does not imply a model unload.

## Frigate+ object models

Use `type: hailo_shared` and `model.path: plus://YOUR_HAILO_MODEL_ID`. Request the
artifact for the exact physical Hailo device, not an OpenVINO/ONNX variant.
The Frigate container performs authenticated downloads using its existing secret.
Mount that same parent model cache at `/config/model_cache` in the worker, read-only
there and writable in Frigate. The worker needs no API key.

The detector verifies both HEF and metadata hashes, selects the cached model,
persists it, and requests a supervised worker restart. Object requests include
model identities to prevent stale COCO results being decoded with Plus labels.
Supported object contracts are RGB NHWC uint8 at 320 or 640 square, with a single
Hailo NMS-by-class output. The model picker recognizes Hailo compatibility.

## Upgrade from v5

1. Back up the stack definition, working images, config, manifest, and normal
   consistent database backup. Preserve the current mounts, cameras, models,
   worker selection state, gallery, and secrets.
2. Remove `lpr.hailo` and every `classification.custom.*.hailo` block if present.
   These are rejected by the restored native schemas; do not remove native LPR
   settings or any trained classifier files. Bird `output_axes`/`output_shape`
   options from early v5 experiments must also be removed if present.
3. Remove any LPR/custom/OCR entries from the worker manifest. Keep the object,
   face, and working bird entries. Optional worker entries now require the bird
   uint8/224x224/labels contract.
4. Build v6 and validate the full configuration using the actual Linux image.
   The source pack's Windows checks do not replace image-build or NAS validation.
5. Update both services through the existing stack manager during a short planned
   interruption. Do not change project names/volumes just to match the example.
   Ensure exclusive Hailo and database ownership.
6. Verify actual saved settings and UI behavior, object/face/bird completions,
   camera health, sensor availability, and a bird fixture through the real adapter.
   Distinguish a fixture result from a live-camera classification event.
7. If startup/detection regresses, restore the old image/config/manifest together.
   Native model options removed in v6 must not leak back into the v6 config.

## Contributing and release preparation

Preserve the upstream MIT license and notices. Describe this as an independent
fork and keep model-weight licenses separate. Do not publish caches, model
binaries, user config/media, or secrets. Before a public release, complete the
Linux image tests, generate/commit config translations and API specification, and
record hardware validation. Generate docs with `generate_config_translations.py`
and `generate_api_auth_spec.py`; do not manually edit generated output.

The manual GitHub workflow exports `generated-fork-docs` after a successful Linux
image build. Download and review that artifact, then copy its `docs/static` and
`web/public/locales/en/config` files to the corresponding source paths and commit
them. No models or credentials are included in that generated-docs artifact.

Use the scoped `web/vitest.hailo.config.ts` tests plus the production web build.
The fork's local source package includes a reviewable patch, not a published image
or a claim that all supported Hailo variants have been tested.
