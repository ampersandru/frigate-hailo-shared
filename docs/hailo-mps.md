# Native HailoRT multi-process service (experimental)

Use the primary **`hailo-mps-parallel`** branch for this guide. It includes bundled and external native MPS plus optional async object requests; switching to the historical `hailo-mps` branch is unnecessary. [Earlier implementations and tested checkpoints](hailo-checkpoints.md) are retained as tags.

The implementation includes upstream Frigate **v0.19.0-beta1**, rather than layering another transport over the earlier shared-worker fork. Each detector/enrichment process opens a native HailoRT service client. Hailo's daemon owns the device and schedules configured models. There is no Frigate inference sidecar, custom socket protocol, model manifest, or required hash field.

This is an experimental implementation. A user reported successful native-MPS object detection and face recognition on a Hailo-8 on December 3, 2026; see the [reported setup, measurements and limits](../README.md#user-reported-hailo-8-results). Bird was configured but had no completed calls. Local software tests use a simulated SDK. Verify model outputs, mixed workloads, restart recovery and clean shutdown on your own hardware before relying on it. Concurrent requests are scheduled by the device; this does not promise simultaneous execution of different networks or a particular throughput gain.

## Supported settings

- Object detection retains the native `hailo8l` detector, including its existing Frigate+ handling. Set `multi_process_service: true` for service access. An explicit object model path is required in MPS mode. No model compilation or architecture conversion is performed.
- Face recognition's model selector offers **Small**, **Large**, and **Hailo**. Hailo reveals advanced paths for SCRFD and the face encoder. Models remain configured between calls.
- Bird classification retains its normal enable switch. When enabled, an optional **Use Hailo** switch (off by default) reveals the HEF path, ordered labels file, and output semantics.
- Selecting enabled Hailo face/bird processing automatically enables MPS on any configured Hailo object detectors. An object detector using OpenVINO can also coexist with Hailo enrichments.
- LPR, semantic image/text embeddings, and custom object classifications retain upstream behavior. They are not accelerated by these changes.

Saving a backend or model-path change requires a Frigate restart. Native face selections remove the Hailo configuration block. The service must be available; failure does not silently fall back to CPU.

## Bring compatible models

### Automatic SCRFD detector download

Selecting Hailo face recognition downloads missing SCRFD 2.5G weights directly
from Hailo at the default `/config/model_cache/hailo/scrfd_2.5g-v2.15.hef`
path on restart. This works with either the existing ResNet-100 or optional R50
encoder. The download is the same artifact previously tested in this fork:
SHA256 `7625b68b15655193ce129f292272c0a3948a443e87a93874ab4517d2103ac01a`,
3,263,919 bytes, [Model Zoo v2.15 Hailo-8 SCRFD](https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.15.0/hailo8/scrfd_2.5g.hef).
Cached files are hash-verified and reused offline. Custom paths are never
downloaded or overwritten. The preset targets Hailo-8, not Hailo-8L.

No SCRFD weights are mirrored in this GitHub repository. Review the original
[InsightFace model usage terms](https://github.com/deepinsight/insightface/tree/master/model_zoo);
a direct download does not grant additional usage or redistribution rights.

### Optional Model Zoo ArcFace R50

In the face settings select **Hailo**, then choose the face encoder:
**ArcFace ResNet-100 (existing model)** or **ArcFace R50 (Hailo Model Zoo)**.
Existing configurations keep ResNet-100 and their current HEF path.

Selecting R50 sets `/config/model_cache/hailo/arcface_r50.hef`. On the next
Frigate restart, a missing file at that default path is downloaded directly
from Hailo and verified before being atomically installed in the persistent cache.
Subsequent starts reuse the verified cache without a network request. No compiler
or calibration is needed for this precompiled encoder. SCRFD is still required; its default path also downloads directly from Hailo. Custom paths are never downloaded or overwritten automatically.

```yaml
face_recognition:
  enabled: true
  model_size: hailo
  hailo:
    recognition_model_type: arcface_r50
    # recognition_model is optional; defaults to the auto-download cache path
    detection_model: /config/model_cache/hailo/scrfd_2.5g-v2.15.hef
```

The pinned download is [Model Zoo v2.15 Hailo-8 arcface_r50.hef](https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.15.0/hailo8/arcface_r50.hef),
31,192,912 bytes, SHA256
`c22b2fea961251023068166dc26b02039b2556559d846f5a4cd7cf4c0d38b0c9`.
Hailo lists this release as compiled with DFC 3.31.0. The automatic preset is
**Hailo-8 only**, not Hailo-8L. Do not rename it to retarget the architecture.
For Hailo-8L use a separately validated matching artifact and a custom path.
Downloads require Internet access and writable cache storage; failures or a
cached hash mismatch prevent this encoder from loading instead of falling back
to another model. A mismatched cached file must be inspected and removed or
replaced explicitly. Weight usage terms still apply; downloading from Hailo
does not change upstream licensing.

Restarting creates a new in-memory gallery by re-embedding saved face images
through the selected encoder. Original enrolled images are preserved, and CPU,
R100 and R50 vectors are not mixed. Validate thresholds and recognition quality
after switching models. R50's download and software path are verified; its
hardware inference and recognition in this fork still need testing.

### Optional MobileFaceNet encoder

Select **Hailo > MobileFaceNet (2.04M parameters, Model Zoo)**, save and restart.
It uses the same SCRFD five-point alignment and 512-D embedding adapter, but
rebuilds gallery vectors in MobileFaceNet's own space from saved enrollment images.
R50 and ResNet-100 remain selectable. Thresholds and accuracy need validation
for each encoder; do not compare vectors across them.

The default `/config/model_cache/hailo/arcface_mobilefacenet.hef` downloads from
[Model Zoo v2.15 Hailo-8](https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.15.0/hailo8/arcface_mobilefacenet.hef),
SHA256 `d177f1e5fdceb889a61f980425796398bd847b96ed1580a642989f7867b7209e`,
3,552,250 bytes. It is verified and cached; custom paths are never overwritten.
The [official model table](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.15/docs/public_models/HAILO8/HAILO8_face_recognition.rst)
lists **MobileFaceNet 2.04M** and **ArcFace R50 31.0M** parameters. R50 means
50 layers, not 50 million parameters. The MobileFaceNet preset's download and
software contracts are verified; hardware recognition still needs testing.

```yaml
face_recognition:
  enabled: true
  model_size: hailo
  hailo:
    recognition_model_type: arcface_mobilefacenet
```

### Optional automatic bird model download

Enable **Bird classification**, then **Use Hailo for bird classification**.
Keep both default advanced paths and `output_kind: logits`, save and restart
Frigate. It downloads the bird HEF and matching 965-class labels from
[this fork's bird model release](https://github.com/ampersandru/frigate-hailo-shared/releases/tag/bird-species-hailo8-v1),
verifies both SHA256 hashes and caches them under `/config/model_cache/`.
No compiler, calibration set or Hailo developer account is needed for this
prebuilt bird preset. It is **Hailo-8 only**, not Hailo-8L. Classification refines
an already detected `bird`; ensure the object model detects birds and `bird` is
in the relevant camera's `objects.track`.

```yaml
classification:
  bird:
    enabled: true
    background_index: 964
    hailo: {}  # default HEF, labels and logits settings enable the download
```

The release contains the historical compiled model supplied by the operator:
HEF SHA256 `3aea941764840ee98bd65c60235827c82f2a32fec8d8d00e9532b7ad8cbb862f`;
labels SHA256 `a16108dfe3f8daff015b87a97ab6a17e717b9b1bccd719f6d8f747746d7b9277`.
It is not a new build of the QDQ-preserving ONNX candidate in the build guide.
The original conversion removed activation requantization operations; numerical
equivalence and broad/live species accuracy are not established. Treat this as
an experimental test artifact. The release includes Apache-2.0 attribution,
modification notes and source/build provenance.

Downloads occur only for the default HEF **and** label paths. If either is
customized, provide both compatible files yourself. Existing preset caches are
verified and reused offline; a mismatch is reported instead of overwriting an
unknown file. First use requires Internet access and a writable config cache.
Neither model is bundled in the Docker image. Keep the
[model build guide](building-hailo-models.md) for custom builds or validation.
Other HEFs must be supplied separately. Check their use terms; matching a file
name or output shape alone does not establish preprocessing compatibility.

| Model | Required contract |
| --- | --- |
| Face detection | SCRFD 2.5G, uint8 RGB 640×640×3, nine raw box/score/landmark maps: sizes 80/40/20 with 8/2/20 channels |
| Face encoder | uint8 RGB 112×112×3, normalization compiled into the graph, one 512-element output |
| Bird | uint8 RGB 224×224×3, compatible compiled preprocessing, one output matching the ordered label map |

HailoRT supplies dequantized float outputs. SCRFD uses two anchors per location and five-point ArcFace alignment. Bird logits receive softmax exactly once; declared probabilities are normalized without softmax. The example's background index 964 is valid only for its corresponding 965-class model/labels. For a different model, supply its actual index or `null`. Face enrollment must belong to the selected encoder's embedding space; changing encoder weights requires rebuilding the gallery from enrollment images.

## Isolated Linux build and setup

The supplied Dockerfile builds the official HailoRT **4.21.0** runtime with `HAILO_BUILD_SERVICE=ON`, pinned to source commit `0df636dcb6be9b3943a458591ad5213674a9845d`. It retains the stock matching 4.21 Python bindings. Default builds also apply the [documented daemon-only monotonic keepalive patch](hailo-recovery.md); build metadata identifies this explicitly. The host kernel driver/firmware must be compatible; this image does not install or change host drivers.

Run from the repository root on a Linux Docker host:

```sh
mkdir -p docker/hailo-mps/lab-config/model_cache/hailo docker/hailo-mps/lab-media
cp docker/hailo-mps/config.example.yaml docker/hailo-mps/lab-config/config.yaml
# Default SCRFD, R50 and bird presets download on restart; supply custom HEFs separately.
# Edit config.yaml for your actual model paths, labels, and a test camera.
export FRIGATE_MPS_REVISION="$(git rev-parse HEAD)"
docker compose -f docker/hailo-mps/compose.yaml build frigate
```

Before building, export `FRIGATE_MPS_REVISION="$(git rev-parse HEAD)"` and set
`FRIGATE_MPS_BUILD_NOTES` to describe any local source/build changes. These
populate image metadata and the diagnostics display. A declared revision is
not proof of an unchanged checkout; the image also records SHA256 hashes of
the MPS source files for comparison against the corresponding Git commit.

## Detector Hardware Info

System > General has a **Hardware Info** button next to Detectors. The dialog
refreshes every five seconds and supports copying diagnostics. It uses the
existing stats API, with no custom inference server or monitor restart.

Native clients publish small atomic snapshots in `/dev/shm/frigate-hailo-mps`.
Writes are coalesced to about once per second, with a delayed flush for idle
bursts. Model counters are client-local and reset when recreated. Dead-process
snapshots are ignored; PID creation times guard against PID reuse. Diagnostics
write failures do not stop inference. Closed clients are explicitly marked.

The dialog shows service PID/RSS/uptime/CPU where available, runtime package
version, source provenance, configured model clients, completed calls, recent
call rate, last-call duration, and errors. Device details reuse the existing
temperature collector, including firmware and the second chip sensor. Core-rail
power is unavailable rather than estimated. No extra hardware probe runs when
opening the dialog, and no HEF paths, images, vectors or enrolled names are
written to telemetry.

Face diagnostics expose the existing aggregate operation average, current
global gates, and last-stage samples for detection, alignment, embedding and
gallery matching. Gallery/enrollment stages are separate from live stages.
They are not synchronized samples from one event and must not be summed.
They do not measure the enrichment queue delay or time from first person
detection to a visible label. Per-camera minimum face area can override the
global gate. With the face processor logger at DEBUG, successful Hailo label
publishes include event ID, wall-clock time and operation duration, sampled at
most once every five seconds, without labels or face data.

Selecting Hailo does not change recognition gate defaults: small, large and
Hailo currently all default to detection threshold 0.7 and minimum area 750.
Do not attribute a gate change to a model-size preset without checking the
actual effective configurations.

The build runs backend tests and generates config translations using the upstream generator. It also checks that the service-enabled library is selected. These checks do not open a device. A user reported building and deploying commit `3608f4eff` on Hailo-8, with working object and face recognition; see the README for the measured results and outstanding checks. A successful image build alone does not validate your models or hardware workload.

The manually triggered **Hailo MPS image validation** GitHub workflow performs the same Linux image build without publishing it and exports generated config translations as an artifact.

The example uses a separate config, database, media directory, and localhost port 18971. Do not bind the production database into it. A direct-mode production detector cannot share the card with MPS: arrange an exclusive device test window before starting this lab, preserving your existing stack for rollback.

```sh
docker compose -f docker/hailo-mps/compose.yaml up -d frigate
docker compose -f docker/hailo-mps/compose.yaml logs -f frigate
```

## Why the daemon is bundled for this test

s6 supervises the **vendor** `hailort_service standalone` inside Frigate's container. It must stay PID 1. This places service and clients in one PID/IPC namespace and uses HailoRT's default `/tmp/hailort_uds.sock`. HailoRT 4.21 uses shared memory and client process IDs, so mounting only its socket into another container is insufficient.

The optional proof container joins Frigate's PID and IPC namespaces and shares the socket volume. Other compatible applications can use the same vendor service with equivalent namespace/runtime setup; they do not need the Frigate protocol from the earlier implementation. The bundled daemon stops with this container. An independently managed host service is a future packaging option, not a deployment validated here. `HAILO_MPS_EXTERNAL=1` suppresses the bundled daemon, but requires a correctly provided service, shared memory and namespace arrangement; the readiness check still applies. Keep the default service address: alternate addresses can change transport behavior in this runtime.

## Hardware acceptance sequence

1. Verify matching host driver, firmware, Python bindings and loaded service library. Preserve daemon and kernel logs.
2. Start the isolated container. Verify the daemon is ready and Frigate connects through MPS without a second direct device owner.
3. Run at least two independent clients. Repeat `--model` for object, SCRFD, encoder and bird as available:

```sh
docker compose -f docker/hailo-mps/compose.yaml --profile proof run --rm probe \
  --model /config/model_cache/hailo/yolov9m-dfc331.hef \
  --model /config/model_cache/hailo/scrfd_2.5g-v2.15.hef --seconds 10
```

The probe spawns independent processes, synchronizes their configured clients, submits synthetic inputs, exercises output decoding, and fails on missing completions, timeouts, or nonzero child exits (including teardown crashes). It validates execution only, not model accuracy. It intentionally competes with any configured lab inference; use a minimal lab workload first.

4. Validate real inputs against the known working model pipeline. Verify face detection, alignment, embedding and recognition separately; verify bird label order and logits/probability semantics.
5. Test a client exiting/restarting while another keeps running, repeated startup/shutdown, daemon restart recovery, and malformed inputs rejected before submission. Inspect kernel logs after each test; completed inference does not excuse an exit-time segfault.
6. Measure a representative mixed workload: per-model completions, latency percentiles, errors, RSS, camera skipped frames, temperature and throttling. Confirm face/bird requests do not starve object detection. No throughput claim is established by this branch.

Stop the lab with `docker compose -f docker/hailo-mps/compose.yaml down`. Retain logs and test results before considering production deployment. Do not remove lab volumes until their contents are no longer needed.

## Local software checks

```sh
python -m unittest frigate.test.test_hailo_mps
cd web
npx tsc --noEmit
npx vitest run --config vitest.hailo-mps.config.ts
npm run i18n:extract:ci
npm run build
```

Reference: [HailoRT 4.21 source](https://github.com/hailo-ai/hailort/tree/v4.21.0). Service build support in that source is distinct from whether a particular prebuilt wheel/container includes the service.
