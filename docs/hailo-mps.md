# Native HailoRT multi-process service (experimental)

This branch starts from upstream Frigate **v0.18.3**, rather than layering another transport over the earlier shared-worker fork. Each detector/enrichment process opens a native HailoRT service client. Hailo's daemon owns the device and schedules configured models. There is no Frigate inference sidecar, custom socket protocol, model manifest, or required hash field.

This is an experimental implementation. A user reported successful native-MPS object detection and face recognition on a Hailo-8 on December 3, 2026; see the [reported setup, measurements and limits](../README.md#user-reported-hailo-8-results). Bird was configured but had no completed calls. Local software tests use a simulated SDK. Verify model outputs, mixed workloads, restart recovery and clean shutdown on your own hardware before relying on it. Concurrent requests are scheduled by the device; this does not promise simultaneous execution of different networks or a particular throughput gain.

## Supported settings

- Object detection retains the native `hailo8l` detector, including its existing Frigate+ handling. Set `multi_process_service: true` for service access. An explicit object model path is required in MPS mode. No model compilation or architecture conversion is performed.
- Face recognition's model selector offers **Small**, **Large**, and **Hailo**. Hailo reveals advanced paths for SCRFD and the face encoder. Models remain configured between calls.
- Bird classification retains its normal enable switch. When enabled, an optional **Use Hailo** switch (off by default) reveals the HEF path, ordered labels file, and output semantics.
- License plate recognition offers **Small / Large / Hailo**. Hailo reveals required OCR model/dictionary paths and an optional plate detector. See [LPR configuration and testing](hailo-lpr.md).
- Selecting enabled Hailo face/bird/LPR processing automatically enables MPS on any configured Hailo object detectors. An object detector using OpenVINO can also coexist with Hailo enrichments.
- Semantic image/text embeddings and custom object classifications retain upstream behavior. They are not accelerated by these changes.

Saving a backend or model-path change requires a Frigate restart. Native face selections remove the Hailo configuration block. The service must be available; failure does not silently fall back to CPU.

## Bring compatible models

Model weights and HEFs are not included. Check their redistribution/use licences separately. Merely matching a filename or output shape does not establish preprocessing compatibility or recognition accuracy.

| Model | Required contract |
| --- | --- |
| Face detection | SCRFD 2.5G, uint8 RGB 640×640×3, nine raw box/score/landmark maps: sizes 80/40/20 with 8/2/20 channels |
| Face encoder | uint8 RGB 112×112×3, normalization compiled into the graph, one 512-element output |
| Bird | uint8 RGB 224×224×3, compatible compiled preprocessing, one output matching the ordered label map |

HailoRT supplies dequantized float outputs. SCRFD uses two anchors per location and five-point ArcFace alignment. Bird logits receive softmax exactly once; declared probabilities are normalized without softmax. The example's background index 964 is valid only for its corresponding 965-class model/labels. For a different model, supply its actual index or `null`. Face enrollment must belong to the selected encoder's embedding space; changing encoder weights requires rebuilding the gallery from enrollment images.

## Isolated Linux build and setup

The supplied Dockerfile builds the official HailoRT **4.21.0** runtime with `HAILO_BUILD_SERVICE=ON`, pinned to source commit `0df636dcb6be9b3943a458591ad5213674a9845d`. It retains the stock matching 4.21 Python bindings. The host kernel driver/firmware must be compatible; this image does not install or change host drivers.

Run from the repository root on a Linux Docker host:

```sh
mkdir -p docker/hailo-mps/lab-config/model_cache/hailo docker/hailo-mps/lab-media
cp docker/hailo-mps/config.example.yaml docker/hailo-mps/lab-config/config.yaml
# Place your licensed, compatible HEFs and bird label map in lab-config/model_cache.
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

The bundled daemon's stdout and stderr are connected to an s6-log pipeline. Timestamped logs are forwarded to Docker stdout and persisted under `/config/hailo-diagnostics/service` by default. The existing config bind mount preserves them across container recreation. `HAILO_MPS_LOG_DIR` can choose a different **absolute, writable, persistent** container path; do not point two loggers at the same directory. Rotation retains up to ten archives of about 2 MB each, plus the current log. A slow log filesystem can backpressure the service; choose reliable local storage.

`events.jsonl` separately records UTC starts/exits, a per-start instance identifier, the container-namespace daemon PID, source revision and available cgroup-v2 memory counters. Exit records preserve s6's raw exit status and record the signal only when the raw status is 256. This file rotates at approximately 1 MB to `events.previous.jsonl`. These records do not establish why an entire container stopped, and an unrecorded exit does not prove a clean shutdown. The finish hook does not change supervisor restart policy. For an external daemon, these logs describe the bundled wait process (`external_wait`), not the external daemon; collect that service's logs separately.

Before a hardware reproduction, verify that the persistent `current` log and a start event exist, then preserve them together with host kernel logs, Docker events/logs and exact client scripts. Test persistence across an isolated container recreation before opening the device. Do not run diagnostic clients against production merely to verify the logger. Native-crash investigations and private core capture are covered in [the LPR diagnostic preparation guide](hailo-lpr.md#preserving-native-crash-evidence).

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
