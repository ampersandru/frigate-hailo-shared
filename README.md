# Experimental parallel object requests and service dashboard

This **`hailo-mps-parallel`** branch extends `hailo-mps-external` with opt-in object request pipelining, bounded batch/concurrency controls, parallel camera regions, and an authenticated native-service diagnostics dashboard. It keeps Hailo's daemon and inference protocol unchanged. **New pipelining/dashboard changes have not yet been validated on a Hailo device.** Earlier hardware results below belong to the external baseline.

See [parallel configuration, dashboard setup and validation](docs/hailo-parallel.md). No model recompilation or host driver update is required by these changes.

# frigate-hailo-shared: external native HailoRT MPS

This branch builds on **`hailo-mps-external`** and runs Frigate 0.18.3 and an optional Whisper transcription API as clients of **Hailo's official `hailort_service`**, packaged in its own Docker container. One Hailo-8 serves Frigate object detection, face detection/encoding, optional bird classification, and Whisper encoder/decoder inference.

This is an independent experimental fork, not an official Frigate release. The external deployment has been exercised on a user's DXP2800 Hailo-8 with HailoRT **4.21.0**. Model weights are not included.

## How it works

```mermaid
flowchart LR
  subgraph F["Frigate container"]
    O["Object detector process<br/>HEF or Frigate+ Hailo model"]
    E["Enrichment process<br/>SCRFD + face encoder<br/>Optional bird classifier"]
  end
  subgraph W["Whisper container: optional"]
    A["OpenAI-compatible HTTP API<br/>Audio preparation + token decoding"]
    N["Whisper encoder + decoder clients"]
    A --> N
  end
  C["Transcription client"] -->|"HTTP :10300"| A
  O -->|"Native HailoRT MPS / TCP"| S
  E -->|"Native HailoRT MPS / TCP"| S
  N -->|"Native HailoRT MPS / TCP"| S
  S["HailoRT service container<br/>Official hailort_service<br/>Private gRPC :50051"] -->|"Only device owner: /dev/hailo0"| H["One Hailo-8"]
  W -.->|"Shares Frigate PID namespace<br/>Initial 4.21 client-identity constraint"| F
```

The service is built from pinned official HailoRT source with `HAILO_BUILD_SERVICE=ON`. This is the vendor protocol, not the former custom inference worker, manifest, or Frigate-specific API. Each native client uses service-backed VDevices with `ROUND_ROBIN` scheduling and a shared group ID. Models stay configured between requests; the device schedules their work. Multiple clients do not imply simultaneous execution of different networks on the silicon or the separate object-model pipelining/batching optimization.

Only the service container receives `/dev/hailo0`. Frigate retains `/dev/dri` for Intel video acceleration. Clients use native TCP transport without shared inference-buffer mounts. Keep port 50051 unpublished: this configuration does not add authentication or TLS to the vendor listener.

**Initial lifecycle limitation:** Whisper shares Frigate's PID namespace to avoid numeric client-PID collisions in HailoRT 4.21. Stop/recreate Whisper when recreating Frigate. Successful Whisper restarts do not establish independent arbitrary-container lifecycles or daemon-restart recovery.

## Features and model selection

| Feature | Backend / control |
| --- | --- |
| Object detection | Native `hailo8l` MPS detector; compatible Frigate+ Hailo models retain `plus://` configuration |
| Face recognition | **Small / Large / Hailo** selector; Hailo reveals SCRFD and face-encoder HEF paths |
| Bird classification | Enable bird classification, then optional **Use Hailo** switch, off by default; advanced HEF, labels and output settings |
| Whisper | Separate optional HTTP service, local Tiny or Base HEFs; start with Tiny |
| Semantic image/text embeddings, LPR, custom object classifiers | Existing Frigate backends; not moved to Hailo by this branch |

CPU work still includes crop preparation, face alignment/gallery matching, audio preprocessing, tokenization and decoding control. There is no silent CPU neural-network fallback for the configured Hailo paths.

**System > General > Detectors > Hardware Info** displays client activity, model-call durations/errors, external endpoint and build provenance. Remote service PID/memory and chip sensors can be unavailable. External mode skips local PCIe sensor probes instead of repeatedly trying to open a device absent from Frigate.

## Build the three images

Use a Linux Docker host. Builds can run on a faster machine, such as Unraid, and the resulting images can be transferred to the accelerator host with `docker save` / `docker load`.

```sh
git clone --branch hailo-mps-parallel https://github.com/ampersandru/frigate-hailo-shared.git
cd frigate-hailo-shared
cp docker/hailo-external/.env.example docker/hailo-external/.env
```

Edit `.env` with your actual config, database and media directories. Keep it private. For an existing deployment using the same directory layout as the reported test:

```dotenv
FRIGATE_CONFIG_DIR=/mnt/docker/frigate-mps
FRIGATE_DB_DIR=/mnt/docker/frigate-mps/db
FRIGATE_MEDIA_DIR=/mnt/docker_storage/frigate
WHISPER_MODELS_DIR=/mnt/docker/frigate-mps/whisper/models
WHISPER_AUDIO_DIR=/mnt/docker/frigate-mps/whisper/audio
WHISPER_VARIANT=tiny
WHISPER_BIND_ADDRESS=127.0.0.1
HAILORT_CLIENT_ADDRESS=hailort-service:50051
```

Set `WHISPER_API_KEY` locally. Preserve `PLUS_API_KEY` if using Frigate+. These paths are examples, not required locations. No replacement data directory is necessary.

```sh
export FRIGATE_MPS_REVISION="$(git rev-parse HEAD)"
docker compose -f docker/hailo-external/compose.yaml --profile whisper build
```

| Build target | Compose image |
| --- | --- |
| `external-frigate` | `frigate-hailo-external:0.18.3-test` |
| `hailort-service` | `frigate-hailort-service:4.21.0-test` |
| `whisper` | `hailo-whisper-mps:4.21.0-test` |

Use unique revision tags when deploying and transferring images. The Dockerfile still supports **`frigate-mps`**, with the vendor daemon inside Frigate, and preserves that target as its default output. The separate [`hailo-mps` branch](https://github.com/ampersandru/frigate-hailo-shared/tree/hailo-mps) documents that bundled deployment.

The tested external baseline uses HailoRT, host driver and firmware **4.21.0**. These images do not install host drivers. Available evidence does not establish 4.24 as required; do not upgrade a working host merely to use external MPS. See [runtime research and packaging details](docs/hailo-external-service.md#runtime-research-is-424-required).

## Configure and start

Prepare compatible HEFs first using the model guides below. Preserve existing object, face and bird settings when moving a working MPS deployment. Add this setting to the existing config:

```yaml
networking:
  hailo_service_address: hailort-service:50051
```

The UI equivalent is **Networking > External HailoRT service address**. Saving the endpoint requires a Frigate restart. The external image reads it before loading the native runtime. Compatible `plus://` object models remain supported; do not replace them with a different HEF merely to use external MPS.

The supplied Compose maps config to `/config`, the database directory to `/db-shared`, and media to `/media/frigate`. Ensure the configured database path matches your mount. It publishes Frigate ports 8971, 1984, 8554 and 8555; adapt it to preserve your existing ports, environment, reverse-proxy networks and recording directory.

Before replacing an existing deployment, back up its config and stack definition. Stop Frigate, take a consistent SQLite backup and verify integrity before applying changes. Stop the previous Hailo device owner before starting the external daemon. Never run both Frigate deployments against the same database/media simultaneously. Keep the previous image/config available for rollback.

```sh
docker compose -f docker/hailo-external/compose.yaml up -d hailort-service frigate
```

For Dockhand or another stack manager, use the same service definitions and prebuilt image tags. Supply environment/secrets through that manager; an `env_file` on the Docker host may not be visible to a remote deployer. Confirm recordings and actual object inference before adding Whisper load.

## Prepare and test Whisper

Follow [asset download and no-device preflight](docs/hailo-external-service.md#prepare-whisper-without-accessing-the-accelerator) before interrupting an existing deployment. Download the official Hailo-8 Tiny assets with the supplied `fetch_assets.py`; weights are not bundled. Review their licence terms separately.

Once assets are ready and Frigate is inferring:

```sh
docker compose -f docker/hailo-external/compose.yaml --profile whisper up -d whisper
curl http://127.0.0.1:10300/v1/audio/transcriptions \
  -H "Authorization: Bearer YOUR_LOCAL_KEY" \
  -F model=whisper-1 -F file=@test.wav -F response_format=json
```

The response is `{"text":"..."}`. `whisper-1` is an alias for the configured local Tiny/Base model. `GET /v1/models` and plain-text transcription responses are supported. The initial API supports English audio up to 30 seconds and 25 MiB, one inference request at a time. Unsupported streaming, subtitle and other options are rejected. See [the API contract](docs/hailo-external-service.md#openai-compatible-transcription-endpoint).

The API binds to localhost by default. For a trusted LAN client, choose an appropriate `WHISPER_BIND_ADDRESS` and set an API key; the base URL is `http://HOST:10300/v1`. This is not a Wyoming server. Home Assistant integration needs a client supporting a custom transcription endpoint or an additional Wyoming adapter.

## Reported hardware results

These are **user-reported December 4, 2026 observations**, not standardized benchmarks or independently reproduced measurements. Setup: UGREEN DXP2800, Intel N100, Debian, full Hailo-8, 19 configured cameras, native HailoRT 4.21.0 external service, existing Frigate+ object model and face/bird HEFs.

| Observation | Reported result |
| --- | --- |
| Initial external-service test | 7/7 exact known-fixture Tiny transcriptions; Frigate continued inferring |
| Whisper restart coverage | Two stop/start rounds with successful transcription afterward |
| Object inference during initial test | Average 21.2 ms versus approximately 20 ms baseline; zero reported object errors |
| Fixed-image deployment, revision `38be4b75b` | Startup gate passed without bind-mounted workaround; no recurring local-device probe errors in supplied logs |
| Fixed-image object inference | Average 23.3 ms; same Frigate+ model; clients loaded |
| Fixed-image Whisper check | 5/5 exact fixture transcriptions reported; five HTTP 200 transcription responses visible in supplied logs |
| Recording / cameras after fixed-image restart | 97 recording segments in three minutes; 17/19 cameras initially streaming |
| Face / bird | SCRFD, face encoder and bird clients loaded; new live face/bird recognition not established by these reports |

Model-call timings include host/service/scheduler wait; they are not pure NPU compute time or maximum-throughput figures. HTTP 200 alone does not establish transcript accuracy: exact matches above are the operator's reported response checks. Long-term stability, Base performance, arbitrary-client isolation and shared-daemon recovery remain unverified. The first cutover took approximately 31 minutes including startup-bug debugging; this is not a recommended or expected outage duration.

## Building face and bird HEFs

See the [face and bird model build guide](https://github.com/ampersandru/frigate-hailo-shared/blob/fb6ac9530eb4ea5a6667ae661eee1ff8cb3cfbf1/docs/building-hailo-models.md), including SDK prerequisites, calibration, compilation and validation:

- [SCRFD face detector](https://github.com/ampersandru/frigate-hailo-shared/blob/fb6ac9530eb4ea5a6667ae661eee1ff8cb3cfbf1/docs/building-hailo-models.md#3-scrfd-face-detector)
- [ArcFace face encoder and MobileFaceNet alternative](https://github.com/ampersandru/frigate-hailo-shared/blob/fb6ac9530eb4ea5a6667ae661eee1ff8cb3cfbf1/docs/building-hailo-models.md#4-face-embedding-provenance-correction-and-supported-route)
- [Bird classifier build requirements and conversion limits](https://github.com/ampersandru/frigate-hailo-shared/blob/fb6ac9530eb4ea5a6667ae661eee1ff8cb3cfbf1/docs/building-hailo-models.md#5-bird-species-supported-build-boundary)

That guide and its compiler helpers are pinned to the earlier `hailo-shared` source revision. Use a **separate checkout of that revision for model building**, following sections 1 through 6. For the resulting HEFs, use [this branch's native MPS configuration and model contracts](docs/hailo-mps.md#bring-compatible-models); do not apply the older guide's worker/manifest deployment instructions in sections 7 and 8. MPS changes device sharing, not the required HEF tensor/preprocessing contracts.

The bird route requires a separately verified compatible ONNX or licensed HEF; the guide does **not** provide a validated end-to-end TFLite-to-ONNX conversion. All newly built models still require numerical and real-input validation. Model weights are not included, and compiling them does not change their licensing terms.

The remaining sections retain upstream Frigate documentation, attribution and licence information.

---

<p align="center">
  <img align="center" alt="logo" src="docs/static/img/branding/frigate.png">
</p>

# Frigate NVR™ - Realtime Object Detection for IP Cameras

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<a href="https://hosted.weblate.org/engage/frigate-nvr/">
<img src="https://hosted.weblate.org/widget/frigate-nvr/language-badge.svg" alt="Translation status" />
</a>

\[English\] | [简体中文](https://github.com/blakeblackshear/frigate/blob/dev/README_CN.md)

A complete and local NVR designed for [Home Assistant](https://www.home-assistant.io) with AI object detection. Uses OpenCV and Tensorflow to perform realtime object detection locally for IP cameras.

Use of a GPU or AI accelerator is highly recommended. AI accelerators will outperform even the best CPUs with very little overhead. See Frigate's supported [object detectors](https://docs.frigate.video/configuration/object_detectors/).

- Tight integration with Home Assistant via a [custom component](https://github.com/blakeblackshear/frigate-hass-integration)
- Designed to minimize resource use and maximize performance by only looking for objects when and where it is necessary
- Leverages multiprocessing heavily with an emphasis on realtime over processing every frame
- Uses a very low overhead motion detection to determine where to run object detection
- Object detection with TensorFlow runs in separate processes for maximum FPS
- Communicates over MQTT for easy integration into other systems
- Records video with retention settings based on detected objects
- 24/7 recording
- Re-streaming via RTSP to reduce the number of connections to your camera
- WebRTC & MSE support for low-latency live view

## Documentation

View the documentation at https://docs.frigate.video

## Donations

If you would like to make a donation to support development, please use [Github Sponsors](https://github.com/sponsors/blakeblackshear).

## License

This project is licensed under the **MIT License**.

- **Code:** The source code, configuration files, and documentation in this repository are available under the [MIT License](LICENSE). You are free to use, modify, and distribute the code as long as you include the original copyright notice.
- **Trademarks:** The "Frigate" name, the "Frigate NVR" brand, and the Frigate logo are **trademarks of Frigate, Inc.** and are **not** covered by the MIT License.

Please see our [Trademark Policy](TRADEMARK.md) for details on acceptable use of our brand assets.

## Screenshots

### Live dashboard

<div>
<img width="800" alt="Live dashboard" src="https://github.com/blakeblackshear/frigate/assets/569905/5e713cb9-9db5-41dc-947a-6937c3bc376e">
</div>

### Streamlined review workflow

<div>
<img width="800" alt="Streamlined review workflow" src="https://github.com/blakeblackshear/frigate/assets/569905/6fed96e8-3b18-40e5-9ddc-31e6f3c9f2ff">
</div>

### Multi-camera scrubbing

<div>
<img width="800" alt="Multi-camera scrubbing" src="https://github.com/blakeblackshear/frigate/assets/569905/d6788a15-0eeb-4427-a8d4-80b93cae3d74">
</div>

### Built-in mask and zone editor

<div>
<img width="800" alt="Built-in mask and zone editor" src="https://github.com/blakeblackshear/frigate/assets/569905/d7885fc3-bfe6-452f-b7d0-d957cb3e31f5">
</div>

## Translations

We use [Weblate](https://hosted.weblate.org/projects/frigate-nvr/) to support language translations. Contributions are always welcome.

<a href="https://hosted.weblate.org/engage/frigate-nvr/">
<img src="https://hosted.weblate.org/widget/frigate-nvr/multi-auto.svg" alt="Translation status" />
</a>

---

**Copyright © 2026 Frigate, Inc.**
