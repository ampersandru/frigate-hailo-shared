# frigate-hailo-shared: parallel requests over native HailoRT MPS

**Beta migration:** Read [the 0.19 migration and detector audit](docs/hailo-019-beta1.md) before upgrading. Database rollback requires the pre-upgrade backup; the separately mounted database needs ownership for the new runtime user.

**Primary branch: `hailo-mps-parallel`.** This is the consolidated implementation for bundled or external native HailoRT MPS, with async object requests optional. Start here for new deployments. Earlier implementations are preserved as [checkpoint tags](docs/hailo-checkpoints.md); their branches remain temporarily for reference, not as separate recommended installation paths.

The **`hailo-mps-parallel`** branch extends `hailo-mps-external` with opt-in object request pipelining, bounded batch/concurrency controls, parallel camera regions, and a service dashboard with resource graphs and optional explicit no-token access. One Frigate 0.19.0-beta1 image runs **Hailo's official `hailort_service` inside Frigate by default**. Setting an external address in config disables its bundled daemon and connects native clients to a separate service instead; optional Whisper clients can share that external service. The native inference protocol is unchanged. The default build includes a small, explicitly recorded daemon-only monotonic keepalive patch; see [recovery and vendor provenance](docs/hailo-recovery.md). This addition was added with help from Brian B's created code.

**Hardware status:** operator-reported DXP2800 Hailo-8 tests through December 7, 2026 include bounded async load tests, concurrent Whisper transcription, live R50 face recognition, and offline LPRNet/CLIP inference. See the [benchmark record](benchmarks/README.md) for timing scopes, accuracy limits and historical controls. This does not establish long-term reliability or a universal throughput gain. Live bird classification remains unverified. Optional prebuilt presets download on demand; weights are not bundled in the image. This is an independent experimental fork, not an official Frigate release.

[Quick start: build and UI settings](docs/hailo-quick-start.md) · [Benchmarks and validation](benchmarks/README.md) · [Parallel setup and validation](docs/hailo-parallel.md) · [External-service guide](docs/hailo-external-service.md) · [Face and bird model builds](#building-face-and-bird-hefs)

## One image, built-in MPS by default

Build target **`frigate-mps`** supports both modes. There is no separate external-only Frigate implementation to select.

| Frigate config | Behavior | Device mapping |
| --- | --- | --- |
| Address omitted or `networking.hailo_service_address: ""` | Starts the built-in native HailoRT service | `/dev/hailo0` on Frigate |
| `networking.hailo_service_address: hailort-service:50051` (or another host:port) | Disables the built-in daemon and uses the external service | `/dev/hailo0` on the service, not Frigate |

The saved config controls the mode. Stale `HAILORT_SERVICE_ADDRESS` environment overrides do not enable external mode or override a blank address. Switching bundled/external requires **restarting/recreating the container** and adjusting device mappings; a Frigate-process-only restart refuses the change so the old daemon and new clients cannot conflict. Changing one external address to another requires a Frigate restart. An unreachable external service does not trigger a fallback to the bundled daemon.

Async settings work in either mode. Hailo object detectors automatically use MPS in this image; the existing `multi_process_service: true` setting remains valid. Default bundled setup uses [compose.bundled.yaml](docker/hailo-mps/compose.bundled.yaml). External service, dashboard and Whisper setup uses [the external Compose](docker/hailo-external/compose.yaml). The older `external-frigate` build target is retained only as a compatibility alias of the same image.

## How parallel async requests work

```mermaid
flowchart TB
  subgraph F["Frigate container"]
    C["Camera processes<br/>Prepare detection regions"]
    R["Per-camera request slots<br/>parallel_regions: 1 to 4"]
    Q["Per-scene detection queue<br/>Unique request IDs"]
    P["Pipelined object runner<br/>Submit without waiting for every result"]
    B["Per-request input/output bindings<br/>max_in_flight bounds outstanding work"]
    CB["Completion callback<br/>Decode/copy NMS before buffer reuse"]
    OUT["Match reply to request ID<br/>Discard superseded results<br/>Return detections to camera"]
    E["Separate enrichment clients<br/>SCRFD + face encoder + optional bird"]
    C --> R --> Q --> P --> B
    CB --> OUT --> C
  end
  W["Whisper container<br/>Encoder + decoder clients"]
  S["Unmodified native HailoRT MPS service<br/>ROUND_ROBIN scheduler<br/>Object bursts capped by batch_size"]
  H["One Hailo-8<br/>Only service maps /dev/hailo0"]
  B -->|"Async native MPS requests over TCP"| S
  E -->|"Native MPS"| S
  W -->|"Native MPS"| S
  S --> H
  H -->|"Completion through native service"| CB
  D["Service dashboard :10301<br/>Resource graphs + sampled recent calls"]
  F -.->|"Optional bounded telemetry"| D
  W -.->|"Optional bounded telemetry"| D
```

**Serial mode** submits an object crop and waits for its result before the next. **Async mode** keeps multiple object requests outstanding so HailoRT can schedule queued work in bursts. For multi-context HEFs this can amortize context-loading overhead. `batch_size` sets a maximum burst; it does not force a lone request to wait for a full batch. This is request concurrency and scheduling, not a guarantee that different models execute simultaneously on the chip.

Each request owns its native buffers until completion. The callback converts NMS output before reusing those buffers, and request IDs prevent superseded replies being mistaken for current requests. `parallel_regions` supplies additional regions from one camera frame; multiple cameras can already supply concurrent requests with it set to 1.

```yaml
models:
  - scene: default
    devices: ["hailo:PCIe"]
    path: /config/model_cache/hailo/object.hef  # Use your existing HEF or plus:// model
    hailo:
      multi_process_service: true
      async_mode: true       # Default false: retain the serial runner
      batch_size: 4          # Maximum burst, range 1 to 16
      max_in_flight: 16      # Requested outstanding limit, range 1 to 64
      parallel_regions: 1   # Regions per camera frame, range 1 to 4
networking:
  hailo_service_address: ""  # Built-in MPS; set host:port for external MPS
```

Settings require a Frigate restart and are available in the schema-driven model settings UI. The effective burst/concurrency limits depend on SDK capacity. The tested batch-4 deployment requested 16 outstanding requests but reported **8 effective slots**. That is an observation for that configuration, not a universal 2×batch rule.

The current pipeline supports **one detection process per async model scene**, while continuing to share MPS with face, bird and Whisper clients. Larger bursts can increase other models' wait times, so measure those workloads too. No HEF recompilation or host driver update is required by these changes.

## Optional external-service container layout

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

The service is built from pinned official HailoRT source with `HAILO_BUILD_SERVICE=ON`. This is the vendor protocol, not the former custom inference worker, manifest, or Frigate-specific API. Each native client uses service-backed VDevices with `ROUND_ROBIN` scheduling and a shared group ID. Models stay configured between requests; the device schedules their work. MPS provides sharing across clients; this branch adds the Frigate-side object pipeline shown above. Neither mechanism guarantees simultaneous execution of different networks on the silicon.

Only the service container receives `/dev/hailo0`. Frigate retains `/dev/dri` for Intel video acceleration. Clients use native TCP transport without shared inference-buffer mounts. Keep port 50051 unpublished: this configuration does not add authentication or TLS to the vendor listener.

**Initial lifecycle limitation:** Whisper shares Frigate's PID namespace to avoid numeric client-PID collisions in HailoRT 4.21. Stop/recreate Whisper when recreating Frigate. Successful Whisper restarts do not establish independent arbitrary-container lifecycles or daemon-restart recovery.

## Features and model selection

| Feature | Backend / control |
| --- | --- |
| Object detection | Native `hailo8l` MPS detector; compatible Frigate+ Hailo models retain `plus://` configuration |
| Face recognition | **Small / Large / Hailo** selector; Hailo offers existing ArcFace ResNet-100 or optional Model Zoo R50 (31.0M parameters) or MobileFaceNet (2.04M), with advanced HEF paths. The Model Zoo encoders download from Hailo and verify their hashes on restart at its default cache path ([details](docs/hailo-mps.md#optional-model-zoo-arcface-r50)); R50 is in the operator's live deployment, while MobileFaceNet preset hardware validation remains pending |
| Bird classification | Enable bird classification, then **Use Hailo** (off by default). Default HEF and labels download from this fork's GitHub Release on restart, with SHA256 verification; advanced custom paths remain supported |
| Whisper | Separate optional HTTP service, local Tiny or Base HEFs; start with Tiny |
| Semantic image/text embeddings and LPR | Existing defaults retained; optional experimental paired CLIP and digits-only LPRNet presets download from Model Zoo |
| Custom object classifiers | Existing Frigate backends; unchanged |

**Optional experimental models:** [LPRNet and paired CLIP setup](docs/hailo-lpr-semantic.md)
is included in this branch. Both have offline Hailo-8 execution evidence, but
LPRNet supports **digits only** and read just 3/40 real-plate fixtures correctly.
CLIP measured **112.57 ms image / 64.28 ms text mean complete-operation time**
on the small reported set. CPU reference timers had narrower scopes, so these
are not speedup comparisons. Keep existing defaults unless deliberately testing;
changing semantic embedding spaces requires a database backup and explicit reindex.
The [benchmark record](benchmarks/README.md) collects model timings, accuracy
checks, async comparisons and their limitations.

CPU work still includes crop preparation, face alignment/gallery matching, audio preprocessing, tokenization and decoding control. There is no silent CPU neural-network fallback for the configured Hailo paths.

**System > General > Detectors > Detector Info** displays client activity, model-call durations/errors, external endpoint and build provenance. Remote service PID/memory and chip sensors can be unavailable. External mode skips local PCIe sensor probes instead of repeatedly trying to open a device absent from Frigate.

## Build and setup

Use a Linux Docker host. Build only the Frigate image for bundled mode; the service and Whisper targets are optional for an external deployment. Builds can run on a faster machine, such as Unraid, and the resulting images can be transferred to the accelerator host with `docker save` / `docker load`.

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

For the default built-in service, leave the config address blank and build/start one container:

```sh
export FRIGATE_MPS_REVISION="$(git rev-parse HEAD)"
docker compose --env-file docker/hailo-external/.env -f docker/hailo-mps/compose.bundled.yaml build
docker compose --env-file docker/hailo-external/.env -f docker/hailo-mps/compose.bundled.yaml up -d
```

For an external service with optional Whisper, set the config address before starting:

```sh
export FRIGATE_MPS_REVISION="$(git rev-parse HEAD)"
docker compose -f docker/hailo-external/compose.yaml --profile whisper build
```

| Build target | Compose image |
| --- | --- |
| `frigate-mps` | `frigate-hailo-mps:0.19.0-beta1-test` (bundled or external, selected in config) |
| `hailort-service` | `frigate-hailort-service:4.21.0-test` |
| `whisper` | `hailo-whisper-mps:4.21.0-test` |

Use unique revision tags when deploying and transferring images. The Dockerfile's default output is this same unified Frigate image. Use [this branch's bundled Compose](docker/hailo-mps/compose.bundled.yaml) and [native MPS guide](docs/hailo-mps.md) for bundled deployment; no branch switch is needed.

The tested external baseline uses HailoRT, host driver and firmware **4.21.0**. These images do not install host drivers. Available evidence does not establish 4.24 as required; do not upgrade a working host merely to use external MPS. See [runtime research and packaging details](docs/hailo-external-service.md#runtime-research-is-424-required).

## Configure and start

Select **ArcFace R50** for Hailo face recognition and/or enable **Use Hailo** for bird classification to use prebuilt downloads on restart. R50 comes directly from Hailo Model Zoo; the bird HEF and matching labels come from this fork's [GitHub Release](https://github.com/ampersandru/frigate-hailo-shared/releases/tag/bird-species-hailo8-v1). Both presets target Hailo-8, require writable cache storage and Internet access on first use, and need no compiler or Hailo developer account. Keep default paths to use automatic downloads. The default SCRFD detector also downloads directly from Hailo. Supply custom HEFs separately; [details and YAML](docs/hailo-mps.md#bring-compatible-models). Preserve existing object, face and bird settings. Default bundled mode needs no external-address setting. **Only for an external service**, add:

```yaml
networking:
  hailo_service_address: hailort-service:50051
```

The UI equivalent is **Networking > External HailoRT service address**. Leave it blank for the built-in daemon. Switching modes requires a container restart/recreation; changing an external endpoint requires a Frigate restart. The unified image reads it before loading the native runtime. Compatible `plus://` object models remain supported; do not replace them with a different HEF merely to use external MPS.

The supplied Compose maps config to `/config`, the database directory to `/db-shared`, and media to `/media/frigate`. Ensure the configured database path matches your mount. It publishes Frigate ports 8971, 1984, 8554 and 8555; adapt it to preserve your existing ports, environment, reverse-proxy networks and recording directory.

Before replacing an existing deployment, back up its config and stack definition. Stop Frigate, take a consistent SQLite backup and verify integrity before applying changes. Stop the previous Hailo device owner before starting the external daemon. Never run both Frigate deployments against the same database/media simultaneously. Keep the previous image/config available for rollback.

```sh
docker compose -f docker/hailo-external/compose.yaml up -d hailort-service frigate
```

For Dockhand or another stack manager, use the same service definitions and prebuilt image tags. When images were transferred with `docker load` and are not in a registry, deploy with **`pull:false`** in Dockhand; otherwise its default pull can fail with "pull access denied". Supply environment/secrets through that manager; an `env_file` on the Docker host may not be visible to a remote deployer. Confirm recordings and actual object inference before adding Whisper load.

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

## Reported parallel-MPS hardware results

These are **user-reported December 5, 2026 results**, not independently reproduced benchmarks. Setup: UGREEN DXP2800, Intel N100, Debian, full Hailo-8, 19 configured cameras, native external HailoRT/driver/firmware 4.21.0 and the existing Frigate+ object model. Images were built on Unraid from [`22cce24a5f71ffa49dde50e844654253fbd5882d`](https://github.com/ampersandru/frigate-hailo-shared/commit/22cce24a5f71ffa49dde50e844654253fbd5882d) and deployed through Dockhand.

A looped 10-second front-door fixture supplied a detect-only benchmark camera while the other live cameras continued running. Each measurement window lasted 120 seconds. Fixture input was fixed, but background live-camera demand varied; the results show a directional benefit under load, not a precisely isolated speedup.

| Test | Aggregate object completions/s | Benchmark-camera processed / skipped FPS | Notes |
| --- | ---: | --- | --- |
| Low demand, serial | 14.8 | Not reported | 5 FPS fixture input |
| Low demand, async | 17.2 | Not reported | No established low-load benefit |
| Saturated serial, two windows | 35.5 / 30.6 | Approximately 15–16 / 4–5 | 20 FPS fixture input |
| Warm async, batch 4 / regions 1 | **46.0** | **17.8 / 2.3** | Selected configuration |
| Async, batch 8 | 40.6 | Not reported | No improvement over batch 4 in these windows |
| Async, batch 4 / regions 2 | 40.5 | **18.5 / 1.5** | Better camera completeness, lower aggregate throughput |

Warm batch-4 async throughput was approximately **30–50% higher** than the two serial windows. Aggregate object completions count region requests across cameras, not unique video frames. This is not a maximum-capacity figure or proof that the same gain applies to another workload.

- The first async window reported only 7.9 completions/s. The operator attributed this to cold-pipeline behavior; warm for at least 90 seconds and repeat before comparing. Its exact cause was not independently established.
- Warm async call latency was reported as **p50 17.0 ms / p95 25.2 ms**, from a **32-call telemetry tail**. Treat these as small-sample observations, not full-window percentiles or pure NPU compute time.
- The operator reported zero inference errors and zero missed regions across eight benchmark windows. One intermediate process's retained telemetry row separately showed one error; final production rows were zero. Do not collapse these into a blanket zero-error history.
- Five concurrent Whisper Tiny fixture requests transcribed correctly: **1.16–1.19 seconds warm**, versus **16.5 seconds for the first cold request**. Frigate kept inferring through two Whisper stop/start rounds and transcription worked afterward.
- Face work was exercised using replay input; the report included an `Andrew` label. No suitable live face traffic occurred during the test. A `Cooper` label was also reported, but a label alone does not establish face recognition, especially for an existing dog label. Live bird classification was not exercised.
- The dashboard authenticated correctly and reported chip sensors at **46–47 °C**, daemon RSS, host resources, model clients and Whisper encoder/decoder calls. Its recent-call list is sampled, not a complete event log.
- Final reported state: all three containers healthy, zero restarts, 17/19 cameras streaming (same as baseline), recordings and events flowing, no new kernel faults. Cutover interruption was approximately three minutes.

The selected configuration remains **async enabled, batch 4, requested max_in_flight 16 (effective 8), parallel_regions 1**. These bounded tests support further use and monitoring; long-term reliability, live bird results and shared-daemon recovery remain unverified.

## Service dashboard

This dashboard is packaged with the optional **external service container**. In bundled mode, Frigate's Detector Info remains available; the standalone service dashboard is not started inside Frigate.

The dashboard is disabled by default. Choose one of the following authentication modes in the private stack environment.

### Token-protected dashboard (default authentication mode)

```dotenv
HAILO_DASHBOARD_ENABLED=1
HAILO_DASHBOARD_ALLOW_UNAUTHENTICATED=0
HAILO_DASHBOARD_TOKEN=REPLACE_WITH_A_RANDOM_SECRET_AT_LEAST_16_CHARACTERS
HAILO_DASHBOARD_BIND_ADDRESS=127.0.0.1
HAILO_TELEMETRY_URL=http://hailort-service:8080
```

Supply the same token to the service, Frigate and Whisper. Enter it in the dashboard; the browser retains it only in memory. Operational status and telemetry ingestion require the token. Do not commit it or print its value.

### Explicit no-token dashboard for a trusted local network

```dotenv
HAILO_DASHBOARD_ENABLED=1
HAILO_DASHBOARD_ALLOW_UNAUTHENTICATED=1
HAILO_DASHBOARD_TOKEN=
HAILO_DASHBOARD_BIND_ADDRESS=127.0.0.1
HAILO_TELEMETRY_URL=http://hailort-service:8080
```

Set `HAILO_DASHBOARD_ALLOW_UNAUTHENTICATED=1` and the empty token on **all three containers**, including clients sending telemetry. Set `HAILO_DASHBOARD_ENABLED=1` on the service. This mode allows both viewing **and telemetry ingestion** without authentication; use only on a trusted local network. The page connects automatically and displays an unauthenticated-access notice.

**A nonempty token still takes precedence.** Remove old dashboard-token injection from Dockhand secrets, environment substitutions and env files if selecting no-token mode. An empty literal must reach the actual containers; removing one Compose entry does not necessarily remove another source of the variable. Preserve `WHISPER_API_KEY`, Frigate authentication and all unrelated secrets: dashboard authentication is independent of both applications.

With no valid token and no explicit unauthenticated opt-in, the dashboard is disabled with a warning while the native inference daemon continues running.

The reference URL is **http://127.0.0.1:10301**. For trusted LAN access, bind to the appropriate host interface, for example `HAILO_DASHBOARD_BIND_ADDRESS=192.168.29.45` on the reported DXP2800; then open **http://192.168.29.45:10301**. Changing container environment or port bindings requires recreation, not merely a Frigate config restart. Recreate Whisper alongside Frigate because it shares Frigate's PID namespace. Keep the native gRPC port 50051 unpublished and do not expose the no-token dashboard publicly.

Verify the selected mode using `/api/auth`: it returns `authentication_required: true` for token-protected access and `false` for explicit no-token access. In no-token mode `/api/status` should return HTTP 200 without an Authorization header.

The responsive UI includes rolling CPU/memory/temperature graphs, available device/runtime information, model completion/error counters and recent calls with model, service, timestamp, duration and outcome. Graphs retain 60 browser samples, about two minutes; missing readings are gaps/unavailable, never fabricated zeroes. Power remains unavailable when no collector supports it. CPU/RAM readings describe host/service software resources, not accelerator utilization or accelerator memory.

Recent-call rows include async mode, the batch limit, outstanding requests at submission and per-call duration. Actual hardware batch membership and whole-burst duration are not exposed by native completion callbacks, so they remain unknown rather than being inferred from the batch limit.

**Dashboard authentication verification:** the December 5 operator report for [`70c61261ad3b1b4d8c2b04c79aaa5728b09806cc`](https://github.com/ampersandru/frigate-hailo-shared/commit/70c61261ad3b1b4d8c2b04c79aaa5728b09806cc) confirmed no-token dashboard access on the trusted LAN, continued Frigate inference/recording, and three correct Whisper fixture transcriptions with Whisper API authentication still enabled. Detector Info showed requested 16/effective 8 outstanding requests, batch limit 4, and zero displayed timeout/late-result counters. The update took approximately 6.3 minutes, including an initial failed registry pull; deploying the loaded images with `pull:false` resolved it. These are operator-reported deployment checks, not a new throughput benchmark.

Frigate+ object models use the cached model metadata name when available, or **Frigate+ Object Model**. Opaque cache identifiers are replaced in both model-client and recent-call rows, including telemetry from older clients.

Only instrumented clients are visible. [Dashboard setup, security and telemetry limits](docs/hailo-parallel.md#dashboard-availability-and-scope).

## Building face and bird HEFs

For custom builds, keep using the [script-first face and bird model build guide](docs/building-hailo-models.md).
It explains the manual Hailo developer-account download, selecting **Archive** and
**Dataflow Compiler 3.31.0**, and placing the wheel in `.hailo-build/vendor/`.
The helper downloads hash-checked public sources and keeps converter and compiler
environments separate. SCRFD's pinned Model Zoo route is documented separately.

The recovered bird converter now has a ten-fixture ONNX equivalence check, but
its new QDQ-preserving graph has **not yet passed DFC compilation or hardware
validation**. The guide distinguishes that candidate from the historically tested
bird HEF. Use [this branch's native MPS configuration](docs/hailo-mps.md#bring-compatible-models)
for validated artifacts; no old shared-worker manifest is needed. Weights are
not bundled, and compilation does not change their licensing terms.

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


### Experimental alphanumeric plate recognition

The optional [PP-OCRv6 Hailo-8 recognizer](docs/hailo-ppocr.md) supports uppercase
letters and digits using a locally built, hash-verified HEF. PaddleOCR remains the
default; the existing Model Zoo LPRNet option remains digits-only. The guide also
explains bounded enrichment requests, native-output dequantization and opt-in SDK
child-process fault containment. These new paths require hardware validation.

### Service recovery and security baseline

This beta branch includes upstream **Frigate 0.19.0-beta1** and its full configuration, runtime-user and database migrations. [Recovery and vendor provenance](docs/hailo-recovery.md) covers service-generation guards, completion-status validation, isolated-enrichment cooldowns, and the optional daemon keepalive clock patch. These changes have software regression coverage; hardware performance figures above describe the original tested revisions, not this PR.
