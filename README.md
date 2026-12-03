# frigate-hailo-shared: native HailoRT MPS

> **External-service development branch:** separate Frigate, native HailoRT-service and Whisper-test image targets are documented in [the external-service guide](docs/hailo-external-service.md). Their cross-container hardware validation is pending. The results below describe the earlier bundled-service deployment, not this new arrangement. The working build remains on [`hailo-mps`](https://github.com/ampersandru/frigate-hailo-shared/tree/hailo-mps).

An experimental Frigate **0.18.3** fork that lets object detection and face recognition share one Hailo accelerator through **Hailo's native multi-process service (MPS)**. Optional bird classification uses the same native client API.

Despite the repository name, this branch uses **Hailo's vendor daemon**, not the earlier custom shared-worker server. It is an independent fork, not an official Frigate release. Object detection and face recognition have been exercised on a user's Hailo-8 deployment; bird execution and wider hardware/recovery coverage remain unverified.

## How device sharing works

![Native HailoRT MPS architecture: separate Frigate object and enrichment clients connect to Hailo's vendor service, which owns one Hailo-8](docs/static/img/hailo-mps-architecture.png)

[Vector diagram](docs/static/img/hailo-mps-architecture.svg)

Frigate keeps its normal process layout. The object-detector process opens a service-backed HailoRT `VDevice`. The enrichment process opens its own clients for SCRFD face detection, the face encoder, and optional bird classification. Clients use `multi_process_service=True`, `ROUND_ROBIN` scheduling, and the same `SHARED` group ID. Models remain configured between requests.

The **official `hailort_service`** owns the physical device and schedules requests from those processes. The supplied image builds HailoRT **4.21.0** with `HAILO_BUILD_SERVICE=ON` and runs the daemon under s6 inside the Frigate container. Its clients share the daemon's PID/IPC namespaces and use HailoRT's default local socket and shared-memory transport. There is no custom inference sidecar, `models.json` manifest, or Frigate-specific inference socket protocol.

This supports requests from multiple processes. It does **not** imply that different networks execute simultaneously on the silicon, nor does it add the separate pipelining/batching optimization for multi-context object models. Other applications can use the vendor service with compatible runtime and namespace access, but sharing with unrelated external services has not been validated by the deployment reported below. See the [service packaging and test requirements](docs/hailo-mps.md#why-the-daemon-is-bundled-for-this-test).

## Supported model paths and controls

| Feature | This branch |
| --- | --- |
| Object detection | Native `hailo8l` detector with MPS enabled; compatible **Frigate+ Hailo models** retain their `plus://` model configuration |
| Face recognition | **Small / Large / Hailo** selector; Hailo reveals advanced SCRFD and face-encoder HEF paths |
| Bird classification | Normal enable switch, then optional **Use Hailo** switch, off by default; advanced HEF, label-map and output-semantics settings |
| Semantic image/text embeddings | Existing Frigate backend; not moved to Hailo by this branch |
| LPR and custom object classifiers | Existing Frigate backends; no Hailo integration in this branch |

CPU processing still handles tasks such as crop preparation, landmark alignment and face-gallery comparison. Hailo selection refers to the supported neural-network inference stages. Weights/HEFs are not included; use compatible models and check their licences separately. Model changes require a restart and compatible enrollment preprocessing/embedding space.

**System > General > Detectors > Hardware Info** shows client configuration, completions, recent call rate, last-call duration, errors, service details, available sensor readings, build provenance and face-stage diagnostics. It uses client telemetry and the existing stats collector, not a new inference service. Missing readings are shown as unavailable. [Build, configuration and diagnostics guide](docs/hailo-mps.md).

## User-reported Hailo-8 results

The following values come from a **December 3, 2026** deployment report supplied by the fork's user. They are snapshots from a real surveillance workload, not a standardized benchmark, independently reproduced measurements, or a maximum-throughput test.

**Setup:** UGREEN DXP2800, Intel N100, Debian, one full **Hailo-8**, 19 configured cameras, HailoRT/firmware **4.21.0**. The deployed diagnostics build was [`3608f4effb58519f38fed6da99e5e82444686c58`](https://github.com/ampersandru/frigate-hailo-shared/commit/3608f4effb58519f38fed6da99e5e82444686c58), with a Frigate+ object HEF, SCRFD 2.5G, an ArcFace face-encoder HEF and an optional bird HEF. The user verified the image revision/source inventory and reported recording plus live object and face recognition working after deployment.

| Native MPS client | Completed calls at snapshot | Reported last-call duration | Reported call rate | Errors |
| --- | ---: | ---: | --- | ---: |
| Frigate+ object detection | 9,629 | 19.3 ms | approximately 25.4 calls/s | 0 |
| SCRFD face detection | 164 | 42.4 ms | Not reported | 0 |
| ArcFace face encoding | 56 | 34.7 ms | Not reported | 0 |
| Bird classification | 0 | Not measured | Idle | 0 |

The object detector's separate rolling `inference_speed` reading was **25.4 ms** after warm-up. This is a different measurement from its **19.3 ms last SDK call**; neither should be converted into a claim about maximum capacity. Client counters include enrollment/gallery work as well as live recognition where applicable.

- Chip sensors read **48.3 °C** and **48.0 °C** at the reported snapshot.
- The vendor service used approximately **9 MB RSS**. Service CPU and core-rail power readings were unavailable, not zero.
- The face gallery contained **four identities** and was no longer building. A fresh post-cutover event had been recognized, and live recognition continued to work on the diagnostics build.
- The user reported **zero client inference errors**, no Frigate ERROR/CRITICAL/traceback lines and no new kernel faults during the reported observation. An observation duration and latency percentiles were not supplied.
- The user felt face recognition was faster after the diagnostics deployment. That is a subjective observation, not a measured speedup: this commit did not introduce an intentional scheduling optimization, and gallery warm-up, workload and face visibility were not controlled.

**Bird status:** the model was configured, but its completion counter was **zero**. Live bird execution is awaiting a suitable sighting or fixture test; no bird performance or accuracy claim is made.

**Timing limits:** model-call durations include host/service/scheduler wait and output handling, not pure NPU compute. Face-stage samples can come from different attempts and must not be summed into one event's latency. These measurements do not establish enrichment-queue delay, first-person-detection-to-visible-name latency, long-term stability, restart recovery or a speedup over the former worker. Earlier single-process shared-worker benchmarks are intentionally not presented as MPS results.

## Building face and bird HEFs

See the [face and bird model build guide](https://github.com/ampersandru/frigate-hailo-shared/blob/fb6ac9530eb4ea5a6667ae661eee1ff8cb3cfbf1/docs/building-hailo-models.md), including SDK prerequisites, calibration, compilation and validation:

- [SCRFD face detector](https://github.com/ampersandru/frigate-hailo-shared/blob/fb6ac9530eb4ea5a6667ae661eee1ff8cb3cfbf1/docs/building-hailo-models.md#3-scrfd-face-detector)
- [ArcFace face encoder and MobileFaceNet alternative](https://github.com/ampersandru/frigate-hailo-shared/blob/fb6ac9530eb4ea5a6667ae661eee1ff8cb3cfbf1/docs/building-hailo-models.md#4-face-embedding-provenance-correction-and-supported-route)
- [Bird classifier build requirements and conversion limits](https://github.com/ampersandru/frigate-hailo-shared/blob/fb6ac9530eb4ea5a6667ae661eee1ff8cb3cfbf1/docs/building-hailo-models.md#5-bird-species-supported-build-boundary)

That guide and its compiler helpers are pinned to the earlier `hailo-shared` source revision. Use a **separate checkout of that revision for model building**, following sections 1 through 6. For the resulting HEFs, use [this branch's native MPS configuration and model contracts](docs/hailo-mps.md#bring-compatible-models); do not apply the older guide's worker/manifest deployment instructions in sections 7 and 8. MPS changes device sharing, not the required HEF tensor/preprocessing contracts.

The bird route requires a separately verified compatible ONNX or licensed HEF; the guide does **not** provide a validated end-to-end TFLite-to-ONNX conversion. All newly built models still require numerical and real-input validation. Model weights are not included, and compiling them does not change their licensing terms.

## Build and test

Follow [the MPS setup and validation guide](docs/hailo-mps.md) for the service-enabled image, compatible model contracts, configuration example and hardware acceptance checks. Keep a working image/configuration available for rollback. The host driver and firmware must match the runtime requirements; the image does not install host drivers. Model weights are not provided.

The remaining sections describe upstream Frigate and retain its documentation, attribution and licence information.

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
