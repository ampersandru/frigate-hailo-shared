<p align="center">
  <img align="center" alt="logo" src="docs/static/img/branding/frigate.png">
</p>

# frigate-hailo-shared

An independent fork of Frigate 0.18.3 that shares one Hailo device across object
detection (including compatible Frigate+ models), face detection/recognition, and
optional bird classification. This is not an official Frigate release or an
endorsement by Frigate, Inc. The upstream MIT license and copyright are retained.

- Face settings offer **Small**, **Large**, and **Hailo**. Hailo reveals advanced
  socket options and uses SCRFD/face-embedding configured in the shared worker.
- Bird classification keeps its native backend by default. Enable classification,
  then enable **Use Hailo** to reveal model/socket/hash options.
- LPR and custom object/state classifiers use unmodified native implementations.
- The worker is currently a separate service. Requests are scheduled on one
  device; this does not claim physically parallel execution or deep pipelining.

Start with [installation and migration](docs/hailo-shared.md). Review
[model licenses and redistribution](MODEL_LICENSES.md) before distributing HEFs.
See [building face and bird HEFs](docs/building-hailo-models.md) for Model Zoo
commands, calibration/compiler helpers, recovered historical sources, and the
remaining reproducibility requirements.
Model binaries are not included. Images are built locally from
`docker/hailo-shared/Dockerfile`; no public registry image is implied.

<img width="1273" height="1005" alt="image" src="https://github.com/user-attachments/assets/ce1c577d-7103-48b9-bc00-d034fa8b468a" />


## Requirements

- A Linux Docker host with a supported Hailo device exposed as `/dev/hailo0`.
  The demonstrated setup uses Hailo-8 and driver/firmware/HailoRT 4.21.0. Models
  must target the exact device and be compatible with the installed runtime.
- User-supplied, licensed HEFs: a compatible object model, SCRFD 2.5G, and
  a compatible 112x112 face encoder. Bird classification additionally needs a compatible 965-class
  bird HEF and ordered labels. No model binaries or credentials are included.
- Two services using the same fork image: Frigate and the worker. Only the worker
  opens the accelerator; both share its writable Unix-socket/state volume.
- An existing object HEF in the worker manifest before startup. For Frigate+,
  acquire the correct Hailo variant using your own account, and share the parent
  model cache read-only with the worker. The worker needs no Frigate+ API key.

## Getting started

1. Read [installation and migration](docs/hailo-shared.md), including the v5
   cleanup instructions if upgrading. Back up a working installation first.
2. Obtain/build the required HEFs under their original licenses. Populate
   `docker/hailo-shared/models.json` with the real worker-visible paths and SHA256
   values; the supplied manifest is a template, not a model downloader.
3. Build locally:

   ```bash
   docker build -f docker/hailo-shared/Dockerfile \
     -t frigate-hailo-shared:0.18.3-v6 .
   ```

4. Adapt the [two-service Compose example](docker/hailo-shared/compose.yaml).
   Preserve your storage, secrets, ports, project name, and restart policy. Do
   not start two Frigate instances against the same database or two Hailo owners.
5. Configure object detection with `type: hailo_shared`. In face settings choose
   **Hailo** and review its advanced socket options. For birds, enable bird
   classification, then enable **Use Hailo** and select the loaded worker model.
   Bird Hailo acceleration is off by default. Restart Frigate after backend changes.
6. Check cameras, detections, model counters, chip telemetry, and real model
   outputs. Unsupported power readings can be unavailable. A loaded HEF or a
   correct fixture prediction alone is not a live-camera accuracy guarantee.

The Hailo worker remains a separate service. It schedules multiple models but
does not implement a deep pipelined object queue. LPR, custom object/state
classification, semantic-search embeddings, and transcription retain their native
backends. This fork does not provide an automatic model compiler or a public
prebuilt container image.

## Model build instructions

[The build guide](docs/building-hailo-models.md) includes pinned Model Zoo face
recipes plus calibration, compilation, and bird-manifest helpers. DFC is a
separately obtained Hailo SDK; the build machine need not own the card.

Historical source recovery is complete. The [final evidence audit](docs/model-build-provenance.md)
records the hashes, pinned Model Zoo revision, ArcFace identity correction, and
Hailo-8 bird target. The guide provides face-model build routes and bird compilation
from a separately verified ONNX. **A validated fresh bird TFLite-to-ONNX converter
is not available.** The recovered Q/DQ rewrite is retained for audit, not recommended
as a build recipe. Keep native bird classification if you lack a verified HEF/ONNX.
No model weight redistribution permission is established by the recovered evidence.

## Validation and contribution status

Local checks cover the worker, model identities, UI forms, build helpers, and the
production web build. Linux-only tests and generated API/configuration docs must
also pass in the image build before release. The manual **Shared Hailo fork
checks** workflow builds the image and exports `generated-fork-docs` for review
and committing. Hardware/model compatibility beyond the demonstrated setup needs
separate validation. Historical native teardown issues are not claimed fixed.

## Upstream project information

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
