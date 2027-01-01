# Frigate 0.19.0 Beta 1: Hailo migration and upstream audit

This branch merges the complete upstream `v0.19.0-beta1` tag,
`904f588536570794edec5b71886ca41f404f754e`, into the Hailo MPS fork. It does not
select only the Hailo commits. Read the [complete release notes](https://github.com/blakeblackshear/frigate/releases/tag/v0.19.0-beta1)
before preparing a deployment. The notes cover additional changes to recordings,
authentication, reverse proxies, environment variables, and camera configuration.

This is beta software. Software checks do not replace an on-device deployment
test. Earlier benchmark figures in this repository describe the revisions named
in their reports, not 0.19 performance.

## Configuration

Upstream replaces the top-level `detectors` and `model` sections with `models`.
The detector key is now `hailo`; `hailo8l` is only an old migration input. Keep
your existing model path or `plus://` reference:

```yaml
models:
  - scene: default
    devices: ["hailo:PCIe"]
    path: /config/model_cache/hailo/object.hef # Replace with your existing path
    hailo:
      multi_process_service: true
      async_mode: true
      batch_size: 4
      max_in_flight: 16
      parallel_regions: 1

networking:
  hailo_service_address: "" # Bundled; use literal host:port for external MPS
```

The fork's legacy migration transfers all five MPS/async controls to
`models[].hailo` instead of silently dropping them. Different options on several
legacy Hailo detectors are rejected with a migration error rather than choosing
one arbitrarily. Inspect the migrated file before continuing. Native upstream
model migration also preserves model metadata, paths, and device repeats.

In Settings, open **Detection models**, choose Hailo hardware, and expand the
model's **Hailo MPS and async settings**. Frigate+ models expose the same Hailo
controls. Moving a model to non-Hailo hardware removes those options. Async is
off by default; batch, outstanding, and parallel-region bounds remain 1-16,
1-64, and 1-4. The effective SDK queue capacity can be lower.

Each scene has its own detection queue and camera routing. An async scene must
have exactly one detection process/device entry. Separate scenes can use other
models and hardware; they are not forced into the Hailo pipeline. Duplicate
HEFs with different Hailo settings are not consolidated, because doing so would
discard scheduling controls. Async scenes also remain separate even when their
HEF and options match, so consolidation cannot create multiple consumers of one
request-ID queue. Parallel regions on a serial model remain inactive
and generate a warning. Camera input slots reserve the largest configured model
size, including when a camera is removed and re-added under another scene.

## Non-root startup and database rollback

Frigate 0.19 runs as UID/GID 1000 by default, with upstream `PUID`/`PGID` and
Docker-user overrides. Its original privilege-dropping startup script remains in
use. The bundled Hailo daemon starts after user/device preparation and uses the
same runtime user by default. Upstream root escape hatches remain available;
`FRIGATE_ROOT_SERVICES=hailort` can keep only that bundled daemon on root when
required. The separate external-service container retains its own service
process and device mapping.

Before any cutover:

1. Take a consistent SQLite backup, save config and compose, and retain the old
   images. Do not point a disposable test container at the live database.
2. Check ownership of an external database mount such as `/db-shared`. The beta
   does not automatically chown a database outside `/config`. Its directory,
   database, and any WAL/SHM files must be writable by the selected runtime user.
3. Allow for the upstream first-start permission scan on large recordings
   volumes. Use the upstream permission preparation procedure or an appropriate
   healthcheck start period. Do not apply a five-minute cold-start assumption
   blindly to a multi-terabyte first migration.
4. A 0.19 database is not a supported downgrade input to 0.18. Rollback restores
   the pre-upgrade database and config as well as the old images. Preserve media.

Set Hailo service/recovery environment variables in Docker/Compose. Upstream now
filters `environment_vars`, so it is not a place for arbitrary `HAILO_*` keys.
Secret precedence, proxy headers, renamed Birdseye modes, and sub-stream
recording changes follow upstream's release notes.

## Runtime and MPS placement

Upstream still pins **HailoRT 4.21.0**, not 4.24. Its standard image no longer
includes Hailo Python bindings: normal installations download the pinned runtime
to the runtime user's local directory when configured.

This fork's MPS images deliberately package the same checksum-pinned CPython
3.11 bindings at build time, alongside their matching compiled 4.21 runtime.
Packaged mode prevents the detector from preloading a cached stock user-site SDK
over that library. Outside packaged mode, upstream's download/activation API is
preserved. Both x86-64 and aarch64 wheel hashes come from the exact beta manifest;
new Python ABIs require a new verified wheel rather than an unchecked substitute.

Blank `networking.hailo_service_address` still selects bundled MPS; a nonempty
address disables the local daemon and selects external native RPC. Do not add a
second device owner. The daemon-only monotonic keepalive patch, provenance, and
unpatched build option are unchanged; see [recovery documentation](hailo-recovery.md).
No inference transport or compiler format is replaced by this migration.

## Upstream detector and enrichment audit

| Upstream area | Beta change | Fork integration |
| --- | --- | --- |
| Detector/model management | Model scenes, device strings, repeated devices, per-scene labels and queues | MPS/async settings are model-scoped; request slots and queue draining use that scene |
| Hailo plugin | `hailo8l.py` becomes `hailo.py`; Hailo naming, 8R support, 4.21 runtime manifest | Keep the rename/runtime APIs; retain no-direct-probe MPS behavior and existing HEF contracts |
| Frigate+ | New model management, cached Hailo alias, retry/rate-limit reporting | Preserve upstream cached `hailo8l` to `hailo` alias; keep model-name redaction in diagnostics |
| Detector lifecycle | Monotonic watchdog clocks, recovered-worker check, new inference timing helper | Port the pipelined runner to the same clock and timing helper; failed MPS clients restart their detector |
| Shared memory | Persistent frame mappings, reusable larger input slots, frame timestamps | Use the beta mapping helper for pipelined input; preserve request IDs, bounded slots, and camera counters |
| Detection interfaces | Runtime install/activate hooks and ZMQ transform offload | Retain hooks and offload; keep MPS async as a separate opt-in contract |
| Other detector backends | Shared TFLite SSD/YOLO processing, DeepStack removal, DEEPX/Axelera additions, accelerator/provider updates | Carry the complete upstream implementations; do not force their runners into Hailo async |
| Runtime-user initialization | Non-root Frigate/nginx, device grants, user-site runtime safeguards | Preserve upstream startup policy and add matching bundled-daemon privilege selection |
| System Health/stats | Hardware discovery and actual enrichment-device reporting | Identify configured external MPS without a local device probe; publish successful Hailo placement into the beta registry |
| Face recognition | Shared detector, five-point alignment and native landmark checks | Use the new native face implementation; retain SCRFD alignment and model-specific Hailo galleries without downloading CPU detectors |
| Bird/custom classification | Classification crop/resize and file-writing changes | Preserve upstream changes and picture-height crop fix; native and optional Hailo bird remain separate choices |
| Semantic search/transcription | Provider models, language migration, idle CPU/runner changes | Preserve upstream provider choices and Hailo CLIP alternative; do not reindex or change embeddings automatically |
| Recordings | Main/sub-stream retention and playback metadata | Apply the continuous-recording fallback independently per stream, retaining partial-file retry cleanup |
| Security/API/UI | Upstream authentication, proxy, permission, health-notice and model-form changes | Merge the full tag, retain Detector Info/dashboard, and adapt asynchronous clipboard handling |

The scoped upstream commit inventory follows below. Source review compares the
stable `v0.18.4` base to the exact beta tag, including Hailo, common detector
interfaces, device/model routing, runtime loading, hardware discovery, relevant
enrichment paths, and privilege initialization.

## Validation and deployment boundaries

The beta-specific regression suite checks migration preservation, ambiguity
rejection, option bounds, per-scene pipeline selection, and runtime placement.
Existing Hailo, request-pairing, region-slot, camera-counter, recovery, OCR,
download, diagnostics, and UI suites remain enabled. Linux checks use the exact
beta image and the beta's pinned Ruff version. Config translations are generated
from the new model schema during image builds.

No production config, database, images, enrollment, or index is changed by this
PR. A later hardware acceptance run must cover bundled non-root MPS, external
MPS, current object/face/bird/OCR models, Whisper coexistence, service-generation
recovery, and new database-migration/rollback behavior. A successful software
test is not a claim of beta hardware readiness.

## First deployment failure and startup regression

The first operator deployment of commit `9d67a744f` on December 31, 2026 failed
before camera/API startup and was rolled back. `detection_slots_mb()` still read
the removed `config.detectors` field. Previous sizing fixtures supplied that
legacy field, so passing software checks did not expose the startup failure.

Sizing now resolves each camera's model scene, uses the same largest-model input
buffer as allocation, and reserves two runtime cameras at the largest configured
region count. The image build and Linux CI both run real migrated configs through
`CameraMaintainer` construction and `FrigateApp.start_camera_processor`, with
only worker-thread startup and external IPC prevented. They cover serial, async
single-region, parallel-region, disabled-camera and mixed-scene configurations.
These checks do not open cameras, a database, or an accelerator.

A successful retry on hardware remains required. The failed deployment does not
establish 0.19 inference, recording, face/OCR/bird or Whisper operation. Keep the
recovered production stack running until a corrected image passes preflight.

## Scoped upstream commits

- `8fe35ace3` Refactor detector and model management (#23995)
- `27a40a507` Implement UI for managing multiple models (#24023)
- `396a2156b` Tweaks (#24067)
- `40793b847` Container security hardening (phase 2) (#24068)
- `3be59c9c1` Container security hardening (phase 3, breaking) (#24081)
- `b99c87f27` Fix NPU turbo key and priviledges set (#24138)
- `41bc1a584` Container security hardening (phase 4) (#24140)
- `6ae805097` Refactor Hardware Stats (#24150)
- `d183f03fe` Dynamically install and load detector dependencies (#24156)
- `8cd36416e` Avoid killing recovered detector during restart (#24146)
- `6bd6d3383` fix hardware stats crash when audio transcription is enabled (#24164)
- `70ce193e0` Improve System Health pane (#24188)
- `5cef6823a` Revamp Face Recognition (#24236)
- `9cba1c296` remove deepstack detector and all references to it (#24259)
- `7821ecbb4` Migrate Hailo detector key and support hailo device (#24327)
- `af0ba1919` Feat/deepx npu detector (#24336)
- `c959df32c` Apple Silicon Macs via lighter: ONNX detector on the Neural Engine and media engine decode (#24453)
- `6791df797` Fix ZMQ detector ignoring the endpoint in its device string (#24464)
- `a1c8bf99a` Miscellaneous fixes (#24498)
- `1bb61eb80` Refactor model scene definitions (#24508)
- `c06bf97b5` retry and report Frigate+ connection failures at startup (#24545)
- `79177db96` Update deps (#24623)
- `ff9eb8f18` Keep frame shared memory mapped (#24644)
- `b79e04397` Reduce idle CPU from thread pools (#24652)
- `d7bb780ff` Upgrade to ROCm 10.1 (#24708)
- `91e91c68e` Add Axelera Metis NPU detector plugin v.0.19 (#24270)
- `61fd753ae` Add accelerated input transform support to zmq detector protocol (#24731)
- `bbf23ccce` Refactor TFL so code is shared among all detectors (#24822)
- `2b4397bcb` Convert sensitive wall clock usages to monotonic (#24864)
- `4eb60af5a` Implement opt-in analytics (#24440)
- `b55723146` Don't run config ffmpeg as root (#24891)
- `9276502e4` Switch Debug Replay scenes at runtime (#24958)
- `7fd81171f` Miscellaneous fixes (#24970)
- `128729f5a` Update DEEPX detector to DX-RT 3.5.0 (#24989)
- `3c122150a` Fix ONNX Runtime CPU memory arena configuration (#25003)
- `2b4b1fdb8` Plus rate limit handling (#25075)
- `08dcb63a9` Boot ownership and device grant fixes (#25085)
- `aa063a28d` Change sync for CUDA to blocking sync, reducing wasted CPU overhead on spinlocks. (#24931)
- `70387a0c6` Update DEEPX detector to DX-RT 3.5.1 (#25331)

## Translation labels and image rebuilds

Build the Frigate target with `--build-arg SOURCE_REVISION="$(git rev-parse HEAD)"`.
The web-build stage passes this value to `VITE_GIT_COMMIT_HASH`, so locale requests
use the source revision instead of sharing `?v=unknown` across releases. This
argument must be present during the build; setting a container environment
variable after building does not change the compiled frontend. Only the Frigate
image needs rebuilding for this change, not the HailoRT service or Whisper.

If labels display as `Objectdetection` or `Title`, they may be missing-translation
fallbacks rather than a spacing/style problem. In an authenticated browser, open
Developer Tools, enable Disable cache in Network, and reload System. Inspect the
actual `/locales/<language>/views/system.json?v=<revision>` requests, including the
English fallback. Confirm the revision, HTTP status, JSON content type, and the
`health.title` and `health.hardware.objectDetection` keys. The English values are
`Health` and `Object detection`. A redirect/login HTML response, missing namespace,
or failed request needs fixing even when fetching the English URL separately works.
Also check `/locales/<language>/views/settings.json` for affected Settings labels.

Compare a fresh authenticated browser session with the affected session. Record
the selected UI language and sanitized request results; do not share cookies or
authorization headers. Correct server files alone do not prove a browser-cache
cause. After deploying a stamped image, verify the rendered labels on both desktop
and mobile before calling the issue resolved. No model, database, or inference
configuration change is required.

The authenticated desktop investigation reproduced `Title`, `Objectdetection`,
and `Hardwareacceleration` with document language `en`. The browser's observed
assets included `/locales/en/views/system.json?v=unknown` and
`/locales/en/views/settings.json?v=unknown`; reloading left the missing labels
unchanged. These observations confirm the unversioned locale URLs and the visible
fallbacks, but do not establish which response the translation loader consumed.
Post-deployment desktop/mobile verification remains required.
