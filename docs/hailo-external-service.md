# External HailoRT service and Whisper proof

Use the primary **`hailo-mps-parallel`** branch for this guide. External mode is a configuration option of the consolidated image, not a separate branch requirement. [Historical checkpoints](hailo-checkpoints.md) remain available as tags.

This branch provides three Docker build targets. Target `frigate-mps` is the unified Frigate image and default Dockerfile output. It starts bundled MPS when the config address is blank, or disables its bundled daemon when an external address is configured.

| Target | What runs |
| --- | --- |
| `hailort-service` | Vendor `hailort_service standalone`, owning the Hailo-8 (optional daemon-only keepalive clock patch) |
| `frigate-mps` | Unified Frigate: bundled MPS by default, external when configured (`external-frigate` is a compatibility alias) |
| `whisper` | Separate, opt-in Whisper Tiny/Base transcription HTTP API and file-test CLI |

```mermaid
flowchart LR
  F[Frigate container\nobject + face + optional bird clients] -->|native HailoRT gRPC / TCP| S[HailoRT service container]
  W[Whisper test container\nencoder + decoder clients] -->|native HailoRT gRPC / TCP| S
  S -->|host PCIe driver| H[One Hailo-8]
```

Whisper does not run inside the service daemon. Its CPU dependencies and retries
remain separate from Frigate. The HailoRT service speaks the vendor's native
protocol; the Whisper application exposes a limited OpenAI-compatible HTTP
transcription API. It is not a Wyoming server.

## Optional prebuilt face and bird models

Selecting **Hailo > ArcFace R50** downloads the pinned encoder directly from
Hailo Model Zoo on restart. Enabling **Use Hailo** for bird classification with
the default model/label paths downloads the bird HEF and matching labels from
this fork's GitHub Release. Both downloads are hash-verified, persist in the
config cache, and target Hailo-8. Default SCRFD also downloads directly from Hailo; supply custom models separately.
No compiler or developer account is needed for these prebuilt presets. See
[automatic model downloads](hailo-mps.md#bring-compatible-models) for setup,
limitations and YAML, or retain the [build guide](building-hailo-models.md) for
custom compilation. This works with either internal or external MPS.

## Runtime research: is 4.24 required?

**No evidence establishes 4.24 as a prerequisite for this design.** The pinned
official [HailoRT 4.21 source](https://github.com/hailo-ai/hailort/tree/v4.21.0)
already implements native MPS and TCP addressing via `HAILORT_SERVICE_ADDRESS`.
On Linux, a nondefault address selects service-over-IP; the client disables
shared-buffer transport when the address environment variable is supplied.
This branch also sets `HAILO_SERVICE_SHARED_MEMORY_OFF=1` explicitly.

The official v4.21-to-v4.24 source comparison shows v4.24 adding
`OsUtils::is_pid_alive(client_pid)` to disconnected-client cleanup. This can
misinterpret a client's container PID in the server's namespace. A
[community report](https://community.hailo.ai/t/hailort-4-24-0-mps-fix-frigate-0-18-3-on-raspberry-pi-5/20051)
describes premature cleanup and related lifetime fixes. Its
[fork README](https://github.com/pmelendez2/hailort/blob/main/README-MPS.md)
states that the proposed patched release is not yet published; do not assume
upstream 4.24 or that fork's main branch contains the fixes.

Therefore the first test retains **4.21.0** across service, clients, host driver
and firmware, rather than changing a working host to 4.24 speculatively. This
is a conservative test baseline, not a claim that all 4.21 cleanup issues are
solved. Cross-container inference and repeated client-exit/restart tests remain
required. A future 4.24 route must validate matching components, exact fixes
and all existing HEFs before deployment.

The full current Hailo Apps installer validates newer 4.23/4.24 combinations.
This image does not install that whole suite: it uses a
[pinned reference Whisper example](https://github.com/hailo-ai/hailo-apps/tree/1df9b45c940c6d82f84716d9502176c192072089/hailo_apps/python/standalone_apps/speech_recognition)
through the lower-level InferModel API. Whether the downloaded HEFs load and
transcribe correctly on 4.21 is an explicit preflight/hardware gate, not assumed.

On December 3, 2026, HTTP range requests for the first 64 KiB of each pinned
metadata URL's Hailo-8 asset found the version string `3.31.0` in all four files:
Tiny encoder (22,070,491 bytes), Tiny decoder (38,098,706 bytes), Base encoder
(46,075,038 bytes) and Base decoder (69,053,156 bytes). This header-only
observation is consistent with the DFC 3.31 generation used with 4.21; it is not
a full HEF parser result, checksum verification or hardware test. It supplies
no evidence that these assets require 4.24 specifically.

## Endpoint setting

In Frigate's settings, **Networking > External HailoRT service address** accepts
a literal `host:port`, for example:

```yaml
networking:
  hailo_service_address: hailort-service:50051
```

The unified Frigate image reads this before `/init` and again before each fresh
Frigate process starts. **Blank or omitted selects the built-in service.** A nonempty
address disables the built-in daemon and selects native TCP. This config field,
not the container's `HAILORT_SERVICE_ADDRESS`, selects the mode; the bootstrap
clears stale TCP environment values in bundled mode.

Switching modes requires a **container restart/recreation** so the supervised
daemon is started or disabled consistently. Move `/dev/hailo0` to Frigate for
bundled mode, or to the external service container for external mode. Stop the old
device owner first. A process-only restart refuses a mode change. Changing one
external address to another can use a Frigate restart. There is no automatic
local fallback if the configured external service is unreachable.

The same `frigate-mps` build target handles both modes. Async configuration is
independent of service placement. Existing face/bird and Frigate+ model settings
remain unchanged. The separate dashboard is packaged in the external daemon
container; bundled mode retains Frigate's Detector Info.

TCP mode copies inference data through the vendor protocol. It avoids shared
buffer mounts and may add overhead compared with the tested local-socket build.
Do not assume the earlier measured timings transfer to this deployment.

The vendor listener uses insecure gRPC, without authentication/TLS in this
configuration. The supplied Compose file does **not** publish its port to the
host. Keep it on a trusted private Docker network. Do not expose it through an
internet reverse proxy. A reachable TCP port alone does not establish working
inference or model capacity.

## PID identity limitation of the initial proof

TCP removes the shared-buffer/IPC requirement, but the 4.21 server still tracks
clients by numeric PID. Different containers can produce the same PID. The
optional Whisper proof therefore joins **Frigate's PID namespace** to give its
client a distinct PID alongside Frigate's clients; it does not share IPC or need
`/dev/hailo0`. Frigate retains PID 1 for s6. The daemon runs in its own container.

This makes the Whisper test lifecycle dependent on Frigate's PID namespace:
stop/recreate the test client when recreating Frigate. Do not advertise fully
independent arbitrary-container client lifecycles from this test. General
cross-host/client-identity support needs additional vendor guidance/testing.
Restarting the service affects all clients; automatic full recovery is not yet
established. Restarting just Whisper must leave Frigate inferring.

## Build before any device outage

The December 4, 2026 deployment report describes these three images running on
a DXP2800 Hailo-8 with HailoRT 4.21.0: seven successful Tiny transcriptions while
Frigate kept inferring, including two Whisper stop/start rounds. Object inference
averaged 21.2 ms versus approximately 20 ms before cutover. Face/bird clients
loaded; that report does not establish new live face or bird recognition results.
These are operator-reported results, not independently reproduced benchmarks.
The first deployment needed a startup-gate workaround; current source fixes s6
environment inheritance and direct-script imports. Rebuild before removing that
workaround. External mode also skips local PCIe temperature probes rather than
logging missing-device errors; remote sensors remain unavailable.

Linux Docker is required. Build targets share stages to avoid rebuilding the compiler for
each image. The daemon image reuses Frigate's ABI-compatible base and contains
unused base-image files; only the vendor daemon is launched.

```sh
cp docker/hailo-external/.env.example docker/hailo-external/.env
# Edit .env for copied config/DB locations and existing media.
export FRIGATE_MPS_REVISION="$(git rev-parse HEAD)"
export FRIGATE_MPS_BUILD_NOTES="external service test"
docker compose -f docker/hailo-external/compose.yaml --profile whisper build
```

The published base observed in CI contains glibc 2.41 but bookworm APT sources.
The build repairs sources from the **installed libc ABI**: 2.36 selects bookworm,
2.41 selects trixie; other ABIs fail for inspection. An explicit `APT_SUITE`
override must match that detection. It does not downgrade libc. Whisper's venv
uses the original resolved Python executable so APT cannot silently switch away
from the interpreter matching HailoRT's bindings. The frontend's 4096 MB Node
heap allowance is already included.

Preserve your current image/config/stack. Stop the old device owner before
starting this service. Use copied config/database data with a consistent final
database copy while Frigate is stopped; preserve existing ports/media and do
not start old/new stacks against the same database simultaneously. Adapt the
Compose file to the existing stack/network/mounts instead of losing them.
Preserve existing environment/secrets too. For Frigate+ keep the existing
`PLUS_API_KEY` in the local `.env` or the stack's existing secret mechanism;
do not replace the `plus://` object model with a different HEF for this test.
The host driver/firmware are not installed or changed by these builds.

## Prepare Whisper without accessing the accelerator

Review model licence terms before downloading. No model weights are included in
the repository or image. The downloader resolves exact Hailo-8 Tiny/Base HEFs
and tokenization arrays from the pinned official resource metadata, downloads
the OpenAI tokenizer and records local hashes. Those hashes are provenance,
not checks against published vendor checksums.

```sh
mkdir -p docker/hailo-external/models docker/hailo-external/audio
# Place a short, known spoken phrase in audio/test.wav (maximum 30 seconds).
docker run --rm -v "$(realpath docker/hailo-external/models):/models" \
  --entrypoint /opt/whisper-venv/bin/python hailo-whisper-mps:4.21.0-test \
  /opt/frigate/docker/hailo-external/whisper/fetch_assets.py --variant tiny
docker run --rm -v "$(realpath docker/hailo-external/models):/models" \
  -v "$(realpath docker/hailo-external/audio):/audio:ro" hailo-whisper-mps:4.21.0-test \
  --audio /audio/test.wav --variant tiny --preflight
```

These preparation commands use plain `docker run` without any device or shared
PID namespace. If `.env` uses custom model/audio directories, substitute those
same paths in the bind mounts. Neither preparation operation constructs a
VDevice. Do not stop production merely to prepare assets.

The reference code is minimally adapted to enable native MPS, bound SDK calls,
and allow the decoder loop to stop. Encoder and decoder inference use Hailo;
audio preprocessing/tokenization and the decode-control loop use host CPU/RAM.
There is no CPU neural-network fallback. Tiny is the initial lower-load test;
Base is opt-in only after Tiny and existing Frigate workloads pass.

## Hardware acceptance, then a mixed test

```sh
docker compose -f docker/hailo-external/compose.yaml up -d hailort-service frigate
docker compose -f docker/hailo-external/compose.yaml logs --tail 100 hailort-service frigate
docker compose -f docker/hailo-external/compose.yaml --profile whisper run --rm whisper \
  --audio /audio/test.wav --variant tiny --timeout 120
```

First require real object detection/recording and existing face recognition to
work through the external endpoint. In Hardware Info, expect the external TCP
address and client activity; service PID/RSS and chip sensors may be unavailable
because they are no longer local to Frigate. Never interpret that as zero usage.

Then require an intelligible transcription of the known phrase, successful
encoder/decoder execution, clean Whisper exit, no new kernel faults and continued
Frigate detections. Record latency, camera skips, error counts and device behavior
before/during/after Whisper. Test repeated Whisper exits/restarts and confirm
Frigate continues. Do not claim sharing/accuracy from loading HEFs or a TCP
healthcheck. If Frigate detection fails, stop this stack, restore the previous
bundled image/stack and investigate offline.

## OpenAI-compatible transcription endpoint

The Whisper image starts a single-worker HTTP server by default. Its scope is
the common file-transcription subset, not the whole OpenAI API:

- `GET /v1/models` advertises `whisper-1`.
- `POST /v1/audio/transcriptions` accepts multipart `file` and `model`.
- `response_format=json` returns `{"text":"..."}`; `text` returns plain text.
- `GET /health` reports asset/transport readiness, loaded state and failures,
  without allocating a model. It does not prove a working transcription.
- Optional `Authorization: Bearer ...` authentication uses `WHISPER_API_KEY`.
- Requests are serialized against persistent encoder/decoder clients. A
  concurrent request returns 429; a failed native client returns 503 and
  requires a Whisper-container restart. No CPU network fallback is enabled.

`whisper-1` is a compatibility alias for the configured **local Tiny or Base**
HEFs, not a claim to run OpenAI's hosted model. Set `WHISPER_VARIANT=tiny`
initially. Use `base` only after preparing its matching assets. English is the
initial supported language; the pinned example forces English decoding.
Non-English language requests, prompts, nonzero temperature, streaming and
subtitle/verbose response formats are rejected rather than silently emulated.
The initial file limit is 25 MiB and 30 seconds of decoded audio.

After preparing assets and confirming Frigate works with the external service:

```sh
docker compose -f docker/hailo-external/compose.yaml --profile whisper up -d whisper
curl http://127.0.0.1:10300/v1/audio/transcriptions \
  -H "Authorization: Bearer YOUR_LOCAL_KEY" \
  -F model=whisper-1 -F file=@test.wav -F response_format=json
```

Omit the Authorization header if you deliberately left the local key unset.
Compose publishes the Whisper API on **127.0.0.1:10300** by default. To allow a
trusted LAN client, set `WHISPER_BIND_ADDRESS` to the appropriate host interface
and configure a local API key; do not expose this test server publicly. Keep the
underlying vendor gRPC listener unpublished.

For clients supporting custom OpenAI endpoints, the base URL is
`http://HOST:10300/v1`, model `whisper-1`, with the configured local key.
Home Assistant's [built-in OpenAI integration](https://www.home-assistant.io/integrations/openai_conversation/)
currently explicitly disallows third-party OpenAI-compatible endpoints.
It cannot directly use this server. A custom integration supporting a configurable
speech endpoint can; native Assist integration through
[Wyoming](https://www.home-assistant.io/integrations/wyoming/) requires an additional
Wyoming adapter, which is not implemented here. An OpenAI-compatible HTTP endpoint
does not automatically become a Wyoming service.

## Recovery and daemon provenance

See [service recovery](hailo-recovery.md) for generation guards, bounded enrichment retries, and the default daemon-only keepalive clock patch. This is an identified downstream daemon change; native RPCs, model contracts, Python APIs, and the host driver are unchanged. Dashboard `/api/status.vendor` reports the applied patch and upstream revision.
