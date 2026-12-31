# Parallel Frigate clients and HailoRT service dashboard

The primary `hailo-mps-parallel` branch consolidates bundled and external native
MPS with optional async object requests. Its external-service implementation
originated on `hailo-mps-external`; no branch switch is needed for either mode.
A December 5, 2026 operator report
validated bounded async load tests and concurrent Whisper on a full Hailo-8; see
[the measured results and caveats](../README.md#reported-parallel-mps-hardware-results). The native MPS protocol remains unchanged. Current builds apply a documented
[daemon-only keepalive clock patch](hailo-recovery.md) to HailoRT 4.21. The Frigate request pipeline is adapted from
Brian's Frigate 0.18.2 patch set (pipeline/counter patches 0003 through
0011). Unrelated camera-guard and GenAI backports are not included.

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

## Service mode

The default `frigate-mps` image now selects its native service from config. Leave
`networking.hailo_service_address` blank for built-in MPS; set host:port to disable
the built-in daemon and use an external service. Switching modes requires a
container restart/recreation and correct `/dev/hailo0` ownership. The old
`external-frigate` build target is an alias, not a separate implementation.
Use [the bundled Compose](../docker/hailo-mps/compose.bundled.yaml) for a one-container
setup. The external Compose remains the service/dashboard/Whisper option. There
is no silent fallback from an unreachable external endpoint.

## Controls

```yaml
models:
  - scene: default
    devices: ["hailo:PCIe"]
    path: /config/model_cache/hailo/object.hef  # Use your existing HEF or plus:// model
    hailo:
      multi_process_service: true
      async_mode: true
      batch_size: 4
      max_in_flight: 16
      parallel_regions: 1
networking:
  hailo_service_address: ""  # Built-in MPS; set host:port for external MPS
```

| Setting | Default | Range / behavior |
| --- | --- | --- |
| `async_mode` | `false` | Opt-in request pipeline; false retains the previous serial object runner |
| `batch_size` | `4` | 1 to 16; maximum scheduled object burst, not a requirement to wait for a full batch |
| `max_in_flight` | `16` | 1 to 64; bounds live object bindings/submissions; capped by SDK queue capacity |
| `parallel_regions` | `1` | 1 to 4; simultaneous regions within one camera frame, only with async enabled |

Controls are exposed by Frigate's schema-driven model settings UI. Config
translations are generated from source during the image build. All changes
require restarting Frigate. The effective batch is capped by max_in_flight and
SDK capacity; an SDK batch-size rejection retries smaller batches, while unrelated
configuration errors fail visibly. The chosen limits appear in client diagnostic
details. They are limits, not a guarantee the device has that many requests queued.

The initial pipeline supports **one detection process per async model scene**. It still shares
MPS with face, bird and Whisper; those are enrichment clients, not additional
object detectors. Multiple object detectors are rejected with a config error in
pipelined mode because their shared result buffers do not provide safe ownership
across independent runners.

Request IDs reject superseded replies. Each region has independent input/output
slots; results are converted before native output buffers are reused. Camera
counters report processed/skipped/slow frames, dropped frames and missed regions;
object counters expose timeouts and late replies. A timed-out frame is not an
accuracy success simply because the detector stays alive.

Start with batch 4 and parallel_regions 1. Test batches 1, 2, 4, 8, 16, then
parallel_regions 2 and 4. Larger bursts may improve multi-context throughput but
delay face or Whisper. The friend's reported throughput gain is not a benchmark
of this MPS integration. Single-context models or idle scenes may gain little.

## Dashboard availability and scope

Hailo's official runtime provides `hailortcli monitor`; no bundled official MPS
web dashboard was found in the reviewed runtime or documentation. Community web
dashboards exist, but are not this daemon's built-in UI. References:
[official runtime](https://github.com/hailo-ai/hailort),
[Hailo service monitoring guidance](https://community.hailo.ai/t/hailo-monitor-does-not-work-when-using-hailo-service/121).

This optional dashboard wraps supervision/monitoring around the native vendor
daemon, including the identified keepalive patch in default builds. It does not proxy, replace or intercept the native inference RPCs.

```mermaid
flowchart LR
  F[Frigate object / face / bird] -->|Native MPS TCP| S[Vendor hailort_service]
  W[Whisper encoder / decoder] -->|Native MPS TCP| S
  S --> H[Hailo-8]
  F -.->|Bounded snapshots| D[Service dashboard HTTP]
  W -.->|Bounded snapshots| D
  D -.->|Local process and optional sensor sampling| S
  B[Browser] -->|Diagnostics HTTP (auth configurable)| D
```

The dashboard provides:

- Native daemon PID, process CPU and RSS; service uptime and host CPU/RAM.
  Resource metrics have rolling graphs of the last 60 browser samples (about two
  minutes). Missing values create gaps, never zeroes. History is in browser memory
  only and resets on reconnect/reload.
- Best-effort local chip temperature sensors and firmware/device identity.
  Core power is explicitly unavailable; no unsupported power measurement is made.
- Instrumented model clients: service name, model basename, stage, client PID,
  configured/closed status, completion/error counters and telemetry freshness.
- Recent call timestamp, duration, service, model/stage and completion status.
  Whisper encoder and each autoregressive decoder invocation are separate calls.

CPU/RSS are host software resources, not Hailo utilization or accelerator memory.
Host readings can reflect the Docker host rather than cgroup limits. Model-call
durations include client/service/scheduler wait, not pure device compute.

Only instrumented clients are visible. An unrelated native MPS client is not
magically observable by this HTTP service. Each client retains its last **32**
calls, sends bounded snapshots at approximately one-second intervals while
active, and the dashboard shows up to 200 calls across up to 128 client records.
Snapshots can be dropped under backpressure. This is a sampled recent history,
not a complete audit log. Idle clients can show "No recent telemetry"; this does
not establish failure. Client wall-clock timestamps assume synchronized clocks.
No images, tensors, audio, transcripts or enrolled identities are collected.

## Build and enable

Use the [external-service build/setup guide](hailo-external-service.md) and
[face/bird model build links in the README](../README.md#building-face-and-bird-hefs).
Build all three image targets from this branch if using Whisper call telemetry.
Keep the existing config/database/media mounts and Frigate ports.

Add to the private `docker/hailo-external/.env` or equivalent stack environment:

```dotenv
HAILO_DASHBOARD_ENABLED=1
HAILO_DASHBOARD_TOKEN=REPLACE_WITH_A_RANDOM_SECRET_AT_LEAST_16_CHARACTERS
HAILO_DASHBOARD_BIND_ADDRESS=127.0.0.1
HAILO_TELEMETRY_URL=http://hailort-service:8080
```

By default, a token is required. To explicitly allow an unauthenticated dashboard,
set `HAILO_DASHBOARD_ALLOW_UNAUTHENTICATED=1` and leave the token empty on the
service and clients. Use this only on a trusted local network; both viewing and
telemetry ingestion then accept unauthenticated requests. A configured token
still takes precedence, even when this flag is set. If no valid token is configured
and unauthenticated access is not allowed, the dashboard is disabled with a warning
but the native inference daemon continues running.

When authentication is enabled, the token must be the same on service, Frigate and Whisper. It protects both
status and ingest APIs. Keep it out of Git/logs. The web shell is public; operational data requires bearer authentication unless
unauthenticated mode was explicitly enabled. Enter the token in the page;
it is retained only in browser memory. API and native gRPC endpoints are separate.

```sh
export FRIGATE_MPS_REVISION="$(git rev-parse HEAD)"
docker compose -f docker/hailo-external/compose.yaml --profile whisper build
docker compose -f docker/hailo-external/compose.yaml --profile whisper up -d
```

Visit `http://127.0.0.1:10301`. For trusted LAN access set the bind address to the
appropriate host interface and protect traffic with a trusted HTTPS reverse proxy
or VPN. HTTP bearer tokens are not encrypted in transit. Keep vendor port 50051
unpublished. The reference Compose preserves existing external stack image names;
use distinct revision tags when moving builds between hosts.

Dashboard is disabled by default. Optional local sensor sampling can be disabled
with `HAILO_DASHBOARD_SENSORS=0` on the service if control access causes trouble.
Unavailable sensors must not prevent inference or dashboard operation.

Frigate and Whisper need no dashboard device mapping. The daemon container still
owns the physical Hailo. Whisper retains the documented shared PID-namespace
limitation: recreate it when recreating Frigate. This work does not solve arbitrary
cross-host client identity or automatic recovery after daemon restart.

## Validation before production

Software tests cover request/response ownership, queue/batch bounds, late replies,
output-buffer reuse, restart paths, telemetry auth/input bounds and dashboard HTTP
assets. Run Linux-only runner/camera tests in the Frigate image. Portable tests:

```sh
python3 -B -m unittest frigate.test.test_hailo_parallel \
  frigate.test.test_hailo_mps frigate.test.test_hailo_diagnostics \
  frigate.test.test_hailo_service frigate.test.test_hailo_whisper_api
```

On real hardware, compare the same recorded workload with async off/on before
claiming a throughput benefit. Measure object throughput/skips, p50/p95 call and
frame-completion latency, face responsiveness and Whisper latency. Confirm counters
continue through a busy multi-camera burst and repeated client restarts, with no
new kernel errors. Verify dashboard temperatures on this hardware rather than
assuming control APIs work concurrently with the daemon. Keep a known-good image
and consistent database/config backup; no production deployment is performed by
this source change.

## Async diagnostics and recent-call batching fields

Frigate's **Detector Info** button displays requested async/batch/concurrency/region
settings alongside effective SDK limits, call rate, recent-sample p50/p95, timeout
and late-result counters. Requested values are not evidence of effective capacity.

Recent-call rows in the service dashboard report async mode, maximum batch limit,
outstanding requests observed at submission, and each call's elapsed duration.
**The native callback does not expose actual hardware burst membership or whole-burst
execution duration.** These fields are deliberately unknown; overlapping requests
or a configured batch limit do not establish that a particular request was batched.
This diagnostics update does not change scheduling or add artificial client batches.

## Client average call duration

The HailoRT dashboard's Model clients table shows **Average call duration**
between Completed and Errors. This is the arithmetic mean of successful call
durations since that client started, including host/service/scheduler wait.
Errors are excluded. It resets per client instance. Before the first successful
call, or for an older client without this metric, it shows Unavailable rather
than zero. It is separate from recent-call sampling and not pure NPU compute time.
Rebuild Frigate and the dashboard service image to get the metric and new column;
rebuild Whisper too if you want its clients to publish the lifetime average.
