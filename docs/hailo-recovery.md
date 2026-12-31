# Hailo service recovery and vendor provenance

Current builds include upstream **Frigate 0.19.0-beta1** and its security fixes. Runtime
and host-driver compatibility remains HailoRT **4.21.0**. Existing HEFs do not need
to be rebuilt for these changes.

## Completion status, not just buffers

Enrichment calls use native `run_async` plus a completion callback and a bounded
wait. HailoRT 4.21's synchronous `run()` does not expose the completion callback's
failure status through its wait result. A finite output buffer alone therefore
does not prove a successful inference. Missing or failed callbacks now reject
the result before output decoding. This does not introduce enrichment batching.

## Service-generation protection

For an external daemon, put these environment variables on **Frigate**, not on
the Hailo service or in Frigate's YAML:

```yaml
environment:
  HAILO_MPS_ISOLATE_ENRICHMENT: "1"
  HAILO_MPS_GENERATION_URL: http://hailort-service:8080/api/generation
```

Enable the service dashboard so `/api/generation` exists. Preserve your chosen
dashboard authentication: supply `HAILO_DASHBOARD_TOKEN` to Frigate if the service
requires it, or explicitly enable trusted-network unauthenticated access on the
dashboard. The generation endpoint is subject to the same authentication rules.
For local setups an explicitly shared `HAILO_MPS_GENERATION_FILE` can be used
instead; configure only one generation source. With neither set, generation
checking is disabled. Native completion/error handling still operates.

Isolated enrichments check the identity before submission and after receiving a
result. A changed or unreadable identity discards the disposable SDK child.
Nothing from that failed request is replayed or returned as a valid result.

Object detection polls the configured identity in a background watcher, including
when idle, instead of adding HTTP to each detection call. A changed identity or
failed native completion invalidates the client. Only a dedicated
`frigate.detector:*` process exits immediately without calling destructors on
stale native handles; Frigate's detector supervisor recreates it. Library and
benchmark callers get an invalid session and must restart their owning process.
There can be up to one polling interval plus the bounded HTTP request timeout
before a change is detected; this is not an atomic server-side lease.

## Bounded enrichment retries and diagnostics

The isolated adapter normally waits five seconds after a failed session before
another request may start a new child. Three failures within fifteen minutes
pause retries for five minutes. These limits use a monotonic clock, so clock
adjustments do not shorten or extend recovery. Successful child starts retain
the recent failure history. Optional Frigate environment overrides are:

| Variable | Default | Allowed |
| --- | --- | --- |
| `HAILO_MPS_RECOVERY_LIMIT` | `3` | 1 through 100 failures |
| `HAILO_MPS_RECOVERY_WINDOW_SECONDS` | `900` | 1 through 86400 seconds |
| `HAILO_MPS_RECOVERY_COOLDOWN_SECONDS` | `300` | 5 through 3600 seconds |

Detector Info and the external dashboard show recovery state, successful starts,
retry time, and the last ten failure reason codes. These records contain no
frames, plate text, face identities, or embedding vectors. Idle diagnostics can
be stale, and retry times are estimates: a new request is needed after the wait.
Initial construction errors still surface to the owning feature; this is not
a promise that invalid models can be enabled successfully.

## Identified downstream daemon patch

Default builds apply `docker/hailo-mps/keepalive-steady-clock.patch` to pinned
HailoRT commit `0df636dcb6be9b3943a458591ad5213674a9845d`. It changes three
keepalive clock expressions/types in the **daemon only** from
`high_resolution_clock` to `steady_clock`. With libstdc++, the former can follow
wall-clock steps and prematurely expire live clients. This is a defensive fix;
it does not establish that a particular past disconnect was caused by a clock
step. Deliberately restarting the service also invalidates clients.

The default daemon is therefore **not byte-for-byte stock**. Native inference
RPCs, scheduling, model contracts, Python APIs, and host driver are unchanged.
`/opt/hailort-mps/share/build-info.json` records the upstream revision, patch
identity and SHA256. Frigate build diagnostics embed that metadata, and the
external dashboard exposes it under `/api/status.vendor` and displays it.
The image label `io.hailo.hailort.keepalive_steady_clock` records the build flag.

To build an unpatched upstream daemon, pass
`--build-arg HAILORT_KEEPALIVE_STEADY_CLOCK=0` to the same Docker build. The default
is `1`; only `0` and `1` are accepted. Use a distinct image tag for each variant.
Build and deploy both the Frigate and external service images from the intended
revision if you want both changes; updating only Frigate cannot patch an already
running external daemon.

## Validation

Portable tests cover rejected completion failures, generation changes while idle,
invalid-session cleanup, repeated recovery, I420 crop geometry, IPC handler
failures, and continuous retention without a detection watermark. Continuous
recording can store bounded older cache segments without object/motion data;
motion-only retention continues waiting for the necessary stats.

For a real-daemon clock test that needs **no Hailo device**:

```sh
docker build -f docker/hailo-mps/Dockerfile --target hailort-clock-test \
  -t hailort-clock-test .
docker run --rm hailort-clock-test
```

The test-only preload shim changes time only inside its daemon subprocess. It
does not change host time, require clock-setting capabilities, or enter normal
runtime images. Active clients must survive forward/backward steps; an inactive
client must still expire. An unpatched build should fail the forward-step check.

These changes require subsequent on-device validation under your workload. No
new hardware benchmark or production restart is implied by software tests.
See [source notices](hailo-ppocr-notices.md) for adapted contributions.
