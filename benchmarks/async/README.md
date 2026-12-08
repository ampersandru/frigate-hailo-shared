# External MPS async benchmark (production stays running)

This is a **benchmark-only** client of the existing external native HailoRT
service. Its Compose service and telemetry identity are both **benchmark**.
It never restarts Frigate, edits configuration, touches its database/gallery,
publishes a port or maps `/dev/hailo0`. It uses the already deployed Frigate
image with a Python entrypoint, bypassing s6 and the bundled daemon.

It still adds real load to the same Hailo. No test can promise zero latency
impact on production. Guards stop the benchmark on sustained camera degradation,
production detector restart, excessive detector latency, monitoring failure or
temperature at 85 C. These are safeguards, not service isolation or a guarantee
against a vendor service failure. Never recover by restarting production as part
of this test.

## What is compared

- **FIFO:** a preallocated, synchronous, batch-one client with one outstanding
  request; no next request until the current result has been decoded. This is
  the serial inference control, not a replacement of the vendor's ROUND_ROBIN
  scheduler with a global FIFO policy, nor a full stock-Frigate benchmark.
- **Async:** imports the deployed Frigate `HailoPipeline`, including its actual
  NMS decoding, buffer ownership, SDK queue sizing and batch-size fallback.
- Requested maximum bursts: **1, 2, 4, 8, 16**.
- Requested outstanding limits: **1, 2, 4, 8, 16, 32, 64**. Requested batch values
  larger than outstanding limits are redundant and omitted.
- **1, 2, 4 regions in flight per simulated camera frame**, with eight virtual
  cameras and the SAME four prepared image regions per frame in every case.
  Round-robin host admission avoids favoring the first virtual camera.
- Object-only benchmark traffic and mixed benchmark traffic (real SCRFD face
  detection, five-point alignment, selected face encoder, plus bird classifier,
  each enrichment at a default target of 2 operations/s).

Production continues its own object/face/bird/Whisper workload in both scenarios.
"Object-only" does not mean the accelerator is exclusively running objects.

**The region limit is a workload simulation using the actual async runner. It
is not an end-to-end test of Frigate's live `parallel_regions` integration.**
Changing that live setting while keeping Frigate completely unchanged is not
possible. No live camera frame-skipping or visible-name latency improvement can
be claimed from this simulator.

## Fixtures included

All PNGs are provided in [fixtures](fixtures), with original source URLs,
source SHA256, packaged SHA256 and transformations in
[manifest.json](fixtures/manifest.json).

| Fixture | Use | Credit / terms reported by upstream |
| --- | --- | --- |
| [face_astronaut.png](fixtures/face_astronaut.png) | Person/object input; SCRFD positive control and actual aligned embedding | NASA, Eileen Collins; public domain |
| [object_cat.png](fixtures/object_cat.png) | Cat/object input | Stefan van der Walt, CC0 |
| [bird_eagle.png](fixtures/bird_eagle.png) | Bird/object input and species classification | Dayane Machado, CC0 |

Provenance: [scikit-image v0.25.2 image documentation](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_fetchers.py)
and [hash registry](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_registry.py).
Packaged images are RGB PNGs limited to 768 pixels on the longest side. The eagle
source is grayscale; converting to RGB does not add color information. The face
fixture is not enrolled or compared to the user's gallery. These few public
images are **execution controls, not accuracy datasets**.

The script requires at least one object positive-control detection and a real
SCRFD face before mixed timing. It records bird top-three labels/scores without
claiming that a finite output proves correct species recognition. Review those
labels and the images. Bird classification is deliberately invoked directly,
independent of a live `bird` event, so it cannot stay idle during the test.

## Prepare on DXP2800

No image build or production cutover is needed. Copy this directory to a
benchmark-only working directory on DXP2800. Read the existing stack to discover
the actual image, container, private network, model paths, input color and bird
output contract. Do not substitute defaults for unknown values.

Create a private env file (0600), for example `/root/hailo-benchmark.env`:

```dotenv
BENCHMARK_IMAGE=THE_EXACT_IMAGE_CURRENTLY_RUNNING_FRIGATE
FRIGATE_CONTAINER=THE_EXISTING_FRIGATE_CONTAINER_NAME
HAILO_NETWORK=THE_EXISTING_PRIVATE_HAILO_NETWORK
FRIGATE_CONFIG_DIR=/mnt/docker/frigate-mps
BENCHMARK_RESULTS_DIR=/root/hailo-benchmark-results/UNIQUE_RUN
HAILORT_CLIENT_ADDRESS=hailort-service:50051
BENCHMARK_STATS_URL=http://frigate:5000/api/stats
HAILO_TELEMETRY_URL=http://hailort-service:8080
# Match the existing dashboard authentication mode; do not weaken it.
HAILO_DASHBOARD_ALLOW_UNAUTHENTICATED=1
HAILO_DASHBOARD_TOKEN=
```

If dashboard authentication is enabled, supply its existing token privately and
leave unauthenticated mode off. `BENCHMARK_STATS_TOKEN` is optional if the selected
stats endpoint supports bearer authentication. Verify the stats response is the
production instance, not a login page. The private port 5000 endpoint is usually
appropriate; do not publish a new port or disable Frigate authentication.

Only the model-cache/config directory is mounted read-only. If existing HEFs
are elsewhere, add a matching **read-only benchmark mount**, not a production
mount change. No model downloads are performed by this script. Do not map the
production database or recording directories into this service.

The service joins the existing Frigate PID namespace because this deployment's
HailoRT 4.21 clients need unique PIDs across containers. Production must remain
running for the entire test. A container called `benchmark` must not already
exist; inspect rather than deleting an unrelated container.

## Plan, smoke, matrix, confirmation

Commands below are examples. Replace object and face paths with the current
resolved HEFs. Never put `plus://` in `--object-model`: use its existing cached
file and preserve the production RGB/BGR contract. The model must expose a single
Hailo NMS-by-class output. The script uses RGB by default, configurable via
`--object-color bgr` when that is the actual contract.

```sh
# Run from this directory on the accelerator host.
docker compose --env-file /root/hailo-benchmark.env -p hailo-benchmark \
  -f compose.benchmark.yaml run --rm --no-deps benchmark plan
```

The default plan has **75 async configurations per scenario**, plus FIFO controls
before/after and every ten configurations. At 10 s warmup + 30 s measurement,
168 cases across both scenarios have a **112-minute minimum**, excluding model
setup, drain and monitoring overhead. `plan` never imports Hailo or opens a device.
Each `run` needs a fresh results directory. Do not silently shorten tests.

Run a small smoke test first, using a unique output subdirectory:

```sh
docker compose --env-file /root/hailo-benchmark.env -p hailo-benchmark \
  -f compose.benchmark.yaml run --rm --no-deps --name benchmark benchmark run \
  --output /results/smoke \
  --object-model /config/model_cache/ACTUAL_CACHED_OBJECT_FILE \
  --object-color rgb \
  --scrfd-model /config/model_cache/hailo/scrfd_2.5g-v2.15.hef \
  --face-model /config/model_cache/hailo/ACTUAL_SELECTED_FACE_ENCODER.hef \
  --bird-model /config/model_cache/hailo/bird_species.hef \
  --bird-labels /config/model_cache/bird/birdmap.txt --bird-output logits \
  --batches 1,4 --outstanding 1,8 --regions 1,2 \
  --scenarios object,mixed --warmup 5 --seconds 10
```

If it passes and production remains at baseline, use the same verified model
arguments for the full matrix with:

```text
--output /results/matrix
--batches 1,2,4,8,16 --outstanding 1,2,4,8,16,32,64 --regions 1,2,4
--scenarios object,mixed --repeats 1 --warmup 30 --seconds 30
```

This full matrix has a **168-minute minimum**, plus overhead. It is randomized
within each scenario with a recorded seed; interleaved FIFO controls reveal drift.
Model load time is outside measurement, but the warmup is not proof of steady
state. Choose finalists only after inspecting warmup, resource and baseline drift.

Confirm promising settings, using BOTH throughput and frame/request p95, with
90 s warmup, 120 s measurement and three repeats. Narrow the grid to the actual
finalists. For example, batch 4, outstanding 8/16 and regions 1/2 gives four
async settings plus FIFO controls per repeat, approximately **63 minutes** total
for the mixed scenario. Also run a rate-limited confirmation, e.g. `--fps 0.5`,
separately from the default closed-loop saturation test. Actual submissions can
fall below demand; simulated skip counts and achieved enrichment rates show this.

The one-CPU, 1 GiB Compose limits protect the host but may themselves constrain
results. Record them. Do not raise them silently to chase throughput, and do
not describe these numbers as an unbounded device ceiling.

## Set a maximum total runtime

Add **`--max-minutes 30`** to `run` to cap the entire run at 30 minutes.
The budget includes input/hash preflight, baseline collection, model setup,
positive controls, warmups and measured windows. Default **0** means no total
cap; existing per-case deadlines and safety guards still apply.

```text
benchmark run --max-minutes 30 ...the same verified model arguments...
```

Use the same option with `plan`. It reports the requested cap and
`full_plan_exceeds_budget`, so a short cap cannot be mistaken for a complete
matrix. The cap does **not** silently shorten warmups or measured windows.
A watchdog terminates only the current benchmark worker at the deadline; it
never signals Frigate or the HailoRT service. Monitoring and graceful cleanup
can keep the runner/container alive briefly beyond the cap.

Completed cases remain in CSV/Markdown. The active interrupted window is excluded.
`RUN_STATUS.json` records `status: time_limit`, `complete: false`, the cap and
elapsed time. Reaching a requested cap is a normal partial-run outcome (exit 0),
not an inference failure; failures still produce `STOPPED.json` and a nonzero
exit. Even a cap too short to finish one case produces a status report.

A truncated full sweep does not cover every combination, repeat or scenario.
For useful short tests, narrow the grid and choose `--scenarios mixed` explicitly
if mixed traffic is the priority. A warmup longer than the budget leaves no
complete measurement. Use fresh result directories for subsequent runs.

## Monitoring, stopping and output

Production stats and optional dashboard resource/client snapshots are sampled
approximately every two seconds. Guards stop only benchmark clients on:

- Missing monitoring twice consecutively.
- Any production detector PID change.
- More than two formerly active cameras falling below half their baseline
  processing FPS for three samples.
- Production detector inference speed exceeding six times baseline for three
  samples (a guard, not a performance acceptance threshold).
- Either reported chip temperature reaching 85 C. Missing sensors are not
  treated as zero; verify sensor availability before a long run.
- A failed native request, invalid output, timeout, failed positive control,
  or case subprocess exit/crash.

The orchestrator does not continue to another configuration after failure.
Abort with `docker stop -t 20 benchmark`, or Ctrl+C when attached. Never stop
`frigate`, `whisper`, or `hailort-service`. A killed client is not evidence that
teardown is safe; record exit status and check kernel/service logs afterward.

Artifacts include:

- `provenance.json`: HEF hashes, service address, harness hash and workload settings.
- `production-baseline.json`, `monitor.jsonl`, `production-after.json`.
- Each case: requested settings, positive-control detections, full measured-call
  JSONL, warmup-call JSONL, process log, and requested/effective limits in result.
- Mixed cases: face/embedding data-flow controls, bird top-three results,
  enrichment timings and achieved rates.
- `summary.csv` and `REPORT.md`, regenerated after every successful case.
- `RUN_STATUS.json` distinguishes a complete sweep from an expected runtime-cap stop.
- `STOPPED.json` if aborted by a failure, preserving all completed results.

Request latency is **issue to host result consumption**, including scheduling,
SDK work and output handling. Object image preparation is cached before timing
in both modes; these are not decode-plus-resize timings. Mixed face stages
include their actual host preprocessing/alignment. Frame latency covers four simulated regions.
Throughput counts completions consumed inside the measurement window, excluding
post-window drain. The dashboard uses `benchmark` for all model rows; actual
hardware batch membership remains unknown. Nothing in this test measures
first-person-to-visible-name latency or changes the production event database.
Compare only matched workloads/effective configurations. Reject a setting that
improves benchmark throughput while materially degrading production, even if
it stays below the emergency-stop guard.

## First time-boxed hardware report: cautions

An operator's ten-minute live test confirmed object decoding and SCRFD/alignment/
R50 embedding, but mixed timing did not complete because bird inference failed.
The initial harness incorrectly called `get_frame_size()` on a HailoRT 4.21
InferStream. That API is absent there. The harness now uses the product of its
output shape with flat FLOAT32 buffers and validates allocation before stream
configuration. A regression test covers a stream exposing only `shape`.

The operator reported a service-daemon restart and production detector recovery
after the failed first benchmark setup. Python cleanup is not a guarantee of
vendor-daemon survival. **Do not repeat the mixed bird failure on live production
until the original traceback and service logs have been reviewed.** Use preserved
`mixedsmoke/process.log`, `STOPPED.json`, native service logs and model contracts
for read-only diagnosis first. A failed call does not isolate the HEF as the cause.

Reported object-only async batch 4 / outstanding 8 / regions 1 achieved 137 calls/s,
but production detector latency peaked at 84.6 ms versus approximately 19 ms at
baseline and host CPU hit 100%. This does not establish an optimal production
configuration. Three-second warmups and short, drifting FIFO controls limit the
comparison. The run's completed-case count also needs reconciliation against raw
results. No additional production setting changes are justified by that summary.

## Portable checks

```sh
python3 -m unittest discover -s benchmarks/async -p test_benchmark.py
python3 benchmarks/async/hailo_benchmark.py plan
```

These validate the matrix, bounded out-of-order scheduler, reporting and safety
guards. Hardware compatibility and latency are still to be established by the
smoke test. Do not present software checks as Hailo execution evidence.
