# Reported Hailo benchmarks and validation

These are operator-reported results from the DXP2800 deployments and offline
probes supplied during development, through December 7, 2026. They were not
independently rerun for this document. Raw logs remain with the operator; the
filenames below identify the evidence, not downloadable repository artifacts.
Older shared-worker results are historical controls, not measurements of the
current native MPS implementation. No weights or private camera captures are
included here.

For a reproducible, production-live sweep of serial/async settings over the external
service, use the [benchmark harness and Hermes handoff](async/README.md). Its
region limit is a simulator, not a live Frigate configuration change.

## Reading the results

- Accelerator: **full Hailo-8**, not Hailo-8L. Most tests used driver, firmware
  and HailoRT **4.21.0** on the DXP2800. The detector plugin name `hailo8l` does
  not identify the physical chip. CPU reference timings are not established as
  coming from the same CPU/host, so do not interpret their ratio as a speedup.
- Model-call durations include host, native service/scheduler wait and output
  handling unless explicitly scoped otherwise. They are not pure NPU time.
- Complete-operation timings additionally include preprocessing/postprocessing.
  Throughput, per-call latency and first-person-to-visible-name delay differ.
- Snapshot last calls, client-lifetime averages and recent 32-call percentiles
  are separate measurements. Samples from different stages cannot be summed
  into a single event latency.
- All configured models share device capacity. A loaded model or zero errors
  proves neither recognition accuracy nor acceptable latency under every load.

## Current implementation: native MPS and async object detection

The December 5 test used commit `22cce24a5`, a looped 10-second front-door fixture
as a detect-only camera, and eight 120-second windows. Other live cameras kept
running, so background demand varied. Warm up at least 90 seconds and repeat.

| Fixture demand / settings | Total object calls/s | Fixture processed fps | Fixture skipped fps |
| --- | ---: | ---: | ---: |
| 5 fps, serial | 14.8 | Not reported | Not reported |
| 5 fps, async | 17.2 | Not reported | Not reported |
| 20 fps, serial, run 1 | 35.5 | 15-16 | 4-5 |
| 20 fps, serial, run 2 | 30.6 | 15-16 | 4-5 |
| 20 fps, async batch 4 / regions 1, warm | **46.0** | **17.8** | **2.3** |
| 20 fps, async batch 8 / regions 1 | 40.6 | Not reported | Not reported |
| 20 fps, async batch 4 / regions 2 | 40.5 | **18.5** | **1.5** |

Batch 4 / regions 1 was retained. It requested 16 outstanding requests and
reported **8 effective slots**. This is an observed SDK limit for that setup,
not a universal rule. Recent call p50/p95 were **17.0 / 25.2 ms**, drawn from at
most 32 samples, not every call in the benchmark. One initial async window read
7.9 calls/s and was reported as a cold-pipeline observation; it is not a warm
performance result.

Zero inference errors and zero missed regions were reported across the eight
windows. An intermediate, retained client row separately had one error; final
production rows had zero. The measured benefit is directional under saturation,
not a universal 5x gain or a guarantee that larger batches improve throughput.
At low demand these tests do not establish a meaningful improvement.

Concurrent Whisper transcription and restarts passed while object completions
advanced. Face recognition resolved Andrew during replay testing; bird remained
idle. No claim of simultaneous neural execution on the silicon is made.

## Time-boxed external-service follow-up (provisional operator summary)

A later ten-minute budget covered smoke attempts and a partial object matrix.
Its four-minute matrix cap preserved completed cases and excluded an interrupted
window. Actual per-case CSV/raw logs were not supplied with the summary, so the
following numbers remain operator-reported and need reconciliation.

| Benchmark client setting | Reported throughput | Reported request latency | Simulated frame p95 |
| --- | ---: | --- | ---: |
| FIFO controls | 49.1 / 42.2 calls/s | p50 approximately 17.5 ms | approximately 712 ms |
| Async batch 1 / outstanding 1 | approximately 42 calls/s | Not specified | Not specified |
| Async batch 1 / outstanding 8, regions 1 then 2 | approximately 53 / 63 calls/s | p50 127-147 ms | Not specified |
| Async batch 4 / outstanding 8, regions 1 | 137.0 calls/s | p50 56.1 / p95 78.3 ms | 291 ms |

Warmup was only three seconds, measured windows 30 seconds, with eight virtual
cameras and four fixed regions/frame. These are benchmark-client measurements
under concurrent production load, not whole-Frigate frame performance. The FIFO
windows differ by about 14%, so describing them as stable or claiming a precise
speedup is premature. The summary says six completed matrix cases, but its listed
combinations total seven; raw case files must establish the actual denominator.

Production detector latency peaked at **84.6 ms** against approximately **19 ms**
baseline, host CPU reached **100%**, and chip temperature reached **55.4 C**.
Staying below the emergency guard does not make this production impact acceptable.
Batch 4 is promising among the settings tested, not proven optimal. Batches 8/16,
higher outstanding limits, regions 4 and complete mixed windows were not tested.

Object positive control detected a person at score 0.9997. SCRFD/alignment/R50
embedding executed, but bird inference failed before a mixed window completed.
The original benchmark setup used an unsupported `InferStream.get_frame_size()`
API; its flat-buffer shape-based replacement is now included in the harness.
The operator reported a native service daemon restart and production detector
recovery following that failed setup. This is a reliability incident, even though
no intentional production restart/redeploy occurred. Original error/service logs
are needed before attributing bird failure to its HEF or claiming cleanup is fixed.

Production was reported restored to 19.05 ms, 17/19 cameras processing, no current
client errors and unchanged config/stack. Historical faults and their recovery
must not be erased by resetting counters. Recording continuity needs timestamped
segment evidence interpreted against each camera's configured recording mode.

## Native MPS deployment observations

These snapshots have different workloads and averaging scopes. They are not a
controlled before/after comparison.

| Deployment / model | Reported measurement |
| --- | --- |
| Internal MPS, early object detector | 21.44 ms detector inference speed; chip 45.5 C |
| Internal MPS `3608f4e`, object | 9,629 completions; approximately 25.4 calls/s; last call 19.3 ms; detector metric 25.4 ms |
| Same internal MPS, SCRFD | 164 completions; last call 42.4 ms |
| Same internal MPS, ResNet-100 embedding | 56 completions; last call 34.7 ms |
| Same internal MPS, bird | Configured, zero calls, idle |
| External MPS, initial cutover | Object average 21.2 ms; previous snapshot approximately 20 ms |
| External MPS `38be4b75b` | Object average 23.3 ms; all four model clients configured |
| Async `70c61261a`, object | Recent p50 17.841 ms / p95 26.129 ms; 32 successful samples; 12.42 calls/s over 60 seconds |
| Same async snapshot, face calls | SCRFD last 9.397 ms; embedding last 31.909 ms |

The `70c61261a` face diagnostics separately reported rolling face operation
65.07 ms and semantic image operation 262.27 ms. Latest live stage samples were
face detection 38.385 ms, alignment 0.417 ms, embedding request 33.015 ms and
match/blur adjustment 0.35 ms. These may come from different attempts. Enrollment
samples were detection 171.687 ms, alignment 6.271 ms and embedding 42.861 ms.
These values do not measure first-person-detection to visible name.

December 7 deployment `a38986105` retained the existing config: native PaddleOCR,
existing semantic backend, **ArcFace R50**, async batch 4 / regions 1. Its new
successful-call **client-lifetime averages** were:

| Client | Completed | Errors | Average call ms |
| --- | ---: | ---: | ---: |
| Object | 5,074 | 0 | 68.307 |
| SCRFD | 248 | 0 | 80.708 |
| ArcFace R50 | 80 | 0 | 33.466 |

These averages can include gallery/startup work and scheduling contention; they
are not warm standalone benchmark times. Detection was 19.9-20.8 calls/s against
a 19.0 baseline snapshot, with 17/19 cameras processing at the same baseline fps,
725 recording segments in ten minutes, zero restarts and no new kernel faults.
A separate probe snapshot showed Frigate 3.40 GiB and service 440 MiB against a
7.51 GiB container limit; this is host memory, not chip SRAM or proof of no leak.

## Whisper Tiny sharing the external service

| Test | Outcome / complete request duration |
| --- | --- |
| Initial external MPS | 7/7 exact known-fixture transcriptions, including after two restarts |
| Fixed external image | 5/5 exact fixture transcriptions |
| Async traffic, five requests | All exact; warm **1.16-1.19 seconds**; first request 16.5 seconds |
| Later async image, three requests | All exact; warm **1.16-1.24 seconds**; first request 13.2 seconds |
| Two Whisper stop/start rounds | Object completions advanced 4,300 to 4,426 to 4,556; transcription worked afterward |

Cold model loading is separate from steady request time. One known fixture does
not establish general speech accuracy. Whisper restarts do not establish MPS
server-restart recovery. Its API authentication remains separate from dashboard
authentication.

## Face models and recognition

The historical encoder called "MobileFaceNet" in the three-model hardware report
was actually **ArcFace ResNet-100**, pinned by HEF hash `a2a00532...`. The optional
Model Zoo **MobileFaceNet (2.04M parameters)** is a different artifact; no hardware
latency or live-recognition benchmark for that preset has been reported here.
Model Zoo **R50 (31.0M parameters)** is now used in the operator's live deployment.

Live recognition was observed after the old shared-worker fix (Andrew, reported
confidence 0.9474) and after native MPS cutover (Andrew, confidence 0.9920 and face
detection score 0.8096). Confidence is Frigate's transformed score, not raw cosine.
These events demonstrate a working path, not a measured false-accept rate.

### Offline positive control: MobileFaceNet FP32, not its HEF

Corrected SCRFD decode, RGB input and ArcFace 112 five-point template were tested
with 15 LFW identities, three gallery and three probe images each. Threshold 0.4
was a comparison setting, not a production recommendation. SCRFD detected 45/45
native evaluation images; median face width was 96 pixels. Same/different-person
cosine medians were 0.699 / 0.015. Native identification accepted 42/45 correctly,
rejected three and assigned no wrong identities. Pairwise false accepts were
1/1,890, a different metric from open-set identification.

| Actual median face width, synthetic downscale | Correct 1:N identification | Wrong identity | Rejected known |
| --- | ---: | ---: | ---: |
| 96 px | 93% | 0 | 3 |
| 43 px | 96% | 0 | 2 |
| 31 px | 93% | 0 | 3 |
| 24 px | 96% | 0 | 2 |
| 18 px | 84% | 0 | 7 |
| 12 px | 56% | 0 | 20 |
| 9 px | 30% | 9 | 21 |

The smallest source-size test detected 43/45 probes. This sensitivity curve is
not a minimum usable camera-face size. Clean synthetic downscaling omits camera
blur, compression, pose and lighting. Byte-hash deduplication did not establish
absence of near-duplicate/same-event photographs.

On the common subset of 20 probes, SCRFD alignment gave separation 0.668,
19/20 true accepts and pairwise FA 1/502, versus the Frigate two-point harness's
0.438, 16/20 and 5/502. That harness fed full images to FacemarkLBF; it does not
establish a production Frigate alignment defect. Earlier broken decode/template/
color and forced-padding camera experiments are superseded, not accuracy evidence.

## Bird species

- The existing Hailo-8 bird HEF was reported at **2.7 ms last call** after two
  calls in an old shared-worker dashboard snapshot. This is not an average or
  a live-camera classification benchmark. Later native MPS rows were idle.
- An early compiler-emulation check reported 36/40 top-1 agreement and logit
  cosine around 0.98. Its reference/conversion evidence was subsequently audited;
  treat it as provisional, not validated source-TFLite-to-HEF accuracy.
- The recovered QDQ ONNX conversion check later reported top-1 10/10 and maximum
  probability delta 0.0019456 versus TFLite, with top-five overlap 3.6 under ties.
  This concerns the conversion candidate, not a new compiled/hardware result.
- Downloads and label order are checked. **Live bird accuracy is still pending.**

See [model build and provenance notes](../docs/building-hailo-models.md).

## Semantic search: paired CLIP ViT-B/32

The exact Model Zoo HEFs were exercised through native MPS offline while
production retained its existing semantic model. These are **post-load** timings.

| Encoder / timing scope | n | Mean ms | Median ms | Min-max ms |
| --- | ---: | ---: | ---: | ---: |
| Hailo image, complete operation | 12 | **112.57** | **102.60** | 59.9-204.2 |
| Hailo text, complete operation | 32 | **64.28** | **65.15** | 50.8-83.2 |
| FP32 CPU image, vision forward + projection only | 6 | 34.22 | 32.30 | 31.9-44.2 |
| FP32 CPU text, tower forward only | 16 | 22.75 | 22.90 | 20.5-26.3 |

Hailo times include image resize/crop or text tokenization/LUT, model call and
projection/normalization. CPU times exclude image preprocessing and text
tokenization/pooling. **Scopes and hosts are not matched: no speedup claim is
supported.** Hailo native-call-only CLIP timing was not instrumented. This is an
OpenAI CLIP reference comparison, not a benchmark against Jina or the current
production semantic provider.

| Run-order split | n | Mean ms | Median ms | Min-max ms |
| --- | ---: | ---: | ---: | ---: |
| Image, first sample per fixture | 6 | 115.90 | 108.65 | 77.9-192.6 |
| Image, second sample | 6 | 109.23 | 95.85 | 59.9-204.2 |
| Text, first sample per prompt | 16 | 66.58 | 66.05 | 53.6-83.2 |
| Text, second sample | 16 | 61.97 | 62.65 | 50.8-72.7 |

These splits describe order, not separately measured cold/warm costs. Adapter
loading was **1.947 s**, CPU reference loading 0.26 s; neither is included in
per-call figures. Whole-probe time 5.4 s is not an inference average. Probe max
RSS was 534.7 MB, user CPU time 4.98 s. An image-only channel-swap control (n=12)
measured mean 113.71 ms, median 105.25, range 72.5-187.7 ms.

### CLIP agreement / retrieval

| Comparison | RGB, current adapter | BGR swap control |
| --- | ---: | ---: |
| Mean image cosine against FP32 | **0.9487** | 0.9033 |
| Image cosine range | 0.8992-0.9727 | 0.8538-0.9381 |
| Image-to-text top-1 agreement with FP32 | **5/6** | 3/6 |
| Mean rank correlation | 0.9554 | 0.9500 |
| Expected text-to-image hits | 7/14 | 8/14 |

The FP32 reference itself hit 8/14. These small counts do not support choosing
BGR; swapping worsened every color fixture's embedding agreement. A grayscale
control was unchanged (cosine 1.0). Text cosine agreement was 0.9377-0.9595.
Using FP32 text with Hailo RGB images gave 8/14, suggesting the text encoder is
a useful follow-up for the one end-to-end miss. Repeated embeddings were finite,
unit-normalized and deterministic (cosine 0.99999976-1.0).

Evidence: `hailo_probe.json` (`images[].times_ms`, `texts[].times_ms`),
`clip_comparison.json`, `ref_meta.json`, `clip_reference_v3.py`,
`clip_channel_comparison.json` and `clip_probe_run.txt`. The text log lines do
not themselves contain timings. Accuracy and retrieval require a larger held-out
set before a production reindex is justified.

## LPRNet: digits-only recognition

The pinned Model Zoo checkpoint cannot emit letters. This test is **not** the
complete PaddleOCR alphanumeric pipeline. Native plate localization remains;
Hailo LPRNet replaces whole-plate OCR and bypasses PaddleOCR text/orientation.

| Model / input | n | Mean ms | Median ms | Min-max ms | Scope |
| --- | ---: | ---: | ---: | ---: | --- |
| Hailo, RGB control (incorrect convention) | 70 | 10.24 | 9.20 | 7.8-29.4 | `model.run()` |
| Hailo, **BGR corrected** | 70 | **10.85** | **9.30** | 7.8-29.7 | `model.run()` |
| ONNX CPU reference, RGB | 70 | 47.15 | 47.00 | 44.2-59.7 | `session.run()` |
| ONNX CPU reference, BGR | 70 | 46.89 | 46.95 | 44.3-51.1 | `session.run()` |

Preprocessing is outside these timers. Cold loading was 0.153 s. CPU and Hailo
host equivalence was not established, so the ratio is not a deployment speedup.
The output contract is `lprnet/avgpool1` **1x19x11**; the adapter also handles
source-style 5x19x11. Its initial load-gate bug is fixed.

Keeping BGR, as required by this HEF's baked BGR-to-RGB conversion, improved mean
logit cosine from 0.9661 to **0.9976** and worst max-absolute difference from
18.94 to 0.47. Real-plate exact reads improved 1/40 to **3/40**, matching the FP32
ceiling of 3/40. Digit-sequence ratio was 0.573 to 0.586 (FP32 0.582). Blank
negative outputs improved 5/6 to 6/6 (FP32 6/6); color-control agreement improved
1/4 to 4/4. Execution works, but real-plate accuracy remains poor. Keep PaddleOCR
for general alphanumeric plates.

Evidence: `lpr_probe.json`, `lpr_ref.json`, `lpr_comparison.json`,
`clip_channel_comparison.json`. LPR needs BGR; CLIP needs RGB. Do not generalize
one model's convention to another.

## Earlier experimental LPR text detector, separate from LPRNet

The custom `lpr_text.hef` (`cc0dd169...`) ran alone on Hailo-8: 30 repeats,
zero errors, p50 **22.4 ms**, clean exit and no new kernel fault. A pooling rewrite
was FP32-equivalent within floating-point rounding, and DFC float emulation
matched. Squashing plate crops to a square prevented useful number localization;
aspect-preserving letterbox corrected it without recompiling the HEF.

Corrected inputs on eight held-out fixtures gave:

| Fixture | HW vs quantized emulation correlation | Binary agreement at 0.5 | HW / reference number-region boxes |
| --- | ---: | ---: | ---: |
| ak399 | 0.960 | 0.990 | 4 / 4 |
| ak848 | 0.951 | 0.989 | 3 / 3 |
| al1156 | 0.973 | 0.992 | 2 / 1 |
| al1528 | 0.966 | 0.990 | 4 / 2 |
| ar1258 | 0.976 | 0.992 | 5 / 3 |
| ar127 | 0.979 | 0.994 | 1 / 1 |
| ar1487 | 0.978 | 0.992 | 2 / 2 |
| ar810 | 0.966 | 0.990 | 1 / 1 |

All had at least one number-region box using reference DBPostProcess. Box counts
differ, and max pixel difference was 1.0; these metrics do not imply exact maps.
The eight-input run took 0.20 s overall, not a separately measured per-call
latency. The earlier squash-input comparison had MAE 0.0088, correlation 0.945
and binary agreement 99.1%, but is not corrected-input accuracy evidence.

This proves localization on those fixtures, **not transcription**. Plate and
orientation candidates compiled; the PP-OCR recognition candidate failed
allocation, including a bounded max-optimization retry. That failure is scoped
to the tested graph/compiler settings, not proof that no OCR graph could fit.
These custom HEFs are not enabled by the current LPRNet setting.

## Historical single-process shared-worker controls

These predate native MPS. One process owned a ROUND_ROBIN VDevice; models were
configured once with no manual activation. Their results do not predict current
multi-process scheduling latency.

### Two-model execution

| CLI run | YOLOv9-M fps | SCRFD 2.5G fps |
| --- | ---: | ---: |
| Standalone | 74.3 | 714.5 |
| Shared, 60 seconds | 47.3 | 47.4 |

The resolution-matched threaded YOLO control, a separate harness, was 53.2 fps:

| Requested SCRFD rate | YOLO fps | Face drops |
| --- | ---: | ---: |
| 1/s | 50.9 | 0 |
| 5/s | 49.3 | 0 |
| 10/s | 48.3 | 0 |
| 20/s | 45.7 | 0 |

SCRFD hit every target. YOLO throughput declined approximately 14% at 20 face
requests/s and 7% at 5/s versus that control. Face submission-to-completion
median was 12-16 ms, p95 20-24 ms, maximum about 35 ms; YOLO median 13-16 ms,
p95 18-22 ms. A five-crop burst once per second drained in about 121 ms with
YOLO 47.0 fps; ten crops drained in about 235 ms with YOLO 48.5 fps. Zero drops.
An earlier 5.8 fps result was CPU-bound panorama decoding and was discarded.
The proposed device-DDR/context-switch explanation was not established.

### Three-model sustained proof

| Model | Completions in ten minutes | Throughput | Median call ms |
| --- | ---: | ---: | ---: |
| YOLOv9-M | 33,233 | 55.3 fps | 14.2 |
| SCRFD | 2,996 | 5.0/s | 14.7 |
| ArcFace **ResNet-100** | 2,996 | 5.0/s | 37.3 |

Total **39,225 calls, zero inference errors**; RSS stayed at 262 MB, peak chip
temperature 88 C. Short 5/s tests, 20/s face-plus-embedding requests and ten-crop
bursts also completed without errors; the 20/s test reported about 19/s per
model. Do not infer long-term reliability or a recommended thermal limit from
this bounded run.

Teardown separately crashed in 10/10 three-model exits and 1/5 single-model
exits in that harness. Malformed SDK input could abort a stream until
reconfiguration; admission validation is required. Later clean exits do not
prove the historical HailoRT teardown defect universally fixed.

After the worker's flat FLOAT32 NMS-buffer fix, a 15-second real-crop integration
test completed object 292 / face 292 / embedding 291, reported roughly 40-48 ms
per operation in that pattern, rejected malformed input before submission and
then served valid input. One SIGTERM exited cleanly. Old live last-call snapshots
were object 12-15 ms, SCRFD 4-6 ms and ResNet-100 31-41 ms, separate from these
sustained results.

Historical evidence: `hw3.py`, `hw3_10min.log`, `RESULTS-multimodel.md`,
`probe_hw.py`, `teardown-crashes.log`. The old wheel lacked service support;
that does not mean HailoRT 4.21 cannot provide MPS when built with service support.

## What remains unproven

Live bird accuracy; MobileFaceNet preset hardware performance; broad CLIP
retrieval quality and matched end-to-end comparison to the user's semantic
backend; useful general alphanumeric LPR from LPRNet; daemon-restart recovery;
and long-term saturated multi-application operation. The native Frigate defaults
remain available. See [quick start](../docs/hailo-quick-start.md) and
[experimental model setup](../docs/hailo-lpr-semantic.md) before opting in.
