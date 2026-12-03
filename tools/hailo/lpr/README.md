# Experimental LPR build candidates

This is an offline model-build experiment, not a Frigate LPR backend. Native LPR
and its UI remain unchanged. Do not add these models to the production worker.
The current worker does not expose an OCR/tensor operation for these outputs.

## What has actually passed

The four small-profile sources downloaded by Frigate 0.18.3 were obtained at pinned
upstream commits, checked with ONNX, and prepared as fixed-shape candidates:

| Profile | Raw NCHW ONNX input | Output retained |
| --- | --- | --- |
| plate | uint8 [1,3,256,256] | Six raw YOLO box/class heads at strides 8/16/32 |
| text | uint8 [1,3,640,640] | Text probability map [1,1,640,640] |
| orientation | uint8 [1,3,48,192] | Orientation probabilities [1,2] |
| recognition | uint8 [1,3,48,320] | CTC character probabilities [1,40,6625] |

For each profile, three deterministic random tensors passed CPU ONNX Runtime
equivalence between the normalized source graph and the baked-input graph, with
maximum absolute output difference 0. The plate comparison covers the raw heads,
not the original NMS output. Reports and source hashes are in `results/`.
These checks establish graph/preprocessing equivalence only. They do not establish
readable plates, quantization accuracy, DFC support, or Hailo execution.

No HEF has been compiled here: this workstation has no DFC/Linux build runtime.
The downloaded OCR recognizer contains attention-related MatMul, Softmax, and
normalization operations. Fixing its input width does not establish DFC support.
Do the parse-only checks first and preserve the first unsupported operation.
Do not silently cut off the OCR head and call its features recognized text.

## Recreate prepared ONNX candidates

Use a separate ONNX conversion environment with NumPy, ONNX, and ONNX Runtime.
The exact local versions are recorded in `results/environment.json`; the Python
3.10 DFC environment is separate. Obtain model weights under their original terms.
No weights, private images, calibration tensors, or SDK packages are committed.

```bash
export LPR_TOOLS="$PWD/tools/hailo/lpr"
export LPR_BUILD="$HOME/frigate-lpr-build"
python "$LPR_TOOLS/fetch_sources.py" --output "$LPR_BUILD/sources"
for profile in plate text orientation recognition; do
  python "$LPR_TOOLS/prepare.py" --sources "$LPR_BUILD/sources" \
    --output "$LPR_BUILD/prepared" --profile "$profile"
done
```

The downloader uses immutable upstream commits. Preparation expects the exact
YOLO export's six named final convolutions and fails if they change. It removes
the DFL/NMS tail by exposing those tensors, rather than trying to compile dynamic
ONNX NonMaxSuppression. CPU DFL, sigmoid scores, NMS, coordinate restoration, and
native text-map/CTC postprocessing still need to be exercised in a later harness.

Normalization is baked into each candidate. Do not add another normalization ALLS:
plate divides by 255; text uses per-channel means/stds from Frigate; orientation
and recognition use `(pixels - 127.5)/127.5`. Channel order is preserved, not
automatically changed to RGB. Match the native LPR caller's tensor order.

The fixed dimensions are experimental choices. Native Frigate uses variable
resizing/padding, especially OCR width. These shapes are not a drop-in native
replacement. For real-image comparisons, apply the same crop, enhancement,
channel order, resize, and padding before comparing both paths. Normalized
zero/mean padding is not necessarily representable exactly in uint8 raw pixels.
Do not resize arbitrary images and claim native-pipeline equivalence.

## Hermes: compile on the existing Linux build environment

Use the existing supported Python 3.10 / DFC 3.31 environment and target the
verified physical Hailo-8 (`hailo8`). Do not upgrade drivers, install SDKs on the
NAS, or guess Hailo-8L from a filename. No accelerator is required for compilation.
Copy the prepared ONNX and JSON reports together into the build directory.

First perform parse-only checks, each in a new output directory:

```bash
# Activate your existing DFC 3.31 environment first.
set -o pipefail
mkdir -p "$LPR_BUILD/logs"
for profile in plate text orientation recognition; do
  python "$LPR_TOOLS/compile_candidate.py" \
    --onnx "$LPR_BUILD/prepared/$profile.onnx" \
    --output "$LPR_BUILD/parse-$profile" --hw-arch hailo8 \
    2>&1 | tee "$LPR_BUILD/logs/parse-$profile.log"
  # Inspect each exit status. Continue to other profiles if one is unsupported.
done
```

No `--stage` argument defaults to parse only. A successful parse saves `parsed.har`
and `build.json`; it does not establish compilation or inference support. A failed
parse must be reported as failed with the full diagnostic. Do not broaden this
experiment into a replacement OCR model or a runtime integration without review.

For candidates that parse, supply representative calibration arrays from real
vehicle/plate/text inputs you have permission to use. Arrays must be nonempty
uint8 NHWC [N,H,W,3] at the profile's fixed dimensions, in the same channel order
as its caller, without reapplying normalization. Do not use the random equivalence
tensors as calibration or treat calibration images as held-out evaluation data.

```bash
profile=orientation  # Repeat only for candidates with valid calibration data.
python "$LPR_TOOLS/compile_candidate.py" \
  --onnx "$LPR_BUILD/prepared/$profile.onnx" \
  --output "$LPR_BUILD/compiled-$profile" --hw-arch hailo8 \
  --stage compile --calibration "$LPR_BUILD/calib/$profile.npy" \
  2>&1 | tee "$LPR_BUILD/logs/compile-$profile.log"
```

The helper saves parsed/quantized HARs and the bytes returned by `compile()`.
Keep actual optimization-pass logs and sample counts. It does not assert a fixed
64-sample compiler cap or force accuracy optimizations that the environment cannot
run. Do not fabricate successful HEF hashes or promise identical build hashes.

## Hardware testing comes after compilation

Return HEFs, build reports, source/prepared hashes, SDK dependency/version records,
and compiler logs for review. Keep private calibration images out of the handoff.
Inspect generated files using installed `hailortcli parse-hef` before inference.
If quantization metadata is omitted by the CLI, capture it through the runtime API.

Then arrange one exclusive-device offline test using the proven single-process
VDevice ROUND_ROBIN harness. No manual activation, no competing process, no live
manifest edits. Start each new model alone; verify real submissions and output
buffers, then test alongside object/face/bird workloads. Include restart/teardown
behavior and actual chip telemetry. The existing worker's bird-only tensor
validator must not be bypassed to force these models into production.

Frigate/UI integration is a separate task after useful output and stable mixed
execution are demonstrated. Hailo's Model Zoo v2.15 LPRNet is not an alphanumeric
fallback: its documented output is ten digits plus blank. See its
[upstream model description](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.15/hailo_models/license_plate_recognition/README.rst).
