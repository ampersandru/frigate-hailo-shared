# Building models for frigate-hailo-shared

This guide is for a new user with a supported Linux build machine and a separate
Frigate/Hailo runtime. It does not require the original author's containers,
private skills, NAS addresses, Docker manager, or calibration files. Review
[model licenses](../MODEL_LICENSES.md) before downloading, using, or redistributing
weights. Building a HEF yourself does not remove the source model's license.

## Build routes and their limits

Historical evidence recovery is complete. See the [final provenance audit](model-build-provenance.md)
for the captured hashes, architecture correction, and unavailable records. This
is an instruction guide for new builds, not a claim that the old HEFs can be
reproduced byte-for-byte. The DFC commands have not been run on this workstation.

| Model | Usable route in this guide | What is not established |
| --- | --- | --- |
| Object detection | Obtain a compatible licensed HEF, including a supported Frigate+ Hailo model | Rebuilding the original custom YOLOv9-M needs its separate export/configuration sources |
| SCRFD 2.5G | Pinned Model Zoo parse plus the maintained compiler helper | Exact historical command and binary reproduction |
| Baseline ArcFace | Source ONNX hash check, recovered preparation, maintained compiler helper | Original weight redistribution rights and clean-build accuracy |
| MobileFaceNet alternative | Pinned Model Zoo parse plus the maintained compiler helper | It is a different encoder from the captured baseline ArcFace HEF |
| Bird species | Compile a separately verified compatible ONNX, or use an independently verified licensed HEF | A validated TFLite-to-ONNX recipe for the historical bird build is unavailable |

**Do not run the recovered bird `build_v2.py` as a supported conversion recipe.**
Its quantization rewrite has not been validated against TFLite. This guide cannot
honestly supply a complete fresh TFLite-to-HEF rebuild from the available evidence.
The exact boundary and the requirements for a new converter are in section 5.
Until then, users without a verified bird HEF/ONNX should keep native bird
classification, with the Hailo option off.

## 1. Build and runtime prerequisites

- Linux x86-64 build environment supported by your Hailo Dataflow Compiler release.
  The reported builds used Python 3.10, DFC 3.31, and Model Zoo v2.15. Install the
  compiler and its dependencies through Hailo's documented software-suite process;
  it is not a public `pip install hailo_sdk_client` package. Access may require a
  Hailo developer account and acceptance of separate terms.
- The demonstrated runtime used HailoRT/firmware/PCIe driver 4.21.0 and a physical
  **Hailo-8**, not Hailo-8L. Use the compiler/runtime compatibility matrix for a
  different setup. The examples target `hailo8`; do not change only the filename
  and assume a Hailo-8L artifact is interchangeable.
- Install the matching HailoRT Python/runtime components if required by Model Zoo.
  The compiler machine does not need to own the accelerator. Never install or
  replace a live NAS driver merely to compile a model elsewhere.
- Git, NumPy, OpenCV, and ONNX tooling in the build environment. A supported GPU
  and sufficient representative calibration images may be required for the
  desired optimization level. Record DFC's actual optimization log; a fallback
  to level 0 is not proof of adequate accuracy.

From a checkout of this fork, create a working area outside the source tree:

```bash
# Run from the root of a checkout of this fork, using Bash.
set -euo pipefail
export FORK_DIR="$PWD"
export BUILD_DIR="$HOME/frigate-hailo-models"
mkdir -p "$BUILD_DIR/artifacts" "$BUILD_DIR/logs"

# Activate the Python 3.10 environment where DFC 3.31 is already installed.
python -c 'from hailo_sdk_client import ClientRunner; print("DFC import OK")'
git clone --branch v2.15 --depth 1 \
  https://github.com/hailo-ai/hailo_model_zoo.git "$BUILD_DIR/model-zoo"
git -C "$BUILD_DIR/model-zoo" checkout --detach \
  4bab414eff116a731c10083dec3bbbde13c8b1a6
python -m pip install --no-build-isolation -e "$BUILD_DIR/model-zoo"
export MODEL_ZOO="$BUILD_DIR/model-zoo"
hailomz --version
```

Use the vendor-supported dependency versions for that release. If installation
fails, resolve it using the actual SDK requirements; do not silently mix a newer
Model Zoo/compiler or download arbitrary replacement wheels. Keep `pip freeze`,
the Model Zoo commit, SDK versions, and all build logs with the output artifacts.
The pinned commit is recovered environment evidence, not a recovered SCRFD build
command. If the directory already exists, verify its revision instead of silently
reusing a different checkout.

Record installed distributions even if the SDK environment has no pip:

```bash
python - <<'PY' > "$BUILD_DIR/logs/environment.txt"
import importlib.metadata as metadata
import sys
print(sys.version)
for name, version in sorted(
    (d.metadata.get("Name", "unknown"), d.version) for d in metadata.distributions()
):
    print(f"{name}=={version}")
PY
git -C "$MODEL_ZOO" rev-parse HEAD > "$BUILD_DIR/logs/model-zoo-commit.txt"
```

No complete SDK lock file was supplied in the final evidence attachment. Install
through the vendor-supported suite rather than treating the historical converter
freeze or the reported package counts as an installation lock.

On the runtime host, inspect the installed hardware/runtime using the appropriate
container or host tools (`hailortcli scan`, `hailortcli fw-control identify`). Do
not open a competing VDevice while the shared worker owns the card. Parsing a
HEF's metadata is different from opening the hardware.

## 2. Calibration data

Supply your own representative images with permission to use them. These are
calibration inputs, not labeled accuracy test sets. Keep evaluation images
separate and do not bundle private faces or arbitrary downloaded photos in a
public model release.

- **SCRFD:** prepare real person/image crops using the same aspect-preserving
  640 canvas construction as `prepare_scrfd` in `frigate/util/hailo_face.py`.
  Save the prepared RGB content as ordinary image files in BGR-aware image tools.
- **Face embedding:** prepare 112x112 faces aligned using the worker's SCRFD
  five-point ArcFace template (`align_scrfd`), not merely stretched face crops.
- **Bird:** use representative bird-object crops resized to 224x224, matching
  `frigate/data_processing/real_time/bird.py`. Include relevant backgrounds.

The helper decodes images with OpenCV, converts BGR to RGB, and saves raw uint8
NHWC arrays. `--require-size` prevents resizing already-prepared face/detector
inputs. It does not perform face detection/alignment for you.

```bash
python "$FORK_DIR/tools/hailo/make_calibration.py" \
  --images ./prepared-scrfd-canvases --size 640 --require-size \
  --limit 1024 --output "$BUILD_DIR/scrfd-calib.npy"
python "$FORK_DIR/tools/hailo/make_calibration.py" \
  --images ./aligned-faces-112 --size 112 --require-size \
  --limit 1024 --output "$BUILD_DIR/face-calib.npy"
python "$FORK_DIR/tools/hailo/make_calibration.py" \
  --images ./bird-crops --size 224 \
  --limit 1024 --output "$BUILD_DIR/bird-calib.npy"
```

Check the printed shape/dtype/range. A source ONNX's NCHW layout does not establish
the parsed SDK network's calibration layout. The compiler helper checks the
parsed input shape and accepts only the confirmed RGB uint8 NHWC contract. Do
not transpose calibration blindly or apply normalization twice.

## 3. SCRFD face detector

The captured deployment identifies a Model Zoo SCRFD 2.5G HEF. The original
compilation command/log could not be recovered; do not claim it was locally
compiled or prebuilt based only on its filename. To build a new candidate, use
the pinned official configuration and script:

```bash
mkdir -p "$BUILD_DIR/scrfd"
cd "$BUILD_DIR/scrfd"
hailomz parse scrfd_2.5g --hw-arch hailo8
python "$FORK_DIR/tools/hailo/compile_model.py" \
  --har scrfd_2.5g.har --hw-arch hailo8 --input-size 640 \
  --model-script "$MODEL_ZOO/hailo_model_zoo/cfg/alls/generic/scrfd_2.5g.alls" \
  --calibration "$BUILD_DIR/scrfd-calib.npy" \
  --output "$BUILD_DIR/artifacts/scrfd_2.5g.hef"
```

`hailomz parse` obtains the checkpoint identified by the official network YAML.
Check that its terms permit your use. The ALLS script supplies normalization and
the required score activations. The worker expects nine raw outputs, at strides
8/16/32, with channel counts 8 (boxes), 2 (anchor scores), and 20 (five landmarks
per anchor). It does not expect an on-chip NMS face output.

Use the official source configuration's exact head selections. A different SCRFD
variant, input size, score activation, or landmark ordering requires adapter work.

## 4. Face embedding: provenance correction and supported route

The recovered build-host records link source `arcface.onnx` SHA256
`ec639a0429b4819130d1405a2d3b38beaa4cc4a6c5bd9cf48b94fdf65461de83`
to HEF SHA256
`a2a0053262142312ea2b6288521682c235006c78924ec4952584b54184cf2310`.
The bundle identifies this as Frigate's baseline PReLU ResNet ArcFace, not
MobileFaceNet. Its separate MobileFaceNet artifact has SHA256
`3c13c23b72fef261c998a31a3628bbe8b223ffbbfd4ed405b797f7c27d948adf`.
These are supplied build-host records, not binary hashes recaptured by this fork.
Output names alone do not establish model identity or architecture.

The pinned Frigate source downloads baseline ArcFace from
`https://github.com/NickM-27/facenet-onnx/releases/download/v1.0/arcface.onnx`.
After reviewing the source model's terms, download and verify it:

```bash
curl --fail --location \
  https://github.com/NickM-27/facenet-onnx/releases/download/v1.0/arcface.onnx \
  --output "$BUILD_DIR/arcface.onnx"
printf '%s  %s\n' \
  ec639a0429b4819130d1405a2d3b38beaa4cc4a6c5bd9cf48b94fdf65461de83 \
  "$BUILD_DIR/arcface.onnx" | sha256sum --check -
```

If the hash differs, stop and investigate rather than attributing the new file to
the historical build. This check identifies bytes, not weight-license permission.
The recovered `embedding/compile_arcface.py` bakes `(x/127.5)-1`
and sanitizes node names. It accepts environment variables SRC/CLEAN/CALIB_DIR/OUT,
not path options. To prepare only (in an SDK environment):

```bash
SRC="$BUILD_DIR/arcface.onnx" CLEAN="$BUILD_DIR/arcface_clean.onnx" \
  python "$FORK_DIR/tools/hailo/recovered/embedding/compile_arcface.py" parse
# Reuse the checked, already-aligned RGB calibration array from section 2.
python "$FORK_DIR/tools/hailo/compile_model.py" \
  --onnx "$BUILD_DIR/arcface_clean.onnx" --network arcface \
  --hw-arch hailo8 --input-size 112 \
  --calibration "$BUILD_DIR/face-calib.npy" \
  --output "$BUILD_DIR/artifacts/arcface.hef"
```

This command sequence has not been run here and does not promise byte-identical
output. Do not add another normalization script to the baked graph. The historical
compiler logs show 64 calibration samples and level-0 optimization, not a universal
64-sample SDK cap or successful accuracy recovery. Validate embeddings separately.

Alternatively, use the official `arcface_mobilefacenet` configuration below.
This builds a different encoder, not the exact historical artifact:

```bash
mkdir -p "$BUILD_DIR/mobilefacenet"
cd "$BUILD_DIR/mobilefacenet"
hailomz parse arcface_mobilefacenet --hw-arch hailo8
python "$FORK_DIR/tools/hailo/compile_model.py" \
  --har arcface_mobilefacenet.har --hw-arch hailo8 --input-size 112 \
  --model-script "$MODEL_ZOO/hailo_model_zoo/cfg/alls/generic/arcface_mobilefacenet.alls" \
  --calibration "$BUILD_DIR/face-calib.npy" \
  --output "$BUILD_DIR/artifacts/mobilefacenet.hef"
```

The official script supplies `(pixels - 127.5) / 127.5` normalization inside the
network. Do not add it a second time in the caller. Expect one 112x112x3 uint8 host
input and one 512-dimensional output. Validate embedding direction/similarity on
identical aligned tensors, then on hardware. The worker dequantizes the output
and L2-normalizes embeddings. It rebuilds its own model-specific gallery from
enrollment images; embeddings from different encoders cannot be mixed.

## 5. Bird species: supported build boundary

Native Frigate downloads Google's [965-class bird TFLite model](https://github.com/google-coral/test_data/blob/master/mobilenet_v2_1.0_224_inat_bird_quant.tflite)
and [ordered labels](https://github.com/google-coral/test_data/blob/master/inat_bird_labels.txt).
Native Frigate downloads these as `bird.tflite` and `birdmap.txt`. If you already
enabled native bird classification, copy those files from your model cache.
Otherwise obtain the files directly from that source repository and record their
full SHA256 and repository revision. This downloads source artifacts for a future
converter/reference test; it does not produce a supported bird ONNX or HEF:

```bash
export CORAL_COMMIT="$(git ls-remote https://github.com/google-coral/test_data.git HEAD | cut -f1)"
[[ "$CORAL_COMMIT" =~ ^[0-9a-f]{40}$ ]]
mkdir -p "$BUILD_DIR/bird-source"
printf '%s\n' "$CORAL_COMMIT" > "$BUILD_DIR/bird-source/upstream-commit.txt"
for file in mobilenet_v2_1.0_224_inat_bird_quant.tflite inat_bird_labels.txt; do
  curl --fail --location \
    "https://raw.githubusercontent.com/google-coral/test_data/$CORAL_COMMIT/$file" \
    --output "$BUILD_DIR/bird-source/$file"
done
sha256sum "$BUILD_DIR/bird-source/"*.tflite \
  "$BUILD_DIR/bird-source/inat_bird_labels.txt" \
  > "$BUILD_DIR/bird-source/SHA256SUMS"
```

These are newly computed source hashes, not recovered historical hashes. The
ordered labels must match the particular model; do not reorder or replace them
using a species list from another release.

The final evidence identifies the historical intermediate `bird_float.onnx` as a
Q/DQ graph, not a validated dequantized float graph. The command producing it is
unrecoverable. `build_v2.py` bypasses Q/DQ and deletes quantization nodes without
implementing general scale/zero-point/axis-aware weight dequantization. No supplied
harness validates that rewrite against the original TFLite. Repeating the old
script would repeat an unverified transformation, not complete the missing recipe.
The historical files remain available for audit only.

Choose one of these paths:

1. **Existing HEF:** obtain a compatible bird HEF under its own terms, ordered
   labels, full source/build provenance, and verification report. Independently
   verify its IO, output semantics, architecture, and actual predictions. Then
   continue with sections 6 and 7. The historical hash is an identifier, not a
   download source or an endorsement of conversion accuracy.
2. **Separately verified ONNX:** supply a 965-class bird ONNX checked against its
   actual reference, and continue with the compilation command below.
3. **Only TFLite available:** keep native bird classification. A new, validated
   converter must be implemented before a Hailo bird build can be recommended.
   This task is not satisfied by guessing a `tflite2onnx` CLI invocation.

For path 2, the compatible prepared graph must:

- Accept raw uint8 NCHW [1,3,224,224] RGB input. The parsed SDK input must be
  NHWC [224,224,3]; the helper checks this before optimization.
- Implement the reference's actual input quantization/normalization exactly once.
  The historical input was described as `(pixels - 128)/128`, but verify the
  source tensor's scale and zero point instead of assuming them for a new model.
- Use correctly dequantized constants or retain correct quantization semantics.
  Q/DQ operations are not generally identities. Removing softmax requires comparing
  reference probabilities to softmax of the new logits.
- Emit one 965-element logits or probabilities tensor, with the same ordered
  labels and background at index 964. Record which output kind it uses.
- Pass ONNX checker and an independent, nonempty numerical reference comparison
  on identical RGB images. Reject wrong shape/layout, nonfinite outputs, and empty
  datasets. Record tolerance, sample count, top-k agreement, and probability error.
  Such a comparison would be **new validation**, not a recovered historical result.

`verify_v2.py` is not a valid implementation of that gate. It omits the TFLite
batch dimension, compares raw reference output against logits, and can report
MAXDIFF=0 without testing images. `verify_v2b.py` compares derived ONNX graphs,
not the original TFLite. The package/version records do not correct those flaws.

After that independent gate passes, place the prepared graph at
`$BUILD_DIR/bird_verified.onnx`, and compile in the SDK environment:

```bash
python "$FORK_DIR/tools/hailo/compile_model.py" \
  --onnx "$BUILD_DIR/bird_verified.onnx" --network bird_species \
  --hw-arch hailo8 --input-size 224 \
  --calibration "$BUILD_DIR/bird-calib.npy" \
  --output "$BUILD_DIR/artifacts/bird_species.hef" \
  2>&1 | tee "$BUILD_DIR/logs/bird-compile.log"
```

Do not also pass a normalization ALLS script when preprocessing is already baked
into this bird graph. `compile()` returns the HEF bytes; the helper saves that
return value rather than assuming a `runner.hef` attribute. It saves parsed and
quantized HARs and a `.build.json` report so the build can be diagnosed later.

The bird compiler script/log targets **Hailo-8**. The earlier Hailo-8L
claim is withdrawn: no Hailo-8L bird artifact is evidenced. The reported
build-host rehash of the historical Hailo-8 HEF was
`3aea941764840ee98bd65c60235827c82f2a32fec8d8d00e9532b7ad8cbb862f`.
This is not a current deployed-file rehash. Different source/calibration/SDK
settings need not reproduce it byte-for-byte. Use your own output hash in the
manifest and UI. Current deployed bird metadata was not recaptured.

## 6. Verification before deployment

Keep these checks distinct:

1. **Conversion equivalence:** compare the TFLite/reference and prepared ONNX on
   identical RGB inputs. Account for the intentional removal of softmax: compare
   reference probabilities with softmax of the new logits, or compare matching
   pre-softmax tensors. An ONNX-vs-ONNX comparison is only as trustworthy as the
   independently validated reference.
2. **Translation/quantization:** use DFC's explicit `InferenceContext.SDK_NATIVE`
   and `SDK_QUANTIZED` on identical SDK-layout calibration/evaluation tensors.
   Agreement is not ground-truth accuracy. Inspect actual optimization passes,
   sample counts, outputs, and preprocessing; do not infer them from defaults.
3. **Hardware:** inspect each generated HEF with `hailortcli parse-hef`, confirm
   architecture/IO, then run real inference through the worker and adapter. A load
   or completion counter alone does not validate output semantics.
4. **Mixed workload:** in a brief planned exclusive-device test, confirm object,
   SCRFD, embedding, and bird completions, latency, errors, actual chip thermal
   readings, and restart behavior. Do not start a competing Hailo owner.

The recovered bird report stated 36/40 top-1 agreement and mean logit cosine near
0.98 in DFC emulation. A prior-session hardware fixture reportedly returned American Robin at
0.88 through the classifier adapter. These are reported results from that build,
not evidence that the original TFLite conversion was faithful, a universal
accuracy guarantee, or a verified new build. Threshold 0.9 rejects
the 0.88 fixture by design. A few same-person face checks likewise do not establish
general recognition accuracy.

## 7. Install artifacts and configure the fork

Transfer generated HEFs to the Docker host with your normal authenticated file
transfer method; a build container need not have the NAS filesystem mounted.
Stage files, compare full SHA256 at both ends, and verify the worker-visible bind
mount. Copying a HEF does not load it. Do not copy private calibration images.

Keep the manifest's `object` entry. Set `scrfd` and `embedding` to your actual
worker-visible paths and computed SHA256 values. For bird add:

```json
{
  "bird_species": {
    "kind": "tensor",
    "path": "/models/bird_species.hef",
    "sha256": "YOUR_ACTUAL_HEF_SHA256",
    "enabled": true,
    "input_shape": [224, 224, 3],
    "input_dtype": "uint8",
    "labels": ["YOUR_965_LABELS_IN_COMPILED_OUTPUT_ORDER"],
    "output_kind": "logits"
  }
}
```

This fragment is illustrative; do not install a one-label placeholder. Generate
the complete staged manifest with all 965 labels using the included helper:

```bash
python "$FORK_DIR/tools/hailo/add_bird_manifest.py" \
  --manifest ./models.json --hef "$BUILD_DIR/artifacts/bird_species.hef" \
  --labels ./birdmap.txt --worker-path /models/bird_species.hef \
  --output-kind logits --output ./models.with-bird.json
```

The input manifest must already use your object/face files and hashes. The helper
preserves those entries, hashes the bird HEF, extracts common names without
reordering classes, checks the final background entry, and refuses to replace its
input file. Use `probabilities` if your actual graph retains softmax.

Back up the current manifest/config and retain known-good HEFs. Stage the new
manifest and files, then recreate the sole worker to read the changed manifest.
A single-file bind mount can keep an old inode after an atomic file replacement;
do not assume `docker compose up -d` reloads it. Verify all models load and the
object/face operations still work before restarting Frigate. Never start another
worker against the same device. Select Hailo for face and/or bird in the UI and
restart Frigate after backend changes. See [installation and rollback](hailo-shared.md) for exact configuration
and service ownership requirements. Keep known-good files available for rollback.

Example configuration after the worker is verified (merge with your existing
configuration; do not replace your object tracking list). Replace the SHA placeholder
with the full hash generated for your bird HEF before saving:

```yaml
face_recognition:
  enabled: true
  model_size: hailo
  hailo:
    endpoint: /run/hailo-shared/worker.sock

classification:
  bird:
    enabled: true
    threshold: 0.9
    background_index: 964
    hailo:
      endpoint: /run/hailo-shared/worker.sock
      model: bird_species
      sha256: "REPLACE_WITH_YOUR_64_CHARACTER_HEF_SHA256"
      input_layout: nhwc
```

The object detector must emit `bird`, and `bird` must be in the applicable
`objects.track` list; otherwise species classification is not triggered. Face uses
the worker's fixed `scrfd` and `embedding` entries. Bird additionally selects its
optional model key/hash. For native bird classification, omit the `hailo` block
instead of inserting placeholders or changing unrelated classifiers.

## 8. Complete installation checklist

1. Keep the compatible object model and obtain face models using the routes above.
   For Frigate+ use your own account and the supported Hailo artifact; see
   [object model setup](hailo-shared.md). The original custom YOLOv9-M export and
   its NMS configuration are not reconstructed by these face/bird instructions.
2. Record actual source, label, calibration, model-script, and output hashes,
   environment inventory, Model Zoo commit, and full build logs. A `.build.json`
   report with `accuracy_verified: false` is not an accuracy pass.
3. Perform the separate metadata, inference, output, and mixed-workload checks in
   section 6. Capture actual temperature readings; historical CPU temperature is
   not Hailo chip telemetry. Retain restart/teardown results and errors.
4. Configure model paths/hashes in the staged manifest. For face select **Hailo**.
   For bird enable classification and then **Use Hailo**, only when a verified
   compatible HEF and ordered labels are available. The worker model key is
   `bird_species`, the expected SHA is your file's full hash, and layout is `nhwc`.
   Background index is 964 for the 965-class model. The default 0.9 threshold is
   a setting to validate, not proof of acceptable species accuracy.
5. Recreate the worker, verify core operations, then restart Frigate. Only one
   Frigate may use a database and only one worker may own the Hailo. If any load
   or inference check fails, restore the saved manifest/config and known-good
   files and recreate the previous services. Do not migrate or overwrite the
   production database as part of a model-only change.

The [provenance audit](model-build-provenance.md) closes historical evidence
recovery. Missing converter code, original full bird source/label hashes,
original SCRFD invocation, current deployed metadata, and weight-specific rights
remain explicitly unavailable. They are not invented to label this guide
end-to-end reproducible. A new faithful bird converter would be a separate
implementation and validation task.

No models were rebuilt, hardware accessed, or production services changed while
finalizing this guide. LPR remains native in the runtime; the separate offline
[experimental LPR build tools](../tools/hailo/lpr/README.md) do not enable it on Hailo.
