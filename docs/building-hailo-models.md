# Building models for frigate-hailo-shared

This guide is for a new user with a supported Linux build machine and a separate
Frigate/Hailo runtime. It does not require the original author's containers,
private skills, NAS addresses, Docker manager, or calibration files. Review
[model licenses](../MODEL_LICENSES.md) before downloading, using, or redistributing
weights. Building a HEF yourself does not remove the source model's license.

**Reproducibility status:** recovered source scripts, environment records, and
compiler logs are now included in [tools/hailo/recovered](../tools/hailo/recovered).
They have been inspected, not executed with DFC here. The supplied bundle README
contains commands and verification claims that its scripts do not implement.
Read the [audit](../tools/hailo/recovered/README.md) before using those files.
Prepared-ONNX compilation is supported by the maintained helpers below. A clean
TFLite-to-HEF reproduction remains incomplete; do not treat historical results as
new validation.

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
export FORK_DIR="$PWD"
export BUILD_DIR="$HOME/frigate-hailo-models"
mkdir -p "$BUILD_DIR" "$BUILD_DIR/artifacts"

# Activate the Python 3.10 environment where DFC 3.31 is already installed.
python -c 'from hailo_sdk_client import ClientRunner; print("DFC import OK")'
git clone --branch v2.15 --depth 1 \
  https://github.com/hailo-ai/hailo_model_zoo.git "$BUILD_DIR/model-zoo"
python -m pip install --no-build-isolation -e "$BUILD_DIR/model-zoo"
export MODEL_ZOO="$BUILD_DIR/model-zoo"
hailomz --version
```

Use the vendor-supported dependency versions for that release. If installation
fails, resolve it using the actual SDK requirements; do not silently mix a newer
Model Zoo/compiler or download arbitrary replacement wheels. Keep `pip freeze`,
the Model Zoo commit, SDK versions, and all build logs with the output artifacts.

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
- **MobileFaceNet:** prepare 112x112 faces aligned using the worker's SCRFD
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

The original deployment used a **prebuilt** Model Zoo SCRFD 2.5G HEF; the author did
not build that detector. To build your own functionally compatible detector, use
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
Verify the downloaded hash against the source hash above before attributing a
build to it. The recovered `embedding/compile_arcface.py` bakes `(x/127.5)-1`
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

## 5. Bird species: recovered recipe and missing conversion artifacts

Native Frigate downloads Google's [965-class bird TFLite model](https://github.com/google-coral/test_data/blob/master/mobilenet_v2_1.0_224_inat_bird_quant.tflite)
and [ordered labels](https://github.com/google-coral/test_data/blob/master/inat_bird_labels.txt).
Native Frigate downloads these as `bird.tflite` and `birdmap.txt`. If you already
enabled native bird classification, copy those files from your model cache.
Otherwise obtain the files directly from that source repository and record their
full SHA256 and repository revision.

The recovered bird build used a converter to produce a float ONNX, then a custom
graph-rewrite script (`build_v2.py`) to:

1. Handle Q/DQ/fake-quant structure while correctly dequantizing constant weights
   and preserving axis/scale/zero-point semantics. **Q/DQ operations are not
   generally identity operations.** Removing them requires a verified reference
   comparison, not a blanket search-and-delete rule.
2. Insert the required flatten before the classifier Gemm, if the actual converted
   graph omits it. Do not insert reshapes merely from a node-name assumption.
3. Remove the final softmax to expose 965 pre-softmax logits for this specific
   build. The Frigate adapter then performs one stable softmax.
4. Accept raw uint8 NCHW pixels and bake the verified source input quantization
   `(pixels - 128) / 128` into the graph. Read the actual TFLite tensor scale and
   zero point rather than assuming this for a different model.
5. Sanitize node/tensor/initializer names without collisions, then run ONNX
   checker and numerical reference comparisons. DFC later exposes its input in
   NHWC; no extra hand-added input transpose should be assumed necessary.

The recovered `bird/build_v2.py` is now available, but starts from
`bird_float.onnx`, not TFLite. It reads/writes fixed names in the working directory
and accepts no CLI paths. The bundle does not supply the invocation that produced
that intermediate ONNX. Its claimed Q/DQ weight dequantization is not implemented
in this script: it bypasses paired Q/DQ and drops remaining quantization nodes.
Do not use it on an arbitrary converter graph without checking all constants and
validating numerical behavior.

The supplied converter freeze records tflite2onnx 0.4.1 and associated packages.
It lacks TensorFlow, which the historical reference harness imports. That harness
also omits a batch dimension, compares mismatched output semantics, and accepts
an empty image glob as MAXDIFF=0. It is preserved for provenance, not recommended
as a working gate. The ONNX-to-ONNX 40-image test establishes layout equivalence
only, not equivalence to TFLite.

For investigation in an isolated working directory, with an independently
obtained and verified intermediate graph:

```bash
mkdir -p "$BUILD_DIR/bird-conversion"
cd "$BUILD_DIR/bird-conversion"
cp /path/to/verified/bird_float.onnx ./bird_float.onnx
python "$FORK_DIR/tools/hailo/recovered/bird/build_v2.py"
# Produces bird_v2.onnx: NCHW uint8, normalization baked, 965 logits.
# Stop here unless an independent, nonempty reference comparison passes.
```

Do not also run `bake_preproc.py`: `build_v2.py` already inserts preprocessing.
The native Frigate source also identifies `inat_bird_labels.txt` at the linked
Coral repository. This supplies a candidate source and label map, not proof that
they match the deleted `birds_V1.tflite` used historically. Pin the downloaded
revision and compute both SHA256 values before compiling or constructing labels.

Once a prepared, checked `bird_v2.onnx` is available, this compilation command is
self-contained with the included helper and licensed SDK:

```bash
python "$FORK_DIR/tools/hailo/compile_model.py" \
  --onnx "$BUILD_DIR/bird_v2.onnx" --network bird_species \
  --hw-arch hailo8 --input-size 224 \
  --calibration "$BUILD_DIR/bird-calib.npy" \
  --output "$BUILD_DIR/artifacts/bird_species.hef"
```

Do not also pass a normalization ALLS script when preprocessing is already baked
into this bird graph. `compile()` returns the HEF bytes; the helper saves that
return value rather than assuming a `runner.hef` attribute. It saves parsed and
quantized HARs and a `.build.json` report so the build can be diagnosed later.

The previously reported HEF hash was
`3aea941764840ee98bd65c60235827c82f2a32fec8d8d00e9532b7ad8cbb862f`.
Different source/calibration/SDK settings need not reproduce it byte-for-byte.
Use your own output hash in the manifest and UI.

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
0.98 in DFC emulation. A later real-hardware fixture returned American Robin at
0.88 through the classifier adapter. These are reported results from that build,
not a universal accuracy guarantee or a verified new build. Threshold 0.9 rejects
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

Restart/recreate the sole worker to read the changed manifest, verify all loaded
models and real output, then select Hailo for face and/or bird in the UI and restart
Frigate. See [installation and rollback](hailo-shared.md) for exact configuration
and service ownership requirements. Keep known-good files available for rollback.

## Remaining evidence and limits

The source-only bundle closes the missing-script request, but not a clean rebuild.
See [the focused follow-up request](hermes-build-source-request.md). In particular:

- Recover the command producing `bird_float.onnx`, plus source TFLite and ordered
  label hashes. Do not invent a converter invocation from a package name.
- Re-capture deployed HEF hashes and metadata using installed `hailortcli parse-hef`.
  The local bird build targets Hailo-8; the report calls the deployed artifact
  `bird_species_v1.hef` for Hailo-8L. Neither filename nor rename proves retargeting.
- Record the actual SCRFD build command/Model Zoo commit and complete SDK package
  inventory. The recipe above is a proposed reproducible route, not a recovered log.
- Establish weight-specific redistribution terms. The bundle's statement that
  Frigate's code license covers its downloaded models is not sufficient.

No models were rebuilt, hardware accessed, or production services changed while
incorporating this source bundle.
