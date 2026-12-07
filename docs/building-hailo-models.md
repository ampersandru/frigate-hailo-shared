# Build Hailo face and bird models

**Want to test face recognition without compiling an encoder?** Select
**Hailo > ArcFace R50 (Hailo Model Zoo)** in the face settings and restart.
The default R50 path downloads a hash-pinned precompiled Hailo-8 HEF directly
from Hailo and caches it. See [R50 setup and limits](hailo-mps.md#optional-model-zoo-arcface-r50).
The default **Hailo bird classifier** also downloads its HEF and matching labels
from [this repository's model release](https://github.com/ampersandru/frigate-hailo-shared/releases/tag/bird-species-hailo8-v1)
on restart. Both prebuilt presets target Hailo-8 and need no compiler or developer
account. The default SCRFD detector also downloads directly from Hailo on restart. The build procedures below remain
available for the existing ResNet-100 encoder and the bird candidate.

## Start here: scripted build option

The helpers in this checkout download hash-pinned public weights, prepare ONNX
graphs, create calibration arrays and invoke the compiler. They do not modify
Frigate, its configuration, or the accelerator. No accelerator is needed to compile.
Use a **Linux x86-64 machine with Python 3.10**, a working `venv`/pip installation,
and sufficient RAM and free disk for the Hailo compiler. Windows users should use
a suitable Linux build machine or Linux VM; the compiler wheel is not for Windows
or ARM. Follow Hailo's DFC 3.31 installation requirements for the build host.

**Status:** ArcFace preparation follows the recovered build procedure. The new
bird conversion preserves the source's quantization operations and passed the
operator's ten-image ONNX comparison. **Its DFC parse, compilation and hardware
execution have not been reproduced.** A successful source conversion is not a
ready-to-deploy bird HEF. The previously tested bird HEF came from a different
conversion and will not be reproduced byte-for-byte by this route.

### One manual download from Hailo

1. Sign up for an account at the [Hailo Developer Zone](https://hailo.ai/developer-zone/)
   and log in to [Software Downloads](https://hailo.ai/developer-zone/software-downloads/).
   Accept the applicable download terms.
2. Select **Accelerators**, **Hailo-8/8L**, **AI Software Suite**, then
   **Dataflow Compiler**. Select **x86**, **Linux**, and **Python 3.10**.
3. Set **Filter by** to **Archive**. This is necessary to display older versions;
   the latest-version list will not show the compiler used by this guide.
4. Download **Hailo Dataflow Compiler, Python package (whl), version 3.31.0**:
   `hailo_dataflow_compiler-3.31.0-py3-none-linux_x86_64.whl`.
   Choose **3.31.0**, not 3.29.0 or the latest release. This guide targets the
   tested **HailoRT 4.21.0** runtime and DFC 3.31 build procedure.
5. Put the downloaded wheel in **`.hailo-build/vendor/` inside this repository**.
   Do not unzip it, rename it, commit it, or upload it to GitHub.

From a Linux terminal:

```sh
git clone --branch hailo-mps-parallel https://github.com/ampersandru/frigate-hailo-shared.git
cd frigate-hailo-shared
mkdir -p .hailo-build/vendor
cp ~/Downloads/hailo_dataflow_compiler-3.31.0-py3-none-linux_x86_64.whl .hailo-build/vendor/
bash tools/hailo/build.sh setup
```

The setup creates separate **converter** and **SDK** virtual environments under
`.hailo-build/`; this prevents modern converter NumPy dependencies from replacing
DFC's older dependencies. It installs the historical JAX wheel from Google's
archive before installing DFC. It downloads public dependencies, but cannot sign
in to Hailo or download the proprietary compiler for you. No manual HailoRT,
driver, firmware or full AI Software Suite download is required by these direct
`ClientRunner` helpers. The separate Model Zoo route below has additional setup.
The Linux SDK installation itself has not been rerun in this Windows workspace;
retain installation errors rather than silently substituting a newer compiler.

Prepare either model, or both:

```sh
bash tools/hailo/build.sh prepare --model face
bash tools/hailo/build.sh prepare --model bird
```

Outputs are in **`.hailo-build/output/`**: original sources, prepared ONNX,
source/preparation SHA256 records, and `birdmap.txt`. Downloads are checked against
known source hashes. A changed upstream download fails instead of being used.
All downloaded weights, SDKs and build outputs remain gitignored.

### Calibration and compilation

Supply your own representative images and keep a separate held-out validation
set. Do not calibrate on the validation set. For faces, provide **already aligned
112x112 RGB face crops** using the runtime's five-point ArcFace alignment. For
birds, provide representative bird crops (including realistic background cases).
The helper reads images as BGR, converts to RGB and writes raw uint8 NHWC arrays;
it does not apply normalization a second time.

```sh
bash tools/hailo/build.sh calibration --images /path/to/aligned-face-calibration \
  --size 112 --require-size --output .hailo-build/output/face-calib.npy
bash tools/hailo/build.sh calibration --images /path/to/bird-calibration \
  --size 224 --output .hailo-build/output/bird-calib.npy

bash tools/hailo/build.sh compile --onnx .hailo-build/output/face.prepared.onnx \
  --network arcface --input-size 112 --hw-arch hailo8 \
  --calibration .hailo-build/output/face-calib.npy \
  --output .hailo-build/output/arcface.hef

# Experimental: stops on any unsupported QDQ/parser/compiler operation.
bash tools/hailo/build.sh compile --onnx .hailo-build/output/bird.prepared.onnx \
  --network bird_species --input-size 224 --hw-arch hailo8 \
  --calibration .hailo-build/output/bird-calib.npy \
  --output .hailo-build/output/bird_species.hef
```

`hailo8` is the full Hailo-8 tested here. Use `hailo8l` only when targeting an
actual Hailo-8L, then validate that distinct artifact. Renaming a HEF does not
retarget it. Compilation writes parsed and quantized HARs plus a build JSON
record containing hashes, architecture, calibration shape and compiler version.
Neither successful compilation nor the JSON record claims accuracy or hardware
validation. DFC may reduce optimization effort on a CPU-only build machine;
inspect its logs for the actual calibration count and passes executed.

## SCRFD face detector

Face recognition also needs a **SCRFD 2.5G detector**, separate from the encoder.
The convenience `prepare` command covers the encoder and bird model, not this
Model Zoo build. Use **Model Zoo v2.15**, commit
`4bab414eff116a731c10083dec3bbbde13c8b1a6`, with DFC 3.31.0:

```sh
git clone https://github.com/hailo-ai/hailo_model_zoo.git .hailo-build/model-zoo
git -C .hailo-build/model-zoo checkout 4bab414eff116a731c10083dec3bbbde13c8b1a6
```

Follow that revision's installation instructions in a separate Python 3.10
environment with DFC 3.31. Some Model Zoo imports require matching **HailoRT
4.21.0 Python bindings and library**, even on a compiler-only host; those are
additional developer-portal downloads for this route, not requirements of the
direct encoder/bird helpers. Use the pinned `scrfd_2.5g` YAML and ALLS recipe,
including its normalization and output activations, rather than guessing layer
names. The source archive is:

[SCRFD 2.5G ONNX from Hailo Model Zoo](https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/FaceDetection/scrfd/scrfd_2.5g/pretrained/2022-09-07/scrfd_2.5g.zip).

The recovered evidence did not retain the literal original SCRFD compile command.
Do not describe a guessed command as a reproduced recipe. Use the pinned Model
Zoo CLI help for parse/compile and record the command, calibration and outputs.
The runtime expects nine raw feature maps: stride 8/16/32 with 8 box channels,
2 score channels and 20 landmark channels. On-chip object NMS is not the SCRFD
output contract. A known-compatible licensed HEF can also be supplied directly.

## Model identity and recovered bird conversion

The deployed `arcface-dfc331.hef` hash beginning `a2a00532` is **Frigate's
baseline PReLU-ResNet ArcFace encoder**, not MobileFaceNet. Its ONNX source SHA256
is `ec639a0429b4819130d1405a2d3b38beaa4cc4a6c5bd9cf48b94fdf65461de83`.
Do not mix galleries from different encoders; rebuild embeddings when changing
the model. Model filenames or sanitized output names do not establish identity.

The December bird audit recovered the missing converter call:

```python
import tflite2onnx
tflite2onnx.convert("bird.tflite", "bird_float.onnx")
```

The source is Coral's `mobilenet_v2_1.0_224_inat_bird_quant.tflite`, SHA256
`350fcd8cf1df1560060d464595dfed8b174b05792788052896004848d9ad04f9`.
Its 965-entry label map has SHA256
`a16108dfe3f8daff015b87a97ab6a17e717b9b1bccd719f6d8f747746d7b9277`;
index **964 is background**. The helper pins both downloads.

The old rewrite kept dequantized weight values but removed activation
requantization operations. Describing it as simply discarding every weight
scale/zero point was incorrect. The new converter retains upstream **QDQ**,
fixes the pre-classifier reshape, accepts raw RGB uint8 NHWC 224x224 input, and
returns **pre-softmax logits** with 965 classes. Configure downstream softmax
exactly once. The supplied audit reports 10/10 top-1 agreement and maximum
probability difference about 0.00195 after softmax, within one output
quantization step. These are fixture equivalence checks, not species accuracy
or a newly validated HEF. Do not remove QDQ to make DFC parse without measuring
the resulting semantic change.

## Validation and using the results

Before deployment, compare original ONNX/TFLite, prepared ONNX, DFC native and
quantized emulation, and real hardware on **identical held-out inputs**. Check
color, geometry, layout, normalization, quantization and class order explicitly.
For birds, compare softmax probabilities against the TFLite probabilities with
proper dequantization `(q - zero_point) * scale`. Reject empty fixture runs.
For faces, assess identity matching with a separate enrollment/evaluation split.
Compilation alone cannot establish either result.

On the accelerator host, use `hailortcli parse-hef` to confirm target and I/O,
then a bounded inference and clean-shutdown test. Do not open the device directly
while a production daemon owns it. Keep production unchanged until validation
passes and a rollback is prepared.

Use [native MPS model configuration](hailo-mps.md#bring-compatible-models) for
HEF paths and bird label/output settings. There is no shared-worker manifest
required by this branch. MPS controls sharing, not model accuracy or contracts.

## Licenses and redistribution

Downloading and compiling weights does not replace their license. Review the
source terms before use or redistribution. Coral's source repository supplies
an Apache-2.0 license; retain it and conversion notices if redistributing derived
bird artifacts. Verify the exact face-checkpoint rights separately, including
upstream InsightFace terms where applicable. Repository code licensing alone is
not proof of weight redistribution permission. These helpers download original
sources for local builds; this repository does not bundle HEFs or model weights.
