# Source bundle needed to complete the model-build guide

Please export the actual source that produced the working bird and embedding
artifacts. Recover it from disk rather than rewriting it from memory. Include a
small README with command order, required inputs, expected outputs, and dependency
versions so a new user can run it on a clean supported Linux machine.

## Bird conversion and validation

- The exact TFLite-to-float-ONNX converter command, package/repository version or
  commit, and any locally modified converter source.
- `build_v2.py` and every imported helper, including handling of Q/DQ and constant
  weights, Gemm flattening, softmax removal, input normalization, and name rewriting.
- `compile_bird.py`, including the actual ALLS/model-script settings and calibration
  layout. The public helper already saves the return value from `compile()`.
- `validate_bird.py` and the original TFLite/reference-versus-ONNX comparison code.
  State whether comparisons use logits or probabilities and document RGB/layout
  conversion explicitly.
- `fetch_calib.py` if needed to explain preparation, plus a local-image alternative.
  Do not include downloaded/private image datasets. Preserve image-attribution
  requirements in documentation rather than redistributing unknown assets.
- Full source TFLite/prepared-ONNX/HEF hashes, source download URLs and revisions,
  label-file hash/order, and relevant parse/optimization/compilation logs.

## Embedding provenance and build

- `compile_arcface.py`, every graph-preparation helper, and any MobileFaceNet build
  script that actually produced the deployed artifact.
- Resolve which source checkpoint produced HEF SHA256
  `a2a0053262142312ea2b6288521682c235006c78924ec4952584b54184cf2310`.
  The original proof calls it MobileFaceNet with output `arcface/fc1`; later notes
  call it Frigate's baseline ArcFace ending at `features_BatchNormalization`.
  Supply checkpoint URL/hash, build command/log, and `parse-hef` metadata. Do not
  infer model identity from the filename `arcface-dfc331.hef`.
- Record the actual normalization, RGB/layout conventions, calibration preparation,
  and numerical verification procedure. Identify the original weight-license terms.

## Environment and packaging

- A dependency lock or `pip freeze` for each environment used, Python/DFC/Model Zoo
  versions and commits, HailoRT version where needed, and required model scripts.
- A build/provenance manifest linking each output to its source hashes and commands.
- Scripts accepting command-line paths, without private host/container assumptions.
- Source and sanitized logs only: no HEFs, source model weights, personal photos,
  calibration datasets, API keys, credentials, or proprietary SDK wheels.

Preserve working artifacts and production settings. This request is source export
and provenance verification, not permission to rebuild or redeploy surveillance.
