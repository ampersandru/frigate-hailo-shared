# Provenance & Environment

All hashes below were computed on the build host (`/opt/data/work/hailo-yolov9m`) unless a line
explicitly says "production host". Items marked **MISSING** could not be recovered from disk and
must be supplied before the build guide is reproducible end-to-end.

## 1. Toolchain versions (verified)

| Environment | Location | Python | Hailo SDK |
|---|---|---|---|
| DFC 3.31 (used for the deployed embedding + bird) | `venv310-331/` | 3.10.22 | `hailo_sdk_client` 3.31.0 |
| DFC 3.34 | `venv310/` | 3.10.22 | `hailo_sdk_client` 3.34.0 |
| TFLite→ONNX converter | `bird/venv-tfconv/` | (see `env/tflite-converter.pip-freeze.txt`) | — |

- The two DFC venvs have **no `pip`** (installed via Hailo's own SDK wheel installer), so a full
  `pip freeze` is not obtainable for them. `env/*.deps.txt` records the verifiable
  Python + `hailo_sdk_client` versions only. The proprietary Hailo SDK wheels are intentionally
  excluded from this bundle.
- HailoRT (`hailortcli`) is **not installed** on this build host, so `hailo parse-hef` cannot be
  run here. See §5.
- Model Zoo: `hailomz` is present in both DFC venvs; the exact Model Zoo git commit was **not
  pinned** at build time → MISSING.

## 2. Converter environment (verified, reproduced)

`bird/venv-tfconv` pip freeze (full file in `env/tflite-converter.pip-freeze.txt`):

```
tflite2onnx==0.4.1
tflite==2.18.0
onnx==1.23.2
onnxruntime==1.32.0
numpy==2.5.5
```

`tflite2onnx` 0.4.1 is the upstream package (https://github.com/pbugadera/tflite2onnx). No local
fork/patch of the converter was used; the graph surgery (Q/DQ strip, Flatten insert, Softmax
removal) is done in `build_v2.py` after import, not in the converter itself.

## 3. Source models

| Model | sha256 | Source | Status |
|---|---|---|---|
| `arcface.onnx` (deployed embedding source) | `ec639a0429b4819130d1405a2d3b38beaa4cc4a6c5bd9cf48b94fdf65461de83` | Frigate-bundled face-recognition model (PReLU-ResNet r100, graph output `1333`) | hash verified on disk; **download URL MISSING** |
| `mbf.onnx` (real MobileFaceNet, NOT deployed) | `1ef27ee20b9264f00f65d59b2be340001a012ffd686fe6b835ec0d702820f5c9` | Hailo Model Zoo `arcface` | hash verified on disk |
| `scrfd_2.5g` | — | Hailo Model Zoo: `https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/FaceDetection/scrfd/scrfd_2.5g/pretrained/2022-09-07/scrfd_2.5g.zip` | URL confirmed |
| `birds_V1.tflite` (bird source) | **MISSING** — source weights were deleted from disk after conversion | Frigate-bundled bird classifier (MobileNetV2, 965-class) | hash + URL MISSING |

### Label file
The 965-class bird label map used by `validate_bird.py` / the deployed classifier was **not located
on disk** → MISSING. Its sha256 could not be computed.

### Weight licences (references, to confirm)
- Frigate models (birds_V1.tflite, arcface.onnx): distributed under Frigate's licence — confirm
  against the Frigate repo before redistribution.
- Hailo Model Zoo `scrfd` / `arcface`(MobileFaceNet): Hailo Model Zoo licence (research/eval;
  see https://github.com/hailo-ai/hailo_model_zoo LICENSE).
- InsightFace-derived ArcFace weights: typically non-commercial research licence — **verify** before
  any redistribution.

## 4. Built artefacts (verified, reproducible on this host)

```
a2a0053262142312ea2b6288521682c235006c78924ec4952584b54184cf2310  arcface.hef        <- the target hash
3aea941764840ee98bd65c60235827c82f2a32fec8d8d00e9532b7ad8cbb862f  bird/bird_species.hef
3c13c23b72fef261c998a31a3628bbe8b223ffbbfd4ed405b797f7c27d948adf  arcface_mfn_zoo.hef
```

## 5. Embedding provenance — RESOLVED (hash-to-hash, not by filename)

The hash the build guide must pin, **`a2a00532…`**, is the sha256 of `arcface.hef`, which
`compile_arcface.py` produced **on this host** from `arcface.onnx` (`ec639a04…`) with DFC 3.31.
Chain of evidence:

1. `arcface.onnx` (`ec639a04…`) is a PReLU-ResNet (r100) graph whose final node is `1333` — not a
   MobileFaceNet graph.
2. `compile_arcface.py` bakes `(x/127.5)-1` into the graph, sanitises node names, translates with
   `ClientRunner(hw_arch="hailo8")`, optimises against `face_calib/` and compiles → `arcface.hef`.
3. `arcface.hef` hashes to `a2a00532…` — exact match to the target.

The real MobileFaceNet (`mbf.onnx`, `1ef27ee2…`) compiles to a **different** file,
`arcface_mfn_zoo.hef` (`3c13c23b…`). The `arcface/fc1` vs `features_BatchNormalization` output-name
discrepancy in older notes is DFC node-name sanitisation, **not** a discriminator between the two
models — the checkpoint hash and build log above are the discriminator.

**Conclusion:** the deployed embedding (`arcface-dfc331.hef` on the production host) is Frigate's
baseline ArcFace (r100), built by `compile_arcface.py` with DFC 3.31. It is **not** MobileFaceNet.
The later "features_BatchNormalization" note describes the same r100 graph after DFC renaming; the
"MobileFaceNet" label in the original proof is incorrect.

## 6. parse-hef metadata

- **Deployed files** (`bird_species_v1.hef`, `arcface-dfc331.hef`, `scrfd_2.5g-v2.15.hef`): parsed
  with `hailortcli` on the **production host** in a prior session (values in session history). Not
  reproducible on this build host because `hailortcli` is absent here → re-capture needed for the
  final guide.
- **Locally-built equivalents**: parse-hef could not be run here (same `hailortcli` absence).
  → MISSING; the reproduction environment needs HailoRT installed to regenerate this.

## 7. Calibration & optimisation (from the actual compile logs)

Both `logs/compile_bird.log` and `logs/arcface_compile.log` show:
- **Actual calibration sample count = 64 entries** (the scripts cap candidates at 200; DFC used 64).
- "Found model with 3 input channels, using real RGB images for calibration."
- Optimisation **level reduced to 0** (< 1024 samples, no GPU): "not recommended for production."
- Passes actually run: Mixed Precision → Statistics Collector → Fix zp_comp Encoding →
  MatmulDecomposeFix. **Quantization-Aware Fine-Tuning skipped.**
- Compile: single-context attempt failed, then multi-context (`arcface_context_0..6`).
