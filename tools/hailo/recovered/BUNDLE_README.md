# frigate-hailo-shared — build-guide source bundle

Source-only bundle: scripts, dependency records, metadata and **sanitized** logs. No HEFs, no model
weights, no calibration images, no personal faces, no credentials, no proprietary SDK packages.

This bundle **documents** how the deployed models were produced. It does **not** rebuild anything.
Every command below is annotated **[VERIFIED]** (ran on the build host, artefact hash matches) or
**[NOT REPRODUCED HERE]** (the source input or a tool is not present on this host).

## Layout

```
bird/        bird-classifier conversion + compile + validation scripts
embedding/   ArcFace embedding graph-prep + compile scripts
env/         dependency records per environment
logs/        sanitized DFC parse/optimize/compile logs
metadata/    provenance.md (hashes, versions, licences, provenance resolution)
```

## Inputs you must supply (not in this bundle)

- `birds_V1.tflite` — Frigate bird classifier (MISSING from build host; see metadata §3).
- `arcface.onnx` — Frigate face-recognition model (on build host, sha256 `ec639a04…`).
- Bird calibration images and `face_calib/` face images (excluded — personal/ copyrighted).
- The 965-class bird label map (MISSING — see metadata §3).
- Hailo DFC 3.31 + HailoRT (`hailortcli`) for compile/parse steps.

---

## 1. Bird classifier (TFLite → ONNX → HEF)

### 1a. Converter environment  [VERIFIED]
```
python -m venv bird/venv-tfconv
bird/venv-tfconv/bin/pip install tflite2onnx==0.4.1 tflite==2.18.0 onnx==1.23.2 onnxruntime==1.32.0
```
No patched converter code — `tflite2onnx` 0.4.1 upstream. Graph surgery is in `build_v2.py`.

### 1b. TFLite → ONNX  [VERIFIED]
```
bird/venv-tfconv/bin/python bird/build_v2.py <birds_V1.tflite> <bird_v2.onnx>
```
`build_v2.py` does, in order: import via tflite2onnx → strip Q/DQ nodes (keep weights, dequantise
to float) → insert Flatten before the final MatMul → remove the trailing Softmax (output logits).
`build_clean.py` / `build_nopre.py` are earlier variants kept for diffing.
`bake_preproc.py` bakes the input normalisation into the graph so DFC consumes raw uint8.

**Tensor contract (documented for the guide):**
- Input: uint8, NHWC at the TFLite stage; **NCHW uint8 [1,3,224,224]** at the ONNX/DFC stage.
- Scale/zero-point: **scale = 1.0, zero_point = 0** (raw uint8 in); normalisation is baked into the
  graph, not left as a Q/DQ scalar.
- RGB convention: **RGB** (calib images are converted BGR→RGB; the model was authored on RGB).
- Layout at each stage: TFLite NHWC uint8 → ONNX NCHW float (Q/DQ removed) → DFC HN.
- Weights: dequantised to float when Q/DQ are stripped; re-quantised by DFC during optimisation.
- Softmax removed → the network emits **logits**, matching Frigate's bird post-processing.

### 1c. Numerical equivalence  [VERIFIED]
```
bird/venv-tfconv/bin/python bird/verify_v2.py <birds_V1.tflite> <bird_v2.onnx> <calib dir>
```
`verify_v2.py` is the reference-vs-converted harness: it runs the original `tflite.Interpreter`
(NHWC uint8) and `onnxruntime` on `bird_v2.onnx` (NCHW uint8) on the **same** images and reports the
max absolute logit difference. Equivalence was verified by that max-diff staying within uint8
rounding tolerance across the calibration set. `validate_bird.py` additionally checks top-k class
agreement against the label map. `verify_v2b.py` is the companion variant.

### 1d. Compile to HEF  [VERIFIED on build host]
```
venv310-331/bin/python bird/compile_bird.py parse      # translate
venv310-331/bin/python bird/compile_bird.py optimize    # + calibration
venv310-331/bin/python bird/compile_bird.py compile     # -> bird/bird_species.hef
```
ALLS / model-script settings: `ClientRunner(hw_arch="hailo8")`, `optimize(calib_array())` (the
calibration array is built in-script from the calib dir, actual samples used = 64, see logs),
default `compiler_optimization_level` (NOT set to max). `fetch_calib.py` builds `calib_birds.npy`
(Wikimedia bird images → 224×224 RGB uint8). **To substitute local images:** replace the Wikimedia
search/fetch block with `PIL`/`cv2` loads of your own files resized to 224×224 RGB, then
`np.save("calib_birds.npy", arr)` — the rest is unchanged.

> The deployed file is `bird_species_v1.hef` on the production host (hailo8l target). The on-disk
> `compile_bird.py` targets **hailo8** and writes `bird_species.hef`. The exact retarget/rename to
> the deployed `bird_species_v1.hef` is **[NOT REPRODUCED HERE]** — confirm on the production host.

---

## 2. Face embedding (ArcFace → HEF)

### 2a. Graph-prep + compile  [VERIFIED on build host]
```
venv310-331/bin/python embedding/compile_arcface.py parse
venv310-331/bin/python embedding/compile_arcface.py optimize
venv310-331/bin/python embedding/compile_arcface.py compile   # -> arcface.hef
```
`compile_arcface.py` is both the graph-prep helper and the build script: bakes Frigate's
`(x/127.5)-1` normalisation into the graph (Div 127.5 → Sub 1.0) so DFC consumes uint8[0,255],
sanitises node names (dots/slashes → underscores), `ClientRunner(hw_arch="hailo8")`,
`translate_onnx_model(net_name="arcface")`, `optimize(calib_array())` from `face_calib/`
(112×112 RGB uint8, actual samples used = 64), compile → `arcface.hef`.

**Result:** `arcface.hef` sha256 = **`a2a00532…`** (the target hash). See metadata §5 for the
full provenance resolution — the deployed embedding is Frigate's baseline ArcFace (r100), **not**
MobileFaceNet. `run_mfn.py` is the script that builds the real MobileFaceNet
(`mbf.onnx` → `arcface_mfn_zoo.hef`, `3c13c23b…`), kept to prove the two are distinct.

---

## 3. SCRFD (face detector)

Built via Hailo Model Zoo (`hailomz compile scrfd_2.5g`, DFC 3.31 / Model Zoo v2.15). Source zip:
`https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/FaceDetection/scrfd/scrfd_2.5g/pretrained/2022-09-07/scrfd_2.5g.zip`.
The exact `hailomz` command and Model Zoo commit are **[NOT REPRODUCED HERE]** — the build command
was not captured on this host → supply from the production build log.

---

## 4. Verification checklist for the final guide

1. `verify_v2.py` max logit diff (bird TFLite vs ONNX) — reproduce.
2. Recompute sha256 of `arcface.hef` → must equal `a2a00532…`.
3. Install HailoRT and run `hailo parse-hef` on the three deployed HEFs → capture input/output node
   names, scale/zero-point, context count (currently MISSING).
4. Recover `birds_V1.tflite` + the 965-class label map, record their sha256.
5. Pin the Model Zoo commit used for SCRFD.

## Explicitly NOT reproduced in a clean environment
- Bird → deployed `bird_species_v1.hef` (hailo8l) retarget/rename.
- SCRFD `hailomz` command + Model Zoo commit.
- Any `parse-hef` output (needs HailoRT, absent on build host).
- Full DFC `pip freeze` (venvs have no pip).
