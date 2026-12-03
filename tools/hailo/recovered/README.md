# Recovered build sources (historical, not a turnkey recipe)

These files preserve the supplied source-only bundle byte-for-byte. `source-sha256.json`
records the imported files. They are evidence for the build guide, not validated
entry points. Nothing here is invoked by the runtime, CI, or image build.
Do not run all variants in sequence. See [the audited guide](../../../docs/building-hailo-models.md).

## Audit corrections to BUNDLE_README.md

- `bird/build_v2.py` does not import TFLite or accept path arguments. It loads
  `bird_float.onnx` from the working directory and writes `bird_v2.onnx` there.
  The command that generated `bird_float.onnx` is absent from the scripts.
- Q/DQ pairs are bypassed, not numerically preserved. Unpaired dequantizers are
  also dropped without implementing weight dequantization. Checker success does
  not establish equivalence. The script assumes a 1280-feature Gemm and 965 logits.
- `bird/compile_bird.py` has no parse/optimize/compile stage interface. Every
  invocation runs the whole pipeline, targets Hailo-8, and relies on `runner.hef`.
  Prefer the maintained `../compile_model.py`, which saves `compile()` bytes.
- `embedding/compile_arcface.py` uses SRC/CLEAN/CALIB_DIR/OUT environment variables,
  not path arguments. Its stage argument repeats preparation/translation each run;
  it does not save intermediate HARs. Its final save also relies on `runner.hef`.
- `bird/verify_v2.py` requires TensorFlow (absent from the converter freeze), omits
  the TFLite batch dimension, compares raw reference output against logits, and
  prints MAXDIFF=0 if no calib/*.jpg files exist. It is not a valid equivalence gate.
- `bird/verify_v2b.py` compares two derived ONNX models on up to 40 samples. Agreement
  cannot independently validate the original TFLite conversion.
- `bird/validate_bird.py` compares SDK float/quantized outputs; it does not read
  a label map, run TFLite, measure labeled accuracy, or execute hardware.
- `embedding/run_mfn.py` is an ONNX Runtime crop-evaluation script, not a
  MobileFaceNet compiler. The separate MobileFaceNet build command is not supplied.
- The dependency freeze is a historical record, not a clean installation lock.
  Full SDK dependencies, converter invocation, and source/label hashes remain missing.
- The bundle's license descriptions are unverified claims. Frigate's MIT code
  license does not automatically license downloaded weights. See MODEL_LICENSES.md.

The reported local embedding hash links the historical build to baseline ArcFace,
not MobileFaceNet. Binary hashes and runtime metadata were not recaptured locally.
Do not infer a universal compiler calibration cap from a run that used 64 samples.

Final evidence recovery is closed. See [the reconciled evidence audit](../../../docs/model-build-provenance.md).
The Hailo-8L bird description in BUNDLE_README.md/metadata is withdrawn; the
compiler script and build-host rehash support Hailo-8. The literal historical
SCRFD invocation and bird converter remain unavailable. Do not rerun those
searches or treat the preserved bundle README as maintained instructions.
