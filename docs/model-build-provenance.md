# Model-build evidence and reproducibility status

This is the final audit of the supplied source bundle and `EVIDENCE_BUNDLE.md`.
It distinguishes a usable new-build recipe from reproduction of an old binary.
The original recovered files remain unchanged in `tools/hailo/recovered`.

## Meaning of the evidence labels

- **Reported build-host rehash:** Hermes says it recomputed a hash on the build
  host. This fork did not receive or independently rehash that binary.
- **Captured:** a value copied from an existing manifest, log, or prior-session
  record. It is not a current runtime-host measurement.
- **Unavailable:** not supplied or not recoverable. It must not be filled in from
  a filename, output tensor name, model-zoo tag, or another model's metadata.

The original bundle's `[BUILT-HERE]` label means the reporting build host, not
this repository author's workstation or a clean rebuild of this fork.

## Artifact identities

| Artifact | SHA256 | Evidence |
| --- | --- | --- |
| YOLOv9-M object HEF | `0413b72251de908ebe1676e55e93aec2e690de8bf45a712451c4970a68bffff5` | Captured runtime manifest |
| SCRFD 2.5G HEF | `7625b68b15655193ce129f292272c0a3948a443e87a93874ab4517d2103ac01a` | Captured runtime manifest |
| ArcFace embedding HEF | `a2a0053262142312ea2b6288521682c235006c78924ec4952584b54184cf2310` | Captured runtime manifest; earlier reported build-host hash chain |
| Bird Hailo-8 build, 4,839,298 bytes | `3aea941764840ee98bd65c60235827c82f2a32fec8d8d00e9532b7ad8cbb862f` | Reported build-host rehash; not a current deployed-file rehash |

The captured manifest contains only object, SCRFD, and embedding. It predates the
bird addition. The current deployed bird filename, hash, and HEF metadata were
not recaptured. Do not claim the build-host hash independently verifies the live
worker's bird artifact.

## Hardware and toolchain

- The bird compiler script and log target **Hailo-8**. No Hailo-8L bird build is
  evidenced by these files. The earlier Hailo-8L description is withdrawn.
- Prior-session hardware records describe one full Hailo-8. A YOLO HEF's
  `parse-hef` output cannot establish the target architecture of a bird HEF.
  Confirm each actual artifact independently before deployment.
- The face-path Model Zoo checkout is v2.15 commit
  `4bab414eff116a731c10083dec3bbbde13c8b1a6`, with Model Zoo 2.15.0 and HailoRT
  4.21.0 recorded in the DFC 3.31 environment. The literal historical SCRFD
  compilation command and its log are unavailable. This is supporting context,
  not proof that a new compile will reproduce the captured SCRFD HEF hash.
- Python 3.10.22 / DFC 3.31 and a separate DFC 3.34 environment are reported.
  Hermes reports dependency inventories of 211, 207, and 12 distributions for
  the DFC 3.31, DFC 3.34, and converter environments. Those full inventory files
  were not attached to `EVIDENCE_BUNDLE.md` and are not part of this checkout.
  The older partial records and converter freeze remain in `tools/hailo/recovered/env`.

## Face embedding

Recovered build-host records associate baseline `arcface.onnx` SHA256
`ec639a0429b4819130d1405a2d3b38beaa4cc4a6c5bd9cf48b94fdf65461de83`
with the `a2a00532...` HEF above. The old MobileFaceNet label is superseded.
This hash chain identifies the reported input artifact; it does not establish
the original training checkpoint's ownership, weight license, or accuracy.

The separately recorded MobileFaceNet build has a different HEF hash,
`3c13c23b72fef261c998a31a3628bbe8b223ffbbfd4ed405b797f7c27d948adf`.
Its Model Zoo recipe is an alternative model, not a reproduction of baseline
ArcFace. `run_mfn.py` is an evaluation script, not its missing compiler command.
The Model Zoo contains an `arcface_mobilefacenet` configuration; absence of a
configuration for the particular user-supplied baseline is not absence of all
ArcFace-family models from Model Zoo.

## Bird conversion: historical recovery is closed

The reported chain is:

```text
bird.tflite
  -> unrecovered converter invocation
bird_float.onnx (Q/DQ graph, despite its filename)
  -> recovered build_v2.py
bird_v2.onnx
  -> recovered compile_bird.py, Hailo-8
bird_species.hef
```

The source is identified in a prior record as Coral's
`mobilenet_v2_1.0_224_inat_bird_quant`, with hash prefix `350fcd8c`, 965 classes,
and background at index 964. A full historical source hash and ordered label
hash are unavailable. A newly downloaded source must have its own recorded full
hash; matching a short prefix is not a complete historical provenance chain.

No recovered script invokes the converter or writes `bird_float.onnx`.
The installed converter package/version does not recover its invocation.
`build_v2.py` bypasses paired Q/DQ nodes and drops quantization nodes. It does
not implement general constant-weight dequantization using scale, zero point,
and axis. A quantizer's input may itself be float or integer, so the exact
damage cannot be inferred from the rewrite source alone. What is established
is the absence of a validated, scale-aware conversion and an independent
TFLite-equivalence test. Do not recommend blanket Q/DQ deletion as a build step.

`verify_v2.py` is not that test: it can process no images, omits a TFLite batch
dimension, and compares mismatched output semantics. `verify_v2b.py` compares
derived ONNX graphs only. SDK float-versus-quantized agreement and a hardware
fixture cannot validate the earlier TFLite conversion.

The reported 36/40 SDK top-1 agreement and American Robin fixture belong to the
historical transformed model. They are not proof of faithful Coral conversion,
new-build accuracy, or current production behavior.

## Distribution and follow-up

No model weights or HEFs are licensed for redistribution by this evidence packet.
Model Zoo code licenses, model YAML claims, and calibration dataset licenses are
not interchangeable with weight-specific rights. Missing notices remain missing;
see `MODEL_LICENSES.md`.

Historical recovery is complete. A complete fresh bird conversion requires new
engineering and validation, not another request to recover the same missing
command. Runtime hashes/metadata can be collected later with authorized host
access; they are not a reason to guess values or change production now.
