# Model licensing and HEF redistribution

The fork's source code remains under Frigate's MIT license. A source-code license
does not automatically license every pretrained model used by that code. Converting
weights into a HEF does not remove the original weight restrictions.

No HEF, ONNX, TFLite, calibration dataset, Hailo SDK binary, or Frigate+ model is
included in this source distribution. `.gitignore` excludes model binaries to
prevent accidental publication. Do not infer publication permission from a model
being publicly downloadable.

## Face detector and embedding models

The demonstrated face pipeline uses `scrfd_2.5g-v2.15.hef` and the face-embedding
artifact locally named `arcface-dfc331.hef`. The filename is not sufficient to
identify the underlying weights' license. Recovered build-host records link its
reported hash to baseline ArcFace, not MobileFaceNet; this has not been rebuilt
locally. See the build guide's provenance audit.

[InsightFace's licensing statement](https://github.com/deepinsight/insightface#license)
distinguishes MIT-licensed code from pretrained models/training data available for
non-commercial research, and provides model-licensing contacts. This is not an
unrestricted redistribution grant. Personal/homelab use should not automatically
be equated with permitted non-commercial research.

Hailo Model Zoo v2.15's network YAML files list MIT for these networks, and its
[repository license](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.15/LICENSE)
is MIT. That does not resolve the potentially different original-weight terms.
Before mirroring either face HEF, establish the exact weight provenance and obtain
clear redistribution terms from the relevant rights holder. Until then, keep the
face HEFs out of GitHub and release assets. Document upstream acquisition/build
steps for users subject to the original terms, rather than relicensing the weights.

References: [SCRFD configuration](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.15/hailo_model_zoo/cfg/networks/scrfd_2.5g.yaml),
[MobileFaceNet configuration](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.15/hailo_model_zoo/cfg/networks/arcface_mobilefacenet.yaml).

## Bird model

Native Frigate downloads Google's Coral test-data
`mobilenet_v2_1.0_224_inat_bird_quant.tflite`, with 965 ordered labels. The recovered
bird source was deleted, so its identity with that download has not been
hash-verified. The
[source repository](https://github.com/google-coral/test_data) is licensed under
[Apache-2.0](https://github.com/google-coral/test_data/blob/master/LICENSE), with
[additional asset notices](https://github.com/google-coral/test_data/blob/master/COPYRIGHT).

The recovered evidence contains no model-specific license notice and does not
establish redistribution permission for the actual HEF. Repository-level terms
and asset notices must be checked against the exact source artifact; the fork
has not cleared a bird HEF for publication. Before considering publication:

1. Record the exact source URL, commit/file hash, and any model-specific notices.
2. Include the Apache-2.0 license, relevant copyright/NOTICE material, and a clear
   description of the conversion/modifications. Do not label the weights MIT.
3. Record the conversion scripts, compiler version, target architecture, input
   normalization, output semantics, label order, and the full HEF SHA256.
4. Check the Hailo compiler agreement used for this build for any additional
   distribution requirements. That installed agreement has not been inspected here.
5. Publish only cleared model artifacts, not the SDK/compiler or calibration images.

The reported bird HEF SHA256 is
`3aea941764840ee98bd65c60235827c82f2a32fec8d8d00e9532b7ad8cbb862f`.
This identifies a reported artifact, not a legal clearance or a locally reverified
binary. After clearance, a versioned GitHub release asset with accompanying notices
is preferable to adding opaque binaries to the source history.

## Object models and Frigate+

Do not bundle private Frigate+ downloads, API keys, or model-cache contents in this
fork. Users acquire models through their own authorized Frigate+ account. Other
YOLO models also retain their own code/weight licenses; compiling a COCO model does
not make it MIT-licensed merely because Frigate is MIT-licensed.
