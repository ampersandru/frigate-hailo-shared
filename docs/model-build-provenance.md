# Model contracts and build verification

The shared worker loads user-supplied HEFs with hash-pinned manifest entries.
Weights, SDK packages, calibration images, and model redistribution grants are
not included. See [build instructions](building-hailo-models.md) and
[model licensing](../MODEL_LICENSES.md).

## Supported runtime model contracts

| Manifest entry | Input | Output |
| --- | --- | --- |
| `object` | RGB uint8 NHWC, 320x320 or 640x640 | One Hailo NMS-by-class output, with matching labels/metadata |
| `scrfd` | RGB uint8 NHWC, 640x640 | Nine raw SCRFD 2.5G box/score/landmark feature maps at strides 8/16/32 |
| `embedding` | Aligned RGB uint8 NHWC, 112x112 | One 512-element face embedding, dequantized and L2-normalized by the adapter |
| Optional bird model | RGB uint8 NHWC, 224x224 | One ordered species vector, declared as logits or probabilities |

Host tensor formats and parsed SDK layouts must be checked independently of the
source ONNX layout. A tensor can be NCHW in ONNX while the SDK exposes NHWC.
Do not transpose calibration or apply normalization based on a filename.

The supplied bird adapter expects 965 ordered classes with background at index
964 for the Coral model. Other label sets need matching metadata and a correct
background setting. A label-count match alone does not prove correct ordering.

## Build metadata to retain

Keep the following with each artifact:

- Source checkpoint URL/revision, full SHA256, and weight-license notices.
- Preparation code revision, prepared model hash, input normalization, channel
  order, shape, output names, and output semantics.
- Compiler version, target architecture, Model Zoo revision, and full installed
  dependency inventory. The documented Model Zoo recipe pins v2.15 commit
  `4bab414eff116a731c10083dec3bbbde13c8b1a6`.
- Calibration layout/dtype/count/hash, model-script hash, and actual optimization
  passes. A compiler fallback to level 0 is not an accuracy pass.
- Full HEF SHA256, metadata from that HEF, and verification results. Metadata from
  another model does not establish this artifact's architecture or quantization.

`compile_model.py` emits a `.build.json` report and parsed/quantized HARs. The
report's initial `accuracy_verified` and `hardware_inference_verified` values are
false. Retain separate validation records rather than changing flags by assumption.

## Validation levels

1. **Preparation equivalence:** compare the original reference and prepared model
   on identical, nonempty inputs. Handle dequantization and any intentional
   softmax removal explicitly. Two derived ONNX models agreeing is insufficient
   to establish equivalence to an independent TFLite source.
2. **Quantization:** compare explicit SDK float and quantized emulation outputs.
   Record distribution changes and task-specific quality, not throughput alone.
3. **Hardware execution:** inspect the generated HEF, run real inputs, verify
   outputs and cleanup, and distinguish load success from inference success.
4. **Shared workload:** use one device owner and scheduled VDevice. Measure
   completion/error counts, latency, queue behavior, memory, chip temperature,
   and process restart/teardown behavior alongside existing models.

The demonstrated runtime uses a full Hailo-8 with HailoRT/driver/firmware 4.21.0.
Every model must match the actual card and runtime. Renaming a Hailo-8 HEF does
not make it a Hailo-8L model. Historical teardown crashes in HailoRT 4.21 are not
claimed fixed by this fork.

## Bird build limit

A validated TFLite-to-ONNX bird converter is not included. Blindly removing Q/DQ
nodes can discard quantization semantics and is not a supported build method.
Bring a separately validated compatible ONNX/HEF or use native bird classification.
The runtime's ability to execute a bird HEF does not establish how faithfully
that HEF was converted or how accurately it classifies real camera crops.
