# Experimental Hailo LPR over MPS

Select **Hailo** from LPR's **Small / Large / Hailo** model selector. Advanced fields appear for local model paths. Small and Large keep native Frigate OCR. The backend and model paths require a restart; they are not hot-swapped. No weights or dictionaries are bundled or downloaded for Hailo OCR.

This integrates Hailo calls into Frigate's existing LPR orchestration: plate crops, DB text boxes, nearby-box grouping, recognition thresholds, replacement rules, known-plate matching and event labels. It does not deploy the standalone development harness's center-band selection rules. Separate-model hardware tests do not prove this integration or mixed-model MPS performance. The Docker build and end-to-end hardware integration need validation on the target host.

**Deployment status:** a December 3, 2026 test deployment loaded both OCR HEFs and completed text/fixture recognition calls, but subsequently lost service communication with `HAILO_RPC_FAILED(77)` and its object-detector thread exited. The user rolled back. Concurrent fixture clients were involved, but the supplied client logs do not establish the service failure's root cause or clear normal live LPR as stable. Keep the working deployment until an isolated reproduction establishes the failing process and fixes are validated. The later circular-import fix addresses image initialization only; it is not a native-crash fix.

## Configuration

```yaml
lpr:
  enabled: true
  model_size: hailo
  hailo:
    detection_model: /config/model_cache/hailo/lpr_text.hef
    recognition_model: /config/model_cache/hailo/paddle_ocr_v6_small_recognition.hef
    character_dict: /config/model_cache/hailo/ppocrv6_char_dict.npz
    recognition_output: logits
    plate_model: null
```

The three model/dictionary paths must exist inside the container. Defaults are suggested filenames, not evidence that those files are installed. Existing object, face and bird settings do not need to change. An enabled Hailo LPR preset automatically enables `multi_process_service` on Hailo object detectors. Use the matching service-enabled runtime and existing working MPS namespace/socket setup; do not start a second device-owning daemon.

`plate_model: null` explicitly retains native plate localization for cameras that need it. Frigate+ plate attributes/tracked plates can provide the crop without this stage. Optionally supply `/config/model_cache/hailo/lpr_plate.hef` to use the supported raw-head Hailo plate localizer. This optional adapter has software contract tests; validate its actual HEF outputs and preprocessing before relying on it. It does not accept a YOLO NMS HEF or arbitrary plate detector. A configured Hailo failure does not silently fall back to CPU.

## Required contracts

| Stage | Model contract |
| --- | --- |
| DB text detection | uint8 BGR 640x640x3; normalization baked in; one 640x640x1 probability output |
| PP-OCRv6-small recognition | uint8 BGR 48x320x3; normalization baked in; one logical 1x40xC or 40xC output; C = dictionary length + 2 or + 3 |
| Optional plate localization | uint8 BGR 256x256x3; /255 normalization baked in; six raw HWC outputs at spatial sizes 32/16/8 with 64 DFL and 1 class-logit channels |

Text input is resized without changing aspect ratio, pasted at the top-left, and padded with raw zero pixels. The padded output region is removed before Frigate's DB postprocessing maps coordinates back into the original crop. Recognition uses the Model Zoo resize: height 48, width `min(int(48*w/h)+1,320)`, with raw 128 right padding. Neither input is normalized on the host a second time. Existing per-camera enhancement is applied only when explicitly enabled; start with enhancement zero when reproducing model fixtures.

The dictionary is a Model Zoo NPZ with a one-dimensional string/byte array named `dictionary`, or UTF-8 text with one label per line. Blank entries are rejected. Pickled object arrays are not loaded; export those dictionaries as plain UTF-8 text in the trusted build environment instead. The recognizer ignores tokens 0 and 1, compares against the raw preceding token to preserve blank-separated repeats, maps token `i` to dictionary entry `i-2`, and ignores the optional out-of-range final class.

`recognition_output` describes the actual HEF, not the ONNX reference. The tested PP-OCRv6 HEF was reported to emit logits while its ONNX emitted probabilities. Logits receive stable per-timestep softmax before per-character confidence is returned to Frigate. Declared probabilities are checked and normalized without another softmax. These are bounded character scores, not calibrated exact-string probabilities. Existing recognition thresholds still apply. No punctuation removal, character substitutions, or plate-format restrictions are added automatically; use explicit native replacement/format settings if desired.

The optional orientation HEF from earlier experiments is not loaded: this integration retains upstream's active OCR flow rather than adding an unused orientation model. Upright text, camera geometry, lighting and box grouping still affect results.

## Build and test on the Docker host

Use an isolated checkout of `hailo-mps`. Preserve the current image digest, compose definition, configuration and daemon topology first. Build while the current stack keeps running:

```sh
git fetch origin hailo-mps
git switch hailo-mps
git pull --ff-only origin hailo-mps
REV=$(git rev-parse HEAD)
docker build -f docker/hailo-mps/Dockerfile \
  --build-arg SOURCE_REVISION="$REV" \
  --build-arg BUILD_NOTES="Experimental LPR MPS test" \
  -t "frigate-hailo-mps:lpr-${REV}" .
```

Use the actual fork remote name in your checkout. The build preserves the base Python/Hailo ABI, selects apt repositories matching the base libc, runs Linux software checks, and generates config translations. It does not test the Hailo device. No published image tag is promised by a source commit; build this source before selecting it in the stack.

In the managed Docker stack, change the Frigate service image to the resulting local tag and point it at a copied config containing the LPR settings. Preserve current ports, media, database and MPS service access. Do not run two Frigate instances against the same database. Do not copy the lab Compose over a working production stack. If using an external HailoRT daemon, retain `HAILO_MPS_EXTERNAL=1` plus the verified PID/IPC/socket access and leave the daemon image/service unchanged.

Before cutover, validate the full config with the new image without exposing the Hailo device, and verify all artifact hashes and files. Back up the database consistently with Frigate stopped. Recreate the Frigate service, verify image provenance, then check camera capture, recording and object/face/bird behavior before testing LPR. Roll back image/config promptly if startup or detection fails. No driver/firmware changes are required by this feature.

### Acceptance checks

1. UI shows all three LPR presets; Hailo reveals editable model/dictionary/output fields; returning to Small/Large clears the Hailo block.
2. Full config validates. Expected model contracts load through MPS without direct device ownership conflicts.
3. Hardware Info model telemetry shows `lpr_text` and `lpr_recognition` completions increasing on a real LPR attempt. `lpr_plate` appears only when configured and invoked. No hidden CPU OCR fallback occurs.
4. Use preserved real fixtures with known strings, then actual camera traffic. Trace plate localization, text detection, rectification, CTC result and event metadata separately. A model load alone is insufficient.
5. Measure mixed workload latency, object detections/skipped frames, temperature, errors and clean shutdown. Inspect new kernel faults. Earlier single-model LPR results are not a multi-model capacity guarantee.

### When text detection runs but recognition stays at zero

Enable the existing `lpr.debug_save_plates: true` during a controlled test. Hailo now saves pre-DB evidence even if no boxes survive, under `/media/frigate/clips/lpr/<camera>/<event>/`. A `<attempt>_hailo_text` prefix identifies:

- `_input.png`: exact BGR plate crop received by text detection, before model resizing.
- `_input.npy`: exact raw uint8 640x640x3 letterboxed tensor; normalization remains compiled into the HEF.
- `_probability.npy` and `_probability.png`: raw unpadded probability map and an 8-bit visualization.
- `_summary.json`: input/resized/output shapes, thresholds, probability statistics, contour count, size/score rejection counts, post-unclip accepted boxes and final polygon-filter results.

Inputs are written before inference. A summary left at `before_inference` with no map means the attempt did not reach the postprocessing-complete capture; use the accompanying logs to determine why. File-writing errors are logged and do not interrupt inference. Additional pre-DB captures are limited to 20 attempts per camera per processor lifetime; restart the processor for a fresh budget. Disable debug saving after capture. Existing post-DB plate-image saving retains upstream behavior and is not covered by this additional cap. Keep images and tensors private.

The native bitmap threshold is currently 0.6, box-score threshold 0.6, minimum pre-unclip size 8 and post-unclip size 10 in probability-map pixels. The earlier standalone development harness used a bitmap threshold of 0.3; these are different postprocessing contracts. A text-model completion count does not distinguish an empty map from threshold, size or polygon rejection. Inspect the captured crop and map and replay both postprocessing contracts offline before changing live thresholds or blaming camera resolution. Snapshot resolution can also differ from the exact input sent to OCR; compare actual pixels rather than the UI image alone.

Useful software checks:

```sh
python -m unittest frigate.test.test_hailo_lpr frigate.test.test_hailo_mps frigate.test.test_hailo_diagnostics
cd web
npx tsc --noEmit
npx vitest run --config vitest.hailo-mps.config.ts
```

Model provenance reference: [Model Zoo PP-OCR preprocessing](https://github.com/hailo-ai/hailo_model_zoo/blob/888f366800dcbd5be7c188a04e56480bba75e9a7/hailo_model_zoo/core/preprocessing/text_recognition_preprocessing.py) and [CTC postprocessing](https://github.com/hailo-ai/hailo_model_zoo/blob/888f366800dcbd5be7c188a04e56480bba75e9a7/hailo_model_zoo/core/postprocessing/text_recognition_postprocessing.py). Model licences remain separate from this fork's code licence.

## Preserving native crash evidence

The recovered December 3 report identified three daemon native faults and two client native faults. It did not establish that fixture clients alone caused the failure or identify a native code defect. No OOM record was found for an unexplained SIGKILL; that absence does not conclusively exclude OOM. An older fault signature is context, not proof of identical cause.

A later user-supplied core analysis located the daemon fault in disconnected-client cleanup and two client faults in interpreter-exit resource release. It also reported a recognition timeout followed by an invalid-status exception during release. The adapter now normalizes HailoRT 4.21's separate `HailoStatusInvalidValueException` to a Python `RuntimeError` at its SDK boundaries, preserves the inference error when cleanup also fails, and disables replacement-client retries after failed cleanup. This contains the Python exception gap only. It cannot catch SIGSEGV, prove pending inference has stopped, make native cleanup safe, or establish a causal link between the timeout and daemon fault. A `finally: close()` alone does not establish safe cleanup after a timeout.

The bundled daemon now has [persistent logs and start/exit records](hailo-mps.md#why-the-daemon-is-bundled-for-this-test). Build the diagnostic image first and test the log pipeline with an isolated, no-device service substitute before any hardware window. Do not redeploy to production as a native-crash fix. Preserve logger files before rollback; normal rotation is bounded and old evidence will eventually expire. Separately stream Docker logs/events into a host directory so deleting or recreating a container cannot remove the only copy. Record container OOM state and cgroup counters, and correlate container-namespace PIDs with host PIDs while processes still exist.

Core capture is deliberately not enabled by this image. Read the host's actual `kernel.core_pattern`, `kernel.core_uses_pid`, core-size hard/soft limits and current core collector first. A piped core pattern requires that collector's configuration, not just a writable directory. For a relative pattern such as `core`, a dedicated diagnostic process can run with its working directory on a private persistent bind mount and suitable core limits, without changing the host-wide pattern. The daemon's working directory is normally its s6 service directory, so a container-wide `working_dir` alone does not change the supervised daemon's core destination. Any diagnostic run-script adjustment must explicitly set its directory before `exec`; client processes need their own destination as well. Use separate directories to avoid overwritten cores, stop after the first fault and preserve the exact image/libraries alongside the core. Verify capture with a disposable non-Hailo process in an isolated container first.

Do not overwrite the host-wide `kernel.core_pattern` merely to test this feature. If changing it is necessary, agree on the change, preserve its old value and restore it after the isolated test. Cores can contain frames, model data and credentials; keep them private and plan disk capacity. Capturing a core does not require changing drivers, firmware, models or LPR thresholds.

Once evidence capture is verified, use a controlled sequence away from production: object-only MPS baseline; add text detection; add recognition; then client create/run/close cycles. Use the same fixed inputs, time-stamp each step, preserve clean exits and stop at the first failure. Running the fixture inside the embedding process is not an established fix for a daemon fault. A second client process is part of the MPS use case and should be tested independently after the baseline is stable.
