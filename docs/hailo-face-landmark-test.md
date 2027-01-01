# Offline five-landmark rejection test

The Hailo backend already aligns all five SCRFD landmarks. It now uses upstream
0.19's `landmark_fit_error` and `MAX_LANDMARK_FIT_ERROR` before choosing a face.
Invalid candidates are removed before selecting the largest one. Live and gallery
processing share this selection; no HEF rebuild is required.

## Hardware-free regression

In a Frigate 0.19 development/runtime environment with the updated source:

```sh
python3 -m unittest frigate.test.test_hailo_landmarks frigate.test.test_face_detector
```

These tests cover transformed valid landmarks, malformed/nonfinite/collapsed
points, choosing a smaller valid candidate, and rejection in the production
recognizer for both live and gallery calls without embedding.

## Existing external service probe

Run in a disposable client based on the existing Frigate image, with this source
checkout available on `PYTHONPATH`, the existing Hailo network and required shared
memory/PID arrangement from the deployed stack. Do not expose `/dev/hailo0` to the
probe. Keep production running; do not change its image, config, gallery or DB.
Use an existing SCRFD HEF and authorized image files. Do not select a different
encoder or run enrollment. The client loads SCRFD only and does not download models.

From the source root, replacing paths with actual mounts:

```sh
PYTHONPATH="$PWD" timeout --signal=TERM --kill-after=10s 90s \
  python3 tools/hailo/test_face_landmarks.py \
    --service-address hailort-service:50051 \
    --hef /config/model_cache/hailo/scrfd_2.5g-v2.15.hef \
    --images /fixtures/front-face.jpg /fixtures/angled-face.jpg /fixtures/background.jpg \
    --threshold 0.5 --max-seconds 60 \
    --output /evidence/landmarks.json
```

`--max-seconds` stops scheduling between fixtures; the outer timeout bounds model
initialization, an individual call and teardown. Stop/remove the disposable
container after the command, including on timeout, to reap its isolated child.
Do not restart the service to recover a probe. Verify the HEF hash against the
deployed file before testing; its measured SHA256 is included in the report.
The output path must be new. Fixture basenames/hashes and scores are saved, not
images, face embeddings or identities. Preserve the file as private audit evidence.

The probe calls the exact production `HailoFaceModels.detect` preprocessing,
fallback and decoding, then compares old largest-face selection with the new
production selection helper on the **same detections**. It reports per-candidate
fit errors, whether each path would align, selection changes, and detector-plus-host
duration. Invalid/nonfinite errors are represented as JSON `null`.

Host-only controls deliberately corrupt landmarks and test rejection and valid
alternative selection. They never enter the NPU and are not real false-positive
fixtures. All controls must pass. `complete: false`, a nonzero exit, or an error
is not a passed hardware test. Real images may legitimately produce no rejected
candidates; that does not prove the rejection is ineffective.

Observe production inference, errors, restarts and recording activity before,
during and after. Stop the probe on degradation. Record the source/image revision,
fixture provenance, service connection evidence and exit status. A successful
SCRFD run verifies service execution plus host gating, **not** identity accuracy,
false-accept improvement or end-to-end live recognition latency. Check quality
later on independent labeled positives and negatives. No production deployment
is required to run this candidate-source probe.

## Hardware validation and production rollout

Candidate `81e93756bafaa5602529decbefc724e16344efa7` passed the external-service
probe on Hailo-8 with HailoRT 4.21.0 while production continued running. The three
detected real faces had fit errors of 4.50, 1.47 and 4.01, below the upstream
limit of 9.0. All remained selected. Three other fixtures produced no detections.
All malformed-landmark host controls passed. The six-fixture probe completed in
1.10 seconds with detector-plus-host calls of 23 to 56 ms. No real detection
changed selection, so these results establish execution and gate mechanics,
not improved recognition accuracy. All required PR software checks passed.

The rejection is part of `HailoFaceRecognizer.detect`, not just the probe.
Rebuild the Frigate image from this branch with its full `SOURCE_REVISION` and
replace the existing Frigate image to deploy it. The image includes the probe
and its regression tests. There is no new configuration switch: Hailo face
recognition applies the upstream threshold automatically to both live and
gallery detection. Existing valid-face alignment is unchanged.

No HEF, HailoRT service, Whisper image, threshold, database or enrollment change
is required. Frigate startup normally reconstructs its in-memory Hailo gallery;
the gate will also apply to those enrollment images. Check enrolled identity
counts after startup and investigate any decrease rather than lowering the gate
without evidence. Preserve the previous Frigate image for rollback.

If Whisper shares Frigate's PID namespace, recreate that client with the replaced
Frigate container using its unchanged image and settings. Keep the external
HailoRT service running. Confirm face recognition on an actual post-deployment
event, normal gallery initialization, advancing object inference and recordings.
The service probe itself did not deploy this change to production.
