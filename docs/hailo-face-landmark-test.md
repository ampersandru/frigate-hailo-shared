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
