# Remaining build evidence to recover

The source-only bundle has been imported under tools/hailo/recovered and audited.
Do not resend the same files, rebuild models, modify production, or guess missing
commands. Please recover the following evidence, using read-only access where possible:

1. The actual command/script generating bird_float.onnx from the original TFLite,
   including converter arguments and any dequantization done before build_v2.py.
   That script loads ONNX directly; it does not implement the supplied TFLite command.
2. On the runtime host, SHA256 of the bird TFLite, birdmap.txt, and deployed HEFs;
   installed hailortcli parse-hef output for each deployed file, plus runtime and
   hardware identification. Do not open a competing VDevice or restart production.
   If parse-hef omits quantization details, report that limitation rather than infer them.
3. Explain the Hailo-8 local bird versus reported Hailo-8L deployed bird difference
   using actual hashes/build logs. A rename is not an architecture conversion.
4. Recover the SCRFD compilation command and Model Zoo git revision, if present.
5. Record full SDK dependency inventory without installing/upgrading packages:
   Python importlib.metadata can enumerate distributions even when pip is absent.
6. Locate the exact source-model and weight-license notices. Code licenses are
   not sufficient evidence for weight redistribution. Do not include weights.

The baseline ArcFace build-host hash chain is now recorded, superseding the old
MobileFaceNet label, but deployed binary metadata should still be recaptured.

Do not claim verify_v2.py proves TFLite equivalence: it has a missing batch dimension,
compares raw reference output to logits, and can run zero samples. Any future corrected
comparison must reject empty inputs and compare dequantized reference probabilities
with softmax(logits), or matching pre-softmax values. Report it as a new validation,
not as recovery of an old result. Do not run new experiments for this evidence request.

Return a sanitized source/evidence-only bundle. No personal faces, calibration
images, credentials, SDK wheels, source weights, HEFs, or production changes.
