# Historical build-evidence recovery: closed

This request has been completed to the extent possible. Do not send it to Hermes
as another recovery task. The original converter command and SCRFD invocation
could not be recovered, and runtime access was unavailable for fresh metadata.
Do not ask the agent to guess those values or repeat the same searches.

See the [final evidence audit](model-build-provenance.md) and
[build instructions](building-hailo-models.md) for the reconciled findings.

Recovered facts now incorporated:

- The bird build script/log and reported build-host rehash identify a Hailo-8
  build. The earlier Hailo-8L label is withdrawn; live bird metadata is not recaptured.
- The face-path Model Zoo v2.15 commit is recorded. The original SCRFD command/log
  remains unavailable; the guide supplies a new-build route without claiming it
  recreates the captured HEF byte-for-byte.
- The baseline ArcFace hash chain supersedes the old MobileFaceNet label. Weight
  rights and original training provenance are not established by that hash chain.
- SDK dependency inventory counts are reported, but the full inventory text files
  were not attached to EVIDENCE_BUNDLE.md. Do not call the partial records a lock.
- The recovered bird rewrite and comparison scripts do not establish faithful
  TFLite conversion. Implementing and validating a replacement is new engineering,
  not unfinished recovery of a known command.

Future runtime hashes/parse-hef capture require authorized host access. They can
be collected read-only when that access exists; do not modify production for this
closed request. No new build, redeploy, or upload is authorized by this document.
