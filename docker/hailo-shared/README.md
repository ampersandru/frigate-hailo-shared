# frigate-hailo-shared containers

Build both services from this checkout:

```bash
docker build -f docker/hailo-shared/Dockerfile -t frigate-hailo-shared:0.18.3-v6 .
```

Read [installation, UI configuration, migration, and rollback](../../docs/hailo-shared.md),
[building the models](../../docs/building-hailo-models.md), and
[model licensing](../../MODEL_LICENSES.md) before enabling Hailo.

The example Compose file is a lab template. Preserve your existing project's
service names, storage mounts, credentials, and database ownership when upgrading.
Only the worker owns /dev/hailo0. Both services share its socket volume and the
same parent model cache (read-only in the worker for Frigate+ downloads).

Supported Hailo workloads: objects, SCRFD/face-embedding faces, and optional bird
species classification. LPR and custom object/state classification remain native.
The manifest uses user-supplied model files with verified hashes. No model binary
or public prebuilt image is distributed by this source checkout.

Model-loading changes intentionally restart the worker. Keep its restart policy
and writable state volume. This is scheduled multi-model inference, not a deep
object-detection pipeline or a guarantee of physically parallel network execution.
