# Quick start: build and enable Hailo in the UI

Use the primary **hailo-mps-parallel** branch. One Frigate image supports built-in
or external native HailoRT MPS, with async detection optional. Start with the
built-in service unless you need to share it with another application/container.

**Security/runtime baseline:** Frigate 0.19.0-beta1 and HailoRT 4.21.0. The default daemon includes the [documented keepalive clock patch](hailo-recovery.md); native model APIs and the inference protocol remain unchanged.

Read [beta migration requirements](hailo-019-beta1.md), especially database backup and non-root permissions, before using existing data.

## 1. Build the Frigate image

You need a Linux Docker build host with Compose/buildx, and a Hailo host with a
working compatible PCIe driver and firmware. This fork uses **HailoRT 4.21.0**;
the images do not install host drivers. The automatic enrichment presets below
target a full **Hailo-8**, not Hailo-8L. No compiler or Hailo developer account is
needed to use those prebuilt presets.

```sh
git clone --branch hailo-mps-parallel https://github.com/ampersandru/frigate-hailo-shared.git
cd frigate-hailo-shared
export FRIGATE_MPS_REVISION="$(git rev-parse HEAD)"

# Replace these with your actual host directories; keep existing data in place.
export FRIGATE_CONFIG_DIR=/srv/frigate/config
export FRIGATE_DB_DIR=/srv/frigate/db
export FRIGATE_MEDIA_DIR=/srv/frigate/media

docker compose -f docker/hailo-mps/compose.bundled.yaml build frigate
```

This builds target `frigate-mps` as `frigate-hailo-mps:0.19.0-beta1-test`, including
Hailo's native service. You do **not** need to build the separate `hailort-service`
or `whisper` targets for a built-in deployment. For deployment history, tag your
image with the source revision rather than relying on the mutable test tag.

You can build on a faster machine and transfer the image to the Hailo host:

```sh
docker save frigate-hailo-mps:0.19.0-beta1-test -o /tmp/frigate-hailo-mps.tar
scp /tmp/frigate-hailo-mps.tar USER@HAILO_HOST:/tmp/
# On the Hailo host:
docker load -i /tmp/frigate-hailo-mps.tar
```

Run Compose on the **Hailo host**, with this repository and the three directory
variables set there. Prepare `config.yaml` in the config directory before
starting: retain your cameras and a working object detector/model configuration.
If you use the separate database mount above, set
`database.path: /db-shared/frigate.db`; otherwise preserve your actual DB setup.
Use a compatible object HEF with matching model metadata or your existing
Frigate+ Hailo configuration. The face/bird downloads do not provide an object
detector. For Frigate+, supply `PLUS_API_KEY` to Compose.

Back up an existing deployment's config and consistent database before cutover.
Stop any previous container owning the Hailo and production ports before starting:

```sh
docker compose -f docker/hailo-mps/compose.bundled.yaml up -d --no-build
```

The bundled Compose maps `/dev/hailo0` to Frigate and retains `/dev/dri` for Intel
video acceleration. Open **https://HOST:8971**, sign in, then open **Settings**.

## 2. Use built-in HailoRT and MPS

1. Open **Settings > Networking**.
2. Leave **External HailoRT service address** **blank**. Blank selects the built-in
   daemon; there is no separate "enable built-in service" switch.
3. Open **Settings > Detection models**. Add/edit a model, select
   **Hailo** hardware (`devices: ["hailo:PCIe"]`), and retain your compatible object HEF or Frigate+ model. Expand its **Hailo MPS and async settings**.
4. Enable **Use HailoRT sharing service**. This image also enables MPS automatically
   for its Hailo object detector; the explicit switch records your intent.
5. Save and restart as prompted. Switching from external to built-in mode requires
   a **full container restart/recreation**, not only a Frigate-process restart.
   Map `/dev/hailo0` to Frigate and stop the old external daemon first so there
   is only one device owner.

Setting a nonempty `host:port` address instead disables the bundled daemon and
selects external MPS. Use the [external-service guide](hailo-external-service.md)
for that layout; the UI setting alone cannot change Docker device mappings.

## 3. Enable async object detection

In **Settings > Detection models**, edit the model and expand **Hailo MPS and async settings**:

| Setting | Starting value |
| --- | --- |
| Use HailoRT sharing service | On |
| Async Mode | On (default is off) |
| Maximum object batch size | 4 |
| Maximum outstanding object requests | 16 |
| Parallel Regions | 1 |

Save and restart Frigate. Async works with built-in **or** external MPS. It keeps
requests in flight instead of waiting for each crop serially. The current async
pipeline supports **one detection process per async model scene**; face/bird clients are
separate and can still share the service. Larger values are not always faster.
SDK capacity can reduce the effective outstanding limit; the reported batch-4
hardware test requested 16 but used 8 slots.

Check **System > General > Detectors > Detector Info** for requested/effective
settings, counters, errors and sampled timings. See
[parallel setup and validation](hailo-parallel.md) for limits and the
[benchmark record](../benchmarks/README.md) for reported results. Under the
reported saturated fixture load, warm batch-4 async reached 46.0 object calls/s
versus serial windows of 30.6 and 35.5; live background demand varied.

## 4. Enable Hailo face recognition

1. Open **Settings > Face recognition** and enable face recognition.
2. Set **Model size** to **Hailo**.
3. Choose **ArcFace R50 (31.0M parameters)** or **MobileFaceNet (2.04M parameters)**
   for a prebuilt encoder download, or
   retain **ArcFace ResNet-100 (existing model)** if you already have its HEF.
4. Keep the default advanced paths for automatic downloads, then save and restart.

| Model | Download/source | Default cache path |
| --- | --- | --- |
| SCRFD 2.5G face detector | Hailo Model Zoo; required for either Hailo encoder | `/config/model_cache/hailo/scrfd_2.5g-v2.15.hef` |
| ArcFace R50 face encoder | Hailo Model Zoo, when selected | `/config/model_cache/hailo/arcface_r50.hef` |
| MobileFaceNet | Hailo Model Zoo, when selected | `/config/model_cache/hailo/arcface_mobilefacenet.hef` |
| ArcFace ResNet-100 | Supply your own compatible HEF; no automatic download | `/config/model_cache/hailo/arcface-dfc331.hef` |

Missing preset files download on restart with SHA256 verification. Valid cache
files are reused offline; custom paths require your own files. Changing encoders
rebuilds the gallery embeddings from enrolled images without deleting them.
Keep enrollment and recognition on the same encoder and validate recognition
thresholds. R50 has been used for live recognition in the operator deployment;
MobileFaceNet preset hardware performance remains unverified. Neither is a
guarantee of accuracy on your cameras.

## 5. Enable Hailo bird species classification

1. Open **Settings > Object classification**, then **Bird classification config**.
2. Enable **Bird classification**.
3. Enable **Use Hailo for bird classification** (off by default).
4. Keep default HEF/label paths, output **Logits**, and background index **964**.
5. Save and restart Frigate.

The bird HEF and matching 965-class labels download from
[this fork's GitHub Release](https://github.com/ampersandru/frigate-hailo-shared/releases/tag/bird-species-hailo8-v1),
with hash checks, into `/config/model_cache/hailo/bird_species.hef` and
`/config/model_cache/bird/birdmap.txt`. Existing matching files are reused.
Both paths must stay at their defaults for automatic download.

Bird classification refines an object already detected as `bird`. Your object
model must support that label and the camera's **Objects > Track** list must
include `bird`. Loading the classifier alone does not generate bird events.
This is an experimental artifact; live bird classification accuracy remains
unverified. See [model details and limits](hailo-mps.md#optional-automatic-bird-model-download).

## 6. Optional experimental LPRNet

Open **Settings > License plate recognition**, enable LPR, and select
**Plate recognition backend > hailo_lprnet**, then save/restart. The pinned
Model Zoo HEF downloads automatically. **It reads digits only, not letters**;
keep `paddleocr` for normal alphanumeric plates. Only recognition moves to
Hailo; the existing plate locator remains and PaddleOCR text/orientation stages
are bypassed. The offline probe passed execution but only read 3/40 real plates
exactly, matching the limited FP32 checkpoint. This is a testing option, not a
recommended general LPR replacement.

## 7. Optional experimental Hailo semantic search

1. Read the [CLIP results and limitations](../benchmarks/README.md#semantic-search-paired-clip-vit-b32)
   before changing a working search index. The small probe does not establish
   better retrieval or a speedup over your current semantic backend.
2. Back up the database and config.
3. Open **Settings > Semantic search**, enable search and select
   **Semantic search model > hailo_clip_vit_b32**.
4. For an existing index, enable **Reindex on startup** under advanced settings.
   This explicitly authorizes clearing incompatible vectors and regenerating
   available historical events. Selection alone does not authorize mixing spaces.
5. Save/restart and allow the initial downloads and reindex to finish. Model
   size/device overrides do not apply to this fixed preset.

The paired image/text HEFs, tokenizer, token lookup table and projection download
from Hailo's sources with hash checks, about **291 MB** total, cached under
`/config/model_cache/hailo/clip-vit-b32-v2.17/`. Both encoders use Hailo MPS;
tokenization, image preparation, projection and normalization still use CPU.
Historical event/media rows are retained, but events whose thumbnails have
expired may not be fully reindexed. Switching back to Jina also requires a
reindex. See [experimental setup](hailo-lpr-semantic.md) for the exact contract.

## Optional: build your own models

The [model build guide](building-hailo-models.md) remains available for ResNet-100,
custom models, SCRFD compilation and the newer bird ONNX candidate. Building
models is **not required** for the SCRFD, R50, MobileFaceNet and bird presets described above.
Review the original model usage terms; automatic download does not change them.


## Optional alphanumeric PP-OCRv6 recognizer

Select `hailo_ppocr` under Settings > LPR only after building its compatible HEF
and filling the HEF path and SHA256 fields. It recognizes digits and uppercase
letters, unlike the digits-only LPRNet preset. There is no automatic download for
this custom compiled model. See [PP-OCRv6 setup and limitations](hailo-ppocr.md).
