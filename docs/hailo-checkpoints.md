# Repository branches and checkpoints

The repository remains **ampersandru/frigate-hailo-shared**. Its default and
primary development branch is **hailo-mps-parallel**. This one branch supports:

- Bundled native HailoRT MPS when no external address is configured.
- External native HailoRT MPS when a service address is configured.
- Serial or optional async object requests in either mode.

Use the [current README](../README.md) and its build/setup guides for new
deployments. The earlier branches remain temporarily for reference. They are
not separate recommended installation paths and have not been deleted.

## Preserved implementation snapshots

These annotated tags preserve the earlier branch tips at consolidation. A branch
snapshot is a source checkpoint, not a claim that every change was tested on
hardware.

| Tag | Commit | Implementation |
| --- | --- | --- |
| `archive/hailo-shared` | `fb6ac9530eb4ea5a6667ae661eee1ff8cb3cfbf1` | Original custom shared-worker implementation |
| `archive/hailo-mps` | `781e4d7e9201b109ae84ab3ad168d087b63736c4` | Earlier bundled native MPS branch tip, including later diagnostic/LPR work |
| `archive/hailo-mps-external` | `309588cb053b860723cd5d867d3eb390c5e0cfbe` | Earlier external native MPS branch tip |

## Operator-tested deployment checkpoints

These separate tags identify exact commits from the supplied hardware deployment
reports. Tests were bounded; the tags do not imply universal model accuracy or
long-term reliability. Live bird classification remained unverified.

| Tag | Commit | Reported evidence |
| --- | --- | --- |
| `tested/hailo-mps-3608f4e` | `3608f4effb58519f38fed6da99e5e82444686c58` | Internal MPS, live object/face recognition and diagnostics |
| `tested/hailo-mps-external-38be4b7` | `38be4b75bf120d145412b9250b9d725e537c94f4` | External MPS readiness fix, advancing inference, recordings and Whisper |
| `tested/hailo-mps-parallel-70c6126` | `70c61261ad3b1b4d8c2b04c79aaa5728b09806cc` | External async deployment, diagnostics, dashboard access and Whisper |

The later unified bundled/external startup selection needs hardware validation
in both modes before retiring the older branches. Changing the GitHub default
branch or adding tags does not modify running containers, images or Frigate data.
