"""Generate a staged bird manifest while preserving existing model entries."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def read_labels(path: Path, count: int) -> list[str]:
    """Preserve class order and the source model's final background slot."""
    labels = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            raise ValueError("Blank label line would change class order")
        start, end = line.find("("), line.find(")")
        labels.append(line[start + 1 : end] if start >= 0 and end > start else line)
    if len(labels) != count or (count == 965 and labels[-1].lower() != "background"):
        raise ValueError("Label count or final background entry does not match")
    return labels


def main() -> None:
    """Write a new file; never replace a live manifest automatically."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "hef", "labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--worker-path", default="/models/bird_species.hef")
    parser.add_argument("--model-key", default="bird_species")
    parser.add_argument("--classes", type=int, default=965)
    parser.add_argument(
        "--output-kind", choices=("logits", "probabilities"), required=True
    )
    args = parser.parse_args()
    if args.output.resolve() == args.manifest.resolve():
        parser.error("Use a new staging file, not the input/live manifest")
    if not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,64}", args.model_key
    ) or not args.worker_path.startswith("/"):
        parser.error("Use a valid worker model key and absolute worker path")
    manifest = json.loads(args.manifest.read_text())
    if not isinstance(manifest, dict) or not {"object", "scrfd", "embedding"}.issubset(
        manifest
    ):
        raise ValueError("Preserve the existing object, scrfd, and embedding entries")
    with args.hef.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    manifest[args.model_key] = {
        "kind": "tensor",
        "path": args.worker_path,
        "sha256": digest,
        "enabled": True,
        "input_shape": [224, 224, 3],
        "input_dtype": "uint8",
        "labels": read_labels(args.labels, args.classes),
        "output_kind": args.output_kind,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(
        f"Staged {args.output}: model={args.model_key}, sha256={digest}, classes={args.classes}"
    )


if __name__ == "__main__":
    main()
