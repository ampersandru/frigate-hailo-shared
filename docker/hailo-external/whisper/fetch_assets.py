"""Fetch official Hailo-8 Whisper assets separately from image building."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from ruamel.yaml import YAML


def asset_entries(config: dict, variant: str) -> list[dict]:
    """Resolve exact Hailo-8 HEF and tokenization URLs from pinned vendor metadata."""
    section = config["whisper_h8"]["models"]["hailo8"]
    entries = section["default"] if variant == "base" else section["extra"]
    entries = [dict(item) for item in entries if item["name"].startswith(variant + "-")]
    assets = [{"name": item["name"] + ".hef", "url": item["url"]} for item in entries]
    for stem in ("token_embedding_weight", "onnx_add_input"):
        name = f"{stem}_{variant}.npy"
        item = next(item for item in config["npy"] if item["name"] == name)
        assets.append({"name": name, "url": item["url"]})
    if len(assets) != 4:
        raise ValueError("Expected exactly two HEFs and two decoder arrays")
    return assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("tiny", "base"), default="tiny")
    parser.add_argument("--output", type=Path, default=Path("/models"))
    args = parser.parse_args()
    config = YAML(typ="safe").load(Path("/opt/whisper-reference/resources_config.yaml"))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for item in asset_entries(config, args.variant):
        destination = args.output / item["name"]
        if not destination.exists():
            temporary = destination.with_suffix(destination.suffix + ".partial")
            try:
                with (
                    urllib.request.urlopen(item["url"], timeout=60) as response,
                    temporary.open("wb") as output,
                ):
                    while chunk := response.read(1048576):
                        output.write(chunk)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        with destination.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        manifest.append({**item, "sha256": digest, "bytes": destination.stat().st_size})
        print(f"{destination.name}: {digest}", flush=True)
    # Tokenizer downloads are explicit preparation, never part of the inference window.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(f"openai/whisper-{args.variant}")
    tokenizer.save_pretrained(args.output / f"tokenizer-{args.variant}")
    (args.output / f"manifest-{args.variant}.json").write_text(
        json.dumps(
            {
                "variant": args.variant,
                "architecture": "hailo8",
                "hailo_apps_revision": "1df9b45c940c6d82f84716d9502176c192072089",
                "assets": manifest,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "Hashes record downloaded bytes; they are not vendor-published checksum verification."
    )


if __name__ == "__main__":
    main()
