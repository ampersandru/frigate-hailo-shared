"""Bounded file-based Whisper proof using native HailoRT MPS, without CPU fallback."""

import argparse
import hashlib
import json
import os
import queue
import sys
import time
from pathlib import Path

import numpy as np

from frigate.util.hailo_service import parse_service_address, service_reachable


def validated_paths(assets: Path, variant: str) -> tuple[Path, Path]:
    """Validate downloaded asset hashes without a device allocation."""
    manifest = json.loads((assets / f"manifest-{variant}.json").read_text())
    if manifest["architecture"] != "hailo8" or manifest["variant"] != variant:
        raise ValueError("Whisper assets do not match the requested Hailo-8 variant")
    paths = []
    names = {item["name"] for item in manifest["assets"]}
    if not {
        f"token_embedding_weight_{variant}.npy",
        f"onnx_add_input_{variant}.npy",
    }.issubset(names):
        raise ValueError("Whisper decoder tokenization arrays are missing")
    for item in manifest["assets"]:
        name = item["name"]
        if Path(name).name != name:
            raise ValueError("Whisper manifest must contain basenames only")
        path = assets / name
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError("Whisper asset checksum mismatch")
        if path.suffix == ".hef":
            paths.append(path)
    if len(paths) != 2:
        raise ValueError("Expected two Whisper HEFs")
    encoders = [path for path in paths if "encoder" in path.name]
    decoders = [path for path in paths if "decoder" in path.name]
    if len(encoders) != 1 or len(decoders) != 1:
        raise ValueError("Whisper requires distinct encoder and decoder HEFs")
    encoder, decoder = encoders[0], decoders[0]
    return encoder, decoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--assets", type=Path, default=Path("/models"))
    parser.add_argument("--variant", choices=("tiny", "base"), default="tiny")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate local assets/contracts without opening the device",
    )
    args = parser.parse_args()
    if not 1 <= args.timeout <= 300:
        parser.error("timeout must be between 1 and 300 seconds per audio chunk")
    if not args.audio.is_file():
        parser.error("audio file does not exist")
    address = os.environ.get("HAILORT_SERVICE_ADDRESS", "hailort-service:50051")
    parse_service_address(address)
    os.environ["HAILORT_SERVICE_ADDRESS"] = address
    os.environ["HAILO_SERVICE_SHARED_MEMORY_OFF"] = "1"

    encoder, decoder = validated_paths(args.assets, args.variant)
    # Inspect metadata without constructing VDevice. Reject incompatible HEFs early.
    from hailo_platform import HEF

    encoder_info = HEF(str(encoder)).get_input_vstream_infos()[0]
    decoder_info = HEF(str(decoder)).get_output_vstream_infos()[0]
    print(
        json.dumps(
            {
                "encoder_input": list(encoder_info.shape),
                "decoder_output": list(decoder_info.shape),
                "service": address,
            }
        ),
        flush=True,
    )
    if args.preflight:
        print("Preflight passed: no VDevice or inference was created.")
        return
    if not service_reachable(address):
        raise RuntimeError("External HailoRT service is not reachable")

    sys.path.insert(0, "/opt/whisper-reference")
    import whisper_pipeline
    from audio_utils import improve_audio, load_audio, preprocess_audio

    # Force offline local tokenizer resolution; no model/tokenizer fetch during testing.
    tokenizer_class = whisper_pipeline.AutoTokenizer
    tokenizer = tokenizer_class.from_pretrained(
        str(args.assets / f"tokenizer-{args.variant}"), local_files_only=True
    )
    whisper_pipeline.AutoTokenizer = type(
        "LocalTokenizer",
        (),
        {"from_pretrained": staticmethod(lambda *a, **k: tokenizer)},
    )
    audio = load_audio(str(args.audio))
    if len(audio) == 0 or len(audio) > 30 * 16000:
        raise ValueError("Supply a nonempty audio clip no longer than 30 seconds")
    audio, _ = improve_audio(audio)
    pipeline = whisper_pipeline.WhisperPipeline(
        str(encoder),
        str(decoder),
        variant=args.variant,
        npy_dir=str(args.assets),
        add_embed=True,
    )
    try:
        chunks = preprocess_audio(
            audio, chunk_length=pipeline.get_chunk_length(), max_duration=30
        )
        for index, chunk in enumerate(chunks):
            started = time.monotonic()
            pipeline.send_data(np.ascontiguousarray(chunk, dtype=np.float32))
            deadline = started + args.timeout
            while True:
                try:
                    text = pipeline._results_q.get(timeout=0.5)
                    break
                except queue.Empty:
                    if not pipeline._thread.is_alive():
                        raise RuntimeError(
                            "Whisper inference thread exited; inspect its exception"
                        ) from None
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "Whisper chunk exceeded its bounded test timeout"
                        ) from None
            print(
                json.dumps(
                    {
                        "chunk": index,
                        "elapsed_seconds": round(time.monotonic() - started, 3),
                        "text": text,
                    }
                ),
                flush=True,
            )
    finally:
        pipeline.stop()
        if pipeline._thread.is_alive():
            raise RuntimeError("Whisper native client failed to stop within 15 seconds")
    print(
        "Completed and closed Whisper clients. Inspect daemon/kernel logs separately; this is not an accuracy benchmark."
    )


if __name__ == "__main__":
    main()
