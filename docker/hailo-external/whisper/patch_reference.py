"""Apply minimal, asserted adaptations to the pinned MIT Hailo Whisper example."""

from pathlib import Path


def patched(source: str) -> str:
    """Enable native MPS and bounded shutdown without changing model math."""
    changes = {
        'params.group_id = "SHARED"': 'params.group_id = "SHARED"\n        params.multi_process_service = True',
        "self.timeout_ms = 100_000_000": "self.timeout_ms = 10_000",
        "self._thread.join(timeout=5)": "self._thread.join(timeout=15)",
        "for i in range(free_start, seq_len - 1):": "for i in range(free_start, seq_len - 1):\n                        if not self._running:\n                            break",
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise ValueError(
                "Pinned Whisper source does not match the reviewed adaptation"
            )
        source = source.replace(old, new)
    encoder = "enc_cfg.run([enc_bindings], self.timeout_ms)"
    decoder = "dec_cfg.run([dec_bindings], self.timeout_ms)"
    if encoder in source or decoder in source:
        if source.count(encoder) != 1 or source.count(decoder) != 1:
            raise ValueError("Pinned Whisper inference calls changed")
        source = source.replace(
            "        with VDevice(params) as vdevice:",
            "        from frigate.util.hailo_diagnostics import ModelDiagnostics\n        enc_stats = ModelDiagnostics('whisper_encoder', self.encoder_path)\n        dec_stats = ModelDiagnostics('whisper_decoder', self.decoder_path)\n        enc_stats.loaded = dec_stats.loaded = True\n        with VDevice(params) as vdevice:",
        )
        source = source.replace(
            encoder, "_measured_run(enc_cfg, enc_bindings, self.timeout_ms, enc_stats)"
        )
        source = source.replace(
            decoder, "_measured_run(dec_cfg, dec_bindings, self.timeout_ms, dec_stats)"
        )
        source += "\n\ndef _measured_run(configured, bindings, timeout, diagnostics):\n    import time\n    started = time.monotonic()\n    success = False\n    try:\n        result = configured.run([bindings], timeout)\n        success = True\n        return result\n    finally:\n        diagnostics.record(time.monotonic() - started, success)\n"
    return source


if __name__ == "__main__":
    path = Path("/opt/whisper-reference/whisper_pipeline.py")
    path.write_text(patched(path.read_text()))
