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
    return source


if __name__ == "__main__":
    path = Path("/opt/whisper-reference/whisper_pipeline.py")
    path.write_text(patched(path.read_text()))
