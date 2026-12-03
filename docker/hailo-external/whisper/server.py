"""OpenAI-compatible transcription subset over the native Whisper MPS client."""

import hmac
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from engine import WhisperBusyError, WhisperEngine
from fastapi import Depends, FastAPI, File, Form, Header, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class APIError(Exception):
    """A sanitized error using the common OpenAI error envelope."""

    def __init__(self, status: int, message: str, param: str | None = None):
        self.status, self.message, self.param = status, message, param


def create_app(engine=None, api_key=None):
    """Construct an injectable API without creating a Hailo VDevice."""
    backend = engine or WhisperEngine(
        Path(os.environ.get("WHISPER_ASSETS", "/models")),
        os.environ.get("WHISPER_VARIANT", "tiny"),
        float(os.environ.get("WHISPER_TIMEOUT", "120")),
    )
    key = os.environ.get("WHISPER_API_KEY", "") if api_key is None else api_key

    @asynccontextmanager
    async def lifespan(app):
        yield
        import anyio

        await anyio.to_thread.run_sync(backend.close)

    app = FastAPI(title="Hailo Whisper transcription API", lifespan=lifespan)

    @app.exception_handler(APIError)
    async def api_error(request, error):
        return JSONResponse(
            status_code=error.status,
            content={
                "error": {
                    "message": error.message,
                    "type": "invalid_request_error"
                    if error.status < 500
                    else "server_error",
                    "param": error.param,
                    "code": None,
                }
            },
        )

    def authorize(authorization: str | None = Header(default=None)):
        if key and not hmac.compare_digest(authorization or "", "Bearer " + key):
            raise APIError(401, "Invalid API key")

    @app.get("/health")
    def health():
        status = backend.status()
        return JSONResponse(
            status_code=200 if status["ready_for_request"] else 503, content=status
        )

    @app.get("/v1/models", dependencies=[Depends(authorize)])
    def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": "whisper-1",
                    "object": "model",
                    "created": 0,
                    "owned_by": "local-hailo",
                }
            ],
        }

    @app.post("/v1/audio/transcriptions", dependencies=[Depends(authorize)])
    def transcriptions(
        file: Annotated[UploadFile, File()],
        model: str = Form(...),
        response_format: str = Form("json"),
        language: str | None = Form(None),
        prompt: str | None = Form(None),
        temperature: float = Form(0),
        stream: bool = Form(False),
    ):
        if model not in ("whisper-1", f"hailo-whisper-{backend.variant}"):
            raise APIError(
                400, "Model does not match this container's configured variant", "model"
            )
        if response_format not in ("json", "text"):
            raise APIError(
                400, "Only json and text responses are supported", "response_format"
            )
        if language not in (None, "", "en"):
            raise APIError(
                400,
                "This initial reference pipeline supports English transcription only",
                "language",
            )
        if prompt or temperature != 0 or stream:
            raise APIError(
                400, "Prompts, nonzero temperature and streaming are not supported"
            )
        try:
            with tempfile.TemporaryDirectory(prefix="hailo-audio-") as directory:
                path = Path(directory) / "upload.audio"
                size = 0
                with path.open("wb") as output:
                    while chunk := file.file.read(1048576):
                        size += len(chunk)
                        if size > MAX_UPLOAD_BYTES:
                            raise APIError(413, "Audio upload exceeds 25 MiB", "file")
                        output.write(chunk)
                if not size:
                    raise APIError(400, "Audio file is empty", "file")
                result = backend.transcribe(path)
        except WhisperBusyError as error:
            raise APIError(
                429, "Whisper is busy; retry after the current request"
            ) from error
        except ValueError as error:
            raise APIError(400, "Invalid audio or incompatible model assets") from error
        except (OSError, RuntimeError, TimeoutError) as error:
            logger.exception("Whisper MPS request failed")
            raise APIError(
                503, "Whisper MPS client is unavailable; inspect service logs"
            ) from error
        if response_format == "text":
            return PlainTextResponse(result["text"])
        return {"text": result["text"]}

    return app


def main():
    """One worker owns the persistent clients; concurrent requests are rejected."""
    import uvicorn

    uvicorn.run(
        create_app(),
        host="0.0.0.0",
        port=8000,
        workers=1,
        limit_concurrency=4,
        timeout_graceful_shutdown=15,
    )


if __name__ == "__main__":
    main()
