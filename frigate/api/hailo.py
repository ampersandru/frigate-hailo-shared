"""Admin controls for the local shared Hailo worker."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictBool

from frigate.api.auth import require_role
from frigate.util.hailo_shared import HailoClient

router = APIRouter(
    prefix="/hailo/shared", dependencies=[Depends(require_role(["admin"]))]
)


class HailoModelLoadingBody(BaseModel):
    """Enable or disable the pinned SCRFD and embedding pair on worker restart."""

    model_config = ConfigDict(extra="forbid")
    face_models_enabled: StrictBool


def get_client(request: Request) -> HailoClient:
    """Use only server-configured local endpoints, never a client-supplied path."""
    config = request.app.frigate_config
    endpoints = {
        detector.endpoint
        for detector in config.detectors.values()
        if detector.type == "hailo_shared"
    }
    if config.face_recognition.hailo is not None:
        endpoints.add(config.face_recognition.hailo.endpoint)
    classification = getattr(config, "classification", None)
    if classification is not None:
        for model in [classification.bird]:
            if model.hailo is not None:
                endpoints.add(model.hailo.endpoint)
    if len(endpoints) > 1:
        raise ValueError("Select one shared Hailo worker in configuration")
    return HailoClient(
        next(iter(endpoints), "/run/hailo-shared/worker.sock"), timeout=1
    )


@router.get("")
def shared_hailo_status(request: Request):
    """Read actual chip sensors and the worker's model execution state."""
    try:
        return get_client(request).control("status")
    except (OSError, RuntimeError, ValueError):
        return JSONResponse(
            status_code=503,
            content={"online": False, "message": "Shared Hailo worker unavailable"},
        )


@router.put("/models")
def shared_hailo_models(request: Request, body: HailoModelLoadingBody):
    """Persist model loading and request a controlled worker restart."""
    config = request.app.frigate_config.face_recognition
    if not body.face_models_enabled and config.enabled and config.hailo is not None:
        return JSONResponse(
            status_code=409,
            content={
                "message": "Disable Hailo face recognition and restart Frigate before unloading its models"
            },
        )
    try:
        return get_client(request).control(
            "configure_face", face_models_enabled=body.face_models_enabled
        )
    except (OSError, RuntimeError, ValueError):
        return JSONResponse(
            status_code=503,
            content={"message": "Unable to change shared Hailo model loading"},
        )
