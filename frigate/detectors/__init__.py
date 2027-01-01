import logging

from .detector_config import (  # noqa: F401
    BaseDetectorConfig,
    InputTensorEnum,
    ModelConfig,
    PixelFormatEnum,
)
from .detector_types import DetectorConfig, DetectorTypeEnum, api_types  # noqa: F401

logger = logging.getLogger(__name__)


def model_detectors(config, model) -> dict:
    """Resolve the runners sharing a scene queue, independently of other scenes."""
    from .device import build_detector_config

    return {
        str(index): build_detector_config(device, model)
        for index, device in enumerate(config.devices_for_model(model))
    }


def is_pipelined(detector_config) -> bool:
    """Whether a detector runs pipelined (DetectionApi.pipelined)."""
    api = api_types.get(detector_config.type)
    return api is not None and api.pipelined(detector_config)


def all_pipelined(detectors: dict) -> bool:
    """Whether every configured detector is pipelined.

    Cameras then send request ids, which only pipelined runners understand.
    """
    return bool(detectors) and all(is_pipelined(d) for d in detectors.values())


def requested_regions_in_flight(detector_config: BaseDetectorConfig) -> int:
    """How many regions in flight a detector's config asks for."""
    api = api_types.get(detector_config.type)
    return api.regions_in_flight(detector_config) if api is not None else 1


def regions_in_flight(detectors: dict) -> int:
    """How many of a camera's regions are in flight at once (request slots).

    What the detector asks for when it is the only detector and pipelined,
    otherwise 1. Every site that makes or uses the slots asks this, so they
    agree. One detector only: with several sharing the queue, one's late result
    could be written into a slot while the camera reads another's.
    """
    if len(detectors) != 1:
        return 1

    (detector,) = detectors.values()

    if not is_pipelined(detector):
        return 1

    return requested_regions_in_flight(detector)


def detection_input_size(detectors: dict) -> int:
    """Bytes of a request slot's input shared memory (the largest model)."""
    return max(
        det.model.height * det.model.width * 3 if det.model is not None else 320
        for det in detectors.values()
    )


def create_detector(detector_config):
    if detector_config.type == DetectorTypeEnum.cpu:
        logger.warning(
            "CPU detectors are not recommended and should only be used for testing or for trial purposes."
        )

    api = api_types.get(detector_config.type)
    if not api:
        raise ValueError(detector_config.type)
    return api(detector_config)
