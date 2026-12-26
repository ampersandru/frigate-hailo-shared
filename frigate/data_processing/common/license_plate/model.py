from frigate.comms.inter_process import InterProcessRequestor
from frigate.embeddings.onnx.lpr_embedding import (
    LicensePlateDetector,
    PaddleOCRClassification,
    PaddleOCRDetection,
    PaddleOCRRecognition,
)

from ...types import DataProcessorModelRunner


class LicensePlateModelRunner(DataProcessorModelRunner):
    def __init__(
        self,
        requestor: InterProcessRequestor,
        device: str = "CPU",
        model_size: str = "small",
        recognition_backend: str = "paddleocr",
        hailo_recognition_model: str | None = None,
        hailo_recognition_sha256: str | None = None,
        hailo_plate_profile: str = "full",
    ):
        super().__init__(requestor, device, model_size)
        self.hailo_recognition = None
        if recognition_backend in ("hailo_lprnet", "hailo_ppocr"):
            from .hailo import HailoLPRNet, HailoPPOCR

            self.hailo_recognition = (
                HailoLPRNet()
                if recognition_backend == "hailo_lprnet"
                else HailoPPOCR(
                    hailo_recognition_model,
                    hailo_recognition_sha256,
                    hailo_plate_profile,
                )
            )
            self.yolov9_detection_model = LicensePlateDetector(
                model_size=model_size, requestor=requestor, device=device
            )
            self.yolov9_detection_model._load_model_and_utils()
            return
        self.detection_model = PaddleOCRDetection(
            model_size=model_size, requestor=requestor, device=device
        )
        self.classification_model = PaddleOCRClassification(
            model_size=model_size, requestor=requestor, device=device
        )
        self.recognition_model = PaddleOCRRecognition(
            model_size=model_size, requestor=requestor, device=device
        )
        self.yolov9_detection_model = LicensePlateDetector(
            model_size=model_size, requestor=requestor, device=device
        )

        # Load all models once
        self.detection_model._load_model_and_utils()
        self.classification_model._load_model_and_utils()
        self.recognition_model._load_model_and_utils()
        self.yolov9_detection_model._load_model_and_utils()
