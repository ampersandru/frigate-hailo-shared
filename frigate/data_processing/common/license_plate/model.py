from frigate.comms.inter_process import InterProcessRequestor

from ...types import DataProcessorModelRunner


class LicensePlateModelRunner(DataProcessorModelRunner):
    def __init__(
        self,
        requestor: InterProcessRequestor,
        device: str = "CPU",
        model_size: str = "small",
        hailo_config=None,
    ):
        super().__init__(requestor, device, model_size)
        # Importing frigate.embeddings initializes its maintainer, which imports
        # this module again. Load native model classes only after initialization.
        from frigate.embeddings.onnx.lpr_embedding import (
            LicensePlateDetector,
            PaddleOCRClassification,
            PaddleOCRDetection,
            PaddleOCRRecognition,
        )

        self.hailo = None
        if model_size == "hailo":
            from frigate.util.hailo_lpr import HailoLPRModels

            if hailo_config is None:
                raise ValueError("Hailo LPR model paths are required")
            self.hailo = HailoLPRModels(hailo_config)
            try:
                # Explicitly optional: native localization is retained unless a HEF
                # is supplied. OCR itself always uses MPS in this preset.
                self.yolov9_detection_model = None
                if self.hailo.plate is None:
                    self.yolov9_detection_model = LicensePlateDetector(
                        model_size="small", requestor=requestor, device=device
                    )
                    self.yolov9_detection_model._load_model_and_utils()
            except Exception:
                self.hailo.close()
                raise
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

    def close(self):
        """Release optional MPS clients after all LPR processing has stopped."""
        if self.hailo is not None:
            self.hailo.close()
