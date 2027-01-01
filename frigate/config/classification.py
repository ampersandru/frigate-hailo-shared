from enum import Enum
from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from .base import FrigateBaseModel

__all__ = [
    "AudioTranscriptionModelEnum",
    "CameraFaceRecognitionConfig",
    "CameraLicensePlateRecognitionConfig",
    "CameraSemanticSearchConfig",
    "FaceRecognitionConfig",
    "LicensePlateRecognitionConfig",
    "SemanticSearchConfig",
]


class SemanticSearchModelEnum(str, Enum):
    jinav1 = "jinav1"
    jinav2 = "jinav2"
    hailo_clip_vit_b32 = "hailo_clip_vit_b32"


class AudioTranscriptionModelEnum(str, Enum):
    whisper = "whisper"


class EnrichmentsDeviceEnum(str, Enum):
    GPU = "GPU"
    CPU = "CPU"


class ModelSizeEnum(str, Enum):
    small = "small"
    large = "large"


class FaceModelSizeEnum(str, Enum):
    small = "small"
    large = "large"
    hailo = "hailo"


class HailoFaceConfig(FrigateBaseModel):
    recognition_model_type: Literal[
        "arcface_r100", "arcface_r50", "arcface_mobilefacenet"
    ] = Field(
        default="arcface_r100",
        title="Face encoder model",
        description="Keep existing ResNet-100 or select Model Zoo R50 (31.0M parameters) or MobileFaceNet (2.04M). The Model Zoo presets download hash-verified Hailo-8 HEFs at their default paths on restart. Custom paths require compatible files. Restart rebuilds gallery embeddings from saved images.",
    )
    detection_model: str = Field(
        default="/config/model_cache/hailo/scrfd_2.5g-v2.15.hef",
        min_length=1,
        title="Face detector HEF",
        description="SCRFD 2.5G HEF path. The default path downloads a hash-verified Hailo-8 model directly from Hailo on restart if missing. Custom paths require your own compatible HEF.",
    )
    recognition_model: str = Field(
        default="/config/model_cache/hailo/arcface-dfc331.hef",
        min_length=1,
        title="Face encoder HEF",
        description="Local 112x112, 512-element face encoder HEF. Normalization must be compiled into the model.",
    )

    @model_validator(mode="before")
    @classmethod
    def select_encoder_path(cls, value):
        """Choose a preset only when no explicit encoder path was supplied."""
        if isinstance(value, dict) and "recognition_model" not in value:
            value = dict(value)
            value["recognition_model"] = {
                "arcface_r50": "/config/model_cache/hailo/arcface_r50.hef",
                "arcface_mobilefacenet": "/config/model_cache/hailo/arcface_mobilefacenet.hef",
            }.get(
                value.get("recognition_model_type"),
                "/config/model_cache/hailo/arcface-dfc331.hef",
            )
        return value


class HailoBirdConfig(FrigateBaseModel):
    model: str = Field(
        default="/config/model_cache/hailo/bird_species.hef",
        min_length=1,
        title="Bird classifier HEF",
        description="224x224 RGB uint8 bird HEF. Default model and label paths download a hash-verified Hailo-8 preset from this fork's GitHub Release on restart. Custom paths require your own compatible files.",
    )
    labelmap: str = Field(
        default="/config/model_cache/bird/birdmap.txt",
        min_length=1,
        title="Species labels",
        description="One label per line in the HEF output order. Labels are not downloaded automatically for a custom HEF.",
    )
    output_kind: Literal["logits", "probabilities"] = Field(
        default="logits",
        title="Classifier output",
        description="Choose the actual HEF output semantics. Softmax is applied only to logits.",
    )


class TriggerType(str, Enum):
    THUMBNAIL = "thumbnail"
    DESCRIPTION = "description"


class TriggerAction(str, Enum):
    NOTIFICATION = "notification"
    SUB_LABEL = "sub_label"
    ATTRIBUTE = "attribute"


class ObjectClassificationType(str, Enum):
    sub_label = "sub_label"
    attribute = "attribute"


class AudioTranscriptionConfig(FrigateBaseModel):
    enabled: bool = Field(
        default=False,
        title="Enable audio transcription",
        description="Enable or disable automatic audio transcription for all cameras; can be overridden per-camera.",
    )
    language: str = Field(
        default="auto",
        title="Transcription language",
        description="Language code used for transcription/translation (for example 'en' for English), or 'auto' to let the model detect it. See https://whisper-api.com/docs/languages/ for supported language codes.",
    )
    model: AudioTranscriptionModelEnum | str | None = Field(
        default=AudioTranscriptionModelEnum.whisper,
        title="Audio transcription model or GenAI provider name",
        description="The transcription backend: 'whisper' for Frigate's built-in local models, or the name of a GenAI provider with the transcribe role.",
    )

    @field_validator("model", mode="before")
    @classmethod
    def coerce_model_enum(cls, v):
        # An absent value ("model:" with nothing after it, or an explicit null)
        # means unspecified, so fall back to the built-in backend. Left as None
        # it would pass the GenAI-provider validation, which only inspects
        # strings, and then be treated as a provider name that resolves to no
        # client, turning transcription into a silent no-op.
        if v is None or (isinstance(v, str) and not v.strip()):
            return AudioTranscriptionModelEnum.whisper

        if isinstance(v, str):
            try:
                return AudioTranscriptionModelEnum(v)
            except ValueError:
                return v

        return v

    device: EnrichmentsDeviceEnum = Field(
        default=EnrichmentsDeviceEnum.CPU,
        title="Transcription device",
        description="Device key (CPU/GPU) to run the transcription model on. Only NVIDIA CUDA GPUs are currently supported for transcription.",
    )
    model_size: ModelSizeEnum = Field(
        default=ModelSizeEnum.small,
        title="Model size",
        description="Model size to use for offline audio event transcription.",
    )
    live_enabled: bool | None = Field(
        default=False,
        title="Live transcription",
        description="Enable streaming live transcription for audio as it is received.",
    )


class BirdClassificationConfig(FrigateBaseModel):
    hailo: HailoBirdConfig | None = Field(
        default=None,
        title="Hailo model settings",
        description="Optional direct HailoRT MPS bird classifier. Omit to use the native model.",
    )
    background_index: int | None = Field(
        default=964,
        ge=0,
        title="Background class index",
        description="Ignore this class as background. Use null for a model without background.",
    )
    enabled: bool = Field(
        default=False,
        title="Bird classification",
        description="Enable or disable bird classification.",
    )
    threshold: float = Field(
        default=0.9,
        title="Minimum score",
        description="Minimum classification score required to accept a bird classification.",
        gt=0.0,
        le=1.0,
    )


class CustomClassificationStateCameraConfig(FrigateBaseModel):
    crop: list[float, float, float, float] = Field(
        title="Classification crop",
        description="Crop coordinates to use for running classification on this camera.",
    )


class CustomClassificationStateConfig(FrigateBaseModel):
    cameras: dict[str, CustomClassificationStateCameraConfig] = Field(
        title="Classification cameras",
        description="Per-camera crop and settings for running state classification.",
    )
    motion: bool = Field(
        default=False,
        title="Run on motion",
        description="If true, run classification when motion is detected within the specified crop.",
    )
    interval: int | None = Field(
        default=None,
        title="Classification interval",
        description="Interval (seconds) between periodic classification runs for state classification.",
        gt=0,
    )


class CustomClassificationObjectConfig(FrigateBaseModel):
    objects: list[str] = Field(
        default_factory=list,
        title="Classify objects",
        description="List of object types to run object classification on.",
    )
    classification_type: ObjectClassificationType = Field(
        default=ObjectClassificationType.sub_label,
        title="Classification type",
        description="Classification type applied: 'sub_label' (adds sub_label) or other supported types.",
    )


class CustomClassificationConfig(FrigateBaseModel):
    enabled: bool = Field(
        default=True,
        title="Enable model",
        description="Enable or disable the custom classification model.",
    )
    name: str | None = Field(
        default=None,
        title="Model name",
        description="Identifier for the custom classification model to use.",
    )
    threshold: float = Field(
        default=0.8,
        title="Score threshold",
        description="Score threshold used to change the classification state.",
    )
    save_attempts: int | None = Field(
        default=None,
        title="Save attempts",
        description="How many classification attempts to save for recent classifications UI.",
        ge=0,
    )
    object_config: CustomClassificationObjectConfig | None = Field(default=None)
    state_config: CustomClassificationStateConfig | None = Field(default=None)


class ClassificationConfig(FrigateBaseModel):
    bird: BirdClassificationConfig = Field(
        default_factory=BirdClassificationConfig,
        title="Bird classification config",
        description="Settings specific to bird classification models.",
    )
    custom: dict[str, CustomClassificationConfig] = Field(
        default={},
        title="Custom Classification Models",
        description="Configuration for custom classification models used for objects or state detection.",
    )


class SemanticSearchConfig(FrigateBaseModel):
    enabled: bool = Field(
        default=False,
        title="Enable semantic search",
        description="Enable or disable the semantic search feature.",
    )
    reindex: bool | None = Field(
        default=False,
        title="Reindex on startup",
        description="Trigger a full reindex of historical tracked objects into the embeddings database.",
    )
    model: SemanticSearchModelEnum | str | None = Field(
        default=SemanticSearchModelEnum.jinav1,
        title="Semantic search model or GenAI provider name",
        description="Select Jina, an embeddings provider, or experimental hailo_clip_vit_b32 (paired Model Zoo image/text HEFs downloaded on restart). Switching to or from Hailo requires reindexing; vectors cannot be mixed. Hailo-8 runtime compatibility and accuracy require hardware validation.",
    )

    @field_validator("model", mode="before")
    @classmethod
    def coerce_model_enum(cls, v):
        if isinstance(v, str):
            try:
                return SemanticSearchModelEnum(v)
            except ValueError:
                return v
        return v

    model_size: ModelSizeEnum = Field(
        default=ModelSizeEnum.small,
        title="Model size",
        description="Select model size; 'small' runs on CPU and 'large' typically requires GPU.",
    )
    device: str | None = Field(
        default=None,
        title="Device",
        description="This is an override, to target a specific device. See https://onnxruntime.ai/docs/execution-providers/ for more information",
    )


class TriggerConfig(FrigateBaseModel):
    friendly_name: str | None = Field(
        None,
        title="Friendly name",
        description="Optional friendly name displayed in the UI for this trigger.",
    )
    enabled: bool = Field(
        default=True,
        title="Enable this trigger",
        description="Enable or disable this semantic search trigger.",
    )
    type: TriggerType = Field(
        default=TriggerType.DESCRIPTION,
        title="Trigger type",
        description="Type of trigger: 'thumbnail' (match against image) or 'description' (match against text).",
    )
    data: str = Field(
        title="Trigger content",
        description="Text phrase or thumbnail ID to match against tracked objects.",
    )
    threshold: float = Field(
        title="Trigger threshold",
        description="Minimum similarity score (0-1) required to activate this trigger.",
        default=0.8,
        gt=0.0,
        le=1.0,
    )
    actions: list[TriggerAction] = Field(
        default=[],
        title="Trigger actions",
        description="List of actions to execute when trigger matches (notification, sub_label, attribute).",
    )

    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class CameraSemanticSearchConfig(FrigateBaseModel):
    triggers: dict[str, TriggerConfig] = Field(
        default={},
        title="Triggers",
        description="Actions and matching criteria for camera-specific semantic search triggers.",
    )

    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class FaceRecognitionConfig(FrigateBaseModel):
    hailo: HailoFaceConfig | None = Field(
        default=None,
        title="Hailo model settings",
        description="Advanced model paths for the Hailo face backend. Device sharing uses HailoRT MPS, with no custom worker.",
    )
    enabled: bool = Field(
        default=False,
        title="Enable face recognition",
        description="Enable or disable face recognition for all cameras; can be overridden per-camera.",
    )
    model_size: FaceModelSizeEnum = Field(
        default=FaceModelSizeEnum.small,
        title="Model size",
        description="Choose small or large for native recognition, or hailo for SCRFD and face encoding through HailoRT MPS.",
    )
    unknown_score: float = Field(
        title="Unknown score threshold",
        description="Distance threshold below which a face is considered a potential match (higher = stricter).",
        default=0.8,
        gt=0.0,
        le=1.0,
    )
    detection_threshold: float = Field(
        default=0.7,
        title="Detection threshold",
        description="Minimum detection confidence required to consider a face detection valid.",
        gt=0.0,
        le=1.0,
    )
    recognition_threshold: float = Field(
        default=0.9,
        title="Recognition threshold",
        description="Face embedding distance threshold to consider two faces a match.",
        gt=0.0,
        le=1.0,
    )
    min_area: int = Field(
        default=750,
        title="Minimum face area",
        description="Minimum area (pixels) of a detected face box required to attempt recognition.",
    )
    min_faces: int = Field(
        default=1,
        gt=0,
        le=6,
        title="Minimum faces",
        description="Minimum number of face recognitions required before applying a recognized sub-label to a person.",
    )
    save_attempts: int = Field(
        default=200,
        ge=0,
        title="Save attempts",
        description="Number of face recognition attempts to retain for recent recognition UI.",
    )
    blur_confidence_filter: bool = Field(
        default=True,
        title="Blur confidence filter",
        description="Adjust confidence scores based on image blur to reduce false positives for poor quality faces.",
    )
    device: str | None = Field(
        default=None,
        title="Device",
        description="This is an override, to target a specific device. See https://onnxruntime.ai/docs/execution-providers/ for more information",
    )

    @model_validator(mode="after")
    def select_backend(self):
        """Show Hailo paths only for the explicitly selected backend."""
        if self.model_size == FaceModelSizeEnum.hailo:
            if self.hailo is None:
                self.hailo = HailoFaceConfig()
        elif self.hailo is not None:
            raise ValueError("Hailo face settings require model_size: hailo")
        return self


class CameraFaceRecognitionConfig(FrigateBaseModel):
    enabled: bool = Field(
        default=False,
        title="Enable face recognition",
        description="Enable or disable face recognition.",
    )
    min_area: int = Field(
        default=750,
        title="Minimum face area",
        description="Minimum area (pixels) of a detected face box required to attempt recognition.",
    )

    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class ReplaceRule(FrigateBaseModel):
    pattern: str = Field(..., title="Regex pattern")
    replacement: str = Field(..., title="Replacement string")


class LicensePlateRecognitionConfig(FrigateBaseModel):
    recognition_backend: Literal["paddleocr", "hailo_lprnet", "hailo_ppocr"] = Field(
        default="paddleocr",
        title="Plate recognition backend",
        description="PaddleOCR is the default. Experimental hailo_lprnet downloads Model Zoo LPRNet and recognizes DIGITS ONLY (0-9), not letters or general US plates. Plate localization remains on the existing backend. Requires native HailoRT MPS and restart. hailo_ppocr uses a separately built reduced PP-OCRv6 HEF for uppercase letters and digits; configure its path and SHA256.",
    )
    hailo_recognition_model: str | None = Field(
        default=None,
        title="PP-OCR HEF path",
        description="Path to a locally built Hailo-8 reduced 38-class PP-OCRv6 recognizer. No automatic download is available.",
    )
    hailo_recognition_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        title="PP-OCR HEF SHA256",
        description="Required hash of the locally built recognizer, checked before loading.",
    )
    hailo_plate_profile: Literal["full", "us_band"] = Field(
        default="full",
        title="PP-OCR crop profile",
        description="full retains the entire plate. us_band keeps rows 22-80 percent for single-line US plates. Neither profile supports arbitrary multiline layouts.",
    )

    @model_validator(mode="after")
    def validate_hailo_recognizer(self):
        """Require explicit provenance before a custom alphanumeric model loads."""
        if self.recognition_backend == "hailo_ppocr" and (
            not self.hailo_recognition_model or not self.hailo_recognition_sha256
        ):
            raise ValueError(
                "hailo_ppocr requires hailo_recognition_model and hailo_recognition_sha256"
            )
        return self

    enabled: bool = Field(
        default=False,
        title="Enable LPR",
        description="Enable or disable license plate recognition for all cameras; can be overridden per-camera.",
    )
    model_size: ModelSizeEnum = Field(
        default=ModelSizeEnum.small,
        title="Model size",
        description="Model size used for text detection/recognition. Most users should use 'small'.",
    )
    detection_threshold: float = Field(
        default=0.7,
        title="Detection threshold",
        description="Detection confidence threshold to begin running OCR on a suspected plate.",
        gt=0.0,
        le=1.0,
    )
    min_area: int = Field(
        default=1000,
        title="Minimum plate area",
        description="Minimum plate area (pixels) required to attempt recognition.",
    )
    recognition_threshold: float = Field(
        default=0.9,
        title="Recognition threshold",
        description="Confidence threshold required for recognized plate text to be attached as a sub-label.",
        gt=0.0,
        le=1.0,
    )
    min_plate_length: int = Field(
        default=4,
        title="Min plate length",
        description="Minimum number of characters a recognized plate must contain to be considered valid.",
    )
    format: str | None = Field(
        default=None,
        title="Plate format regex",
        description="Optional regex to validate recognized plate strings against an expected format.",
    )
    match_distance: int = Field(
        default=1,
        title="Match distance",
        description="Number of character mismatches allowed when comparing detected plates to known plates.",
        ge=0,
    )
    known_plates: dict[str, list[str]] | None = Field(
        default={},
        title="Known plates",
        description="List of plates or regexes to specially track or alert on.",
    )
    enhancement: int = Field(
        default=0,
        title="Enhancement level",
        description="Enhancement level (0-10) to apply to plate crops prior to OCR; higher values may not always improve results, levels above 5 may only work with night time plates and should be used with caution.",
        ge=0,
        le=10,
    )
    debug_save_plates: bool = Field(
        default=False,
        title="Save debug plates",
        description="Save plate crop images for debugging LPR performance.",
    )
    device: str | None = Field(
        default=None,
        title="Device",
        description="This is an override, to target a specific device. See https://onnxruntime.ai/docs/execution-providers/ for more information",
    )
    replace_rules: list[ReplaceRule] = Field(
        default_factory=list,
        title="Replacement rules",
        description="Regex replacement rules used to normalize detected plate strings before matching.",
    )


class CameraLicensePlateRecognitionConfig(FrigateBaseModel):
    enabled: bool = Field(
        default=False,
        title="Enable LPR",
        description="Enable or disable LPR on this camera.",
    )
    expire_time: int = Field(
        default=3,
        title="Expire seconds",
        description="Time in seconds after which an unseen plate is expired from the tracker (for dedicated LPR cameras only).",
        gt=0,
    )
    min_area: int = Field(
        default=1000,
        title="Minimum plate area",
        description="Minimum plate area (pixels) required to attempt recognition.",
    )
    enhancement: int = Field(
        default=0,
        title="Enhancement level",
        description="Enhancement level (0-10) to apply to plate crops prior to OCR; higher values may not always improve results, levels above 5 may only work with night time plates and should be used with caution.",
        ge=0,
        le=10,
    )

    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class CameraAudioTranscriptionConfig(FrigateBaseModel):
    enabled: bool = Field(
        default=False,
        title="Enable transcription",
        description="Enable or disable manually triggered audio event transcription.",
    )
    enabled_in_config: bool | None = Field(
        default=None, title="Original transcription state"
    )
    live_enabled: bool | None = Field(
        default=False,
        title="Live transcription",
        description="Enable streaming live transcription for audio as it is received.",
    )

    model_config = ConfigDict(extra="forbid", protected_namespaces=())
