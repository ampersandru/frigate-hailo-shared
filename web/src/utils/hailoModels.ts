import type {
  HailoBirdConfig,
  HailoFaceConfig,
  HailoLPRConfig,
} from "@/types/frigateConfig";

export const DEFAULT_LPR_MODELS: HailoLPRConfig = {
  detection_model: "/config/model_cache/hailo/lpr_text.hef",
  recognition_model:
    "/config/model_cache/hailo/paddle_ocr_v6_small_recognition.hef",
  character_dict: "/config/model_cache/hailo/ppocrv6_char_dict.npz",
  recognition_output: "logits",
  plate_model: null,
};

export const DEFAULT_FACE_MODELS: HailoFaceConfig = {
  detection_model: "/config/model_cache/hailo/scrfd_2.5g-v2.15.hef",
  recognition_model: "/config/model_cache/hailo/arcface-dfc331.hef",
};

export const DEFAULT_BIRD_MODEL: HailoBirdConfig = {
  model: "/config/model_cache/hailo/bird_species.hef",
  labelmap: "/config/model_cache/bird/birdmap.txt",
  output_kind: "logits",
};
