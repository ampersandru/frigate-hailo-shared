import type { HailoBirdConfig, HailoFaceConfig } from "@/types/frigateConfig";

export const DEFAULT_FACE_MODELS: HailoFaceConfig = {
  detection_model: "/config/model_cache/hailo/scrfd_2.5g-v2.15.hef",
  recognition_model: "/config/model_cache/hailo/arcface-dfc331.hef",
};

export const DEFAULT_BIRD_MODEL: HailoBirdConfig = {
  model: "/config/model_cache/hailo/bird_species.hef",
  labelmap: "/config/model_cache/bird/birdmap.txt",
  output_kind: "logits",
};
