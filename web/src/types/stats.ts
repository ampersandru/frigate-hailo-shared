export interface FrigateStats {
  hailo_mps?: HailoMpsStats;
  cameras: { [camera_name: string]: CameraStats };
  cpu_usages: { [pid: string]: CpuStats };
  detectors: { [detectorKey: string]: DetectorStats };
  embeddings?: EmbeddingsStats;
  gpu_usages?: { [gpuKey: string]: GpuStats };
  npu_usages?: { [npuKey: string]: NpuStats };
  processes: { [processKey: string]: ExtraProcessStats };
  service: ServiceStats;
  camera_fps: number;
  process_fps: number;
  skipped_fps: number;
  detection_fps: number;
}

export type HailoMpsStats = {
  recovery?: {
    client_id: string;
    model: string;
    pid: number;
    details: {
      model_kind: string;
      state: string;
      starts: number;
      retry_at: number | null;
      recent_failures: { reason: string; timestamp: number }[];
    };
  }[];
  detector_settings?: Record<
    string,
    {
      async_mode: boolean;
      batch_size: number;
      max_in_flight: number;
      parallel_regions: number;
      multi_process_service: boolean;
    }
  >;
  connection?: {
    mode: "local" | "tcp";
    address: string | null;
    reachable: boolean | null;
  };
  build?: {
    source_revision: string;
    build_notes?: string;
    source_sha256?: Record<string, string>;
  };
  face_settings?: Record<string, number | boolean>;
  face_pipeline?: {
    client_id: string;
    pid: number;
    details: Record<
      string,
      { last_ms?: number; count?: number; size?: number; building?: boolean }
    >;
  }[];
  runtime_version: string | null;
  service: {
    pid: number;
    uptime_seconds: number;
    memory_mb: number | null;
    cpu?: string | null;
  } | null;
  devices: {
    name: string;
    architecture: string;
    firmware: string;
    temperature: number | null;
    temperature_second: number | null;
    sampled_at: number;
    core_power_w: number | null;
  }[];
  models: {
    client_id: string;
    pid: number;
    kind: string;
    model: string;
    loaded: boolean;
    completed: number;
    errors: number;
    last_call_ms: number | null;
    calls_per_second: number;
    snapshot_age_seconds: number;
    details?: {
      async_mode?: boolean;
      batch_size?: number;
      max_in_flight?: number;
      requested_batch_size?: number;
      requested_max_in_flight?: number;
    };
    latency_sample?: {
      count: number;
      p50_ms: number | null;
      p95_ms: number | null;
    };
  }[];
};

export type CameraStats = {
  audio_dBFPS: number;
  audio_rms: number;
  camera_fps: number;
  capture_pid: number;
  detection_enabled: number;
  detection_fps: number;
  ffmpeg_pid: number;
  pid: number;
  process_fps: number;
  skipped_fps: number;
  skipped_pct: number;
  connection_quality: "excellent" | "fair" | "poor" | "unusable";
  expected_fps: number;
  reconnects_last_hour: number;
  stalls_last_hour: number;
  frames_total?: number;
  skipped_total?: number;
  frames_with_regions_total?: number;
  slow_frames_total?: number;
  frames_dropped_total?: number;
  regions_missed_total?: number;
  counters_since?: number;
  ffmpeg_cpu?: string;
  capture_cpu?: string;
  detect_cpu?: string;
};

export type CpuStats = {
  cmdline: string;
  cpu: string;
  cpu_average: string;
  mem: string;
};

export type DetectorStats = {
  timeouts_total?: number;
  late_results_total?: number;
  detection_start: number;
  inference_speed: number;
  pid: number;
  temperature?: number;
  cpu?: string;
  mem?: string;
};

export type EmbeddingsStats = {
  image_embedding_speed: number;
  face_embedding_speed: number;
  plate_recognition_speed: number;
  text_embedding_speed: number;
  face_recognition_speed?: number;
  yolov9_plate_detection_speed?: number;
  devices?: Record<string, string>;
};

export type ExtraProcessStats = {
  pid: number;
  cpu?: string;
  mem?: string;
};

export type GpuVendor = "intel" | "amd" | "nvidia" | "rockchip" | "rpi";

export type GpuStats = {
  vendor?: GpuVendor;
  gpu: string;
  mem: string;
  enc?: string;
  dec?: string;
  compute?: string;
  pstate?: string;
  temp?: number;
  clients?: { [pid: string]: string };
};

export type NpuStats = {
  npu: number;
  mem: string;
  temp?: number;
};

export type GpuInfo = "vainfo" | "nvinfo";

export type ServiceStats = {
  last_updated: number;
  storage: { [path: string]: StorageStats };
  uptime: number;
  latest_version: string;
  version: string;
  retention_unmet: boolean;
};

export type StorageStats = {
  free: number;
  total: number;
  used: number;
  mount_type: string;
  min_shm?: number;
  shm_frame_count?: number;
};

export type StreamStorage = {
  usage: number;
  bandwidth: number | null;
};

export type CameraStorage = {
  [camera: string]: {
    bandwidth: number;
    usage: number;
    usage_percent: number;
    // absent for stream types with no segments on disk
    streams?: {
      main?: StreamStorage;
      sub?: StreamStorage;
    };
  };
};

export type ProblemSeverity = "error" | "warning" | "info";

export type PotentialProblem = {
  text: string;
  severity: ProblemSeverity;
  relevantLink?: string;
};

export type Vainfo = {
  return_code: number;
  stdout: string;
  stderr: string;
};

export type Nvinfo = {
  [key: string]: {
    name: string;
    driver: string;
    cuda_compute: string;
    vbios: string;
  };
};

export type Ffprobe = {
  return_code: number;
  stderr: string;
  stdout: {
    programs: string[];
    streams: {
      avg_frame_rate: string;
      codec_long_name: string;
      height?: number;
      width?: number;
    }[];
  };
};

export type KeyframeSeverity =
  "ok" | "warning" | "error" | "unknown" | "record_disabled";

export type KeyframeGapPattern = "fixed" | "variable";

export type KeyframeAnalysis = {
  severity: KeyframeSeverity;
  stream_index?: number;
  keyframe_count?: number;
  max_gap?: number | null;
  mean_gap?: number | null;
  min_gap?: number | null;
  pattern?: KeyframeGapPattern | null;
  duration_observed?: number | null;
  segment_time?: number;
  thresholds?: { warning: number; error: number };
};
