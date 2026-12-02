export type SharedHailoStats = {
  online: boolean;
  pid?: number;
  uptime_seconds?: number;
  runtime_version?: string | null;
  face_models_enabled: boolean;
  restart_pending?: boolean;
  sampled_at?: number | null;
  worker?: { cpu_percent?: number; rss_mb?: number };
  models: Record<
    string,
    {
      file: string;
      sha256: string;
      kind?: string | null;
      plus_id?: string | null;
      input_shape?: number[] | null;
      loaded: boolean;
      completed: number;
      calls_per_second?: number | null;
      last_inference_ms: number | null;
    }
  >;
  devices: {
    id: string;
    board?: string;
    firmware?: string;
    architecture?: string;
    temperature?: number | null;
    temperature_ts1?: number | null;
    core_power_w?: number | null;
    errors?: Record<string, string>;
  }[];
};
