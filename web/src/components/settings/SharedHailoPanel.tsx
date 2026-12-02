import { useEffect, useState } from "react";
import useSWR from "swr";
import axios from "axios";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { FrigateConfig } from "@/types/frigateConfig";
import { SharedHailoStats } from "@/types/hailo";

export default function SharedHailoPanel({
  controls = false,
}: {
  controls?: boolean;
}) {
  const { t } = useTranslation("views/hailo");
  const { data: config } = useSWR<FrigateConfig>("config");
  const { data, error, mutate } = useSWR<SharedHailoStats>("hailo/shared", {
    refreshInterval: 5000,
    shouldRetryOnError: false,
  });
  const [desired, setDesired] = useState(true);
  const [saving, setSaving] = useState(false);
  const faceModelsEnabled = data?.face_models_enabled;
  useEffect(() => {
    if (faceModelsEnabled !== undefined) setDesired(faceModelsEnabled);
  }, [faceModelsEnabled]);
  const configured =
    Object.values(config?.detectors ?? {}).some(
      (detector) => detector.type === "hailo_shared",
    ) || !!config?.face_recognition.hailo;
  if (!controls && !configured && !data?.online) return null;
  const activeFace =
    config?.face_recognition.enabled && !!config.face_recognition.hailo;
  const online = !!data?.online && !error;
  const stale = !data?.sampled_at || Date.now() / 1000 - data.sampled_at > 15;
  const number = (value: number | null | undefined, suffix: string) =>
    value == null ? t("unavailable") : `${value.toFixed(1)} ${suffix}`;
  const apply = async () => {
    setSaving(true);
    try {
      await axios.put("hailo/shared/models", { face_models_enabled: desired });
      toast.success(t("restartRequested"));
      await mutate();
    } catch (failure) {
      const message = axios.isAxiosError(failure)
        ? failure.response?.data?.message
        : undefined;
      toast.error(message || t("saveFailed"));
    } finally {
      setSaving(false);
    }
  };
  return (
    <section className="my-4 space-y-4 rounded-lg bg-background_alt p-4">
      <div className="flex items-center justify-between gap-4">
        <h3 className="font-medium">{t("title")}</h3>
        <span className={online ? "text-success" : "text-muted-foreground"}>
          {online ? t("online") : t("offline")}
        </span>
      </div>
      <p className="text-sm text-muted-foreground">{t("scope")}</p>
      {online && (
        <>
          {stale && (
            <p className="text-sm text-muted-foreground">{t("stale")}</p>
          )}
          <div className="grid gap-3 sm:grid-cols-2">
            {data.devices.map((device) => (
              <div key={device.id} className="space-y-1 text-sm">
                <div className="font-medium">{device.board || device.id}</div>
                <div>
                  {t("temperature")} {number(device.temperature, "°C")}
                </div>
                <div>
                  {t("temperature2")} {number(device.temperature_ts1, "°C")}
                </div>
                <div>
                  {t("corePower")} {number(device.core_power_w, "W")}
                </div>
                <div>
                  {t("firmware")} {device.firmware || t("unavailable")}
                </div>
              </div>
            ))}
          </div>
          {!data.devices.length && (
            <p className="text-sm">{t("sensorsUnavailable")}</p>
          )}
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr>
                  <th className="py-2">{t("model")}</th>
                  <th>{t("loaded")}</th>
                  <th>{t("completed")}</th>
                  <th>{t("rate")}</th>
                  <th>{t("latency")}</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.models).map(([kind, model]) => (
                  <tr key={kind}>
                    <td className="py-2">
                      <div>
                        {["object", "scrfd", "embedding"].includes(kind)
                          ? t(`models.${kind}`)
                          : t("extraModel", { name: kind })}
                      </div>
                      <div className="text-xs text-muted-foreground">
                        {model.file}
                      </div>
                      {model.plus_id && (
                        <div className="text-xs text-muted-foreground">
                          {t("plusModel", { id: model.plus_id })}
                        </div>
                      )}
                    </td>
                    <td>{model.loaded ? t("yes") : t("no")}</td>
                    <td>{model.completed.toLocaleString()}</td>
                    <td>{number(model.calls_per_second, "")}</td>
                    <td>{number(model.last_inference_ms, "ms")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-muted-foreground">{t("latencyHelp")}</p>
          <p className="text-xs text-muted-foreground">
            {t("runtime")} {data.runtime_version || t("unavailable")} ·{" "}
            {t("uptime")} {number(data.uptime_seconds, "s")}
          </p>
          <p className="text-xs text-muted-foreground">
            {t("workerCpu")} {number(data.worker?.cpu_percent, "%")} ·{" "}
            {t("workerMemory")} {number(data.worker?.rss_mb, "MB")}
          </p>
        </>
      )}
      {controls && (
        <div className="space-y-3 border-t border-secondary pt-4">
          <div className="flex items-center gap-3">
            <Switch
              id="hailo-face-models-loaded"
              checked={desired}
              disabled={
                !online || saving || activeFace || data?.restart_pending
              }
              onCheckedChange={setDesired}
            />
            <Label htmlFor="hailo-face-models-loaded">
              {t("loadFaceModels")}
            </Label>
          </div>
          <p className="text-sm text-muted-foreground">
            {activeFace ? t("activeFaceHelp") : t("loadHelp")}
          </p>
          <p className="text-sm text-muted-foreground">{t("restartHelp")}</p>
          <p className="text-sm text-muted-foreground">{t("plusHelp")}</p>
          <Button
            disabled={
              !online ||
              saving ||
              data?.restart_pending ||
              desired === data?.face_models_enabled
            }
            onClick={apply}
          >
            {t("apply")}
          </Button>
        </div>
      )}
    </section>
  );
}
