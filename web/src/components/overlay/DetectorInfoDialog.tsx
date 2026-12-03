import { useState } from "react";
import useSWR from "swr";
import { useTranslation } from "react-i18next";
import copy from "copy-to-clipboard";
import type { FrigateStats } from "@/types/stats";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

export default function DetectorInfoDialog({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const { t } = useTranslation("views/system");
  const [copied, setCopied] = useState(false);
  const { data, error, isLoading } = useSWR<FrigateStats>(
    open ? "stats" : null,
    {
      refreshInterval: open ? 5000 : 0,
    },
  );
  const info = data?.hailo_mps;
  const unavailable = t("detectorInfo.unavailable");
  const value = (number: number | null | undefined, suffix = "") =>
    number == null ? unavailable : `${number.toLocaleString()}${suffix}`;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-5xl">
        <DialogHeader>
          <DialogTitle>{t("detectorInfo.title")}</DialogTitle>
          <DialogDescription>{t("detectorInfo.description")}</DialogDescription>
        </DialogHeader>
        <div className="scrollbar-container max-h-[70vh] space-y-5 overflow-y-auto">
          {error ? (
            <p role="alert">{t("detectorInfo.error")}</p>
          ) : isLoading ? (
            <p role="status">{t("detectorInfo.loading")}</p>
          ) : (
            <>
              <div className="space-y-1">
                <h3 className="font-medium">{t("detectorInfo.service")}</h3>
                {info?.connection?.mode === "tcp" && (
                  <>
                    <p>
                      {t("detectorInfo.externalAddress")}:{" "}
                      {info.connection.address ?? unavailable}
                    </p>
                    <p>
                      {info.connection.reachable
                        ? t("detectorInfo.tcpReachable")
                        : t("detectorInfo.tcpUnreachable")}
                    </p>
                    <p className="text-xs text-muted-foreground">
                      {t("detectorInfo.externalNote")}
                    </p>
                  </>
                )}
                <p>
                  {t("detectorInfo.revision")}:{" "}
                  {info?.build?.source_revision ?? unavailable}
                </p>
                {info?.build?.build_notes && (
                  <p>
                    {t("detectorInfo.buildNotes")}: {info.build.build_notes}
                  </p>
                )}
                <p>
                  {info?.service
                    ? t("detectorInfo.running", { pid: info.service.pid })
                    : t("detectorInfo.notObserved")}
                </p>
                <p>
                  {t("detectorInfo.runtime")}:{" "}
                  {info?.runtime_version ?? unavailable}
                </p>
                <p>
                  {t("detectorInfo.uptime")}:{" "}
                  {value(info?.service?.uptime_seconds, " s")}
                </p>
                <p>
                  {t("detectorInfo.memory")}:{" "}
                  {value(info?.service?.memory_mb, " MB")}
                </p>
                <p>
                  {t("detectorInfo.cpu")}:{" "}
                  {info?.service?.cpu == null
                    ? unavailable
                    : `${info.service.cpu}%`}
                </p>
              </div>
              {info?.devices?.length ? (
                info.devices.map((device) => (
                  <div key={device.name} className="space-y-1">
                    <h3 className="font-medium">
                      {device.architecture} ({device.name})
                    </h3>
                    <p>
                      {t("detectorInfo.temperature")}:{" "}
                      {value(device.temperature, " °C")}
                    </p>
                    <p>
                      {t("detectorInfo.secondTemperature")}:{" "}
                      {value(device.temperature_second, " °C")}
                    </p>
                    <p>
                      {t("detectorInfo.power")}:{" "}
                      {value(device.core_power_w, " W")}
                    </p>
                    <p>
                      {t("detectorInfo.firmware")}:{" "}
                      {device.firmware || unavailable}
                    </p>
                  </div>
                ))
              ) : (
                <p>{t("detectorInfo.noSensors")}</p>
              )}
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead>
                    <tr>
                      {[
                        "model",
                        "client",
                        "loaded",
                        "completed",
                        "rate",
                        "lastCall",
                        "errors",
                      ].map((key) => (
                        <th key={key} className="p-2">
                          {t(`detectorInfo.${key}`)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {info?.models?.map((model) => (
                      <tr
                        key={model.client_id}
                        className="border-t border-secondary"
                      >
                        <td className="p-2">
                          <div>
                            {t(`detectorInfo.kinds.${model.kind}`, {
                              defaultValue: model.kind,
                            })}
                          </div>
                          <div className="text-xs text-muted-foreground">
                            {model.model}
                          </div>
                        </td>
                        <td className="p-2">{model.pid}</td>
                        <td className="p-2">
                          {model.loaded
                            ? t("detectorInfo.yes")
                            : t("detectorInfo.no")}
                        </td>
                        <td className="p-2">{value(model.completed)}</td>
                        <td className="p-2">{value(model.calls_per_second)}</td>
                        <td className="p-2">
                          {value(model.last_call_ms, " ms")}
                        </td>
                        <td className="p-2">{value(model.errors)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {!info?.models?.length && (
                  <p className="p-2">{t("detectorInfo.noModels")}</p>
                )}
              </div>
              <p className="text-xs text-muted-foreground">
                {t("detectorInfo.timingNote")}
              </p>
              <p className="text-xs text-muted-foreground">
                {t("detectorInfo.scopeNote")}
              </p>
              <section className="space-y-2">
                <h3 className="font-medium">{t("detectorInfo.faceTiming")}</h3>
                <p>
                  {t("detectorInfo.faceOperation")}:{" "}
                  {value(data?.embeddings?.face_recognition_speed, " ms")}
                </p>
                <p>
                  {t("detectorInfo.imageOperation")}:{" "}
                  {value(data?.embeddings?.image_embedding_speed, " ms")}
                </p>
                {info?.face_pipeline?.map((pipeline) => (
                  <div key={pipeline.client_id} className="space-y-1">
                    <p>
                      {t("detectorInfo.client")}: {pipeline.pid}
                    </p>
                    {Object.entries(pipeline.details).map(([name, stage]) => (
                      <p key={name}>
                        {t(`detectorInfo.stages.${name}`, {
                          defaultValue: name,
                        })}
                        :{" "}
                        {name === "gallery"
                          ? t("detectorInfo.galleryStatus", {
                              count: stage.size ?? 0,
                              status: stage.building
                                ? t("detectorInfo.building")
                                : t("detectorInfo.idle"),
                            })
                          : value(stage.last_ms, " ms")}
                      </p>
                    ))}
                  </div>
                ))}
                <p className="text-xs text-muted-foreground">
                  {t("detectorInfo.faceTimingNote")}
                </p>
                {info?.face_settings && (
                  <details>
                    <summary className="cursor-pointer">
                      {t("detectorInfo.faceSettings")}
                    </summary>
                    <pre className="mt-2 text-xs">
                      {JSON.stringify(info.face_settings, null, 2)}
                    </pre>
                  </details>
                )}
              </section>
              <h3 className="font-medium">{t("detectorInfo.detectors")}</h3>
              {Object.entries(data?.detectors ?? {}).map(([name, detector]) => (
                <p key={name}>
                  {name}: {value(detector.inference_speed, " ms")} · PID{" "}
                  {detector.pid} · {value(detector.temperature, " °C")}
                </p>
              ))}
            </>
          )}
        </div>
        <DialogFooter>
          <Button
            variant="secondary"
            disabled={!data}
            onClick={() => {
              const success = copy(
                JSON.stringify(
                  { hailo_mps: info, detectors: data?.detectors },
                  null,
                  2,
                ),
              );
              setCopied(success);
            }}
          >
            {copied ? t("detectorInfo.copied") : t("detectorInfo.copy")}
          </Button>
          <Button onClick={() => onOpenChange(false)}>
            {t("button.close", { ns: "common" })}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
