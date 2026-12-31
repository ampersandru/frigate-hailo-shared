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
              <section className="space-y-3">
                <h3 className="font-medium">
                  {t("detectorInfo.asyncSettings")}
                </h3>
                {Object.entries(info?.detector_settings ?? {}).map(
                  ([name, settings]) => (
                    <div
                      key={name}
                      className="space-y-1 rounded border border-secondary p-3"
                    >
                      <h4 className="font-medium">{name}</h4>
                      <p>
                        {t("detectorInfo.asyncEnabled")}:{" "}
                        {settings.async_mode
                          ? t("detectorInfo.yes")
                          : t("detectorInfo.no")}
                      </p>
                      <p>
                        {t("detectorInfo.requestedBatch")}:{" "}
                        {value(settings.batch_size)}
                      </p>
                      <p>
                        {t("detectorInfo.requestedOutstanding")}:{" "}
                        {value(settings.max_in_flight)}
                      </p>
                      <p>
                        {t("detectorInfo.parallelRegions")}:{" "}
                        {value(settings.parallel_regions)}
                      </p>
                      <p>
                        {t("detectorInfo.timeouts")}:{" "}
                        {value(data?.detectors?.[name]?.timeouts_total)}
                      </p>
                      <p>
                        {t("detectorInfo.lateResults")}:{" "}
                        {value(data?.detectors?.[name]?.late_results_total)}
                      </p>
                    </div>
                  ),
                )}
                {info?.models
                  ?.filter((model) => model.kind === "object")
                  .map((model) => (
                    <div
                      key={model.client_id}
                      className="space-y-1 rounded border border-secondary p-3"
                    >
                      <h4 className="font-medium">
                        {model.model} · {t("detectorInfo.client")}: {model.pid}
                      </h4>
                      <p>
                        {t("detectorInfo.effectiveBatch")}:{" "}
                        {value(model.details?.batch_size)}
                      </p>
                      <p>
                        {t("detectorInfo.effectiveOutstanding")}:{" "}
                        {value(model.details?.max_in_flight)}
                      </p>
                      <p>
                        {t("detectorInfo.rate")}:{" "}
                        {value(model.calls_per_second)}
                      </p>
                      <p>
                        {t("detectorInfo.latencySamples")}:{" "}
                        {value(model.latency_sample?.count)}
                      </p>
                      <p>
                        {t("detectorInfo.p50")}:{" "}
                        {value(model.latency_sample?.p50_ms, " ms")}
                      </p>
                      <p>
                        {t("detectorInfo.p95")}:{" "}
                        {value(model.latency_sample?.p95_ms, " ms")}
                      </p>
                    </div>
                  ))}
                <p className="text-xs text-muted-foreground">
                  {t("detectorInfo.asyncNote")}
                </p>
              </section>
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
              {!!info?.recovery?.length && (
                <section className="space-y-2">
                  <h3 className="font-medium">
                    {t("detectorInfo.recovery.title")}
                  </h3>
                  <p className="text-xs text-muted-foreground">
                    {t("detectorInfo.recovery.note")}
                  </p>
                  {info.recovery.map((row) => (
                    <div key={row.client_id} className="rounded border p-3">
                      <p>
                        {row.model} ({row.details.model_kind}) ·{" "}
                        {t(
                          `detectorInfo.recovery.states.${row.details.state}`,
                          { defaultValue: row.details.state },
                        )}
                      </p>
                      <p>
                        {t("detectorInfo.recovery.starts", {
                          count: row.details.starts,
                        })}
                      </p>
                      {row.details.retry_at != null && (
                        <p>
                          {t("detectorInfo.recovery.retry", {
                            time: new Date(
                              row.details.retry_at * 1000,
                            ).toLocaleTimeString(),
                          })}
                        </p>
                      )}
                      {row.details.recent_failures.map((failure, index) => (
                        <p
                          className="text-xs text-muted-foreground"
                          key={index}
                        >
                          {new Date(
                            failure.timestamp * 1000,
                          ).toLocaleTimeString()}
                          :{" "}
                          {t(
                            `detectorInfo.recovery.reasons.${failure.reason}`,
                            { defaultValue: failure.reason },
                          )}
                        </p>
                      ))}
                    </div>
                  ))}
                </section>
              )}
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
            onClick={async () => {
              const success = await copy(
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
