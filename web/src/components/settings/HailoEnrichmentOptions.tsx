import { useId } from "react";
import { useTranslation } from "react-i18next";
import useSWR from "swr";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
} from "@/components/ui/select";
import { SharedHailoStats } from "@/types/hailo";
import { FaceModelSize, HailoBirdConfig } from "@/types/frigateConfig";
import SharedHailoPanel from "./SharedHailoPanel";

export const DEFAULT_HAILO_SOCKET = "/run/hailo-shared/worker.sock";

export function FaceModelOptions({
  value,
  endpoint,
  onChange,
  disabled = false,
}: {
  value: FaceModelSize;
  endpoint: string;
  onChange: (size: FaceModelSize, endpoint: string) => void;
  disabled?: boolean;
}) {
  const { t } = useTranslation("views/hailo");
  const id = useId();
  return (
    <div className="space-y-3">
      <Label htmlFor={`${id}-model`}>{t("faceModel")}</Label>
      <Select
        value={value}
        onValueChange={(size) => onChange(size as FaceModelSize, endpoint)}
        disabled={disabled}
      >
        <SelectTrigger id={`${id}-model`} className="w-40">
          {t(`faceSizes.${value}`)}
        </SelectTrigger>
        <SelectContent>
          {(["small", "large", "hailo"] as const).map((size) => (
            <SelectItem key={size} value={size}>
              {t(`faceSizes.${size}`)}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {value === "hailo" && (
        <FaceHailoAdvanced
          endpoint={endpoint}
          onChange={(next) => onChange(value, next)}
          disabled={disabled}
        />
      )}
    </div>
  );
}

export function FaceHailoAdvanced({
  endpoint,
  onChange,
  disabled = false,
}: {
  endpoint: string;
  onChange: (endpoint: string) => void;
  disabled?: boolean;
}) {
  const { t } = useTranslation("views/hailo");
  const id = useId();
  return (
    <fieldset
      className="space-y-3 rounded-lg border border-secondary p-4"
      aria-label={t("advancedFace")}
    >
      <legend className="px-1 text-sm font-medium">{t("advancedFace")}</legend>
      <Label htmlFor={`${id}-socket`}>{t("socket")}</Label>
      <Input
        id={`${id}-socket`}
        value={endpoint}
        onChange={(event) => onChange(event.target.value)}
        disabled={disabled}
      />
      <p className="text-sm text-muted-foreground">{t("faceManifestHelp")}</p>
      <SharedHailoPanel controls />
    </fieldset>
  );
}

export function BirdHailoOptions({
  enabled,
  value,
  onChange,
  disabled = false,
}: {
  enabled: boolean;
  value: HailoBirdConfig | null;
  onChange: (value: HailoBirdConfig | null) => void;
  disabled?: boolean;
}) {
  const { t } = useTranslation("views/hailo");
  const id = useId();
  const { data } = useSWR<SharedHailoStats>("hailo/shared", {
    refreshInterval: 5000,
    shouldRetryOnError: false,
  });
  if (!enabled) return null;
  const changeModel = (key: string) => {
    if (!value) return;
    const model = data?.models?.[key];
    onChange({
      ...value,
      model: key,
      sha256: model?.kind === "tensor" ? model.sha256 : "",
    });
  };
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-3">
        <Switch
          id={`${id}-enabled`}
          checked={value !== null}
          disabled={disabled}
          onCheckedChange={(checked) => {
            const model = data?.models?.bird_species;
            onChange(
              checked
                ? {
                    endpoint: DEFAULT_HAILO_SOCKET,
                    model: "bird_species",
                    sha256: model?.kind === "tensor" ? model.sha256 : "",
                    input_layout: "nhwc",
                  }
                : null,
            );
          }}
        />
        <Label htmlFor={`${id}-enabled`}>{t("useHailoBird")}</Label>
      </div>
      {value !== null && (
        <fieldset
          className="space-y-3 rounded-lg border border-secondary p-4"
          aria-label={t("advancedBird")}
        >
          <legend className="px-1 text-sm font-medium">
            {t("advancedBird")}
          </legend>
          <Label htmlFor={`${id}-socket`}>{t("socket")}</Label>
          <Input
            id={`${id}-socket`}
            value={value.endpoint}
            disabled={disabled}
            onChange={(event) =>
              onChange({ ...value, endpoint: event.target.value })
            }
          />
          <Label htmlFor={`${id}-key`}>{t("modelKey")}</Label>
          <Input
            id={`${id}-key`}
            list={`${id}-models`}
            value={value.model}
            disabled={disabled}
            onChange={(event) => changeModel(event.target.value)}
          />
          <datalist id={`${id}-models`}>
            {Object.entries(data?.models ?? {})
              .filter(([, model]) => model.kind === "tensor")
              .map(([key]) => (
                <option key={key} value={key} />
              ))}
          </datalist>
          <Label htmlFor={`${id}-sha`}>{t("modelSha")}</Label>
          <Input
            id={`${id}-sha`}
            value={value.sha256}
            disabled={disabled}
            onChange={(event) =>
              onChange({
                ...value,
                sha256: event.target.value.trim().toLowerCase(),
              })
            }
            aria-invalid={!/^[a-f0-9]{64}$/.test(value.sha256)}
          />
          {!/^[a-f0-9]{64}$/.test(value.sha256) && (
            <p className="text-sm text-destructive" role="alert">
              {t("shaRequired")}
            </p>
          )}
          <p className="text-sm text-muted-foreground">
            {t("birdManifestHelp")}
          </p>
        </fieldset>
      )}
    </div>
  );
}
