import { useId } from "react";
import { useTranslation } from "react-i18next";
import type { FieldProps, RJSFSchema } from "@rjsf/utils";
import cloneDeep from "lodash/cloneDeep";
import set from "lodash/set";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { HailoBirdConfig, HailoFaceConfig } from "@/types/frigateConfig";

import {
  DEFAULT_FACE_MODELS,
  DEFAULT_BIRD_MODEL,
  FACE_ENCODER_PATHS,
} from "@/utils/hailoModels";

function sectionChange(
  props: FieldProps,
  value: unknown,
  path: (string | number)[],
) {
  const relative = path.slice(props.fieldPathId.path.length);
  return relative.length
    ? set(cloneDeep(props.formData ?? {}), relative, value)
    : value;
}

function withoutHailo(schema: RJSFSchema): RJSFSchema {
  const properties = { ...schema.properties };
  delete properties.hailo;
  return {
    ...schema,
    properties,
    required: schema.required?.filter((key) => key !== "hailo"),
  };
}

export function HailoFacePaths({
  value,
  onChange,
  disabled,
}: {
  value: HailoFaceConfig;
  onChange: (value: HailoFaceConfig) => void;
  disabled?: boolean;
}) {
  const { t } = useTranslation("views/settings");
  const id = useId();
  return (
    <div className="space-y-3">
      <p className="text-sm text-muted-foreground">
        {t("hailoMps.serviceHelp")}
      </p>
      <Label htmlFor={`${id}-encoder-type`}>{t("hailoMps.encoderModel")}</Label>
      <Select
        value={value.recognition_model_type ?? "arcface_r100"}
        disabled={disabled}
        onValueChange={(model: keyof typeof FACE_ENCODER_PATHS) =>
          onChange({
            ...value,
            recognition_model_type: model,
            recognition_model: FACE_ENCODER_PATHS[model],
          })
        }
      >
        <SelectTrigger id={`${id}-encoder-type`}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="arcface_r100">
            {t("hailoMps.arcfaceR100")}
          </SelectItem>
          <SelectItem value="arcface_r50">
            {t("hailoMps.arcfaceR50")}
          </SelectItem>
          <SelectItem value="arcface_mobilefacenet">
            {t("hailoMps.mobileFaceNet")}
          </SelectItem>
        </SelectContent>
      </Select>
      <p className="text-sm text-muted-foreground">
        {t("hailoMps.encoderHelp")}
      </p>
      <details className="rounded-lg border border-secondary p-3">
        <summary className="cursor-pointer text-sm font-medium">
          {t("hailoMps.advancedModels")}
        </summary>
        <div className="mt-3 space-y-3">
          <Label htmlFor={`${id}-detector`}>{t("hailoMps.faceDetector")}</Label>
          <p className="text-sm text-muted-foreground">
            {t("hailoMps.faceDetectorHelp")}
          </p>
          <Input
            id={`${id}-detector`}
            value={value.detection_model}
            disabled={disabled}
            onChange={(event) =>
              onChange({ ...value, detection_model: event.target.value })
            }
          />
          <Label htmlFor={`${id}-encoder`}>{t("hailoMps.faceEncoder")}</Label>
          <Input
            id={`${id}-encoder`}
            value={value.recognition_model}
            disabled={disabled}
            onChange={(event) =>
              onChange({ ...value, recognition_model: event.target.value })
            }
          />
        </div>
      </details>
    </div>
  );
}

export function HailoFaceField(props: FieldProps) {
  const { SchemaField } = props.registry.fields;
  const data = props.formData ?? {};
  const selected = data.model_size === "hailo";
  return (
    <div className="space-y-4">
      <SchemaField
        {...props}
        schema={withoutHailo(props.schema)}
        uiSchema={{
          ...props.uiSchema,
          "ui:field": undefined,
          device: selected ? { "ui:widget": "hidden" } : props.uiSchema?.device,
        }}
        onChange={(next, path) => {
          const section = sectionChange(props, next, path);
          props.onChange(
            {
              ...section,
              hailo:
                section.model_size === "hailo"
                  ? (section.hailo ?? data.hailo ?? { ...DEFAULT_FACE_MODELS })
                  : null,
            },
            props.fieldPathId.path,
          );
        }}
      />
      {selected && (
        <HailoFacePaths
          value={data.hailo ?? DEFAULT_FACE_MODELS}
          disabled={props.disabled || props.readonly}
          onChange={(hailo) =>
            props.onChange({ ...data, hailo }, props.fieldPathId.path)
          }
        />
      )}
    </div>
  );
}

export function HailoBirdOptions({
  enabled,
  value,
  onChange,
  disabled,
}: {
  enabled: boolean;
  value: HailoBirdConfig | null;
  onChange: (value: HailoBirdConfig | null) => void;
  disabled?: boolean;
}) {
  const { t } = useTranslation("views/settings");
  const id = useId();
  if (!enabled) return null;
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-3">
        <Switch
          id={`${id}-hailo`}
          checked={value !== null}
          disabled={disabled}
          onCheckedChange={(checked) =>
            onChange(checked ? { ...DEFAULT_BIRD_MODEL } : null)
          }
        />
        <Label htmlFor={`${id}-hailo`}>{t("hailoMps.useForBird")}</Label>
      </div>
      {value && (
        <>
          <p className="text-sm text-muted-foreground">
            {t("hailoMps.birdDownloadHelp")}
          </p>
          <p className="text-sm text-muted-foreground">
            {t("hailoMps.serviceHelp")}
          </p>
          <details className="rounded-lg border border-secondary p-3">
            <summary className="cursor-pointer text-sm font-medium">
              {t("hailoMps.advancedModels")}
            </summary>
            <div className="mt-3 space-y-3">
              <Label htmlFor={`${id}-model`}>{t("hailoMps.birdModel")}</Label>
              <Input
                id={`${id}-model`}
                value={value.model}
                disabled={disabled}
                onChange={(event) =>
                  onChange({ ...value, model: event.target.value })
                }
              />
              <Label htmlFor={`${id}-labels`}>{t("hailoMps.labels")}</Label>
              <Input
                id={`${id}-labels`}
                value={value.labelmap}
                disabled={disabled}
                onChange={(event) =>
                  onChange({ ...value, labelmap: event.target.value })
                }
              />
              <Label htmlFor={`${id}-output`}>{t("hailoMps.output")}</Label>
              <Select
                value={value.output_kind}
                disabled={disabled}
                onValueChange={(output_kind: "logits" | "probabilities") =>
                  onChange({ ...value, output_kind })
                }
              >
                <SelectTrigger id={`${id}-output`}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="logits">{t("hailoMps.logits")}</SelectItem>
                  <SelectItem value="probabilities">
                    {t("hailoMps.probabilities")}
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>
          </details>
        </>
      )}
    </div>
  );
}

export function HailoBirdField(props: FieldProps) {
  const { SchemaField } = props.registry.fields;
  const data = props.formData ?? {};
  return (
    <div className="space-y-4">
      <SchemaField
        {...props}
        schema={withoutHailo(props.schema)}
        uiSchema={{ ...props.uiSchema, "ui:field": undefined }}
        onChange={(next, path) =>
          props.onChange(
            sectionChange(props, next, path),
            props.fieldPathId.path,
          )
        }
      />
      <HailoBirdOptions
        enabled={data.enabled === true}
        value={data.hailo ?? null}
        disabled={props.disabled || props.readonly}
        onChange={(hailo) =>
          props.onChange({ ...data, hailo }, props.fieldPathId.path)
        }
      />
    </div>
  );
}
