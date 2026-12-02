import type { FieldProps, RJSFSchema } from "@rjsf/utils";
import cloneDeep from "lodash/cloneDeep";
import set from "lodash/set";
import {
  BirdHailoOptions,
  FaceHailoAdvanced,
  DEFAULT_HAILO_SOCKET,
} from "@/components/settings/HailoEnrichmentOptions";
import type { HailoBirdConfig } from "@/types/frigateConfig";

function updatedSection(
  props: FieldProps,
  value: unknown,
  path: (string | number)[],
) {
  const relative = path.slice(props.fieldPathId.path.length);
  return relative.length
    ? set(cloneDeep(props.formData ?? {}), relative, value)
    : value;
}

// Keep all native fields and the normal RJSF validation/save behavior.
export function SharedHailoFaceField(props: FieldProps) {
  const { SchemaField } = props.registry.fields;
  const data = props.formData ?? {};
  const uiSchema = {
    ...props.uiSchema,
    "ui:field": undefined,
    hailo: { "ui:field": "SharedHailoFaceAdvancedField" },
    device:
      data.model_size === "hailo"
        ? { "ui:widget": "hidden" }
        : props.uiSchema?.device,
  };
  return (
    <SchemaField
      {...props}
      uiSchema={uiSchema}
      registry={{
        ...props.registry,
        formContext: {
          ...props.registry.formContext,
          hailoFaceSelected: data.model_size === "hailo",
        },
      }}
      onChange={(next, path) => {
        const section = updatedSection(props, next, path);
        const value = {
          ...section,
          hailo:
            section.model_size === "hailo"
              ? (section.hailo ?? { endpoint: DEFAULT_HAILO_SOCKET })
              : null,
        };
        props.onChange(value, props.fieldPathId.path);
      }}
    />
  );
}

export function SharedHailoFaceAdvancedField(props: FieldProps) {
  if (!props.registry.formContext.hailoFaceSelected) return null;
  return (
    <FaceHailoAdvanced
      endpoint={props.formData?.endpoint ?? DEFAULT_HAILO_SOCKET}
      disabled={props.disabled || props.readonly}
      onChange={(endpoint) =>
        props.onChange({ endpoint }, props.fieldPathId.path)
      }
    />
  );
}

export function SharedHailoBirdField(props: FieldProps) {
  const { SchemaField } = props.registry.fields;
  const data = props.formData ?? {};
  const properties = { ...props.schema.properties };
  delete properties.hailo;
  const schema: RJSFSchema = {
    ...props.schema,
    properties,
    required: props.schema.required?.filter((key) => key !== "hailo"),
  };
  const uiSchema = {
    ...props.uiSchema,
    "ui:field": undefined,
    "ui:order": ["enabled", "threshold", "background_index", "*"],
  };
  return (
    <div className="space-y-4">
      <SchemaField
        {...props}
        schema={schema}
        uiSchema={uiSchema}
        onChange={(next, path) =>
          props.onChange(
            updatedSection(props, next, path),
            props.fieldPathId.path,
          )
        }
      />
      <BirdHailoOptions
        enabled={data.enabled === true}
        value={(data.hailo as HailoBirdConfig | null) ?? null}
        disabled={props.disabled || props.readonly}
        onChange={(hailo) =>
          props.onChange({ ...data, hailo }, props.fieldPathId.path)
        }
      />
    </div>
  );
}
