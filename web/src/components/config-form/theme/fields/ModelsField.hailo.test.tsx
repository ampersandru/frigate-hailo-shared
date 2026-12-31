import { act, useState, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import Form from "@rjsf/core";
import validator from "@rjsf/validator-ajv8";
import { ModelsField } from "./ModelsField";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));
vi.mock("swr", () => ({ default: () => ({ data: [] }) }));
vi.mock("./HardwarePicker", () => ({
  HardwarePicker: ({ onChange }: { onChange: (devices: string[]) => void }) => (
    <>
      <button type="button" onClick={() => onChange(["cpu"])}>
        CPU
      </button>
      <button type="button" onClick={() => onChange(["hailo:PCIe"])}>
        Hailo
      </button>
    </>
  ),
}));
vi.mock("./ModelSourcePicker", () => ({
  // Frigate+ does not render the custom-model field slot.
  ModelSourcePicker: ({
    path,
    customFields,
  }: {
    path: string;
    customFields: ReactNode;
  }) => (
    <div>{path.startsWith("plus://") ? "Frigate+ selected" : customFields}</div>
  ),
}));
let container: HTMLDivElement;
let root: Root;
let current: {
  models: { devices: string[]; hailo?: { async_mode: boolean } }[];
};
beforeEach(() => {
  (
    globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }
  ).IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});
afterEach(() => {
  act(() => root.unmount());
  container.remove();
});
function Harness({ path }: { path: string }) {
  const [data, setData] = useState({
    models: [
      {
        scene: "default",
        path,
        devices: ["hailo:PCIe"],
        hailo: { async_mode: true },
      },
    ],
  });
  current = data;
  return (
    <Form
      schema={{
        type: "object",
        properties: {
          models: {
            type: "array",
            items: {
              type: "object",
              properties: {
                scene: { type: "string" },
                path: { type: "string" },
                devices: { type: "array", items: { type: "string" } },
                hailo: {
                  type: "object",
                  title: "Hailo scheduling",
                  properties: {
                    async_mode: { type: "boolean", title: "Async mode" },
                  },
                },
              },
            },
          },
        },
      }}
      validator={validator}
      formData={data}
      fields={{ ModelsField }}
      uiSchema={{ models: { "ui:field": "ModelsField" } }}
      onChange={(event) => setData(event.formData)}
    />
  );
}
it.each(["/config/object.hef", "plus://test-model-id"])(
  "keeps scheduling outside source-specific fields for %s",
  async (path) => {
    await act(async () => root.render(<Harness path={path} />));
    expect(container.textContent).toContain("Hailo scheduling");
    expect(current.models[0].hailo?.async_mode).toBe(true);
    const button = (label: string) =>
      [...container.querySelectorAll("button")].find(
        (item) => item.textContent === label,
      )!;
    await act(async () => button("CPU").click());
    expect(current.models[0].hailo).toBeUndefined();
    expect(container.textContent).not.toContain("Hailo scheduling");
    await act(async () => button("Hailo").click());
    expect(current.models[0].hailo?.async_mode).toBe(false);
    expect(container.textContent).toContain("Hailo scheduling");
  },
);
