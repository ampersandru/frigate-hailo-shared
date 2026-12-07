import { act, useState } from "react";
import { createRoot, Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Form from "@rjsf/core";
import validator from "@rjsf/validator-ajv8";
import {
  HailoFaceField,
  HailoBirdField,
  HailoFacePaths,
} from "@/components/config-form/theme/fields/HailoMpsFields";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));
describe("Hailo MPS configuration forms", () => {
  let container: HTMLDivElement;
  let root: Root;
  let current: Record<string, unknown>;
  beforeEach(() => {
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
      },
    );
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
  const fields = {
    HailoFaceField,
    HailoBirdField,
  };

  it.each([
    ["arcface_r50", "hailoMps.arcfaceR50"],
    ["arcface_mobilefacenet", "hailoMps.mobileFaceNet"],
  ] as const)(
    "shows %s and retains an explicit advanced path",
    async (model, label) => {
      await act(async () =>
        root.render(
          <HailoFacePaths
            value={{
              recognition_model_type: model,
              recognition_model: "/custom/r50.hef",
              detection_model: "/custom/scrfd.hef",
            }}
            onChange={vi.fn()}
          />,
        ),
      );
      expect(
        container.querySelector('[role="combobox"]')?.textContent,
      ).toContain(label);
      expect(
        [...container.querySelectorAll<HTMLInputElement>("input")].map(
          (input) => input.value,
        ),
      ).toEqual(["/custom/scrfd.hef", "/custom/r50.hef"]);
      expect(container.textContent).toContain("hailoMps.encoderHelp");
    },
  );

  it("uses one small/large/hailo dropdown and clears Hailo settings when returning to native", async () => {
    function Harness() {
      const [data, setData] = useState({
        enabled: true,
        model_size: "small",
        hailo: null,
      });
      current = data;
      return (
        <Form
          schema={{
            type: "object",
            properties: {
              enabled: { type: "boolean" },
              model_size: { type: "string", enum: ["small", "large", "hailo"] },
              hailo: {
                anyOf: [
                  {
                    type: "object",
                    properties: {
                      detection_model: { type: "string" },
                      recognition_model: { type: "string" },
                    },
                  },
                  { type: "null" },
                ],
                default: null,
              },
            },
          }}
          validator={validator}
          formData={data}
          fields={fields}
          uiSchema={{ "ui:field": "HailoFaceField" }}
          onChange={(event) => setData(event.formData)}
        />
      );
    }
    await act(async () => root.render(<Harness />));
    expect(container.textContent).not.toContain("hailoMps.advancedModels");
    const select = container.querySelector("select")!;
    expect([...select.options].map((option) => option.text)).toContain("hailo");
    const choose = async (label: string) => {
      await act(async () => {
        select.value = [...select.options].find(
          (option) => option.text === label,
        )!.value;
        select.dispatchEvent(new Event("change", { bubbles: true }));
      });
    };
    await choose("hailo");
    expect(current.model_size).toBe("hailo");
    expect(current.hailo).toEqual({
      detection_model: "/config/model_cache/hailo/scrfd_2.5g-v2.15.hef",
      recognition_model: "/config/model_cache/hailo/arcface-dfc331.hef",
    });
    expect(container.textContent).toContain("hailoMps.advancedModels");
    await choose("large");
    expect(current.hailo).toBeNull();
    expect(container.textContent).not.toContain("hailoMps.advancedModels");
  });

  it("shows bird Hailo only when enabled and uses local paths without worker identity fields", async () => {
    function Harness() {
      const [data, setData] = useState({
        enabled: false,
        threshold: 0.9,
        hailo: null,
      });
      current = data;
      return (
        <Form
          schema={{
            type: "object",
            properties: {
              enabled: { type: "boolean" },
              threshold: { type: "number" },
              hailo: {
                anyOf: [
                  {
                    type: "object",
                    properties: {
                      model: { type: "string" },
                      labelmap: { type: "string" },
                      output_kind: { type: "string" },
                    },
                  },
                  { type: "null" },
                ],
                default: null,
              },
            },
          }}
          validator={validator}
          formData={data}
          fields={fields}
          uiSchema={{ "ui:field": "HailoBirdField" }}
          onChange={(event) => setData(event.formData)}
        />
      );
    }
    await act(async () => root.render(<Harness />));
    expect(container.textContent).not.toContain("hailoMps.useForBird");
    await act(async () =>
      container
        .querySelector<HTMLInputElement>('input[type="checkbox"]')!
        .click(),
    );
    expect(current.hailo).toBeNull();
    expect(container.textContent).toContain("hailoMps.useForBird");
    expect(container.textContent).not.toContain("hailoMps.advancedModels");
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[role="switch"]')!.click(),
    );
    expect(current.hailo).toEqual({
      model: "/config/model_cache/hailo/bird_species.hef",
      labelmap: "/config/model_cache/bird/birdmap.txt",
      output_kind: "logits",
    });
    expect(container.textContent).toContain("hailoMps.advancedModels");
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[role="switch"]')!.click(),
    );
    expect(current.hailo).toBeNull();
    expect(container.textContent).not.toContain("hailoMps.advancedModels");
  });
});
