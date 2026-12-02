import { act, useState } from "react";
import { createRoot, Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Form from "@rjsf/core";
import validator from "@rjsf/validator-ajv8";
vi.mock("./SharedHailoPanel", () => ({ default: () => <div /> }));
import {
  SharedHailoFaceField,
  SharedHailoFaceAdvancedField,
  SharedHailoBirdField,
} from "@/components/config-form/theme/fields/HailoEnrichmentFields";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));
vi.mock("swr", () => ({
  default: () => ({
    data: {
      online: true,
      models: { bird_species: { kind: "tensor", sha256: "a".repeat(64) } },
    },
  }),
}));

describe("shared Hailo configuration forms", () => {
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
    SharedHailoFaceField,
    SharedHailoFaceAdvancedField,
    SharedHailoBirdField,
  };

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
                    properties: { endpoint: { type: "string" } },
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
          uiSchema={{ "ui:field": "SharedHailoFaceField" }}
          onChange={(event) => setData(event.formData)}
        />
      );
    }
    await act(async () => root.render(<Harness />));
    expect(container.textContent).not.toContain("advancedFace");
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
      endpoint: "/run/hailo-shared/worker.sock",
    });
    expect(container.textContent).toContain("advancedFace");
    await choose("large");
    expect(current.hailo).toBeNull();
    expect(container.textContent).not.toContain("advancedFace");
  });

  it("shows the bird Hailo toggle only when enabled and fills advanced model identity from the worker", async () => {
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
                      endpoint: { type: "string" },
                      model: { type: "string" },
                      sha256: { type: "string" },
                      input_layout: { type: "string" },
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
          uiSchema={{ "ui:field": "SharedHailoBirdField" }}
          onChange={(event) => setData(event.formData)}
        />
      );
    }
    await act(async () => root.render(<Harness />));
    expect(container.textContent).not.toContain("useHailoBird");
    await act(async () =>
      container
        .querySelector<HTMLInputElement>('input[type="checkbox"]')!
        .click(),
    );
    expect(current.hailo).toBeNull();
    expect(container.textContent).toContain("useHailoBird");
    expect(container.textContent).not.toContain("advancedBird");
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[role="switch"]')!.click(),
    );
    expect(current.hailo).toEqual({
      endpoint: "/run/hailo-shared/worker.sock",
      model: "bird_species",
      sha256: "a".repeat(64),
      input_layout: "nhwc",
    });
    expect(container.textContent).toContain("advancedBird");
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[role="switch"]')!.click(),
    );
    expect(current.hailo).toBeNull();
    expect(container.textContent).not.toContain("advancedBird");
  });
});
