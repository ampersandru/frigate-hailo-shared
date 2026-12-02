import { act } from "react";
import { createRoot, Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import axios from "axios";
import SharedHailoPanel from "./SharedHailoPanel";

const state = vi.hoisted(() => ({
  active: false,
  online: true,
  plusId: "",
  mutate: vi.fn(),
}));
vi.mock("swr", () => ({
  default: (key: string) =>
    key === "config"
      ? {
          data: {
            detectors: { shared: { type: "hailo_shared" } },
            face_recognition: {
              enabled: state.active,
              hailo: state.active ? { endpoint: "/run/test.sock" } : null,
            },
          },
        }
      : {
          data: {
            online: state.online,
            face_models_enabled: true,
            sampled_at: Date.now() / 1000,
            devices: [
              { id: "03:00.0", temperature: 62.4, temperature_ts1: 63.1 },
            ],
            models: {
              object: {
                file: "yolo.hef",
                plus_id: state.plusId || null,
                loaded: true,
                completed: 42,
                last_inference_ms: 12.5,
              },
            },
            worker: { cpu_percent: 10, rss_mb: 262 },
          },
          mutate: state.mutate,
        },
}));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));
vi.mock("axios", () => ({
  default: {
    put: vi.fn().mockResolvedValue({ data: {} }),
    isAxiosError: () => false,
  },
}));
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

describe("shared Hailo settings", () => {
  let container: HTMLDivElement;
  let root: Root;
  beforeEach(() => {
    (
      globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }
    ).IS_REACT_ACT_ENVIRONMENT = true;
    state.active = false;
    state.online = true;
    state.plusId = "";
    vi.clearAllMocks();
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
  });
  afterEach(() => {
    act(() => root.unmount());
    container.remove();
  });
  const render = async () => {
    await act(async () => root.render(<SharedHailoPanel controls />));
  };
  it("shows chip telemetry and explicit unavailable power", async () => {
    await render();
    expect(container.textContent).toContain("62.4 °C");
    expect(container.textContent).toContain("63.1 °C");
    expect(container.textContent).toContain("corePower unavailable");
    expect(container.textContent).toContain("yolo.hef");
    expect(container.textContent).toContain("262.0 MB");
  });
  it("persists a face-model loading change only on apply", async () => {
    await render();
    const toggle =
      container.querySelector<HTMLButtonElement>('[role="switch"]')!;
    await act(async () => toggle.click());
    expect(axios.put).not.toHaveBeenCalled();
    const apply = [...container.querySelectorAll("button")].find(
      (button) => button.textContent === "apply",
    )!;
    await act(async () => apply.click());
    expect(axios.put).toHaveBeenCalledWith("hailo/shared/models", {
      face_models_enabled: false,
    });
  });
  it("identifies a loaded Frigate+ model", async () => {
    state.plusId = "hailo-plus-id";
    await render();
    expect(container.textContent).toContain("plusModel");
    expect(container.textContent).toContain("plusHelp");
  });
  it("prevents unloading models required by the active face backend", async () => {
    state.active = true;
    await render();
    expect(
      container.querySelector<HTMLButtonElement>('[role="switch"]')!.disabled,
    ).toBe(true);
    expect(container.textContent).toContain("activeFaceHelp");
  });
  it("disables controls while the worker is offline", async () => {
    state.online = false;
    await render();
    expect(
      container.querySelector<HTMLButtonElement>('[role="switch"]')!.disabled,
    ).toBe(true);
    expect(container.textContent).toContain("offline");
  });
});
