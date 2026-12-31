import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import useSWR from "swr";
import copy from "copy-to-clipboard";
import DetectorInfoDialog from "./DetectorInfoDialog";

vi.mock("swr", () => ({ default: vi.fn() }));
vi.mock("copy-to-clipboard", () => ({ default: vi.fn(async () => true) }));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

describe("Detector hardware diagnostics", () => {
  let root: Root;
  let container: HTMLDivElement;
  beforeEach(() => {
    (
      globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }
    ).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
    vi.clearAllMocks();
  });
  afterEach(() => {
    act(() => root.unmount());
    container.remove();
  });

  it("shows per-client telemetry and copies only diagnostics", async () => {
    vi.mocked(useSWR).mockReturnValue({
      data: {
        embeddings: {
          face_recognition_speed: 199.35,
          image_embedding_speed: 588.91,
        },
        cameras: { private_camera: { address: "private" } },
        detectors: { hailo: { inference_speed: 21.4, pid: 10 } },
        hailo_mps: {
          detector_settings: {
            hailo: {
              async_mode: true,
              batch_size: 4,
              max_in_flight: 16,
              parallel_regions: 1,
              multi_process_service: true,
            },
          },
          connection: {
            mode: "tcp",
            address: "hailort-service:50051",
            reachable: true,
          },
          build: { source_revision: "test-revision" },
          face_pipeline: [
            {
              client_id: "pipeline",
              pid: 14,
              details: { live_alignment: { last_ms: 1.2, count: 1 } },
            },
          ],
          runtime_version: "4.21.0",
          service: { pid: 12, uptime_seconds: 100, memory_mb: 20 },
          devices: [],
          recovery: [
            {
              client_id: "bird-recovery",
              model: "bird.hef",
              pid: 14,
              details: {
                model_kind: "bird",
                state: "cooldown",
                starts: 2,
                retry_at: 123,
                recent_failures: [{ reason: "session_failed", timestamp: 100 }],
              },
            },
          ],
          models: [
            {
              client_id: "object-client",
              kind: "object",
              model: "objects.hef",
              pid: 10,
              loaded: true,
              completed: 40,
              errors: 0,
              calls_per_second: 25,
              details: { async_mode: true, batch_size: 4, max_in_flight: 8 },
              latency_sample: { count: 32, p50_ms: 17, p95_ms: 25.2 },
            },
            {
              client_id: "face-client",
              kind: "embedding",
              model: "face.hef",
              pid: 14,
              loaded: true,
              completed: 12,
              errors: 0,
              calls_per_second: 0.2,
              last_call_ms: 32,
            },
          ],
        },
      },
      error: undefined,
      isLoading: false,
    } as ReturnType<typeof useSWR>);
    act(() => root.render(<DetectorInfoDialog open onOpenChange={() => {}} />));
    expect(document.body.textContent).toContain("face.hef");
    expect(document.body.textContent).toContain("32 ms");
    expect(document.body.textContent).toContain("detectorInfo.asyncSettings");
    expect(document.body.textContent).toContain(
      "detectorInfo.effectiveOutstanding",
    );
    expect(document.body.textContent).toContain("17 ms");
    expect(document.body.textContent).toContain("25.2 ms");
    expect(document.body.textContent).toContain("199.35 ms");
    expect(document.body.textContent).toContain("1.2 ms");
    expect(document.body.textContent).toContain("test-revision");
    expect(document.body.textContent).toContain("hailort-service:50051");
    expect(document.body.textContent).toContain("detectorInfo.tcpReachable");
    expect(document.body.textContent).toContain("detectorInfo.timingNote");
    expect(document.body.textContent).toContain("detectorInfo.noSensors");
    expect(document.body.textContent).toContain("bird.hef");
    expect(document.body.textContent).toContain(
      "detectorInfo.recovery.states.cooldown",
    );
    expect(document.body.textContent).toContain(
      "detectorInfo.recovery.reasons.session_failed",
    );
    const button = [...document.body.querySelectorAll("button")].find(
      (element) => element.textContent === "detectorInfo.copy",
    )!;
    await act(async () => button.click());
    const payload = vi.mocked(copy).mock.calls[0][0];
    expect(payload).toContain("face.hef");
    expect(payload).not.toContain("private_camera");
    expect(vi.mocked(useSWR).mock.calls[0][0]).toBe("stats");
  });

  it("reports missing telemetry without claiming zero inference", () => {
    vi.mocked(useSWR).mockReturnValue({
      data: { detectors: {} },
      error: undefined,
      isLoading: false,
    } as ReturnType<typeof useSWR>);
    act(() => root.render(<DetectorInfoDialog open onOpenChange={() => {}} />));
    expect(document.body.textContent).toContain("detectorInfo.noModels");
    expect(document.body.textContent).toContain("detectorInfo.unavailable");
  });

  it("shows request failures and stops polling when closed", () => {
    vi.mocked(useSWR).mockReturnValue({
      data: undefined,
      error: new Error("offline"),
      isLoading: false,
    } as ReturnType<typeof useSWR>);
    act(() => root.render(<DetectorInfoDialog open onOpenChange={() => {}} />));
    expect(document.body.querySelector('[role="alert"]')?.textContent).toBe(
      "detectorInfo.error",
    );
    act(() =>
      root.render(<DetectorInfoDialog open={false} onOpenChange={() => {}} />),
    );
    const calls = vi.mocked(useSWR).mock.calls;
    expect(calls[calls.length - 1][0]).toBeNull();
    expect(calls[calls.length - 1][1]).toEqual({ refreshInterval: 0 });
  });
});
