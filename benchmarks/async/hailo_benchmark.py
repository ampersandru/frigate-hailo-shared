#!/usr/bin/env python3
"""Live external-MPS benchmark. Never edits Frigate config or owns /dev/hailo0."""

import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
import os
import random
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

STOP = threading.Event()
HERE = Path(__file__).resolve().parent


class TimeLimitReached(RuntimeError):
    """A requested total runtime cap, not an inference or production failure."""


class RuntimeBudget:
    """Terminate only the attached benchmark worker when its wall-time expires."""

    def __init__(self, minutes, start_timer=True):
        self.started = time.monotonic()
        self.deadline = self.started + minutes * 60 if minutes else None
        self.exhausted = False
        self.process = None
        self.lock = threading.Lock()
        self.timer = None
        if self.deadline is not None and start_timer:
            self.timer = threading.Timer(minutes * 60, self._expire)
            self.timer.daemon = True
            self.timer.start()

    def _expire(self):
        with self.lock:
            self.exhausted = True
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()

    def check(self):
        if self.exhausted or (
            self.deadline is not None and time.monotonic() >= self.deadline
        ):
            raise TimeLimitReached("Total benchmark runtime limit reached")

    def attach(self, process):
        with self.lock:
            self.process = process
            if self.exhausted or (
                self.deadline is not None and time.monotonic() >= self.deadline
            ):
                if process.poll() is None:
                    process.terminate()

    def detach(self):
        with self.lock:
            self.process = None

    def close(self):
        if self.timer is not None:
            self.timer.cancel()


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def distribution(values):
    if not values:
        return {key: None for key in ("mean", "p50", "p95", "p99", "max")}
    ordered = sorted(values)
    return dict(
        mean=statistics.mean(values),
        p50=statistics.median(values),
        p95=ordered[math.ceil(len(ordered) * 0.95) - 1],
        p99=ordered[math.ceil(len(ordered) * 0.99) - 1],
        max=ordered[-1],
    )


def grid(batches, outstanding, regions, scenarios, repeats, seed):
    """Keep useful requested pairs; effective SDK limits are recorded at runtime."""
    rng = random.Random(seed)
    cases = []
    for repeat in range(repeats):
        for scenario in scenarios:
            block = [
                dict(
                    mode="async",
                    batch=b,
                    outstanding=o,
                    regions=r,
                    scenario=scenario,
                    repeat=repeat,
                )
                for b, o, r in itertools.product(batches, outstanding, regions)
                if b <= o
            ]
            rng.shuffle(block)
            control = dict(
                mode="fifo",
                batch=1,
                outstanding=1,
                regions=1,
                scenario=scenario,
                repeat=repeat,
            )
            cases.append(dict(control, control="before"))
            for i, case in enumerate(block):
                cases.append(case)
                if (i + 1) % 10 == 0:
                    cases.append(dict(control, control="interleaved"))
            cases.append(dict(control, control="after"))
    for index, case in enumerate(cases):
        case["id"] = f"{index:04d}"
    return cases


def fixtures(root):
    import cv2

    rows = json.loads((root / "manifest.json").read_text())
    result = {}
    for row in rows:
        path = root / row["file"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Fixture hash mismatch: {path.name}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable fixture: {path.name}")
        result[path.stem] = image
    return result


def request_json(url, token_env):
    headers = (
        {"Authorization": "Bearer " + os.environ[token_env]}
        if os.environ.get(token_env)
        else {}
    )
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=4
    ) as response:
        return json.load(response)


class Guard:
    """Sample real production stats; abort only benchmark clients on degradation."""

    def __init__(self, args):
        self.args = args
        self.bad = 0
        self.failures = 0
        self.baseline = []
        for _ in range(3):
            self.baseline.append(self.sample())
            time.sleep(2)
        cameras = self.baseline[-1]["frigate"].get("cameras", {})
        self.active = {
            name: row["process_fps"]
            for name, row in cameras.items()
            if row.get("camera_fps", 0) > 1 and row.get("process_fps", 0) > 0.5
        }
        if not self.active:
            raise RuntimeError(
                "No active production cameras in baseline; verify stats URL"
            )
        self.detectors = self.baseline[-1]["frigate"].get("detectors", {})
        if not self.detectors or any(
            not row.get("pid") for row in self.detectors.values()
        ):
            raise RuntimeError("No production detector PID in baseline")

    def sample(self):
        sample = {
            "timestamp": time.time(),
            "frigate": request_json(self.args.stats_url, "BENCHMARK_STATS_TOKEN"),
        }
        if self.args.dashboard_url:
            sample["hailort"] = request_json(
                self.args.dashboard_url.rstrip("/") + "/api/status",
                "HAILO_DASHBOARD_TOKEN",
            )
        return sample

    def check(self):
        try:
            sample = self.sample()
            self.failures = 0
        except (OSError, ValueError):
            self.failures += 1
            if self.failures >= 2:
                raise RuntimeError(
                    "Production monitoring unavailable twice; stopping benchmark"
                ) from None
            return {"timestamp": time.time(), "monitor_error": True}
        stats = sample["frigate"]
        running = sum(
            stats.get("cameras", {}).get(name, {}).get("process_fps", 0) >= fps * 0.5
            for name, fps in self.active.items()
        )
        unhealthy = running < max(1, len(self.active) - 2)
        for name, baseline in self.detectors.items():
            current = stats.get("detectors", {}).get(name, {})
            if current.get("pid") != baseline.get("pid"):
                raise RuntimeError(
                    "Production detector PID changed; stopping benchmark"
                )
            initial = baseline.get("inference_speed") or 0
            if (
                initial > 0
                and (current.get("inference_speed") or 0)
                > initial * self.args.latency_factor
            ):
                unhealthy = True
        sensors = sample.get("hailort", {}).get("sensors", {})
        for field in ("temperature_c", "temperature_2_c"):
            temperature = sensors.get(field)
            if (
                isinstance(temperature, (int, float))
                and temperature >= self.args.max_temp
            ):
                raise RuntimeError("Temperature guard reached; stopping benchmark")
        self.bad = self.bad + 1 if unhealthy else 0
        if self.bad >= 3:
            raise RuntimeError(
                "Production FPS/latency guard failed three samples; stopping benchmark"
            )
        return sample


def stop_child(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


class Enrichments:
    def __init__(self, args, images, directory):
        import cv2
        import numpy as np

        from frigate.util.hailo_face import (
            align_scrfd,
            decode_scrfd,
            prepare_scrfd,
            restore_scrfd,
        )
        from frigate.util.hailo_mps import MPSModel

        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.rows = []
        self.error = None
        self.models = []
        self.threads = []
        try:
            detector = MPSModel(args.scrfd_model, (640, 640, 3), "scrfd")
            self.models.append(detector)
            encoder = MPSModel(args.face_model, (112, 112, 3), "embedding")
            self.models.append(encoder)
            labels = [
                line.strip() for line in Path(args.bird_labels).read_text().splitlines()
            ]
            if not all(labels):
                raise ValueError("Blank bird label")
            bird = MPSModel(args.bird_model, (224, 224, 3), "bird", len(labels))
            self.models.append(bird)
            face_image = images["face_astronaut"]
            bird_pixels = cv2.resize(
                cv2.cvtColor(images["bird_eagle"], cv2.COLOR_BGR2RGB), (224, 224)
            )

            def face():
                stages = {}
                stage_start = time.monotonic()
                faces = []
                for content in (640, 320):
                    pixels, resized = prepare_scrfd(face_image, content)
                    output = detector.run(pixels)
                    faces = restore_scrfd(
                        decode_scrfd(list(output.values()), 0.5),
                        face_image.shape,
                        resized,
                    )
                    if len(faces):
                        break
                if not len(faces):
                    raise RuntimeError(
                        "Face positive control found no face; do not benchmark empty face path"
                    )
                stages["detection_pipeline"] = (time.monotonic() - stage_start) * 1000
                stage_start = time.monotonic()
                best = max(faces, key=lambda row: (row[2] - row[0]) * (row[3] - row[1]))
                aligned = align_scrfd(face_image, best[5:].reshape(5, 2))
                stages["alignment"] = (time.monotonic() - stage_start) * 1000
                if not (directory / "face-control-aligned.png").exists():
                    cv2.imwrite(str(directory / "face-control-aligned.png"), aligned)
                stage_start = time.monotonic()
                vector = next(
                    iter(encoder.run(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)).values())
                ).reshape(-1)
                stages["embedding_request"] = (time.monotonic() - stage_start) * 1000
                if not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-9:
                    raise RuntimeError("Invalid embedding")
                return {
                    "faces": len(faces),
                    "embedding_norm": float(np.linalg.norm(vector)),
                    "stages_ms": stages,
                }

            def classify_bird():
                output = next(iter(bird.run(bird_pixels).values())).reshape(-1)
                if args.bird_output == "logits":
                    output = np.exp(output - output.max())
                if (
                    (output < 0).any()
                    or not np.isfinite(output).all()
                    or output.sum() <= 0
                ):
                    raise RuntimeError("Invalid bird distribution")
                probabilities = output / output.sum()
                top = np.argsort(probabilities)[-3:][::-1]
                return {
                    "top3": [
                        {
                            "index": int(i),
                            "label": labels[i],
                            "score": float(probabilities[i]),
                        }
                        for i in top
                    ]
                }

            # Real positive-control data flow before timing any mixed window.
            self.controls = {"face": face(), "bird": classify_bird()}
            save(directory / "enrichment-controls.json", self.controls)
            for name, rate, operation in (
                ("face_pipeline", args.face_rate, face),
                ("bird", args.bird_rate, classify_bird),
            ):
                thread = threading.Thread(
                    target=self.worker, args=(name, rate, operation), daemon=True
                )
                thread.start()
                self.threads.append(thread)
        except BaseException:
            self.close()
            raise

    def worker(self, name, rate, operation):
        deadline = time.monotonic()
        while not self.stop.is_set() and not STOP.is_set():
            if self.stop.wait(max(0, deadline - time.monotonic())):
                return
            start = time.monotonic()
            try:
                detail = operation()
                row = dict(
                    kind=name,
                    timestamp=time.time(),
                    start=start,
                    duration_ms=(time.monotonic() - start) * 1000,
                    success=True,
                    **detail,
                )
                with self.lock:
                    self.rows.append(row)
            except Exception as error:
                self.error = str(error)
                self.stop.set()
                return
            deadline = max(deadline + 1 / rate, time.monotonic())

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError("Enrichment did not drain; process must exit")
        for model in reversed(self.models):
            model.close()
        self.models.clear()


def tensors(images, shape, color):
    import cv2
    import numpy as np

    from frigate.detectors.plugins.hailo8l import preprocess_tensor

    prepared = []
    for name, image in images.items():
        h, w = image.shape[:2]
        # Four fixed regions per frame in EVERY mode, independent of concurrency.
        crops = (
            image,
            image[: h * 3 // 4, : w * 3 // 4],
            image[h // 4 :, w // 4 :],
            image[h // 8 : h * 7 // 8, w // 8 : w * 7 // 8],
        )
        prepared.append(
            (
                name,
                [
                    np.ascontiguousarray(
                        preprocess_tensor(
                            cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                            if color == "rgb"
                            else crop,
                            shape[1],
                            shape[0],
                        )
                    )
                    for crop in crops
                ],
            )
        )
    return prepared


def run_window(pipe, serial, prepared, spec, args, seconds, stream):
    """Closed-loop camera simulator; regions is NOT a mutation of live Frigate."""
    import numpy as np

    start = time.monotonic()
    end = start + seconds
    cameras = [dict(active=None, release=start, number=0) for _ in range(args.cameras)]
    pending = {}
    calls, frames = [], []
    skipped = 0
    sequence = 0
    cursor = 0
    capacity = pipe.queue_size if pipe else 1
    region_limit = spec["regions"] if pipe else 1
    limit = end + 15
    while time.monotonic() < end or pending:
        now = time.monotonic()
        if STOP.is_set():
            break
        if now > limit:
            raise RuntimeError("Request drain exceeded 15 seconds")
        for camera in cameras:
            if now < end and now >= camera["release"]:
                if args.fps:
                    due = int((now - camera["release"]) * args.fps) + 1
                    camera["release"] += due / args.fps
                    skipped += max(0, due - (camera["active"] is None))
                if camera["active"] is None:
                    camera["active"] = dict(
                        start=now,
                        next=0,
                        pending=0,
                        done=0,
                        fixture=prepared[camera["number"] % len(prepared)],
                    )
                    camera["number"] += 1
        sent = False
        ordered_cameras = cameras[cursor:] + cameras[:cursor]
        cursor = (cursor + 1) % len(cameras)
        for camera in ordered_cameras:
            frame = camera["active"]
            while (
                time.monotonic() < end
                and frame
                and frame["next"] < 4
                and frame["pending"] < region_limit
                and len(pending) < capacity
            ):
                key = str(sequence)
                sequence += 1
                tensor = frame["fixture"][1][frame["next"]]
                frame["next"] += 1
                frame["pending"] += 1
                issued = time.monotonic()
                pending[key] = (camera, frame, issued)
                if pipe:
                    pipe.send(key, tensor)
                else:
                    detections = serial(tensor)
                sent = True
                if not pipe:
                    break
            if not pipe and sent:
                break
        if pending:
            if pipe:
                if pipe.error is not None:
                    raise RuntimeError(str(pipe.error))
                key, detections = pipe.receive()
                if key is None:
                    continue
            finished = time.monotonic()
            camera, frame, issued = pending.pop(key)
            if detections.shape != (20, 6) or not np.isfinite(detections).all():
                raise RuntimeError("Invalid object detections")
            row = dict(
                request=key,
                fixture=frame["fixture"][0],
                duration_ms=(finished - issued) * 1000,
                measured=finished <= end,
                detections=int((detections[:, 1] >= 0.4).sum()),
            )
            stream.write(json.dumps(row) + "\n")
            if row["measured"]:
                calls.append(row["duration_ms"])
            frame["pending"] -= 1
            frame["done"] += 1
            if frame["done"] == 4:
                if finished <= end:
                    frames.append((finished - frame["start"]) * 1000)
                camera["active"] = None
        elif not sent:
            time.sleep(0.001)
    return dict(
        completed=len(calls),
        calls_per_second=len(calls) / seconds,
        request_ms=distribution(calls),
        frames=len(frames),
        frames_per_second=len(frames) / seconds,
        frame_ms=distribution(frames),
        simulated_skipped_frames=skipped,
        drained_after_window_s=max(0, time.monotonic() - end),
        interrupted=STOP.is_set(),
    )


def object_output_buffers(model):
    """HailoRT 4.21 InferStream exposes shape, not get_frame_size()."""
    import numpy as np

    buffers = {}
    for name in model.output_names:
        shape = tuple(model.output(name).shape)
        if not shape or any(
            not isinstance(size, (int, np.integer)) or size <= 0 for size in shape
        ):
            raise ValueError(f"Invalid object output shape for {name}: {shape}")
        # Output FLOAT32 was selected before calling this helper. Keep NMS flat.
        buffers[name] = np.empty(math.prod(shape), np.float32)
    return buffers


def child(args):
    """Own only benchmark clients; production clients and service stay running."""
    import hailo_platform as api

    from frigate.detectors.plugins.hailo8l import (
        HailoPipeline,
        read_output,
        to_detections,
    )
    from frigate.util.hailo_diagnostics import ModelDiagnostics
    from frigate.util.hailo_mps import vdevice_params

    spec = json.loads(Path(args.case).read_text())
    directory = Path(args.case).parent
    images = fixtures(Path(args.fixtures))
    mixed = None
    diagnostics = None
    pipe = None
    configured = None
    engine = None
    bindings = None
    with api.VDevice(vdevice_params(api, True)) as device:
        model = device.create_infer_model(args.object_model)
        model.input().set_format_type(api.FormatType.UINT8)
        shape = tuple(model.input().shape)
        if len(shape) != 3 or shape[-1] != 3:
            raise ValueError("Requires NHWC uint8 three-channel object HEF")
        if (
            len(model.output_names) != 1
            or "NMS" not in str(model.output().format.order).upper()
        ):
            raise ValueError(
                "Requires single NMS-by-class object HEF, not raw YOLO heads"
            )
        for name in model.output_names:
            model.output(name).set_format_type(api.FormatType.FLOAT32)

        def create_bindings(cfg):
            # Native NMS parser requires FLAT raw FLOAT32 storage, no extra batch.
            return cfg.create_bindings(output_buffers=object_output_buffers(model))

        # Validate this API/shape contract before configuring any native stream.
        preflight_buffers = object_output_buffers(model)
        del preflight_buffers
        prepared = tensors(images, shape, args.object_color)
        diagnostics = ModelDiagnostics("object", args.object_model)
        try:
            if spec["mode"] == "async":
                engine = SimpleNamespace(
                    infer_model=model,
                    diagnostics=diagnostics,
                    _create_bindings=create_bindings,
                )
                pipe = HailoPipeline(engine, spec["batch"], spec["outstanding"])
                effective = dict(batch=pipe.burst, outstanding=pipe.queue_size)
                serial = None
            else:
                model.set_batch_size(1)
                configured = model.configure()
                bindings = create_bindings(configured)
                diagnostics.loaded = True
                diagnostics.details.update(
                    async_mode=False, batch_size=1, max_in_flight=1
                )
                effective = dict(batch=1, outstanding=1)

                def serial(tensor):
                    started = time.monotonic()
                    bindings.input().set_buffer(tensor)
                    configured.run([bindings], 5000)
                    result = to_detections(read_output(bindings))
                    diagnostics.record(
                        time.monotonic() - started,
                        True,
                        metadata=dict(
                            async_mode=False, batch_limit=1, in_flight_at_submit=1
                        ),
                    )
                    return result

            # Prove real object decoding before timing. Async and FIFO use same fixtures.
            controls = []
            for i, (name, items) in enumerate(prepared):
                if pipe:
                    pipe.send(f"control-{i}", items[0])
                    until = time.monotonic() + 10
                    while True:
                        key, result = pipe.receive()
                        if key is not None:
                            break
                        if pipe.error is not None or time.monotonic() > until:
                            raise RuntimeError("Object positive control failed")
                else:
                    result = serial(items[0])
                controls.append(
                    dict(fixture=name, detections=result[result[:, 1] >= 0.4].tolist())
                )
            save(directory / "object-controls.json", controls)
            if not any(row["detections"] for row in controls):
                raise RuntimeError(
                    "No object positive control detection; investigate before sweep"
                )
            if spec["scenario"] == "mixed":
                mixed = Enrichments(args, images, directory)
            with open(directory / "warmup-calls.jsonl", "w") as stream:
                run_window(pipe, serial, prepared, spec, args, args.warmup, stream)
            measured_start = time.monotonic()
            with open(directory / "calls.jsonl", "w") as stream:
                result = run_window(
                    pipe, serial, prepared, spec, args, args.seconds, stream
                )
            measured_end = measured_start + args.seconds
            if mixed and mixed.error:
                raise RuntimeError(mixed.error)
            if mixed:
                mixed.close()
                selected = [
                    row
                    for row in mixed.rows
                    if measured_start <= row["start"] <= measured_end
                ]
                save(directory / "enrichment-calls.json", mixed.rows)
                result["enrichments"] = {
                    kind: dict(
                        completed=len(rows),
                        calls_per_second=len(rows) / args.seconds,
                        duration_ms=distribution([row["duration_ms"] for row in rows]),
                    )
                    for kind in ("face_pipeline", "bird")
                    for rows in [[row for row in selected if row["kind"] == kind]]
                }
                mixed = None
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            result["benchmark_process"] = dict(
                max_rss_kib=usage.ru_maxrss,
                user_cpu_s=usage.ru_utime,
                system_cpu_s=usage.ru_stime,
            )
            if mixed is None and "enrichments" in result:
                face_rows = [row for row in selected if row["kind"] == "face_pipeline"]
                result["enrichments"]["face_pipeline"]["stages_ms"] = {
                    stage: distribution([row["stages_ms"][stage] for row in face_rows])
                    for stage in (
                        "detection_pipeline",
                        "alignment",
                        "embedding_request",
                    )
                }
            save(
                directory / "result.json",
                dict(spec=spec, effective=effective, **result),
            )
        finally:
            if mixed:
                mixed.close()
            if pipe:
                pipe.close()
                pipe = None
            if configured:
                configured.shutdown()
                bindings = None
                configured = None
            if diagnostics:
                diagnostics.close()
            engine = None
            model = None
            gc.collect()


def report(root):
    rows = []
    for path in sorted(root.glob("*/result.json")):
        result = json.loads(path.read_text())
        if result.get("interrupted"):
            continue
        spec = result["spec"]
        rows.append(
            dict(
                case=spec["id"],
                scenario=spec["scenario"],
                repeat=spec["repeat"],
                mode=spec["mode"],
                batch=spec["batch"],
                outstanding=spec["outstanding"],
                regions=spec["regions"],
                effective_batch=result["effective"]["batch"],
                effective_outstanding=result["effective"]["outstanding"],
                calls_per_second=result["calls_per_second"],
                request_p50_ms=result["request_ms"]["p50"],
                request_p95_ms=result["request_ms"]["p95"],
                frame_p95_ms=result["frame_ms"]["p95"],
                frames_per_second=result["frames_per_second"],
                simulated_skipped_frames=result["simulated_skipped_frames"],
            )
        )
    status_path = root / "RUN_STATUS.json"
    status = (
        json.loads(status_path.read_text())
        if status_path.exists()
        else {"status": "in_progress"}
    )
    if not rows:
        if root.exists():
            (root / "REPORT.md").write_text(
                f"# Live external-MPS benchmark\n\nStatus: {status['status']}.\n\n"
                "No complete measurement windows. Interrupted windows are excluded.\n"
            )
        return
    with open(root / "summary.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Live external-MPS benchmark",
        "",
        f"Status: {status['status']}. Interrupted windows are excluded.",
        "",
        "Production stayed live. Background demand varied.",
        "Region settings belong to the fixed four-region virtual-camera workload, not live Frigate config.",
        "Request latency is issue-to-result-consumption; not pure NPU or whole Frigate event latency.",
        "Actual hardware batch membership is unknown. Compare effective limits and interleaved FIFO controls.",
        "",
        "|Case|Scenario|Mode|Requested batch/outstanding/regions|Effective batch/outstanding|Calls/s|Request p95 ms|Frame p95 ms|",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"|{row['case']}|{row['scenario']}|{row['mode']}|{row['batch']}/{row['outstanding']}/{row['regions']}|"
            f"{row['effective_batch']}/{row['effective_outstanding']}|{row['calls_per_second']:.2f}|"
            f"{row['request_p95_ms']}|{row['frame_p95_ms']}|"
        )
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "case", "report"))
    parser.add_argument("--output", default="/results")
    parser.add_argument("--fixtures", default=str(HERE / "fixtures"))
    parser.add_argument("--object-model")
    parser.add_argument("--object-color", choices=("rgb", "bgr"), default="rgb")
    parser.add_argument("--scrfd-model")
    parser.add_argument("--face-model")
    parser.add_argument("--bird-model")
    parser.add_argument("--bird-labels")
    parser.add_argument(
        "--bird-output", choices=("logits", "probabilities"), default="logits"
    )
    parser.add_argument(
        "--service-address", default=os.environ.get("HAILORT_SERVICE_ADDRESS", "")
    )
    parser.add_argument(
        "--stats-url",
        default=os.environ.get("BENCHMARK_STATS_URL", "http://frigate:5000/api/stats"),
    )
    parser.add_argument(
        "--dashboard-url", default=os.environ.get("HAILO_TELEMETRY_URL", "")
    )
    parser.add_argument("--batches", default="1,2,4,8,16")
    parser.add_argument("--outstanding", default="1,2,4,8,16,32,64")
    parser.add_argument("--regions", default="1,2,4")
    parser.add_argument("--scenarios", default="object,mixed")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--warmup", type=float, default=10)
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=0,
        help="Total run wall-time budget, including setup/warmup/measurement; 0 = no total cap. Cleanup may take longer.",
    )
    parser.add_argument("--cameras", type=int, default=8)
    parser.add_argument(
        "--fps",
        type=float,
        default=0,
        help="Virtual frame releases/camera/s; 0 = closed-loop saturation",
    )
    parser.add_argument("--face-rate", type=float, default=2)
    parser.add_argument("--bird-rate", type=float, default=2)
    parser.add_argument("--max-temp", type=float, default=85)
    parser.add_argument("--latency-factor", type=float, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--case")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    root = Path(args.output)
    if args.command == "report":
        report(root)
        return

    def numbers(value):
        return [int(item) for item in value.split(",")]

    batches, outstanding, regions = map(
        numbers, (args.batches, args.outstanding, args.regions)
    )
    if (
        not math.isfinite(args.max_minutes)
        or args.max_minutes < 0
        or not batches
        or not outstanding
        or not regions
        or any(not 1 <= b <= 16 for b in batches)
        or any(not 1 <= o <= 64 for o in outstanding)
        or any(not 1 <= r <= 4 for r in regions)
        or not 1 <= args.repeats <= 10
        or not 1 <= args.cameras <= 64
        or not 1 <= args.seconds <= 600
        or not 1 <= args.warmup <= 300
        or not 0 <= args.fps <= 60
        or not 0 < args.face_rate <= 20
        or not 0 < args.bird_rate <= 20
        or not 1 <= args.latency_factor <= 20
        or not 40 <= args.max_temp <= 85
    ):
        parser.error("Parameters outside bounded benchmark ranges")
    scenarios = args.scenarios.split(",")
    if any(item not in ("object", "mixed") for item in scenarios):
        parser.error("Scenarios must be object,mixed")
    cases = grid(batches, outstanding, regions, scenarios, args.repeats, args.seed)
    if args.command == "plan":
        print(
            json.dumps(
                dict(
                    cases=cases,
                    count=len(cases),
                    minimum_minutes=len(cases) * (args.seconds + args.warmup) / 60,
                    max_minutes=args.max_minutes or None,
                    full_plan_exceeds_budget=bool(
                        args.max_minutes
                        and len(cases) * (args.seconds + args.warmup)
                        > args.max_minutes * 60
                    ),
                ),
                indent=2,
            )
        )
        return
    from frigate.util.hailo_service import parse_service_address

    parse_service_address(args.service_address)
    os.environ.update(
        HAILORT_SERVICE_ADDRESS=args.service_address,
        HAILO_SERVICE_SHARED_MEMORY_OFF="1",
        HAILO_CLIENT_NAME="benchmark",
    )
    if args.command == "case":
        child(args)
        return
    if (root / "plan.json").exists():
        parser.error(
            "Use a fresh output directory; existing benchmark results are never overwritten"
        )
    budget = RuntimeBudget(args.max_minutes)
    try:
        run_suite(args, root, cases, budget, parser)
    except TimeLimitReached:
        root.mkdir(parents=True, exist_ok=True)
        save(
            root / "RUN_STATUS.json",
            dict(
                status="time_limit",
                complete=False,
                max_minutes=args.max_minutes,
                elapsed_seconds=time.monotonic() - budget.started,
                planned_cases=len(cases),
                note="Interrupted windows are excluded; completed cases are preserved.",
            ),
        )
        report(root)
        print(
            "Runtime limit reached. Partial results preserved; production was not stopped.",
            flush=True,
        )
    else:
        save(
            root / "RUN_STATUS.json",
            dict(
                status="complete",
                complete=True,
                max_minutes=args.max_minutes or None,
                elapsed_seconds=time.monotonic() - budget.started,
                planned_cases=len(cases),
            ),
        )
        report(root)
    finally:
        budget.close()


def run_suite(args, root, cases, budget, parser):
    budget.check()
    fixtures(Path(args.fixtures))
    needed = [args.object_model]
    if "mixed" in args.scenarios.split(","):
        needed += [args.scrfd_model, args.face_model, args.bird_model, args.bird_labels]
    if any(not path or not Path(path).is_file() for path in needed):
        parser.error(
            "Every selected model/label file must already exist; this tool never downloads models"
        )
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists():
        parser.error(
            "Use a fresh output directory; existing benchmark results are never overwritten"
        )
    save(root / "plan.json", cases)
    save(
        root / "provenance.json",
        dict(
            service_address=args.service_address,
            object_color=args.object_color,
            files={str(path): digest(path) for path in needed},
            seed=args.seed,
            python=sys.version,
            harness_sha256=digest(Path(__file__)),
            cameras=args.cameras,
            fps=args.fps,
            seconds=args.seconds,
            warmup=args.warmup,
            face_rate=args.face_rate,
            bird_rate=args.bird_rate,
            max_temp=args.max_temp,
            latency_factor=args.latency_factor,
            max_minutes=args.max_minutes or None,
        ),
    )
    guard = Guard(args)
    budget.check()
    save(root / "production-baseline.json", guard.baseline)
    try:
        with open(root / "monitor.jsonl", "w", buffering=1) as monitoring:
            for spec in cases:
                budget.check()
                if STOP.is_set():
                    raise RuntimeError("Benchmark interrupted")
                directory = root / spec["id"]
                directory.mkdir()
                casepath = directory / "case.json"
                save(casepath, spec)
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "case",
                    *sys.argv[2:],
                    "--case",
                    str(casepath),
                ]
                print(f"benchmark case {spec}", flush=True)
                with open(directory / "process.log", "w") as log:
                    process = subprocess.Popen(
                        command, stdout=log, stderr=subprocess.STDOUT
                    )
                    budget.attach(process)
                    deadline = time.monotonic() + args.seconds + args.warmup + 120
                    try:
                        while process.poll() is None:
                            budget.check()
                            if STOP.is_set() or time.monotonic() > deadline:
                                raise RuntimeError(
                                    "Benchmark stopped or case deadline exceeded"
                                )
                            monitoring.write(
                                json.dumps(guard.check(), allow_nan=False) + "\n"
                            )
                            time.sleep(2)
                    finally:
                        stop_child(process)
                        budget.detach()
                budget.check()
                if process.returncode != 0 or not (directory / "result.json").exists():
                    raise RuntimeError(
                        f"Case {spec['id']} failed; see its process.log. No further cases will run"
                    )
                report(root)
                # A successful baseline check is also required between configurations.
                monitoring.write(json.dumps(guard.check(), allow_nan=False) + "\n")
    except TimeLimitReached:
        raise
    except BaseException as error:
        save(root / "STOPPED.json", {"reason": str(error), "timestamp": time.time()})
        raise
    finally:
        report(root)
    budget.check()
    save(root / "production-after.json", guard.check())
    print(
        "Benchmark complete; production was not reconfigured or restarted.", flush=True
    )


if __name__ == "__main__":
    main()
