"""Explicit hardware proof: one independent service client process per HEF."""

import argparse
import multiprocessing as mp
import queue
import time
import traceback

import numpy as np


def client(path, seconds, barrier, results):
    """Configure after spawn, exercise output decoding, and verify clean teardown."""
    try:
        import hailo_platform as api

        from frigate.util.hailo_mps import vdevice_params

        with api.VDevice(vdevice_params(api, True)) as device:
            model = device.create_infer_model(path)
            model.set_batch_size(1)
            model.input().set_format_type(api.FormatType.UINT8)
            pixels = np.zeros(model.input().shape, np.uint8)
            buffers = {}
            for name in model.output_names:
                output = model.output(name)
                output.set_format_type(api.FormatType.FLOAT32)
                # NMS must use a flat raw buffer, not an extra batch dimension.
                buffers[name] = np.empty(output.get_frame_size() // 4, np.float32)
            with model.configure() as configured:
                bindings = configured.create_bindings(output_buffers=buffers)
                bindings.input().set_buffer(pixels)
                barrier.wait(timeout=120)
                start = time.monotonic()
                count = 0
                while time.monotonic() - start < seconds:
                    configured.run([bindings], 10000)
                    for name in model.output_names:
                        bindings.output(name).get_buffer()
                    count += 1
                elapsed = time.monotonic() - start
            del bindings, configured, model
        results.put((path, count, elapsed, None))
    except Exception:
        barrier.abort()
        results.put((path, 0, 0, traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    if len(args.model) < 2 or not 0 < args.seconds <= 600:
        parser.error("Supply at least two --model paths and 0 < seconds <= 600")
    context = mp.get_context("spawn")
    barrier = context.Barrier(len(args.model))
    results = context.Queue()
    processes = [
        context.Process(target=client, args=(path, args.seconds, barrier, results))
        for path in args.model
    ]
    for process in processes:
        process.start()
    deadline = time.monotonic() + args.seconds + 180
    for process in processes:
        process.join(max(0, deadline - time.monotonic()))
    failed = False
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join(10)
        failed |= process.exitcode != 0
    for _ in processes:
        try:
            path, count, elapsed, error = results.get(timeout=2)
            print(f"{path}: completions={count}, elapsed={elapsed:.3f}s", flush=True)
            if error:
                print(error, flush=True)
            failed |= bool(error) or count == 0
        except queue.Empty:
            failed = True
    print("Execution/teardown test only; synthetic inputs do not validate accuracy.")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
