"""
bench_vision.py - latency (ms) and throughput (img/s) for one vision .hef.

Usage: python bench_vision.py <hef> [--frames N] [--warmup N] [--async-depth N]
                              [--native-output] [--isolated]
The input frame is prepared once (resize, as in the ASUS demos) so the timing covers
only the accelerator call. Models with several outputs (pose, face detection) have
every output bound; models with several inputs (open-vocabulary detection, text
encoders) get zeros for the inputs that are not the image, and a model without any
image input is fed zeros everywhere: its timing covers the accelerator only.
Results go to bench/results/vision_<name>.json.

--async-depth N : also run a sliding-window async pipeline at depth N
                  (wait_for_async_ready + run_async, hides the USB latency).
--native-output : keep the native output format instead of forcing FLOAT32.
--isolated : run the whole bench in a child process (watchdog.run_isolated),
so a USB drop kills only the child and the run is retried instead of losing
the whole session. Default: run in-process (historical behaviour).
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import bench_common as bc

NP_DTYPE = {"UINT8": np.uint8, "UINT16": np.uint16, "INT16": np.int16, "INT32": np.int32,
            "FLOAT16": np.float16, "FLOAT32": np.float32}


def bench_vision_run(hef: str, frames: int = 200, warmup: int = 20,
                     native_output: bool = False, async_depth: int = 0) -> dict:
    """Run one vision bench and return the result row (no save, no exit).

    Isolated-friendly: safe to call from a child process (watchdog).
    """
    from hailo_platform import FormatType

    hef = str(Path(hef).resolve())
    name = Path(hef).stem

    t0 = time.perf_counter()
    infer_model = bc.get_vdevice().create_infer_model(hef)
    bc.keep(infer_model)
    load_s = time.perf_counter() - t0

    # the image input is the only one with a HxWx3 shape; the others (tokens, masks,
    # text embeddings) get zeros of their native type
    image_input = None
    extra_inputs = []
    for nm in infer_model.input_names:
        stream = infer_model.input(nm)
        shape = tuple(int(d) for d in stream.shape)
        dtype = NP_DTYPE.get(stream.format.type.name, np.float32)
        if len(shape) == 3 and shape[2] == 3 and image_input is None:
            for fmt in (FormatType.UINT8, FormatType.FLOAT32):
                try:
                    stream.set_format_type(fmt)
                    break
                except Exception:  # noqa: BLE001
                    continue
            image_input = (nm, stream)
        else:
            extra_inputs.append((nm, shape, dtype))
    if image_input:
        in_shape = tuple(int(d) for d in image_input[1].shape)
    else:  # no image at all (text encoder): report the first input, feed zeros everywhere
        in_shape = extra_inputs[0][1]

    names = list(infer_model.output_names)
    outs = []
    out_dtypes = []
    for nm in names:
        o = infer_model.output(nm)
        if not native_output:
            try:
                o.set_format_type(FormatType.FLOAT32)
            except Exception:  # noqa: BLE001
                pass
        outs.append(tuple(int(d) for d in o.shape))
        out_dtypes.append(NP_DTYPE.get(o.format.type.name, np.float32))

    t0 = time.perf_counter()
    configured = infer_model.configure()
    bc.keep(configured)
    configure_s = time.perf_counter() - t0

    frame = None
    if image_input:
        src = np.random.default_rng(0).integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        frame = np.ascontiguousarray(cv2.resize(src, (in_shape[1], in_shape[0])).astype(np.uint8))

    def make_bindings():
        b = configured.create_bindings()
        if image_input:
            b.input(image_input[0]).set_buffer(frame)
        for nm, shape, dtype in extra_inputs:
            b.input(nm).set_buffer(np.zeros(shape, dtype=dtype))
        for nm, shape, odt in zip(names, outs, out_dtypes):
            b.output(nm).set_buffer(np.empty(shape, dtype=odt))
        return b

    # Pre-allocate reusable binding outside the timed loop (avoids host alloc overhead).
    b0 = make_bindings()
    bc.keep(b0)

    def infer():
        configured.run([b0], 10000)

    for _ in range(warmup):
        infer()

    latencies = []
    t_start = time.perf_counter()
    for _ in range(frames):
        t = time.perf_counter()
        infer()
        latencies.append((time.perf_counter() - t) * 1000.0)
    total = time.perf_counter() - t_start

    # Multi-frame batch in one call: lets the scheduler overlap frames.
    bindings = [make_bindings() for _ in range(8)]
    t = time.perf_counter()
    configured.run(bindings, 30000)
    batch_fps = 8 / (time.perf_counter() - t)

    async_fps = None
    if async_depth > 0:
        import collections
        depth = async_depth
        pool = [make_bindings() for _ in range(depth)]
        bc.keep(pool)
        n_total = max(frames, depth * 6)
        q = collections.deque()
        sub = done = 0
        job_errors = []  # run_async only reports failures via completion_info.exception

        def on_done(completion_info):
            if completion_info is not None and completion_info.exception is not None:
                job_errors.append(completion_info.exception)

        ta0 = time.perf_counter()
        while done < n_total:
            while sub < n_total and len(q) < depth:
                configured.wait_for_async_ready(timeout_ms=30000)
                q.append(configured.run_async([pool[sub % depth]], on_done))
                sub += 1
            idx, job = q.popleft()
            job.wait(30000)
            if job_errors:
                raise RuntimeError(f"async job failed: {job_errors[0]}")
            done += 1
        async_fps = done / (time.perf_counter() - ta0)

    return {
        "model": name,
        "status": "ok",
        "size_mb": round(Path(hef).stat().st_size / 1e6, 1),
        "input_shape": in_shape,
        "extra_inputs": [(nm, shape, str(dtype)) for nm, shape, dtype in extra_inputs],
        "output_shape": outs[0] if len(outs) == 1 else outs,
        "load_s": load_s,
        "configure_s": configure_s,
        "frames": frames,
        "latency_ms": bc.summarize(latencies),
        "fps_sync": frames / total,
        "fps_batch8": batch_fps,
        **({"fps_async": async_fps, "async_depth": async_depth} if async_fps is not None else {}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("hef")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--async-depth", type=int, default=0,
                        help="optional sliding-window async depth (e.g. 16)")
    parser.add_argument("--native-output", action="store_true",
                        help="keep native output format instead of forcing FLOAT32")
    parser.add_argument("--isolated", action="store_true",
                        help="run the bench in an isolated child process (watchdog)")
    parser.add_argument("--timeout", type=float, default=300.0,
                        help="child timeout in seconds (isolated mode)")
    parser.add_argument("--retries", type=int, default=2,
                        help="child retries on USB drop (isolated mode)")
    args = parser.parse_args()

    try:
        if args.isolated:
            from watchdog import run_isolated
            row = run_isolated(bench_vision_run,
                               (args.hef, args.frames, args.warmup,
                                bool(args.native_output), int(args.async_depth)),
                               timeout_s=args.timeout, max_retries=args.retries,
                               label=f"vision-{Path(args.hef).stem}")
        else:
            row = bench_vision_run(args.hef, args.frames, args.warmup,
                                   native_output=bool(args.native_output),
                                   async_depth=int(args.async_depth))
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        bc.fail("vision", args.hef, e)
        bc.exit_now(1)

    bc.save(f"vision_{row['model']}", [row])
    l = row["latency_ms"]
    print(f"{row['model']}: input={row['input_shape']} extra_inputs={len(row['extra_inputs'])} "
          f"outputs={len(row['output_shape']) if isinstance(row['output_shape'], list) else 1} "
          f"latency mean={l['mean']:.2f} ms p95={l['p95']:.2f} ms | "
          f"{row['fps_sync']:.1f} img/s (sync) | {row['fps_batch8']:.1f} img/s (batch 8)"
          + (f" | {row['fps_async']:.1f} img/s (async {row['async_depth']})" if "fps_async" in row else ""),
          flush=True)
    bc.exit_now(0)


if __name__ == "__main__":
    main()
