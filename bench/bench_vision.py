"""
bench_vision.py - latency (ms) and throughput (img/s) for one vision .hef.

Usage: python bench_vision.py <hef> [--frames N] [--warmup N]
The input frame is prepared once (resize, as in the ASUS demos) so the timing covers
only the accelerator call. Models with several outputs (pose, face detection) have
every output bound; models with several inputs (open-vocabulary detection, text
encoders) get zeros for the inputs that are not the image, and a model without any
image input is fed zeros everywhere: its timing covers the accelerator only.
Results go to bench/results/vision_<name>.json.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import bench_common as bc

parser = argparse.ArgumentParser()
parser.add_argument("hef")
parser.add_argument("--frames", type=int, default=200)
parser.add_argument("--warmup", type=int, default=20)
parser.add_argument("--async-depth", type=int, default=0, help="optional sliding-window async depth (e.g. 16)")
parser.add_argument("--native-output", action="store_true", help="keep native output format instead of forcing FLOAT32")
args = parser.parse_args()
hef = str(Path(args.hef).resolve())
name = Path(hef).stem

NP_DTYPE = {"UINT8": np.uint8, "UINT16": np.uint16, "INT16": np.int16, "INT32": np.int32,
            "FLOAT16": np.float16, "FLOAT32": np.float32}

try:
    from hailo_platform import FormatType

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
        if not args.native_output:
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

    for _ in range(args.warmup):
        infer()

    latencies = []
    t_start = time.perf_counter()
    for _ in range(args.frames):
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
    if args.async_depth > 0:
        import collections
        depth = args.async_depth
        pool = [make_bindings() for _ in range(depth)]
        bc.keep(pool)
        n_total = max(args.frames, depth * 6)
        q = collections.deque()
        sub = done = 0
        ta0 = time.perf_counter()
        while done < n_total:
            while sub < n_total and len(q) < depth:
                configured.wait_for_async_ready(timeout_ms=30000)
                q.append(configured.run_async([pool[sub % depth]], lambda completion_info: None))
                sub += 1
            q.popleft().wait(30000)
            done += 1
        async_fps = done / (time.perf_counter() - ta0)

    row = {
        "model": name,
        "status": "ok",
        "size_mb": round(Path(hef).stat().st_size / 1e6, 1),
        "input_shape": in_shape,
        "extra_inputs": [(nm, shape, str(dtype)) for nm, shape, dtype in extra_inputs],
        "output_shape": outs[0] if len(outs) == 1 else outs,
        "load_s": load_s,
        "configure_s": configure_s,
        "frames": args.frames,
        "latency_ms": bc.summarize(latencies),
        "fps_sync": args.frames / total,
        "fps_batch8": batch_fps,
        **({"fps_async": async_fps, "async_depth": args.async_depth} if async_fps is not None else {}),
    }
    bc.save(f"vision_{name}", [row])
    l = row["latency_ms"]
    print(f"{name}: input={in_shape} extra_inputs={len(extra_inputs)} outputs={len(names)} "
          f"latency mean={l['mean']:.2f} ms p95={l['p95']:.2f} ms | "
          f"{row['fps_sync']:.1f} img/s (sync) | {batch_fps:.1f} img/s (batch 8)", flush=True)
    bc.exit_now(0)
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    bc.fail("vision", hef, e)
    bc.exit_now(1)
