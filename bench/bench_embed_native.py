"""bench_embed_native.py - A/B FLOAT32 vs native UINT8 I/O on minilm_l6_v2_fixed and multilingual_e5_small."""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ugen300.device import UGenDevice, exit_now  # noqa: E402
from ugen300.embeddings import NpuEmbedder, build_attention_mask, mean_pool_l2  # noqa: E402


def bench_one(dev, name: str, hef: Path, tables: Path, tok: Path, n: int = 64, depth: int = 8) -> dict:
    texts = ["The ASUS UGen300 USB AI accelerator uses a Hailo-10H NPU."] * n
    ef = NpuEmbedder(hef, tables_npz=tables, tokenizer_json=tok, device=dev)
    ef.embed_async(texts[:4], depth=4)
    t0 = time.perf_counter()
    vf = ef.embed_async(texts, depth=depth)
    f32_s = time.perf_counter() - t0

    # Native UINT8 InferModel
    im = dev.vdevice.create_infer_model(str(hef))
    cm = im.configure()
    dev.keep(im, cm)
    hi = [i for i in im.inputs if i.shape[-1] == 384][0]
    mi = [i for i in im.inputs if i.shape[-1] != 384][0]
    oo = im.output()
    hs, hz = float(hi.quant_infos[0].qp_scale), float(hi.quant_infos[0].qp_zp)
    ms, mz = float(mi.quant_infos[0].qp_scale), float(mi.quant_infos[0].qp_zp)
    os_, oz = float(oo.quant_infos[0].qp_scale), float(oo.quant_infos[0].qp_zp)

    pool = []
    for _ in range(depth):
        hb = np.empty(hi.shape, dtype=np.uint8)
        mb = np.empty(mi.shape, dtype=np.uint8)
        ob = np.empty(oo.shape, dtype=np.uint8)
        b = cm.create_bindings(input_buffers={hi.name: hb, mi.name: mb}, output_buffers={oo.name: ob})
        dev.keep(b, hb, mb, ob)
        pool.append((b, hb, mb, ob))

    # Warmup
    enc0 = ef._tok.encode(texts[0])
    ids0 = np.array(enc0.ids, np.int64)
    tids0 = np.array(enc0.type_ids, np.int64)
    mask0 = np.array(enc0.attention_mask, np.float32)

    def run_native(items: list[str]) -> np.ndarray:
        out = [None] * len(items)
        q = collections.deque()
        sub = 0
        done = 0
        errs = []

        def on_done(ci):
            if ci is not None and ci.exception is not None:
                errs.append(ci.exception)

        while done < len(items):
            while sub < len(items) and len(q) < depth:
                slot = sub % depth
                b, hb, mb, _ob = pool[slot]
                enc = ef._tok.encode(items[sub])
                ids = np.array(enc.ids, np.int64)
                tids = np.array(enc.type_ids, np.int64)
                mask = np.array(enc.attention_mask, np.float32)
                emb = ef._lookup_and_norm(ids, tids).reshape(hi.shape)
                mf = build_attention_mask(mask, 128, 12, -30.0, tuple(int(d) for d in mi.shape))
                np.copyto(hb, np.clip(np.round(emb / hs + hz), 0, 255).astype(np.uint8))
                np.copyto(mb, np.clip(np.round(mf / ms + mz), 0, 255).astype(np.uint8))
                cm.wait_for_async_ready(timeout_ms=10000)
                job = cm.run_async([b], on_done)
                q.append((sub, slot, mask, job))
                sub += 1
            idx, slot, mask, job = q.popleft()
            job.wait(10000)
            if errs:
                raise RuntimeError(f"native async err: {errs[0]}")
            h = (pool[slot][3].astype(np.float32) - oz) * os_
            out[idx] = mean_pool_l2(h.reshape(128, 384), mask)
            done += 1
        return np.stack(out, axis=0)

    run_native(texts[:4])
    t0 = time.perf_counter()
    vu = run_native(texts)
    u8_s = time.perf_counter() - t0
    cos = float(np.mean(np.sum(vf * vu, axis=1)))
    return {
        "model": name,
        "float32_chunks_s": round(n / f32_s, 1),
        "uint8_chunks_s": round(n / u8_s, 1),
        "speedup": round(f32_s / u8_s, 2),
        "cos_vs_float32": round(cos, 6),
    }


def main() -> None:
    dev = UGenDevice()
    dev.open()
    rows = [
        bench_one(
            dev, "minilm_l6_v2_fixed",
            ROOT / "custom_models/_downloads/minilm_l6_v2_fixed/build/minilm_l6_v2_fixed.hef",
            ROOT / "custom_models/embed_tables/minilm_l6_v2_tables.npz",
            ROOT / "custom_models/embed_tables/minilm_l6_v2_tokenizer.json",
        ),
        bench_one(
            dev, "multilingual_e5_small",
            ROOT / "custom_models/_downloads/multilingual_e5_small/build/multilingual_e5_small.hef",
            ROOT / "custom_models/embed_tables/multilingual_e5_small_tables.npz",
            ROOT / "custom_models/embed_tables/multilingual_e5_small_tokenizer.json",
        ),
    ]
    out = {"status": "ok", "hailo_rt": "5.5.0", "rows": rows}
    p = ROOT / "bench/results/embed_native_uint8_ab.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    exit_now(0)


if __name__ == "__main__":
    main()
