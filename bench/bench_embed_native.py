"""bench_embed_native.py - A/B FLOAT32 vs native UINT8 I/O on minilm_l6_v2_fixed and multilingual_e5_small.

2.3 (REMAINING_WORKSTREAMS): loading two InferModel objects (FLOAT32 + UINT8) in the SAME process
crashed with 0xC0000409, so this driver now runs every phase in its own short-lived subprocess:
  - phase `f32`  : NpuEmbedder FLOAT32 async pipeline -> chunks/s + reference embeddings (.npy)
  - phase `u8`   : native UINT8 InferModel, sync then run_async -> chunks/s + cos vs reference
The parent never opens the VDevice. A phase that crashes (exit code != 0) is reported as such
without poisoning the other phases, which isolates "double InferModel" vs "UINT8 run_async".

Usage: python bench/bench_embed_native.py [--models minilm_l6_v2_fixed,multilingual_e5_small]
Output: bench/results/embed_native_uint8_ab.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "bench" / "results"

MODELS = {
    "minilm_l6_v2_fixed": (
        ROOT / "custom_models/_downloads/minilm_l6_v2_fixed/build/minilm_l6_v2_fixed.hef",
        ROOT / "custom_models/embed_tables/minilm_l6_v2_tables.npz",
        ROOT / "custom_models/embed_tables/minilm_l6_v2_tokenizer.json",
    ),
    "multilingual_e5_small": (
        ROOT / "custom_models/_downloads/multilingual_e5_small/build/multilingual_e5_small.hef",
        ROOT / "custom_models/embed_tables/multilingual_e5_small_tables.npz",
        ROOT / "custom_models/embed_tables/multilingual_e5_small_tokenizer.json",
    ),
}


def run_phase(mode: str, name: str, ref: Path, n: int, depth: int) -> dict:
    """Run one phase in a child process; return its JSON result or a crash record."""
    cmd = [sys.executable, str(ROOT / "bench" / "bench_embed_native.py"),
           "--child", mode, "--model", name, "--ref", str(ref), "--n", str(n), "--depth", str(depth)]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600,
                       encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    last_line = [l for l in p.stdout.splitlines() if l.strip().startswith("__RESULT__")]
    if p.returncode == 0 and last_line:
        out = json.loads(last_line[-1].split("__RESULT__", 1)[1])
        out["phase_s"] = round(dt, 1)
        return out
    tail = ((p.stderr or "") + (p.stdout or ""))[-400:].replace("\n", " | ")
    return {"mode": mode, "model": name, "status": "crashed",
            "returncode": p.returncode, "tail": tail, "phase_s": round(dt, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--n", type=int, default=64, help="texts per phase")
    ap.add_argument("--depth", type=int, default=8)
    a = ap.parse_args()

    rows = []
    for name in [m.strip() for m in a.models.split(",") if m.strip()]:
        hef, tables, tok = MODELS[name]
        ref = ROOT / "_tmp" / f"embed_native_ref_{name}.npy"
        ref.parent.mkdir(parents=True, exist_ok=True)  # le child fait np.save(a.ref) sans créer le dossier
        row: dict = {"model": name}
        f32 = run_phase("f32", name, ref, a.n, a.depth)
        u8 = run_phase("u8", name, ref, a.n, a.depth)
        row["float32_chunks_s"] = f32.get("chunks_s")
        row["uint8_sync_chunks_s"] = u8.get("uint8_sync_chunks_s")
        row["uint8_async_chunks_s"] = u8.get("uint8_async_chunks_s")
        row["cos_vs_float32"] = u8.get("cos_vs_float32")
        if row["float32_chunks_s"] and row["uint8_async_chunks_s"]:
            row["uint8_speedup_vs_f32"] = round(row["uint8_async_chunks_s"] / row["float32_chunks_s"], 2)
        row["float32_phase"] = f32
        row["uint8_phase"] = u8
        rows.append(row)
        print(f"[embed-native] {json.dumps(row, ensure_ascii=False)}", flush=True)

    crashed = [r for r in rows if r.get("uint8_phase", {}).get("status") == "crashed"
               or r.get("float32_phase", {}).get("status") == "crashed"]
    out = {
        "status": "ok" if not crashed else "partial (see crashed phases)",
        "hailo_rt": "5.5.0",
        "isolation": "one VDevice per subprocess (2.3: FLOAT32 + UINT8 InferModel in the same "
                     "process crashed 0xC0000409)",
        "rows": rows,
    }
    p = RES / "embed_native_uint8_ab.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


def child() -> None:
    """One VDevice, one model, one mode; prints a single JSON line and exit_now()s."""
    import argparse as _ap

    import numpy as np

    ap = _ap.ArgumentParser()
    ap.add_argument("--child", required=True, choices=["f32", "u8"])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--ref", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--depth", type=int, default=8)
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    from ugen300.device import UGenDevice, exit_now
    from ugen300.embeddings import NpuEmbedder, build_attention_mask, mean_pool_l2

    hef, tables, tok = MODELS[a.model]
    texts = ["The ASUS UGen300 USB AI accelerator uses a Hailo-10H NPU."] * a.n
    dev = UGenDevice()
    dev.open()
    res: dict = {"mode": a.child, "model": a.model}

    if a.child == "f32":
        ef = NpuEmbedder(hef, tables_npz=tables, tokenizer_json=tok, device=dev)
        ef.embed_async(texts[:4], depth=4)
        t0 = time.perf_counter()
        vf = ef.embed_async(texts, depth=a.depth)
        res["chunks_s"] = round(a.n / (time.perf_counter() - t0), 1)
        np.save(a.ref, vf)
    else:
        # 2.3: tokenizer + embedding tables WITHOUT a second InferModel in this process —
        # the FLOAT32 NpuEmbedder lives only in the f32 child (0xC0000409 isolation).
        import collections

        from tokenizers import Tokenizer

        from ugen300.embeddings import compute_position_ids

        data = np.load(str(tables))
        _word = data["word_embeddings"]
        _pos = data["position_embeddings"].astype(np.float32)
        _type = data["token_type_embeddings"].astype(np.float32)
        _ln_w = data["ln_weight"].astype(np.float32)
        _ln_b = data["ln_bias"].astype(np.float32)
        _ln_eps = float(data["ln_eps"][0])
        pad_id, pos_offset = 0, 0
        if "pad_id" in data and "pos_offset" in data:
            pad_id, pos_offset = int(data["pad_id"][0]), int(data["pos_offset"][0])
        elif _word.shape[0] > 100000 or "e5" in Path(hef).stem.lower() or "xlm" in Path(hef).stem.lower():
            pad_id, pos_offset = 1, 2
        tokz = Tokenizer.from_file(str(tok))
        tokz.enable_truncation(max_length=128)
        tokz.enable_padding(length=128, pad_id=pad_id)

        def lookup_and_norm(ids: np.ndarray, tids: np.ndarray) -> np.ndarray:
            pos_ids = np.clip(compute_position_ids(ids, pad_id=pad_id, pos_offset=pos_offset),
                              0, _pos.shape[0] - 1)
            x = (_word[ids].astype(np.float32) + _pos[pos_ids]
                 + _type[np.clip(tids, 0, _type.shape[0] - 1)])
            mean = x.mean(axis=-1, keepdims=True)
            var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
            x = (x - mean) / np.sqrt(var + _ln_eps)
            return x * _ln_w + _ln_b

        im = dev.vdevice.create_infer_model(str(hef))
        cm = im.configure()
        dev.keep(im, cm)
        hi = [i for i in im.inputs if i.shape[-1] == 384][0]
        mi = [i for i in im.inputs if i.shape[-1] != 384][0]
        oo = im.output()
        hs, hz = float(hi.quant_infos[0].qp_scale), float(hi.quant_infos[0].qp_zp)
        ms, mz = float(mi.quant_infos[0].qp_scale), float(mi.quant_infos[0].qp_zp)
        os_, oz = float(oo.quant_infos[0].qp_scale), float(oo.quant_infos[0].qp_zp)

        def prep(slot_hb, slot_mb, text: str) -> None:
            enc = tokz.encode(text)
            ids = np.array(enc.ids, np.int64)
            tids = np.array(enc.type_ids, np.int64)
            mask = np.array(enc.attention_mask, np.float32)
            emb = lookup_and_norm(ids, tids).reshape(hi.shape)
            mf = build_attention_mask(mask, 128, 12, -30.0, tuple(int(d) for d in mi.shape))
            np.copyto(slot_hb, np.clip(np.round(emb / hs + hz), 0, 255).astype(np.uint8))
            np.copyto(slot_mb, np.clip(np.round(mf / ms + mz), 0, 255).astype(np.uint8))

        # --- sync run() ---
        hb = np.empty(hi.shape, dtype=np.uint8)
        mb = np.empty(mi.shape, dtype=np.uint8)
        ob = np.empty(oo.shape, dtype=np.uint8)
        b = cm.create_bindings(input_buffers={hi.name: hb, mi.name: mb},
                               output_buffers={oo.name: ob})
        prep(hb, mb, texts[0])
        cm.run([b], 10000)  # warmup
        t0 = time.perf_counter()
        for t in texts:
            prep(hb, mb, t)
            cm.run([b], 10000)
        res["uint8_sync_chunks_s"] = round(a.n / (time.perf_counter() - t0), 1)

        # --- async run_async() with a depth-slot pool ---
        pool = []
        for _ in range(a.depth):
            hb2 = np.empty(hi.shape, dtype=np.uint8)
            mb2 = np.empty(mi.shape, dtype=np.uint8)
            ob2 = np.empty(oo.shape, dtype=np.uint8)
            b2 = cm.create_bindings(input_buffers={hi.name: hb2, mi.name: mb2},
                                    output_buffers={oo.name: ob2})
            dev.keep(b2, hb2, mb2, ob2)
            pool.append((b2, hb2, mb2, ob2))

        def run_async_all(items: list[str]) -> np.ndarray:
            out = [None] * len(items)
            q = collections.deque()
            sub = done = 0
            errs: list[BaseException] = []

            def on_done(completion_info=None, **_kw):
                # pyhailort 5.5.0 appelle le callback par MOT CLÉ : callback(completion_info=...)
                # (pyhailort.py callback_wrapper) — l'ancienne signature positionnelle on_done(ci)
                # levait TypeError → abort (rc -6). Les phases u8 n'avaient jamais abouti (ni Windows
                # 0xC0000409, ni Linux).
                if completion_info is not None and completion_info.exception is not None:
                    errs.append(completion_info.exception)

            while done < len(items):
                while sub < len(items) and len(q) < a.depth:
                    slot = sub % a.depth
                    _b, hb3, mb3, ob3 = pool[slot]
                    prep(hb3, mb3, items[sub])
                    cm.wait_for_async_ready(timeout_ms=10000)
                    job = cm.run_async([pool[slot][0]], on_done)
                    q.append((sub, slot, np.array(tokz.encode(items[sub]).attention_mask, np.float32), ob3, job))
                    sub += 1
                idx, slot, mask, ob4, job = q.popleft()
                job.wait(10000)
                if errs:
                    raise RuntimeError(f"native async err: {errs[0]}")
                h = (ob4.astype(np.float32) - oz) * os_
                out[idx] = mean_pool_l2(h.reshape(128, 384), mask)
                done += 1
            return np.stack(out, axis=0)

        run_async_all(texts[:4])  # warmup
        t0 = time.perf_counter()
        vu = run_async_all(texts)
        res["uint8_async_chunks_s"] = round(a.n / (time.perf_counter() - t0), 1)
        ref_p = Path(a.ref)
        if ref_p.exists():
            vf = np.load(ref_p)
            res["cos_vs_float32"] = round(float(np.mean(np.sum(vf * vu, axis=1))), 6)

    print("__RESULT__" + json.dumps(res, ensure_ascii=False), flush=True)
    exit_now(0)


if __name__ == "__main__":
    if "--child" in sys.argv:
        child()
    else:
        main()
