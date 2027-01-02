"""multi_group_kv - Resident multi-chunk KV-cache LLM runtime for the Hailo-10H.

Ported from wishlist369/gemma4-hailo10h (runtime/g4tbt.py, MIT), generalised away from
Gemma4: any model whose chunks come as per-chunk {name}_prefill.hef / {name}_tbt.hef /
{name}_meta.json triples (see WISHLIST369_RECIPE.md for the full compile pipeline).

Load-bearing facts verified by wishlist369 on a Hailo-10H (Gemma4-E2B, 12 groups resident):
  - All groups are configured ONCE and stay resident: 16 HEFs co-configured on one VDevice
    works ONLY if each chunk got a unique net name + cache_id space (har_cache_rewrite.py).
  - `ConfiguredInferModel._configured_infer_model.update_cache_offset(n_new)` is
    VDevice-GLOBAL (HailoRT CacheManager): call it ONCE per generated token, on the FIRST
    chunk of the chain only, with a small gap (~3 ms) before/after; per-chunk calls
    silently corrupt the KV stream (cos 0.986 -> 0.774 measured).
  - Attention masks are explicit [nq, CS] 0/1 tiles over the head dim: cache slots hold the
    trailing n_cache_valid tokens, current slots are causal, sliding windows cut by distance.
  - Chunk chaining: each chunk's kv_out rows (current block) feed the next chunk's kv inputs;
    the last chunk's hidden output is the running residual stream.
  - The prefill->tbt KV handoff is the unsolved piece upstream; `mode="tbtonly"` runs the
    prompt one token at a time through the tbt groups as a correct-but-slower workaround.

Usage (device):
  python multi_group_kv.py --chunks k00,k01,... --dir build/ --prompt "..." --max-new 32
  python multi_group_kv.py --chunks ... --mode prefill
  python multi_group_kv.py --selftest        (no hardware: runs the mask/inputs math only)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from ugen300.device import UGenDevice, exit_now, get_device  # noqa: E402

ATTENTION_TYPES = ("sliding_attention", "full_attention")


def mask_block(nq: int, n_cache_valid: int, cur_valid: int, q_idx: List[int], cs: int,
               win: int, order: str = "cache_first", n_heads: int = 8) -> np.ndarray:
    """[nq, CS] 0/1 mask, tiled over heads.

    Cache slots: the trailing n_cache_valid positions are the most recent tokens; slot j
    (counted from the newest) sits j+1 tokens before the block's first token, so its distance
    to query qi is qi + j + 1. Current slots: causal, and sliding windows cut by distance.
    """
    width = nq
    nc = cs - width
    m = np.zeros((nq, cs), np.float32)
    for r in range(nq):
        qi = q_idx[r]
        cache = np.zeros(nc, np.float32)
        if n_cache_valid > 0:
            j = np.arange(n_cache_valid)
            dist = (qi if qi >= 0 else 0) + j + 1
            cache[nc - 1 - j] = (dist < win).astype(np.float32)
        cur = np.zeros(width, np.float32)
        if qi >= 0:
            cur[: min(qi + 1, cur_valid)] = 1.0
            cur[: qi + 1] *= ((qi - np.arange(qi + 1)) < win)
        else:
            cur[0] = 1.0
        m[r] = np.concatenate([cache, cur]) if order == "cache_first" else np.concatenate([cur, cache])
    return np.tile(m, (1, n_heads))


class ChunkGroup:
    """One network group (prefill width P or tbt width 1) of one chunk, resident bindings.

    `raw` exposes the private ConfiguredInferModel handle used for the VDevice-global
    update_cache_offset (the public Python API does not expose it in HailoRT 5.5.0).
    """

    def __init__(self, vdevice: Any, hef_path: str | Path, meta: dict[str, Any]) -> None:
        from hailo_platform import HEF, FormatType

        self.meta = meta
        ng = HEF(str(hef_path)).get_network_group_names()[0]
        self.im = vdevice.create_infer_model(str(hef_path), ng)
        for n in self.im.input_names:
            self.im.input(n).set_format_type(FormatType.FLOAT32)
        for n in self.im.output_names:
            self.im.output(n).set_format_type(FormatType.FLOAT32)
        # private in 5.5.0 (pyhailort exposes _set_enable_kv_cache only)
        self.im._set_enable_kv_cache(True)
        t0 = time.perf_counter()
        self.cim = self.im.configure()
        self.cfg_ms = (time.perf_counter() - t0) * 1e3
        self.raw = self.cim._configured_infer_model
        self.b = self.cim.create_bindings()
        self.outs = {n: np.zeros(self.im.output(n).shape, np.float32) for n in self.im.output_names}
        for n in self.outs:
            self.b.output(n).set_buffer(self.outs[n])
        # map meta input names (hn-scoped) to vstream names (suffix match)
        self.in_map: Dict[str, str] = {}
        for orig, hn in meta["inputs"].items():
            suf = "/" + hn.split("/")[-1]
            cand = [n for n in self.im.input_names if n.endswith(suf)]
            if not cand:
                raise RuntimeError(f"meta input {orig} ({hn}) has no vstream among {self.im.input_names}")
            self.in_map[orig] = cand[0]
        outs = list(self.im.output_names)
        self.out_order = [self._match_out(ln, outs, i) for i, ln in enumerate(meta["outputs"])]

    @staticmethod
    def _match_out(ln: str, outs: List[str], i: int) -> str:
        suf = ln.split("/")[-1]
        cand = [n for n in outs if n.endswith(suf) or n.endswith(suf.replace("output_", ""))]
        return cand[0] if cand else outs[i]

    def run(self, X: Dict[str, np.ndarray], n_new: int, upd: str = "before", first: bool = True,
            last: bool = True, gap_s: float = 0.003, timeout_ms: int = 10000) -> List[np.ndarray]:
        # update_cache_offset is VDevice-global: only the chain's first chunk may call it
        for orig, hn in self.in_map.items():
            arr = np.ascontiguousarray(np.asarray(X[orig], np.float32).reshape(self.im.input(hn).shape))
            self.b.input(hn).set_buffer(arr)
        if upd == "before" and first:
            self.raw.update_cache_offset(n_new)
            time.sleep(gap_s)
        self.cim.run([self.b], timeout_ms)
        if last:
            time.sleep(gap_s)
        if upd == "after" and last:
            self.raw.update_cache_offset(n_new)
            time.sleep(gap_s)
        return [self.outs[n] for n in self.out_order]


class MultiGroupKVRuntime:
    """N chunks x (prefill + tbt) resident groups with the global-offset discipline."""

    def __init__(self, chunk_names: List[str], chunks_dir: str | Path,
                 device: Optional[UGenDevice] = None, mode: str = "tbtonly",
                 upd: str = "before", gap_s: float = 0.003, cs: int = 512) -> None:
        self.device = device or get_device()
        self.mode = mode
        self.upd = upd
        self.gap_s = gap_s
        self.cs = cs  # cache width (tokens) the HEFs were compiled for, per attention group
        chunks_dir = Path(chunks_dir)
        self.metas = [json.loads((chunks_dir / f"{n}_meta.json").read_text(encoding="utf-8")) for n in chunk_names]
        vd = self.device.vdevice
        t0 = time.perf_counter()
        self.prefill: List[ChunkGroup] = []
        self.tbt: List[ChunkGroup] = []
        if mode == "prefill":
            self.prefill = [ChunkGroup(vd, chunks_dir / f"{n}_prefill.hef", m)
                            for n, m in zip(chunk_names, self.metas)]
        self.tbt = [ChunkGroup(vd, chunks_dir / f"{n}_tbt.hef", m)
                    for n, m in zip(chunk_names, self.metas)]
        self.configure_s = time.perf_counter() - t0
        self.kv_cur: Dict[str, np.ndarray] = {}

    def build_inputs(self, net: ChunkGroup, ids_blk: List[int], pos0: int, n_prev: int,
                     width: int, emb: np.ndarray, ple: np.ndarray, rope_fn, ple_per_layer: int,
                     sliding_win: int = 4096, n_heads: int = 8, order: str = "cache_first") -> Dict[str, np.ndarray]:
        """Chunk-block inputs (prefill width=P or tbt width=1); ids_blk right-padded to width."""
        meta = net.meta
        n = len(ids_blk)
        X: Dict[str, np.ndarray] = {}
        if "inputs_embeds" in meta["inputs"]:
            e = np.zeros((width, emb.shape[-1]), np.float32)
            e[:n] = emb
            X["inputs_embeds"] = e
        for i in meta.get("blocks", []):
            if f"ple_{i}" in meta["inputs"]:
                p_ = np.zeros((width, ple_per_layer), np.float32)
                p_[:n] = ple[:, i * ple_per_layer:(i + 1) * ple_per_layer]
                X[f"ple_{i}"] = p_
        if "per_layer_inputs" in meta["inputs"] and len(ple):
            p_ = np.zeros((width, ple.shape[-1]), np.float32)
            p_[:n] = ple[:n]
            X["per_layer_inputs"] = p_
        pos = np.arange(pos0, pos0 + width)
        q_idx = [r if r < n else -1 for r in range(width)]
        for t in ATTENTION_TYPES:
            mk = [k for k in meta["inputs"] if k.startswith(f"mask_{t}")]
            if not mk:
                continue
            win = sliding_win if t == "sliding_attention" else 10 ** 9
            m_ = mask_block(width, n_prev, n, q_idx, cs=self.cs, win=win, order=order, n_heads=n_heads)
            for k in mk:
                X[k] = m_
            cs_cos, sn_sin = rope_fn(pos, t)
            for k_ in meta["inputs"]:
                if k_.startswith(f"k_cos_{t}"):
                    X[k_] = cs_cos
                elif k_.startswith(f"k_sin_{t}"):
                    X[k_] = sn_sin
                elif k_.startswith(f"q_cos_{t}"):
                    X[k_] = np.tile(cs_cos, (1, n_heads))
                elif k_.startswith(f"q_sin_{t}"):
                    X[k_] = np.tile(sn_sin, (1, n_heads))
        for k in meta["inputs"]:
            if k.startswith("kv_"):
                src = self.kv_cur.get(k)
                if src is not None:
                    z = np.zeros((width, src.shape[-1]), np.float32)
                    z[:n] = src.reshape(-1, src.shape[-1])[:n]
                    X[k] = z
        if "hidden_in" in meta["inputs"]:
            h_name = net.in_map["hidden_in"]
            h_shape = tuple(int(d) for d in net.im.input(h_name).shape)  # [width, D]
            X["hidden_in"] = np.zeros(h_shape, np.float32)
            X["hidden_in"][:n] = np.asarray(emb).reshape(-1, h_shape[-1])[:n]
        return X

    def chain(self, nets: List[ChunkGroup], ids_blk: List[int], pos0: int, n_prev: int, width: int,
              hidden0: np.ndarray, ple: np.ndarray, rope_fn, ple_per_layer: int,
              sliding_win: int = 4096, n_heads: int = 8, order: str = "cache_first") -> tuple[np.ndarray, float]:
        """Run one block through the chunk chain; returns (last hidden [width, D], ms)."""
        t0 = time.perf_counter()
        hidden = hidden0
        for net in nets:
            X = self.build_inputs(net, ids_blk, pos0, n_prev, width, hidden, ple, rope_fn,
                                  ple_per_layer, sliding_win, n_heads, order)
            outs = net.run(X, len(ids_blk), upd=self.upd, first=net is nets[0], last=net is nets[-1],
                           gap_s=self.gap_s)
            hidden = outs[0].reshape(width, -1)
            for i, src in enumerate(net.meta.get("kv_out", [])):
                self.kv_cur[f"kv_k_{src}"] = outs[1 + 2 * i].reshape(width, -1)[: len(ids_blk)].copy()
                self.kv_cur[f"kv_v_{src}"] = outs[2 + 2 * i].reshape(width, -1)[: len(ids_blk)].copy()
        return hidden, (time.perf_counter() - t0) * 1e3

    def prefill_prompt(self, ids: List[int], emb_fn, ple_fn, rope_fn, ple_per_layer: int,
                       block: int = 96, **kw) -> np.ndarray:
        """Prompt through the chain; returns the last token's hidden state."""
        self.kv_cur = {}
        pos = 0
        last_hidden = None
        while pos < len(ids):
            n = min(block, len(ids) - pos)
            blk = ids[pos:pos + n]
            h, ms = self.chain(self.prefill, blk, pos, pos, block, emb_fn(blk), ple_fn(blk),
                               rope_fn, ple_per_layer, **kw)
            last_hidden = h[n - 1].copy()
            pos += n
            print(f"prefill block {pos - n}..{pos - 1} ({n} tok) {ms:.0f} ms", flush=True)
        return last_hidden

    def generate_tbt(self, prompt_ids: List[int], emb_fn, ple_fn, rope_fn, decode_fn, logit_fn,
                     final_norm_fn=None, max_new: int = 32, temperature: float = 0.0,
                     head_mode: str = "chunk", ple_per_layer: int = 0, **kw) -> Dict[str, Any]:
        """tbtonly generation: the prompt itself runs 1 token at a time (upstream handoff workaround)."""
        rng = np.random.default_rng(0)
        out_ids: List[int] = []
        t_all = time.perf_counter()
        ms_list: List[float] = []
        self.kv_cur = {}
        h = None
        for t_idx, tok in enumerate(prompt_ids + [-1]):  # -1 = generation phase marker
            if t_idx < len(prompt_ids):
                ids_blk = [tok]
            else:
                break
            e = emb_fn(ids_blk)
            h, ms = self.chain(self.tbt, ids_blk, t_idx, t_idx, 1, e, ple_fn(ids_blk), rope_fn, ple_per_layer, **kw)
            ms_list.append(ms)
            if t_idx % 16 == 0:
                print(f"prefill(tbt) tok {t_idx}/{len(prompt_ids)} {ms:.1f} ms", flush=True)
        n_gen = 0
        nxt = None
        for step in range(max_new):
            hn_ = h
            if head_mode == "chunk" and final_norm_fn is not None:
                hn_ = final_norm_fn(h)
            z = logit_fn(hn_)
            probs = z.astype(np.float64)
            probs = np.exp(probs - probs.max())
            probs /= probs.sum()
            nxt = int(rng.choice(len(probs), p=probs)) if temperature > 0 else int(probs.argmax())
            out_ids.append(nxt)
            n_gen += 1
            if nxt in getattr(self, "eos_ids", ()):
                break
            e = emb_fn([nxt])
            h, ms = self.chain(self.tbt, [nxt], len(prompt_ids) + step, len(prompt_ids) + step, 1,
                               e, ple_fn([nxt]), rope_fn, ple_per_layer, **kw)
            ms_list.append(ms)
            print(f"[{step}] id {nxt} {decode_fn([nxt])!r} tbt {ms:.1f} ms", flush=True)
        return {"text": decode_fn(out_ids), "tokens": out_ids,
                "ms_per_tok": round(float(np.mean(ms_list)), 1) if ms_list else 0.0,
                "total_s": round(time.perf_counter() - t_all, 2)}


def selftest() -> None:
    """Hardware-free checks of the ported mask math (the load-bearing piece).

    Layout: cs=8, width=2 -> nc=6 cache slots + 2 current slots; n_heads=1 row of the tile.
    Cache validity: slot nc-1-j holds the token j+1 before the block start, so its distance
    to query qi is qi+j+1; current slots are causal.
    """
    m = mask_block(2, 3, 2, [0, 1], cs=8, win=4, n_heads=1)
    assert m.shape == (2, 8)
    # query 0: valid cache slots sit at nc-1-j = 5,4,3 with distances 1,2,3 (< 4) -> visible
    r0 = m[0]
    assert r0[:3].sum() == 0 and r0[3:6].sum() == 3, r0
    assert r0[6] == 1.0 and r0[7] == 0.0, r0  # causal current part
    # query 1: distances 2,3,4 -> the oldest slot (index 3, distance 4) is cut by win=4
    r1 = m[1]
    assert r1[4] == 1.0 and r1[5] == 1.0 and r1[3] == 0.0, r1
    assert r1[6] == 1.0 and r1[7] == 1.0, r1
    # tighter window cuts more: cs=8, width=1 -> nc=7 cache slots; win=2 keeps only the
    # newest slot (j=0, distance 1) at index nc-1=6; distances 2,3 (indices 5,4) are cut
    m2 = mask_block(1, 3, 1, [0], cs=8, win=2, n_heads=1)
    assert m2[0][6] == 1.0 and m2[0][4:6].sum() == 0.0, m2[0]
    assert m2[0][7] == 1.0, m2[0]  # causal current slot
    # order variant mirrors the halves
    m3 = mask_block(1, 2, 1, [0], cs=4, win=10 ** 9, order="cur_first", n_heads=1)
    assert m3[0][:2].sum() == 1.0 and m3[0][2:].sum() == 2.0
    print("[multi_group_kv] selftest OK (mask math)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chunks", help="comma-separated chunk names (files {name}_{prefill,tbt}.hef)")
    ap.add_argument("--dir", default="build", help="directory holding the chunk HEFs + meta JSONs")
    ap.add_argument("--prompt", default="Résume ce projet en une phrase.")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--mode", default="tbtonly", choices=["tbtonly", "prefill"])
    ap.add_argument("--upd", default="before", choices=["before", "after"],
                    help="when to call the VDevice-global update_cache_offset")
    ap.add_argument("--gap", type=float, default=0.003, help="sleep around update_cache_offset")
    ap.add_argument("--P", type=int, default=96, help="prefill block width")
    ap.add_argument("--cs", type=int, default=512, help="cache size (tokens) the HEFs were built for")
    ap.add_argument("--selftest", action="store_true", help="mask-math selftest, no hardware")
    a = ap.parse_args()

    if a.selftest:
        selftest()
        exit_now(0)
        return
    if not a.chunks:
        print("--chunks required (or --selftest)")
        exit_now(2)
        return

    dev = UGenDevice()
    rt = MultiGroupKVRuntime(a.chunks.split(","), a.dir, device=dev, mode=a.mode, upd=a.upd, gap_s=a.gap)
    print(f"configured {len(a.chunks.split(','))} chunks ({a.mode}) in {rt.configure_s:.1f}s; "
          f"cfg ms prefill {[round(x.cfg_ms) for x in rt.prefill]} tbt {[round(x.cfg_ms) for x in rt.tbt]}",
          flush=True)
    print("NOTE: host-side embed/ple/rope/logits helpers are model-specific — see "
          "WISHLIST369_RECIPE.md and repos/gemma4-hailo10h/runtime/g4rt_host.py for the host "
          "side of a given model; this CLI drives the device groups only.", flush=True)
    dev.telemetry()
    exit_now(0)


if __name__ == "__main__":
    main()
