"""apps/multimodal_search.py - 3.1 (REMAINING_WORKSTREAMS): SigLIP-2 text->image search on the UGen300.

Both towers run on the NPU, zero PyTorch:
  - image: models/vision/siglip2_b_32_256_image_encoder.hef  (256x256x3 UINT8 -> [768])
  - text : models/zoo_bench/siglip2_b_32_256_text_encoder.hef (pre-embedded tokens [1,64,768]
           UINT16 -> [768]) with host tables from custom_models/export_siglip2_tables.py:
           tokenizer -> ids -> token_emb + pos_emb -> UINT16 quantization.

Modes:
  --index   : (re)build the image index (one .npy of embeddings + file list) over --images globs.
  --query "a photo of a house"  : embed the text on the NPU and rank the index by cosine.
  --validate    : run the built-in query set against bench/assets and report top-1/top-5.
  --head host   : apply text final_layer_norm + head host-side (variant for tower-interface
                  probing; default keeps the raw HEF output).
  --server URL  : use the HTTP API of a running `ugen300 serve` (which owns the VDevice)
                  instead of opening one here (8-N06): /v1/multimodal/embed for both towers
                  (mode=image via image_b64, mode=text via input). --head is ignored.

Usage:
  python apps/multimodal_search.py --index
  python apps/multimodal_search.py --query "a house"
  python apps/multimodal_search.py --query "a house" --tag linux
  python apps/multimodal_search.py --validate
  python apps/multimodal_search.py --query "a house" --server http://127.0.0.1:8499
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IMG_HEF = ROOT / "models" / "vision" / "siglip2_b_32_256_image_encoder.hef"
TXT_HEF = ROOT / "models" / "zoo_bench" / "siglip2_b_32_256_text_encoder.hef"
TABLES = ROOT / "custom_models" / "embed_tables" / "siglip2_b32_text_tables.npz"
TOKJSON = ROOT / "custom_models" / "embed_tables" / "siglip2_b32_tokenizer.json"
INDEX_NPY = ROOT / "bench" / "results" / "siglip2_image_index.npy"
INDEX_JSON = ROOT / "bench" / "results" / "siglip2_image_index.json"

IMAGE_GLOBS = ["bench/assets/vlm_real/images/*.jpg", "bench/assets/zidane.jpg",
               "bench/assets/vlm_real/images/*.png"]

VALIDATE_QUERIES = {
    "a photo of a house": ["photo_house"],
    "an invoice document with numbers": ["invoice"],
    "people playing soccer on a field": ["zidane"],
}


def _l2(v: np.ndarray) -> np.ndarray:
    return v / max(1e-12, float(np.linalg.norm(v)))


class MultimodalSearch:
    def __init__(self, device=None, head: str = "npu") -> None:
        from tokenizers import Tokenizer
        from hailo_platform import FormatType

        # Le paquet ugen300 n'est pas installé dans le venv (pyproject non pip-installé) :
        # depuis apps/ il faut mettre la racine du repo dans sys.path, comme voice_qa.py.
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from ugen300.device import get_device

        self.device = device or get_device()
        self.head_mode = head
        # True -> this process opened the VDevice and must exit via ugen300.device.exit_now.
        self.owns_device = True
        z = np.load(TABLES)
        self._tok_emb = z["token_embeddings"].astype(np.float32)
        self._pos_emb = z["position_embeddings"].astype(np.float32)
        self._ln_w = z["final_ln_weight"].astype(np.float32)
        self._ln_b = z["final_ln_bias"].astype(np.float32)
        self._h_w = z["head_weight"].astype(np.float32)
        self._h_b = z["head_bias"].astype(np.float32)
        self._pad_id = int(z["pad_id"][0])
        self._tok = Tokenizer.from_file(str(TOKJSON))
        self._tok.enable_padding(length=64, pad_id=self._pad_id)
        self._tok.enable_truncation(max_length=64)
        self.mock = self.device.mock

        if self.mock:
            self._rng = np.random.default_rng(42)
            return
        # image tower (UINT8 pixels in, UINT16 embedding out)
        im = self.device.vdevice.create_infer_model(str(IMG_HEF))
        im.input().set_format_type(FormatType.UINT8)
        im.output().set_format_type(FormatType.UINT16)
        self._img_cm = im.configure()
        self._img_in = im.input()
        self._img_out = im.output()
        qi_o = self._img_out.quant_infos[0]
        self._img_os, self._img_oz = float(qi_o.qp_scale), float(qi_o.qp_zp)
        from ugen300.dma import dma_array, dequantize, quantize_f32_to_u16
        self._dq = dequantize
        self._q_u16 = quantize_f32_to_u16
        self._img_in_buf = dma_array(tuple(int(d) for d in self._img_in.shape), np.uint8)
        self._img_out_buf = dma_array(tuple(int(d) for d in self._img_out.shape), np.uint16)
        self._img_b = self._img_cm.create_bindings(
            input_buffers={self._img_in.name: self._img_in_buf},
            output_buffers={self._img_out.name: self._img_out_buf})
        self.device.keep(im, self._img_cm, self._img_b, self._img_in_buf, self._img_out_buf)
        # text tower (UINT16 pre-embedded tokens in, UINT16 embedding out)
        tm = self.device.vdevice.create_infer_model(str(TXT_HEF))
        tm.input().set_format_type(FormatType.UINT16)
        tm.output().set_format_type(FormatType.UINT16)
        self._txt_cm = tm.configure()
        self._txt_in = tm.input()
        self._txt_out = tm.output()
        qi_i = self._txt_in.quant_infos[0]
        self._txt_is, self._txt_iz = float(qi_i.qp_scale), float(qi_i.qp_zp)
        self._txt_inv_is = float(1.0 / self._txt_is)
        qi_o2 = self._txt_out.quant_infos[0]
        self._txt_os, self._txt_oz = float(qi_o2.qp_scale), float(qi_o2.qp_zp)
        self._txt_in_buf = dma_array(tuple(int(d) for d in self._txt_in.shape), np.uint16)
        self._txt_out_buf = dma_array(tuple(int(d) for d in self._txt_out.shape), np.uint16)
        self._txt_b = self._txt_cm.create_bindings(
            input_buffers={self._txt_in.name: self._txt_in_buf},
            output_buffers={self._txt_out.name: self._txt_out_buf})
        self.device.keep(tm, self._txt_cm, self._txt_b, self._txt_in_buf, self._txt_out_buf)

    # ---------- image side ----------
    def embed_image(self, img_path: Path) -> np.ndarray:
        import cv2

        if self.mock:
            v = self._rng.standard_normal(768).astype(np.float32)
            return _l2(v)
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(img_path)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        th, tw = (int(d) for d in self._img_in.shape[:2])
        resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
        np.copyto(self._img_b.input(self._img_in.name).get_buffer(), resized)
        self._img_cm.run([self._img_b], 20000)
        from ugen300.dma import dequantize as _dq
        return _l2(_dq(self._img_out_buf, self._img_os, self._img_oz).reshape(-1))

    # ---------- text side ----------
    def _text_embed_matrix(self, query: str) -> np.ndarray:
        """[64,768] input embeddings for the text HEF. Real tokens: embedding + position.
        Pads: raw pad-token embedding WITHOUT position — empirically validated against HF
        Siglip2 text features (cos 0.97-1.00 vs 0.74 with position embeddings on pads;
        the zoo compile bakes its own pad handling). The tokenizer pads ids to 64, so the
        real/pad split comes from its attention_mask."""
        enc = self._tok.encode(query)
        ids = np.array(enc.ids, np.int64)
        mask = np.array(enc.attention_mask, np.int64)
        e = self._tok_emb[ids] + self._pos_emb[np.arange(len(ids))]
        e[mask == 0] = self._tok_emb[self._pad_id]
        return e

    def embed_text(self, query: str) -> np.ndarray:
        if self.mock:
            v = self._rng.standard_normal(768).astype(np.float32)
            return _l2(v)
        e = self._text_embed_matrix(query)
        from ugen300.dma import dequantize as _dq, quantize_f32_to_u16 as _q16
        _q16(np.ascontiguousarray(e, np.float32), self._txt_inv_is, self._txt_iz, self._txt_in_buf)
        self._txt_cm.run([self._txt_b], 20000)
        return _l2(_dq(self._txt_out_buf, self._txt_os, self._txt_oz).reshape(-1))

    def embed_text_post(self, query: str) -> np.ndarray:
        """Same as embed_text but with host-side final LN + head (variant B)."""
        if self.mock:
            return self.embed_text(query)
        e = self._text_embed_matrix(query)
        from ugen300.dma import dequantize as _dq, quantize_f32_to_u16 as _q16
        _q16(np.ascontiguousarray(e, np.float32), self._txt_inv_is, self._txt_iz, self._txt_in_buf)
        self._txt_cm.run([self._txt_b], 20000)
        v = _dq(self._txt_out_buf, self._txt_os, self._txt_oz).reshape(-1)
        mu = v.mean(axis=-1, keepdims=True)
        var = ((v - mu) ** 2).mean(axis=-1, keepdims=True)
        v = (v - mu) / np.sqrt(var + 1e-5) * self._ln_w + self._ln_b
        v = v @ self._h_w + self._h_b
        return v


class ServerMultimodalSearch:
    """8-N06: --server mode — SigLIP-2 embeddings via the HTTP API of a running
    `ugen300 serve` (which owns the VDevice), urllib only: no hailo_platform import and no
    VDevice in this process, so the app can run while the server holds the module.

    Routes used (both exist server-side): POST /v1/multimodal/embed with mode=image +
    image_b64, or mode=text + input=[text]. The server returns L2-normalized vectors, as
    the SDK path does. Note: --head host (local final_layer_norm+head) has no server route,
    so embed_text_post falls back to the server text embedding.
    """

    owns_device = False

    def __init__(self, base_url: str, api_key: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("UGEN_API_KEY", "")
        self.head_mode = "server"
        self.mock = False

    def _post_json(self, path: str, payload: dict, timeout: float = 300.0) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def embed_text(self, query: str) -> np.ndarray:
        res = self._post_json("/v1/multimodal/embed", {"mode": "text", "input": [query]})
        return _l2(np.asarray(res["data"][0]["embedding"], dtype=np.float32))

    # the host head variant is a local computation; the server text embedding is the raw-HEF
    # equivalent, so --head host degenerates to it in --server mode
    embed_text_post = embed_text

    def embed_image(self, img_path: Path) -> np.ndarray:
        import base64

        b64 = base64.b64encode(Path(img_path).read_bytes()).decode("ascii")
        res = self._post_json("/v1/multimodal/embed", {"mode": "image", "image_b64": b64})
        return _l2(np.asarray(res["data"][0]["embedding"], dtype=np.float32))


def _finish(ms) -> None:
    """Exit skipping HailoRT destructors — only when THIS process opened the VDevice."""
    if getattr(ms, "owns_device", False) and not ms.mock:
        from ugen300.device import exit_now
        exit_now(0)


def _out(name: str, tag: str) -> Path:
    """bench/results/<name>[_<tag>].<ext> (tag from --tag, e.g. linux)."""
    stem, dot, ext = name.partition(".")
    return ROOT / "bench" / "results" / (f"{stem}_{tag}{dot}{ext}" if tag else name)


def build_index(ms: MultimodalSearch, tag: str = "") -> None:
    files = []
    for g in IMAGE_GLOBS:
        files.extend(ROOT.glob(g))
    files = sorted({f.resolve() for f in files})
    vecs = []
    t0 = time.perf_counter()
    for f in files:
        vecs.append(ms.embed_image(f))
    dt = time.perf_counter() - t0
    idx_npy, idx_json = _out("siglip2_image_index.npy", tag), _out("siglip2_image_index.json", tag)
    np.save(idx_npy, np.stack(vecs))
    idx_json.write_text(json.dumps({"files": [str(f.relative_to(ROOT)) for f in files],
                                    "dim": 768, "index_s": round(dt, 2),
                                    "img_s_per_image": round(dt / max(1, len(files)), 3)},
                                   indent=2), encoding="utf-8")
    print(f"[msearch] indexed {len(files)} images in {dt:.2f}s -> {idx_npy}", flush=True)
    for f in files:
        print(f"[msearch]   + {f.name}", flush=True)


def load_index(ms: MultimodalSearch, tag: str = "") -> tuple[list[str], np.ndarray]:
    idx_npy, idx_json = _out("siglip2_image_index.npy", tag), _out("siglip2_image_index.json", tag)
    if not idx_npy.exists():
        build_index(ms, tag)
    files = json.loads(idx_json.read_text(encoding="utf-8"))["files"]
    return files, np.load(idx_npy)


def rank(files: list[str], vecs: np.ndarray, q: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
    cos = vecs @ q
    order = np.argsort(-cos)[:top_k]
    return [(files[i], round(float(cos[i]), 4)) for i in order]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", action="store_true", help="(re)build the image index")
    ap.add_argument("--query", help="text query")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--tag", default="",
                    help="suffix for the output files (e.g. --tag linux -> siglip2_image_index"
                         "_linux.json / siglip2_multimodal_search_linux.json) so a Linux run "
                         "does not overwrite the Windows campaign files")
    ap.add_argument("--head", default="npu", choices=["npu", "host"],
                    help="apply text final_layer_norm+head host-side instead of raw HEF output")
    ap.add_argument("--server", metavar="URL", default="",
                    help="use the HTTP API of a running `ugen300 serve` (e.g. "
                         "http://127.0.0.1:8499) instead of opening the VDevice in this "
                         "process; --index/--query/--validate go through /v1/multimodal/embed")
    ap.add_argument("--api-key", default="",
                    help="API key for --server (env UGEN_API_KEY)")
    a = ap.parse_args()

    if a.server:
        ms = ServerMultimodalSearch(a.server, a.api_key)
    else:
        ms = MultimodalSearch(head=a.head)
    if a.index:
        build_index(ms, a.tag)
        _finish(ms)
        return
    if a.validate:
        files, vecs = load_index(ms, a.tag)
        rows = []
        for qtext, hints in VALIDATE_QUERIES.items():
            q = ms.embed_text_post(qtext) if a.head == "host" else ms.embed_text(qtext)
            top = rank(files, vecs, q, top_k=5)
            hit1 = any(h in top[0][0].lower() for h in hints)
            hit5 = any(h in f.lower() for f, _ in top for h in hints)
            rows.append({"query": qtext, "top1": top[0][0], "top1_cos": top[0][1],
                         "top1_hit": hit1, "top5_hit": hit5, "ranking": top})
            print(f"[msearch] '{qtext}' -> top1={top[0][0]} (cos {top[0][1]}, hit={hit1}) "
                  f"top5_hit={hit5}", flush=True)
        out = {"status": "ok", "head_mode": a.head, "n_images": len(files),
               "top1_recall": round(sum(r["top1_hit"] for r in rows) / len(rows), 3),
               "top5_recall": round(sum(r["top5_hit"] for r in rows) / len(rows), 3),
               "rows": rows}
        out_path = _out("siglip2_multimodal_search.json", a.tag)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[msearch] saved {out_path} "
              f"(top1={out['top1_recall']} top5={out['top5_recall']})", flush=True)
        _finish(ms)
        return
    if a.query:
        files, vecs = load_index(ms, a.tag)
        q = ms.embed_text_post(a.query) if a.head == "host" else ms.embed_text(a.query)
        for f, c in rank(files, vecs, q, top_k=a.top_k):
            print(f"{c:8.4f}  {f}")
        _finish(ms)
        return
    ap.error("one of --index / --query / --validate is required")


if __name__ == "__main__":
    main()
