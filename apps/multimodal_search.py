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

Usage:
  python apps/multimodal_search.py --index
  python apps/multimodal_search.py --query "a house"
  python apps/multimodal_search.py --validate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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
        v = (self._img_out_buf.astype(np.float32) - self._img_oz) * self._img_os
        return _l2(v.reshape(-1))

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
        q16 = np.clip(np.round(e / self._txt_is + self._txt_iz), 0, 65535).astype(np.uint16)
        np.copyto(self._txt_in_buf, q16.reshape(self._txt_in_buf.shape))
        self._txt_cm.run([self._txt_b], 20000)
        v = (self._txt_out_buf.astype(np.float32) - self._txt_oz) * self._txt_os
        return _l2(v.reshape(-1))

    def embed_text_post(self, query: str) -> np.ndarray:
        """Same as embed_text but with host-side final LN + head (variant B)."""
        if self.mock:
            return self.embed_text(query)
        e = self._text_embed_matrix(query)
        q16 = np.clip(np.round(e / self._txt_is + self._txt_iz), 0, 65535).astype(np.uint16)
        np.copyto(self._txt_in_buf, q16.reshape(self._txt_in_buf.shape))
        self._txt_cm.run([self._txt_b], 20000)
        v = (self._txt_out_buf.astype(np.float32) - self._txt_oz) * self._txt_os
        v = v.reshape(-1)
        mu = v.mean(axis=-1, keepdims=True)
        var = ((v - mu) ** 2).mean(axis=-1, keepdims=True)
        v = (v - mu) / np.sqrt(var + 1e-5) * self._ln_w + self._ln_b
        v = v @ self._h_w + self._h_b
        return v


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
    a = ap.parse_args()

    ms = MultimodalSearch(head=a.head)
    from ugen300.device import exit_now
    if a.index:
        build_index(ms, a.tag)
        if not ms.mock:
            exit_now(0)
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
        if not ms.mock:
            exit_now(0)
        return
    if a.query:
        files, vecs = load_index(ms)
        q = ms.embed_text_post(a.query) if a.head == "host" else ms.embed_text(a.query)
        for f, c in rank(files, vecs, q, top_k=a.top_k):
            print(f"{c:8.4f}  {f}")
        if not ms.mock:
            exit_now(0)
        return
    ap.error("one of --index / --query / --validate is required")


if __name__ == "__main__":
    main()
