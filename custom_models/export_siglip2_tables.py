"""export_siglip2_tables.py - 3.1: host tables for the SigLIP-2 TEXT tower on the UGen300.

The NPU text HEF (models/zoo_bench/siglip2_b_32_256_text_encoder.hef) takes PRE-EMBEDDED
tokens as input: [1, 64, 768] (token_embedding[ids] + position_embedding), and outputs the
pooled/projected text embedding [1, 1, 768]. This script builds the host-side embedding
tables + tokenizer from `google/siglip2-base-patch16-256` WITHOUT PyTorch: ranged HTTP GETs
on the safetensors file (header -> offsets -> only the needed tensors), saved as float16 npz
like the BERT embedder tables.

  python custom_models/export_siglip2_tables.py --list      # inspect tensor names
  python custom_models/export_siglip2_tables.py             # build npz + tokenizer.json

Output: custom_models/embed_tables/siglip2_b32_text_tables.npz
        custom_models/embed_tables/siglip2_b32_tokenizer.json
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "google/siglip2-base-patch32-256"  # MUST match the zoo HEFs: siglip2_b_32_256 = patch32
BASE = f"https://huggingface.co/{REPO}/resolve/main"
ST = f"{BASE}/model.safetensors"
OUT_NPZ = ROOT / "custom_models" / "embed_tables" / "siglip2_b32_text_tables.npz"
OUT_TOK = ROOT / "custom_models" / "embed_tables" / "siglip2_b32_tokenizer.json"

HDR_KEY = "__metadata__"


def _get(url: str, rng: tuple[int, int] | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ugen300-lab/1.0"})
    if rng is not None:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1] - 1}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _header() -> tuple[int, dict]:
    """(header_len, {name: {dtype, shape, data_offsets}}) via one ranged GET."""
    first = _get(ST, (0, 8 + 200_000))
    (hlen,) = struct.unpack("<Q", first[:8])
    if 8 + hlen > len(first):  # huge header: refetch exactly
        first = _get(ST, (0, 8 + hlen))
    hdr = json.loads(first[8:8 + hlen].decode("utf-8"))
    hdr.pop(HDR_KEY, None)
    return 8 + hlen, hdr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print the safetensors tensor map")
    a = ap.parse_args()

    base_off, hdr = _header()
    print(f"[siglip2] {len(hdr)} tensors in model.safetensors", flush=True)
    if a.list:
        for n, m in sorted(hdr.items()):
            print(f"  {n:70s} {m['dtype']:8s} {m['shape']}")
        return

    def find(*frags: str) -> str:
        cands = [n for n in hdr if all(f in n for f in frags)]
        if len(cands) != 1:
            raise SystemExit(f"[siglip2] ambiguous {frags}: {cands[:8]}")
        return cands[0]

    tok_name = find("text_model.embeddings.token_embedding.weight")
    pos_name = find("text_model.embeddings.position_embedding.weight")
    ln_name_w = find("text_model.final_layer_norm.weight")
    ln_name_b = find("text_model.final_layer_norm.bias")
    head_name_w = find("text_model.head.weight")
    head_name_b = find("text_model.head.bias")
    pull = [tok_name, pos_name, ln_name_w, ln_name_b, head_name_w, head_name_b]
    print(f"[siglip2] pulling {', '.join(pull)}", flush=True)

    import numpy as np

    DT = {"F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "I64": np.dtype("<i8"),
          "I32": np.dtype("<i4"), "U8": np.uint8}

    blobs = {}
    for name in pull:
        off0, off1 = hdr[name]["data_offsets"]
        raw = _get(ST, (base_off + off0, base_off + off1))
        dt = DT[hdr[name]["dtype"]]
        blobs[name] = np.frombuffer(raw, dtype=dt, count=int(np.prod(hdr[name]["shape"]))
                                    ).reshape(hdr[name]["shape"])
    tok_emb = blobs[tok_name].astype(np.float16)  # float16 saves 50% RAM (BERT tables convention)
    pos_emb = blobs[pos_name].astype(np.float16)
    vocab, hid = tok_emb.shape
    print(f"[siglip2] vocab={vocab} hidden={hid} pos={pos_emb.shape}", flush=True)
    assert hid == 768 and pos_emb.shape[0] == 64, \
        f"unexpected shapes {tok_emb.shape}/{pos_emb.shape} (expect 64x768 positions)"

    # tokenizer (small file, plain GET) + the pad/eos ids read back from it
    print(f"[siglip2] downloading tokenizer.json", flush=True)
    OUT_TOK.write_bytes(_get(f"{BASE}/tokenizer.json"))
    tj = json.loads(OUT_TOK.read_text(encoding="utf-8"))
    tok_id_map = {t["content"]: t["id"] for t in tj.get("model", {}).get("vocab", [])
                  if isinstance(t, dict) and "content" in t and "id" in t}
    added = tj.get("added_tokens") or []
    added_map = {t["content"]: t["id"] for t in added}
    # siglip2-base-patch32-256 uses GEMMA-style specials: <pad>=0, <eos>=1 (NOT CLIP's
    # <|pad|>/<|endoftext|> — verified against AutoTokenizer: pad=0, eos=1, no bos prefix)
    pad_id = added_map.get("<pad>", tok_id_map.get("<pad>"))
    eos_id = added_map.get("<eos>", tok_id_map.get("<eos>"))
    if pad_id is None or eos_id is None:
        raise SystemExit(f"[siglip2] cannot resolve pad/eos in tokenizer.json (pad={pad_id} eos={eos_id})")
    print(f"[siglip2] pad_id={pad_id} eos_id={eos_id}", flush=True)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ,
                        token_embeddings=tok_emb,
                        position_embeddings=pos_emb,
                        final_ln_weight=blobs[ln_name_w].astype(np.float32),
                        final_ln_bias=blobs[ln_name_b].astype(np.float32),
                        head_weight=blobs[head_name_w].astype(np.float32).T,  # [out, in] HF -> [in, out]
                        head_bias=blobs[head_name_b].astype(np.float32),
                        pad_id=np.array([pad_id], dtype=np.int64),
                        eos_id=np.array([eos_id], dtype=np.int64))
    print(f"[siglip2] saved {OUT_NPZ} ({OUT_NPZ.stat().st_size/1e6:.1f} MB) + {OUT_TOK}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
