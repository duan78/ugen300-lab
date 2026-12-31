"""har_cache_rewrite - Multi-chunk KV-cache HAR surgery (ported from wishlist369/gemma4-hailo10h, MIT).

Hailo's DFC numbers `cache_id` from 0 in EVERY chunk HEF. When several KV-cache chunks are
configured on one VDevice simultaneously, the CacheManager collides on those ids
("Cache size mismatch" / NOT_FOUND). Two more requirements discovered by wishlist369
(Gemma4-E2B, 35 layers, 12 resident network groups on a Hailo-10H, ~2.3 tok/s):

  1. The CacheManager registers caches by core-op (network-group) name -> each chunk HEF
     must carry a DISTINCT net name (metadata model_name + hn name), and
  2. `update_cache_offset()` is VDevice-GLOBAL: it moves every registered cache at once.
     Call it ONCE per token (on the first chunk of the chain) — per-chunk calls silently
     corrupt the KV stream (their measured cosine 0.986 -> 0.774).

This tool rewrites a multi-scope KV HAR (as produced by a DFC run with
cache_size / KV enabled and several scopes, e.g. prefill + tbt) so that each extracted
chunk HEF can live resident next to the others:

  python har_cache_rewrite.py src.har dst.har --scope gemma4__tbt \
      --cache-off 16 --net-name g4_c03_tbt            (also --model gemma4 for other models)

Operations (all from the original, generalised away from the gemma4 prefix):
  - keep only the wanted scope(s) layers; duplicate shared `base_layer` weights under the
    kept layer's own name (the base entry is dropped) so the chunk is self-contained;
  - offset every `cache_id` by --cache-off (give each chunk a distinct id space);
  - rename the net (hn name + metadata model_name) with --net-name;
  - rescope the fp-stage artifacts (native.hn / fp.hn / *.npz) so downstream hailo tools
    don't KeyError on the original scope name.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _members_of(har_path: str | Path) -> Dict[str, bytes]:
    with tarfile.open(str(har_path)) as t:
        return {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}


def _detect_prefix(members: Dict[str, bytes]) -> str:
    """Find the model prefix: the one owning the .hn member."""
    for name in members:
        if name.endswith(".hn"):
            return name[: -len(".hn")]
    raise ValueError(f"no '<model>.hn' member found; members: {sorted(members)[:12]}")


def rewrite_har(
    src: str | Path,
    dst: str | Path,
    scopes: List[str],
    cache_off: int = 0,
    net_name: str = "",
    model_prefix: str = "",
) -> dict[str, Any]:
    """Extract `scopes` from a multi-scope KV HAR into a self-contained chunk HAR.

    Returns a summary dict (layers kept, cache ids, npz key counts) for logs/tests.
    """
    members = _members_of(src)
    prefix = model_prefix or _detect_prefix(members)
    hn = json.loads(members[f"{prefix}.hn"])
    layers: Dict[str, Any] = hn["layers"]

    keep = {n: v for n, v in layers.items() if any(n.startswith(sc + "/") for sc in scopes)}
    if not keep:
        raise ValueError(f"no layers match scopes {scopes} in {src} (prefix {prefix!r})")

    # shared-weight duplication: a layer may reference a base_layer outside the scope;
    # copy its weights under the kept layer's name and drop the reference.
    bases: Dict[str, str] = {}
    for n, v in keep.items():
        b = v.get("base_layer")
        if b and b != n:
            bases[n] = b
        v.pop("base_layer", None)
    for n, v in keep.items():
        for i in v.get("input", []):
            if not any(i.startswith(sc + "/") for sc in scopes):
                raise ValueError(f"cross-scope input {n} <- {i} (not supported for chunk extraction)")
    hn["layers"] = keep

    net = net_name or (scopes[0].replace("/", "__"))
    hn["name"] = net

    # distinct cache-id space per chunk (the whole point of the surgery)
    n_cache_layers = 0
    ids_seen: List[int] = []
    for v in keep.values():
        if "cache_id" in v:
            v["cache_id"] = int(v["cache_id"]) + int(cache_off)
            n_cache_layers += 1
            ids_seen.append(int(v["cache_id"]))

    npar = hn.get("net_params", {})
    npar["net_scopes"] = list(scopes)
    npar["lora_adapters"] = []
    npar["output_layers_order"] = [
        o for o in npar.get("output_layers_order", [])
        if any(o.startswith(sc + "/") for sc in scopes)
    ]

    def remap_npz(npz_bytes: bytes) -> tuple[bytes, int, int]:
        z = np.load(io.BytesIO(npz_bytes), allow_pickle=True)
        out: Dict[str, Any] = {}
        copied = 0
        for k in z.files:
            if "/" not in k or not k.split("/")[0].startswith(prefix):
                out[k] = z[k]  # meta keys keep as-is
                continue
            if any(k.startswith(sc + "/") for sc in scopes):
                out[k] = z[k]
        for n, b in bases.items():
            for k in z.files:
                if k.startswith(b + "/"):
                    nk = n + "/" + k[len(b) + 1:]
                    if nk not in out:
                        out[nk] = z[k]
                        copied += 1
        buf = io.BytesIO()
        np.savez(buf, **out)
        return buf.getvalue(), len(out), copied

    q_bytes = n_q = c_q = 0
    ho_bytes = n_ho = c_ho = 0
    for member, fn in ((f"{prefix}.q.npz", "q"), (f"{prefix}.ho.npz", "ho")):
        if member in members:
            data, n_keys, copied = remap_npz(members[member])
            members[member] = data
            if fn == "q":
                q_bytes, n_q, c_q = len(data), n_keys, copied
            else:
                ho_bytes, n_ho, c_ho = len(data), n_keys, copied
    members[f"{prefix}.hn"] = json.dumps(hn).encode()

    # .alls: retarget every layer reference to the first scope
    if f"{prefix}.alls" in members:
        alls = members[f"{prefix}.alls"].decode()
        lines: List[str] = []
        for ln in alls.splitlines():
            if f"{prefix}/" in ln:
                lines += [ln.replace(f"{prefix}/", sc + "/") for sc in scopes]
            else:
                lines.append(ln)
        members[f"{prefix}.alls"] = "\n".join(lines).encode()

    # fp-stage artifacts: rescope so hailo join / DFC steps don't KeyError on the old scope
    def rescope_hn(b: bytes) -> bytes:
        h = json.loads(b)
        h["layers"] = {n.replace(f"{prefix}/", scopes[0] + "/", 1): v for n, v in h["layers"].items()}
        for v in h["layers"].values():
            for key in ("input", "output"):
                if key in v:
                    v[key] = [x.replace(f"{prefix}/", scopes[0] + "/", 1) for x in v[key]]
        h["name"] = net
        npx = h.get("net_params", {})
        npx["net_scopes"] = [scopes[0]]
        if "output_layers_order" in npx:
            npx["output_layers_order"] = [x.replace(f"{prefix}/", scopes[0] + "/", 1)
                                          for x in npx["output_layers_order"]]
        return json.dumps(h).encode()

    def rescope_npz(b: bytes) -> bytes:
        z = np.load(io.BytesIO(b), allow_pickle=True)
        out = {(k.replace(f"{prefix}/", scopes[0] + "/", 1) if k.startswith(prefix + "/") else k): z[k]
               for k in z.files}
        buf = io.BytesIO()
        np.savez(buf, **out)
        return buf.getvalue()

    for nm in (f"{prefix}.native.hn", f"{prefix}.fp.hn"):
        if nm in members:
            members[nm] = rescope_hn(members[nm])
    for nm in (f"{prefix}.npz", f"{prefix}.fpo.npz", f"{prefix}.stats.npz"):
        if nm in members:
            members[nm] = rescope_npz(members[nm])

    if net_name:
        md_name = f"{prefix}.metadata.json"
        if md_name in members:
            md = json.loads(members[md_name])
            md["model_name"] = net
            members[md_name] = json.dumps(md).encode()

    dst = Path(dst)
    with tarfile.open(str(dst), "w") as t:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mtime = int(time.time())
            t.addfile(ti, io.BytesIO(data))

    return {
        "dst": str(dst),
        "net": net,
        "scopes": scopes,
        "cache_off": cache_off,
        "cache_layers": n_cache_layers,
        "cache_ids": sorted(set(ids_seen)),
        "layers_kept": len(keep),
        "shared_base_layers": len(bases),
        "q_npz_keys": n_q, "q_npz_copied_from_base": c_q,
        "ho_npz_keys": n_ho, "ho_npz_copied_from_base": c_ho,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--scope", required=True,
                    help="network-group scope(s) to extract, comma-separated (e.g. m__tbt)")
    ap.add_argument("--cache-off", type=int,
                    default=int(os.environ.get("CACHE_OFF", "0")),
                    help="additive offset applied to every cache_id (unique per chunk)")
    ap.add_argument("--net-name", default=os.environ.get("NET_NAME", ""),
                    help="new net/metadata name for the chunk (unique per chunk, CacheManager key)")
    ap.add_argument("--model", default="", help="HAR member prefix (auto-detected from *.hn if omitted)")
    a = ap.parse_args()
    info = rewrite_har(a.src, a.dst, [s.strip() for s in a.scope.split(",") if s.strip()],
                       cache_off=a.cache_off, net_name=a.net_name, model_prefix=a.model)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
