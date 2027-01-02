"""ugen300.models - Model manifest + verified downloader (`ugen300 models pull`).

The manifest records every HEF the lab knows about (name, category, url, size, sha256).
Categories map to destination directories:

  zoo    -> models/zoo_bench   (Hailo Model Zoo v5.5.0 S3 builds, lowercase names)
  genai  -> models/genai       (dev-public.hailo.ai v5.5.0 blob builds, CamelCase names)
  vision -> models/vision      (zoo builds worth keeping at hand)
  community -> models/community (HF community artifacts; URLs point at the HF resolve endpoint)

`build_manifest()` scans a models root and fills urls from the name pattern; hashes are
computed only when asked (a full 41 GB hash pass takes minutes). `pull()` downloads with
a .part resume, hashes WHILE downloading (no second read pass), and refuses a file whose
digest mismatches the manifest — so a truncated/corrupted download never reaches the
models tree. A manifest entry without a sha256 gets its hash filled in after a successful
download.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

ZOO_URL = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h/{name}.hef"
GENAI_URL = "https://dev-public.hailo.ai/v5.5.0/blob/{name}.hef"

# genai file names are CamelCase with dots/dashes (Llama3.2-1B-Instruct.hef); zoo names
# are snake_case lowercase (yolov8n.hef)
_CAMEL = re.compile(r"^[A-Z]")


def category_for(name: str) -> str:
    return "genai" if _CAMEL.match(name) else "zoo"


def url_for(category: str, name: str) -> str:
    if category == "genai":
        return GENAI_URL.format(name=name)
    return ZOO_URL.format(name=name)


def build_manifest(models_root: str | Path, hash_files: bool = False) -> dict[str, Any]:
    """Scan models/{zoo_bench,vision,genai,genai_extra,community} and build the manifest.

    sha256 is only computed with hash_files=True (slow on 41 GB); size is always recorded.
    """
    root = Path(models_root)
    entries: dict[str, Any] = {}
    for cat_dir, cat in (("zoo_bench", "zoo"), ("vision", "vision"), ("genai", "genai"),
                         ("genai_extra", "genai"), ("community", "community")):
        d = root / cat_dir
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.hef")):
            e: dict[str, Any] = {
                "category": cat,
                "size": p.stat().st_size,
                "url": url_for(cat, p.stem) if cat in ("zoo", "vision", "genai") else "",
            }
            if hash_files:
                e["sha256"] = _sha256(p)
            entries[p.name] = e
    return {"version": 1, "models": entries}


def load_manifest(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"version": 1, "models": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def _sha256(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _dest_dir(models_root: Path, category: str) -> Path:
    sub = {"zoo": "zoo_bench", "vision": "vision", "genai": "genai",
           "genai_extra": "genai_extra", "community": "community"}.get(category, "zoo_bench")
    d = models_root / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


def pull(names: list[str], manifest_path: str | Path, models_root: str | Path,
         manifest: dict[str, Any] | None = None, fetch_all: bool = False) -> list[dict[str, Any]]:
    """Download `names` (file names, e.g. yolov8n.hef) with digest verification.

    Returns one row per requested model: {name, status: ok|exists|error, path?, sha256?, error?}.
    With fetch_all=True, downloads every manifest entry missing locally.
    """
    root = Path(models_root)
    man = manifest if manifest is not None else load_manifest(manifest_path)
    entries: dict[str, Any] = man.get("models", {})
    wanted = sorted(entries) if fetch_all else names
    rows: list[dict[str, Any]] = []
    changed = False
    for name in wanted:
        e = entries.get(name)
        if e is None:
            rows.append({"name": name, "status": "error",
                         "error": "not in manifest (run `ugen300 models manifest` first, or add the entry)"})
            continue
        dest = _dest_dir(root, e.get("category", "zoo")) / name
        if dest.exists() and dest.stat().st_size == e.get("size"):
            rows.append({"name": name, "status": "exists", "path": str(dest)})
            continue
        url = e.get("url")
        if not url:
            rows.append({"name": name, "status": "error", "error": "manifest entry has no url"})
            continue
        try:
            digest = _download(url, dest, e.get("size"))
        except Exception as exc:  # noqa: BLE001
            rows.append({"name": name, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            continue
        want = e.get("sha256")
        if want and digest != want:
            dest.unlink(missing_ok=True)
            rows.append({"name": name, "status": "error",
                         "error": f"sha256 mismatch (got {digest[:12]}…, manifest {want[:12]}…); file deleted"})
            continue
        if not want:
            e["sha256"] = digest
            changed = True
        rows.append({"name": name, "status": "ok", "path": str(dest), "sha256": digest})
    if changed and manifest is None:
        Path(manifest_path).write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def _download(url: str, dest: Path, expected_size: int | None) -> str:
    """Stream url -> dest.part (resuming when a .part file exists), hash while reading."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    done = part.stat().st_size if part.exists() else 0
    if expected_size and done > expected_size:
        part.unlink()
        done = 0
    elif expected_size and done == expected_size:
        # R-12: avoid HTTP 416 when .part is already complete — hash and promote directly
        h_done = hashlib.sha256()
        with open(part, "rb") as f:
            while True:
                b = f.read(4 * 1024 * 1024)
                if not b:
                    break
                h_done.update(b)
        os.replace(part, dest)
        return h_done.hexdigest()
    req = urllib.request.Request(url)
    if done:
        req.add_header("Range", f"bytes={done}-")
    h = hashlib.sha256()
    append = False
    if done:
        # resume: hash the already-downloaded prefix so the final digest covers the whole file
        with open(part, "rb") as f:
            while True:
                b = f.read(4 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
        append = True
    with urllib.request.urlopen(req, timeout=120) as r:
        if append and r.status != 206:
            # server ignored the Range: restart from scratch, once
            part.unlink()
            return _download(url, dest, expected_size)
        with open(part, "ab" if append else "wb") as f:
            while True:
                b = r.read(4 * 1024 * 1024)
                if not b:
                    break
                f.write(b)
                h.update(b)
    size = part.stat().st_size
    if expected_size and size != expected_size:
        raise RuntimeError(f"size mismatch after download: {size} != manifest {expected_size}")
    os.replace(part, dest)
    return h.hexdigest()
