"""ugen300.llm - GenAI LLM & VLM engines with optimize_memory_on_device, raw-prefix JSON/FIM/R1 & resident KV cache.

Key optimizations verified live on HailoRT 5.5.0:
  - optimize_memory_on_device=True by default: frees 418 MB on Llama3.2-1B (5.5s -> 3.18s load)
    and 605 MB on Qwen3-4B (6236 -> 5631 MB SoC DRAM), unlocking Qwen3-4B + Whisper-Medium coexistence.
  - KV-prefix cache with correctness guard: HailoRT keeps the context alive between generate() calls,
    so a "resident" prefix is only reusable if nothing was generated on top of it. The engine tracks
    context dirtiness (_context_dirty) and falls back to load_context() from the KVCacheStore after
    any generation - preventing cross-request context bleed (request B seeing request A's content).
  - Incremental prefill: when a new message list extends EXACTLY the previous turn (same history +
    the previous raw answer replayed as an assistant message) and the previous generation ended
    logically, the engine skips clear+re-prefill and writes only the new tail. Verified semantics:
    system/tools messages are rejected on a non-fresh context, a logical end leaves the context
    exactly at <history><assistant>text<stop>, so a clean-text replay matches token-for-token.
  - Native device stop tokens (set_stop_tokens) instead of post-hoc truncation: generation stops
    on-device (measured: stop at ", 70" cut a 6.4 s enumeration to 3.5 s), finish_reason is derived
    from generation_status (LOGICAL_END_OF_GENERATION -> "stop", MAX_TOKENS_REACHED -> "length").
  - Raw string prompts + assistant prefix forcing: JSON prefill ("{"), FIM completion, and
    DeepSeek-R1 <think> bypass (<think>\n</think>\n).
  - ThinkSplitter streaming parser + StopTokenFilter (chunk-boundary-safe marker removal).
  - VLM greedy-mode bug fix (do_sample=True, temperature=0.2, freq_penalty=1.15 on Qwen2-VL),
    hot image follow-ups (TTFT 2.33x), and native video analysis (`videos=`).

HailoRT 5.5.0 facts these rely on (verified on module, 2026-12-31):
  - Context persists across generate() until clear_context(); get_context_usage_size() grows.
  - Chunks are one-per-token; a max_tokens cut appends the recovery sequence (e.g. <|eot_id|>) as
    one extra chunk, and stop tokens appear in the emitted text (strip them server-side).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator, Optional

from .device import UGenDevice, get_device


class ContextLengthError(ValueError):
    """Raised when prompt tokens exceed the model's context window (R-05 / 6-C04)."""

STOP_TOKENS_CLEAN = (
    "<|im_end|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "<eos>",
    "<turn|>",
    "<end_of_turn>",
    "<｜end▁of▁sentence｜>",
)
_TRUNC_MARKER_RE = re.compile(r"<\|[A-Za-z_]*$")

# HailoRT generation_status -> OpenAI finish_reason
_FINISH_REASON = {
    "LOGICAL_END_OF_GENERATION": "stop",
    "MAX_TOKENS_REACHED": "length",
    "ABORTED": "abort",
}


def _clean_text(text: str) -> str:
    for s in STOP_TOKENS_CLEAN:
        text = text.replace(s, "")
    text = _TRUNC_MARKER_RE.sub("", text)
    return text.strip()


def _hash_prefix(model_name: str, prefix_messages: list[dict[str, Any]],
                 enable_thinking: Optional[bool] = None) -> str:
    payload_obj: dict[str, Any] = {"model": model_name, "messages": prefix_messages}
    if enable_thinking is not None:
        payload_obj["enable_thinking"] = bool(enable_thinking)
    payload = json.dumps(payload_obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _status_name(status: Any) -> Optional[str]:
    """'LLMGeneratorCompletionStatus.LOGICAL_END_OF_GENERATION' -> 'LOGICAL_END_OF_GENERATION'."""
    if status is None:
        return None
    s = str(status)
    return s.rsplit(".", 1)[-1] if "." in s else s


class ThinkSplitter:
    """Streaming splitter separating <think>...</think> reasoning from answer across chunk boundaries."""

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self.in_think = False

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        """Return list of (kind, text) where kind is 'reasoning' or 'content'."""
        self._buf += chunk
        out: list[tuple[str, str]] = []
        while self._buf:
            tag = self.CLOSE if self.in_think else self.OPEN
            idx = self._buf.find(tag)
            if idx != -1:
                if idx > 0:
                    out.append(("reasoning" if self.in_think else "content", self._buf[:idx]))
                self._buf = self._buf[idx + len(tag) :]
                self.in_think = not self.in_think
            else:
                keep = len(tag) - 1
                if len(self._buf) > keep:
                    emit = self._buf[:-keep]
                    self._buf = self._buf[-keep:]
                    out.append(("reasoning" if self.in_think else "content", emit))
                break
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        kind = "reasoning" if self.in_think else "content"
        txt, self._buf = self._buf, ""
        return [(kind, txt)]


class StopTokenFilter:
    """Incrementally strip stop-token markers from a token stream (safe across chunk boundaries).

    HailoRT emits stop/recovery markers as part of the token stream ("<|eot_id|>" arrives as its
    own chunk, custom stop strings can be split across chunks). Feed every chunk; emit what is
    provably marker-free; flush() at end of stream returns the remainder cleaned.
    """

    def __init__(self, stop_tokens: Optional[list[str]] = None) -> None:
        self._stops = [s for s in (stop_tokens or STOP_TOKENS_CLEAN) if s]
        self._keep = max((len(s) for s in self._stops), default=0) - 1 if self._stops else 0
        self._buf = ""

    def feed(self, chunk: str) -> str:
        self._buf += chunk
        for s in self._stops:
            self._buf = self._buf.replace(s, "")
        if self._keep <= 0:
            out, self._buf = self._buf, ""
            return out
        if len(self._buf) > self._keep:
            out, self._buf = self._buf[: -self._keep], self._buf[-self._keep :]
            return out
        return ""

    def flush(self) -> str:
        out, self._buf = self._buf, ""
        return out


def parse_qwen_tool_call(text: str) -> Optional[dict[str, Any]]:
    """Parse Qwen2-Function-Calling native `{"tool": {"name": ..., "arguments": ...}}` JSON."""
    obj, ok, _ = parse_json_strict(text)
    if ok and isinstance(obj, dict) and isinstance(obj.get("tool"), dict) and "name" in obj["tool"]:
        return obj["tool"]
    return None


_TOOL_TAG_RE = re.compile(r"<\|python_tag\|>|<\|eom_id\|>|</?tool_call>")


def _normalize_tool_call(obj: Any) -> Optional[dict[str, Any]]:
    """Map every emitted shape onto {"name": str, "arguments": object|str}."""
    if not isinstance(obj, dict):
        return None
    name = None
    args = None
    tool = obj.get("tool")
    if isinstance(tool, dict):  # Qwen: {"tool": {"name": ..., "parameters"|"arguments": ...}}
        name = tool.get("name")
        args = tool.get("arguments", tool.get("parameters"))
    elif isinstance(tool, str):  # Qwen: {"tool": "name", "arguments": {...}} / {"tool": "name", "params": ...}
        name = tool
        args = obj.get("arguments", obj.get("parameters", obj.get("params")))
    elif obj.get("name") and obj.get("type") in (None, "function", "tool_use"):
        # Llama-3.2 native {"type":"function","name":...,"parameters":...} / Qwen3 {"name":...,"arguments":...}
        name = obj["name"]
        args = obj.get("arguments", obj.get("parameters", obj.get("input")))
    if not isinstance(name, str) or not name:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            pass  # a non-JSON string stays the argument payload, never double-encoded
    return {"name": name, "arguments": args if args is not None else {}}


def parse_tool_call(text: str, allowed_names: Optional[set] = None) -> Optional[tuple[dict[str, Any], str]]:
    """8-C09: shared parser for the tool-call formats the resident models emit.

    Returns ({"name": str, "arguments": object|str}, prose) — prose being the assistant text found
    outside the matched call ("" when the whole reply is the call) — or None when the text carries
    no tool call. Handles Llama-3.2 `<|python_tag|>{...}`, Qwen `{"tool": ...}` (dict or str),
    Qwen3 Hermes `<tool_call>{...}</tool_call>`, and a plain `{"name": ...}` even behind prose.
    `allowed_names` (the offered tool names): a JSON object whose "name" is not an offered tool is
    not a tool call (protects json_mode replies that happen to contain a "name" key)."""
    if not text:
        return None
    t = _TOOL_TAG_RE.sub("", text)
    dec = json.JSONDecoder()
    for i, ch in enumerate(t):
        if ch != "{":
            continue
        try:
            obj, end = dec.raw_decode(t[i:])
        except ValueError:
            continue
        call = _normalize_tool_call(obj)
        if call is None or (allowed_names is not None and call["name"] not in allowed_names):
            continue
        return call, (t[:i] + t[i + end:]).strip()
    return None


def parse_json_strict(text: str, required_keys: Optional[list[str]] = None) -> tuple[Optional[dict[str, Any]], bool, str]:
    """Extract and validate the first top-level JSON object using raw_decode (safe with trailing text)."""
    cleaned = _clean_text(text)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    start = cleaned.find("{")
    if start == -1:
        return None, False, "no JSON object found"
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(cleaned, idx=start)
    except Exception as e:  # noqa: BLE001
        return None, False, f"invalid JSON: {e}"
    if not isinstance(obj, dict):
        return None, False, "top-level JSON is not an object"
    if required_keys:
        missing = [k for k in required_keys if k not in obj]
        if missing:
            return obj, False, f"missing keys: {missing}"
    return obj, True, "ok"


class KVCacheStore:
    """Bounded LRU RAM + optional zlib-compressed disk cache for HailoRT GenAI `save_context()` blobs."""

    def __init__(self, max_items: int = 8, max_ram_mb: float = 512.0, disk_dir: Optional[Path] = None,
                 compress_disk: bool = False, max_disk_mb: float = 2048.0) -> None:
        self.max_items = max(1, int(max_items))
        self.max_ram_bytes = int(max_ram_mb * 1024 * 1024)
        self.disk_dir = Path(disk_dir) if disk_dir else None
        self.compress_disk = compress_disk
        self.max_disk_bytes = int(max_disk_mb * 1024 * 1024)
        if self.disk_dir:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self._mem: OrderedDict[str, bytes] = OrderedDict()
        self._mem_bytes = 0
        self._lock = threading.Lock()
        self._disk_exec: Any = None
        self._disk_futures: list[Any] = []
        self._disk_hits: dict[str, int] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[bytes]:
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
                self.hits += 1
                return self._mem[key]
        if self.disk_dir:
            fp_z = self.disk_dir / f"{key}.kvz"
            try:
                if fp_z.exists():
                    import zlib
                    data = zlib.decompress(fp_z.read_bytes())
                    with self._lock:
                        self._put_mem(key, data)
                        self.hits += 1
                    return data
                fp = self.disk_dir / f"{key}.kv"
                if fp.exists():
                    data = fp.read_bytes()
                    with self._lock:
                        self._put_mem(key, data)
                        self.hits += 1
                    return data
            except OSError:
                # corrupt/unreadable blob: treat as a miss, the caller re-warms the prefix
                pass
        with self._lock:
            self.misses += 1
        return None

    @contextlib.contextmanager
    def open_buffer(self, key: str) -> Iterator[Any]:
        """6-O08/8-C04: zero-copy read-only buffer view (RAM bytes on hit, mmap for raw .kv disk blobs).

        The store lock is never held while the caller's body runs (a `load_context()` or a whole VLM
        generation may happen there) and an exception raised by the body is propagated as is: the
        body runs exactly once. A raw `.kv` hit is mmapped twice, then promoted to RAM like `get()`.
        """
        blob = None
        with self._lock:
            blob = self._mem.get(key)
            if blob is not None:
                self._mem.move_to_end(key)
                self.hits += 1
        if blob is not None:
            yield blob
            return
        if self.disk_dir:
            fp = self.disk_dir / f"{key}.kv"
            mm = fh = None
            try:  # only the open/mmap can fail here; the body below runs outside this try
                if fp.exists() and fp.stat().st_size > 0:
                    import mmap

                    fh = open(fp, "rb")
                    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            except (OSError, ValueError):
                mm = fh = None  # unreadable/empty blob: regular read path decides (miss or .kvz)
            if mm is not None:
                try:
                    with self._lock:
                        self.hits += 1
                        n = self._disk_hits.get(key, 0) + 1
                        self._disk_hits[key] = n
                    if n >= self.PROMOTE_AFTER_DISK_HITS and key not in self._mem:
                        self._put_mem(key, bytes(mm))  # third sighting: RAM like the old get()
                    yield mm
                    return
                finally:
                    try:
                        mm.close()
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        fh.close()
                    except Exception:  # noqa: BLE001
                        pass
        yield self.get(key)

    PROMOTE_AFTER_DISK_HITS = 3

    def put(self, key: str, data: Any, async_disk: bool = False) -> None:
        """Store a context blob (bytes or zero-copy read-only ndarray view, P8) in RAM and optional disk."""
        with self._lock:
            self._put_mem(key, data)
        if self.disk_dir:
            def _write_disk() -> None:
                fp = tmp = None
                try:
                    raw = bytes(data) if not isinstance(data, (bytes, bytearray, memoryview)) else data
                    if self.compress_disk:
                        import zlib
                        fp = self.disk_dir / f"{key}.kvz"
                        tmp = self._tmp_path(fp)
                        tmp.write_bytes(zlib.compress(raw, level=1))
                    else:
                        fp = self.disk_dir / f"{key}.kv"
                        tmp = self._tmp_path(fp)
                        tmp.write_bytes(raw)
                    tmp.replace(fp)  # Windows: PermissionError while a reader mmaps fp -> retried on next put
                    tmp = None
                    with self._lock:
                        self._prune_disk()
                except OSError:
                    pass
                except Exception as e:  # noqa: BLE001 — never lose the reason silently
                    print(f"[kv] disk write failed for {key}: {type(e).__name__}: {e}", file=sys.stderr)
                finally:
                    if tmp is not None:
                        try:
                            tmp.unlink()
                        except OSError:
                            pass

            if async_disk:
                import concurrent.futures as _cf
                with self._lock:
                    if self._disk_exec is None:
                        self._disk_exec = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="kv-disk")
                    fut = self._disk_exec.submit(_write_disk)
                    self._disk_futures = [f for f in self._disk_futures if not f.done()]
                    self._disk_futures.append(fut)
            else:
                _write_disk()

    @staticmethod
    def _tmp_path(fp: Path) -> Path:
        # unique per writer: two puts of the same key never share a temp file
        return fp.with_name(f"{fp.name}.{os.getpid()}.{threading.get_ident()}.tmp")

    def flush(self, timeout_s: float = 5.0) -> None:
        """Wait for any pending asynchronous disk snapshot writes to finish (P11)."""
        with self._lock:
            futs = list(self._disk_futures)
            self._disk_futures.clear()
        deadline = time.monotonic() + timeout_s
        for f in futs:
            rem = max(0.0, deadline - time.monotonic())
            try:
                f.result(timeout=rem)
            except Exception:  # noqa: BLE001
                pass

    def _prune_disk(self) -> None:
        """Bound the disk cache: delete oldest blobs beyond max_disk_mb, then stale temp files
        (8-C04: a `<key>.kv.<pid>.<tid>.tmp` left by an interrupted or refused replace is never a blob)."""
        if not self.disk_dir or self.max_disk_bytes <= 0:
            self._clean_stale_tmp()
            return
        blobs = sorted(
            (p for p in self.disk_dir.glob("*.kv*") if p.suffix in (".kvz", ".kv")),
            key=lambda p: p.stat().st_mtime,
        )
        total = sum(p.stat().st_size for p in blobs)
        for p in blobs:
            if total <= self.max_disk_bytes:
                break
            try:
                total -= p.stat().st_size
                p.unlink()
            except OSError:  # mmapped by a reader on Windows: skip it, keep pruning the others
                continue
        self._clean_stale_tmp()

    def _clean_stale_tmp(self, max_age_s: float = 600.0) -> None:
        now = time.time()
        for p in self.disk_dir.glob("*.tmp"):
            try:
                if now - p.stat().st_mtime > max_age_s:
                    p.unlink()
            except OSError:
                continue

    def _put_mem(self, key: str, data: bytes) -> None:
        if key in self._mem:
            self._mem_bytes -= len(self._mem.pop(key))
        if len(data) > self.max_ram_bytes:
            return
        while (len(self._mem) >= self.max_items or self._mem_bytes + len(data) > self.max_ram_bytes) and self._mem:
            _, old = self._mem.popitem(last=False)
            self._mem_bytes -= len(old)
        self._mem[key] = data
        self._mem_bytes += len(data)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "items": len(self._mem),
                "ram_mb": round(self._mem_bytes / (1024 * 1024), 2),
                "hits": self.hits,
                "misses": self.misses,
                "disk_dir": str(self.disk_dir) if self.disk_dir else None,
                "disk_items": len(list(self.disk_dir.glob("*.kv*"))) if self.disk_dir else 0,
            }


class LLMEngine:
    """Managed Hailo-10H LLM with optimize_memory, correct KV prefix cache, native stop tokens,
    incremental prefill, raw-prefix JSON/FIM/R1 & map-reduce."""

    AUTO_PREFIX_MIN_CHARS = 400
    # 8-C01/8-C06: template overhead bound (tokens) = base + per message. Measured on the module:
    # Llama-3.2 adds 195 tokens over 41 short messages (4.8/message) and ~39 for one turn with the
    # date header; Qwen/Gemma 8 per turn. Tool definitions are wrapped in 55 (Llama) to 80 (Qwen)
    # tokens of boilerplate that json.dumps(tools) does not contain.
    TEMPLATE_BASE_TOKENS = 48
    TEMPLATE_TOKENS_PER_MESSAGE = 6
    TOOLS_BOILERPLATE_TOKENS = 96
    TOK_MEMO_MAX = 4096
    # 2.1 calibrated per-model thresholds: below these (prompt chars), the USB load_context()
    # costs more wall time than the TTFT it saves, so auto-prefix caching LOSES on total time.
    # Source: bench/bench_auto_prefix_kv.py --calibrate -> bench/results/auto_prefix_kv_calibration.json
    # (engaged rows only, kv_load>0): 1B break-even ~1350 chars (kv_load ~0.9 s, TTFT slope
    # ~0.68 ms/char); Qwen2.5-1.5B ~1120 (kv_load ~0.8 s LOSES at 999 chars); Qwen3-4B ~975
    # (kv_load ~3.4 s but prefill ~5 ms/char) -> rounded up with margin.
    AUTO_PREFIX_MIN_CHARS_BY_MODEL: dict[str, int] = {
        # Recalibrated 2027-01-01 after G3+G1 (load_context -68 to -70 %):
        # auto_prefix_kv_calibration.json (UGEN_AUTO_PREFIX_MIN_CHARS=0, UGEN_KV_DEFER=0)
        "llama3.2-1b": 450,    # kv_load ~284 ms, warm TTFT ~341 ms, cold@596=680 ms (was 1500)
        "qwen2.5-1.5b": 600,   # kv_load ~244 ms, warm TTFT ~370 ms, cold@596=737 ms (was 1200)
        "qwen3-4b": 600,       # kv_load ~1048 ms, warm TTFT ~1536 ms, cold@596=3074 ms (was 1200)
    }

    def _auto_prefix_min_chars(self) -> int:
        """2.1 calibrated auto-prefix threshold for THIS model (env override for A/B benches)."""
        env = os.environ.get("UGEN_AUTO_PREFIX_MIN_CHARS")
        if env:
            try:
                return max(0, int(env))
            except ValueError:
                pass
        name = (self.model_name or "").lower()
        for frag, v in self.AUTO_PREFIX_MIN_CHARS_BY_MODEL.items():
            if frag in name:
                return v
        return self.AUTO_PREFIX_MIN_CHARS

    @staticmethod
    def _kv_defer_enabled() -> bool:
        """UGEN_KV_DEFER=0 restores the legacy in-request warm+save+reload on the 2nd sighting."""
        return os.environ.get("UGEN_KV_DEFER", "1") != "0"

    def _join_kv_build(self) -> None:
        """Join a running background snapshot build before ANY device work.

        The build thread drives the LLM (warm-up generate) between requests; firmware accepts
        only one generate() at a time, so every entry point that touches the device joins first.
        """
        t = self._kv_build_thread
        if t is not None and t is not threading.current_thread() and t.is_alive():
            t.join()

    def _build_snapshot_now(self, key: str, prefix_msgs: list[dict[str, Any]]) -> None:
        """Warm-up prefill + save_context() for `key` (runs on the device; no concurrent generate).

        C4 (FULL-AUDIT): warm ONLY the system prefix itself (matching the sync UGEN_KV_DEFER=0
        path) — never append a synthetic "Acknowledge." user turn that pollutes every future hit.
        """
        try:
            self.clear_context()
            for _ in self._raw_stream(prefix_msgs, max_tokens=1, temperature=0.0, do_sample=False):
                pass
            self.kv_cache.put(key, self.save_context(), async_disk=True)
            self._active_kv_key = key
            self._context_dirty = True
        except Exception:  # noqa: BLE001
            self._seen_sys_prefixes[key] = 0  # retry the build on a later sighting

    def start_pending_build(self) -> bool:
        """Start a pending snapshot build in a background thread (call AFTER the response closes).

        Returns True if a build was started. The server calls this between requests so the
        warm-up + save_context() (~1.6-4 s USB) happens during idle time.
        """
        # P-04: optional opt-in skip when live context is incrementally continuable
        if self._last_messages is not None and os.environ.get("UGEN_KV_SKIP_DEFER_CONTINUABLE", "0") == "1":
            return False
        self._join_kv_build()
        pending = self._pending_build
        if pending is None:
            return False
        self._pending_build = None
        key, prefix_msgs = pending

        def _build() -> None:
            with self._kv_build_lock:
                self._build_snapshot_now(key, prefix_msgs)

        self._kv_build_thread = threading.Thread(target=_build, daemon=True, name="kv-snapshot-build")
        self._kv_build_thread.start()
        return True

    def _flush_pending_inline(self) -> None:
        """Fallback: nobody flushed the pending build (no server hook) — run it inline (legacy cost)."""
        self._join_kv_build()
        pending = self._pending_build
        if pending is not None:
            self._pending_build = None
            self._build_snapshot_now(*pending)

    def __init__(
        self,
        hef_path: str | Path,
        device: Optional[UGenDevice] = None,
        kv_cache: Optional[KVCacheStore] = None,
        enable_thinking: Optional[bool] = None,
        optimize_memory_on_device: bool = True,
        lora_name: str = "",
    ) -> None:
        self.hef_path = Path(hef_path).resolve()
        self.model_name = self.hef_path.stem
        self.device = device or get_device()
        self.mock = self.device.mock
        self.kv_cache = kv_cache or KVCacheStore()
        self.load_s = 0.0
        self._max_ctx = 2048
        self._mock_ctx_tokens = 0
        self._active_kv_key: Optional[str] = None
        self._resident_kv_bytes = 0  # KV context currently resident in SoC DRAM (OOM-guard accounting)
        self.last_stats: dict[str, Any] = {}
        self.lora_name = lora_name
        # 8-O01: exact token count memoized per text (the host tokenizer is cheap, but a 40-turn
        # history should not be re-tokenized on every request) + measured template overhead
        self._tok_memo: "OrderedDict[str, int]" = OrderedDict()
        self._overhead_learned: dict[int, int] = {}
        # incremental-prefill state (device context tracking)
        self._context_dirty = True          # True = device context is NOT a clean prefix boundary
        self._last_messages: Optional[list[dict[str, Any]]] = None
        self._last_raw_answer: Optional[str] = None
        self._last_end_status: Optional[str] = None
        # automatic OpenAI system-prompt KV prefix caching
        self._seen_sys_prefixes: dict[str, int] = {}
        # deferred KV snapshot build (perf: warm-up + save_context() run BETWEEN requests).
        # The generator's finally only RECORDS the pending build; the server starts the
        # thread via start_pending_build() AFTER closing the response — the pybind11 binding
        # does not release the GIL during generate(), so spawning inside the finally would
        # stall the response close for the whole warm-up prefill (~1.7 s measured).
        self._pending_build: Optional[tuple[str, list[dict[str, Any]]]] = None
        self._kv_build_thread: Optional[threading.Thread] = None
        self._kv_build_lock = threading.Lock()
        # native stop tokens
        self._default_stop: list[str] = []
        self._active_stop: tuple[str, ...] = ()

        t0 = time.perf_counter()
        if self.mock:
            self._llm = None
            self.load_s = time.perf_counter() - t0
            return

        from hailo_platform.genai import LLM

        self.device.check_oom_guard(self.hef_path, optimize_memory=optimize_memory_on_device)
        self._llm = LLM(
            self.device.vdevice,
            str(self.hef_path),
            lora_name=lora_name,
            optimize_memory_on_device=optimize_memory_on_device,
        )
        self.device.keep(self._llm)
        self.device.note_loaded_hef(self.hef_path, optimize_memory=optimize_memory_on_device)
        self._enable_thinking: Optional[bool] = enable_thinking
        try:
            self._max_ctx = int(self._llm.max_context_capacity())
        except Exception:  # noqa: BLE001
            self._max_ctx = 2048
        try:
            self._default_stop = [str(s) for s in self._llm.get_stop_tokens()]
            self._active_stop = tuple(self._default_stop)
        except Exception:  # noqa: BLE001
            pass
        if enable_thinking is not None and hasattr(self._llm, "set_chat_template_kwargs"):
            try:
                self._llm.set_chat_template_kwargs({"enable_thinking": bool(enable_thinking)})
            except Exception:  # noqa: BLE001
                pass
        self.load_s = time.perf_counter() - t0

    def _apply_thinking(self, enable_thinking: Optional[bool]) -> None:
        """F2: toggle Qwen3 enable_thinking on a fresh context (only when requested and changed)."""
        if enable_thinking is None or self.mock:
            return
        val = bool(enable_thinking)
        if val == self._enable_thinking:
            return
        if hasattr(self._llm, "set_chat_template_kwargs"):
            try:
                self._llm.set_chat_template_kwargs({"enable_thinking": val})
                self._enable_thinking = val
            except Exception:  # noqa: BLE001
                pass

    @property
    def max_context(self) -> int:
        return self._max_ctx

    @property
    def default_stop_tokens(self) -> list[str]:
        return list(self._default_stop)

    def _apply_stop(self, stop: Optional[list[str]]) -> None:
        """Point the device at defaults + custom stop strings (set_stop_tokens replaces everything)."""
        desired = tuple(self._default_stop) + tuple(s for s in (stop or []) if s)
        if desired == self._active_stop:
            return
        if not self.mock:
            self._llm.set_stop_tokens(list(desired))
        self._active_stop = desired

    def _normalize_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if "llama" in self.model_name.lower():
            out = []
            for m in messages:
                c = m.get("content", "")
                if isinstance(c, list):
                    c = " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
                out.append({"role": m["role"], "content": str(c)})
            return out
        return messages

    def clear_context(self) -> None:
        self._active_kv_key = None
        self._context_dirty = True
        self._last_messages = None
        self._last_raw_answer = None
        self._last_end_status = None
        if self._resident_kv_bytes:
            self.device.release_kv_context_mb(self._resident_kv_bytes / 1048576.0)
            self._resident_kv_bytes = 0
        if self.mock:
            self._mock_ctx_tokens = 0
            return
        self._llm.clear_context()

    def save_context(self) -> Any:
        """Save the device KV context (zero-copy read-only uint8 view via P8 when available)."""
        if self.mock:
            data: Any = json.dumps({"tokens": self._mock_ctx_tokens}).encode("utf-8")
        elif hasattr(self._llm, "_save_context_buffer"):
            data = self._llm._save_context_buffer()
        else:
            data = bytes(self._llm.save_context())
        nbytes = len(data)
        if not self._resident_kv_bytes:
            # fresh context generated on-device (warm-up path): the whole cache is resident now
            self._resident_kv_bytes = nbytes
            self.device.note_kv_context_mb(nbytes / 1048576.0)
        return data

    def load_context(self, data: Any, key: Optional[str] = None) -> None:
        self._context_dirty = False  # a loaded blob IS a clean prefix boundary
        self._last_messages = None
        self._last_raw_answer = None
        self._last_end_status = None
        if self.mock:
            raw = bytes(data) if not isinstance(data, (bytes, bytearray)) else data
            self._mock_ctx_tokens = int(json.loads(raw.decode("utf-8")).get("tokens", 0))
            self._active_kv_key = key
        else:
            self._llm.load_context(data)
            self._active_kv_key = key
        nbytes = len(data)
        if nbytes != self._resident_kv_bytes:
            if self._resident_kv_bytes:
                self.device.release_kv_context_mb(self._resident_kv_bytes / 1048576.0)
            self._resident_kv_bytes = nbytes
            self.device.note_kv_context_mb(nbytes / 1048576.0)

    def _try_incremental(self, norm: list[dict[str, Any]]) -> Optional[list[dict[str, Any]]]:
        """Messages to write if `norm` extends exactly what the device context already holds.

        After a message-path generation the device context holds exactly `_last_messages` plus the
        generated answer, so `_last_messages` being set is what makes a continuation possible;
        `_context_dirty` tracks prefix-reuse eligibility, not incremental eligibility.
        """
        if self._last_messages is None or self._last_raw_answer is None:
            return None
        if self._last_end_status != "LOGICAL_END_OF_GENERATION":
            return None
        prev = self._last_messages
        if len(norm) < len(prev) + 2:  # need at least the assistant replay + one new message
            return None
        if norm[: len(prev)] != prev:
            return None
        asst = norm[len(prev)]
        if not isinstance(asst, dict) or asst.get("role") != "assistant":
            return None
        if str(asst.get("content", "")).strip() != _clean_text(self._last_raw_answer):
            return None
        tail = norm[len(prev) + 1 :]
        if any(m.get("role") == "system" for m in tail):
            return None
        return tail

    def format_raw_prefix(self, user_prompt: str, assistant_prefix: str = "", system_prompt: str = "", skip_thinking: bool = False) -> str:
        """Build a raw chat-formatted prompt ending with an assistant prefix to force structure/skip <think>."""
        n = self.model_name.lower()
        if "deepseek" in n:
            s = "<｜begin▁of▁sentence｜>"
            if system_prompt:
                s += system_prompt + "\n\n"
            s += f"<｜User｜>{user_prompt}<｜Assistant｜>"
            if skip_thinking:
                s += "<think>\n</think>\n"
            return s + assistant_prefix
        if "llama" in n:
            s = "<|begin_of_text|>"
            if system_prompt:
                s += f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"
            s += f"<|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            return s + assistant_prefix
        if "gemma" in n:
            s = "<bos>"
            user_body = f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
            s += f"<start_of_turn>user\n{user_body}<end_of_turn>\n<start_of_turn>model\n"
            return s + assistant_prefix
        # Default Qwen2/2.5/3 ChatML format
        s = ""
        if system_prompt:
            s += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        s += f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        if skip_thinking:
            s += "<think>\n</think>\n"
        return s + assistant_prefix

    def stream_raw(
        self,
        raw_prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        do_sample: Optional[bool] = None,
        clear: bool = True,
        stop: Optional[list[str]] = None,
        seed: Optional[int] = None,
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> Iterator[str]:
        """Generate directly from a raw string prompt (enables JSON prefix forcing, FIM, <think> bypass).

        `seed` fixes the sampling RNG (reproducible outputs); `tools` enables native
        function-calling — HailoRT only accepts tools on a FRESH context (clear=True).
        """
        self._join_kv_build()
        self._flush_pending_inline()
        # 7-R05/8-C01: exact context window check BEFORE clear_context() — the raw prompt is already
        # rendered, so its token count is the truth. No chars-per-token shortcut (8-R01).
        if not self.mock and hasattr(self._llm, "tokenize") and self._max_ctx > 0:
            base_ctx = 0 if clear else (self._ctx_usage() or 0)
            est_in = self._count_tokens(raw_prompt)
            if est_in >= 0:
                avail = self._max_ctx - base_ctx - est_in - self._tools_tokens(tools) - 16
                if avail < 1:
                    raise ContextLengthError(
                        f"Prompt ({est_in} + {base_ctx} ctx tokens) exceeds context window ({self._max_ctx})"
                    )
                max_tokens = min(max_tokens, avail)
        if clear:
            self.clear_context()
        if do_sample is None:
            do_sample = temperature > 0.05

        t_start = time.perf_counter()
        t_first: Optional[float] = None
        n_tok = 0
        chunks: list[str] = []
        try:
            for chunk in self._raw_stream(raw_prompt, max_tokens=max_tokens, temperature=temperature,
                                          do_sample=do_sample, stop=stop, seed=seed, tools=tools):
                if t_first is None:
                    t_first = time.perf_counter()
                n_tok += 1
                chunks.append(chunk)
                yield chunk
        finally:
            t_end = time.perf_counter()
            ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
            dec_s = (t_end - t_first) if t_first is not None else 0.0
            self.last_stats = {
                "kv_hit": False,
                "kv_resident": False,
                "kv_load_ms": 0.0,
                "ttft_ms": round(ttft * 1000.0, 1),
                "output_tokens": (n_tok - 1) if self._last_end_status == "MAX_TOKENS_REACHED" else n_tok,
                "decode_tok_s": round((n_tok - 1) / dec_s, 2) if n_tok > 1 and dec_s > 0 else 0.0,
                "total_ms": round((t_end - t_start) * 1000.0, 1),
                "finish_reason": _FINISH_REASON.get(self._last_end_status, "stop"),
                "context_tokens": self._ctx_usage(),
            }
            # raw prompts bypass message tracking: incremental prefill stays off
            self._context_dirty = True
            self._last_messages = None
            self._last_raw_answer = None

    def generate_raw(self, raw_prompt: str, assistant_prefix: str = "", max_tokens: int = 256, temperature: float = 0.0,
                     stop: Optional[list[str]] = None, seed: Optional[int] = None,
                     tools: Optional[list[dict[str, Any]]] = None) -> str:
        text = "".join(self.stream_raw(raw_prompt, max_tokens=max_tokens, temperature=temperature,
                                       stop=stop, seed=seed, tools=tools))
        return _clean_text(assistant_prefix + text)

    def complete_fim(self, prefix: str, suffix: str, max_tokens: int = 128) -> str:
        """Fill-in-the-middle code completion (e.g. Qwen2.5-Coder-1.5B-Instruct)."""
        raw = f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>"
        return _clean_text("".join(self.stream_raw(raw, max_tokens=max_tokens, temperature=0.0)))

    def stream(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        do_sample: Optional[bool] = None,
        prefix_messages: Optional[list[dict[str, Any]]] = None,
        clear: bool = True,
        stop: Optional[list[str]] = None,
        seed: Optional[int] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        enable_thinking: Optional[bool] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
    ) -> Iterator[str]:
        """Stream generated text chunks.

        KV prefix cache is correctness-guarded: a resident prefix is reused only while the device
        context still starts exactly at that prefix; after any generation the engine falls back to
        load_context() from the store (prevents cross-request bleed). When the new messages extend
        the previous turn exactly (history + previous answer as assistant message), incremental
        prefill skips the clear+re-prefill entirely and writes only the new tail.

        `seed` fixes the sampling RNG; `tools` enables native function-calling but HailoRT accepts
        them only on a fresh context — pass them with the default clear=True and no prefix.
        """
        msgs = self._normalize_messages(messages)
        # a background snapshot build may still be driving the LLM: join it before ANY device work;
        # a pending build nobody flushed (no server hook) runs inline here (legacy cost)
        self._join_kv_build()
        self._flush_pending_inline()
        if do_sample is None:
            do_sample = temperature > 0.05

        # 8-C01/8-C06: exact, side-effect-free context check on the WHOLE conversation, before any
        # clear_context()/KV load/warm-up. Everything the client sends ends up in the window (a
        # KV-loaded system prefix is resident context, an incremental continuation re-sends the same
        # history), so counting all messages here is both safe and exact — and a rejected request
        # no longer destroys the live conversation. No chars-per-token guess: dense scripts run
        # 0.6-2.8 tokens/char (8-R01).
        pre_msgs = (self._normalize_messages(prefix_messages) + msgs) if prefix_messages else msgs
        max_tokens, g_est, g_n = self._guard_context(pre_msgs, tools, 0 if clear else (self._ctx_usage() or 0), max_tokens)

        kv_hit = False
        kv_resident = False
        kv_load_ms = 0.0
        incremental = False
        auto_prefix_kv: Optional[str] = None
        pending_build: Optional[tuple[str, list[dict[str, Any]]]] = None
        write_msgs = msgs
        if prefix_messages and tools:
            # 7-N08: HailoRT 5.5.0 rejects tools on a non-fresh context, so a KV-prefilled prefix and
            # tools cannot be combined; refusing beats silently dropping the system instructions.
            raise ValueError("prefix_messages cannot be combined with tools (tools require a fresh context on HailoRT 5.5.0)")
        if prefix_messages:
            norm_prefix = self._normalize_messages(prefix_messages)
            key = _hash_prefix(self.model_name, norm_prefix, enable_thinking=enable_thinking)
            if self._active_kv_key == key and not self._context_dirty:
                # device context starts exactly at the prefix: safe to continue on it
                kv_hit = True
                kv_resident = True
            else:
                with self.kv_cache.open_buffer(key) as blob:
                    if blob is not None:
                        self.clear_context()
                        self._apply_thinking(enable_thinking)
                        tl = time.perf_counter()
                        self.load_context(blob, key=key)
                        kv_load_ms = (time.perf_counter() - tl) * 1000.0
                        kv_hit = True
                if not kv_hit:
                    self.clear_context()
                    self._apply_thinking(enable_thinking)
                    warm_prompt = norm_prefix + [{"role": "user", "content": "Acknowledge."}]
                    for _ in self._raw_stream(warm_prompt, max_tokens=2, temperature=0.0, do_sample=False):
                        pass
                    self.kv_cache.put(key, self.save_context())
                    self._active_kv_key = key
                    self._context_dirty = True  # warm-up generated on top of the prefix
            # incremental prefill is disabled on the KV-prefix path: the warm-up turn makes the
            # device context differ from the logical message list
            self._incremental_base = None
        elif clear:
            # S-04: never run incremental prefill when tools are supplied (HailoRT requires fresh context)
            tail = self._try_incremental(msgs) if (not tools and (enable_thinking is None or enable_thinking == self._enable_thinking)) else None
            if tail is not None:
                incremental = True
                write_msgs = tail
            elif (
                not tools
                and len(msgs) >= 2
                and msgs[0].get("role") == "system"
                and isinstance(msgs[0].get("content"), str)
                and len(msgs[0]["content"]) >= self._auto_prefix_min_chars()
            ):
                # Automatic KV prefix caching for repeated OpenAI system prompts.
                # 1st sighting: normal prefill (no warm-up penalty on one-shot requests).
                # 2nd sighting: warm up, save KV snapshot, reload clean prefix, then answer.
                # 3rd+ sighting: reload KV snapshot directly (skips full system prefill).
                sys_prefix = [msgs[0]]
                key = _hash_prefix(self.model_name, sys_prefix, enable_thinking=enable_thinking)
                with self.kv_cache.open_buffer(key) as blob:
                    if blob is not None:
                        self.clear_context()
                        self._apply_thinking(enable_thinking)
                        tl = time.perf_counter()
                        self.load_context(blob, key=key)
                        kv_load_ms = (time.perf_counter() - tl) * 1000.0
                        kv_hit = True
                        auto_prefix_kv = "hit"
                        write_msgs = msgs[1:]
                if not kv_hit:
                    seen = self._seen_sys_prefixes.get(key, 0) + 1
                    self._seen_sys_prefixes[key] = seen
                    if seen >= 2 and self._kv_defer_enabled():
                        # perf: answer NOW with a plain full prefill; the warm-up + save_context()
                        # snapshot build runs in the background AFTER this response (started in the
                        # finally block, so rule 11 - one generate() at a time - is never violated).
                        # The 3rd sighting gets the same clean "hit" as before, and this request
                        # skips the ~1.6-4 s warm+save+reload that used to block it.
                        self.clear_context()
                        self._apply_thinking(enable_thinking)
                        auto_prefix_kv = "deferred"
                        pending_build = (key, sys_prefix)
                    elif seen >= 2:
                        self.clear_context()
                        self._apply_thinking(enable_thinking)
                        for _ in self._raw_stream(sys_prefix, max_tokens=1, temperature=0.0, do_sample=False):
                            pass
                        saved = self.save_context()
                        self.kv_cache.put(key, saved)
                        self.clear_context()
                        tl = time.perf_counter()
                        self.load_context(saved, key=key)
                        kv_load_ms = (time.perf_counter() - tl) * 1000.0
                        auto_prefix_kv = "saved"
                        write_msgs = msgs[1:]
                    else:
                        self.clear_context()
                        self._apply_thinking(enable_thinking)
                        auto_prefix_kv = "miss"
            else:
                self.clear_context()
                self._apply_thinking(enable_thinking)
        # else: explicit clear=False keeps user-managed context (historical behaviour)

        # resident-context case (KV prefix loaded / incremental continuation / clear=False): the
        # messages still to be written are counted on top of the EXACT live usage. The fresh path
        # (clear, no KV hit, not incremental) was already checked above on the whole conversation.
        if not self.mock and hasattr(self._llm, "tokenize") and self._max_ctx > 0:
            fresh = clear and not incremental and not kv_hit
            base_ctx = 0 if fresh else (self._ctx_usage() or 0)
            if not fresh and base_ctx > 0:
                max_tokens, g_est, g_n = self._guard_context(write_msgs, tools, base_ctx, max_tokens)

        t_start = time.perf_counter()
        t_first: Optional[float] = None
        n_tok = 0
        chunks: list[str] = []
        try:
            for chunk in self._raw_stream(write_msgs, max_tokens=max_tokens, temperature=temperature,
                                          do_sample=do_sample, stop=stop, seed=seed, tools=tools,
                                          top_p=top_p, top_k=top_k, frequency_penalty=frequency_penalty):
                if t_first is None:
                    t_first = time.perf_counter()
                n_tok += 1
                chunks.append(chunk)
                yield chunk
        finally:
            t_end = time.perf_counter()
            ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
            dec_s = (t_end - t_first) if t_first is not None else 0.0
            self.last_stats = {
                "kv_hit": kv_hit,
                "kv_resident": kv_resident,
                "kv_load_ms": round(kv_load_ms, 1),
                "auto_prefix_kv": auto_prefix_kv,
                "kv_build_deferred": pending_build is not None,
                "incremental_prefill": incremental,
                "ttft_ms": round(ttft * 1000.0, 1),
                "output_tokens": (n_tok - 1) if self._last_end_status == "MAX_TOKENS_REACHED" else n_tok,
                "decode_tok_s": round((n_tok - 1) / dec_s, 2) if n_tok > 1 and dec_s > 0 else 0.0,
                "total_ms": round((t_end - t_start) * 1000.0, 1),
                "finish_reason": _FINISH_REASON.get(self._last_end_status, "stop"),
                "context_tokens": self._ctx_usage(),
            }
            ctx_now = self.last_stats["context_tokens"]
            if ctx_now:
                if ctx_now > self._max_ctx > 0:
                    self.last_stats["context_overflow_suspected"] = True  # the window was exceeded on the device
                self._learn_overhead(int(ctx_now), g_est, g_n, int(self.last_stats["output_tokens"] or 0))
            # track the live context for the next incremental prefill (message path only)
            if prefix_messages is None and auto_prefix_kv is None:
                self._context_dirty = True
                self._last_messages = msgs
                self._last_raw_answer = "".join(chunks)
            else:
                self._context_dirty = True
                self._last_messages = None
                self._last_raw_answer = None
            # response fully delivered: RECORD the pending build; the server (or the next
            # request, via _flush_pending_inline) runs it when the device is free.
            # Do NOT spawn the thread here: the binding holds the GIL during generate(),
            # so the response close would stall for the whole warm-up prefill.
            if pending_build is not None:
                self._pending_build = pending_build

    def _count_tokens(self, text: str) -> int:
        """Exact token count via the model tokenizer (host-side, ~ms), memoized per text (8-O01).
        Returns -1 when no tokenizer is available: callers then skip the guard (never block generation)."""
        if self.mock or not hasattr(self._llm, "tokenize"):
            return -1
        memo = self.__dict__.setdefault("_tok_memo", OrderedDict())  # engines built via __new__ in tests
        try:
            h = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()
            n = memo.get(h)
            if n is None:
                n = len(self._llm.tokenize(text))
                if len(memo) >= self.TOK_MEMO_MAX:
                    memo.popitem(last=False)
                memo[h] = n
            return int(n)
        except Exception:  # noqa: BLE001
            return -1

    def _tools_tokens(self, tools: Optional[list[dict[str, Any]]]) -> int:
        if not tools:
            return 0
        n = self._count_tokens(json.dumps(tools, ensure_ascii=False))
        return (max(n, 0) + self.TOOLS_BOILERPLATE_TOKENS) if n >= 0 else self.TOOLS_BOILERPLATE_TOKENS

    def _template_margin(self, n_msgs: int) -> int:
        bound = self.TEMPLATE_BASE_TOKENS + self.TEMPLATE_TOKENS_PER_MESSAGE * max(1, n_msgs)
        for n, learned in self.__dict__.get("_overhead_learned", {}).items():  # overhead measured on THIS model
            if n <= n_msgs:
                bound = max(bound, int(learned * 1.1) + self.TEMPLATE_TOKENS_PER_MESSAGE * (n_msgs - n))
        return bound

    def _guard_context(self, msgs: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]],
                       base_ctx: int, max_tokens: int) -> tuple[int, int, int]:
        """Raise ContextLengthError when `base_ctx` + messages + template overhead already fill the
        window; otherwise clamp max_tokens to what is left. Returns (max_tokens, est_in, n_msgs)."""
        est_in = 0
        n_msgs = len(msgs)
        for m in msgs:
            c = m.get("content")
            n = self._count_tokens(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
            if n < 0:
                return max_tokens, 0, n_msgs
            est_in += n
        est_in += self._tools_tokens(tools)
        avail = self._max_ctx - base_ctx - est_in - self._template_margin(n_msgs)
        if avail < 1:
            raise ContextLengthError(
                f"Prompt ({est_in} + {base_ctx} ctx tokens) exceeds context window ({self._max_ctx})"
            )
        return min(max_tokens, avail), est_in, n_msgs

    def _learn_overhead(self, ctx_tokens: int, est_in: int, n_msgs: int, output_tokens: int) -> None:
        """Template overhead actually observed on the device = usage - counted input - output."""
        oh = ctx_tokens - est_in - output_tokens
        if oh > 0 and n_msgs > 0:
            learned = self.__dict__.setdefault("_overhead_learned", {})
            learned[n_msgs] = max(learned.get(n_msgs, 0), oh)
            if len(learned) > 64:
                learned.pop(next(iter(learned)))

    def _ctx_usage(self) -> Optional[int]:
        if self.mock:
            return self._mock_ctx_tokens
        try:
            return int(self._llm.get_context_usage_size())
        except Exception:  # noqa: BLE001
            return None

    def _raw_stream(
        self,
        prompt: list[dict[str, Any]] | str,
        max_tokens: int,
        temperature: float,
        do_sample: bool,
        stop: Optional[list[str]] = None,
        seed: Optional[int] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
    ) -> Iterator[str]:
        self._apply_stop(stop)
        if self.mock:
            self._pending_status = "LOGICAL_END_OF_GENERATION"
            self._mock_tools = tools
            self._mock_seed = seed
            self._mock_sampling = {
                "top_p": top_p,
                "top_k": top_k,
                "frequency_penalty": frequency_penalty,
            }
            last_text = prompt if isinstance(prompt, str) else str(prompt[-1].get("content", ""))
            self._mock_ctx_tokens += max(1, len(last_text) // 4)
            if tools:
                reply = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
            elif "json" in last_text.lower() and "tool" in last_text.lower():
                reply = '{"tool": "get_weather", "city": "Paris", "unit": "celsius"}'
            elif "json" in last_text.lower():
                reply = '{"status": "ok", "mock": true}'
            else:
                reply = f"[mock:{self.model_name}] OK"
            for word in reply.split(" "):
                yield word + " "
            self._last_end_status = self._pending_status
            return
        self._pending_status = None
        gen_kw: dict[str, Any] = {
            "prompt": prompt,
            "tools": tools,
            "seed": seed,
            "max_generated_tokens": max_tokens,
            "temperature": float(temperature) if do_sample else None,
            "do_sample": do_sample,
        }
        if do_sample and top_p is not None:
            gen_kw["top_p"] = float(top_p)
        if do_sample and top_k is not None:
            gen_kw["top_k"] = int(top_k)
        if frequency_penalty:  # 8-R05: HailoRT 5.5.0 rejects a zero frequency_penalty (llm.cpp:601) -> 0 = disabled
            gen_kw["frequency_penalty"] = float(frequency_penalty)
        with self._llm.generate(**gen_kw) as gen:
            self._active_completion = gen  # N2: abort() target while this stream is live
            try:
                for chunk in gen:
                    yield chunk
                try:
                    self._pending_status = _status_name(gen.generation_status)
                except Exception:  # noqa: BLE001
                    self._pending_status = None
            finally:
                self._active_completion = None
        self._last_end_status = self._pending_status

    def abort(self) -> bool:
        """Abort the in-flight generation (N2, rebuilt binding). Returns True if a stream
        was aborted. The completion ends ABORTED and the KV-cache stays usable, so the
        worker keeps serving the next request without a respawn."""
        gen = getattr(self, "_active_completion", None)
        if gen is None:
            return False
        try:
            gen.abort()
            return True
        except Exception:  # noqa: BLE001
            return False

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        prefix_messages: Optional[list[dict[str, Any]]] = None,
        clear: bool = True,
        stop: Optional[list[str]] = None,
        seed: Optional[int] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
    ) -> str:
        return _clean_text(
            "".join(
                self.stream(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    prefix_messages=prefix_messages,
                    clear=clear,
                    stop=stop,
                    seed=seed,
                    tools=tools,
                    top_p=top_p,
                    top_k=top_k,
                    frequency_penalty=frequency_penalty,
                )
            )
        )

    def generate_json_prefilled(
        self,
        user_prompt: str,
        required_keys: Optional[list[str]] = None,
        skip_thinking: bool = True,
        max_tokens: int = 192,
    ) -> dict[str, Any]:
        """Force JSON output by prefilling `{` (or `{\"<first_key>\": `) in raw prompt mode."""
        prefix = f'{{"{required_keys[0]}": ' if required_keys else "{"
        raw_p = self.format_raw_prefix(
            user_prompt,
            assistant_prefix=prefix,
            system_prompt="Output ONLY raw valid JSON. No markdown fences, no explanation.",
            skip_thinking=skip_thinking,
        )
        if self.mock:
            out = '{"status": "ok", "mock": true}'
        else:
            out = self.generate_raw(raw_p, assistant_prefix=prefix, max_tokens=max_tokens, temperature=0.0)
        parsed, ok, why = parse_json_strict(out, required_keys=required_keys)
        return {"ok": ok, "data": parsed, "attempts": 1, "reason": why, "raw": out}

    def generate_json(
        self,
        user_prompt: str,
        required_keys: Optional[list[str]] = None,
        max_retries: int = 2,
        max_tokens: int = 192,
    ) -> dict[str, Any]:
        """Reliable structured JSON generation using warm-KV retry loop + native tool-call fallback."""
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "Output ONLY raw valid JSON. No markdown fences, no explanation."},
            {"role": "user", "content": user_prompt},
        ]
        self.clear_context()
        attempts = 0
        raw = ""
        parsed = None
        ok = False
        why = ""
        while attempts <= max_retries:
            attempts += 1
            try:
                raw = self.generate(
                    msgs,
                    max_tokens=max_tokens,
                    temperature=0.05 if attempts == 1 else 0.3,
                    clear=False,
                )
            except ContextLengthError as e:  # 8-C06: a retry that no longer fits ends the loop cleanly
                return {"ok": False, "data": None, "attempts": attempts, "reason": "context_length_exceeded",
                        "raw": raw, "error": str(e)}
            parsed, ok, why = parse_json_strict(raw, required_keys=required_keys)
            if ok:
                break
            if required_keys is None:
                tc = parse_qwen_tool_call(raw)
                if tc is not None:
                    parsed, ok, why = tc, True, "qwen_tool_call"
                    break
            key_hint = f" containing exactly the keys {required_keys}" if required_keys else ""
            msgs = [{"role": "user", "content": f"Invalid output ({why}). Reply with ONLY one valid JSON object{key_hint}."}]
        return {"ok": ok, "data": parsed, "attempts": attempts, "reason": why, "raw": raw}

    def summarize_long(
        self,
        text: str,
        instruction: str = "Summarize concisely in bullet points.",
        chunk_chars: int = 3200,
        overlap_chars: int = 200,
        max_tokens_per_chunk: int = 160,
    ) -> dict[str, Any]:
        """Map-reduce helper to exceed the official 2,048-token HEF context cap.

        8-C06: chunks are cut on TOKEN counts (a 3,200-char Chinese chunk is ~3,000 tokens), never
        on characters, and the reduce step recurses while the merged partials do not fit the map
        budget, instead of raising ContextLengthError after ~13 chunks.
        """
        budget = self._map_budget() - 96
        chunks = self._chunk_by_tokens(text, budget=budget, overlap_chars=overlap_chars, char_fallback=chunk_chars)
        if len(chunks) <= 1:
            ans = self.generate([{"role": "user", "content": f"{instruction}\n\n{chunks[0] if chunks else ''}"}], max_tokens=256)
            return {"chunks": max(1, len(chunks)), "partials": [], "summary": ans}
        partials = []
        for c in chunks:
            p = self.generate(
                [{"role": "user", "content": f"Extract the key facts concisely:\n\n{c}"}],
                max_tokens=max_tokens_per_chunk,
                temperature=0.1,
            )
            partials.append(p)
        levels = 0
        while levels < 4:
            merged = "\n---\n".join(partials)
            n = self._count_tokens(merged)
            if n < 0 or n + 96 <= self._map_budget():
                break
            levels += 1
            partials = [
                self.generate([{"role": "user", "content": f"Extract the key facts concisely:\n\n{c}"}],
                              max_tokens=max_tokens_per_chunk, temperature=0.1)
                for c in self._chunk_by_tokens(merged, budget=budget, overlap_chars=0, char_fallback=chunk_chars)
            ]
        final = self.generate(
            [{"role": "user", "content": f"{instruction}\n\n{'\n---\n'.join(partials)}"}],
            max_tokens=256,
            temperature=0.1,
        )
        return {"chunks": len(chunks), "partials": partials, "summary": final, "reduce_levels": levels}

    def _map_budget(self) -> int:
        """Input tokens a map/reduce request may use: window minus the answer and the template margin."""
        return max(256, self._max_ctx - 256 - self._template_margin(1)) if self._max_ctx else 1500

    def _chunk_by_tokens(self, text: str, budget: int, overlap_chars: int = 0, char_fallback: int = 3200) -> list[str]:
        """Split `text` into consecutive pieces of at most `budget` tokens (piece-wise token counts,
        each piece counted once and memoized). Falls back to the character budget without a tokenizer."""
        if not text:
            return []
        pieces = [p for p in re.split(r"(?<=[.!?\u3002\uff01\uff1f\n])\s*", text) if p]
        counts = [self._count_tokens(p) for p in pieces]
        if not pieces or any(c < 0 for c in counts):
            return [text[i:i + char_fallback] for i in range(0, len(text), char_fallback)]
        out: list[str] = []
        cur: list[str] = []
        cur_n = 0
        for p, n in zip(pieces, counts):
            if n > budget:  # one huge piece: cut by characters at this piece's own chars-per-token ratio
                if cur:
                    out.append("".join(cur))
                    cur, cur_n = [], 0
                ratio = max(4, len(p) // max(1, n))
                step = max(64, budget * ratio)
                out.extend(p[i:i + step] for i in range(0, len(p), step))
                continue
            if cur and cur_n + n > budget:
                out.append("".join(cur))
                tail = cur[-1][-overlap_chars:] if overlap_chars else ""
                cur = [tail] if tail else []
                cur_n = self._count_tokens(tail) if tail else 0
                cur_n = max(cur_n, 0)
            cur.append(p)
            cur_n += n
        if cur:
            out.append("".join(cur))
        return out or [text]


class VLMEngine:
    """Managed Hailo-10H VLM with RGB safety, greedy-mode fix, hot image KV follow-ups & video support."""

    HOT_IMAGE_MAX_TURNS = 8  # follow-ups answered on one encoded image before a forced re-encode

    def __init__(
        self,
        hef_path: str | Path,
        device: Optional[UGenDevice] = None,
        optimize_memory_on_device: bool = True,
        kv_cache: Optional[KVCacheStore] = None,
    ) -> None:
        self.hef_path = Path(hef_path).resolve()
        self.model_name = self.hef_path.stem
        self.device = device or get_device()
        self.mock = self.device.mock
        self.load_s = 0.0
        self.frame_shape = (288, 512, 3)
        self.kv_cache = kv_cache or KVCacheStore(max_items=4, max_ram_mb=768.0)
        # N3 hot-image bookkeeping: sha1 of the frame encoded in the live context, and
        # how many follow-ups were answered on it (the context grows with each turn)
        self._hot_image: Optional[str] = None
        self._hot_turns = 0
        self._active_completion: Any = None
        self.last_stats: dict[str, Any] = {}  # 8-C02: the worker's telemetry reads it on ANY engine
        self._max_ctx = 2048

        t0 = time.perf_counter()
        if self.mock:
            self._vlm = None
            self.load_s = time.perf_counter() - t0
            return

        from hailo_platform.genai import VLM

        self.device.check_oom_guard(self.hef_path, optimize_memory=optimize_memory_on_device)
        self._vlm = VLM(
            self.device.vdevice,
            str(self.hef_path),
            optimize_memory_on_device=optimize_memory_on_device,
        )
        self.device.keep(self._vlm)
        self.device.note_loaded_hef(self.hef_path, optimize_memory=optimize_memory_on_device)
        sh = self._vlm.input_frame_shape()
        self.frame_shape = (int(sh[0]), int(sh[1]), int(sh[2]) if len(sh) > 2 else 3)
        try:
            self._max_ctx = int(self._vlm.max_context_capacity())
        except Exception:  # noqa: BLE001
            pass
        self.load_s = time.perf_counter() - t0

    def _guard(self, question: str, max_tokens: int, image_tokens: int = 0) -> int:
        """8-C06: VLM context window check — live usage (the image KV once encoded) + question
        + image tokens still to encode + template margin must leave room for at least one token."""
        if self.mock or not self._max_ctx:
            return max_tokens
        try:
            ctx = int(self._vlm.get_context_usage_size())
            q = (len(self._vlm.tokenize(question)) + 48) if hasattr(self._vlm, "tokenize") else 0
        except Exception:  # noqa: BLE001
            return max_tokens
        avail = self._max_ctx - ctx - q - image_tokens
        if avail < 1:
            raise ContextLengthError(
                f"VLM prompt ({ctx} ctx + question/image tokens) exceeds context window ({self._max_ctx})"
            )
        return min(max_tokens, avail)

    @staticmethod
    def _frame_tokens(frame_shape: tuple) -> int:
        # Qwen2/3-VL: 14-px patches merged 2x2 -> (h/28)*(w/28) tokens; x2 safety for other patch sizes
        h, w = int(frame_shape[0]), int(frame_shape[1])
        return 2 * max(1, (h // 28) * (w // 28))

    def save_context(self) -> Any:
        """Save VLM KV context (zero-copy read-only uint8 view via P8 when available)."""
        if self.mock:
            return b'{"vlm_mock": true}'
        if hasattr(self._vlm, "_save_context_buffer"):
            return self._vlm._save_context_buffer()
        return bytes(self._vlm.save_context())

    def load_context(self, data: Any) -> None:
        if self.mock:
            return
        self._vlm.load_context(data)

    def stream(
        self,
        image_rgb: Any,
        question: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
        clear: bool = True,
        videos: Optional[list[list[Any]]] = None,
    ) -> Iterator[str]:
        """F1: Token-by-token streaming from the VLM (supports optional raw frames/videos)."""
        if self.mock:
            self.last_stats = {"ttft_ms": 10.0, "total_ms": 20.0, "output_tokens": 4, "finish_reason": "stop"}
            for w in f"[mock:{self.model_name}] VLM stream OK".split(" "):
                yield w + " "
            return
        frames = [self._to_frame(image_rgb)] if image_rgb is not None else []
        vids = [[self._to_frame(f) for f in v] for v in (videos or [])]
        # P-03: reuse hot-image KV when streaming a follow-up on the exact same frame (no videos)
        reuse_hot_stream = False
        if frames and not vids and clear:
            img_hash = hashlib.sha1(frames[0].tobytes()).hexdigest()
            if img_hash == self._hot_image and self._hot_turns < self.HOT_IMAGE_MAX_TURNS:
                reuse_hot_stream = True
                self._hot_turns += 1
            else:
                self._vlm.clear_context()
                self._hot_image, self._hot_turns = img_hash, 0
        elif clear:
            self._vlm.clear_context()
            self._hot_image, self._hot_turns = None, 0
        user_content: list[dict[str, Any]] = []
        if not reuse_hot_stream:
            for _ in frames:
                user_content.append({"type": "image"})
            for _ in vids:
                user_content.append({"type": "video"})
        user_content.append({"type": "text", "text": question})
        prompt = (
            [{"role": "user", "content": user_content}]
            if reuse_hot_stream
            else [
                {"role": "system", "content": "Be concise and accurate."},
                {"role": "user", "content": user_content},
            ]
        )
        max_tokens = self._guard(question, max_tokens, image_tokens=0 if reuse_hot_stream else self._frame_tokens(self.frame_shape) * (len(frames) + 4 * len(vids)))
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        n_tok = 0
        end_status: Optional[str] = None
        do_sample = temperature > 0.05
        scrubber = StopTokenFilter(["<|im_end|>", "<|endoftext|>", "<|eot_id|>"])
        try:
            kwargs: dict[str, Any] = {
                "prompt": prompt,
                "frames": [] if reuse_hot_stream else frames,
                "max_generated_tokens": max_tokens,
                "temperature": float(temperature) if do_sample else None,
                "frequency_penalty": 1.15 if do_sample else None,
                "top_p": 0.9 if do_sample else None,
                "top_k": 40 if do_sample else None,
                "do_sample": do_sample,
            }
            if vids:
                kwargs["videos"] = vids
            with self._vlm.generate(**kwargs) as gen:
                self._active_completion = gen
                for c in gen:
                    if t_first is None:
                        t_first = time.perf_counter()
                    clean = scrubber.feed(c)
                    if clean:
                        n_tok += 1
                        yield clean
                tail = scrubber.flush()
                if tail:
                    n_tok += 1
                    yield tail
                try:
                    end_status = _status_name(gen.generation_status)
                except Exception:  # noqa: BLE001
                    end_status = None
        finally:
            self._active_completion = None
            if end_status != "LOGICAL_END_OF_GENERATION":
                self._hot_image = None
            t_end = time.perf_counter()
            self.last_stats = {
                "ttft_ms": round(((t_first or t_end) - t0) * 1000.0, 1),
                "total_ms": round((t_end - t0) * 1000.0, 1),
                "output_tokens": n_tok,
                "reused_image_kv": reuse_hot_stream,
                "finish_reason": _FINISH_REASON.get(end_status, "stop"),
            }

    def _to_frame(self, image_rgb: Any) -> Any:
        import numpy as np

        h, w = self.frame_shape[0], self.frame_shape[1]
        if isinstance(image_rgb, np.ndarray) and image_rgb.ndim == 3 and image_rgb.shape[2] == 3:
            if image_rgb.shape[0] == h and image_rgb.shape[1] == w and image_rgb.dtype == np.uint8:
                return np.ascontiguousarray(image_rgb)
            try:
                import cv2
                resized = cv2.resize(
                    image_rgb if image_rgb.dtype == np.uint8 else np.asarray(image_rgb, dtype=np.uint8),
                    (w, h),
                    interpolation=cv2.INTER_LINEAR,
                )
                return np.ascontiguousarray(resized)
            except ImportError:
                pass
        from PIL import Image

        if isinstance(image_rgb, np.ndarray):
            pil = Image.fromarray(image_rgb).convert("RGB").resize((w, h))
        else:
            pil = image_rgb.convert("RGB").resize((w, h))
        return np.ascontiguousarray(np.array(pil, dtype=np.uint8))

    def _image_kv_key(self, img_hash: str) -> str:
        return f"vlm:{self.model_name}:{img_hash}"

    def analyze(
        self,
        image_rgb: Any,
        question: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
        clear: bool = True,
        reuse_hot: bool = True,
        cache_image_kv: bool = False,
    ) -> dict[str, Any]:
        """Analyze an RGB image. Defaults to do_sample=True (fixes Qwen2-VL empty greedy output).

        reuse_hot: if the image is byte-identical to the one already encoded in the live
        context, answer on the hot image KV without re-encoding (N3).
        cache_image_kv: opt-in (S-24) — when True, stores the post-turn KV context in self.kv_cache
        for A->B->A reuse (off by default because post-turn KV includes Q1+R1 and costs save_context()).
        """
        import numpy as np

        if self.mock:
            # exercise the same hot-image + opt-in multi-image KV bookkeeping as the hardware path
            h = hashlib.sha1(np.asarray(image_rgb).tobytes()).hexdigest()
            kv_key = self._image_kv_key(h)
            if reuse_hot and clear and h == self._hot_image:
                if self._hot_turns < self.HOT_IMAGE_MAX_TURNS:
                    self._hot_turns += 1
                    return {
                        "model": self.model_name,
                        "answer": f"[mock:{self.model_name}] Followup: {question[:60]}",
                        "ttft_ms": 5.0, "total_ms": 10.0, "output_tokens": 5,
                        "finish_reason": "stop", "reused_image_kv": True, "hot_turn": self._hot_turns,
                    }
                # cap reached on active image: fall through to force a fresh re-encode
            elif cache_image_kv and reuse_hot and clear and self.kv_cache.get(kv_key) is not None:
                self._hot_image, self._hot_turns = h, 1
                return {
                    "model": self.model_name,
                    "answer": f"[mock:{self.model_name}] CachedImage: {question[:60]}",
                    "ttft_ms": 6.0, "total_ms": 12.0, "output_tokens": 5,
                    "finish_reason": "stop", "reused_image_kv": True, "kv_cache_hit": True, "hot_turn": 1,
                }
            self._hot_image, self._hot_turns = h, 0
            if cache_image_kv:
                self.kv_cache.put(kv_key, self.save_context())
            return {
                "model": self.model_name,
                "answer": f"[mock:{self.model_name}] Image analyzed: {question[:60]}",
                "ttft_ms": 10.0,
                "total_ms": 20.0,
                "output_tokens": 6,
                "finish_reason": "stop",
                "reused_image_kv": False,
                "kv_cache_hit": False,
            }

        frame = self._to_frame(image_rgb)
        img_hash = hashlib.sha1(frame.tobytes()).hexdigest()
        kv_key = self._image_kv_key(img_hash)
        if reuse_hot and clear and img_hash == self._hot_image:
            if self._hot_turns < self.HOT_IMAGE_MAX_TURNS:
                # N3: same image as the one already in the context -> no re-encode
                res = self.ask_followup(question, max_tokens=max_tokens, temperature=temperature)
                self._hot_turns += 1
                res["reused_image_kv"] = True
                res["hot_turn"] = self._hot_turns
                return res
            # cap reached on active image: fall through to force a fresh re-encode
        elif cache_image_kv and reuse_hot and clear:
            with self.kv_cache.open_buffer(kv_key) as cached_blob:
                if cached_blob is not None:
                    self._vlm.clear_context()
                    self.load_context(cached_blob)
                    self._hot_image, self._hot_turns = img_hash, 1
                    res = self.ask_followup(question, max_tokens=max_tokens, temperature=temperature)
                    res["reused_image_kv"] = True
                    res["kv_cache_hit"] = True
                    res["hot_turn"] = 1
                    return res
        if clear:
            self._vlm.clear_context()
        self._hot_image, self._hot_turns = img_hash, 0
        prompt = [
            {"role": "system", "content": "Be concise and accurate."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
        ]
        max_tokens = self._guard(question, max_tokens, image_tokens=self._frame_tokens(self.frame_shape))
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        chunks: list[str] = []
        end_status: Optional[str] = None
        do_sample = temperature > 0.05
        try:
            with self._vlm.generate(
                prompt=prompt,
                frames=[frame],
                max_generated_tokens=max_tokens,
                temperature=float(temperature) if do_sample else None,
                frequency_penalty=1.15 if do_sample else None,
                top_p=0.9 if do_sample else None,
                top_k=40 if do_sample else None,
                do_sample=do_sample,
            ) as gen:
                self._active_completion = gen
                for c in gen:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(c)
                try:
                    end_status = _status_name(gen.generation_status)
                except Exception:  # noqa: BLE001
                    end_status = None
        finally:
            self._active_completion = None
        t_end = time.perf_counter()
        ans = _clean_text("".join(chunks)).split(". [{'type'")[0].strip()
        if end_status != "LOGICAL_END_OF_GENERATION":
            self._hot_image = None  # truncated/aborted/unknown: never reuse a dirty context
        elif cache_image_kv and reuse_hot and clear:
            try:
                self.kv_cache.put(kv_key, self.save_context())
            except Exception:  # noqa: BLE001
                pass
        return {
            "model": self.model_name,
            "answer": ans,
            "reused_image_kv": False,
            "kv_cache_hit": False,
            "ttft_ms": round(((t_first or t_end) - t0) * 1000.0, 1),
            "total_ms": round((t_end - t0) * 1000.0, 1),
            "output_tokens": len(chunks),
            "finish_reason": _FINISH_REASON.get(end_status, "stop"),
        }

    def ask_followup(self, question: str, max_tokens: int = 128, temperature: float = 0.2) -> dict[str, Any]:
        """Ask a follow-up question against the HOT image KV-cache (2.33x faster TTFT, zero re-encode)."""
        if self.mock:
            return {"model": self.model_name, "answer": f"[mock:{self.model_name}] Followup: {question[:60]}", "ttft_ms": 5.0, "total_ms": 10.0, "output_tokens": 5, "finish_reason": "stop"}
        prompt = [{"role": "user", "content": [{"type": "text", "text": question}]}]
        max_tokens = self._guard(question, max_tokens)
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        chunks: list[str] = []
        end_status: Optional[str] = None
        do_sample = temperature > 0.05
        try:
            with self._vlm.generate(
                prompt=prompt,
                frames=[],
                max_generated_tokens=max_tokens,
                temperature=float(temperature) if do_sample else None,
                frequency_penalty=1.15 if do_sample else None,
                top_p=0.9 if do_sample else None,
                top_k=40 if do_sample else None,
                do_sample=do_sample,
            ) as gen:
                self._active_completion = gen
                for c in gen:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(c)
                try:
                    end_status = _status_name(gen.generation_status)
                except Exception:  # noqa: BLE001
                    end_status = None
        finally:
            self._active_completion = None
        if end_status != "LOGICAL_END_OF_GENERATION":
            self._hot_image = None
        t_end = time.perf_counter()
        return {
            "model": self.model_name,
            "answer": _clean_text("".join(chunks)),
            "reused_image_kv": True,
            "ttft_ms": round(((t_first or t_end) - t0) * 1000.0, 1),
            "total_ms": round((t_end - t0) * 1000.0, 1),
            "output_tokens": len(chunks),
            "finish_reason": _FINISH_REASON.get(end_status, "stop"),
        }

    def abort(self) -> bool:
        """Abort the in-flight VLM generation (N2, rebuilt binding)."""
        gen = getattr(self, "_active_completion", None)
        if gen is None:
            return False
        try:
            gen.abort()
            return True
        except Exception:  # noqa: BLE001
            return False
