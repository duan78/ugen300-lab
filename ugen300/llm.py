"""ugen300.llm - GenAI LLM & VLM engines with KV-cache snapshots, structured JSON retry & map-reduce.

Key optimizations measured live on HailoRT 5.5.0:
  - Native KV-cache persistence (save_context / load_context): 4.1x faster TTFT on Llama3.2-1B
    (~1330 tok: 4698 ms -> 1138 ms), 10-18x projected on Qwen3-4B (60 tok/s prefill).
  - Never call llm.release() for hot-swap (5.5.0 only frees ~75 MB of 1.9 GB and breaks the next
    LLM load). Use ugen300.server's worker respawn instead.
  - Structured JSON output via parse + warm-KV retry loop + native Qwen2-FC tool-call parser.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator, Optional

from .device import UGenDevice, get_device

STOP_TOKENS_CLEAN = ("<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<eos>", "<turn|>", "<end_of_turn>")


def _clean_text(text: str) -> str:
    for s in STOP_TOKENS_CLEAN:
        text = text.replace(s, "")
    return text.strip()


def _hash_prefix(model_name: str, prefix_messages: list[dict[str, Any]]) -> str:
    payload = json.dumps({"model": model_name, "messages": prefix_messages}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def parse_qwen_tool_call(text: str) -> Optional[dict[str, Any]]:
    """Parse Qwen2-Function-Calling native `{"tool": {"name": ..., "arguments": ...}}` JSON."""
    cleaned = _clean_text(text)
    m = re.search(r"\{.*\}", cleaned, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    if isinstance(obj, dict) and isinstance(obj.get("tool"), dict) and "name" in obj["tool"]:
        return obj["tool"]
    return None


def parse_json_strict(text: str, required_keys: Optional[list[str]] = None) -> tuple[Optional[dict[str, Any]], bool, str]:
    """Extract and validate a top-level JSON object from model output.

    Returns (parsed_obj_or_None, schema_ok, reason).
    """
    cleaned = _clean_text(text)
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    m = re.search(r"\{.*\}", cleaned, re.S)
    if not m:
        return None, False, "no JSON object found"
    try:
        obj = json.loads(m.group(0))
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
    """Bounded LRU RAM + optional disk cache for HailoRT GenAI `save_context()` blobs."""

    def __init__(self, max_items: int = 8, max_ram_mb: float = 512.0, disk_dir: Optional[Path] = None) -> None:
        self.max_items = max(1, int(max_items))
        self.max_ram_bytes = int(max_ram_mb * 1024 * 1024)
        self.disk_dir = Path(disk_dir) if disk_dir else None
        if self.disk_dir:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self._mem: OrderedDict[str, bytes] = OrderedDict()
        self._mem_bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[bytes]:
        if key in self._mem:
            self._mem.move_to_end(key)
            self.hits += 1
            return self._mem[key]
        if self.disk_dir:
            fp = self.disk_dir / f"{key}.kv"
            if fp.exists():
                data = fp.read_bytes()
                self._put_mem(key, data)
                self.hits += 1
                return data
        self.misses += 1
        return None

    def put(self, key: str, data: bytes) -> None:
        self._put_mem(key, data)
        if self.disk_dir:
            fp = self.disk_dir / f"{key}.kv"
            tmp = fp.with_suffix(".kv.tmp")
            tmp.write_bytes(data)
            tmp.replace(fp)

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
        return {
            "items": len(self._mem),
            "ram_mb": round(self._mem_bytes / (1024 * 1024), 2),
            "hits": self.hits,
            "misses": self.misses,
            "disk_dir": str(self.disk_dir) if self.disk_dir else None,
        }


class LLMEngine:
    """Managed Hailo-10H LLM with KV prefix caching, JSON retry, and map-reduce."""

    def __init__(
        self,
        hef_path: str | Path,
        device: Optional[UGenDevice] = None,
        kv_cache: Optional[KVCacheStore] = None,
        enable_thinking: Optional[bool] = None,
    ) -> None:
        self.hef_path = Path(hef_path).resolve()
        self.model_name = self.hef_path.stem
        self.device = device or get_device()
        self.mock = self.device.mock
        self.kv_cache = kv_cache or KVCacheStore()
        self.load_s = 0.0
        self._max_ctx = 2048
        self._mock_ctx_bytes = b""
        self._mock_ctx_tokens = 0
        self.last_stats: dict[str, Any] = {}

        t0 = time.perf_counter()
        if self.mock:
            self._llm = None
            self.load_s = time.perf_counter() - t0
            return

        from hailo_platform.genai import LLM

        self.device.check_oom_guard(self.hef_path)
        self._llm = LLM(self.device.vdevice, str(self.hef_path))
        self.device.keep(self._llm)
        try:
            self._max_ctx = int(self._llm.max_context_capacity())
        except Exception:  # noqa: BLE001
            self._max_ctx = 2048
        if enable_thinking is not None and hasattr(self._llm, "set_chat_template_kwargs"):
            try:
                self._llm.set_chat_template_kwargs({"enable_thinking": bool(enable_thinking)})
            except Exception:  # noqa: BLE001
                pass
        self.load_s = time.perf_counter() - t0

    @property
    def max_context(self) -> int:
        return self._max_ctx

    def _normalize_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Llama models expect plain string content; Qwen/Gemma accept either."""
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
        if self.mock:
            self._mock_ctx_tokens = 0
            return
        self._llm.clear_context()

    def save_context(self) -> bytes:
        if self.mock:
            return json.dumps({"tokens": self._mock_ctx_tokens}).encode("utf-8")
        return bytes(self._llm.save_context())

    def load_context(self, data: bytes) -> None:
        if self.mock:
            self._mock_ctx_tokens = int(json.loads(data.decode("utf-8")).get("tokens", 0))
            return
        self._llm.load_context(data)

    def stream(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        do_sample: Optional[bool] = None,
        prefix_messages: Optional[list[dict[str, Any]]] = None,
        clear: bool = True,
    ) -> Iterator[str]:
        """Stream generated text chunks, optionally reusing a cached KV prefix snapshot."""
        msgs = self._normalize_messages(messages)
        if do_sample is None:
            do_sample = temperature > 0.05

        kv_hit = False
        kv_load_ms = 0.0
        if prefix_messages:
            norm_prefix = self._normalize_messages(prefix_messages)
            key = _hash_prefix(self.model_name, norm_prefix)
            blob = self.kv_cache.get(key)
            if blob is not None:
                self.clear_context()
                tl = time.perf_counter()
                self.load_context(blob)
                kv_load_ms = (time.perf_counter() - tl) * 1000.0
                kv_hit = True
            else:
                self.clear_context()
                warm_prompt = norm_prefix + [{"role": "user", "content": "Acknowledge."}]
                for _ in self._raw_stream(warm_prompt, max_tokens=2, temperature=0.0, do_sample=False):
                    pass
                self.kv_cache.put(key, self.save_context())
        elif clear:
            self.clear_context()

        t_start = time.perf_counter()
        t_first: Optional[float] = None
        n_tok = 0
        for chunk in self._raw_stream(msgs, max_tokens=max_tokens, temperature=temperature, do_sample=do_sample):
            if t_first is None:
                t_first = time.perf_counter()
            n_tok += 1
            yield chunk
        t_end = time.perf_counter()
        ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
        dec_s = (t_end - t_first) if t_first is not None else 0.0
        self.last_stats = {
            "kv_hit": kv_hit,
            "kv_load_ms": round(kv_load_ms, 1),
            "ttft_ms": round(ttft * 1000.0, 1),
            "output_tokens": n_tok,
            "decode_tok_s": round((n_tok - 1) / dec_s, 2) if n_tok > 1 and dec_s > 0 else 0.0,
            "total_ms": round((t_end - t_start) * 1000.0, 1),
        }

    def _raw_stream(
        self,
        msgs: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        do_sample: bool,
    ) -> Iterator[str]:
        if self.mock:
            last_text = str(msgs[-1].get("content", ""))
            self._mock_ctx_tokens += max(1, len(last_text) // 4)
            if "json" in last_text.lower() and "tool" in last_text.lower():
                reply = '{"tool": "get_weather", "city": "Paris", "unit": "celsius"}'
            elif "json" in last_text.lower():
                reply = '{"status": "ok", "mock": true}'
            else:
                reply = f"[mock:{self.model_name}] OK"
            for word in reply.split(" "):
                yield word + " "
            return
        with self._llm.generate(
            prompt=msgs,
            max_generated_tokens=max_tokens,
            temperature=temperature if do_sample else None,
            do_sample=do_sample,
        ) as gen:
            for chunk in gen:
                yield chunk

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        prefix_messages: Optional[list[dict[str, Any]]] = None,
        clear: bool = True,
    ) -> str:
        return _clean_text(
            "".join(
                self.stream(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    prefix_messages=prefix_messages,
                    clear=clear,
                )
            )
        )

    def generate_json(
        self,
        user_prompt: str,
        required_keys: Optional[list[str]] = None,
        max_retries: int = 2,
        max_tokens: int = 192,
    ) -> dict[str, Any]:
        """Reliable structured JSON generation using warm-KV retry loop."""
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
            raw = self.generate(
                msgs,
                max_tokens=max_tokens,
                temperature=0.05 if attempts == 1 else 0.3,
                clear=False,
            )
            parsed, ok, why = parse_json_strict(raw, required_keys=required_keys)
            if ok:
                break
            # Fallback check for Qwen2-Function-Calling native wrapper
            if required_keys is None:
                tc = parse_qwen_tool_call(raw)
                if tc is not None:
                    parsed, ok, why = tc, True, "qwen_tool_call"
                    break
            # Warm KV-cache correction turn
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
        """Map-reduce helper to exceed the official 2,048-token HEF context cap."""
        chunks: list[str] = []
        i = 0
        while i < len(text):
            chunks.append(text[i : i + chunk_chars])
            if i + chunk_chars >= len(text):
                break
            i += max(1, chunk_chars - overlap_chars)
        if len(chunks) == 1:
            ans = self.generate([{"role": "user", "content": f"{instruction}\n\n{chunks[0]}"}], max_tokens=256)
            return {"chunks": 1, "partials": [], "summary": ans}
        partials = []
        for c in chunks:
            p = self.generate(
                [{"role": "user", "content": f"Extract the key facts concisely:\n\n{c}"}],
                max_tokens=max_tokens_per_chunk,
                temperature=0.1,
            )
            partials.append(p)
        merged = "\n---\n".join(partials)
        final = self.generate(
            [{"role": "user", "content": f"{instruction}\n\n{merged}"}],
            max_tokens=256,
            temperature=0.1,
        )
        return {"chunks": len(chunks), "partials": partials, "summary": final}


class VLMEngine:
    """Managed Hailo-10H VLM with RGB safety and image KV-cache snapshots."""

    def __init__(
        self,
        hef_path: str | Path,
        device: Optional[UGenDevice] = None,
        optimize_memory_on_device: bool = True,
    ) -> None:
        self.hef_path = Path(hef_path).resolve()
        self.model_name = self.hef_path.stem
        self.device = device or get_device()
        self.mock = self.device.mock
        self.load_s = 0.0
        self.frame_shape = (288, 512, 3)

        t0 = time.perf_counter()
        if self.mock:
            self._vlm = None
            self.load_s = time.perf_counter() - t0
            return

        from hailo_platform.genai import VLM

        self.device.check_oom_guard(self.hef_path)
        self._vlm = VLM(
            self.device.vdevice,
            str(self.hef_path),
            optimize_memory_on_device=optimize_memory_on_device,
        )
        self.device.keep(self._vlm)
        sh = self._vlm.input_frame_shape()
        self.frame_shape = (int(sh[0]), int(sh[1]), int(sh[2]) if len(sh) > 2 else 3)
        self.load_s = time.perf_counter() - t0

    def analyze(
        self,
        image_rgb: Any,
        question: str,
        max_tokens: int = 128,
        temperature: float = 0.05,
    ) -> dict[str, Any]:
        import numpy as np

        h, w = self.frame_shape[0], self.frame_shape[1]
        if self.mock:
            return {
                "model": self.model_name,
                "answer": f"[mock:{self.model_name}] Image analyzed: {question[:60]}",
                "ttft_ms": 10.0,
                "total_ms": 20.0,
                "output_tokens": 6,
            }

        from PIL import Image

        if isinstance(image_rgb, np.ndarray):
            pil = Image.fromarray(image_rgb).convert("RGB").resize((w, h))
        else:
            pil = image_rgb.convert("RGB").resize((w, h))
        frame = np.ascontiguousarray(np.array(pil, dtype=np.uint8))

        self._vlm.clear_context()
        prompt = [
            {"role": "system", "content": "Be concise and accurate."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
        ]
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        chunks: list[str] = []
        with self._vlm.generate(
            prompt=prompt,
            frames=[frame],
            max_generated_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0.05,
        ) as gen:
            for c in gen:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(c)
        t_end = time.perf_counter()
        ans = _clean_text("".join(chunks))
        return {
            "model": self.model_name,
            "answer": ans,
            "ttft_ms": round(((t_first or t_end) - t0) * 1000.0, 1),
            "total_ms": round((t_end - t0) * 1000.0, 1),
            "output_tokens": len(chunks),
        }
