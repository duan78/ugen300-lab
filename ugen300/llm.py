"""ugen300.llm - GenAI LLM & VLM engines with optimize_memory_on_device, raw-prefix JSON/FIM/R1 & resident KV cache.

Key optimizations verified live on HailoRT 5.5.0:
  - optimize_memory_on_device=True by default: frees 418 MB on Llama3.2-1B (5.5s -> 3.18s load)
    and 605 MB on Qwen3-4B (6236 -> 5631 MB SoC DRAM), unlocking Qwen3-4B + Whisper-Medium coexistence.
  - Resident KV-cache key tracking (_active_kv_key): avoids redundant 1.15-3.85s USB reload when
    the requested prefix is already hot in SoC DRAM.
  - Raw string prompts + assistant prefix forcing: JSON prefill ("{"), FIM completion, and
    DeepSeek-R1 <think> bypass (<think>\\n</think>\\n).
  - ThinkSplitter streaming parser + truncated stop-marker sanitizer (from ASUS OfflineChat).
  - VLM greedy-mode bug fix (do_sample=True, temperature=0.2, freq_penalty=1.15 on Qwen2-VL),
    hot image follow-ups (TTFT 2.33x), and native video analysis (`videos=`).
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


def _clean_text(text: str) -> str:
    for s in STOP_TOKENS_CLEAN:
        text = text.replace(s, "")
    text = _TRUNC_MARKER_RE.sub("", text)
    return text.strip()


def _hash_prefix(model_name: str, prefix_messages: list[dict[str, Any]]) -> str:
    payload = json.dumps({"model": model_name, "messages": prefix_messages}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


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


def parse_qwen_tool_call(text: str) -> Optional[dict[str, Any]]:
    """Parse Qwen2-Function-Calling native `{"tool": {"name": ..., "arguments": ...}}` JSON."""
    obj, ok, _ = parse_json_strict(text)
    if ok and isinstance(obj, dict) and isinstance(obj.get("tool"), dict) and "name" in obj["tool"]:
        return obj["tool"]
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

    def __init__(self, max_items: int = 8, max_ram_mb: float = 512.0, disk_dir: Optional[Path] = None, compress_disk: bool = True) -> None:
        self.max_items = max(1, int(max_items))
        self.max_ram_bytes = int(max_ram_mb * 1024 * 1024)
        self.disk_dir = Path(disk_dir) if disk_dir else None
        self.compress_disk = compress_disk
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
            fp_z = self.disk_dir / f"{key}.kvz"
            if fp_z.exists():
                import zlib
                data = zlib.decompress(fp_z.read_bytes())
                self._put_mem(key, data)
                self.hits += 1
                return data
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
            if self.compress_disk:
                import zlib
                fp = self.disk_dir / f"{key}.kvz"
                tmp = fp.with_suffix(".kvz.tmp")
                tmp.write_bytes(zlib.compress(data, level=1))
            else:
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
    """Managed Hailo-10H LLM with optimize_memory, resident KV cache, raw-prefix JSON/FIM/R1 & map-reduce."""

    def __init__(
        self,
        hef_path: str | Path,
        device: Optional[UGenDevice] = None,
        kv_cache: Optional[KVCacheStore] = None,
        enable_thinking: Optional[bool] = None,
        optimize_memory_on_device: bool = True,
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
        self.last_stats: dict[str, Any] = {}

        t0 = time.perf_counter()
        if self.mock:
            self._llm = None
            self.load_s = time.perf_counter() - t0
            return

        from hailo_platform.genai import LLM

        self.device.check_oom_guard(self.hef_path)
        self._llm = LLM(
            self.device.vdevice,
            str(self.hef_path),
            optimize_memory_on_device=optimize_memory_on_device,
        )
        self.device.keep(self._llm)
        self.device.note_loaded_hef(self.hef_path)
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
        if self.mock:
            self._mock_ctx_tokens = 0
            return
        self._llm.clear_context()

    def save_context(self) -> bytes:
        if self.mock:
            return json.dumps({"tokens": self._mock_ctx_tokens}).encode("utf-8")
        return bytes(self._llm.save_context())

    def load_context(self, data: bytes, key: Optional[str] = None) -> None:
        if self.mock:
            self._mock_ctx_tokens = int(json.loads(data.decode("utf-8")).get("tokens", 0))
            self._active_kv_key = key
            return
        self._llm.load_context(data)
        self._active_kv_key = key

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
    ) -> Iterator[str]:
        """Generate directly from a raw string prompt (enables JSON prefix forcing, FIM, <think> bypass)."""
        if clear:
            self.clear_context()
        if do_sample is None:
            do_sample = temperature > 0.05
        t_start = time.perf_counter()
        t_first: Optional[float] = None
        n_tok = 0
        for chunk in self._raw_stream(raw_prompt, max_tokens=max_tokens, temperature=temperature, do_sample=do_sample):
            if t_first is None:
                t_first = time.perf_counter()
            n_tok += 1
            yield chunk
        t_end = time.perf_counter()
        ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
        dec_s = (t_end - t_first) if t_first is not None else 0.0
        self.last_stats = {
            "kv_hit": False,
            "kv_resident": False,
            "kv_load_ms": 0.0,
            "ttft_ms": round(ttft * 1000.0, 1),
            "output_tokens": n_tok,
            "decode_tok_s": round((n_tok - 1) / dec_s, 2) if n_tok > 1 and dec_s > 0 else 0.0,
            "total_ms": round((t_end - t_start) * 1000.0, 1),
        }

    def generate_raw(self, raw_prompt: str, assistant_prefix: str = "", max_tokens: int = 256, temperature: float = 0.0) -> str:
        text = "".join(self.stream_raw(raw_prompt, max_tokens=max_tokens, temperature=temperature))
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
    ) -> Iterator[str]:
        """Stream generated text chunks, keeping KV prefix hot in SoC DRAM when already resident."""
        msgs = self._normalize_messages(messages)
        if do_sample is None:
            do_sample = temperature > 0.05

        kv_hit = False
        kv_resident = False
        kv_load_ms = 0.0
        if prefix_messages:
            norm_prefix = self._normalize_messages(prefix_messages)
            key = _hash_prefix(self.model_name, norm_prefix)
            if self._active_kv_key == key:
                kv_hit = True
                kv_resident = True
            else:
                blob = self.kv_cache.get(key)
                if blob is not None:
                    self.clear_context()
                    tl = time.perf_counter()
                    self.load_context(blob, key=key)
                    kv_load_ms = (time.perf_counter() - tl) * 1000.0
                    kv_hit = True
                else:
                    self.clear_context()
                    warm_prompt = norm_prefix + [{"role": "user", "content": "Acknowledge."}]
                    for _ in self._raw_stream(warm_prompt, max_tokens=2, temperature=0.0, do_sample=False):
                        pass
                    self.kv_cache.put(key, self.save_context())
                    self._active_kv_key = key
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
            "kv_resident": kv_resident,
            "kv_load_ms": round(kv_load_ms, 1),
            "ttft_ms": round(ttft * 1000.0, 1),
            "output_tokens": n_tok,
            "decode_tok_s": round((n_tok - 1) / dec_s, 2) if n_tok > 1 and dec_s > 0 else 0.0,
            "total_ms": round((t_end - t_start) * 1000.0, 1),
        }

    def _raw_stream(
        self,
        prompt: list[dict[str, Any]] | str,
        max_tokens: int,
        temperature: float,
        do_sample: bool,
    ) -> Iterator[str]:
        if self.mock:
            last_text = prompt if isinstance(prompt, str) else str(prompt[-1].get("content", ""))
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
            prompt=prompt,
            max_generated_tokens=max_tokens,
            temperature=float(temperature) if do_sample else None,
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
            raw = self.generate(
                msgs,
                max_tokens=max_tokens,
                temperature=0.05 if attempts == 1 else 0.3,
                clear=False,
            )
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
    """Managed Hailo-10H VLM with RGB safety, greedy-mode fix, hot image KV follow-ups & video support."""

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
        self.device.note_loaded_hef(self.hef_path)
        sh = self._vlm.input_frame_shape()
        self.frame_shape = (int(sh[0]), int(sh[1]), int(sh[2]) if len(sh) > 2 else 3)
        self.load_s = time.perf_counter() - t0

    def _to_frame(self, image_rgb: Any) -> Any:
        import numpy as np
        from PIL import Image

        h, w = self.frame_shape[0], self.frame_shape[1]
        if isinstance(image_rgb, np.ndarray):
            pil = Image.fromarray(image_rgb).convert("RGB").resize((w, h))
        else:
            pil = image_rgb.convert("RGB").resize((w, h))
        return np.ascontiguousarray(np.array(pil, dtype=np.uint8))

    def analyze(
        self,
        image_rgb: Any,
        question: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
        clear: bool = True,
    ) -> dict[str, Any]:
        """Analyze an RGB image. Defaults to do_sample=True (fixes Qwen2-VL empty greedy output)."""
        if self.mock:
            return {
                "model": self.model_name,
                "answer": f"[mock:{self.model_name}] Image analyzed: {question[:60]}",
                "ttft_ms": 10.0,
                "total_ms": 20.0,
                "output_tokens": 6,
            }

        frame = self._to_frame(image_rgb)
        if clear:
            self._vlm.clear_context()
        prompt = [
            {"role": "system", "content": "Be concise and accurate."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
        ]
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        chunks: list[str] = []
        do_sample = temperature > 0.05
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
            for c in gen:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(c)
        t_end = time.perf_counter()
        ans = _clean_text("".join(chunks)).split(". [{'type'")[0].strip()
        return {
            "model": self.model_name,
            "answer": ans,
            "ttft_ms": round(((t_first or t_end) - t0) * 1000.0, 1),
            "total_ms": round((t_end - t0) * 1000.0, 1),
            "output_tokens": len(chunks),
        }

    def ask_followup(self, question: str, max_tokens: int = 128, temperature: float = 0.2) -> dict[str, Any]:
        """Ask a follow-up question against the HOT image KV-cache (2.33x faster TTFT, zero re-encode)."""
        if self.mock:
            return {"model": self.model_name, "answer": f"[mock:{self.model_name}] Followup: {question[:60]}", "ttft_ms": 5.0, "total_ms": 10.0, "output_tokens": 5}
        prompt = [{"role": "user", "content": [{"type": "text", "text": question}]}]
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        chunks: list[str] = []
        do_sample = temperature > 0.05
        with self._vlm.generate(
            prompt=prompt,
            frames=[],
            max_generated_tokens=max_tokens,
            temperature=float(temperature) if do_sample else None,
            do_sample=do_sample,
        ) as gen:
            for c in gen:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(c)
        t_end = time.perf_counter()
        return {
            "model": self.model_name,
            "answer": _clean_text("".join(chunks)),
            "ttft_ms": round(((t_first or t_end) - t0) * 1000.0, 1),
            "total_ms": round((t_end - t0) * 1000.0, 1),
            "output_tokens": len(chunks),
        }
