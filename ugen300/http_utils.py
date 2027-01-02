"""HTTP request parsing and OpenAI chat validation helpers.

Kept separate from :mod:`ugen300.server` so the supervisor module remains focused on
process management and routing.  The public names are re-exported by ``server.py`` for
compatibility with existing callers.
"""
from __future__ import annotations

import math
import re
from typing import Any, Optional


def _estimate_audio_seconds(audio: bytes, filename: str) -> float:
    """Best-effort duration for the pipeline-vs-batch routing decision. Parses the WAV header
    when possible; otherwise assumes 16 kHz mono s16 PCM (10 s ~ 320 kB). Compressed inputs
    fall back to the byte heuristic, which only skews short clips toward the batch path."""
    if filename.lower().endswith(".wav") and len(audio) >= 44 \
            and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
        try:
            pos = 12
            rate, channels, bits = 16000, 1, 16
            while pos + 8 <= len(audio):
                cid = audio[pos:pos + 4]
                csz = int.from_bytes(audio[pos + 4:pos + 8], "little")
                if cid == b"fmt " and pos + 24 <= len(audio):
                    channels = int.from_bytes(audio[pos + 10:pos + 12], "little")
                    rate = int.from_bytes(audio[pos + 12:pos + 16], "little")
                    bits = int.from_bytes(audio[pos + 22:pos + 24], "little")
                elif cid == b"data":
                    data_len = min(csz, len(audio) - pos - 8)
                    return data_len / max(1, rate * channels * max(1, bits // 8))
                pos += 8 + csz + (csz & 1)
        except Exception:  # noqa: BLE001
            pass
    return len(audio) / 32000.0


def _parse_multipart(body: bytes, content_type: str) -> dict[str, tuple[Optional[str], bytes]]:
    """Minimal multipart/form-data parser: {field: (filename|None, bytes)}."""
    m = re.search(r'boundary="?([^";]+)"?', content_type)
    if not m:
        raise ValueError("multipart body without boundary")
    delim = b"--" + m.group(1).encode("utf-8")
    fields: dict[str, tuple[Optional[str], bytes]] = {}
    for part in body.split(delim):
        # Strip only the exact single multipart CRLF delimiter around each part.
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if not part or part == b"--" or part == b"--\r\n":
            continue
        header_blob, separator, payload = part.partition(b"\r\n\r\n")
        if not separator:
            continue
        disp = ""
        for line in header_blob.decode("utf-8", errors="replace").split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disp = line
                break
        name_m = re.search(r'name="([^"]*)"', disp)
        file_m = re.search(r'filename="([^"]*)"', disp)
        if name_m:
            fields[name_m.group(1)] = (file_m.group(1) if file_m else None, payload)
    return fields


_UINT32_MAX = 4294967295
_MAX_TOKENS_LIMIT = 65536
_ROLES = {"system", "user", "assistant", "tool", "function", "developer"}


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _finite(val: Any) -> bool:
    # math.isfinite() raises OverflowError on JSON ints with > 308 digits; an int is always finite.
    return isinstance(val, int) or (isinstance(val, float) and math.isfinite(val))


def validate_chat_body(body: Any) -> Optional[tuple[str, str]]:
    """Validate OpenAI /v1/chat/completions parameters.

    ``null`` means "not provided" for every optional field, integer fields must be real ints
    inside the C++ uint32 range, and unsupported fields are rejected instead of ignored.
    Returns ``(message, param)`` or ``None``.
    """
    if not isinstance(body, dict):
        return ("Request body must be a JSON object", "body")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or len(msgs) == 0:
        return ("'messages' must be a non-empty list of objects", "messages")
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            return ("Each entry in 'messages' must be an object", "messages")
        role = m.get("role")
        if not isinstance(role, str) or role not in _ROLES:
            return (f"messages[{i}].role must be one of {sorted(_ROLES)}", "messages")
        content = m.get("content")
        if content is not None and not isinstance(content, (str, list)):
            return (f"messages[{i}].content must be a string, an array of parts or null", "messages")
    tools = body.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or not tools:
            return ("'tools' must be a non-empty list of objects", "tools")
        for i, t in enumerate(tools):
            fn = t.get("function") if isinstance(t, dict) else None
            if (not isinstance(t, dict) or t.get("type", "function") != "function"
                    or not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]):
                return (f"tools[{i}] must be {{'type': 'function', 'function': {{'name': ...}}}}", "tools")
            params = fn.get("parameters")
            if params is not None and not isinstance(params, dict):
                return (f"tools[{i}].function.parameters must be an object (JSON schema)", "tools")
    tc = body.get("tool_choice")
    if tc is not None and tc not in ("auto", "none"):
        return ("'tool_choice' supports only 'auto' or 'none' on this server", "tool_choice")
    if "stream" in body and body["stream"] is not None and not isinstance(body["stream"], bool):
        return ("'stream' must be a boolean", "stream")
    so = body.get("stream_options")
    if so is not None and not isinstance(so, dict):
        return ("'stream_options' must be an object", "stream_options")
    for key in ("max_tokens", "max_completion_tokens"):
        val = body.get(key)
        if val is not None and (not _is_int(val) or not (1 <= val <= _MAX_TOKENS_LIMIT)):
            return (f"'{key}' must be an integer in [1, {_MAX_TOKENS_LIMIT}]", key)
    val = body.get("temperature")
    if val is not None and (not _is_num(val) or not _finite(val) or not (0.0 <= float(val) <= 2.0)):
        return ("'temperature' must be a number between 0.0 and 2.0", "temperature")
    val = body.get("top_p")
    if val is not None and (not _is_num(val) or not _finite(val) or not (0.0 < float(val) <= 1.0)):
        return ("'top_p' must be a number in (0.0, 1.0]", "top_p")
    val = body.get("top_k")
    if val is not None and (not _is_int(val) or not (1 <= val <= 200000)):
        return ("'top_k' must be an integer in [1, 200000]", "top_k")
    for pen in ("frequency_penalty", "presence_penalty"):
        val = body.get(pen)
        if val is not None and (not _is_num(val) or not _finite(val) or not (-2.0 <= float(val) <= 2.0)):
            return (f"'{pen}' must be a number between -2.0 and 2.0", pen)
    val = body.get("seed")
    if val is not None and (not _is_int(val) or not (0 <= val <= _UINT32_MAX)):
        return (f"'seed' must be an integer in [0, {_UINT32_MAX}]", "seed")
    val = body.get("n")
    if val is not None and (not _is_int(val) or val != 1):
        return ("'n' must be 1 (multiple choices are not supported)", "n")
    val = body.get("logprobs")
    if val:
        return ("'logprobs' is not supported", "logprobs")
    rf = body.get("response_format")
    if rf is not None:
        if not isinstance(rf, dict) or rf.get("type", "text") not in ("text", "json_object", "json_schema"):
            return ("'response_format.type' must be 'text', 'json_object' or 'json_schema'", "response_format")
        if rf.get("type") == "json_schema":
            js = rf.get("json_schema")
            if not isinstance(js, dict) or not isinstance(js.get("schema", {}), dict):
                return ("'response_format.json_schema' must be an object with a 'schema'", "response_format")
    pm = body.get("prefix_messages")
    if pm is not None and (not isinstance(pm, list) or not all(isinstance(m, dict) for m in pm)):
        return ("'prefix_messages' must be a list of message objects", "prefix_messages")
    for owner, obj in (("required_keys", body),
                       ("response_format.required_keys",
                        body.get("response_format") if isinstance(body.get("response_format"), dict) else {})):
        rk = obj.get("required_keys")
        if rk is not None and (not isinstance(rk, list) or not all(isinstance(k, str) for k in rk)):
            return (f"'{owner}' must be a list of strings", "required_keys")
    et = body.get("enable_thinking")
    if et is not None and not isinstance(et, bool) and et not in ("yes", "no", "true", "false", "auto"):
        return ("'enable_thinking' must be a boolean", "enable_thinking")
    stop = body.get("stop")
    if stop is not None:
        if isinstance(stop, str):
            pass
        elif isinstance(stop, list) and 0 < len(stop) <= 4 and all(isinstance(s, str) for s in stop):
            pass
        else:
            return ("'stop' must be a string or a list of at most 4 strings", "stop")
    return None
