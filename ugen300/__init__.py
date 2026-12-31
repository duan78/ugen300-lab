"""ugen300 - Fast, robust SDK & OpenAI-compatible server for ASUS UGen300 (Hailo-10H NPU)."""

from .device import UGenDevice, Telemetry, get_device, exit_now, is_mock
from .vision import VisionEngine, letterbox, dequantize
from .llm import (
    LLMEngine,
    VLMEngine,
    KVCacheStore,
    StopTokenFilter,
    ThinkSplitter,
    parse_json_strict,
    parse_qwen_tool_call,
)
from .embeddings import NpuEmbedder

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "UGenDevice",
    "Telemetry",
    "get_device",
    "exit_now",
    "is_mock",
    "VisionEngine",
    "letterbox",
    "dequantize",
    "LLMEngine",
    "VLMEngine",
    "KVCacheStore",
    "StopTokenFilter",
    "ThinkSplitter",
    "parse_json_strict",
    "parse_qwen_tool_call",
    "NpuEmbedder",
]
