"""ugen300.hef - Zero-OOM pure-Python HEF v0-v3 binary inspector.

Parses the big-endian Hailo HEF header and minimal ProtoHEFHef wire fields (specifically
field 7 `external_resources`) by seeking only metadata bytes — safe on 6+ GB GenAI HEFs
without loading weights into RAM or touching the USB dongle.
"""
from __future__ import annotations

import json
import struct

from .device import HEF_DRAM_MULTIPLIER, HEF_DRAM_OVERHEAD_OPT_MB
from pathlib import Path
from typing import Any

HEF_MAGIC = b"\x01HEF"
_DISTINCT_SIZE_BY_VERSION = {0: 20, 1: 16, 2: 32, 3: 44}


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated protobuf varint")


def _parse_ext_resource(raw: bytes) -> dict[str, Any]:
    """Parse minimal fields of ProtoHEFExternalResource: name, offset, size."""
    pos = 0
    res: dict[str, Any] = {}
    while pos < len(raw):
        tag, pos = _read_varint(raw, pos)
        field_no = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(raw, pos)
            if field_no == 2:
                res["offset"] = val
            elif field_no == 3:
                res["size"] = val
            elif field_no == 4:
                res["signature"] = val
        elif wire_type == 2:
            length, pos = _read_varint(raw, pos)
            chunk = raw[pos : pos + length]
            pos += length
            if field_no == 1:
                try:
                    res["name"] = chunk.decode("utf-8")
                except Exception:  # noqa: BLE001
                    res["name"] = chunk.decode("latin-1", errors="replace")
        elif wire_type == 1:
            pos += 8
        elif wire_type == 5:
            pos += 4
        else:
            break
    return res


def inspect_hef(hef_path: str | Path) -> dict[str, Any]:
    """Inspect a Hailo HEF file without loading CCWs or opening the hardware device."""
    p = Path(hef_path)
    file_size = p.stat().st_size
    with p.open("rb") as f:
        common = f.read(16)
        if len(common) < 16 or common[:4] != HEF_MAGIC:
            raise ValueError(f"Not a valid Hailo HEF file: {p}")
        version = struct.unpack(">I", common[4:8])[0]
        proto_size = struct.unpack(">I", common[8:12])[0]
        crc = struct.unpack(">I", common[12:16])[0]
        distinct_len = _DISTINCT_SIZE_BY_VERSION.get(version)
        distinct = f.read(distinct_len) if distinct_len else b""
        ccws_size = 0
        padding_size = 0
        if version == 3 and len(distinct) >= 24:
            # v3 header carries additional_info/padding metadata before protobuf payload
            padding_size = struct.unpack(">I", distinct[16:20])[0]
        # Protobuf metadata follows header (seek directly without reading CCWs)
        proto_bytes = f.read(min(proto_size, 16 * 1024 * 1024))
        ext_resources: list[dict[str, Any]] = []
        pos = 0
        while pos < len(proto_bytes):
            try:
                tag, pos = _read_varint(proto_bytes, pos)
            except ValueError:
                break
            field_no = tag >> 3
            wire_type = tag & 0x07
            if wire_type == 0:
                try:
                    _, pos = _read_varint(proto_bytes, pos)
                except ValueError:
                    break
            elif wire_type == 2:
                try:
                    length, pos = _read_varint(proto_bytes, pos)
                except ValueError:
                    break
                if pos + length > len(proto_bytes):
                    break
                chunk = proto_bytes[pos : pos + length]
                pos += length
                if field_no == 7:
                    ext_resources.append(_parse_ext_resource(chunk))
            elif wire_type == 1:
                pos += 8
            elif wire_type == 5:
                pos += 4
            else:
                break

    info: dict[str, Any] = {
        "file": p.name,
        "size_mb": round(file_size / 1e6, 2),
        "version": version,
        "proto_size_bytes": proto_size,
        "crc_hex": f"0x{crc:08x}",
        "padding_size_bytes": padding_size,
        "external_resources_count": len(ext_resources),
        "external_resources": [r for r in ext_resources if r.get("name")],
        "estimated_dram_mb": round((file_size / (1024 * 1024)) * HEF_DRAM_MULTIPLIER + HEF_DRAM_OVERHEAD_OPT_MB, 1),
    }

    # Optional enrichment via HailoRT's path-only HEF parser (never opens USB device)
    try:
        from hailo_platform import HEF
        h = HEF(str(p))
        ngs = h.get_network_groups_infos()
        info["network_groups"] = [ng.name for ng in ngs]
        info["is_multi_context"] = any(bool(getattr(ng, "is_multi_context", False)) for ng in ngs)
        info["inputs"] = [{"name": v.name, "shape": list(v.shape)} for v in h.get_input_vstream_infos()]
        info["outputs"] = [{"name": v.name, "shape": list(v.shape)} for v in h.get_output_vstream_infos()]
        try:
            info["bottleneck_fps"] = round(float(h.bottleneck_fps()), 2)
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass
    return info


if __name__ == "__main__":
    import sys
    print(json.dumps(inspect_hef(sys.argv[1]), indent=2, ensure_ascii=False))
