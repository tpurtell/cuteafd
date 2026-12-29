"""Binary/JSON IPC protocol (`M2CP` v1) matching `exp/magi2/crates/magi2-cli/src/companion_client.rs`."""

from __future__ import annotations

import json
import socket
import struct
from typing import Any, BinaryIO, Tuple

M2CP_MAGIC = b"M2CP"
M2CP_VERSION = 1
M2CP_HEADER_STRUCT = struct.Struct("<4sHHIQ")  # 20 bytes
M2CP_MAX_JSON_BYTES = 16 * 1024 * 1024

KIND_PING = 1
KIND_ENCODE = 2
KIND_DECODE = 3
KIND_SHUTDOWN = 4
KIND_REPLY_FLAG = 0x8000
KIND_ERROR = 0xFFFF


def encode_frame(kind: int, meta: dict[str, Any], payload: bytes = b"") -> bytes:
    """Encodes an M2CP v1 frame (20B LE header + UTF-8 JSON + raw binary payload)."""
    json_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    if len(json_bytes) > M2CP_MAX_JSON_BYTES:
        raise ValueError(f"M2CP JSON metadata length {len(json_bytes)} exceeds cap")
    header = M2CP_HEADER_STRUCT.pack(
        M2CP_MAGIC, M2CP_VERSION, kind, len(json_bytes), len(payload)
    )
    return header + json_bytes + payload


def _read_exact(stream: BinaryIO | socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    chunks: list[bytes] = []
    remaining = n
    is_sock = isinstance(stream, socket.socket)
    while remaining > 0:
        chunk = stream.recv(remaining) if is_sock else stream.read(remaining)
        if not chunk:
            raise EOFError(f"unexpected EOF reading M2CP stream ({remaining} B remaining)")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def decode_frame(stream: BinaryIO | socket.socket) -> Tuple[int, dict[str, Any], bytes]:
    """Reads and validates one complete M2CP v1 frame from a socket or binary file stream."""
    raw_hdr = _read_exact(stream, M2CP_HEADER_STRUCT.size)
    magic, version, kind, json_len, payload_len = M2CP_HEADER_STRUCT.unpack(raw_hdr)
    if magic != M2CP_MAGIC:
        raise ValueError(f"bad M2CP magic: {magic!r}")
    if version != M2CP_VERSION:
        raise ValueError(f"unsupported M2CP version: {version}")
    if json_len > M2CP_MAX_JSON_BYTES:
        raise ValueError(f"M2CP json_len {json_len} exceeds cap {M2CP_MAX_JSON_BYTES}")
    raw_json = _read_exact(stream, json_len)
    payload = _read_exact(stream, payload_len)
    meta = json.loads(raw_json.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("M2CP JSON metadata must be an object")
    return kind, meta, payload
