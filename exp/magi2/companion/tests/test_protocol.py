import io
import socket
import threading
from pathlib import Path

import numpy as np
import pytest

from magi2_companion.protocol import (
    KIND_DECODE,
    KIND_ENCODE,
    KIND_PING,
    KIND_REPLY_FLAG,
    KIND_SHUTDOWN,
    M2CP_MAGIC,
    decode_frame,
    encode_frame,
)
from magi2_companion.server import CompanionWorker, serve_forever


def test_m2cp_framing_roundtrip_and_fault_rejection():
    payload = np.arange(16, dtype="<f4").tobytes()
    raw = encode_frame(KIND_ENCODE, {"prompt": "test", "fps": 12.5}, payload)
    assert raw[:4] == M2CP_MAGIC
    kind, meta, out_payload = decode_frame(io.BytesIO(raw))
    assert kind == KIND_ENCODE
    assert meta == {"prompt": "test", "fps": 12.5}
    assert out_payload == payload

    # Bad magic rejected
    bad = b"NOPE" + raw[4:]
    with pytest.raises(ValueError, match="bad M2CP magic"):
        decode_frame(io.BytesIO(bad))

    # Truncated frame raises EOFError
    with pytest.raises(EOFError):
        decode_frame(io.BytesIO(raw[:-5]))


def test_companion_unix_socket_ping_encode_decode_shutdown(tmp_path: Path):
    sock_path = str(tmp_path / "magi2.sock")
    worker = CompanionWorker(mock_backend=True)
    worker.load()

    t = threading.Thread(
        target=serve_forever,
        kwargs={"worker": worker, "unix_socket": sock_path},
        daemon=True,
    )
    t.start()

    # Wait briefly for bind
    for _ in range(50):
        if Path(sock_path).exists():
            break
        import time

        time.sleep(0.01)

    def _call(kind: int, meta: dict, payload: bytes = b""):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(sock_path)
            s.sendall(encode_frame(kind, meta, payload))
            return decode_frame(s)

    rk, rmeta, _ = _call(KIND_PING, {})
    assert rk == (KIND_PING | KIND_REPLY_FLAG)
    assert rmeta["status"] == "ok"
    assert rmeta["mock"] is True

    rk, enc_meta, enc_blob = _call(
        KIND_ENCODE,
        {
            "prompt": "train over snowy viaduct",
            "mode": "t2v",
            "width": 896,
            "height": 512,
            "fps": 12.5,
            "seconds": 4.0,
        },
    )
    assert rk == (KIND_ENCODE | KIND_REPLY_FLAG)
    assert enc_meta["video_latent_shape"] == [48, 14, 32, 56]
    assert enc_meta["text_dim"] == 5120
    assert len(enc_blob) == enc_meta["section_byte_lengths"][0]

    v_lat = np.zeros((48, 2, 2, 2), dtype="<f4")
    a_lat = np.zeros((2, 64), dtype="<f4")
    out_mp4 = tmp_path / "out.mp4"
    rk, dec_meta, _ = _call(
        KIND_DECODE,
        {
            "output_mp4_path": str(out_mp4),
            "width": 64,
            "height": 64,
            "fps": 12.5,
            "video_latent_shape": [48, 2, 2, 2],
            "audio_latent_shape": [2, 64],
            "video_bytes": v_lat.nbytes,
            "audio_bytes": a_lat.nbytes,
        },
        v_lat.tobytes() + a_lat.tobytes(),
    )
    assert rk == (KIND_DECODE | KIND_REPLY_FLAG)
    assert dec_meta["decoded_frames"] == 5
    assert out_mp4.exists() and out_mp4.stat().st_size > 0

    rk, _, _ = _call(KIND_SHUTDOWN, {})
    assert rk == (KIND_SHUTDOWN | KIND_REPLY_FLAG)
    t.join(timeout=2.0)
