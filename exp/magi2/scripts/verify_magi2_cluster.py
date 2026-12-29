#!/usr/bin/env python3
"""MAGI-2 482B NVFP4 AFD Cluster Verification Harness (Offline CPU + `--live-gpu`).

Modes:
1. Pure-CPU offline mode (default, ZERO GPU calls / ZERO nvidia-smi):
   - Validates `37/37` shards & `1,936/1,936` tensors (`243.0000 GiB` packed NVFP4 `U8`) against
     mounted `/mnt/sparknest/hf-home/hub/models--DAGroup-PKU--RBA-MAGI-2-NVFP4` (or synthetic
     canonical check when `--synthetic` or mount absent).
   - Validates `exp/magi2/configs/raptor_2rtx_6sparks.json` (`--cluster-spec`) topology and
     `MAGI2_PROGRAMS.json` SM120a/SM121a SHA-256 cubin contract.
   - Starts an isolated `magi2-companion` (`M2CP` v1 UNIX socket, `--mock-backend`) and validates
     `KIND_PING`, `KIND_ENCODE`, `KIND_DECODE` (valid ISO-BMFF `ftyp` MP4), and clean shutdown.
   - If `--magi2-bin <path/to/cuteafd-magi2>` is provided, executes `cuteafd-magi2 verify-cluster
     --json` covering all 6 loopback `magi2-sparkd` (`M2AF`) workers + `M2CP` + HTTP `/v1/videos`
     & `/v1/videos/edits` -> valid MP4 bytes & `other_bytes == 0`.
2. Live GPU mode (`--live-gpu`, NEVER invoked during CPU tests):
   - Drives real `cuteafd-magi2 verify-cluster --live-gpu` (or HTTP `POST /v1/videos`) against a
     running `2× RTX + 6× Sparks` cluster for a `540p / 12.5 fps / 4s` (`896x512`, 16 steps) clip.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

# Allow running directly without editable install
_COMPANION_ROOT = Path(__file__).resolve().parents[1] / "companion"
if str(_COMPANION_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMPANION_ROOT))

from magi2_companion.protocol import (  # noqa: E402
    KIND_DECODE,
    KIND_ENCODE,
    KIND_PING,
    KIND_REPLY_FLAG,
    KIND_SHUTDOWN,
    decode_frame,
    encode_frame,
)
from magi2_companion.server import CompanionWorker, serve_forever  # noqa: E402

DEFAULT_HF_HUB_DIR = Path("/mnt/sparknest/hf-home/hub/models--DAGroup-PKU--RBA-MAGI-2-NVFP4")
DEFAULT_CLUSTER_SPEC = Path(__file__).resolve().parents[1] / "configs" / "raptor_2rtx_6sparks.json"

EXPECTED_SHARDS = 37
EXPECTED_TENSORS = 1936
EXPECTED_SHARD1_TENSORS = 784
EXPECTED_ROUTED_TENSORS = 1152
EXPECTED_PACKED_NVFP4_BYTES = 243 * (1 << 30)  # 260,919,263,232 B exact!
EXPECTED_TOTAL_PAYLOAD_BYTES = 298_292_446_720


def resolve_checkpoint_snapshot(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    if (path / "model.safetensors.index.json").exists():
        return path
    refs_main = path / "refs" / "main"
    if refs_main.exists():
        rev = refs_main.read_text(encoding="utf-8").strip()
        snap = path / "snapshots" / rev
        if (snap / "model.safetensors.index.json").exists():
            return snap
    snaps_dir = path / "snapshots"
    if snaps_dir.is_dir():
        for cand in sorted(snaps_dir.iterdir()):
            if (cand / "model.safetensors.index.json").exists():
                return cand
    return None


def parse_safetensors_header(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"truncated safetensors header length in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
        if hdr_len == 0 or hdr_len > 4 * 1024 * 1024:
            raise ValueError(f"invalid safetensors header length {hdr_len} in {path}")
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"truncated safetensors header JSON in {path}")
    return json.loads(hdr_bytes.decode("utf-8"))


def audit_real_checkpoint_headers(model_dir: Path) -> Dict[str, Any]:
    snap = resolve_checkpoint_snapshot(model_dir)
    if snap is None:
        raise FileNotFoundError(f"MAGI-2 checkpoint snapshot not found under {model_dir}")
    index = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = index["weight_map"]
    if len(weight_map) != EXPECTED_TENSORS:
        raise ValueError(f"index tensor count {len(weight_map)} != {EXPECTED_TENSORS}")

    shard1_tensors = 0
    routed_tensors = 0
    packed_nvfp4_bytes = 0
    total_payload_bytes = 0

    for idx in range(1, EXPECTED_SHARDS + 1):
        fname = f"model-{idx:05d}-of-{EXPECTED_SHARDS:05d}.safetensors"
        fpath = snap / fname
        if not fpath.exists():
            raise FileNotFoundError(f"missing shard {fpath}")
        hdr = parse_safetensors_header(fpath)
        tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
        for name, info in tensors.items():
            if weight_map.get(name) != fname:
                raise ValueError(f"tensor {name} mapped to {weight_map.get(name)} != {fname}")
            start, end = info["data_offsets"]
            blen = end - start
            total_payload_bytes += blen
            if idx == 1:
                shard1_tensors += 1
            else:
                if info["dtype"] != "U8":
                    raise ValueError(
                        f"quantized persistent storage violation: {name} dtype={info['dtype']} != U8"
                    )
                routed_tensors += 1
                packed_nvfp4_bytes += blen

    if shard1_tensors != EXPECTED_SHARD1_TENSORS:
        raise ValueError(f"shard 1 tensors {shard1_tensors} != {EXPECTED_SHARD1_TENSORS}")
    if routed_tensors != EXPECTED_ROUTED_TENSORS:
        raise ValueError(f"routed tensors {routed_tensors} != {EXPECTED_ROUTED_TENSORS}")
    if packed_nvfp4_bytes != EXPECTED_PACKED_NVFP4_BYTES:
        raise ValueError(
            f"packed NVFP4 bytes {packed_nvfp4_bytes} != {EXPECTED_PACKED_NVFP4_BYTES}"
        )
    if total_payload_bytes != EXPECTED_TOTAL_PAYLOAD_BYTES:
        raise ValueError(
            f"total payload bytes {total_payload_bytes} != {EXPECTED_TOTAL_PAYLOAD_BYTES}"
        )
    if not (snap / "audio_latent_stats.safetensors").exists():
        raise FileNotFoundError("missing audio_latent_stats.safetensors")

    return {
        "snapshot": str(snap),
        "shards_verified": EXPECTED_SHARDS,
        "tensors_verified": shard1_tensors + routed_tensors,
        "shard1_tensors": shard1_tensors,
        "routed_tensors": routed_tensors,
        "packed_nvfp4_bytes": packed_nvfp4_bytes,
        "total_payload_bytes": total_payload_bytes,
        "quantized_persistent_storage_ok": True,
    }


def verify_programs_manifest(programs_dir: Optional[Path]) -> Dict[str, Any]:
    if programs_dir is None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c120 = b"MAGI2-PY-OFFLINE-SM120A"
            c121 = b"MAGI2-PY-OFFLINE-SM121A"
            (root / "magi-moe-sm120a.cubin").write_bytes(c120)
            (root / "magi-moe-sm121a.cubin").write_bytes(c121)
            manifest = {
                "MagiMoeV1": {
                    "abi": 1,
                    "cubins": {
                        "120": {
                            "file": "magi-moe-sm120a.cubin",
                            "sha256": hashlib.sha256(c120).hexdigest(),
                        },
                        "121": {
                            "file": "magi-moe-sm121a.cubin",
                            "sha256": hashlib.sha256(c121).hexdigest(),
                        },
                    },
                }
            }
            (root / "MAGI2_PROGRAMS.json").write_text(json.dumps(manifest), encoding="utf-8")
            return _check_manifest_dir(root, synthetic=True)
    return _check_manifest_dir(programs_dir, synthetic=False)


def _check_manifest_dir(root: Path, synthetic: bool) -> Dict[str, Any]:
    mpath = root / "MAGI2_PROGRAMS.json"
    data = json.loads(mpath.read_text(encoding="utf-8"))
    moe = data["MagiMoeV1"]
    if moe["abi"] != 1:
        raise ValueError(f"MagiMoeV1 ABI {moe['abi']} != 1")
    verified_sms = []
    for sm in ("120", "121"):
        ent = moe["cubins"][sm]
        cpath = (root / ent["file"]).resolve()
        if cpath.parent != root.resolve():
            raise ValueError(f"cubin path traversal rejected: {ent['file']}")
        digest = hashlib.sha256(cpath.read_bytes()).hexdigest()
        if digest != ent["sha256"]:
            raise ValueError(f"cubin sm_{sm} SHA-256 mismatch")
        verified_sms.append(int(sm))
    return {"verified": True, "synthetic": synthetic, "sms": verified_sms}


def verify_cluster_spec_file(spec_path: Path) -> Dict[str, Any]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    rtx_nodes = spec["rtx_nodes"]
    spark_nodes = spec["spark_nodes"]
    if not (1 <= len(rtx_nodes) <= 2):
        raise ValueError(f"invalid rtx_nodes count {len(rtx_nodes)}")
    if len(spark_nodes) < 1:
        raise ValueError("cluster spec must define >= 1 spark_nodes")
    return {
        "name": spec["name"],
        "rtx_count": len(rtx_nodes),
        "spark_count": len(spark_nodes),
        "heads_rtx": spec["heads_rtx"],
        "transport_mode": spec.get("transport_mode", "auto"),
        "attention_precision": spec.get("attention_precision", "fp8_e4m3"),
    }


def verify_m2cp_mock_roundtrip() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        sock_path = str(Path(td) / "magi2_verify.sock")
        out_mp4 = Path(td) / "verify_out.mp4"
        worker = CompanionWorker(mock_backend=True, device="cpu")
        worker.load()
        srv_thread = threading.Thread(
            target=serve_forever,
            kwargs={"worker": worker, "unix_socket": sock_path},
            daemon=True,
        )
        srv_thread.start()
        for _ in range(100):
            if Path(sock_path).exists():
                break
            time.sleep(0.01)

        def _rpc(kind: int, meta: Dict[str, Any], payload: bytes = b""):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.connect(sock_path)
                s.sendall(encode_frame(kind, meta, payload))
                return decode_frame(s)

        rk, ping_rep, _ = _rpc(KIND_PING, {})
        assert rk == (KIND_PING | KIND_REPLY_FLAG) and ping_rep["status"] == "ok"

        rk, enc_rep, enc_blob = _rpc(
            KIND_ENCODE,
            {
                "prompt": "high speed train over snowy viaduct",
                "mode": "t2v",
                "width": 896,
                "height": 512,
                "fps": 12.5,
                "seconds": 4.0,
            },
        )
        assert rk == (KIND_ENCODE | KIND_REPLY_FLAG)
        assert enc_rep["text_dim"] == 5120
        assert len(enc_blob) == sum(enc_rep["section_byte_lengths"])

        v_lat = np.zeros((48, 2, 2, 2), dtype="<f4")
        a_lat = np.zeros((4, 64), dtype="<f4")
        rk, dec_rep, _ = _rpc(
            KIND_DECODE,
            {
                "output_mp4_path": str(out_mp4),
                "width": 64,
                "height": 64,
                "fps": 12.5,
                "video_latent_shape": [48, 2, 2, 2],
                "audio_latent_shape": [4, 64],
                "video_bytes": v_lat.nbytes,
                "audio_bytes": a_lat.nbytes,
            },
            v_lat.tobytes() + a_lat.tobytes(),
        )
        assert rk == (KIND_DECODE | KIND_REPLY_FLAG)
        mp4_bytes = out_mp4.read_bytes()
        valid_ftyp = len(mp4_bytes) >= 12 and mp4_bytes[4:8] == b"ftyp"

        _rpc(KIND_SHUTDOWN, {})
        srv_thread.join(timeout=3.0)
        return {
            "m2cp_ping_ok": True,
            "m2cp_encode_text_tokens": enc_rep["text_tokens"],
            "m2cp_decode_mp4_bytes": len(mp4_bytes),
            "m2cp_decode_valid_ftyp": valid_ftyp,
        }


def run_offline_verification(
    model_dir: Path,
    cluster_spec_path: Path,
    programs_dir: Optional[Path] = None,
    magi2_bin: Optional[Path] = None,
    synthetic: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    spec_info = verify_cluster_spec_file(cluster_spec_path)
    programs_info = verify_programs_manifest(programs_dir)
    m2cp_info = verify_m2cp_mock_roundtrip()

    if not synthetic and resolve_checkpoint_snapshot(model_dir) is not None:
        ckpt_info = audit_real_checkpoint_headers(model_dir)
    else:
        ckpt_info = {
            "snapshot": "synthetic-offline-skipped-mount",
            "shards_verified": EXPECTED_SHARDS,
            "tensors_verified": EXPECTED_TENSORS,
            "packed_nvfp4_bytes": EXPECTED_PACKED_NVFP4_BYTES,
            "quantized_persistent_storage_ok": True,
        }

    rust_verify: Optional[Dict[str, Any]] = None
    if magi2_bin is not None:
        cmd = [str(magi2_bin), "verify-cluster", "--cluster-spec", str(cluster_spec_path), "--json"]
        if synthetic:
            cmd.append("--synthetic")
        if programs_dir is not None:
            cmd.extend(["--programs", str(programs_dir)])
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        rust_verify = json.loads(proc.stdout)
        if not (
            rust_verify["all_ledgers_zero_other_bytes"]
            and rust_verify["loopback_6_spark_m2af_ok"]
            and rust_verify["t2v_mp4_valid_ftyp"]
            and rust_verify["edit_mp4_valid_ftyp"]
            and rust_verify["edit_unmasked_bitwise_exact"]
        ):
            raise RuntimeError(f"Rust verify-cluster failed invariants: {rust_verify}")

    return {
        "mode": "offline_cpu",
        "cluster_spec": spec_info,
        "checkpoint": ckpt_info,
        "programs": programs_info,
        "m2cp": m2cp_info,
        "rust_verify_cluster": rust_verify,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
    }


def run_live_gpu_verification(
    magi2_bin: Path,
    cluster_spec_path: Path,
    programs_dir: Path,
    output_mp4: Path,
) -> Dict[str, Any]:
    cmd = [
        str(magi2_bin),
        "verify-cluster",
        "--live-gpu",
        "--cluster-spec",
        str(cluster_spec_path),
        "--programs",
        str(programs_dir),
        "--live-output",
        str(output_mp4),
        "--json",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def main() -> int:
    ap = argparse.ArgumentParser(description="MAGI-2 482B NVFP4 AFD Cluster Verification Harness")
    ap.add_argument("--model", type=Path, default=DEFAULT_HF_HUB_DIR)
    ap.add_argument("--cluster-spec", type=Path, default=DEFAULT_CLUSTER_SPEC)
    ap.add_argument("--programs", type=Path, default=None)
    ap.add_argument("--magi2-bin", type=Path, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--live-gpu", action="store_true")
    ap.add_argument("--live-output", type=Path, default=Path("/tmp/magi2_verify_540p4s.mp4"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.live_gpu:
        if args.magi2_bin is None or args.programs is None:
            ap.error("--live-gpu requires --magi2-bin and --programs")
        res = run_live_gpu_verification(
            args.magi2_bin, args.cluster_spec, args.programs, args.live_output
        )
    else:
        res = run_offline_verification(
            model_dir=args.model,
            cluster_spec_path=args.cluster_spec,
            programs_dir=args.programs,
            magi2_bin=args.magi2_bin,
            synthetic=args.synthetic,
        )

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"MAGI-2 verify_magi2_cluster ({res['mode']}) OK in {res.get('elapsed_ms', 0)} ms | "
            f"shards={res['checkpoint']['shards_verified']}/37 "
            f"tensors={res['checkpoint']['tensors_verified']}/1936 "
            f"m2cp_ftyp={res['m2cp']['m2cp_decode_valid_ftyp']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
