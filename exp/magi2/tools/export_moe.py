"""Build isolated MagiMoeV1 device programs and a host-architecture driver."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile


def record(path):
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutlass", type=Path, required=True, help="CUTLASS checkout")
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host-only", action="store_true", help="add a second host DSO")
    args = parser.parse_args()
    src = Path(__file__).resolve().parents[1] / "native" / "moe"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "MAGI2_PROGRAMS.json"
    data = json.loads(manifest.read_text()) if manifest.exists() else {}
    moe = data.setdefault("MagiMoeV1", {"abi": 1, "drivers": {}, "cubins": {}})
    if moe["abi"] != 1:
        parser.error("unexpected MagiMoeV1 ABI")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        if not args.host_only:
            for sm in (120, 121):
                cube = tmp / f"magi-moe-sm{sm}a.cubin"
                subprocess.run([
                    args.cuda / "bin/nvcc", "-std=c++17", "--cubin", "-O3",
                    "--expt-relaxed-constexpr", "--fmad=false", "--ftz=false",
                    "--prec-div=true", "-lineinfo", f"-arch=sm_{sm}a",
                    "-I", args.cutlass / "include", src / "moe.cu", "-o", cube,
                ], check=True)
                moe["cubins"][str(sm)] = record(cube)
        cpu = platform.machine()
        driver = tmp / f"libmagi-moe-{cpu}.so"
        subprocess.run([
            os.getenv("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC",
            "-I", args.cuda / "include", src / "driver.cc",
            "-L", args.cuda / "lib64/stubs", "-lcuda", "-o", driver,
        ], check=True)
        moe["drivers"][cpu] = record(driver)
        for file in tmp.iterdir():
            file.replace(out / file.name)
        pending = tmp / manifest.name
        pending.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
        pending.replace(manifest)


if __name__ == "__main__":
    main()
