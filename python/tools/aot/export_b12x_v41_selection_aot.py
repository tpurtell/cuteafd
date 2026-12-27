"""Export the four private V4.1 SM120 prefill selection variants."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()
out = args.output_dir
out.mkdir(parents=True, exist_ok=True)
# Serialize publishers for this directory. The manifest is the commit marker.
# A failed retry must never advertise a previous revision as the new export.
manifest = "v41_selection.json"
directory_fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
try:
    fcntl.flock(directory_fd, fcntl.LOCK_EX)
    (out / manifest).unlink(missing_ok=True)
    import _pinned_sparkinfer as source

    # export_to_c needs MLIR, which a cached runtime executable does not retain.
    os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
    from b12x._lib.aot_target import describe_target

    describe_target("sm120")
    import cutlass.cute as cute
    import torch
    from cutlass import BFloat16, Int32, Int64, Uint8, Uint32
    from b12x._lib.compiler import compile as compile_kernel, KernelCompileSpec
    from b12x._lib.utils import make_ptr, current_cuda_stream

    try:
        from b12x.attention.dsa_indexer import _v41_top512 as fused
    except ImportError as error:
        parser.error(f"fused selection requires a supporting verified SparkInfer revision: {error}")

    # L20 writes both lists into score scratch. The launcher publishes separate
    # retained planes, so followers only need the compact block-list kernel.
    variants = {
        "tile": fused.V41OverlayTop512Pilot,
        "carry": fused.V41OverlayCarryPilot,
        "source": fused.V41OverlayL20Pilot,
        "follower": fused.V41OverlayFollowerPilot,
    }


    def check_header(path, symbol):
        text = path.read_text()
        names = "q qs weights keys ks pages lengths metadata positions output proposals ps".split()
        types = ["void *"] * len(names) + ["int32_t "] * 4 + ["int64_t "] * 2 + ["cudaStream_t "]
        names += "rows width slots stride capacity proposal_capacity stream".split()
        signature = [f"{symbol}_Kernel_Module_t *module"] + [t + n for t, n in zip(types, names, strict=True)]
        wrapper = re.search(rf"static inline int32_t cute_dsl_{symbol}_wrapper\(([^)]*)\)", text)
        call = re.search(r"void \*args\[20\] = \{([^}]*)\}", text)
        for match, expected in [(wrapper, signature), (call, ["&" + n for n in names + ["ret"]])]:
            if not match or re.sub(r"\s+", "", match[1]) != "".join(",".join(expected).split()):
                raise ValueError(f"unexpected fused selection ABI in {path}")


    with TemporaryDirectory(dir=out, prefix=".v41-selection-") as temporary:
        stage = Path(temporary)
        artifacts = {}
        for mode, cls in variants.items():
            stem = f"v41_select_{mode}"
            symbol = f"cuteafd_{stem}"
            positions = Int32 if mode == "follower" else Int64
            fields = [Uint8, Uint8, BFloat16, Uint8, Uint8, Uint32, Int64, Int64, positions, Int32, Uint8, Uint8]
            kernel = compile_kernel(
                cls(), *[make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=1) for t in fields],
                Int32(1), Int32(1), Int32(1), Int32(1), Int64(256), Int64(1), current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key("attention.indexer.v41_selection", 1, (mode,)),
            )
            kernel.export_to_c(str(stage), stem, symbol)
            check_header(stage / f"{stem}.h", symbol)
            for ext in ("h", "o"):
                path = stage / f"{stem}.{ext}"
                artifacts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if torch.cuda.is_initialized():
            raise RuntimeError("offline selection export initialized CUDA")
        (stage / manifest).write_text(json.dumps({
            "sparkinfer": source.REVISION, "packed_alignment": 4, "artifacts": artifacts,
        }, indent=2) + "\n")
        # Only replace our own files. Never expose an incomplete manifest, even
        # if a filesystem error interrupts publication between object renames.
        for name in [*artifacts, manifest]:
            (stage / name).replace(out / name)
finally:
    os.close(directory_fd)
