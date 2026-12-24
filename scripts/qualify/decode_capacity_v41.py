"""V4.1 Spark NVFP4 adapter for decode_capacity_real.py. Run from a source checkout."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import sys

import torch

# Share the native launch selftest's exact bridge layout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "native/tests"))
from v41_nvfp4_launch_selftest import Info, Launch
sys.path.pop(0)


def swizzle(grid):
    """cuteafd_nvfp4_scale_offset, native/shared/cuda/expert_pack_layout.h."""
    experts, rows, cols = grid.shape
    return grid.reshape(experts, rows // 128, 4, 32, cols // 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous()


def pack(weights, g):
    """Pack the oracle's zero-padded planes as experts/layer/nvfp4.rs does."""
    gate, sg, up, su, down, sd = weights
    e, n, h = g.experts, g.slice, g.hidden
    tail = 8 * e
    if not torch.equal(sg[-tail:], su[-tail:]):
        raise ValueError("NVFP4 gate and up must share weight_scale_2 and input_scale")

    def vectors(s):
        weight, activation = s[-tail:].view(torch.float32).reshape(2, e).cpu()
        scale, alpha = activation.reciprocal(), weight * activation
        for v in (weight, activation, scale, alpha):
            if not (v.isfinite() & (v > 0)).all():
                raise ValueError("invalid NVFP4 scale")
        return scale.to(s.device), alpha.to(s.device)

    a1, alpha = vectors(sg)
    a2, down_alpha = vectors(sd)
    s13 = torch.cat([s[:-tail].view(e, n, h // 16) for s in (su, sg)], 1)
    return {22: torch.cat([up, gate], 1), 23: swizzle(s13), 24: down,
            25: swizzle(sd[:-tail].view(e, h, n // 16)),
            37: a1, 38: alpha, 39: down_alpha, 40: a2}


def geometry(package, role, Geometry):
    geo = package["geometry"]
    # Only decode_capacities drive the reference width. The variants list also
    # contains prefill programs (m1024 and m4096 on the Spark exports).
    caps = tuple(package["decode_capacities"])
    compiled = [v["capacity_rows"] for v in package["variants"]]
    if (package["role"] != role or package["quant_mode"] != "nvfp4" or package["share_input"]
            or geo["hidden"] != 5120 or geo["topk"] != 6
            or not 0 < geo["intermediate"] <= geo["kernel_intermediate"]
            or geo["kernel_intermediate"] % 64 or geo["intermediate"] % 16
            or len(caps) < 2 or caps[0] != 1 or tuple(sorted(set(caps))) != caps
            or caps[-1] > 4096 or any(compiled.count(c) != 1 for c in caps)):
        raise ValueError(f"invalid V4.1 NVFP4 export for {role}")
    return Geometry("nvfp4", geo["hidden"], geo["kernel_intermediate"], geo["experts"],
                    geo["topk"], False, caps, 10.0, role)


def verify_library(library, expected):
    """Enforce the same native-library binding as the installed Spark launcher."""
    digest = hashlib.sha256()
    with library.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{library} does not match manifest native_library_sha256")


class NativePackage:
    def __init__(self, args, Geometry):
        root, role = Path(args.package).resolve(), args.v41_role
        manifest = root / "V41_EXPERT_TP_AOT.json"
        if not manifest.is_file():
            manifest = root.parent / "share" / manifest.name
        document = json.loads(manifest.read_text())
        package = document["nvfp4_packages"]["v41:" + role]
        self.g = g = geometry(package, role, Geometry)
        role_id, world = {"spark": (1, 4), "spark_tp3": (6, 3), "spark_tp6": (7, 6)}[role]
        width = package["geometry"]["intermediate"]
        if args.width not in (0, width) or args.first % width or args.first >= width * world:
            raise ValueError(f"{role} requires an aligned rank slice of {width} rows")
        args.width = width
        library = root / "libcuteafd_native.so"
        verify_library(library, document.get("native_library_sha256"))
        self.lib = C.CDLL(str(library))
        set_hidden = self.lib.cuteafd_set_expert_hidden
        set_hidden.argtypes, set_hidden.restype = [C.c_uint32], C.c_int32
        if set_hidden(g.hidden) != 0:
            raise RuntimeError(f"failed to set native expert hidden width {g.hidden}")
        prefix = "cuteafd_v41_nvfp4_" + ("" if role == "spark" else role + "_") + "expert_"
        ptr, i32 = C.c_void_p, C.c_int32

        def function(name, *types):
            fn = getattr(self.lib, prefix + name)
            fn.argtypes, fn.restype = types, i32
            return fn

        query = function("info", i32, C.POINTER(Info))
        init = function("initialize", i32, C.POINTER(ptr))
        kind = function("output_kind", i32, C.POINTER(C.c_uint32))
        reduction = function("info_reduction", i32, C.POINTER(C.c_uint32))
        bind = function("bind_scratch", ptr, ptr, C.c_uint64, C.POINTER(ptr))
        self.reset = function("initialize_scratch_async", ptr, ptr, C.c_uint64, ptr)
        self.run = function("launch", ptr, C.POINTER(Launch))
        self.reduce = self.lib.cuteafd_compact_bf16_routes_async
        self.reduce.argtypes = [ptr, ptr, C.c_uint32, ptr]
        if function("shared_input")() != 0:
            raise ValueError("expected per-expert NVFP4 input scales")
        self.states, self.launches, self.weights = {}, 0, None
        baseline = None
        for c in g.capacities:
            info, output, handle, recipe = Info(), C.c_uint32(), ptr(), (C.c_uint32 * 9)()
            if (query(c, C.byref(info)) or kind(c, C.byref(output)) or reduction(c, recipe)
                    or (info.abi_version, info.role, info.input_dtype, output.value) != (2, role_id, 1, 2)
                    or (info.experts, info.hidden_size, info.topk) != (g.experts, g.hidden, g.topk)
                    or (info.logical_intermediate, info.kernel_intermediate, info.capacity_rows) != (width, g.slice, c)
                    or recipe[:7] != [3, 128, 2, (g.slice + 127) // 128, 5, 4, 64]
                    or (baseline is not None and list(recipe) != baseline)):
                raise ValueError(f"native {role} m{c} ABI or reduction mismatch")
            baseline = list(recipe)
            arena = torch.empty(info.scratch_bytes, dtype=torch.uint8, device="cuda")
            slots = (ptr * 44)()
            if init(c, C.byref(handle)) or bind(handle, arena.data_ptr(), arena.numel(), slots):
                raise RuntimeError(f"native {role} m{c} initialization failed")
            if not slots[41] or not 0 <= slots[41] - arena.data_ptr() <= arena.numel() - c * g.topk * g.hidden * 2:
                raise ValueError("invalid BF16 route span")
            self.states[c] = info, handle, arena, slots

    def launch(self, x, ids, gamma, W, capacity=None):
        if W is not self.weights:
            self.packed = pack(W, self.g)
            self.weights = W
        m = x.shape[0]
        c = capacity or next(c for c in self.g.capacities if c >= m)
        info, handle, arena, slots = self.states[c]
        inputs = {0: x.contiguous(), 1: ids.contiguous(), 2: gamma.contiguous()}
        for i, tensor in (inputs | self.packed).items():
            slots[i] = tensor.data_ptr()
        stream = torch.cuda.current_stream().cuda_stream
        args = Launch(slots, m, info.max_rows, m * info.topk, info.rows_padded, info.max_tasks,
                      info.max_phys_tiles, info.max_active_clusters, stream)
        arena.fill_((0xff, 0, 0x5a)[self.launches % 3])
        self.launches += 1
        out = torch.full((m + 2, info.hidden_size), 11, dtype=torch.bfloat16, device="cuda")
        if (self.reset(handle, arena.data_ptr(), arena.numel(), stream) or self.run(handle, C.byref(args))
                or self.reduce(slots[41], out[1:].data_ptr(), m, stream)):
            raise RuntimeError(f"native m{c} launch or route reduction failed for {m} rows")
        torch.cuda.synchronize()
        if not (out[[0, -1]] == 11).all():
            raise RuntimeError("route reduction wrote outside live rows")
        return out[1:-1]

    def close(self):
        # Native handles belong to the DSO.
        self.states.clear()
