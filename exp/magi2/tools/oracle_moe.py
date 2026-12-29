"""Offline, single-head RBA oracle. No model downloads or generated activations."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


BF = torch.bfloat16
F8 = torch.float8_e4m3fn
ROWS = (1, 63, 64, 65, 127, 128, 129)
LAYERS = (2, 19, 37)
P = C.c_void_p
U = C.c_uint32


def require(ok, why):
    if not ok:
        raise ValueError(why)


class Span(C.Structure):
    _fields_ = [("x", P), ("y", P), ("rows", U), ("reserved", U)]


class Wave(C.Structure):
    _fields_ = [("span", Span * 2), ("weights", (P * 6) * 16), ("heads", U), ("rows", U)]


def check(rc):
    if rc:
        raise RuntimeError(f"MagiMoeV1 driver rc={rc}")


class Driver:
    def __init__(self, directory):
        import platform

        sm = 10 * torch.cuda.get_device_capability()[0] + torch.cuda.get_device_capability()[1]
        manifest = json.loads((directory / "MAGI2_PROGRAMS.json").read_text())["MagiMoeV1"]
        require(manifest["abi"] == 1 and C.sizeof(Wave) == 824, "incompatible ABI")

        def resolve(section, name):
            desc = manifest[section][name]
            file = directory / desc["file"]
            require(file.resolve().parent == directory.resolve(), "artifact outside manifest")
            require(hashlib.sha256(file.read_bytes()).hexdigest() == desc["sha256"], str(file))
            return file

        self.lib = C.CDLL(str(resolve("drivers", platform.machine())))
        self.lib.m2_bytes.argtypes = [U, U]
        self.lib.m2_bytes.restype = C.c_size_t
        self.lib.m2_open.argtypes = [C.c_char_p, C.c_int, C.POINTER(P)]
        self.lib.m2_launch.argtypes = [P, P, C.POINTER(Wave), P, C.c_size_t, P, P, C.c_uint64]
        self.lib.m2_close.argtypes = [P]
        self.handle = P()
        self.stream = torch.cuda.Stream()
        check(self.lib.m2_open(str(resolve("cubins", str(sm))).encode(), sm, C.byref(self.handle)))

    def launch(self, x, planes):
        n = len(x)
        wave = Wave(heads=1, rows=n)
        y = torch.empty_like(x)
        cut = (n + 1) // 2
        wave.span[0] = Span(x.data_ptr(), y.data_ptr(), cut, 0)
        if cut < n:
            wave.span[1] = Span(x[cut:].data_ptr(), y[cut:].data_ptr(), n - cut, 0)
        for i, p in enumerate(planes):
            wave.weights[0][i] = p.data_ptr()
        ids = torch.empty((n, 8), dtype=torch.int32, device=x.device)
        scratch = torch.empty(self.lib.m2_bytes(1, n), dtype=torch.uint8, device=x.device)
        done = torch.empty(4, dtype=torch.int64, device=x.device)
        self.stream.wait_stream(torch.cuda.current_stream())
        try:
            check(self.lib.m2_launch(self.handle, self.stream.cuda_stream, C.byref(wave),
                                     scratch.data_ptr(), scratch.numel(), ids.data_ptr(),
                                     done.data_ptr(), 17))
        finally:
            self.stream.synchronize()
        status = scratch[:72].view(torch.int32).tolist()
        require(done[2].item() == 17 and done[0].item() == 0, "bad status publication")
        require(status[0] == 0, f"device status {status}")
        return y, ids.long(), status[1], status[2]


def rows(path, name, start, count, dtype, shape):
    with safe_open(path, framework="pt", device="cpu") as file:
        x = file.get_slice(name)[start:start + count]
    require(x.dtype == dtype and tuple(x.shape) == (count, *shape), name)
    return x.contiguous().cuda()


def weights(args, layer, h):
    prefix = f"block.layers.{layer}.mlp.moe_mlp."
    file = args.rba / f"model-{layer:05d}-of-00037.safetensors"
    with safe_open(file, framework="pt") as shard:
        meta = shard.metadata()
        expected = dict(gain="1024.0", layer_idx=str(layer), variant="regular",
                        format="rba_sm120_nvfp4_v1", scale_layout="cute_32x4x4_swizzled",
                        scale_dtype="float8_e4m3fn_as_uint8")
        require(all(meta.get(k) == v for k, v in expected.items()), "header mismatch")
    dense = args.rba / "model-00001-of-00037.safetensors"
    router = rows(dense, prefix + "router.weight", h * 256, 256, torch.float32, (512,))
    bias = rows(dense, prefix + "router.expert_bias", h * 256, 256, torch.float32, ())
    planes, base = [], []
    if args.bf16:
        index = json.loads((args.bf16 / "model.safetensors.index.json").read_text())["weight_map"]
    for matrix, n, k in [("W_gate_up", 4096, 512), ("W_down", 512, 2048)]:
        name = prefix + matrix
        part = f"{name}.part_{h // 2}."
        first = h % 2 * 256
        q = rows(file, part + "qweight", first, 256, torch.uint8, (n, k // 2))
        s = rows(file, part + "scales_swizzled", first, 256, torch.uint8, (n * k // 16,))
        require(s.amax().item() < 127, f"invalid UE4M3 in {part}")
        planes.extend((q, s))
        if args.bf16:
            base.append(rows(args.bf16 / index[name], name, h * 256, 256, BF, (n, k)))
    return (*planes, router, bias), base


def unpack(q, s):
    # Invert the five-dimensional permutation independently of the CuTe layout.
    e, n, b = q.shape
    scales = s.reshape(e, n // 128, b // 32, 32, 4, 4).permute(0, 1, 4, 3, 2, 5)
    scales = scales.reshape(e, n, b // 8)
    for row in (0, 31, 32, 127, 128, n - 1):
        for g in (0, 3, 4, b // 8 - 1):
            offset = ((row // 128) * (b // 32) + g // 4) * 512
            offset += (row % 32) * 16 + (row % 128 // 32) * 4 + g % 4
            require(torch.equal(s[:, offset], scales[:, row, g]), "scale boundary")
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=q.device)
    lut = torch.cat((lut, -lut))
    def decode(qi, si):
        codes = torch.stack((qi & 15, qi >> 4), -1).reshape(*qi.shape[:-1], -1, 16)
        return (lut[codes.long()] * si.view(F8).float().unsqueeze(-1) / 1024.).flatten(-2)
    # Bound the transient int64 nibble index tensors even on a 5090.
    return torch.cat([decode(qi, si) for qi, si in zip(q.split(8), scales.split(8))])


def bound_pair(args, layer, h):
    # Pinned FlashInfer comparison uses one gain over a 2-head input tensor.
    # W1's row l1 norm is bounded by 16 * 6 * sum(block scales) / 1024.
    name = f"block.layers.{layer}.mlp.moe_mlp.W_gate_up.part_{h // 2}.scales_swizzled"
    raw = rows(args.rba / f"model-{layer:05d}-of-00037.safetensors", name,
               0, 512, torch.uint8, (131072,))
    require(raw.amax().item() < 127, "invalid paired scale")
    blocks = raw.view(F8).reshape(-1, 8, 32, 4, 4).float()
    return (blocks.sum((1, 4)).amax() * (96 / 1024)).clamp_min(1)


def tensor_gain(pair, bound):
    # A diagnostic of scaling only. Keep RBA's matrices and our BF16
    # projection boundaries, including the FP32 sigmoid, in both arms.
    a = pair.abs().amax().float() * bound
    shift = torch.where(a <= 0.25, (-1 - a.log2().floor()).clamp_max(24), 0)
    return (32 * shift.exp2()).item()


def a4(x, fixed=False, gain=None):
    f = x.float().unflatten(-1, (-1, 16))
    peak = f.abs().amax(-1, keepdim=True)
    # Device divisors preserve FP32 division. A scalar reciprocal rounded
    # before multiplication can flip an E4M3 or E2M1 midpoint.
    d = 1 / 32 if fixed else (peak.amax(-2, keepdim=True) / peak.new_full((1,), 2688.)).clamp_min(2.**-126)
    if gain is not None:
        d = 1 / gain
    scale = (peak / d) / peak.new_full((1,), 6.)
    s = scale.clamp(0 if gain is None else 1 / 64, 448).to(F8).float()
    z = torch.where(s > 0, (f / d) / s, 0.)
    table = z.new_tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    midpoint = (table[1:] + table[:-1]) * .5
    code = torch.bucketize(z.abs(), midpoint)
    # bucketize resolves a tie downward. Increment iff the lower code is odd.
    ties = (code < 7) & (midpoint[code.clamp_max(6)] == z.abs())
    code += (ties & ((code % 2) == 1)).long()
    # Keep the outer multiplier outside both GEMMs, as in the MMA epilogue.
    outer = d.squeeze(-1) if torch.is_tensor(d) else x.new_full((len(x), 1), d, dtype=torch.float32)
    return (torch.copysign(table[code], z) * s).flatten(-2), outer


def route(x, router, bias):
    scores = torch.sigmoid(x.float() @ router.T)
    order = (scores + bias).argsort(descending=True, stable=True)
    selected = order[:, :8]
    probs = torch.nn.functional.normalize(scores.gather(-1, selected), p=1, dim=-1) * 5.16
    ids, permutation = selected.sort()
    ranks = (scores + bias).gather(-1, order)
    return ids, probs.gather(-1, permutation), (ranks[:, 7] - ranks[:, 8]).amin().item()


def reference(x, ids, probs, matrices, emulate, gain=None):
    w1, w2 = matrices
    inputs, outer = a4(x, gain=gain) if emulate else (x.float(), None)
    out = torch.empty((*ids.shape, 512), device=x.device, dtype=BF)
    for expert in ids.unique().tolist():
        r, k = torch.where(ids == expert)
        weight = w1[expert].float().T
        if emulate:
            proj = (inputs[r] @ (weight * 1024)) * (outer[r] / 1024)
        else:
            proj = inputs[r] @ weight
        g, u = proj.to(BF).float().chunk(2, dim=-1)
        g = g.clamp_max(7)
        z = ((g * torch.sigmoid(g * 1.702)) * (u.clamp(-7, 7) + 1)).to(BF)
        down = w2[expert].float().T
        if emulate:
            hidden, d2 = a4(z, True, gain)
            y = (hidden @ (down * 1024)) * (d2 / 1024)
        else:
            y = z.float() @ down
        out[r, k] = y.to(BF)
    y = out[:, 0].float() * probs[:, 0, None]
    for k in range(1, 8):
        y = y + out[:, k].float() * probs[:, k, None]
    return y.to(BF)


def metrics(x, y):
    a, b = x.float(), y.float()
    cosine = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
    require(torch.isfinite(cosine).item(), "nonfinite result")
    return {"cos": cosine.item(), "max_abs": (a - b).abs().amax().item()}


def trial(driver, args, layer, h):
    planes, base = weights(args, layer, h)
    oracle = (unpack(*planes[:2]), unpack(*planes[2:4]))
    pair = rows(args.captures, f"split.{layer}", 0, max(ROWS), BF, (16, 512))
    pair = pair[:, h // 2 * 2:h // 2 * 2 + 2]
    bound = bound_pair(args, layer, h)
    x = pair[:, h % 2].contiguous()
    require(torch.isfinite(x).all().item() and x.abs().amax().item() > 0, "invalid split capture")
    ok = True
    for skew in (False, True):
        for n in ROWS:
            a = x[:1].expand(n, -1).contiguous() if skew else x[:n]
            ids, prob, margin = route(a, *planes[4:])
            counts = ids.flatten().bincount(minlength=256)
            if skew:
                require(counts.eq(0).sum().item() == 248, "skew failed")
            w16 = reference(a, ids, prob, oracle, False)
            w4 = reference(a, ids, prob, oracle, True)
            gain = tensor_gain(pair[:1] if skew else pair[:n], bound)
            tensor = reference(a, ids, prob, oracle, True, gain)
            report = dict(layer=layer, head=h, rows=n, skew=skew, cutoff=margin,
                          tensor_gain=gain, tensor_vs_row=metrics(tensor, w4),
                          tensor_vs_w4a16=metrics(tensor, w16),
                          a4_vs_w4a16=metrics(w4, w16), bf16_vs_w4a16=None)
            if base:
                full = reference(a, ids, prob, base, False)
                report.update(bf16_vs_w4a16=metrics(full, w16), row_vs_bf16=metrics(w4, full),
                              tensor_vs_bf16=metrics(tensor, full))
            if driver:
                y, actual, tiny, tasks = driver.launch(a, planes)
                y2, again, _, _ = driver.launch(a, planes)
                require(torch.equal(y, y2) and torch.equal(actual, again), "unstable repeat")
                require(bool((actual[:, 1:] > actual[:, :-1]).all()), "duplicate/unsorted ids")
                actual_counts = actual.flatten().bincount(minlength=256)
                require(tasks == ((actual_counts + 63) // 64).sum().item(), "bad task count")
                hits = (actual[:, :, None] == ids[:, None, :]).any(-1).float().mean().item()
                report.update(top8=hits, tiny=tiny, tasks=tasks, hardware_vs_a4=metrics(y, w4),
                              hardware_vs_w4a16=metrics(y, w16))
                report["pass"] = hits >= .999 and report["hardware_vs_a4"]["cos"] >= .9998
                ok &= report["pass"]
            print(json.dumps(report, allow_nan=False), flush=True)
    return ok


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rba", type=Path, required=True)
    parser.add_argument("--bf16", type=Path, help="sand-ai/MAGI-2 full-precision snapshot")
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--programs", type=Path, help="directory containing MAGI2_PROGRAMS.json")
    parser.add_argument("--heads", nargs="+", type=int, choices=range(16), default=[0, 1, 15])
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.init()
    driver = Driver(args.programs) if args.programs else None
    ok = True
    try:
        for layer in LAYERS:
            for h in args.heads:
                ok &= trial(driver, args, layer, h)
    finally:
        if driver:
            check(driver.lib.m2_close(driver.handle))
    if not ok:
        raise SystemExit("numerical gate failed")
    if not driver or not args.bf16:
        print("DIAGNOSTIC ONLY: incomplete BF16 / hardware coverage")


if __name__ == "__main__":
    main()
