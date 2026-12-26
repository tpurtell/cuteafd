"""Reference cases of the two unusual tensor groups in a stock FITQ 2.0 package of Ling-3.3-flash.

Encodes real tensors with the unchanged public encoder (fitq v2.0.1) on the CPU, writes them with FITQ's writer and
stores the FP32 values that its reference decoder (reader2) gives for them.

    python3 make_cases.py FITQ_SOURCE SNAPSHOT OUT small|rows|fixture   encode and decode one set of cases
    python3 make_cases.py FITQ_SOURCE SNAPSHOT OUT scan                 what FITQ does with each tensor of the vision part
    python3 make_cases.py FITQ_SOURCE SNAPSHOT OUT decode               decode the sets in OUT again

FITQ_SOURCE is a checkout of https://github.com/Morrowmake/fitq at tag v2.0.1, SNAPSHOT inclusionAI/Ling-3.3-flash at
dc830a57e4d00d675978946b7a48f33115a6af6c.
"""
import json, multiprocessing, sys, time
from pathlib import Path

source, snapshot, out, task = *map(Path, sys.argv[1:4]), sys.argv[4]
sys.path[:0] = [str(source), str(source / "reader2")]
import numpy as np
import torch
from safetensors.torch import save_file

WORKERS = 12
torch.set_num_threads(1)
torch.set_grad_enabled(False)
import fitq
assert Path(fitq.__file__).is_relative_to(source), fitq.__file__
from fitq.convert import drafter
from fitq.convert.ckpt import Checkpoint
from fitq.convert.cli_args import vision_records
from fitq.convert.protect import check_recon_guard, recon_guard_limit
from fitq.convert.quantizers import Plain8Quantizer
from fitq.convert.twosided import Item, round_items
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import DEFAULT_ROT_IN_MAX_20, Rotations, rotate_weight, unrotate_weight
from fitq.format.records import Plain8Tensor, SignVector
from fitq.format.writer import write
from fitq_read import FitqFile             # reader2, the normative decoder

SEED, VISION = 0, "fq6"                    # the converter's defaults
META = dict(snapshot="2.0", partial=None, a8_block_size=128, names=dict(
    layers="model.layers.", experts="mlp.experts", embedding="model.word_embeddings.weight", head="lm_head.weight"))
ck = Checkpoint(snapshot)
KV_A = "model.layers.15.attention.kv_a_proj_with_mqa.weight"
BLOCK = "model.visual.blocks.0."
FC1, FC2, QKV, PROJ = (BLOCK + n + ".weight" for n in ("mlp.linear_fc1", "mlp.linear_fc2", "attn.qkv", "attn.proj"))
LINEAR0, LINEAR2, POS = "linear_proj.0.weight", "linear_proj.2.weight", "model.visual.pos_embed.weight"

# FITQ's CPU encoder takes one tile after the other. Tiles are independent: give each process some of them.
encode_tiles, tiles_in = drafter._encode_split_cpu, None


def encode_part(part):
    return encode_tiles(tiles_in[0], tiles_in[1][part[0]:part[1]]).numpy()


def encode_parallel(pm, X):
    global tiles_in
    tiles_in, step, start = (pm, X), 4, time.time()
    parts = [(i, min(i + step, len(X))) for i in range(0, len(X), step)]
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        states = torch.cat([torch.from_numpy(s) for s in pool.map(encode_part, parts, chunksize=1)])
    print(f"  {len(X)} tiles in {time.time() - start:.0f} s", flush=True)
    return states


drafter._encode_split_cpu = encode_parallel


def cut(name, shape):
    return ck.get(name)[:shape[0], :shape[1]].contiguous()


def kv_a(shape):
    """As layer.py:round_dense stores a plain8 matrix, with an identity input Hessian (no calibration data)."""
    W = cut(KV_A, shape).float()
    rots = Rotations(SEED, "cpu", DEFAULT_ROT_IN_MAX_20, 128)
    key = "L15.in.attention.q_a_proj"      # q_a and kv_a read the same input and share its signs
    U, V = rots.get(key, W.shape[1]), rots.get("L15.out.attention.kv_a_proj_with_mqa", W.shape[0])
    q = Plain8Quantizer(KV_A, fp32_scales=True)
    item = Item(name="kv_a", W=rotate_weight(W, U, V).contiguous(), H=torch.eye(W.shape[1]), q=q)
    r = round_items([item], damp=0.01, lazy=128)["kv_a"]
    error = unrotate_weight(r.Q, U, V) - W
    assert not check_recon_guard("plain8", float(error.pow(2).sum() / W.pow(2).sum()))[0]
    return [SignVector(key=key, neg=(U.signs < 0), block=U.b),
            Plain8Tensor(name=KV_A, layer=15, shape=tuple(W.shape), u8=r.u8, s_row=r.s.float().view(-1), sign_in=key,
                         rot_in=U.b, out_neg=(V.signs < 0), rot_out=V.b, role="attn")]


def vision(name, shape):
    return vision_records(name, cut(name, shape), VISION, rots=Rotations(SEED, "cpu", DEFAULT_ROT_IN_MAX_20, None))


def package(folder, shapes):
    records = [r for name, shape in shapes.items() for r in (kv_a(shape) if name == KV_A else vision(name, shape))]
    write(folder, records, META)
    decode(folder)


def decode(folder):
    reader = FitqFile(str(folder))
    manifest = json.loads((folder / "fitq_manifest.json").read_text())["tensors"]
    values, rows = {}, []
    for name, entry in manifest.items():
        if entry["kind"] == "signs":
            continue
        got = torch.from_numpy(np.ascontiguousarray(reader.decode(name)[2]).copy())
        values[name], want = got, cut(name, entry["shape"]).float()
        rows.append(dict(name=name, shape=entry["shape"], source_shape=list(ck.shape(name)), kind=entry["kind"],
                         code=entry.get("code"), rot_in=entry["rot_in"], rot_out=entry["rot_out"],
                         parts=sorted(entry["parts"]), sign_in=entry["sign_in"],
                         sign_block=manifest[entry["sign_in"]]["block"],
                         wmse=float((got - want).double().pow(2).sum() / want.double().pow(2).sum())))
    save_file(values, folder / "decoded_fp32.safetensors", metadata=dict(decoder="fitq v2.0.1 reader2 FitqFile.decode"))
    (folder / "cases.json").write_text("[\n" + ",\n".join(" " + json.dumps(row) for row in rows) + "\n]\n")
    for row in rows:
        print(json.dumps(row), flush=True)


def scan():
    """What stock FITQ does with each tensor of the vision part, over whole matrices and without encoding: the block
    sizes, and the energy outside the code's range, which is what makes its error guard store a matrix as it is."""
    names = sorted(n for n in ck.map if n.startswith(("model.visual.", "linear_proj.")))
    rots, rows, exact = Rotations(SEED, "cpu", DEFAULT_ROT_IN_MAX_20, None), [], []
    choice = CodeChoice(VISION, None, None, "auto", snapshot="2.0", starts=1)
    pm = choice.pm
    top = int(pm.fitq2["sc"]) * int(pm.fitq2["max_c"]) + int(pm.fitq2["delta"]) * ((1 << int(pm.fitq2["f_bits"])) - 1)
    low, high = -float(pm.centre) * float(pm.unit), (top - float(pm.centre)) * float(pm.unit)
    for name in names:
        W = ck.get(name)
        if W.ndim != 2 or not name.endswith(".weight") or W.shape[0] % 16 or W.shape[1] % 16:
            exact.append([name, list(W.shape)])
            continue
        U = rots.get("VISION.in." + name.removesuffix(".weight"), W.shape[1])
        Wr = U.fwd(W.double()).float()
        q = choice.quantizer(name, fp32_scales=True)
        q.fit(Wr, None)
        q.fit_group(Wr, 0)
        scaled = Wr / q.s
        outside = (scaled - scaled.clamp(low, high)) * q.s
        rows.append(dict(name=name, shape=list(W.shape), rot_in=U.b,
                         outside=float(outside.double().pow(2).sum() / Wr.double().pow(2).sum())))
    report = dict(code=VISION, range=[low, high], guard_limit=recon_guard_limit(VISION), encoded=rows, exact=exact)
    (out / "vision_scan.json").write_text(json.dumps(report, indent=1) + "\n")
    worst = max(rows, key=lambda r: r["outside"])
    values = sum(r["shape"][0] * r["shape"][1] for r in rows)
    print(len(rows), "encoded,", values, "values;", len(exact), "exact; largest energy outside the range", worst)


SETS = {
    # Cut on both sides, for tests. fc2 keeps 17 x 16 inputs, so its input blocks stay 16 wide.
    "small": {KV_A: (192, 256), FC1: (48, 256), FC2: (48, 272), QKV: (48, 384), PROJ: (32, 128), LINEAR0: (32, 128),
              LINEAR2: (32, 128), POS: (32, 128)},
    # Whole rows of the real matrices. kv_a is complete.
    "rows": {KV_A: (576, 4096), FC1: (48, 1152), FC2: (48, 4304), QKV: (48, 1152), PROJ: (16, 1152),
             LINEAR0: (16, 4608), LINEAR2: (16, 4096), POS: (32, 1152)},
    # Each kind of rotation once, as small as it goes: for the loader's own tests.
    "fixture": {KV_A: (192, 128), FC1: (32, 128), FC2: (16, 272), QKV: (48, 128)},
}
if __name__ == "__main__":
    start = time.time()
    if task == "scan":
        scan()
    elif task == "decode":
        for folder in sorted(out.glob("*/fitq_manifest.json")):
            decode(folder.parent)
    else:
        package(out / task, SETS[task])
    print(f"{task} {time.time() - start:.1f} s", flush=True)
