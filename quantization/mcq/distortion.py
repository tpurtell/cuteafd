"""Each FITQ 2.0 trellis code's distortion constant, measured once from the pinned fork's encoder (#1058).

``allocate.Ladder`` compares codes by predicted error: a matrix's ``predict`` error per unit of code distortion times
its code's constant here. The constant is what ``predict`` takes it to be: the code's noise per stored value over the
mean square of what it encodes. It is measured the way the encoder sees a matrix after its rotation: rows of
independent standard normal values (the rotated basis), each scaled to unit RMS as the encoder's row scale does
(FP64, rounded once to FP32), cut into 16 x 16 tiles in the 2.0 placement (value ``p`` at output ``p >> 4``, input
``p & 15``), encoded by the fork's tile encoder at the run's beam (``encode.FITQ_BEAM``) and decoded by the code's
value arithmetic. ``nmse`` is the error left after each row's scale is refit to its codes (least squares, which is the
encoder's own refit under a unit Hessian, the last step of every FITQ encode); ``plain_nmse`` is the error at the
unit scale.

The targets are a fixed stream of blocks (16 outputs x ``INPUTS`` inputs each) from one seed, so a run over fewer
blocks measures a prefix of the same tiles. The fork's CUDA encoders are bit-identical to its CPU search, so the error
of the first ``PROBE_TILES`` tiles at the unit scale (``probe_nmse``) reproduces on CPU exactly; the test does that for
every code (the CPU search takes seconds a tile at 12 new bits a step), and the dev-tier test measures the whole table
again on a GPU.

``python3 -m mcq.distortion --device cuda:0 --out quantization/mcq/fitq2_distortion.json`` writes the table, keyed by
code, with the fork revision it was measured at. No tuning: one measurement, no fit to any model's choices.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

TABLE = Path(__file__).with_name("fitq2_distortion.json")
SCHEMA = "mcq-fitq2-distortion-v1"
SEED = 1058
INPUTS = 512                    # a block's row length: Qwen4-35B-A3B's routed down_proj input width
BLOCKS = 128                    # 4096 tiles (1 Mi values) per code
PROBE_TILES = 1                 # the prefix the CPU test reproduces, per code


def _count(count):
    """A number of blocks: a positive integer, refused before anything is encoded (no empty sample, no NaN)."""
    if type(count) is not int or count < 1:
        raise ValueError(f"the number of blocks is a positive integer, not {count!r}")
    return count


def blocks(count, seed=SEED):
    """FP32 ``[count, 16, INPUTS]``: standard normal rows, each at unit RMS (FP64, rounded once to FP32). The stream of
    blocks is fixed by ``seed``: ``count`` blocks are the first ``count`` of any longer run."""
    rng = np.random.default_rng(seed)
    count = _count(count)
    rows = rng.standard_normal((count, 16, INPUTS))
    return (rows / np.sqrt(np.square(rows).mean(-1, keepdims=True))).astype(np.float32)


def tiles(x):
    """``[B, 16, INPUTS]`` -> ``[B * INPUTS / 16, 256]``: value ``p = 16 n + k`` of input tile ``j`` is ``x[n, 16 j + k]``."""
    count = len(x)
    return np.ascontiguousarray(x.reshape(count, 16, INPUTS // 16, 16).transpose(0, 2, 1, 3)).reshape(-1, 256)


def untile(values, count):
    """The inverse of ``tiles``."""
    return np.ascontiguousarray(values.reshape(count, INPUTS // 16, 16, 16).transpose(0, 2, 1, 3)).reshape(
        count, 16, INPUTS)


def errors(x, restored):
    """``(nmse, plain_nmse)`` in FP64: with each row's least-squares scale, and at the unit scale."""
    x, restored = x.astype(np.float64), restored.astype(np.float64)
    energy = np.square(x).sum()
    scale = (x * restored).sum(-1, keepdims=True) / np.square(restored).sum(-1, keepdims=True)
    return float(np.square(x - scale * restored).sum() / energy), float(np.square(x - restored).sum() / energy)


def encode_tiles(targets, code, device, keep):
    """The fork's encode and decode of tiles ``[T, 256]`` with the FITQ 2.0 code ``code``: FP32 values at unit scale,
    ``(q - centre) * unit`` left to right, ``[T, 256]``."""
    import torch
    from . import encode, fork
    fitq = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq")
    internal = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq2").V2_CODES[code]["internal"]
    steps = getattr(internal, "steps", 64)
    states = fitq.encode_tiles(torch.from_numpy(targets).reshape(-1, steps, 256 // steps).to(device), internal,
                               encode.FITQ_BEAM if keep is None else keep)
    q = fitq.states_to_qbytes(states, internal).reshape(-1, 256).cpu().numpy()
    return (q.astype(np.float32) - np.float32(internal.centre)) * np.float32(internal.unit)


def _plain(x, restored):
    x = x.astype(np.float64)
    return float(np.square(x - restored).sum() / np.square(x).sum())


def probe(code, *, device="cpu", keep=None, seed=SEED):
    """The error of the first ``PROBE_TILES`` tiles at the unit scale: the table's ``probe_nmse``."""
    targets = tiles(blocks(1, seed))[:PROBE_TILES]
    return _plain(targets, encode_tiles(targets, code, device, keep))


def measure(code, *, count=BLOCKS, device="cpu", keep=None, seed=SEED):
    """One code's row of the table over the first ``count`` blocks."""
    x = blocks(count, seed)
    targets = tiles(x)
    values = encode_tiles(targets, code, device, keep)
    nmse, plain = errors(x, untile(values, count))
    return dict(nmse=nmse, plain_nmse=plain, probe_nmse=_plain(targets[:PROBE_TILES], values[:PROBE_TILES]))


def trellis_codes():
    """Every FITQ 2.0 trellis code by width, the lowest first (plain8 is a core code and has none)."""
    from . import fitq2
    return sorted(fitq2.CODES, key=lambda code: fitq2.CODES[code]["bits"])


def table(device, *, count=BLOCKS, keep=None, codes=None):
    from . import encode, fitq2, fork
    import torch
    _count(count)
    if keep is not None and (type(keep) is not int or keep < 1):
        raise ValueError(f"the beam is a positive integer, not {keep!r}")
    rows = {}
    for code in codes or trellis_codes():
        begun = time.monotonic()
        rows[code] = dict(bits=fitq2.CODES[code]["bits"], **measure(code, count=count, device=device, keep=keep),
                          seconds=round(time.monotonic() - begun, 1))
        print(f"{code}: {rows[code]}", file=sys.stderr, flush=True)
    name = torch.cuda.get_device_name(torch.device(device)) if str(device).startswith("cuda") else "cpu"
    return dict(schema=SCHEMA, fork_revision=fork.pin()["revision"],
                measured=dict(seed=SEED, inputs=INPUTS, blocks=count, tiles=count * INPUTS // 16,
                              probe_tiles=PROBE_TILES, keep=encode.FITQ_BEAM if keep is None else keep, device=name,
                              targets="standard normal rows at unit RMS (FP64, then FP32), 2.0 tile placement",
                              nmse="after each row's least-squares scale refit; plain_nmse at the unit scale"),
                codes=rows)


def load(path=TABLE):
    """The checked-in table: ``{code: nmse}`` for every trellis code. Refused if a code is missing or not a positive
    finite number below 1, if it was measured with another encoder than the one a run uses (another pinned fork
    revision or another beam, ``encode.FITQ_BEAM``), or on fewer tiles than the production sample (``BLOCKS`` blocks of
    ``INPUTS`` inputs: 4096 tiles a code). Re-measure then: ``python3 -m mcq.distortion``. A smaller run is a
    diagnostic: it writes elsewhere and allocation never reads it."""
    from . import encode, fork
    path = Path(path)
    document = json.loads(path.read_text())
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} table")
    measured, pinned = (document.get("fork_revision"), document.get("measured", {}).get("keep")), (
        fork.pin()["revision"], encode.FITQ_BEAM)
    if measured != pinned:
        raise ValueError(f"{path} was measured with GPTQModel {measured[0]} at beam {measured[1]}, but this checkout "
                         f"encodes with GPTQModel {pinned[0]} at beam {pinned[1]}: re-measure it with "
                         "python3 -m mcq.distortion --device cuda:0 --out " + str(path) + " (from quantization/)")
    sample = document.get("measured", {})
    size = (sample.get("blocks"), sample.get("inputs"), sample.get("tiles"))
    production = (BLOCKS, INPUTS, BLOCKS * INPUTS // 16)
    if not (type(size[0]) is int and size[0] >= BLOCKS and size[1] == INPUTS and size[2] == size[0] * INPUTS // 16):
        raise ValueError(f"{path} was measured on {size[0]} blocks of {size[1]} inputs ({size[2]} tiles a code); "
                         f"allocation needs the production sample of at least {production[0]} blocks of "
                         f"{production[1]} inputs ({production[2]} tiles a code): re-measure it with "
                         "python3 -m mcq.distortion --device cuda:0 --out " + str(path) + " (from quantization/)")
    constants = {code: row["nmse"] for code, row in document["codes"].items()}
    missing = sorted(set(trellis_codes()) - set(constants))
    if missing or not all(isinstance(v, float) and math.isfinite(v) and 0 < v < 1 for v in constants.values()):
        raise ValueError(f"{path}: the distortion table needs a constant in (0, 1) for every trellis code; "
                         f"missing {missing}")
    return constants


def _positive(text):
    try:
        return _count(int(text))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--blocks", type=_positive, default=BLOCKS, help="blocks of 16 x INPUTS values per code")
    parser.add_argument("--codes", nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.blocks < BLOCKS and args.out.resolve() == TABLE.resolve():
        parser.error(f"--blocks {args.blocks} is a diagnostic run: the checked-in table needs at least {BLOCKS} "
                     "blocks; write it elsewhere with --out")
    document = table(args.device, count=args.blocks, codes=args.codes)
    args.out.write_text(json.dumps(document, indent=1, sort_keys=False) + "\n")
    print(json.dumps({code: row["nmse"] for code, row in document["codes"].items()}, indent=1))


if __name__ == "__main__":
    main()
