"""A small synthetic family for the MCQ CPU suite: adapter, codec, sink and a runnable driver.

Three routed layers behind an embedding. The codec is a deterministic stand-in
whose packed bytes depend on the weight and on the raw Hessian, so a change in
calibration rows, their order or their count changes the output. ``Codec(name,
offset)`` makes distinct stand-in codebooks for one pass with several outputs.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import calibrate, heldout, journal as journaling, profiles, source as sourcing

HIDDEN, INNER, EXPERTS, TOP_K, GROUP, LAYERS, VOCAB = 32, 16, 24, 4, 4, 3, 50
PROMPTS = [37, 41, 29, 44, 33, 40]
CARRIED = [35, 28]                     # held-out prompts beside the pass (``heldout.Carried``)
FILES = ["original/core.bin", "k8/core.bin", "k6/core.bin", *[f"experts/layer-{i}.bin" for i in range(LAYERS)]]


def files(codecs):
    """The planned files of a pass: one directory per codebook."""
    return [f"{codec.name}/{name}" for codec in codecs for name in FILES]


def write_snapshot(root, seed=5):
    root.mkdir(parents=True)
    g = torch.Generator().manual_seed(seed)
    tensors = {"embed.weight": torch.randn(VOCAB, HIDDEN, generator=g)}
    for i in range(LAYERS):
        tensors[f"layers.{i}.proj.weight"] = (torch.randn(HIDDEN, HIDDEN, generator=g) / 6).to(torch.bfloat16)
        tensors[f"layers.{i}.gate.weight"] = torch.randn(EXPERTS, HIDDEN, generator=g) / 4
        tensors[f"layers.{i}.experts.up"] = (torch.randn(EXPERTS, INNER, HIDDEN, generator=g) / 5).to(torch.bfloat16)
        tensors[f"layers.{i}.experts.down"] = (torch.randn(EXPERTS, HIDDEN, INNER, generator=g) / 5).to(torch.bfloat16)
    header, payload = {}, b""
    for name, tensor in tensors.items():
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        code = {torch.bfloat16: "BF16", torch.float32: "F32"}[tensor.dtype]
        header[name] = dict(dtype=code, shape=list(tensor.shape), data_offsets=[len(payload), len(payload) + len(raw)])
        payload += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + payload)
    return root


def tokens():
    g = torch.Generator().manual_seed(9)
    return [torch.randint(0, VOCAB, (count,), generator=g) for count in PROMPTS]


class Codec:
    """Per-row uniform quantizer with a Hessian-dependent rounding offset."""

    def __init__(self, name="synthetic", offset=0.25):
        self.name, self.offset = name, offset

    def supports(self, bits):
        return bits in (4, 6, 8)

    def encode(self, weight, raw, bits, device, *, name=None):
        w = weight.float()
        scale = w.abs().amax(dim=1).clamp_min(1e-8) / (2 ** (bits + 3) - 1)
        diagonal = raw["H"].diagonal()
        offset = self.offset * torch.tanh(diagonal / diagonal.mean())
        q = torch.round(w / scale[:, None] + offset).to(torch.int16)
        delta = w - q.float() * scale[:, None]
        error = float(((delta @ raw["H"]) * delta).sum() / ((w @ raw["H"]) * w).sum())
        return dict(q=q.cpu(), scale=scale.cpu()), dict(hessian_weighted_relative_error=error, count=raw["count"])

    def encode_many(self, items, bits, device, *, names=None):
        return [self.encode(weight, raw, bits, device) for weight, raw in items]

    def reconstruct(self, packed, shape, device):
        return (packed["q"].float() * packed["scale"][:, None]).to(device=device, dtype=torch.bfloat16)


# Three stand-in codebooks with distinct bytes: one pass, three packages.
TRIPLE = (Codec("alpha", 0.25), Codec("beta", -0.2), Codec("gamma", 0.4))


class Math:
    intermediate = INNER

    def __init__(self, layer):
        self.layer = layer

    def workspace(self, device):
        return None

    def name(self, expert, part):
        return f"layers.{self.layer}.experts.{expert}.{part}"

    def weights(self, tensors, expert):
        return {part: tensors[self.name(expert, part)][0] for part in ("up", "down")}

    def capture(self, stage, chunk, weights, gamma, workspace):
        if stage == 0:
            return chunk * gamma[:, None]
        return torch.relu(chunk.to(torch.bfloat16) @ weights["up"].T).float() * gamma[:, None]

    def down_input(self, chunk, weights, workspace):
        return torch.relu(chunk.to(torch.bfloat16) @ weights["up"].T)

    def down(self, activation, weights, workspace):
        return activation @ weights["down"].T

    def forward(self, chunk, weights, workspace):
        return self.down(self.down_input(chunk, weights, workspace), weights, workspace)


class Adapter:
    name = "synthetic"

    def __init__(self, source, taps=False):
        self.inventory = source.inventory()
        self.prompts = tokens()
        self.taps = taps       # feed the core Hessian during the forward (``Capture.hessian``)

    def units(self):
        return ["embed", *[f"layer-{i}" for i in range(LAYERS)]]

    def kind(self, unit):
        return None if unit == "embed" else "last layer" if unit == f"layer-{LAYERS - 1}" else "layer"

    def tokens(self, unit):
        return sum(map(len, self.prompts))

    def read_plan(self, unit):
        if unit == "embed":
            return [sourcing.ReadUnit("embed/core", (self.inventory["embed.weight"],), unit)]
        i = int(unit.split("-")[1])
        prefix = f"layers.{i}."
        plan = [sourcing.ReadUnit(f"{unit}/core", (self.inventory[prefix + "proj.weight"],
                                                    self.inventory[prefix + "gate.weight"]), unit)]
        for start in range(0, EXPERTS, GROUP):
            extents = []
            for expert in range(start, start + GROUP):
                for part in ("up", "down"):
                    extents.append(self.inventory[f"{prefix}experts.{part}"].rows(
                        expert, expert + 1, f"{prefix}experts.{expert}.{part}"))
            plan.append(sourcing.ReadUnit(f"{unit}/experts-{start:03d}", tuple(extents), unit))
        return plan

    def build(self, unit, tensors, context):
        return {name.split(".")[-2]: value.clone().to(context.device) for name, value in tensors.items()}

    def stages(self, module, context):
        if context.unit == "embed":
            return
        i = int(context.unit.split("-")[1])
        name = f"layers.{i}.proj"
        hessian = context.hessian(HIDDEN) if self.taps and context.hessian is not None else None
        if hessian is None:
            yield calibrate.Capture(
                modules={name: module["proj"]},
                rows=lambda: (record["hidden"] for _, record in context.edge("hidden")))
        middle = context.scratch("middle")

        def forward(x):
            return dict(x=x, hidden=x + torch.tanh(x.to(torch.bfloat16) @ module["proj"].T).float())
        records = (record["hidden"] for _, record in context.edge("hidden"))
        for seen in calibrate.ordered_streams(forward, records, context.device):
            if hessian is not None:
                hessian.add(seen["x"])
            middle.append(dict(hidden=seen["hidden"]))
        middle.complete()
        context.state["middle"] = middle
        if hessian is not None:
            yield calibrate.Capture(modules={name: module["proj"]}, hessian=hessian)

    def expert_groups(self, unit):
        if unit == "embed":
            return None
        return calibrate.ExpertSpec(count=EXPERTS, top_k=TOP_K, width=HIDDEN, group_size=GROUP,
                                    stages=(("up",), ("down",)), chunk_rows=48)

    def routes(self, module, context):
        for _, record in context.state["middle"].records("hidden", device=context.device):
            hidden = record["hidden"]
            scores = torch.sigmoid(hidden @ module["gate"].T)
            ids = scores.topk(TOP_K, dim=1, sorted=False).indices
            picked = scores.gather(1, ids)
            gamma = picked / picked.sum(dim=1, keepdim=True)
            yield hidden, ids, gamma, calibrate.route_cutoff(scores, ids)

    def cold_scores(self, module, context):
        gate = module["gate"]

        def score(inputs, cold):
            weight = gate[cold]
            for chunk in inputs.split(48):
                yield torch.sigmoid(chunk @ weight.T)
        return score

    def expert_math(self, module, context):
        return Math(int(context.unit.split("-")[1]))

    def finish(self, module, context, combined, bank):
        if context.unit == "embed":
            for ids in self.prompts:
                yield dict(hidden=module["embed"][ids.to(context.device)])
            return
        offset = 0
        for _, record in context.state["middle"].records("hidden", device=context.device):
            hidden = record["hidden"]
            yield dict(hidden=hidden + combined[offset:offset + len(hidden)])
            offset += len(hidden)


class Sink:
    """Appends bytes in call order to one codebook's planned files: what the W4 writer does with
    real headers."""

    def __init__(self, journal, directory):
        self.journal, self.directory = journal, directory

    def file(self, name):
        return self.journal.file(f"{self.directory}/{name}")

    def original(self, unit, lease):
        for extent in lease.unit.extents:
            self.file("original/core.bin").append(lease.raw(extent.name))

    def core(self, unit, name, packed, metrics):
        for bits, tensors in packed.items():
            for key in sorted(tensors):
                self.file(f"k{bits}/core.bin").append(journaling.tensor_bytes(tensors[key]))

    def experts(self, unit, group, packed, metrics):
        file = self.file(f"experts/{unit}.bin")
        for name in packed:
            for key in sorted(packed[name]):
                file.append(journaling.tensor_bytes(packed[name][key]))


def carried_adapter(source):
    adapter = Adapter(source)
    g = torch.Generator().manual_seed(17)
    adapter.prompts = [torch.randint(0, VOCAB, (count,), generator=g) for count in CARRIED]
    return adapter


def identity(source, contract, codecs=(Codec(),)):
    return journaling.numeric_identity(
        source=source.identity(), corpus="synthetic-tokens-v1",
        recipe=dict(adapter="synthetic", codebooks=[codec.name for codec in codecs], offsets=[
            codec.offset for codec in codecs], activations=calibrate.ACTIVATIONS),
        fork_pin=dict(revision="test"), numeric_files=[calibrate.__file__, calibrate.encoding.__file__, __file__],
        contract=contract.identity())


def run(root, snapshot, *, workers=1, kill=None, ram_bytes=None, cache=True, hooks=None, codecs=(Codec(),),
        taps=False, reply_ref=False, carried=False):
    """Run or resume the synthetic quant under ``root``, one output per codec in ``root/output/<name>``.
    ``reply_ref`` saves the reply-reference sums under
    ``root/reply-ref/layers``, as the CLI does. ``carried`` takes ``CARRIED`` beside the pass (``heldout.Carried``).
    ``kill=(unit, groups)`` dies mid-layer."""
    root = Path(root)
    source = sourcing.SnapshotSource(snapshot)
    adapter = Adapter(source, taps=taps)
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64)
    journal = journaling.Journal(root / "journal", root / "output", identity(source, contract, codecs),
                                 files(codecs))
    plan = [unit for name in adapter.units() if name not in journal.sealed for unit in adapter.read_plan(name)]
    sums = None
    if reply_ref:
        from mcq.reply_ref import LayerSums
        sums = LayerSums(root / "reply-ref/layers", adapter.units())
        sums.check(journal)
    hooks = dict(hooks or {})
    if kill is not None:
        def die(unit, done):
            if (unit, done) == tuple(kill):
                os._exit(137)      # like SIGKILL: no flush, no cleanup, no handlers
        hooks["group"] = die
    with source.open(plan, root / "prefetch", ram_bytes=ram_bytes) as prefetcher:
        calibrate.CausalPass(
            adapter, prefetcher, journal, [calibrate.Output(codec, Sink(journal, codec.name)) for codec in codecs],
            contract=contract,
            profile=profiles.profile("gb10"), device="cpu", workers=workers, witness=True, hooks=hooks,
            cache=calibrate.CoreHessianCache(root / "hessians") if cache else None,
            reply_ref=sums,
            carried=heldout.Carried(carried_adapter(source), journal, root / "heldout", "cpu") if carried else None).run()
        stats = prefetcher.stats()
    journal.close()
    return journal, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--kill-unit")
    parser.add_argument("--kill-groups", type=int)
    parser.add_argument("--triple", action="store_true", help="three outputs (TRIPLE) instead of one")
    parser.add_argument("--reply-ref", action="store_true", help="save the reply-reference sums")
    parser.add_argument("--carried", action="store_true", help="take held-out records beside the pass")
    args = parser.parse_args()
    run(args.root, args.snapshot, workers=args.workers, codecs=TRIPLE if args.triple else (Codec(),),
        reply_ref=args.reply_ref, carried=args.carried,
        kill=(args.kill_unit, args.kill_groups) if args.kill_unit else None)


if __name__ == "__main__":
    main()
