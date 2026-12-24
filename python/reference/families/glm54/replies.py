#!/usr/bin/env python3
"""golden.py, and with it the size of what the Sparks would send back.

Takes golden.py's arguments and computes the same bits. Beside them it writes
OUT/replies/layerNNN.json for every logical layer with experts: the routed experts' sum (route
weights with their factor included, without the shared expert) for 1, 2 and 4 Sparks. N Sparks
all compute every chosen expert, each on its own adjacent N-th of the inner width.

NVFP4 replies stop at LIMIT, so each rank's sum has its largest size, its 99.9th percentile
(from every SAMPLE-th row, to BF16 precision), and the share of values, and of rows with any
value, above LIMIT. The texts of the prefix check are not recorded; its official-geometry check
allows for router ties (forced_routes.py).

A run may be split over several starts (layers, prefix proof, logits). Before and after each one,
everything so far must belong together: ``same_runtime`` and ``recorded_layers``.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import layer_major
from families.glm54 import golden
from fidelity_windows import load_set

LIMIT, SAMPLE, SPARKS = 2688.0, 8, 4


def slices(width):
    if width % SPARKS:
        raise ValueError(f"inner width {width} does not divide by {SPARKS}")
    return [slice(i * width // SPARKS, (i + 1) * width // SPARKS) for i in range(SPARKS)]


class Tally:
    """Sizes of one rank's replies over all texts."""

    def __init__(self):
        self.largest, self.values, self.above, self.rows, self.rows_above, self.bins = 0.0, 0, 0, 0, 0, 0

    def add(self, reply):
        import torch
        size = reply.abs()
        over = size > LIMIT
        self.largest = max(self.largest, size.max().item())
        self.values, self.above = self.values + size.numel(), self.above + over.sum().item()
        self.rows, self.rows_above = self.rows + len(size), self.rows_above + over.any(-1).sum().item()
        # A BF16 number's bits ascend with its size, so they are the bins of a histogram.
        bits = size[::SAMPLE].to(torch.bfloat16).reshape(-1).view(torch.int16).long()
        self.bins = self.bins + torch.bincount(bits, minlength=2 ** 15)

    def result(self):
        import torch
        counts = self.bins.cumsum(0)
        at = torch.searchsorted(counts, (counts[-1] * 0.999).ceil().long()).to(torch.int16)
        return {"max": self.largest, "p999": at.reshape(1).view(torch.bfloat16).item(),
                "share_above": self.above / self.values, "share_of_rows_above": self.rows_above / self.rows}


class Replies:
    def __init__(self, family, out):
        self.family, self.out, self.index = family, out, None

    @contextmanager
    def observe(self, module, index):
        """Around one text's forward through one logical layer."""
        experts = getattr(module[0].mlp, "experts", None)
        if experts is None:
            yield None
            return
        if index != self.index:
            self.index, self.texts, self.tallies = index, 0, {n: [Tally() for _ in range(n)] for n in (1, 2, 4)}
        handles = [experts.register_forward_pre_hook(self.begin), experts.register_forward_hook(self.end)]
        self.linear = None
        try:
            yield None
        finally:
            for handle in handles:
                handle.remove()
            self.restore()
        self.texts += 1
        step = self.family.steps[index]
        # After every text; the layer's last one makes it complete.
        layer_major.atomic_json(self.out / f"layer{index:03d}.json", {
            "logical": index, "physical": step.physical, "cycle": step.cycle, "texts": self.texts,
            "rows": self.tallies[1][0].rows, "limit": LIMIT,
            "sparks": {str(n): [t.result() for t in ranks] for n, ranks in self.tallies.items()}})

    def begin(self, experts, args):
        """The official code runs unchanged; each of its down projections is also done in slices."""
        import torch
        import torch.nn.functional as F
        x, chosen, weights = args
        down, self.linear = experts.down_proj, F.linear
        official, plain, parts = F.linear, torch._C._nn.linear, slices(down.shape[-1])
        first, stride = down.data_ptr(), down[0].numel() * down.element_size()
        self.parts = x.new_zeros((SPARKS, *x.shape))

        def linear(value, weight, bias=None):
            result = official(value, weight, bias)
            expert, rest = divmod(weight.data_ptr() - first, stride)
            if 0 <= expert < len(down) and rest == 0:
                rank, token = torch.where((chosen == expert).T)  # the official order of this expert's rows
                share = weights[token, rank, None]
                for part, at in zip(self.parts, parts, strict=True):
                    part.index_add_(0, token, plain(value[:, at], weight[:, at]) * share)
            return result
        F.linear = linear

    def restore(self):
        import torch.nn.functional as F
        if self.linear is not None:
            F.linear, self.linear = self.linear, None

    def end(self, _experts, _args, whole):
        self.restore()
        parts, self.parts = self.parts, None
        if not (parts.sum(0) - whole).norm() <= 1e-4 * whole.norm():
            raise ValueError(f"layer {self.index}: the slices do not add up to the experts' sum")
        for ranks in self.tallies.values():
            for rank, tally in enumerate(ranks):
                width = SPARKS // len(ranks)
                tally.add(whole if len(ranks) == 1 else parts[rank * width:(rank + 1) * width].sum(0))


RUNTIME = ("image_sha256", "torch", "transformers", "compute_capability", "arithmetic")


def state(out):
    """The committed state beside an output folder, as the runner keeps it."""
    path = out.parent / f"{out.name}-layer-state" / "latest.json"
    return json.loads(path.read_bytes()) if path.exists() else None


def runtime(family):
    import torch
    import transformers
    cuda = layer_major.DEVICE == "cuda"
    image = os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256", "")
    if cuda and not image:
        raise ValueError("a reference on a card must know its image: CUTEAFD_REFERENCE_IMAGE_SHA256")
    return {"image_sha256": image, "torch": torch.__version__, "transformers": transformers.__version__,
            "compute_capability": list(torch.cuda.get_device_capability()) if cuda else [], "arithmetic": family.configure()}


def same_runtime(out, family):
    """This process, the panel's layers and the prefix proof ran on the same image, versions and card type.

    The runner compares the panel's state with the process, but takes over a finished proof by its
    set, source and digest alone. The proof's own layer state says where it was computed.
    """
    found = {"this process": runtime(family)}
    panel, marker = state(out), out / "qualified-gate.json"
    if panel is not None:
        found["the panel's layers"] = panel["binding"]
    if marker.exists():
        gate = json.loads(marker.read_bytes())["gate"]
        proof = state(out / gate)
        if proof is None or proof["layer"] != family.layers - 1:
            raise ValueError(f"the prefix proof {gate} lacks the state of its last layer")
        found["the prefix proof"] = proof["binding"]
    for name in RUNTIME:
        values = {who: binding.get(name) for who, binding in found.items()}
        if any(value != values["this process"] for value in values.values()):
            raise ValueError(f"mixed runtimes, {name}: {values}")
    return {who: {name: binding[name] for name in RUNTIME} for who, binding in found.items()}


def recorded_layers(out, family, manifest):
    """Every committed layer with experts has the replies of all rows of all texts."""
    panel = state(out)
    texts = manifest["windows"]
    wanted = {"texts": len(texts), "rows": sum(len(w["tokens"]) for w in texts), "limit": LIMIT}
    done = [i for i in range(panel["layer"] + 1 if panel else 0)
            if family.steps[i].physical >= family.config.first_k_dense_replace]
    for index in done:
        path = out / "replies" / f"layer{index:03d}.json"
        found = json.loads(path.read_bytes()) if path.exists() else {}
        if {k: found.get(k) for k in wanted} != wanted or found.get("logical") != index:
            raise ValueError(f"logical layer {index} is committed without the replies of all texts: {path}")
    return done


def recording(run):
    from families.glm54.forced_routes import ForcedRoutes  # which itself needs check_layers, and that this module

    def recorded(a, family, **options):
        def observe(_module, _index):
            return nullcontext(None)
        panel = not getattr(a, "_prefix_probe", False)  # the prefix check runs inside the panel's run
        if panel:
            manifest = load_set(a.windows)
            same_runtime(a.out, family)
            recorded_layers(a.out, family, manifest)
            (a.out / "replies").mkdir(parents=True, exist_ok=True)
            observe = Replies(family, a.out / "replies").observe
        # The runner starts the prefix check by its own name: it must come through here too.
        previous = family.observe, layer_major.run
        family.observe, layer_major.run = observe, recorded
        try:
            with nullcontext() if panel else ForcedRoutes(family).installed():
                result = run(a, family, **options)
        finally:
            family.observe, layer_major.run = previous
        if panel:
            layer_major.atomic_json(a.out / "replies" / "index.json", {
                "layers": recorded_layers(a.out, family, manifest), "runtimes": same_runtime(a.out, family)})
        return result
    return recorded


def main():
    layer_major.run = recording(layer_major.run)
    golden.main()


if __name__ == "__main__":
    main()
