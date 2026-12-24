#!/usr/bin/env python3
"""Why did the official-geometry check fail: one tipped choice, or a fault?

Takes the short text of a failed prefix proof (its ``input.json``) through all layers three times:

* ``ours``: our tiles, as in the reference;
* ``official``: transformers' own untiled code, choosing freely. These two are the failed check;
* ``forced``: that same untiled code, but in every layer with the experts ``ours`` chose. Their
  weights still come from its own scores. What it would have chosen itself is recorded.

Reported per layer: how many tokens chose other experts or other earlier tokens, and how far apart
the scores of the exchanged candidates were. The first difference between ``ours`` and ``official``
is taken apart: the same layer again with both codes on both inputs, and the first pass of a looped
layer at the same token. ``verdict`` holds the rule, fixed before the run on the real weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import layer_major
from families.glm54 import model
from families.glm54.check_layers import Choices, a_topk, allowed, bits, stable_topk, tipped
from families.glm54.golden import Family

INPUT = 1e-5  # relative difference of the inputs at the first difference: over all rows, and of that token
LIMITS = {"top1": .99, "kl": 1e-4, "relative_logit_l2": .01}  # those of layer_major.official_check
ARMS = ("ours", "official", "forced")


def precision(where):
    """F32 must really be in force: read it where the arithmetic runs."""
    import torch
    found = {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
             "matmul_precision": torch.get_float32_matmul_precision(), "autocast": torch.is_autocast_enabled()}
    if found != {"matmul_tf32": False, "cudnn_tf32": False, "matmul_precision": "highest", "autocast": False}:
        raise ValueError(f"{where} does not compute in F32: {found}")
    return found


def product_error(device):
    """A product of the router's shape against F64; TF32 would show about 3e-4."""
    import torch
    make = torch.Generator().manual_seed(1)
    a, b = (torch.randn(128, 6144, generator=make), torch.randn(6144, 288, generator=make))
    exact = a.double() @ b.double()
    return (((a.to(device) @ b.to(device)).double().cpu() - exact).norm() / exact.norm()).item()


def force(gate, chosen):
    """The router keeps its scores and weighs them by the official formula, for these experts."""
    def weigh(_gate, _args, output):
        logits, _, own = output
        if own.shape != chosen.shape:
            raise ValueError("forced experts have another shape")
        scores = logits.float().sigmoid().gather(1, chosen)
        scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, (scores * gate.routed_scaling_factor).float(), chosen
    return gate.register_forward_hook(weigh)


def run(family, module, index, hidden, carry, arm, chosen=None):
    """One layer in one version: its output, all live state, what it chose, and the experts' ids."""
    step, gate, ids = family.steps[index], getattr(module[0].mlp, "gate", None), []
    reads = {k: v for k, v in carry.items() if k in family.carry_reads(index)}
    with family.geometry() if arm == "ours" else family.official_geometry():
        precision(f"layer {index}, {arm}")
        with Choices(module) as choices:
            keep = gate.register_forward_hook(lambda _g, _a, out: ids.append(out[2])) if gate is not None else None
            forcing = force(gate, chosen) if chosen is not None else None
            try:
                output, written = model.step_forward(family.reference, family.config, step, module, family.rotary,
                                                     hidden, reads)
            finally:
                for handle in (keep, forcing):
                    if handle is not None:
                        handle.remove()
        if step.selects:
            choices.selected(written[f"topk{step.selector}"], family.config.index_topk)
    if output.dtype != hidden.dtype or str(output.dtype) != "torch.float32":
        raise ValueError(f"layer {index}, {arm}: output is {output.dtype}")
    names = model.live_after(family.steps, index)
    return output, {name: written.get(name, carry.get(name)) for name in names}, choices, ids[0] if ids else None


def row_errors(a, b):
    a, b = a[0].double(), b[0].double()
    return (a - b).norm(dim=-1) / b.norm(dim=-1)


def overall(a, b):
    a, b = a[0].double(), b[0].double()
    return ((a - b).norm() / b.norm()).item()


def changed(mine, theirs):
    """Per kind of choice: the tokens that chose differently and, in our scores, the widest gap exchanged there."""
    import torch
    result = {}
    for what, (scores, chosen, slots) in mine.made.items():
        others, other, _ = theirs.made[what]
        lost, gained = chosen & ~other, other & ~chosen
        rows = (lost | gained).any(-1)

        def gap(values, ahead, behind):
            values = values.double()
            wide = values.masked_fill(~ahead, -torch.inf).amax(-1) - values.masked_fill(~behind, torch.inf).amin(-1)
            return torch.nan_to_num(wide[rows], posinf=1e30, neginf=-1e30)
        ours, official = gap(scores, lost, gained), gap(others, gained, lost)
        visible = scores.isfinite() & others.isfinite()
        result[what] = {
            "tokens": int(rows.sum()), "first": rows.nonzero()[:8, 0].tolist(),
            "most_exchanged": int(lost.sum(-1).max()),
            "gap_ours": [ours.min().item(), ours.median().item(), ours.max().item()] if len(ours) else None,
            "gap_other": [official.min().item(), official.median().item(), official.max().item()] if len(official) else None,
            "scores_moved_at_most": (scores.double() - others.double())[visible].abs().max().item(),
            "ours_follows": bool(torch.equal(chosen, stable_topk(scores, slots))),
            "other_follows": bool(a_topk(others, other, slots)[0].all()) if what == "experts"
            else bool(torch.equal(other, stable_topk(others, slots)))}
    return result


def pair_gap(choices, what, row, lost, gained):
    """How far the exchanged candidates are apart: positive while the one ``ours`` chose is ahead."""
    scores = choices.made[what][0][row].double()
    return [(scores[a] - scores[b]).item() for a in lost for b in gained]


def earlier(ids):
    """A selection as the tokens each row sees; how it fills up rows with fewer earlier tokens does not matter."""
    import torch
    rows = ids.shape[1]
    return torch.zeros((rows, rows), dtype=torch.bool, device=ids.device).scatter_(1, ids[0].long(), True).tril()


def take_apart(family, module, index, inputs, results, entries, first_pass):
    """The first difference: both codes on both inputs, the state they read, and the looped layer's first pass."""
    import torch
    step = family.steps[index]
    found = {"layer": index, "physical": step.physical, "cycle": step.cycle, "entries": entries}
    crossed = {(code, data): run(family, module, index, *inputs[data], code)[2]
               for code in ("ours", "official") for data in ("ours", "official")}
    errors = row_errors(inputs["ours"][0], inputs["official"][0])
    found["input_all_rows"] = overall(inputs["ours"][0], inputs["official"][0])
    read = {name: [inputs[arm][1][name] for arm in ("ours", "official")] for name in step.reads()}
    found["state_read"] = {name: {"same_tokens": torch.equal(*(earlier(ids) for ids in pair))} if name.startswith("topk")
                           else {"error": overall(*pair)} for name, pair in read.items()}
    for entry in entries:
        row, what = entry["row"], entry["what"]
        lost, gained = [k for k, *_ in entry["lost"]], [k for k, *_ in entry["gained"]]
        gaps = {f"{code} code, {data} input": pair_gap(c, what, row, lost, gained) for (code, data), c in crossed.items()}
        entry["gaps"] = gaps
        entry["input_error"] = errors[row].item()
        entry["gap"] = max(map(abs, gaps["ours code, ours input"] + gaps["official code, official input"]))
        entry["moved_by_input"] = max(abs(a - b) for code in ("ours", "official") for a, b in zip(
            gaps[f"{code} code, ours input"], gaps[f"{code} code, official input"], strict=True))
        entry["moved_by_code"] = max(abs(a - b) for data in ("ours", "official") for a, b in zip(
            gaps[f"ours code, {data} input"], gaps[f"official code, {data} input"], strict=True))
        scores = [c.made[what][0][row].double() for c in (results["ours"][2], results["official"][2])]
        visible = scores[0].isfinite() & scores[1].isfinite()
        entry["row_scores_moved_at_most"] = (scores[0] - scores[1])[visible].abs().max().item()
        if step.cycle and what == "experts":
            scores = [s[row].double() for s in first_pass[step.physical]["scores"]]
            entry["first_pass"] = {
                "layer": first_pass[step.physical]["layer"], "output_error": first_pass[step.physical]["errors"][row].item(),
                "same_experts": bool((first_pass[step.physical]["chosen"][0][row]
                                      == first_pass[step.physical]["chosen"][1][row]).all()),
                "gap_ours": [(scores[0][a] - scores[0][b]).item() for a in lost for b in gained],
                "gap_official": [(scores[1][a] - scores[1][b]).item() for a in lost for b in gained]}
    return found


def verdict(first, layers, forced):
    """A tipped choice counts as proven only if all of this holds; anything else is a fault until explained."""
    if first is None:
        return {"proven": False, "reason": "ours and official never chose differently"}
    rules = {
        "inputs agree": first["input_all_rows"] <= INPUT and all(e["input_error"] <= INPUT for e in first["entries"]),
        "same state read": all(v["same_tokens"] if "same_tokens" in v else v["error"] <= INPUT for v in first["state_read"].values()),
        "each choice follows its scores": all(e["ours_follows"] and e["theirs_follows"] and e["lost_as_gained"]
                                              for e in first["entries"]),
        "gap within what the input moved": all(e["gap"] <= e["moved_by_input"] for e in first["entries"]),
        "forced agrees to the logits": (forced["top1"] >= LIMITS["top1"] and forced["kl"] <= LIMITS["kl"]
                                        and forced["relative_logit_l2"] <= LIMITS["relative_logit_l2"]),
        "forced reads our selection": all(layer["forced"].get("selection", {"tokens": 0})["tokens"] == 0 for layer in layers)}
    return {"proven": all(rules.values()), "rules": rules}


def check(family, tokens, stored=None):
    import torch
    device = family.device
    hidden = family.embed(tokens)
    family.release_outer()
    states = {arm: (hidden, {}) for arm in ARMS}
    layers, first, first_pass = [], None, {}
    for index, step in enumerate(family.steps):
        started = time.monotonic()
        family.check_layer(index)
        module = family.load_layer(index)
        results = {"ours": run(family, module, index, *states["ours"], "ours")}
        results["official"] = run(family, module, index, *states["official"], "official")
        results["forced"] = run(family, module, index, *states["forced"], "forced", results["ours"][3])
        layer = {"layer": index, "physical": step.physical, "cycle": step.cycle}
        for arm in ("official", "forced"):
            errors = row_errors(results["ours"][0], results[arm][0])
            layer[arm] = {"error": overall(results["ours"][0], results[arm][0]), "worst_token": errors.max().item(),
                          "worst_at": int(errors.argmax()), **changed(results["ours"][2], results[arm][2])}
        if step.cycle == 0 and results["ours"][3] is not None:
            made = [results[arm][2].made["experts"] for arm in ("ours", "official")]
            first_pass[step.physical] = {"layer": index, "scores": [m[0].cpu() for m in made],
                                         "chosen": [m[1].cpu() for m in made],
                                         "errors": row_errors(results["ours"][0], results["official"][0]).cpu()}
        if first is None:
            _, entries = tipped(results["ours"][2], results["official"][2])
            if entries:
                first = take_apart(family, module, index, states, results, entries, first_pass)
        # The forced version's own wishes, one by one: few, or something else is wrong.
        _, wishes = tipped(results["ours"][2], results["forced"][2])
        layer["forced_wishes"] = {"all": len(wishes), "no_close_call": sum(not allowed(w) for w in wishes), "some": wishes[:16]}
        states = {arm: results[arm][:2] for arm in ARMS}
        family.release_layer(module)
        del module, results
        if device.type == "cuda":
            torch.cuda.empty_cache()
        layer["seconds"] = time.monotonic() - started
        layers.append(layer)
        yield {"layer": layer, "first": first}
    family.load_final()
    logits = {arm: (family.final if arm == "ours" else family.official_final)(states[arm][0][0, :-1]).float().cpu().numpy()
              for arm in ARMS}
    family.release_final()
    compared = {arm: layer_major.logit_comparison(logits[arm], logits["ours"]) for arm in ("official", "forced")}
    targets = torch.tensor(tokens[1:])
    result = {"tokens": len(tokens), "limits": LIMITS, "input_limit": INPUT, "compared_with_ours": compared,
              "nll": {arm: torch.nn.functional.cross_entropy(torch.from_numpy(v).double(), targets).item()
                      for arm, v in logits.items()},
              "first": first, "verdict": verdict(first, layers, compared["forced"])}
    if stored is not None:
        result["same_bits_as_the_failed_proof"] = {
            arm: bits(states[arm][0].cpu(), stored[name]) for arm, name in (("ours", "adapted_short"), ("official", "official_short"))}
    yield {"result": result}


def stored_states(folder):
    """The last hidden states the failed proof kept: this run must reach the same bits."""
    import numpy as np
    import torch
    root = folder.with_name(folder.name + "-layer-state")
    windows = json.loads((root / "latest.json").read_bytes())["windows"]
    return {name: torch.from_numpy(np.fromfile(root / windows[name]["hidden"]["path"], windows[name]["hidden"]["dtype"])
                                   .reshape(windows[name]["hidden"]["shape"])) for name in ("official_short", "adapted_short")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--proof", type=Path, required=True, help="the failed proof's folder, prefix-gate-*")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpu-memory-gib", type=float, default=76)
    args = parser.parse_args()
    import torch
    model.verify_snapshot_pins(args.snapshot)
    if args.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gib * 2 ** 30 / total))
    family = Family(args.snapshot, args.device)
    layer_major.DEVICE = args.device
    print("arithmetic", json.dumps(family.configure()), json.dumps(precision("the start")),
          f"product against F64 {product_error(args.device):.2e}", flush=True)
    stored = stored_states(args.proof)
    source = json.loads((args.proof / "input.json").read_bytes())["windows"][0]
    tokens = source["tokens"][:stored["adapted_short"].shape[1]]
    args.out.mkdir(parents=True, exist_ok=True)
    layers, first = [], None
    with torch.inference_mode():
        for row in check(family, tokens, stored):
            if "layer" in row:
                layers.append(row["layer"])
                if first is None and row["first"] is not None:
                    first = row["first"]
                    print("FIRST", json.dumps(first), flush=True)
                show = {k: row["layer"][k] for k in ("official", "forced")}
                print(f"layer {row['layer']['layer'] + 1}/{family.layers} {row['layer']['seconds']:.1f}s", " ".join(
                    f"{arm}: {v['error']:.1e} worst {v['worst_token']:.1e}@{v['worst_at']}" + "".join(
                        f" {what} {v[what]['tokens']}" for what in ("experts", "selection") if what in v)
                    for arm, v in show.items()), flush=True)
                print("LAYER", json.dumps(row["layer"]), flush=True)
                layer_major.atomic_json(args.out / "layers.json", {"layers": layers, "first": first})
            else:
                result = row["result"]
    result["arithmetic_after"] = precision("the end")
    layer_major.atomic_json(args.out / "result.json", result)
    print("RESULT", json.dumps(result), flush=True)
    print("TIE PROVEN" if result["verdict"]["proven"] else "NOT PROVEN: a fault until explained", flush=True)


if __name__ == "__main__":
    main()
