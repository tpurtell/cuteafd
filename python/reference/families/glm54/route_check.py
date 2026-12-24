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
from families.glm54.check_layers import allowed, bits, tipped
from families.glm54.forced_routes import INPUT, changed, execute, gaps_apart, overall, row_errors, state_read
from families.glm54.golden import Family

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


def run(family, module, index, hidden, carry, arm, chosen=None):
    """One layer in one version."""
    with family.geometry() if arm == "ours" else family.official_geometry():
        precision(f"layer {index}, {arm}")
        return execute(family, module, index, hidden, carry, chosen)


def take_apart(family, module, index, inputs, results, entries, first_pass):
    """The first difference: both codes on both inputs, the state they read, and the looped layer's first pass."""
    step, (mine, theirs) = family.steps[index], (inputs["ours"], inputs["official"])
    crossed = {(code, data): run(family, module, index, *inputs[data], code)[2]
               for code in ("ours", "official") for data in ("ours", "official")}
    errors = row_errors(mine[0], theirs[0])
    for entry in entries:
        row = entry["row"]
        gaps_apart(entry, crossed, errors)
        if step.cycle and entry["what"] == "experts":
            before = first_pass[step.physical]
            pairs = [(a, b) for a, *_ in entry["lost"] for b, *_ in entry["gained"]]
            entry["first_pass"] = {
                "layer": before["layer"], "output_error": before["errors"][row].item(),
                "same_experts": bool((before["chosen"][0][row] == before["chosen"][1][row]).all()),
                **{f"gap_{arm}": [(scores[row, a].double() - scores[row, b].double()).item() for a, b in pairs]
                   for arm, scores in zip(("ours", "official"), before["scores"], strict=True)}}
    return {"layer": index, "physical": step.physical, "cycle": step.cycle, "entries": entries,
            "input_all_rows": overall(mine[0], theirs[0]), "state_read": state_read(step, mine[1], theirs[1])}


def verdict(first, layers, forced):
    """The first difference counts as a proven tie only if all of this holds; anything else is a fault until explained.

    It says nothing about later exchanges; the proof itself judges every one (forced_routes.py).
    """
    if first is None:
        return {"proven": False, "reason": "ours and official never chose differently"}
    rules = {
        "inputs agree": first["input_all_rows"] <= INPUT and all(e["input_error"] <= INPUT for e in first["entries"]),
        "same state read": all(found["agrees"] for found in first["state_read"].values()),
        "each choice follows its scores": all(e["ours_follows"] and e["theirs_follows"] and e["lost_as_gained"]
                                              for e in first["entries"]),
        "gap within what the input moved": all(
            None not in (pair["gap"], pair["moved_by_input"]) and pair["gap"] <= pair["moved_by_input"]
            for e in first["entries"] for pair in e["each_pair"]),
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
    # Later exchanges, and whether this run repeated the proof's bits, are reported above and judged by no rule here.
    print("FIRST DIFFERENCE: " + ("TIE PROVEN" if result["verdict"]["proven"] else "NOT PROVEN, a fault until explained"),
          flush=True)


if __name__ == "__main__":
    main()
