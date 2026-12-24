"""Time, memory and disk of a few GLM-5.4 layers, and what they mean for all 106.

Only measures; the arithmetic and its pins are in golden.py and model.py. The pilot's layers
stay valid for the full run. The loop probe runs the first looped layer in both passes, the
second one on the first one's real keys and selection, but starting from the embedding, so its
state is never part of a golden.

Run as a program, it checks the pilot against transformers' own untiled layers on the same
weights: ``subset`` writes a text set with the tapped texts only, and ``compare`` gives the
difference of two runs' taps for every layer both have.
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
from families.glm54.golden import Family

GB = 1e9


def available_bytes():
    with open("/proc/meminfo") as stream:
        return next(int(line.split()[1]) * 1024 for line in stream if line.startswith("MemAvailable:"))


def tree_bytes(*roots):
    return sum(p.stat().st_size for root in roots if root.exists() for p in root.rglob("*") if p.is_file())


class Measured(Family):
    def __init__(self, snapshot, device, out, *, loop_probe=False):
        super().__init__(snapshot, device)
        self.logical = list(range(self.layers))
        if loop_probe:
            first = [i for i, step in enumerate(self.steps) if step.first]
            # In the release that layer selects for itself; otherwise its selector has to run too.
            self.logical = sorted({self.steps[first[0]].selector, *first})
            self.steps = [self.steps[i] for i in self.logical]
            self.layers = len(self.steps)
        self.out, self.path = out, out / "measurements.json"
        self.rows = json.loads(self.path.read_bytes()) if self.path.exists() else {}

    def synchronize(self):
        if self.device.type == "cuda":
            import torch
            torch.cuda.synchronize()

    def load_layer(self, index):
        if self.device.type == "cuda":
            import torch
            torch.cuda.reset_peak_memory_stats()
        self.index, self.compute, self.available = index, 0.0, available_bytes()
        return super().load_layer(index)

    def forward(self, module, index, hidden, carry):
        self.synchronize()
        started = time.monotonic()
        result = super().forward(module, index, hidden, carry)
        self.synchronize()
        self.compute += time.monotonic() - started
        self.available = min(self.available, available_bytes())
        return result

    def release_layer(self, module):
        import torch
        cuda = self.device.type == "cuda"
        self.rows[str(self.index)] = {
            "compute_seconds": self.compute, "host_available_bytes": self.available,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else 0,
            "disk_bytes": tree_bytes(self.out, self.out.parent / (self.out.name + "-layer-state"))}
        layer_major.atomic_json(self.path, self.rows)
        super().release_layer(module)


def report(family, seconds):
    """One row per layer. Whatever is neither reading, loading nor computing is saving and loading state."""
    rows = []
    for entry in seconds:
        step, measured = family.steps[entry["layer"]], family.rows.get(str(entry["layer"]))
        if measured is None:  # stopped between the layer's commit and its measurement
            continue
        rows.append({
            "logical": family.logical[entry["layer"]], "physical": step.physical, "kind": kind(family.config, step),
            "seconds": entry["seconds"], "read": entry["read_seconds"],
            "convert": entry["load_seconds"] - entry["read_seconds"], "compute": measured["compute_seconds"],
            "state": entry["seconds"] - entry["load_seconds"] - measured["compute_seconds"],
            "read_bytes": entry["read_bytes"], **{k: v for k, v in measured.items() if k != "compute_seconds"}})
    return rows


def kind(config, step):
    if step.physical < config.first_k_dense_replace:
        return "dense"
    if step.cycle:
        return "second pass"
    return "experts, own selection" if step.selects else "experts"


def state_peak(family, lengths):
    """The most the layer state holds while a layer is being written, calculated for all layers."""
    config = family.config

    def size(names):
        width = {"kv": config.kv_lora_rank + config.qk_rope_head_dim, "topk": None}
        total = 0
        for name in names:
            columns = next((v for k, v in width.items() if name.startswith(k)), config.hidden_size)
            total += sum(4 * n * (columns or min(n, config.index_topk)) for n in lengths)
        return total
    held = [size(["hidden", *model.live_after(family.steps, i)]) for i in range(len(family.steps))]
    written = [size(["hidden", *step.writes()]) for step in family.steps]
    return max(a + b for a, b in zip(held, written[1:]))


def estimate(rows, steps, config):
    """Seconds for one pass over all layers: every layer takes the mean of the measured layers of its kind."""
    kinds = {}
    for row in rows:
        kinds.setdefault(row["kind"], []).append(row)
    missing = {kind(config, step) for step in steps} - set(kinds)
    if missing:
        raise ValueError(f"no measured layer of kind {sorted(missing)}")
    total = dict.fromkeys(("seconds", "read", "convert", "compute", "state", "read_bytes"), 0.0)
    for step in steps:
        measured = kinds[kind(config, step)]
        for name in total:
            total[name] += sum(row[name] for row in measured) / len(measured)
    return total


def show(rows):
    print(f"{'logical':>7} {'phys':>4}  {'kind':<22} {'total s':>8} {'read':>7} {'convert':>7} {'compute':>8} {'state':>7} "
          f"{'GB/s':>5} {'peak GiB':>8} {'reserved':>8} {'host free':>9} {'disk GB':>8}")
    for r in rows:
        print(f"{r['logical']:>7} {r['physical']:>4}  {r['kind']:<22} {r['seconds']:>8.1f} {r['read']:>7.1f} "
              f"{r['convert']:>7.1f} {r['compute']:>8.1f} {r['state']:>7.1f} {r['read_bytes'] / GB / max(r['read'], 1e-9):>5.2f} "
              f"{r['peak_allocated_bytes'] / 2**30:>8.1f} {r['peak_reserved_bytes'] / 2**30:>8.1f} "
              f"{r['host_available_bytes'] / 2**30:>9.1f} {r['disk_bytes'] / GB:>8.1f}", flush=True)


def summarize(pilot, probe, family, lengths):
    """The figures the full run is decided on."""
    rows = pilot + probe
    show(rows)
    whole = estimate(rows, family.steps, family.config)
    # The prefix gate reads everything once more; its few short texts hardly compute.
    gate = whole["read"] + whole["convert"]
    result = {"panel_hours": whole["seconds"] / 3600, "of it reading": whole["read"] / 3600,
              "of it converting": whole["convert"] / 3600, "of it computing": whole["compute"] / 3600,
              "of it state": whole["state"] / 3600, "prefix_gate_hours_at_least": gate / 3600,
              "read_terabytes_per_pass": whole["read_bytes"] / 1e12,
              "peak_gib": max(r["peak_allocated_bytes"] for r in rows) / 2 ** 30,
              "state_peak_gb_calculated": state_peak(family, lengths) / GB}
    print(json.dumps(result, indent=1), flush=True)
    return result


def subset(windows, ids, path):
    from fidelity_windows import load_set, set_hash
    manifest = load_set(windows)
    manifest["windows"] = [w for w in manifest["windows"] if w["id"] in ids]
    manifest["quick_windows"] = [w["id"] for w in manifest["windows"]]
    if set(ids) != set(manifest["quick_windows"]):
        raise ValueError(f"unknown windows in {ids}")
    layer_major.atomic_json(path, {**manifest, "set_sha256": set_hash(manifest)})


def visible(ids):
    """[rows, rows] mask. A short row is filled up with its own position here, with masked later ones in transformers."""
    import numpy as np
    mask = np.zeros((len(ids), len(ids)), dtype=bool)
    np.put_along_axis(mask, ids.astype(np.int64), True, axis=1)
    return np.tril(mask)


def compare(tiled, official, config):
    """Per text and layer: norm(a - b) / norm(b) over all rows and of the worst row, and rows with another selection."""
    import numpy as np
    result = {}
    for path in sorted(official.glob("*/layer*.bin")):
        name = str(path.relative_to(official).with_suffix(""))
        a, b = (np.fromfile(root / path.relative_to(official), "<i4" if name.endswith("selection") else "<f4")
                for root in (tiled, official))
        if name.endswith("selection"):
            # One row per token, each with at most index_topk positions; n * min(n, k) entries in all.
            rows = round(len(b) ** 0.5) if len(b) <= config.index_topk ** 2 else len(b) // config.index_topk
            a, b = (visible(v.reshape(rows, -1)) for v in (a, b))
            result[name] = {"rows": rows, "rows_with_another_selection": int((a != b).any(-1).sum())}
        else:
            a, b = (v.reshape(-1, config.hidden_size).astype(np.float64) for v in (a, b))
            difference, size = np.linalg.norm(a - b, axis=-1), np.linalg.norm(b, axis=-1)
            result[name] = {"rows": len(b), "identical": bool((a == b).all()),
                            "error": float(np.linalg.norm(difference) / np.linalg.norm(size)),
                            "worst_row": float((difference / size).max())}
    if not result:
        raise ValueError(f"no taps in {official}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("subset")
    one.add_argument("windows", type=Path)
    one.add_argument("out", type=Path)
    one.add_argument("ids", nargs="+")
    two = commands.add_parser("compare")
    two.add_argument("snapshot", type=Path)
    two.add_argument("tiled", type=Path, help="output folder of the pilot")
    two.add_argument("official", type=Path, help="output folder of the same layers with --geometry official-full")
    args = parser.parse_args()
    if args.command == "subset":
        subset(args.windows, args.ids, args.out)
        return
    config = model.load_official(args.snapshot)[1].text_config
    result = compare(args.tiled / "taps", args.official / "taps", config)
    layer_major.atomic_json(args.official / "comparison.json", result)
    for name, row in result.items():
        print(name, json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
