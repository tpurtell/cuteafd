"""Assemble an MC package from a finished one and other routed experts (#751, research).

    python3 quantization/assemble_experts.py --template PKG --experts PKG --shards PKG --bits K --code NAME --output DIR

Every file of ``--template`` is copied byte for byte except its README, its expert shards and the metadata that names the experts'
width, code and files. The routed experts come from ``--experts`` (any package or plain package holding
``<expert>.trellis`` and its companions); every other tensor of the template's expert shards (the native MTP experts) is
the template's. ``--shards`` is a finished package whose expert shards fix which module lies in which file. ``--code``
is the storage code name of a FITQ expert. The core never depends on the experts' code: calibration runs on the original
model, so a package's cores are those of any package of its codebook from the same pass.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/lib"))
import mc_manifest  # noqa: E402

EXPERT = re.compile(r"(model\..*\.mlp\.experts\.\d+\.(?:gate|up|down)_proj)\.([a-z0-9_]+)$")
VIEWS = ("", ".k8", ".k6")


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def header(path):
    with path.open("rb") as file:
        size = struct.unpack("<Q", file.read(8))[0]
        return json.loads(file.read(size)), 8 + size


class Tensors:
    """Tensors of one package by name."""

    def __init__(self, root):
        self.root = root
        self.map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers, self.files = {}, {}

    def spec(self, name):
        shard = self.map[name]
        if shard not in self.headers:
            self.headers[shard], self.files[shard] = header(self.root / shard), (self.root / shard).open("rb")
        return self.headers[shard][0][name]

    def read(self, name):
        spec, shard = self.spec(name), self.map[name]
        begin, end = spec["data_offsets"]
        self.files[shard].seek(self.headers[shard][1] + begin)
        data = self.files[shard].read(end - begin)
        if len(data) != end - begin:
            raise ValueError(f"short read of {name}")
        return data


def write_shard(path, names, home):
    head, cursor = {"__metadata__": {"format": "pt"}}, 0
    for name in names:
        spec = home(name).spec(name)
        size = spec["data_offsets"][1] - spec["data_offsets"][0]
        head[name] = dict(dtype=spec["dtype"], shape=spec["shape"], data_offsets=[cursor, cursor + size])
        cursor += size
    text = json.dumps(head, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with path.open("xb") as file:
        file.write(struct.pack("<Q", len(text)) + text)
        for name in names:
            file.write(home(name).read(name))
    return cursor


def assemble(template, experts, shards, bits, code, output, provenance=None):
    old, new = Tensors(template), Tensors(experts)
    layout = Tensors(shards).map
    old_shards = sorted({shard for shard in old.map.values() if shard.startswith("experts-")})
    files = {}                                   # in the template's tensor order
    for shard in old_shards:
        for name in header(template / shard)[0]:
            if name != "__metadata__":
                module = name.rpartition(".")[0]     # the codebooks' companion tensors have other names
                files.setdefault(layout.get(name) or layout[module + ".trellis"], []).append(name)
    skip = {*old_shards, "README.md", "cuteafd-mc.json", "per-module-errors.csv",
            *(f"{stem}{view}.json" for view in VIEWS for stem in ("config", "quantize_config")),
            *(f"model{view}.safetensors.index.json" for view in VIEWS)}
    output.mkdir(parents=True)
    for source in sorted(template.rglob("*")):
        relative = source.relative_to(template)
        if source.is_file() and str(relative) not in skip:
            (output / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, output / relative)
    moved = lambda name: new if EXPERT.match(name) else old
    size = sum(write_shard(output / shard, names, moved) for shard, names in sorted(files.items()))
    size -= sum(old.spec(name)["data_offsets"][1] - old.spec(name)["data_offsets"][0]
                for names in files.values() for name in names)
    placed = {name: shard for shard, names in files.items() for name in names}

    hashes, maps = {}, {}
    def put(name, document):
        data = canonical(document)
        (output / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    load = lambda name: json.loads((template / name).read_text())
    for view in VIEWS:
        config = load(f"config{view}.json")
        config["quantization_config"]["bits"] = bits
        if "quantization_config" in config.get("text_config", {}):
            config["text_config"]["quantization_config"]["bits"] = bits
        put(f"config{view}.json", config)
        index = load(f"model{view}.safetensors.index.json")
        index["metadata"]["total_size"] += size
        index["weight_map"].update({name: shard for name, shard in placed.items() if name in index["weight_map"]})
        maps[view] = index["weight_map"]
        put(f"model{view}.safetensors.index.json", index)
        quantize = load(f"quantize_config{view}.json")
        quantize["bits"] = bits
        quantize["meta"]["provenance"]["expert_bits"] = bits
        if provenance is not None:
            quantize["meta"]["provenance"] = {**quantize["meta"]["provenance"], **provenance}
        for module, entry in quantize["tensor_storage"].items():
            if EXPERT.match(module + ".trellis"):
                entry["bits_per_weight"] = bits
                if "codebook" in entry:
                    entry["codebook"] = code
                for name, stored in entry["stored_tensors"].items():
                    stored["shape"] = new.spec(name)["shape"]
        put(f"quantize_config{view}.json", quantize)
    manifest, shared = load("cuteafd-mc.json"), set()
    for variant in manifest["variants"]:
        view = {"original": "", "k8-compact": ".k8", "k6-compact": ".k6"}[variant["name"]]
        variant["metadata_sha256"] = {name: hashes[name] for name in variant["metadata_sha256"]}
        digest = mc_manifest.shared_inventory_digest(maps[view], variant["core_tensors"])
        variant["fingerprint"] = mc_manifest.view_fingerprint(variant["name"], digest, variant["metadata_sha256"])
        shared.add(digest)
    manifest["shared_inventory_sha256"], = shared
    (output / "cuteafd-mc.json").write_bytes(canonical(manifest))

    rows = {}
    for root, wanted in ((template, False), (experts, True)):
        with (root / "per-module-errors.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                if bool(EXPERT.match(row["module"] + ".trellis")) == wanted:
                    rows[row["module"], row["bits"]] = row
    fields = ("module", "bits", *sorted(set().union(*(row.keys() for row in rows.values())) - {"module", "bits"}))
    text = io.StringIO(newline="")
    table = csv.DictWriter(text, fields)
    table.writeheader()
    table.writerows(rows.values())
    (output / "per-module-errors.csv").write_text(text.getvalue(), newline="")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("template", "experts", "shards", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bits", type=int, required=True)
    parser.add_argument("--code")
    parser.add_argument("--note", help="recorded in the package's provenance")
    args = parser.parse_args()
    note = None if args.note is None else {"experts_assembled": args.note, "experts_code": args.code}
    assemble(args.template, args.experts, args.shards, args.bits, args.code, args.output, note)


if __name__ == "__main__":
    main()
