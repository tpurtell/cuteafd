"""Stream Ergo's pinned native tensors and sealed EXL3 projections into the MC views."""
from pathlib import Path
import re
import struct

import mc_package as mc
from core_export import packed_specs
from inkling2.export import DirectMCWriter as BaseWriter, VIEWS, load_source_inventory
from . import recipe, transfer
from kimi_k3.uniform_k2.storage import atomic_json


SOURCE_ASSETS = ("LICENSE.md", "generation_config.json", "tokenizer_config.json",
                 "tokenizer.json", "tokenizer.model", "chat_template.jinja")


def projections(roles, expert_range=None):
    """Map source storage axes to the quantizer's logical (output, input) matrices."""
    core, experts = {}, {}
    for name, role in roles.items():
        if role.role == "native":
            continue
        rows, cols = role.shape[-2:]
        inputs, outputs = (rows, cols) if role.input_major else (cols, rows)
        geometry = dict(in_features=inputs, out_features=outputs, stored_out_features=outputs,
                        codebook="mul1")
        if role.role == "core":
            module = name.removesuffix(".weight")
            if mc.original_tensor_name("ergo", module) != name:
                raise ValueError(f"unrecognized Ergo native projection {name}")
            core[module] = dict(geometry, bits=8)
        elif role.role == "routed":
            stem, leaf = name.rsplit(".", 1)
            indices = range(role.shape[0]) if expert_range is None else expert_range
            for index in indices:
                experts[f"{stem}.experts.{index}.{leaf}"] = dict(geometry, bits=4)
        else:
            raise ValueError(f"unrecognized Ergo role {role.role} for {name}")
    return core, experts


def packed_inventory(modules, bits):
    return {name: spec for module, geometry in modules.items()
            for name, spec in packed_specs(module, dict(geometry, bits=bits)).items()}


def view_metadata(view, source_config, roles, core, experts, identity):
    index, _, quantize, bits = mc.mc_manifest.FILES[view]
    compact = view != "original"
    storage = {}
    for modules, width in ((experts, 4), (core if compact else {}, bits)):
        for module, geometry in modules.items():
            g = dict(geometry, bits=width)
            tensors = {name: dict(shape=shape, torch_dtype=mc.DTYPES[dtype])
                       for name, (dtype, shape) in packed_specs(module, g).items()}
            storage[module] = mc.tensor_storage_entry(g, tensors, side=1, mcg_multiplier=None,
                                                       mul1_multiplier=mc.MUL1)
    retained = {name: dict(dtype=role.dtype, shape=list(role.shape)) for name, role in roles.items()
                if role.role == "native" or (not compact and role.role == "core")}
    patterns = [r"^layers\.\d+\.feed_forward\.experts\.\d+\.(?:up_proj|down_proj)$"]
    if compact:
        patterns.extend("^" + re.escape(module) + "$" for module in sorted(core))
    config = dict(source_config, quantization_config=dict(quant_method="exl3", format="exl3",
                  per_module_metadata=f"{quantize}:tensor_storage"))
    metadata = dict(tensor_storage=storage, retained_native_tensors=retained, core_view=view,
                    upstream_activations="k8-compact", provenance=identity)
    quant, config = mc.gptqmodel_mc_view(config, metadata, bits=4, core_bits=bits if compact else None,
                                         module_include=patterns, codebook="mul1")
    for declaration in (quant, config["quantization_config"]):
        declaration["safetensors_index"] = index
    return config, quant


class Source:
    """A complete pinned header audit, reusable across bounded layer writers."""
    def __init__(self, snapshot):
        self.path = Path(snapshot).resolve()
        self.audit = recipe.audit(self.path)
        self.config = mc.load_json(self.path / "config.json")
        self.roles = recipe.tensor_roles()
        self.inventory = load_source_inventory(self.path,
            reviewed_payload_bytes=sum(self.audit["source_bytes_by_role"].values()),
            reviewed_tensor_count=self.audit["source_tensor_count"])

    def entries(self, roles, kind):
        return {name: (self.path / self.inventory["mapping"][name], name)
                for name, role in roles.items() if role.role == kind}

    def block(self, layer):
        if layer is None:
            return {n: role for n, role in self.roles.items() if not n.startswith("layers.")}
        if type(layer) is not int or not 0 <= layer < recipe.LAYERS:
            raise ValueError("invalid Ergo layer")
        prefix = f"layers.{layer}."
        return {n: role for n, role in self.roles.items() if n.startswith(prefix)}


def verify_packed_refs(expected, entries):
    """Check sealed encoder geometry and MUL1 before committing any final shard."""
    if expected.keys() != entries.keys():
        raise ValueError("incomplete Ergo packed group")
    headers = {}
    for name, (path, source_name, *extent) in entries.items():
        if len(extent) not in (0, 2):
            raise ValueError(f"invalid packed record extent for {name}")
        key = (path, *extent)
        if key not in headers:
            headers[key] = mc.read_header(path, offset=extent[0], length=extent[1]) if extent else mc.read_header(path)
        header, base = headers[key]
        tensor = header.get(source_name)
        if not tensor or (tensor["dtype"], tensor["shape"]) != expected[name]:
            raise ValueError(f"Ergo packed input geometry differs for {name}")
        if name.endswith(".mul1"):
            with Path(path).open("rb") as f:
                f.seek(base + tensor["data_offsets"][0])
                if f.read(4) != struct.pack("<I", mc.MUL1):
                    raise ValueError(f"Ergo packed input MUL1 marker differs for {name}")


class DirectMCWriter(BaseWriter):
    family = "ergo"
    prove_shared_source = True

    def __init__(self, output, snapshot, identity, **kwargs):
        self.header = snapshot if isinstance(snapshot, Source) else Source(snapshot)
        if (identity.get("codebook", "mul1") != "mul1"
                or identity.get("codebook_multiplier", mc.MUL1) != mc.MUL1):
            raise ValueError("Ergo encodes require the pinned MUL1 codebook")
        frozen = dict(identity, codebook="mul1", codebook_multiplier=mc.MUL1)
        super().__init__(output, self.header.path, recipe.SOURCE_REPO, recipe.SOURCE_REVISION,
                         frozen, self.header.inventory, **kwargs)

    def seal_expert_recipes(self, label, metrics):
        recipes = transfer.expert_recipes(label, metrics)
        group = self.state["groups"][label]
        if "expert_recipes" in group:
            if group["expert_recipes"] != recipes:
                raise ValueError("sealed expert recipe evidence changed")
        else:
            group["expert_recipes"] = recipes
            atomic_json(self.state_path, self.state)

    def write_experts(self, layer, start, stop, packed_refs, *, metrics=None):
        """Seal a half-open batch of routed experts directly in shared K4 shards."""
        roles = self.header.block(layer)
        if (layer is None or layer == 0 or type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= recipe.EXPERTS):
            raise ValueError("invalid Ergo expert batch")
        _, experts = projections(roles, range(start, stop))
        label = f"layer-{layer:03d}-experts-{start:03d}-{stop:03d}"
        if "continuation" in self.identity:
            transfer.expert_recipes(label, metrics or [])
        elif metrics is not None:
            raise ValueError("prospective evidence requires a versioned writer")
        if not self.group_complete(label):
            verify_packed_refs(packed_inventory(experts, 4), packed_refs)
        group = self.write_group(label, shared=packed_refs)
        if metrics is not None:
            self.seal_expert_recipes(label, metrics)
        return group

    def write_block(self, layer, *, k4, k8, k6):
        """Seal source/core operands and, optionally, an entire layer of routed experts."""
        roles = self.header.block(layer)
        core, experts = projections(roles)
        label = "outer" if layer is None else f"layer-{layer:03d}"
        if "continuation" in self.identity and (label in transfer.PARENT_GROUPS or k4):
            raise ValueError("continuation writer requires prospective core and separate K4 groups")
        if not self.group_complete(label):
            verify_packed_refs(packed_inventory(core, 8), k8)
            verify_packed_refs(packed_inventory(core, 6), k6)
            if k4:
                verify_packed_refs(packed_inventory(experts, 4), k4)
        return self.write_group(label, shared=self.header.entries(roles, "native") | k4,
                                original=self.header.entries(roles, "core"), k8=k8, k6=k6)

    def finalize(self, *, assets):
        """Verify the physical package against all audited source and packed roles."""
        roles = self.header.roles
        core, experts = projections(roles)
        shared = {n: (r.dtype, list(r.shape)) for n, r in roles.items() if r.role == "native"}
        shared.update(packed_inventory(experts, 4))
        configs, quantizes = {}, {}
        for view in VIEWS:
            configs[view], quantizes[view] = view_metadata(view, self.header.config, roles, core,
                                                          experts, self.identity)
        source_assets = {name: self.header.path / name for name in SOURCE_ASSETS}
        required = {"per-module-errors.csv", "README.md", ".gitattributes"}
        if source_assets.keys() & assets.keys() or not required <= assets.keys():
            raise ValueError("Ergo finalization requires the model card, per-module errors and LFS attributes")
        return super().finalize(core_selection=core, configs=configs, quantizes=quantizes,
            assets=assets | source_assets, expected_shared_specs=shared,
            expected_payload_bytes=self.header.audit["package_payload_bytes"],
            exl3_codebook=dict(name="mul1", multiplier=mc.MUL1))
