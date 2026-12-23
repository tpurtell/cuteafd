"""``python -m quantization.mcq fitq2-card --recipe RECIPE --root RUN_ROOT --package NAME --card OUT.md [--fidelity FILE]``

The model card of a FITQ 2.0 package, from the package's own files (``cuteafd.json``, ``fitq_manifest.json``, the
index, ``config.json``), the run's ``run.json`` (sibling packages and their repositories) and the source snapshot's
``README.md`` front matter (license, pipeline tag); the snapshot must be the addendum's source, an HF cache
``models--<org>--<name>/snapshots/<revision>`` of exactly its repository and revision. It is the card the #1040 Qwen4 publish carried
(``wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-3bpw``): ``base_model`` the addendum's source repository, the FITQ 2.0 format,
the expert codes with the exact mean bits per weight (from the matrices' element counts), the one core code, the file
layout, the FITQ 2.0 loader it needs, and the engine fidelity: not measured yet unless a fidelity receipt for exactly
this package is given (a JSON object with ``package``, ``weights_sha256`` and a one-line ``summary``). The card names
the package FITQ2 only (never FITQp, never ``-MC``). ``release`` installs the approved card as ``README.md``.

Standard library only (the gate venv): code widths are read from the code names (``fq2p5`` is 2.5 bits).
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import tomllib

from . import naming

MANIFEST, ADDENDUM, INDEX, CONFIG = "fitq_manifest.json", "cuteafd.json", "model.safetensors.index.json", "config.json"
ADDENDUM_SCHEMA = "cuteafd-fitq-v1"
ERROR_CSV = "per-module-errors.csv"
GITHUB = "https://github.com/tpurtell/cuteafd"
FORK = "[tpurtell/GPTQModel](https://github.com/tpurtell/GPTQModel)"
HUB = "https://huggingface.co"
LICENSE_NAMES = {"apache-2.0": "Apache 2.0", "mit": "MIT", "bsd-3-clause": "BSD 3-Clause"}
DTYPES = {"bfloat16": "BF16", "float16": "F16", "float32": "F32"}
PROJECTION_ORDER = ("gate", "up", "down")
# A family's per-layer tables: (encoding row, file layout row). Others are "tables".
TABLES = {"qwen4_moe": ("Per-layer n-gram embedding (PLE) tables", "PLE tables")}
COMPONENTS = {"agentic": "agentic records", "exl3_standard": "standard-pack records"}
NUMBERS = {2: "both", 3: "all three", 4: "all four"}
PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json")
CHAT_BOILERPLATE = frozenset({"tokenize", "add_generation_prompt", "return_dict", "padding", "truncation"})


class CardError(ValueError):
    """The package or its run does not hold what the card states."""


def code_bits(code):
    """``fq2p5`` -> 2.5, ``fq6`` -> 6.0, ``fq0p75`` -> 0.75, ``plain8`` -> 8.0 (the FITQ 2.0 code names)."""
    if code == "plain8":
        return 8.0
    match = re.fullmatch(r"fq(\d+)(?:p(\d+))?", str(code))
    if match is None:
        raise CardError(f"not a FITQ 2.0 code name: {code!r}")
    return float(f"{match[1]}.{match[2] or 0}")


def _json(path, what):
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise CardError(f"{what} {path} is not readable JSON: {error}") from None
    if not isinstance(document, dict):
        raise CardError(f"{what} {path} is not a JSON object")
    return document


def front_matter(path):
    """The flat ``key: value`` lines of a README's YAML front matter (lists ignored); {} without one."""
    lines = Path(path).read_text().splitlines() if Path(path).is_file() else []
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        return {}
    keys = {}
    for line in lines[1:lines.index("---", 1)]:
        key, _, value = line.partition(":")
        if value.strip() and not line.startswith((" ", "-")):
            keys[key.strip()] = value.strip().strip("'\"")
    return keys


def _number(value):
    return f"{value:,}"


def _span(layers):
    low, high = min(layers), max(layers)
    return f"layer {low}" if low == high else f"layers {low}–{high}"


def _join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _codes(counts):
    return sorted(counts, key=lambda code: (code_bits(code), code))


def fidelity_line(fidelity, name, weights):
    if fidelity is None:
        return "**Engine fidelity is not measured yet.** This card makes no quality claim."
    receipt = _json(fidelity, "the fidelity receipt")
    summary = receipt.get("summary")
    if receipt.get("package") != name or receipt.get("weights_sha256") != weights:
        raise CardError(f"the fidelity receipt {fidelity} is not of this package ({name}, weights_sha256 {weights})")
    if not isinstance(summary, str) or not summary.strip() or "\n" in summary:
        raise CardError(f"the fidelity receipt {fidelity} has no one-line summary")
    return f"**Engine fidelity:** {summary.strip()}"


class Package:
    """What the card reads from a package directory."""

    def __init__(self, output):
        self.output = Path(output)
        self.addendum = _json(self.output / ADDENDUM, "the addendum")
        if self.addendum.get("schema") != ADDENDUM_SCHEMA:
            raise CardError(f"{self.output} is not a FITQ 2.0 package ({ADDENDUM} schema "
                            f"{self.addendum.get('schema')!r})")
        source = self.addendum.get("source")
        if not (isinstance(source, dict) and all(isinstance(source.get(k), str) and source[k] for k in ("repo", "revision"))):
            raise CardError(f"{self.output / ADDENDUM} has no source repo and revision")
        self.source = source
        self.provenance = self.addendum.get("provenance") if isinstance(self.addendum.get("provenance"), dict) else {}
        root = _json(self.output / MANIFEST, "the manifest")
        self.meta, self.tensors = root.get("meta") or {}, root.get("tensors") or {}
        self.shards = self.meta.get("shards") or []
        if not self.shards or not self.tensors:
            raise CardError(f"{self.output / MANIFEST} has no shards or tensors")
        self.config = _json(self.output / CONFIG, "the config")
        self.weights = self.meta.get("weights_sha256")
        if (self.addendum.get("base") or {}).get("weights_sha256") != self.weights:
            raise CardError("cuteafd.json and the manifest name other weights_sha256")

    def group(self, record):
        return self.shards[record["shard"]]["group"]

    def records(self, role=None, group=None):
        return {name: r for name, r in self.tensors.items()
                if (role is None or r.get("role") == role) and (group is None or self.group(r) == group)}

    def license_file(self):
        names = sorted(p.name for p in self.output.iterdir() if p.is_file() and p.stem == "LICENSE")
        if not names:
            raise CardError(f"{self.output} has no LICENSE file")
        return "LICENSE" if "LICENSE" in names else names[0]

    def vision(self):
        return isinstance(self.config.get("vision_config"), dict)

    def dtype(self):
        for document in (self.config, self.config.get("text_config") or {}):
            for key in ("torch_dtype", "dtype"):
                if isinstance(document.get(key), str):
                    return DTYPES.get(document[key], document[key])
        return None


def _experts(package):
    experts = package.records("expert")
    if not experts:
        return None
    counts = Counter(r["code"] for r in experts.values())
    elements = Counter()
    for r in experts.values():
        elements[r["code"]] += r["shape"][0] * r["shape"][1]
    mean = sum(code_bits(code) * n for code, n in elements.items()) / sum(elements.values())
    main = {r["layer"] for r in experts.values() if package.group(r) == "experts"}
    mtp = {r["layer"] for r in experts.values() if package.group(r) == "mtp"}
    per_layer = {}
    projections = set()
    for name, r in experts.items():
        match = re.search(r"\.experts\.(\d+)\.([A-Za-z0-9_]+?)(?:_proj)?\.weight$", name)
        if match is None:
            raise CardError(f"cannot read the expert and projection of {name}")
        per_layer.setdefault((package.group(r), r["layer"]), set()).add(int(match[1]))
        projections.add(match[2])
    sizes = {len(v) for v in per_layer.values()}
    each = f"{sizes.pop()} experts each" if len(sizes) == 1 else f"{min(sizes)}–{max(sizes)} experts per layer"
    order = sorted(projections, key=lambda p: (PROJECTION_ORDER.index(p) if p in PROJECTION_ORDER else 9, p))
    layers = f"{len(main)} layers" if main else ""
    if mtp:
        extra = "the MTP layer" if len(mtp) == 1 else f"{len(mtp)} MTP layers"
        layers = f"{layers} and {extra}" if layers else extra
    return dict(counts=counts, mean=mean, total=len(experts), layers=layers, each=each, projections="/".join(order),
                mtp=len(mtp))


def source_readme(snapshot, repo, revision):
    """The README.md of the source snapshot, which must be the HF cache snapshot of exactly ``repo`` at ``revision``
    (``.../models--<org>--<name>/snapshots/<revision>``, symlinks resolved): the license and pipeline tag are the
    package's source's, never another model's or revision's."""
    resolved = Path(snapshot).resolve()
    wanted = "models--" + repo.replace("/", "--")
    if resolved.name != revision or resolved.parent.name != "snapshots" or resolved.parent.parent.name != wanted:
        raise CardError(f"the source snapshot {snapshot} is not {repo}@{revision} (the package's cuteafd.json source): "
                        f"want .../{wanted}/snapshots/{revision}")
    return resolved / "README.md"


def render(output, *, name, siblings=None, source_snapshot=None, fidelity=None, publication_repo=None):
    """The card text of the FITQ 2.0 package at ``output`` named ``name``. ``siblings``: {name: repo} of the other
    packages of the same encode; ``source_snapshot``: the HF cache snapshot of the package's source repository and
    revision, whose README.md gives the license and pipeline tag; ``fidelity``: a fidelity receipt of exactly this
    package, else the card says fidelity is not measured yet."""
    package = Package(output)
    repo, revision = package.source["repo"], package.source["revision"]
    try:
        core_code = naming.fitq2_core(name, repo, package.tensors)
        public = naming.fitq2_public_name(name, publication_repo, package.addendum)
    except ValueError as error:
        raise CardError(str(error)) from None
    core = f"`{core_code}`"
    title = repo.rsplit("/", 1)[-1]
    if source_snapshot is None:
        raise CardError("the card needs the source snapshot (its README's license and pipeline tag)")
    readme = source_readme(source_snapshot, repo, revision)
    upstream = front_matter(readme)
    license_id = upstream.get("license")
    if not license_id:
        raise CardError(f"the source README {readme} names no license")
    license_file = package.license_file()
    license_name = upstream.get("license_name") or LICENSE_NAMES.get(license_id, license_id)
    pipeline = upstream.get("pipeline_tag") or ("image-text-to-text" if package.vision() else "text-generation")
    provenance = package.provenance
    dataset = provenance.get("dataset") if isinstance(provenance.get("dataset"), dict) else {}
    if public != name and not dataset:
        dataset = dict(repo_id=naming.PANEL_V5_DATASET, revision=naming.PANEL_V5_REVISION)
    family = package.addendum.get("family") or package.config.get("model_type")
    experts = _experts(package)
    quantized_core = {n: r for n, r in package.tensors.items()
                      if r.get("role") in ("core", "head") and r.get("kind") in ("packed", "plain8")}
    weight_bytes = sum(row["bytes"] for row in package.shards)
    tables = package.records("table")
    table_long, table_short = TABLES.get(family, ("Tables kept whole in their own files", "tables"))

    if experts is not None:
        codes = _codes(experts["counts"])
        target = provenance.get("expert_bits")
        exact = len(codes) > 1 and isinstance(target, (int, float)) and abs(experts["mean"] - target) < 5e-7
        if len(codes) == 1:
            mix = f"every expert matrix in the one code `{codes[0]}`"
            expert_cell = f"FITQ 2.0: `{codes[0]}` × {_number(experts['total'])} matrices (one code); {experts['mean']:.6f} bpw"
        else:
            counts = [experts["counts"][c] for c in codes]
            if len(codes) == 2 and counts[0] == counts[1]:
                mix = f"half of the expert matrices in the `{codes[0]}` code and half in `{codes[1]}`"
                share = " (half and half)"
            else:
                mix = "the expert matrices in " + _join(f"`{c}` ({_number(n)})" for c, n in zip(codes, counts))
                share = ""
            expert_cell = (f"FITQ 2.0: {_join(f'`{c}` × {_number(n)}' for c, n in zip(codes, counts))} matrices{share}; "
                           f"mean {experts['mean']:.6f} bpw")
    else:
        if not quantized_core:
            raise CardError("the package has no quantized matrices")
        elements = Counter()
        for r in quantized_core.values():
            elements[r.get("code", "plain8")] += r["shape"][0] * r["shape"][1]
        dense_mean = sum(code_bits(code) * n for code, n in elements.items()) / sum(elements.values())
    lines = ["---", "library_name: cuteafd", f"license: {license_id}"]
    if upstream.get("license_name"):
        lines.append(f"license_name: {upstream['license_name']}")
    lines += [f"license_link: {HUB}/{repo}/blob/{revision}/{license_file}", f"base_model: {repo}",
              "base_model_relation: quantized", f"pipeline_tag: {pipeline}"]
    if dataset.get("repo_id"):
        lines += ["datasets:", f"- {dataset['repo_id']}"]
    tags = ["tags:", "- fitq", "- fitq2", "- quantized"]
    if experts is not None:
        tags.append("- mixture-of-experts")
    if family:
        tags.append(f"- {family}")
    lines += tags
    lines += ["---", "", f"# {public.replace('-FITQ2-', ' FITQ2 ', 1)}", ""]
    if experts is not None:
        core_desc = ("a mixed FITQ 2.0 core" if core_code == "mixed"
                     else "an exact BF16 core" if core_code == "exact"
                     else f"one FITQ 2.0 {core} core")
        lines.append(f"[{title}]({HUB}/{repo}) with its routed experts in FITQ 2.0 at {'exactly ' if exact else ''}"
                     f"{experts['mean']:.6f} bits per weight, {mix}. The dense core is {core_desc}. Weights: "
                     f"{len(package.shards)} safetensors files, {weight_bytes / 1e9:.2f} GB.")
    else:
        lines.append(f"[{title}]({HUB}/{repo}) with its dense linear layers in FITQ 2.0 ({core}, "
                     f"{_number(len(quantized_core))} matrices, {dense_mean:.6f} bits per weight). Weights: "
                     f"{len(package.shards)} safetensors files, {weight_bytes / 1e9:.2f} GB.")
    lines += ["", f"Built for [cuteafd]({GITHUB}). **Loading it needs CuteAFD's FITQ 2.0 loader.** FITQ 2.0 stores "
                  f"packed codes in a standard safetensors container, described by `{MANIFEST}` and `{ADDENDUM}`. "
                  "Transformers, vLLM and other runtimes cannot load this repository.",
              "", fidelity_line(fidelity, name, package.weights)]
    others = sorted((siblings or {}).items())
    if others:
        lines += ["", "Siblings from the same encode: "
                  + ", ".join(f"[{n}]({HUB}/{r})" for n, r in others) + "."]

    # What is encoded how.
    lines += ["", "## What is encoded how", "", "| Part | Encoding |", "| --- | --- |"]
    if experts is not None:
        lines.append(f"| Routed experts: {experts['layers']}, {experts['each']}, {experts['projections']} "
                     f"({_number(experts['total'])} matrices) | {expert_cell} |")
    dense = package.records("core")
    head = package.records("head")
    head_names = [f"`{n.removesuffix('.weight')}`" for n in sorted(head)]
    if dense or head:
        label = f"Dense core linear layers ({_number(len(dense))} matrices)" if dense else ""
        if head_names:
            label = f"{label} and {_join(head_names)}" if label else _join(head_names)
        if core_code == "mixed":
            core_counts = Counter(r.get("code", "plain8") if r["kind"] in ("packed", "plain8") else "exact"
                                  for r in (*dense.values(), *head.values()))
            parts = _join(f"`{c}` × {_number(n)}" for c, n in sorted(core_counts.items()))
            lines.append(f"| {label} | FITQ 2.0 mixed: {parts} |")
        elif core_code == "exact":
            lines.append(f"| {label} | As in the source |")
        else:
            lines.append(f"| {label} | FITQ 2.0 {core}: one core |")
    int8_embeddings = {n: r for n, r in package.tensors.items() if r["kind"] == "int8row"}
    exact_embed_role = {n: r for n, r in package.tensors.items()
                        if r["kind"] == "exact" and r.get("role") == "embedding"}
    quantized_vision = {n: r for n, r in package.tensors.items()
                        if r.get("role") == "vision" and r["kind"] in ("packed", "plain8")}
    exact_vision_role = {n: r for n, r in package.tensors.items()
                         if r["kind"] == "exact" and r.get("role") == "vision"}
    if int8_embeddings:
        lines.append(f"| Token embedding ({_number(len(int8_embeddings))}) | FITQ 2.0 `int8row` (U8 + F16 row scales) |")
    elif exact_embed_role:
        lines.append(f"| Token embedding ({_number(len(exact_embed_role))}) | As in the source (`exact`) |")
    if quantized_vision:
        vc = Counter(r.get("code", "plain8") for r in quantized_vision.values())
        vparts = _join(f"`{c}` × {_number(n)}" for c, n in sorted(vc.items()))
        lines.append(
            f"| Vision linear layers ({_number(len(quantized_vision))} matrices) | "
            f"FITQ 2.0 (weight-only, uncalibrated `H = I`): {vparts} |"
        )
        if exact_vision_role:
            lines.append(f"| Remaining vision tensors ({_number(len(exact_vision_role))}) | As in the source (`exact`) |")
    elif exact_vision_role:
        lines.append(f"| Vision tower ({_number(len(exact_vision_role))}) | As in the source (`exact`) |")
    natives = package.records("native")
    if natives:
        lead_parts = []
        if package.vision() and not quantized_vision and not exact_vision_role:
            lead_parts.append("Vision tower")
        if not int8_embeddings and not exact_embed_role:
            lead_parts.append("embeddings" if lead_parts else "Embeddings")
        lead = ", ".join(lead_parts)
        if experts is not None:
            prefix = f"{lead}, routers, norms" if lead else "Routers, norms"
            lines.append(f"| {prefix} and other small tensors ({_number(len(natives))}) | As in the source |")
        else:
            native_head = any(n == "lm_head.weight" or n.endswith(".lm_head.weight") for n in natives)
            if lead:
                middle = ", `lm_head`, norms" if native_head else ", norms"
                prefix = f"{lead}{middle}"
            else:
                prefix = "`lm_head`, norms" if native_head else "Norms"
            lines.append(f"| {prefix} and other native tensors ({_number(len(natives))}) | As in the source |")
    if tables:
        lines.append(f"| {table_long} ({_number(len(tables))}) | As in the source |")
    rotations = {r.get("rot_in") for r in package.tensors.values() if r.get("kind") in ("packed", "plain8")}
    rotation = f", with a {rotations.pop()}-wide rotation" if len(rotations) == 1 else ""
    lines += ["", f"Every quantized matrix carries input signs (±1) and FP32 row scales{rotation}."]

    # File layout.
    layout_intro = ("Each file holds whole layers; the experts and the core never share a file."
                    if experts is not None else "Each file holds whole layers.")
    lines += ["", "## File layout", "", layout_intro, "", "| File | Holds |", "| --- | --- |"]
    core_shards = [i for i, row in enumerate(package.shards) if row["group"] == "core"]
    rows, pending = [], []

    def flush():
        if pending:
            first, last = pending[0], pending[-1]
            files = (f"`{first}`" if first == last else
                     f"`{first.removesuffix('.safetensors')} to {last.removesuffix('.safetensors')}`")
            rows.append(f"| {files} | The {table_short} |")
            pending.clear()

    for index, row in enumerate(package.shards):
        here = [r for r in package.tensors.values() if r["shard"] == index]
        if row["group"] == "tables":
            pending.append(row["file"])
            continue
        flush()
        if row["group"] == "core":
            has_head = any(r.get("role") == "head" for r in here)
            shard_natives = [n for n, r in package.tensors.items() if r["shard"] == index and r.get("role") == "native"]
            shard_q_vision = [n for n, r in package.tensors.items()
                              if r["shard"] == index and r.get("role") == "vision" and r["kind"] in ("packed", "plain8")]
            shard_exact_vision = [n for n, r in package.tensors.items()
                                  if r["shard"] == index and r.get("role") == "vision" and r["kind"] == "exact"]
            shard_int8_embed = [n for n, r in package.tensors.items()
                                if r["shard"] == index and r["kind"] == "int8row"]
            shard_exact_embed = [n for n, r in package.tensors.items()
                                 if r["shard"] == index and r.get("role") == "embedding" and r["kind"] == "exact"]
            vision = (package.vision() and not shard_q_vision
                      and (bool(shard_exact_vision) or any(re.search(r"visual|vision", n) for n in shard_natives)))
            natives_here = bool(shard_natives or shard_exact_embed or (shard_exact_vision and not shard_q_vision))
            layers = {r["layer"] for r in here if r.get("role") == "core"}
            if len(core_shards) == 1:
                text = f"The {core} core" + (" and head" if has_head else "")
                kept = "every tensor kept as in the source"
                extras = (
                    (["the `int8row` token embedding"] if shard_int8_embed else [])
                    + (["quantized vision linear layers (weight-only, `H = I`)"] if shard_q_vision else [])
                    + (["the vision tower"] if vision else [])
                    + ([kept] if natives_here else [])
                )
                if extras:
                    text = f"{text}, {_join(extras)}"
                if natives_here and tables:
                    text += f" except the {table_short}"
            elif layers or has_head:
                text = f"The {core} core" + (f" of {_span(layers)}" if layers else "") + (" and head" if has_head else "")
                extras = (
                    (["the `int8row` token embedding"] if shard_int8_embed else [])
                    + (["quantized vision linear layers (weight-only, `H = I`)"] if shard_q_vision else [])
                    + (["the vision tower"] if vision else [])
                    + (["tensors kept as in the source"] if natives_here else [])
                )
                if extras:
                    text = f"{text}, {_join(extras)}"
            elif shard_q_vision:
                extras = ["Quantized vision linear layers (weight-only, `H = I`)"]
                if shard_exact_vision or shard_natives:
                    extras.append("remaining exact vision/native tensors")
                text = _join(extras)
            elif shard_int8_embed:
                extras = ["The `int8row` token embedding"]
                if shard_natives:
                    extras.append("tensors kept as in the source")
                text = _join(extras)
            elif vision and (not shard_natives or all(re.search(r"visual|vision", n) for n in shard_natives)):
                text = "The vision tower (kept as in the source)"
            elif vision:
                text = "The vision tower and tensors kept as in the source"
            else:
                text = "Tensors kept as in the source"
        elif row["group"] in ("experts", "mtp"):
            layers = {r["layer"] for r in here if r.get("role") == "expert"}
            signs = " with their input signs" if any(r.get("role") == "signs" for r in here) else ""
            if row["group"] == "mtp":
                text = "Routed experts of the MTP layer" if len(layers) == 1 else "Routed experts of the MTP layers"
            else:
                text = f"Routed experts of {_span(layers)},{signs}" if signs else f"Routed experts of {_span(layers)}"
        else:
            text = "Tensors kept as in the source"
        rows.append(f"| `{row['file']}` | {text} |")
    flush()
    lines += rows
    reply = package.addendum.get("reply_ref")
    if isinstance(reply, dict) and reply.get("file"):
        lines.append(f"| `{reply['file']}` | The reply reference: each routed layer's expert input means from "
                     "calibration (F32) |")
    addendum_parts = "source, family, reply reference" if reply else "source, family"
    lines.append(f"| `{MANIFEST}`, `{ADDENDUM}` | The FITQ 2.0 manifest (every tensor's code, shape, file and parts) "
                 f"and the package addendum ({addendum_parts}) |")
    processor = any((package.output / f).is_file() for f in PROCESSOR_FILES)
    lines.append(f"| `{INDEX}`, `{CONFIG}`, tokenizer{' and processor' if processor else ''} files | As the source "
                 "has them, the index naming the packed parts |")
    if (package.output / ERROR_CSV).is_file():
        lines.append(f"| `{ERROR_CSV}` | Quantization error per module |")

    # How it was made.
    dtype = package.dtype()
    lines += ["", "## How it was made", "", f"- **Source:** `{repo}@{revision}`" + (f" ({dtype})." if dtype else ".")]
    tool = provenance.get("tool") or {}
    fork = provenance.get("fork") or {}
    if tool.get("commit"):
        made = f"- **Tool:** cuteafd's MCQ (`quantization/mcq`), commit `{tool['commit'][:8]}`"
        if tool.get("dirty"):
            made += " (with uncommitted changes)"
        if fork.get("revision"):
            made += f", with the {FORK} FITQ 2.0 encoder at `{fork['revision'][:8]}`"
        made += "."
        if others:
            made += f" One encode wrote {NUMBERS.get(len(others) + 1, f'all {len(others) + 1}')} siblings."
        lines.append(made)
    components = provenance.get("components") if isinstance(provenance.get("components"), dict) else {}
    recipe = provenance.get("recipe") if isinstance(provenance.get("recipe"), dict) else {}
    if dataset.get("repo_id") and components:
        parts, total = [], 0
        for key, row in components.items():
            if not isinstance(row, dict) or not isinstance(row.get("tokens"), int):
                continue
            total += row["tokens"]
            if key == "long_context":
                lc_mode = row.get("mode") if "mode" in row else recipe.get("long_context")
                whole = " taken whole" if lc_mode == "full" else ""
                parts.append(f"{_number(row['count'])} long documents{whole} ({_number(row['tokens'])} tokens)")
            else:
                parts.append(f"{_number(row['count'])} {COMPONENTS.get(key, key + ' records')} "
                             f"({_number(row['tokens'])} tokens)")
        text = (f"- **Calibration:** [{dataset['repo_id']}]({HUB}/datasets/{dataset['repo_id']})"
                + (f" at `{dataset['revision'][:8]}`" if dataset.get("revision") else "")
                + f": {_join(parts)}, {_number(total)} tokens in all.")
        if provenance.get("activations") == "original":
            if quantized_vision:
                text += (" Every text/decoder/head/MTP layer is calibrated on the original model's activations; "
                         "quantized vision linear layers are encoded weight-only without calibration (`H = I`).")
            else:
                text += " Every layer is calibrated on the original model's activations."
        lines.append(text)
    elif public != name:
        lines.append(f"- **Calibration:** [Panel v5]({HUB}/datasets/{dataset['repo_id']}/tree/{dataset['revision']}), "
                     "2,322 records and 2,003,674 tokens.")
    chat = provenance.get("chat")
    if isinstance(chat, dict):
        options = [(k, v) for k, v in sorted(chat.items()) if k not in CHAT_BOILERPLATE and v not in (None, [])]
        if options:
            rendered = ", ".join(f"`{k}={json.dumps(v)}`" for k, v in options)
            lines.append(f"- **Chat template options:** {rendered}.")
    covariance = (provenance.get("contract") or {}).get("covariance")
    if covariance:
        lines.append(f"- **Covariance contract:** `{covariance}`.")
    lines += ["", "## License", "", f"{title}'s own license ({license_name}) applies; see `{license_file}`. This "
                                    "repository changes only the weight encoding.", ""]
    return "\n".join(lines)


def main(args):
    """The CLI: the package and its siblings from ``run.json``, the source README from the recipe's snapshot."""
    run = _json(Path(args.root) / "run.json", "the run result")
    packages = run.get("packages")
    row = packages.get(args.package) if isinstance(packages, dict) else None
    if run.get("status") != "complete" or not isinstance(row, dict) or not isinstance(row.get("output"), str):
        raise CardError(f"a card needs a complete run with the package {args.package}")
    source = Path(tomllib.loads(Path(args.recipe).read_text())["source"])
    siblings = {name: entry["repo"] for name, entry in packages.items()
                if name != args.package and isinstance(entry, dict) and entry.get("repo")}
    text = render(row["output"], name=args.package, siblings=siblings,
                  source_snapshot=source, fidelity=args.fidelity, publication_repo=args.repo)
    card = Path(args.card)
    card.parent.mkdir(parents=True, exist_ok=True)
    card.write_text(text)
    import hashlib
    return dict(status="written", card=str(card), package=args.package, sha256=hashlib.sha256(text.encode()).hexdigest(),
                fidelity="from receipt" if args.fidelity else "not measured yet")
