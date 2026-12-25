"""``python -m quantization.mcq {audit,corpus,probe,run,verify} --recipe RECIPE --root RUN_ROOT``
and ``python -m quantization.mcq narrow --recipe NEW_RECIPE --root RUN_ROOT [--dry-run]``
(convert a saved multi-package run into a strict subset-package resumable run without losing sealed layers or activations;
dropped package outputs are renamed to ``<package>.dropped-<key>`` and still occupy disk space until removed manually with ``rm -rf``)
and ``python -m quantization.mcq publish OUTPUT --repo ORG/NAME --baseline FILE --root RUN_ROOT/packages/NAME [--dry-run]``
and ``python -m quantization.mcq postpublish-inputs --root RUN_ROOT/packages/NAME`` (the packet and the token-free Hub audit
that ``mc_postpublish stage`` takes; see ``postpublish_inputs.py``)
and ``python -m quantization.mcq release --recipe RECIPE --root RUN_ROOT --package NAME --repo ORG/NAME --card CARD``
(a finished package to a public, verified, imported, pinned and cleaned-up release in one resumable command; ``release.py``)
and ``python -m quantization.mcq fitq2-card --recipe RECIPE --root RUN_ROOT --package NAME --card OUT.md [--fidelity FILE]``
(a FITQ 2.0 package's model card for ``release``; ``fitq2_card.py``)
and ``python -m quantization.mcq verify-fitq2 PACKAGE [--name NAME] [--sample N] [--planner BIN] [--receipts DIR]``
(check the files and a decode sample, optionally checking native loader inventory without testing serving readiness)

One recipe file names everything that decides the output: the adapter, the
source snapshot path, the codebooks, the expert width, the core widths, the
panel revision, the pinned numerics contract and the output directory. Nothing
else is configurable. ``core_widths = []`` makes plain packages (routed
experts in EXL3, the source's core kept byte for byte, no MC views); any other
list makes MC packages with one compact view per width. Calibration runs on the
original model's activations (``calibrate.ACTIVATIONS``), so one pass writes one
package per codebook, each in ``output/<name>`` (``naming.package_name``). The run root holds this
run's journal, prefetch scratch, prepared corpus, saved held-out inputs and receipts; it is
orchestration. Each package's verification and publication receipts live under
``RUN_ROOT/packages/<name>`` (the ``--root`` of ``publish`` and ``postpublish-inputs``).

Order: ``corpus`` (render the panel), ``audit``, ``run`` (``--layers N`` for a pilot over the leading
layers), then ``verify --codebook NAME`` per package. A run starts with the layer probe (``probe.py``; the
``probe`` command does it alone) unless the run root holds its receipt, and goes on from its journal after a
crash (``supervise.py``). ``release`` then does the rest: card, baseline, ``verify --baseline``, ``publish``,
``postpublish-inputs``, the SparkNest stage, import and checks, and the removal of what the run owns.
"""
from __future__ import annotations

import argparse
import faulthandler
import itertools
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, fields
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
import _thread
import time
import tomllib

from . import allocate, hub_lfs, naming, postpublish_inputs, profiles, publish as publishing, release, supervise
from .mc_postpublish import package_fence

RECIPE_KEYS = ("adapter", "source", "codebooks", "expert_bits", "core_widths", "panel_revision", "numerics", "output")
# Besides these a recipe may set ``refit_scales`` (#780; default 0): rounds of the fork's refit of the stored scales
# once the codes are fixed. When it is on, every package is written twice from the same encodes, without and with the
# refit (``-REFIT``); FITQ always refits and is written once. It is part of the identity only when it is on.
# It may also set ``long_context``: ``full`` (the default) calibrates on whole long documents, which the adapter must
# declare it computes (``Adapter.whole_documents``); ``windowed`` (2,048-token windows) only reproduces an older quant
# from its pinned recipe.
# And ``expert_widths``, two widths of the codebook such as [3, 4] or [4, 4.5]: the routed-expert matrices of the one
# package take them, chosen inside the pass (``allocate``). ``expert_target`` is the mean of every decoder layer, such as
# 4.125, and must give each layer a whole number of matrices; without it, half of them take each width. A drafter's (MTP)
# experts are a layer like any other: the same share, chosen from their own Hessians. Several pairs, such as [[3, 3.5], [3, 4]], make one package each with the same
# mean; a matrix is encoded once per width that any of them gives it.
# And ``core_code``, for the ``fitq2`` codebook only: one of fitq2.CORE_CODES, default ``fq6``.
# A FITQ 2.0 package has no MC views: ``core_widths`` stays ``[]``, rotations are 128 x 128,
# and FITQ always refits; the recipe names no other codebook. Its ``expert_widths`` entries take one to three widths and
# make one package each from the one pass, ``expert_target`` one number or one per entry, for example
# ``expert_widths = [[2.5, 3.5], [3.5, 4.5], [3.5]]`` with ``expert_target = [3, 4, 3.5]``: -FITQ2-3bpw, -FITQ2-4bpw and
# -FITQ2-K3.5. Each mix is chosen in every layer at exactly its target (``allocate.Ladder``); each (matrix, code) and the
# core are encoded once for every package that takes them; every finished package runs ``verify-fitq2``.
# And ``panel_manifest_sha256`` with Panel v5 as the ``panel_revision``: the SHA-256 of the rendered corpus's manifest, which
# ``corpus`` prints after it checked the panel file. Every other command refuses a corpus with another manifest.
OPTIONAL_KEYS = ("refit_scales", "long_context", "rotation", "expert_widths", "expert_target", "core_code",
                 "width_map", "package_name", "panel_manifest_sha256")
LONG_CONTEXT = ("full", "windowed")


@dataclass(frozen=True)
class Recipe:
    adapter: str
    source: Path
    codebooks: tuple
    expert_bits: int | float | None
    core_widths: tuple
    panel_revision: str
    numerics: dict
    output: Path
    refit_scales: int = 0
    long_context: str = "full"
    expert_widths: tuple | None = None
    expert_target: int | float | None = None
    core_code: str | None = None
    width_map: Path | None = None
    width_map_sha256: str | None = None
    width_map_canonical_sha256: str | None = None
    package_name: str | None = None
    panel_manifest_sha256: str | None = None

    @property
    def is_fitq2(self) -> bool:
        return self.core_code is not None or self.width_map is not None

    @classmethod
    def load(cls, path, *, width_map=None):
        from . import adapters, fitq2, width_map as width_maps
        from .calibrate import NumericContract
        from .mc_package import check_core_widths
        recipe_path = Path(path)
        document = tomllib.loads(recipe_path.read_text())
        refit, mix = document.pop("refit_scales", 0), document.pop("expert_widths", None)
        target = document.pop("expert_target", None)
        explicit_core_code = document.pop("core_code", None)
        core_code = explicit_core_code
        raw_wm = document.pop("width_map", None)
        package_name = document.pop("package_name", None)
        panel_manifest = document.pop("panel_manifest_sha256", None)
        if panel_manifest is not None and (document.get("panel_revision") != naming.PANEL_V5_REVISION
                                           or not isinstance(panel_manifest, str)
                                           or not re.fullmatch("[0-9a-f]{64}", panel_manifest)):
            raise ValueError("panel_manifest_sha256 is the lowercase SHA-256 of a Panel v5 corpus manifest")
        if raw_wm is not None:
            if not isinstance(raw_wm, str) or not raw_wm:
                raise ValueError("width_map must be a non-empty file path string")
            wm_from_recipe = Path(raw_wm)
            if not wm_from_recipe.is_absolute():
                wm_from_recipe = (recipe_path.parent / wm_from_recipe).resolve()
            else:
                wm_from_recipe = wm_from_recipe.resolve()
        else:
            wm_from_recipe = None
        if width_map is not None:
            wm_from_cli = Path(width_map).resolve()
            if wm_from_recipe is not None and wm_from_recipe != wm_from_cli:
                raise ValueError(f"conflicting width_map in recipe ({wm_from_recipe}) and --width-map ({wm_from_cli})")
            wm_path = wm_from_cli
        else:
            wm_path = wm_from_recipe
        if package_name is not None and (not isinstance(package_name, str) or not package_name):
            raise ValueError("package_name must be a non-empty string")
        if type(refit) is not int or refit < 0:
            raise ValueError("refit_scales is a number of rounds, 0 or more")
        long_context = document.pop("long_context", "full")
        if long_context not in LONG_CONTEXT:
            raise ValueError(f"long_context is one of {', '.join(LONG_CONTEXT)}")
        if document.pop("rotation", "128") != "128":
            raise ValueError("MCQ requires rotation 128")
        dense = adapters.is_dense_only(document.get("adapter"))
        if wm_path is not None:
            if "expert_bits" in document:
                raise ValueError(
                    "width_map is mutually exclusive with expert_bits (specify routed-expert widths in the width map)"
                )
            if isinstance(document.get("codebooks"), list) and document["codebooks"] == [fitq2.CODEBOOK]:
                document["expert_bits"] = 4
        elif (dense and "expert_bits" not in document and isinstance(document.get("codebooks"), list)
                and document["codebooks"] == [fitq2.CODEBOOK]):
            inferred = fitq2.DEFAULT_CORE_CODE if core_code is None else core_code
            if not isinstance(inferred, str) or inferred not in fitq2.DENSE_CORE_CODES:
                raise ValueError(f"core_code is one of {', '.join(fitq2.DENSE_CORE_CODES)}")
            document["expert_bits"] = fitq2.DENSE_CORE_CODES[inferred]
        unknown = sorted(set(document) - set(RECIPE_KEYS))
        if unknown:
            raise ValueError(f"unknown recipe key {', '.join(unknown)}: a recipe has exactly these keys: "
                             f"{', '.join(RECIPE_KEYS)}, and may set {', '.join(OPTIONAL_KEYS)}")
        if tuple(sorted(document)) != tuple(sorted(RECIPE_KEYS)):
            raise ValueError(f"a recipe has exactly these keys: {', '.join(RECIPE_KEYS)}; "
                             f"got {', '.join(sorted(document))}")
        widths, bits, numerics = document["core_widths"], document["expert_bits"], document["numerics"]
        codebooks = document["codebooks"]
        # An entry is a codebook name (routed experts at ``expert_bits``) or a table
        # {codebook = NAME, expert_bits = K} for a package whose experts take another width.
        # A width is an integer or a non-integer rate with whole int16 tiles (for example 2.5 bits).
        valid = isinstance(codebooks, list) and bool(codebooks) and all(
            (isinstance(entry, str) and entry) or (
                isinstance(entry, dict) and entry.keys() == {"codebook", "expert_bits"}
                and isinstance(entry["codebook"], str) and entry["codebook"] and naming.is_width(entry["expert_bits"]))
            for entry in codebooks)
        variants = [_variant(entry, bits) for entry in codebooks] if valid else []
        if (not isinstance(widths, list) or not all(map(naming.is_width, widths))
                or len(set(widths)) != len(widths) or not naming.is_width(bits)
                or not valid or len(set(variants)) != len(variants)
                or not all(isinstance(document[key], str) and document[key]
                           for key in ("adapter", "source", "panel_revision", "output"))):
            raise ValueError("invalid recipe field types")
        if any(name == "fitq" for name, _ in variants):
            raise ValueError('use codebooks = ["fitq2"] with core_widths = [] for FITQ 2.0')
        check_core_widths(widths)
        allowed = {field.name for field in fields(NumericContract)}
        if not isinstance(numerics, dict) or not {"covariance", "host_class"} <= numerics.keys() <= allowed:
            raise ValueError(f"[numerics] pins covariance and host_class, and may pin {sorted(allowed)}")

        wm_sha = wm_canon_sha = None
        if wm_path is not None:
            if set(name for name, _ in variants) != {fitq2.CODEBOOK} or len(codebooks) != 1 or not isinstance(codebooks[0], str):
                raise ValueError(f"width_map requires codebooks = [{fitq2.CODEBOOK!r}] with one package")
            if widths or refit:
                raise ValueError(f"a {fitq2.CODEBOOK} width_map recipe keeps core_widths = [], rotation 128 and no refit_scales")
            if mix is not None or target is not None:
                raise ValueError("width_map is mutually exclusive with expert_widths and expert_target")
            if explicit_core_code is not None:
                raise ValueError("width_map is mutually exclusive with core_code (specify core/role widths in the width map)")
            loaded_wm = width_maps.WidthMap.load(wm_path)
            wm_sha = loaded_wm.sha256
            wm_canon_sha = loaded_wm.canonical_digest()
            return cls(document["adapter"], Path(document["source"]),
                       tuple(codebooks), None, tuple(widths),
                       document["panel_revision"], dict(numerics), Path(document["output"]),
                       refit, long_context, None, None, None,
                       wm_path, wm_sha, wm_canon_sha, package_name, panel_manifest)

        core_code = _core_code([name for name, _ in variants], core_code, widths, refit,
                               dense=dense, bits=bits)
        if package_name is not None and core_code is None:
            raise ValueError(f"package_name is supported for {fitq2.CODEBOOK} recipes only")
        if core_code is not None:
            if dense:
                if mix is not None or target is not None:
                    raise ValueError("a dense-only checkpoint has no routed experts to mix")
                given = {b for _, b in variants}
                if bad := sorted(given - set(fitq2.DENSE_WIDTH_CODES)):
                    raise ValueError(f"FITQ 2.0 has no dense code at {bad} bits: dense checkpoints take "
                                     f"{sorted(fitq2.DENSE_WIDTH_CODES)}")
                expected_bits = fitq2.DENSE_CORE_CODES[core_code]
                if given != {expected_bits}:
                    raise ValueError(f"dense-only FITQ 2.0 width {sorted(given)} differs from core_code "
                                     f"{core_code} ({expected_bits} bits)")
            else:
                mix, target = _fitq2_outputs(mix, target)
                if package_name is not None and mix is not None and len(mix) > 1:
                    raise ValueError("package_name applies to single-package fitq2 recipes only")
                given = {bits for _, bits in variants} | {bits for entry in mix or () for bits in entry}
                if bad := sorted(given - set(fitq2.WIDTH_CODES)):
                    raise ValueError(f"FITQ 2.0 has no expert code at {bad} bits: routed experts take "
                                     f"{sorted(fitq2.WIDTH_CODES)} (plain8 is a core_code only)")
        elif mix is not None:
            pairs = mix if isinstance(mix, list) and mix and all(isinstance(pair, list) for pair in mix) else [mix]
            if (not all(isinstance(pair, list) and len(pair) == 2 and all(map(naming.is_width, pair))
                        and pair[0] < pair[1] for pair in pairs) or len({tuple(pair) for pair in pairs}) != len(pairs)
                    or len(codebooks) != 1 or not isinstance(codebooks[0], str) or refit):
                raise ValueError("expert_widths is two widths, the lower one first, or a list of such pairs, for a recipe "
                                 "with one codebook, named without a table of its own width, and no scale refit")
            if target is None and len(pairs) > 1:
                raise ValueError("several pairs of expert_widths need an expert_target")
            target = sum(pairs[0]) / 2 if target is None else target
            if type(target) not in (int, float) or not all(low < target < high for low, high in pairs):
                raise ValueError(f"expert_target is a number between the two widths, not {target!r}")
            mix = tuple(map(tuple, pairs))
            target = int(target) if target == int(target) else target
        elif target is not None:
            raise ValueError("expert_target needs expert_widths")
        return cls(document["adapter"], Path(document["source"]),
                   tuple(entry if isinstance(entry, str) else dict(entry) for entry in codebooks), bits, tuple(widths),
                   document["panel_revision"], dict(numerics), Path(document["output"]),
                   refit, long_context, mix, target, core_code,
                   None, None, None, package_name, panel_manifest)

    def contract(self):
        from .calibrate import NumericContract
        return NumericContract(**self.numerics)

    def variants(self):
        """(codebook, expert width) of each package, in recipe order; two widths count as their target. A FITQ 2.0
        recipe's ``expert_widths`` name its packages (``packages``)."""
        bits = self.expert_bits if self.expert_widths is None else self.expert_target
        return [_variant(entry, bits) for entry in self.codebooks]

    def identity(self):
        """The recipe as the numeric identity sees it: no locations."""
        from .calibrate import ACTIVATIONS
        return dict(adapter=self.adapter, codebooks=list(self.codebooks), expert_bits=self.expert_bits,
                    core_widths=list(self.core_widths), panel_revision=self.panel_revision, activations=ACTIVATIONS,
                    long_context=self.long_context,
                    **({"refit_scales": self.refit_scales} if self.refit_scales else {}),
                    **({"panel_manifest_sha256": self.panel_manifest_sha256} if self.panel_manifest_sha256 else {}),
                    **({"core_code": self.core_code} if self.core_code else {}),
                    **({"width_map_canonical_sha256": self.width_map_canonical_sha256}
                       if self.width_map is not None else {}),
                    **({"expert_widths": list(map(list, self.expert_widths)),
                        "expert_target": list(self.expert_target) if isinstance(self.expert_target, tuple)
                        else self.expert_target} if self.expert_widths else {}))


def _core_code(codebooks, core_code, widths, refit, *, dense=False, bits=None):
    """The recipe's FITQ 2.0 core code: ``fq6`` by default (or any single FITQ 2.0 code for a
    dense-only adapter); None for a recipe without ``fitq2``."""
    from . import fitq2
    if fitq2.CODEBOOK not in codebooks:
        if core_code is not None:
            raise ValueError(f"core_code is for the {fitq2.CODEBOOK} codebook")
        return None
    if set(codebooks) != {fitq2.CODEBOOK}:
        raise ValueError(f"a {fitq2.CODEBOOK} recipe names no other codebook: its core is quantized in the package")
    if widths or refit:
        raise ValueError(f"a {fitq2.CODEBOOK} recipe keeps core_widths = [], rotation 128 and no refit_scales: the "
                         "core takes core_code, every rotation is 128 x 128 and FITQ always refits")
    allowed = fitq2.DENSE_CORE_CODES if dense else fitq2.CORE_CODES
    if core_code is None:
        core_code = (fitq2.DENSE_WIDTH_CODES.get(bits, fitq2.DEFAULT_CORE_CODE)
                     if dense else fitq2.DEFAULT_CORE_CODE)
    if not isinstance(core_code, str) or core_code not in allowed:
        raise ValueError(f"core_code is one of {', '.join(allowed)}")
    return core_code


def _fitq2_outputs(mix, target):
    """A FITQ 2.0 recipe's packages from ``expert_widths`` and ``expert_target``: each entry is one to three widths, the
    lowest first, and makes one package; ``expert_target`` is one number for every entry of several widths, or a list
    with one per entry. One width is a plain package at that width (its target is its width, ``-FITQ2-K<width>``);
    several are a mix at exactly the target in every layer (``-FITQ2-<bpw>bpw``). Two widths without a target take the
    mean of the two. Returns (entries, targets) as tuples."""
    if mix is None:
        if target is not None:
            raise ValueError("expert_target needs expert_widths")
        return None, None
    entries = mix if isinstance(mix, list) and mix and all(isinstance(entry, list) for entry in mix) else [mix]
    if not all(isinstance(entry, list) and 1 <= len(entry) <= allocate.MAX_CODES and all(map(naming.is_width, entry))
               and entry == sorted(set(entry)) for entry in entries):
        raise ValueError(f"expert_widths of a fitq2 recipe: one to {allocate.MAX_CODES} widths, the lowest first, or a "
                         "list of such entries, one package each")
    if isinstance(target, list):
        if len(target) != len(entries):
            raise ValueError(f"expert_target has {len(target)} numbers for {len(entries)} entries of expert_widths")
        targets = list(target)
    elif target is None:
        if any(len(entry) > 2 for entry in entries):
            raise ValueError("expert_widths of three widths need an expert_target")
        targets = [None] * len(entries)
    else:
        targets = [target] * len(entries)
    out = []
    for entry, bits in zip(entries, targets):
        if len(entry) == 1:
            bits = entry[0] if bits is None or not isinstance(target, list) else bits
            if bits != entry[0]:
                raise ValueError(f"a package of one width takes that width: {entry} at {bits!r}")
        else:
            bits = sum(entry) / 2 if bits is None else bits
            if type(bits) not in (int, float) or not entry[0] < bits < entry[-1]:
                raise ValueError(f"expert_target is a number between the widths of {entry}, not {bits!r}")
        out.append(int(bits) if bits == int(bits) else float(bits))
    names = [(len(entry) > 1, bits) for entry, bits in zip(entries, out)]
    if len(set(names)) != len(names):
        raise ValueError("two entries of expert_widths name the same package: one mix per target, one plain package "
                         "per width")
    return tuple(map(tuple, entries)), tuple(out)


def _variant(entry, bits):
    return (entry, bits) if isinstance(entry, str) else (entry["codebook"], entry["expert_bits"])


@dataclass(frozen=True)
class Package:
    """One package of a pass: its codebook, routed-expert width, name, directory and receipt root, whether it is
    the refitted one of a pair (``refit_scales``; None for a package that has no pair), and the
    two widths of a mix."""
    codebook: str
    expert_bits: int
    name: str
    output: Path
    receipts: Path
    refit: bool | None = None
    widths: tuple | None = None

    def codec(self, refit_scales=0):
        from . import encode, fitq2
        if self.codebook == fitq2.CODEBOOK:
            return encode.Fitq2Codec()
        return encode.ForkCodec(self.codebook, refit_scales=0 if self.refit is None else refit_scales)

    @property
    def repo(self):
        return f"{naming.ORGANIZATION}/{self.name}"


def packages(recipe, source, root, *, resolved=None, adapter=None):
    """The pass's packages, in recipe order, with both outputs for a refit recipe."""
    mc = bool(recipe.core_widths)
    rows = []
    if recipe.width_map is not None:
        from . import adapters
        codebook = recipe.codebooks[0]
        if resolved is None:
            adapter_class = type(adapter) if adapter is not None else adapters.load(recipe.adapter)
            resolved = _resolve_width_map(recipe, adapter_class, source)
        bpw = resolved.naming_bpw()
        core_codes = resolved.core_codes()
        name = naming.fitq2_width_map_name(source.repo, bpw, core_codes=core_codes,
                                           package_name=recipe.package_name)
        return [Package(codebook, bpw, name, recipe.output / name, Path(root) / "packages" / name, None, None)]
    if recipe.core_code is not None and recipe.expert_widths is not None:
        codebook = recipe.codebooks[0]
        for widths, bits in zip(recipe.expert_widths, recipe.expert_target):
            mixed = widths if len(widths) > 1 else None
            name = (naming.fitq2_width_map_name(source.repo, bits, core_codes=(recipe.core_code,),
                                                package_name=recipe.package_name)
                    if recipe.package_name is not None
                    else naming.package_name(source.repo, codebook, bits, mc=False, widths=mixed,
                                             core_code=recipe.core_code))
            rows.append(Package(codebook, bits, name, recipe.output / name, Path(root) / "packages" / name, None,
                                mixed))
        return rows
    for codebook, bits in recipe.variants():
        refits = (False, True) if recipe.refit_scales else (None,)
        for refit, widths in itertools.product(refits, recipe.expert_widths or (None,)):
            name = (naming.fitq2_width_map_name(source.repo, bits, core_codes=(recipe.core_code,),
                                                package_name=recipe.package_name)
                    if recipe.package_name is not None and recipe.core_code is not None
                    else naming.package_name(source.repo, codebook, bits, mc=mc, refit=bool(refit), widths=widths,
                                             core_code=recipe.core_code))
            rows.append(Package(codebook, bits, name, recipe.output / name, Path(root) / "packages" / name, refit,
                                widths))
    return rows


def _package(recipe, source, root, codebook):
    """The one package ``verify`` checks: named by ``--codebook`` (a codebook with one package in
    the recipe, or a package name), or the recipe's only one."""
    rows = packages(recipe, source, root)
    if codebook is None and len(rows) == 1:
        return rows[0]
    named = [row for row in rows if row.name == codebook]
    by_codebook = [row for row in rows if row.codebook == codebook]
    if named or len(by_codebook) == 1:
        return (named or by_codebook)[0]
    raise ValueError(f"name one of the recipe's packages with --codebook (a codebook with one package, or a "
                     f"package name): {[row.name for row in rows]}")


def tool_commit():
    """The checkout commit that ran: ``git rev-parse HEAD``, or ``MCQ_TOOL_COMMIT`` where the container
    cannot see the Git metadata (a worktree's common directory is not mounted)."""
    import subprocess
    root = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return dict(commit=head, dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        commit = os.environ.get("MCQ_TOOL_COMMIT")
        return dict(commit=commit, dirty=None, recorded_by="MCQ_TOOL_COMMIT") if commit else None


def _source(recipe):
    """The recipe's snapshot, refused up front when it is missing or incomplete (a hub-cache tidy can
    remove a non-main revision): every shard the index names must be a readable file."""
    from . import source as sourcing
    if not recipe.source.is_dir():
        raise ValueError(f"the recipe's source snapshot is missing: {recipe.source} (restore that revision "
                         "into the hub cache, e.g. nest hf download REPO --revision REV, before running)")
    # The Hugging Face index, or a Mistral-native checkpoint's (consolidated-*.safetensors).
    index = next((path for path in (recipe.source / name for name in ("model.safetensors.index.json",
                                                                      "consolidated.safetensors.index.json"))
                  if path.is_file()), None)
    if index is not None:
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        missing = [name for name in shards if not (recipe.source / name).is_file()]
        if missing:
            raise ValueError(f"the recipe's source snapshot is incomplete: {len(missing)} of {len(shards)} "
                             f"indexed shards are missing or dangling, e.g. {missing[0]}")
    return sourcing.SnapshotSource(recipe.source.resolve(strict=True))


def long_context_mode(recipe, adapter_class):
    """How the panel's long documents are rendered: the recipe's ``long_context``. Whole documents only through an
    adapter that declares it computes them as the engine does (``Adapter.whole_documents``)."""
    if recipe.long_context == "full" and not getattr(adapter_class, "whole_documents", False):
        raise ValueError(
            f"adapter {recipe.adapter} does not declare whole-document calibration: compute attention over whole "
            f"records in query blocks with the family's own selection (indexer/top-k, sliding windows), memory "
            f"bounded, pilot through the first long-attention layer, a layer probe past the selection cutoff, "
            f"then set whole_documents = True (docs/quantization/adding-a-family.md)")
    return recipe.long_context


def _panel_v5_records(corpus, recipe, manifest_sha256):
    """Panel v5's rows and what a package records of them. Its one split is the calibration's: the probe and the records
    carried beside a pass read its rows as well. ``manifest_sha256`` never comes from the corpus itself."""
    from . import naming, panel_corpus, panel_v5
    if recipe.long_context != "full":
        raise ValueError("Panel v5 holds whole documents: it needs long_context = \"full\"")
    if manifest_sha256 is None:
        raise ValueError("Panel v5 needs panel_manifest_sha256 in the recipe: `mcq corpus` prints it")
    source = _source(recipe)
    records = panel_corpus.load_v5_token_records(corpus, checkpoint=source.repo, revision=source.revision,
                                                 manifest_sha256=manifest_sha256)
    components = {}
    for row in records:
        entry = components.setdefault(row["component"], dict(count=0, tokens=0))
        entry["count"] += 1
        entry["tokens"] += len(row["input_ids"])
    model_type = json.loads((source.snapshot / "config.json").read_text())["model_type"]
    manifest = json.loads((corpus / "manifest.json").read_text())
    return records, dict(components=components, chat=panel_v5.rendering(model_type, manifest), dataset=dict(
        repo_id=naming.PANEL_V5_DATASET, revision=naming.PANEL_V5_REVISION,
        sha256sums_sha256=naming.PANEL_V5_SHA256SUMS, manifest_sha256=manifest_sha256))


def _records(root, recipe, split):
    """A prepared panel split, in corpus order, pinned to the recipe's panel revision."""
    from . import adapters
    from . import naming, panel_corpus
    corpus = Path(root) / "corpus"
    if recipe.panel_revision == naming.PANEL_V5_REVISION:
        long_context_mode(recipe, adapters.load(recipe.adapter))
        return _panel_v5_records(corpus, recipe, recipe.panel_manifest_sha256)
    manifest = json.loads((corpus / "manifest.json").read_text())
    pin = panel_corpus.panel_pin(recipe.panel_revision)
    if manifest["dataset"].get("revision") != pin.revision or manifest["dataset"].get("repo_id") != pin.repo_id:
        raise ValueError("the prepared corpus was rendered from a different panel revision")
    return panel_corpus.load_token_records(corpus, split, full=True,
                                           long_context_mode=long_context_mode(recipe, adapters.load(recipe.adapter))), manifest


def _options(recipe, expert_bits=None):
    """The adapter's options. A FITQ 2.0 recipe supplies a core width so adapters expose all core modules."""
    from . import fitq2
    core_code = getattr(recipe, "core_code", None)
    if core_code is not None or getattr(recipe, "width_map", None) is not None:
        code = core_code or fitq2.DEFAULT_CORE_CODE
        core = (fitq2.DENSE_CORE_CODES[code],)
        bits = expert_bits if expert_bits is not None else (recipe.expert_bits if recipe.expert_bits is not None else 4)
        return dict(core_widths=core, expert_bits=bits)
    return dict(core_widths=recipe.core_widths,
                expert_bits=recipe.expert_bits if expert_bits is None else expert_bits)


def _resolve_width_map(recipe, adapter_class, source):
    """Load and resolve ``recipe.width_map`` against the full adapter (so pilots and probes share one complete map)."""
    if getattr(recipe, "width_map", None) is None:
        return None
    from . import width_map as width_maps
    loaded = width_maps.WidthMap.load(recipe.width_map)
    if loaded.sha256 != recipe.width_map_sha256:
        raise ValueError(f"width map {recipe.width_map} changed on disk since recipe load")
    whole = adapter_class(source, [], **_options(recipe))
    return loaded.resolve(whole)


def _pilot(adapter_class, source, recipe, layers):
    if layers is None:
        return None
    adapter = adapter_class(source, [], **_options(recipe))
    # Bounded by the decoder layers, not the unit list (which also holds the embedding, the head
    # and drafter units): a pilot is always strictly shorter than the decoder and never a package.
    if type(layers) is not int or not 0 < layers < adapter.layers:
        raise ValueError(f"--layers must be between 1 and {adapter.layers - 1}: a pilot is shorter than "
                         f"the {adapter.layers}-layer decoder")
    hook = getattr(adapter, "pilot_units", None)
    if hook is not None:
        return hook(layers)
    return adapter.units()[:1 + layers]


def _output_key(recipe, package):
    """The package's key in the journal's per-unit evidence: its codebook, with the expert width
    when that differs from the recipe's (two packages of one codebook) or the widths of a mix, and ``-refit`` for the
    refitted one of a pair."""
    key = package.codebook
    if recipe.width_map is not None:
        return key
    if recipe.core_code is not None and recipe.expert_widths is not None:
        # Every package of a FITQ 2.0 pass by its widths, and a mix by its target too (mixes of the same widths).
        key += f"-k{'-'.join(map(naming.width_tag, package.widths or (package.expert_bits,)))}"
        return key + (f"m{naming.width_tag(package.expert_bits)}" if package.widths else "")
    if package.widths is not None:
        key += f"-k{'-'.join(map(naming.width_tag, package.widths))}"
    elif package.expert_bits != recipe.expert_bits:
        key += f"-k{naming.width_tag(package.expert_bits)}"
    return key + ("-refit" if package.refit else "")


def _planned(adapter_class, source, recipe, adapter, units, bits):
    """The adapter a package's file plan comes from: the pass's own, or for a package whose experts
    take another width the same units at that width (the plan reads geometry only)."""
    if bits == recipe.expert_bits or recipe.expert_widths is not None:
        return adapter
    return adapter_class(source, [], units=units, **_options(recipe, bits))


def _plan(recipe, adapter, codebook, widths=None):
    """The EXL3 file plan; a plain package exactly when the recipe asks for one. ``widths``: the
    package's, when it is a mix."""
    from . import writer
    mix = None if widths is None else allocate.Split(
        widths, recipe.expert_target, allocate.matrices(adapter), codebook)
    plan = writer.Plan(adapter, codebook, mix=mix)
    if plan.plain != (not recipe.core_widths):
        raise ValueError(f"core widths {list(recipe.core_widths)} but the adapter plans "
                         f"{'no' if plan.plain else 'a'} quantized core")
    return plan


def _package_plans(recipe, adapter_class, source, adapter, units, rows, codecs, *, resolved=None):
    """Every package's file plan, and its split of routed-expert widths (None: one width), by package name. A FITQ 2.0
    pass with any mix gives every package a ``Ladder``, a plain one too (one width): the pass then chooses and encodes
    every layer once for all of them. A width-map pass plans every module's exact code up front with no ``Ladder``."""
    from . import fitq2
    if not recipe.is_fitq2:
        plans = {row.name: _plan(recipe, _planned(adapter_class, source, recipe, adapter, units, row.expert_bits),
                                 codecs[row.codebook].codebook, row.widths) for row in rows}
        return plans, {name: plan.mix for name, plan in plans.items()}
    if recipe.width_map is not None:
        if resolved is None:
            resolved = _resolve_width_map(recipe, adapter_class, source)
        plans = {row.name: fitq2.Plan.from_adapter(adapter, width_map=resolved) for row in rows}
        codecs[fitq2.CODEBOOK].bind(plans.values())
        return plans, {row.name: None for row in rows}
    routed = fitq2.has_routed_experts(adapter)
    mixed = any(row.widths for row in rows)
    if not routed and (mixed or recipe.expert_widths is not None):
        raise ValueError("a dense-only checkpoint has no routed experts to mix")
    matrices = allocate.matrices(adapter) if mixed else None
    plans, splits = {}, {}
    for row in rows:
        codec = codecs[row.codebook]
        if not routed and row.expert_bits != fitq2.DENSE_CORE_CODES[recipe.core_code]:
            raise ValueError(f"dense-only FITQ 2.0 width {row.expert_bits} differs from core_code "
                             f"{recipe.core_code} ({fitq2.DENSE_CORE_CODES[recipe.core_code]} bits)")
        splits[row.name] = allocate.Ladder(row.widths or (row.expert_bits,), row.expert_bits, matrices, codec) \
            if mixed else None
        subject = adapter if row.widths or row.expert_bits == recipe.expert_bits else adapter_class(
            source, [], units=units, **_options(recipe, row.expert_bits))
        plans[row.name] = fitq2.Plan.from_adapter(subject, core_code=recipe.core_code,
                                                  mix=splits[row.name] if row.widths else None)
    codecs[fitq2.CODEBOOK].bind(plans.values())
    return plans, splits


def _identity(recipe, root, source, adapter, **scope):
    """Everything that decides the numbers: source, corpus, recipe, contract, the fork and the
    adapter's vendor pins, and the numeric source files. ``scope`` adds a run's unit list."""
    from . import calibrate, distortion, encode, fitq2, fork, journal as journaling, predict, width_map as width_maps
    return journaling.numeric_identity(
        source=source.identity(), corpus=journaling.file_digest(Path(root) / "corpus/manifest.json"),
        recipe=dict(recipe.identity(), pins=adapter.pins(), **scope), fork_pin=fork.pin(),
        numeric_files=[calibrate.__file__, encode.__file__, *adapter.numeric_files,
                       *([fitq2.__file__] if recipe.is_fitq2 else []),
                       *([width_maps.__file__] if recipe.width_map is not None else []),
                       *([] if recipe.expert_widths is None else [allocate.__file__, predict.__file__])
                       + ([distortion.__file__, distortion.TABLE] if recipe.core_code is not None and recipe.expert_widths else [])],
        contract=recipe.contract().identity())


def corpus(recipe, root, panel):
    """Render the pinned panel with the checkpoint's own tokenizer into ``root/corpus``."""
    from . import adapters
    from . import naming, panel_corpus
    adapter, source = adapters.load(recipe.adapter), _source(recipe)
    if recipe.panel_revision == naming.PANEL_V5_REVISION:
        from . import panel_v5
        long_context_mode(recipe, adapter)
        if getattr(adapter, "tokenizer", None) is not None:
            raise ValueError(f"{recipe.adapter} has its own tokenizer loader, which Panel v5's rendering does not know")
        output = Path(root) / "corpus"
        # The panel file is checked against its pinned hash, and the manifest's bytes come from its rendering.
        digest = panel_v5.prepare_panel_v5(source.snapshot, Path(panel) / "calibration.jsonl", output,
                                           source_repo=source.repo)["manifest_sha256"]
        if recipe.panel_manifest_sha256 not in (None, digest):
            raise ValueError(f"the rendered manifest has SHA-256 {digest}, not the recipe's panel_manifest_sha256")
        return dict(_panel_v5_records(output, recipe, digest)[1], panel_manifest_sha256=digest)
    # A family whose checkpoint has no fast tokenizer names its own loader and the files it reads, and, without any
    # tokenizer.json, the encoder of the raw-text rows.
    native, raw = getattr(adapter, "tokenizer", None), getattr(adapter, "standard_encoder", None)
    tokenizer = {} if native is None else dict(tokenizer=native(source.snapshot), assets=adapter.tokenizer_assets,
                                               standard_tokenizer=getattr(adapter, "standard_tokenizer", None),
                                               standard_encoder=None if raw is None else raw(source.snapshot))
    manifest = panel_corpus.prepare_panel_corpus(
        source.snapshot, panel, Path(root) / "corpus", source_repo=source.repo, source_revision=source.revision,
        chat_kwargs=adapter.chat, panel_revision=recipe.panel_revision, full=True, long_context_mode=long_context_mode(recipe, adapter),
        heldout_length_witness=getattr(adapter, "heldout_length_witness", None), **tokenizer)
    return dict(dataset=manifest["dataset"], components=manifest["components"])


def audit(recipe, root, *, layers=None):
    """Roles for every source tensor, the planned files and the working set. Reads headers only."""
    import torch
    from . import adapters
    adapter_class, source = adapters.load(recipe.adapter), _source(recipe)
    prompts = []
    if (Path(root) / "corpus/manifest.json").exists():
        prompts = [torch.tensor(row["input_ids"]) for row in _records(root, recipe, "calibration")[0]]
    scope = _pilot(adapter_class, source, recipe, layers)
    adapter = adapter_class(source, prompts, units=scope, **_options(recipe))
    report = adapter.audit()
    resolved = _resolve_width_map(recipe, adapter_class, source)
    rows = {}
    listed = packages(recipe, source, root, resolved=resolved, adapter=adapter)
    plans, _ = _package_plans(recipe, adapter_class, source, adapter, scope, listed,
                              {package.codebook: package.codec() for package in listed}, resolved=resolved)
    for package in listed:
        plan = plans[package.name]
        stacks = {}
        for filename in plan.files:
            row = stacks.setdefault((plan.group if recipe.is_fitq2 else plan.stacks)[filename], dict(files=0, bytes=0))
            row["files"] += 1
            row["bytes"] += plan.sizes[filename]
        rows[package.name] = dict(codebook=package.codebook, expert_bits=package.expert_bits,
                                  output=str(package.output), repo=package.repo,
                                  output_bytes=plan.total_bytes, stacks=stacks)
    kind = "fitq2" if recipe.is_fitq2 else "plain" if plan.plain else "mc"
    output_bytes = sum(row["output_bytes"] for row in rows.values())
    report.update(kind=kind, views=[] if recipe.is_fitq2 else list(plan.views), packages=rows,
                  output_bytes=output_bytes,
                  working_set=adapter.working_set(profiles.profile(recipe.contract().host_class).workers)
                  if prompts else None)
    if resolved is not None:
        wm_audit = resolved.audit_summary()
        summary = {
            "package": listed[0].name,
            "output_bytes": output_bytes,
            "expert_bpw": wm_audit["expert_bpw"],
            "blended_bpw": wm_audit["blended_bpw"],
            "target_bpw": wm_audit["target_bpw"],
            "predicted_bpw": wm_audit["predicted_bpw"],
            "embedding_encoding": wm_audit["embedding_encoding"],
            "vision_encoding": wm_audit["vision_encoding"],
            "max_layer_codes": wm_audit["max_layer_codes"],
            "explicit_override_count": wm_audit["explicit_override_count"],
            "defaulted_module_count": wm_audit["defaulted_module_count"],
            "default_source_counts": wm_audit["default_source_counts"],
            "module_counts": wm_audit["module_counts"],
            "vision_counts": wm_audit["vision_counts"],
        }
        ordered = {"summary": summary}
        for key in sorted(report):
            ordered[key] = report[key]
        ordered["width_map"] = wm_audit
        return ordered
    return report


def _indexed(device):
    """``device`` with its index: a bare ``cuda`` is ``cuda:0``, which ``torch.cuda.set_device`` needs."""
    return "cuda:0" if str(device) == "cuda" else device


def _pass(recipe, root, source, scope, *, resolved=None):
    """What a run holds: the calibration rows and manifest, the packages with one codec per codebook (those with and
    without the refit share it), and the adapter over the calibration rows."""
    import torch
    from . import adapters
    adapter_class = adapters.load(recipe.adapter)
    records, manifest = _records(root, recipe, "calibration")
    if resolved is None and getattr(recipe, "width_map", None) is not None:
        resolved = _resolve_width_map(recipe, adapter_class, source)
    adapter = adapter_class(source, [torch.tensor(row["input_ids"]) for row in records], units=scope,
                            **_options(recipe))
    rows = packages(recipe, source, root, resolved=resolved, adapter=adapter)
    codecs = {row.codebook: row.codec(recipe.refit_scales) for row in rows}
    return records, manifest, rows, codecs, adapter


def _outputs(recipe, rows, codecs, sinks, splits=None, *, resolved=None):
    """The pass's outputs. Only one with a sink is a mix (``splits``, by package name): the probe writes nothing and runs
    every layer at one width. A width-map run passes its fixed per-module and vision widths on every output."""
    from . import calibrate
    if not sinks and recipe.expert_widths is not None:
        rows = rows[:1]
    widths = None if resolved is None else resolved.module_bits
    vision_widths = None if (resolved is None or not sinks) else (resolved.vision_bits or None)
    return [calibrate.Output(codecs[row.codebook], sinks.get(row.name),
                             expert_bits=row.expert_bits if recipe.expert_widths is None or not row.widths and sinks
                             else recipe.expert_bits,
                             name=_output_key(recipe, row), scales={None: None, False: "plain", True: "refit"}[row.refit],
                             mix=(splits or {}).get(row.name) if row.name in sinks else None,
                             widths=widths, vision_widths=vision_widths)
            for row in rows]


def probe(recipe, root, *, device, workers=None, budgets=None, gpu_share=profiles.GPU_SHARE):
    """The layer probe alone, for every layer kind of the checkpoint; ``run`` then finds its receipt."""
    gpu_memory, source = profiles.limit_gpu(_indexed(device), gpu_share), _source(recipe)
    resolved = None
    if getattr(recipe, "width_map", None) is not None:
        from . import adapters
        resolved = _resolve_width_map(recipe, adapters.load(recipe.adapter), source)
    _, _, rows, codecs, adapter = (_pass(recipe, root, source, None) if resolved is None
                                   else _pass(recipe, root, source, None, resolved=resolved))
    adapter.audit()
    return (_probe(recipe, Path(root).resolve(), _indexed(device), workers, budgets, gpu_memory, source, rows, codecs,
                   adapter)
            if resolved is None else
            _probe(recipe, Path(root).resolve(), _indexed(device), workers, budgets, gpu_memory, source, rows, codecs,
                   adapter, resolved=resolved))


def _probe(recipe, root, device, workers, budgets, gpu_memory, source, rows, codecs, adapter, *, resolved=None):
    """The receipt in the run root when it belongs to this source, recipe, contract, corpus, code, worker count and card;
    else the working set admitted from its calculation, then the probe."""
    from . import journal as journaling, probe as probing
    contract = recipe.contract()
    profile = profiles.profile(contract.host_class)
    workers = profile.workers if workers is None else workers
    binding = dict(identity=journaling.digest(_identity(recipe, root, source, adapter)), gpu_memory=gpu_memory,
                   workers=workers)
    path = root / probing.RECEIPT
    receipt = json.loads(path.read_text()) if path.exists() else {}
    if receipt.get("binding") == binding:
        return receipt
    # The probe reads a layer of every kind, also where a pilot's adapter stops before it.
    whole = type(adapter)(source, [], **_options(recipe))
    read_plan = [group for unit in whole.units() for group in whole.read_plan(unit)]
    if resolved is None:
        _admit_memory(adapter, read_plan, profile, workers, device, budgets)
    else:
        _admit_memory(adapter, read_plan, profile, workers, device, budgets, resolved=resolved)
    return probing.run(type(adapter), source, adapter.prompts, root,
                       outputs=_outputs(recipe, rows, codecs, {}, resolved=resolved),
                       contract=contract, profile=profile, device=device, workers=workers,
                       options=_options(recipe), binding=binding)


def _budgets(profile, device):
    import torch
    budgets = dict(mem_available=profiles.mem_available(), container_remaining=profiles.container_remaining())
    if profile.name == "discrete":
        free, total = torch.cuda.mem_get_info(device)         # free of this process and of every other on the card
        budgets["device_free"] = profiles.device_budget(
            free, total, torch.cuda.memory_reserved(device), wsl2="microsoft" in os.uname().release.lower())
    budgets["device_cap"] = profiles.gpu_cap(device)
    return budgets


def _embed_width_map_owners(adapter, resolved, read_plan, *, plans=None):
    """Peak device and host byte owners of the ``embed`` phase when a width map enables ``int8row``
    embedding or weight-only vision quantization."""
    from . import fitq2, source as sourcing
    device_owners, host_owners = {}, {}
    if read_plan:
        host_owners["prefetch"] = sourcing.default_ram_window(read_plan)
    if resolved.embedding_name in adapter.inventory:
        emb = adapter.inventory[resolved.embedding_name]
        # Main calibration pass and carried held-out forward each materialize an owned copy of the
        # embedding table on device during ``embed`` (~2.4 GiB on GLM-5.3-Flash) while int8row
        # embedding encoding and/or weight-only vision quantization run in the same unit.
        device_owners["embed_weights"] = 2 * emb.nbytes
        if resolved.embedding == "int8row":
            rows, cols = emb.shape
            # Output u8 + f16 scales + one 4096-row FP32 chunk scratch on host.
            host_owners["int8row_embed"] = rows * cols + 2 * rows + min(rows, 4096) * cols * 4
    embed_deferred = max(
        (sum(fitq2._nbytes(plan.records[n]["dtype"], plan.records[n]["shape"])
             for n in plan.deferred if plan.records[n]["unit"] == "embed")
         for plan in (plans or ()) if hasattr(plan, "deferred")),
        default=0,
    )
    if embed_deferred:
        host_owners["deferred_exact"] = embed_deferred
    q_vis = resolved.quantized_vision
    if q_vis:
        max_k = max_n = src_bytes = enc_bytes = 0
        for name, code in q_vis.items():
            ext = adapter.inventory[name]
            n, k = int(ext.shape[0]), int(ext.shape[1])
            max_k, max_n = max(max_k, k), max(max_n, n)
            src_bytes += ext.nbytes
            bits = 8 if code == "plain8" else fitq2.CODES[code]["bits"]
            enc_bytes += int(n * k * bits // 8) + 4 * n + n // 8
        host_owners["vision_stage"] = src_bytes + enc_bytes
        device_owners["vision_hessian"] = 4 * max_k * max_k
        device_owners["vision_encode"] = 2 * 4 * max_k * max_n + 4 * 8 * max_k * max_k
    return device_owners, host_owners


def _admit_memory(adapter, read_plan, profile, workers, device, budgets, *, plans=None, resolved=None):
    """Fail closed before anything is allocated: named memory owners, from geometry. Budgets are injectable."""
    import torch
    from . import source as sourcing
    budgets = _budgets(profile, device) if budgets is None else budgets
    working = adapter.working_set(workers)
    # Host owners: the prefetch RAM window, adapter host buffers, PyTorch's pinned staging cache retention,
    # and any deferred exact tensors held until seal.
    host = dict(working.get("host") or {}, **(dict(prefetch=sourcing.default_ram_window(read_plan)) if read_plan else {}))
    if host.get("record_staging", 0) > 0 and torch.device(device).type == "cuda":
        # RecordStore staging buffers grow by powers of two (64 MiB..1 GiB) with pin_memory=True on CUDA;
        # PyTorch's CachingHostAllocator retains freed smaller buckets across the process (~2x live total).
        host["pinned_staging_cache"] = host["record_staging"]
    deferred = sum(plan.deferred_exact_bytes() for plan in (plans or ()) if hasattr(plan, "deferred_exact_bytes"))
    if deferred:
        host["deferred_exact"] = deferred
    if resolved is not None and (resolved.embedding == "int8row" or resolved.quantized_vision):
        emb_dev, emb_host = _embed_width_map_owners(adapter, resolved, read_plan, plans=plans)
        if emb_dev or emb_host:
            profiles.admit(profile, device_owners=emb_dev, host_owners=emb_host,
                           mem_available=budgets["mem_available"],
                           container_remaining=budgets.get("container_remaining"),
                           device_free=budgets.get("device_free"), device_cap=budgets.get("device_cap"))
    return profiles.admit(profile, device_owners=dict(working["device"]), host_owners=host,
                          mem_available=budgets["mem_available"], container_remaining=budgets.get("container_remaining"),
                          device_free=budgets.get("device_free"), device_cap=budgets.get("device_cap"))


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())


def _admit(journal, adapter, plans, read_plan, profile, workers, recipe, root, device, budgets, *, resolved=None):
    """Fail closed before the probe and layer 0: the memory and the disk peak. Returns the device bytes that
    Hessians may wait in, whether a layer's attention outputs fit in host memory, and whether the device can write a
    boundary while it encodes (``calibrate.CausalPass``)."""
    from . import source as sourcing
    memory = _admit_memory(adapter, read_plan, profile, workers, device, budgets, plans=plans, resolved=resolved)
    free_bytes = (budgets or {}).get("disk_free") or {str(path): shutil.disk_usage(path).free
                                                      for path in (root, recipe.output)}
    committed, working = journal.committed(), adapter.working_set(workers)
    root_disk = dict(working["disk"], prefetch=sourcing.default_disk_window(read_plan))
    # On resume, durable cross-unit stores and the sealed activation edge already occupy space on ``root``;
    # deduct their existing bytes so resume does not double-count them against ``disk_free``.
    existing_stores = _dir_bytes(journal.root / "stores")
    if existing_stores:
        for key in sorted(root_disk):
            if key in ("edge", "scratch", "prefetch"):
                continue
            deduct = min(root_disk[key], existing_stores)
            root_disk[key] -= deduct
            existing_stores -= deduct
            if not existing_stores:
                break
    existing_edge = _dir_bytes(journal.root / "edge")
    if existing_edge and "edge" in root_disk:
        root_disk["edge"] = max(0, root_disk["edge"] - min(root_disk["edge"], existing_edge))
    disk = {str(recipe.output): dict(output=sum(plan.total_bytes for plan in plans) - sum(committed.values())),
            str(root): root_disk}
    if os.stat(root).st_dev == os.stat(recipe.output).st_dev:
        disk = {str(root): {**disk[str(recipe.output)], **disk[str(root)]}}
    for path, owners in disk.items():
        free = free_bytes[path] if isinstance(free_bytes, dict) else free_bytes
        if sum(owners.values()) > free:
            raise sourcing.InsufficientDisk(f"{path} cannot hold {sum(owners.values())} bytes (free {free}): {owners}")
    spare = {row["pool"]: row["available"] - row["required"] for row in memory["pools"]}
    in_memory = _attention_in_memory(memory, working)
    spare.pop("host RAM", None)
    room, boundary = max(0, min(spare.values()) - UNPLANNED_BYTES), BOUNDARY_RECORDS * _record_bytes(adapter, working)
    beside = room >= boundary
    journal.event("admission", memory=memory, disk=disk, attention_in_memory=in_memory, boundary=boundary,
                  beside_encode=beside)
    return room - boundary * beside, in_memory, beside


# Host RAM headroom reserved above base owners + attention store before enabling optional in-memory attention
# memfd, covering Python/PyTorch/CUDA host runtime overhead and allocator fragmentation.
ATTENTION_RAM_HEADROOM = 4 << 30


def _attention_in_memory(memory, working) -> bool:
    """Whether ``working['attention']`` fits cleanly in host RAM above base owners and runtime headroom."""
    attention = working.get("attention", 0)
    if attention <= 0:
        return False
    host_pool = next((row for row in memory["pools"] if row["pool"] == "host RAM"), None)
    if host_pool is None:
        return False
    return host_pool["required"] + attention + ATTENTION_RAM_HEADROOM <= host_pool["available"]


FITQ2_RECEIPT = "verify-fitq2.json"      # under a package's receipts: the run's verify-fitq2 report
BOUNDARY_RECORDS = 6       # device bytes of one record's way through ``finish``, in its own size at the boundary
# Twice the 5.8 GiB by which real Qwen4 layers peaked above the plan (30.2 GiB allocated, 24.4 planned; one width, 4 workers,
# 2026-12-17): the plan counts the bank, the Hessians and the weights, not what an encode needs while it runs. The other half is
# for a larger family and for free memory in pieces.
UNPLANNED_BYTES = 12 << 30


def _record_bytes(adapter, working):
    """The longest record at a layer boundary, of which ``working`` counts two whole ones."""
    lengths = [ids.numel() for ids in adapter.prompts]
    return working["disk"]["edge"] // 2 * max(lengths) // sum(lengths)


def _reply_ref(root, adapter, records, dataset, commit):
    """The pass's reply-reference sidecar under ``ROOT/reply-ref/output``, one for all its packages, from the sums its
    layers sealed: ``(manifest entry, sidecar path)``."""
    from . import reply_ref
    receipt = reply_ref.finalize(root / "reply-ref", reply_ref.routed_layers(adapter),
                                 source=dict(repo=adapter.source.repo, revision=adapter.source.revision),
                                 dataset=dataset, tokens=sum(len(row["input_ids"]) for row in records), commit=commit)
    return receipt["entry"], root / "reply-ref/output" / reply_ref.SIDECAR


@contextmanager
def _output_fence(output):
    """Fence flat and named packages through journal close or verification.

    Lock existing directories immediately. Invalid pilots must never create
    output, so acquire any missing locks at first access after the probe.
    """
    output = output.resolve()
    with ExitStack() as locks:
        checks = {}

        def acquire(*, existing_only=False, create=False):
            for path in (output.parent, output):
                if path in checks:
                    checks[path]()
                elif not existing_only or path.exists():
                    if create:
                        path.mkdir(parents=True, exist_ok=True)
                    checks[path] = locks.enter_context(package_fence(path))

        acquire(existing_only=True)
        yield acquire


def run(recipe, root, *, device, layers=None, workers=None, witness=False, budgets=None, hooks=None,
        gpu_share=profiles.GPU_SHARE):
    """Run or resume the causal pass; a complete pass ends with every package's metadata.

    One pass writes one package per recipe codebook from the same calibration. An MC pass also accumulates the
    reply-reference sums (``calibrate.DownInputMean``) as it replays each layer's experts; every package of a complete
    one gets the sidecar they make."""
    gpu_memory = profiles.limit_gpu(_indexed(device), gpu_share)
    with _output_fence(recipe.output) as acquire:
        return _run(recipe, root, _indexed(device), layers, workers, witness, budgets, hooks, gpu_memory, acquire)


def _report_hung(journal, progress, reason, **fields):
    """A run that goes no further: say what every thread was encoding, write all stacks beside the journal and keep the open
    layer's input (hard links, the last one only)."""
    from . import encode
    encodes = dict(encode.open_encodes)
    journal.event("stop", **progress, encodes=encodes, **fields)
    with (journal.root / "stalled-stacks.txt").open("a") as file:
        file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {json.dumps(dict(progress, **fields))}\n")
        file.flush()
        faulthandler.dump_traceback(file, all_threads=True)
    print(f"mcq: stopped, {reason}; encoding: {json.dumps(encodes) if encodes else 'nothing'}; "
          f"stacks in {journal.root / 'stalled-stacks.txt'}", file=sys.stderr, flush=True)
    try:
        shutil.rmtree(journal.root / "stalled-edge", ignore_errors=True)
        shutil.copytree(journal.root / "edge", journal.root / "stalled-edge", copy_function=os.link)
    except OSError as error:
        print(f"mcq: the open layer's input is not kept: {error}", file=sys.stderr, flush=True)


def _stop_stalled(journal, progress):
    """A run without progress: report it, then stop."""
    _report_hung(journal, progress, f"no progress in {progress}")
    _thread.interrupt_main()


def _stop_overdue(journal, progress, late):
    """A batch far over its usual time: report it. The watchdog then ends the process, since a hung kernel cannot be stopped."""
    batches = "; ".join(f"{row['matrices']} matrices at {row['bits']} bits run for {row['seconds']:.0f} s (limit {row['limit']:.0f} s)"
                        for row in late.values())
    _report_hung(journal, progress, f"a batch does not end in {progress}: {batches}. Run the same command again: it goes on "
                                    "after the last sealed layer", overdue=late)


def _run(recipe, root, device, layers, workers, witness, budgets, hooks, gpu_memory, acquire):
    import torch
    from . import (adapters, calibrate, encode, fitq2, fitq2_verify, heldout, journal as journaling, reply_ref,
                   verify as verifying, writer)
    root = Path(root).resolve()
    adapter_class, source = adapters.load(recipe.adapter), _source(recipe)
    scope = _pilot(adapter_class, source, recipe, layers)
    resolved = _resolve_width_map(recipe, adapter_class, source)
    records, manifest, rows, codecs, adapter = (_pass(recipe, root, source, scope) if resolved is None
                                                else _pass(recipe, root, source, scope, resolved=resolved))
    adapter.audit()
    contract = recipe.contract()
    profile = profiles.profile(contract.host_class)
    plans, splits = _package_plans(recipe, adapter_class, source, adapter, scope, rows, codecs, resolved=resolved)
    fitq = recipe.is_fitq2
    identity = _identity(recipe, root, source, adapter, units=adapter.units())
    provenance = dict(schema="cuteafd-mcq-v1", identity=journaling.digest(identity),
                      source=dict(repo=source.repo, revision=source.revision), fork=identity["fork"],
                      recipe=recipe.identity(), contract=identity["contract"], dataset=manifest["dataset"],
                      components=manifest["components"], corpus_manifest_xxh3_128=identity["corpus"],
                      activations=calibrate.ACTIVATIONS, tool=tool_commit(),
                      **({"chat": dict(manifest.get("chat") or adapter.chat)} if getattr(adapter, "chat", None) else {}),
                      **({"width_map": resolved.summary()} if resolved is not None else {}),
                      **({} if gpu_memory is None else {"gpu_memory": gpu_memory}))
    has_routed = bool(reply_ref.routed_layers(adapter))
    sums = None if (not has_routed or (not fitq and plans[rows[0].name].plain)) else reply_ref.LayerSums(
        root / "reply-ref/layers", reply_ref.decoder_units(adapter))
    # Resolved before layer 0: the sidecar of a complete pass names its producer.
    commit = reply_ref.producer_commit((provenance["tool"] or {}).get("commit")) if sums and adapter.complete else None
    acquire(create=True)
    files = [f"{row.name}/{filename}" for row in rows for filename in plans[row.name].files]
    journal = journaling.Journal(root / "journal", recipe.output, identity, files)
    if fitq:
        sinks = {row.name: fitq2.Writer(journal, plans[row.name], adapter, directory=row.name,
                                        provenance=dict(provenance, codebook=row.codebook, expert_bits=row.expert_bits,
                                                        fitq_keep=codecs[row.codebook].options["fitq_keep"],
                                                        **({"expert_widths": list(row.widths)} if row.widths else {})))
                 for row in rows}
    else:
        sinks = {row.name: writer.Writer(journal, plans[row.name], adapter,
                                         codecs[row.codebook].codebook, directory=row.name,
                                         provenance=dict(provenance, codebook=row.codebook, expert_bits=row.expert_bits,
                                                         **({} if row.refit is None else {"scale_refit": row.refit})))
                 for row in rows}
    mix = next((split for split in splits.values() if split is not None), None)
    read_plan = [group for unit in adapter.units() if unit not in journal.sealed
                 for group in calibrate.read_plan(adapter, unit, mix=mix)]
    workers = profile.workers if workers is None else workers
    watchdog = None
    # A few held-out records travel beside the pass, in forwards of their own.
    probes = [torch.as_tensor(ids) for ids in adapter.probes(_records(root, recipe, "heldout")[0])]
    carried = heldout.Carried(adapter_class(source, probes, units=scope, **_options(recipe)), journal, root / "heldout",
                              device)
    if journal.sealed:
        # Re-run idempotent post-seal cleanup before disk admission so a kill between seal and on_sealed
        # never strands persistent loop/topk stores on disk.
        on_sealed = getattr(adapter, "on_sealed", None)
        if on_sealed is not None:
            for sealed_unit in journal.sealed:
                on_sealed(sealed_unit, calibrate.UnitContext(
                    sealed_unit, torch.device(device), None, None,
                    persistent=lambda name: journal.root / "stores" / name))
        carried.cleanup_sealed(journal.sealed, journal.edge_unit)

    def seal(unit):
        if getattr(adapter, "is_forward_only", None) and adapter.is_forward_only(unit):
            return
        for sink in sinks.values():
            sink.seal(unit)
        if unit in carried.first:
            # A miss ends the run with the unit still open.
            journal.event("heldout", unit=unit, rows={
                row.name: verifying.heldout_fitq2(adapter, plans[row.name], row.output, root / "heldout", device=device,
                                                  units=[unit]) if fitq else
                verifying.heldout(adapter, plans[row.name], codecs[row.codebook], row.output, root / "heldout",
                                  device=device, units=[unit]) for row in rows})

    try:
        if sums is not None:
            sums.check(journal)
        if read_plan:
            if resolved is None:
                room, in_memory, beside = _admit(journal, adapter, list(plans.values()), read_plan, profile, workers,
                                                 recipe, root, device, budgets)
            else:
                room, in_memory, beside = _admit(journal, adapter, list(plans.values()), read_plan, profile, workers,
                                                 recipe, root, device, budgets, resolved=resolved)
            _probe(recipe, root, device, workers, budgets, gpu_memory, source, rows, codecs, adapter, resolved=resolved)
            watchdog = journaling.Watchdog(
                journal, lambda progress: (journal.event("stall", **progress),
                                           print(f"mcq: no progress in {progress}", file=sys.stderr, flush=True)),
                lambda progress: _stop_stalled(journal, progress), overdue=encode.overdue,
                on_overdue=lambda progress, late: _stop_overdue(journal, progress, late))
            with source.open(read_plan, root / "prefetch", pin=profile.pin) as prefetcher:
                calibrate.CausalPass(adapter, prefetcher, journal,
                                     _outputs(recipe, rows, codecs, sinks, splits, resolved=resolved),
                                     contract=contract, profile=profile, device=device, workers=workers,
                                     witness=witness, hooks=dict(hooks or {}, seal=seal),
                                     reply_ref=sums, carried=carried, mix_room=room,
                                     attention_in_memory=in_memory, beside_encode=beside).run()
        result = dict(status="pilot", units=journal.sealed, output=str(recipe.output),
                      packages={row.name: dict(codebook=row.codebook, expert_bits=row.expert_bits,
                                               output=str(row.output)) for row in rows})
        journal.progress(phase=journaling.FINISH, unit=None, step="headers")
        for sink in sinks.values():
            sink.fill_headers()
        if adapter.complete:
            journal.progress(phase=journaling.FINISH, unit=None, step="reply-ref")
            reply = None if sums is None else _reply_ref(root, adapter, records, manifest["dataset"], commit)
            result = dict(status="complete", output=str(recipe.output),
                          packages={row.name: dict(sinks[row.name].finalize(reply), codebook=row.codebook,
                                                   expert_bits=row.expert_bits,
                                                   repo=row.repo, receipts=str(row.receipts))
                                    for row in rows})
            if fitq:
                # Fail closed: a package that does not verify ends the run before run.json says it is complete.
                for row in rows:
                    report = fitq2_verify.verify(row.output, name=row.name, fork_decode=fitq2_verify.fork_decoder(),
                                                 progress=lambda step, name=row.name: journal.progress(
                                                     phase=journaling.FINISH, unit=name, step=f"verify {step}"))
                    report["inventory"] = publishing.fitq2_inventory(row.output)    # what release holds the files to
                    row.receipts.mkdir(parents=True, exist_ok=True)
                    journaling.atomic_json(row.receipts / FITQ2_RECEIPT, report)
                    result["packages"][row.name]["verify_fitq2"] = report["status"]
        journaling.atomic_json(root / "run.json", dict(result, identity=journal.key, provenance=provenance))
        return result
    finally:
        if watchdog is not None:
            watchdog.close()
        journal.close()


def verify(recipe, root, *, device, layers=None, codebook=None, planner=None, plan_arguments=(), exhaustive=False,
           baseline=None, gpu_share=profiles.GPU_SHARE):
    """One package (``codebook``): held-out bars from packed bytes; for a complete package also
    format, source bytes, the golden decode and, with ``planner``, the real loader: on all four MC
    views, or once on a plain package (whose native bytes are always compared exhaustively). The
    report goes to the package's receipt root, ``RUN_ROOT/packages/<name>/verification.json``."""
    profiles.limit_gpu(_indexed(device), gpu_share)
    with _output_fence(recipe.output) as acquire:
        return _verify(recipe, root, _indexed(device), layers, codebook, planner, plan_arguments, exhaustive, baseline, acquire)


def _verify(recipe, root, device, layers, codebook, planner, plan_arguments, exhaustive, baseline, acquire):
    from . import adapters, journal as journaling, verify as verifying, writer
    root = Path(root).resolve()
    adapter_class, source = adapters.load(recipe.adapter), _source(recipe)
    package = _package(recipe, source, root, codebook)
    if recipe.is_fitq2:
        raise ValueError("a fitq2 package is verified by its run (verify-fitq2 on every package it finishes); check it "
                         "again with python -m quantization.mcq verify-fitq2 PACKAGE")
    codec = package.codec()
    options = _options(recipe, None if recipe.expert_widths is not None else package.expert_bits)
    subject = adapter_class(source, [], units=_pilot(adapter_class, source, recipe, layers), **options)
    plan = _plan(recipe, subject, codec.codebook, package.widths)
    done = json.loads((root / "run.json").read_text()) if (root / "run.json").exists() else {}
    if done.get("identity") != journaling.digest(_identity(recipe, root, source, subject, units=subject.units())):
        raise ValueError("this needs a finished run of the same source, recipe, numerics contract, pins, corpus, code "
                         "and layers in the run root")
    acquire()
    if plan.mix is not None:
        writer.decide_stored(plan, root / "journal/metrics" / package.name, subject.units())
    output = package.output
    report = dict(status="pilot-passed", output=str(output), codebook=package.codebook,
                  expert_bits=package.expert_bits, repo=package.repo,
                  source=source.identity(), loader="not run",
                  heldout=verifying.heldout(subject, plan, codec, output, root / "heldout", device=device))
    if subject.complete:
        report["package"] = (verifying.plain_package(subject, plan, codec.codebook, output) if plan.plain
                             else verifying.package(subject, plan, codec.codebook, output, exhaustive=exhaustive))
        report["golden_decode"] = [verifying.golden_decode(plan, codec.codebook, output, module, bits,
                                                           device=device)
                                   for module, bits in verifying.golden_modules(plan)]
        report["status"] = "loader-pending"
        if planner is not None:
            report["loader"] = (verifying.loader_plain(output, planner, plan_arguments) if plan.plain
                                else verifying.loader_views(plan, output, planner, plan_arguments))
            report["status"] = "passed"
    if subject.complete and baseline is not None:
        report["inventory"] = publishing.inventory(output, baseline)  # What ``publish`` checks.
    package.receipts.mkdir(parents=True, exist_ok=True)
    journaling.atomic_json(package.receipts / "verification.json", report)
    return report


_MIX_NUMERIC_FILES = frozenset({"allocate.py", "predict.py", "distortion.py", "fitq2_distortion.json"})
_FIXED_RECIPE_KEYS = ("adapter", "core_widths", "panel_revision", "activations", "long_context",
                      "refit_scales", "core_code", "width_map_canonical_sha256", "pins", "units")
_PACKAGE_RECIPE_KEYS = frozenset({"codebooks", "expert_bits", "expert_widths", "expert_target"})


def _recipe_package_specs(recipe_id):
    """Canonical per-package specification tuples from ``identity['recipe']``."""
    if recipe_id.get("width_map_canonical_sha256") is not None:
        return [("width_map", recipe_id["width_map_canonical_sha256"])]
    if recipe_id.get("core_code") is not None:
        if "expert_widths" in recipe_id:
            widths = recipe_id["expert_widths"]
            targets = recipe_id["expert_target"]
            if not isinstance(targets, list):
                targets = [targets] * len(widths)
            if len(widths) != len(targets):
                raise ValueError("saved recipe expert_widths and expert_target lengths disagree")
            return [("fitq2", tuple(w), t) for w, t in zip(widths, targets)]
        bits = recipe_id["expert_bits"]
        return [("fitq2", (bits,), bits)]
    specs = []
    for entry in recipe_id["codebooks"]:
        cb, eb = (entry, recipe_id["expert_bits"]) if isinstance(entry, str) else (entry["codebook"], entry["expert_bits"])
        if "expert_widths" in recipe_id:
            for pair in recipe_id["expert_widths"]:
                specs.append((cb, tuple(pair), recipe_id["expert_target"]))
        else:
            specs.append((cb, (eb,), eb))
    return specs


def _group_package_files(planned, *, corrupt_error):
    """Map package directory name -> ordered planned relative file paths, refusing unsafe paths."""
    grouped = {}
    for rel in planned:
        if not isinstance(rel, str) or "/" not in rel:
            raise corrupt_error(f"invalid planned file path in journal: {rel!r}")
        pkg = rel.split("/", 1)[0]
        if not pkg or pkg in (".", "..") or ".." in Path(rel).parts or Path(rel).is_absolute():
            raise corrupt_error(f"unsafe planned file path in journal: {rel!r}")
        grouped.setdefault(pkg, []).append(rel)
    return grouped


def _verify_segment(output_dir, name, segment, *, corrupt_error):
    """Verify one committed output segment's XXH3 digest (matching ``Journal._check_segment``)."""
    import xxhash
    if (not isinstance(segment, dict) or type(segment.get("start")) is not int
            or type(segment.get("committed")) is not int or not isinstance(segment.get("xxh3_128"), str)
            or segment["start"] < 0 or segment["committed"] < segment["start"]):
        raise corrupt_error(f"malformed segment record for {name}")
    path = output_dir / name
    if not path.is_file():
        raise corrupt_error(f"committed output file is missing: {name}")
    state, offset = xxhash.xxh3_128(), segment["start"]
    with path.open("rb") as file:
        file.seek(offset)
        while offset < segment["committed"]:
            block = file.read(min(8 << 20, segment["committed"] - offset))
            if not block:
                break
            state.update(block)
            offset += len(block)
    if offset != segment["committed"] or state.hexdigest() != segment["xxh3_128"]:
        raise corrupt_error(f"committed bytes of {name} differ from the journal")


def _load_json_dict(path, label, *, corrupt_error):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise corrupt_error(f"{label} is missing or unreadable: {path}") from error
    if not isinstance(data, dict):
        raise corrupt_error(f"{label} is not a JSON object: {path}")
    return data


def _verify_backup_dir(backup_dir, *, corrupt_error):
    """Load and validate ``narrow.json`` inside a ``narrow-backup-*`` directory."""
    meta = _load_json_dict(backup_dir / "narrow.json", f"{backup_dir.name}/narrow.json", corrupt_error=corrupt_error)
    if (meta.get("schema") != "mcq-narrow-v1" or not isinstance(meta.get("old_key"), str)
            or not isinstance(meta.get("new_key"), str) or not isinstance(meta.get("completed"), bool)):
        raise corrupt_error(f"malformed narrow backup metadata: {backup_dir / 'narrow.json'}")
    return meta


def _write_backup_dir(journal_root, backup_dir, *, saved, frontier, loaded_layers, old_key, new_key,
                      kept_packages, dropped_packages):
    """Atomically create ``backup_dir`` holding original journal metadata only (never ``stores/`` or ``edge/``)."""
    from . import journal as journaling
    tmp_dir = journal_root / f".{backup_dir.name}.partial"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    try:
        (tmp_dir / "layers").mkdir(parents=True)
        journaling.atomic_json(tmp_dir / "identity.json", saved)
        journaling.atomic_json(tmp_dir / "frontier.json", frontier)
        for layer_path, layer in loaded_layers:
            journaling.atomic_json(tmp_dir / "layers" / layer_path.name, layer)
        journaling.atomic_json(tmp_dir / "narrow.json", dict(
            schema="mcq-narrow-v1",
            old_key=old_key,
            new_key=new_key,
            kept_packages=list(kept_packages),
            dropped_packages=list(dropped_packages),
            completed=False,
        ))
        journaling.fsync_directory(tmp_dir)
        os.rename(tmp_dir, backup_dir)
        journaling.fsync_directory(journal_root)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _rename_path(src, dst):
    """Atomically rename ``src`` to ``dst`` (same filesystem) and fsync affected parent directories."""
    from . import journal as journaling
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.rename(src, dst)
    journaling.fsync_directory(dst.parent)
    if src.parent != dst.parent:
        journaling.fsync_directory(src.parent)


def narrow(recipe, root, *, layers=None, dry_run=False):
    """Convert an interrupted multi-package run root into a strict subset-package resumable run.

    Acquires an exclusive non-blocking lock on the output and journal directories (refusing any active encode),
    verifies that ``recipe`` matches the saved run's numeric identity in every field except dropping one or
    more packages, validates every sealed layer manifest and surviving committed output segment, saves an
    untouched backup of the original journal metadata (never copying ``stores/`` or ``edge/``), atomically
    rewrites ``journal/{layers/*,frontier,identity}.json`` in a crash-resumable order, and only afterward
    non-destructively renames dropped package outputs (to ``<package>.dropped-<key>``, which still occupies
    disk space until removed manually with ``rm -rf``), metrics, and stale ``probe.json``.
    """
    from . import adapters, journal as journaling
    root = Path(root).resolve()
    journal_root = root / "journal"
    if not journal_root.is_dir():
        raise journaling.JournalCorrupt(f"no journal directory under {root}")
    if (root / "run.json").exists():
        raise ValueError(f"refusing to narrow a finished run: {root / 'run.json'} already exists")
    if not (root / "corpus/manifest.json").is_file():
        raise journaling.JournalCorrupt(f"prepared corpus manifest is missing: {root / 'corpus/manifest.json'}")
    if not (journal_root / "identity.json").is_file():
        raise journaling.JournalCorrupt(f"saved journal identity is missing: {journal_root / 'identity.json'}")
    if not (journal_root / "frontier.json").is_file():
        raise journaling.JournalCorrupt(f"cannot narrow an unsealed journal: {journal_root / 'frontier.json'} is missing")

    adapter_class, source = adapters.load(recipe.adapter), _source(recipe)
    scope = _pilot(adapter_class, source, recipe, layers)
    resolved = _resolve_width_map(recipe, adapter_class, source)
    adapter = adapter_class(source, [], units=scope, **_options(recipe))
    adapter.audit()
    rows = packages(recipe, source, root, resolved=resolved, adapter=adapter)
    codecs = {row.codebook: row.codec(recipe.refit_scales) for row in rows}
    plans, splits = _package_plans(recipe, adapter_class, source, adapter, scope, rows, codecs, resolved=resolved)
    new_identity = _identity(recipe, root, source, adapter, units=adapter.units())
    new_key = journaling.digest(new_identity)
    new_files = [f"{row.name}/{filename}" for row in rows for filename in plans[row.name].files]
    new_file_set = set(new_files)

    output_dir = recipe.output.resolve()
    with ExitStack() as locks:
        # Exclusive non-blocking locks: refuse if any active encode/verify/publish holds LOCK_SH on output
        # or if another narrow holds LOCK_EX on journal_root.
        locks.enter_context(package_fence(journal_root, cleanup=True))
        if output_dir.exists():
            locks.enter_context(package_fence(output_dir, cleanup=True))
        elif output_dir.parent.exists():
            locks.enter_context(package_fence(output_dir.parent, cleanup=True))

        # Re-check finished state inside the exclusive lock to close the TOCTOU window where an encode
        # finishes and writes run.json while narrow is computing identity and file plans.
        if (root / "run.json").exists():
            raise ValueError(f"refusing to narrow a finished run: {root / 'run.json'} already exists")

        # Check for an interrupted narrow transition via its saved journal-metadata backup.
        pending_backups = []
        for cand in sorted(journal_root.glob("narrow-backup-*")):
            if not cand.is_dir():
                continue
            meta = _verify_backup_dir(cand, corrupt_error=journaling.JournalCorrupt)
            if not meta["completed"]:
                pending_backups.append((cand, meta))
        if len(pending_backups) > 1:
            raise journaling.JournalCorrupt(
                f"multiple interrupted narrow backups exist under {journal_root}: {[p.name for p, _ in pending_backups]}")

        resuming = bool(pending_backups)
        if resuming:
            backup_dir, pending_meta = pending_backups[0]
            if pending_meta["new_key"] != new_key:
                raise journaling.IdentityMismatch(
                    f"an interrupted narrow toward {pending_meta['new_key']} is in progress in {backup_dir}; "
                    "re-run narrow with that recipe only if no encode has run since the interruption; "
                    "if an encode has already continued, inspect the live journal and move or remove the stale "
                    f"backup directory ({backup_dir}) once verified rather than restoring it")
            source_journal = backup_dir
        else:
            backup_dir = None
            source_journal = journal_root

        saved = _load_json_dict(source_journal / "identity.json", "identity.json",
                                corrupt_error=journaling.JournalCorrupt)
        old_identity = saved.get("identity")
        old_key = saved.get("key")
        old_files = saved.get("files")
        if (saved.get("schema") != journaling.SCHEMA or not isinstance(old_identity, dict)
                or not isinstance(old_key, str) or old_key != journaling.digest(old_identity)
                or not isinstance(old_files, list) or not old_files):
            raise journaling.JournalCorrupt("saved identity.json is malformed or inconsistent")
        if resuming and old_key != pending_meta["old_key"]:
            raise journaling.JournalCorrupt("narrow backup metadata disagrees with backup identity.json")
        if not resuming:
            backup_dir = journal_root / f"narrow-backup-{old_key[:12]}"
            if backup_dir.exists():
                raise ValueError(f"refusing to clobber existing narrow backup: {backup_dir}")

        for field_name in ("schema", "source", "corpus", "fork", "contract"):
            if old_identity.get(field_name) != new_identity.get(field_name):
                raise journaling.IdentityMismatch(
                    f"new recipe differs from saved run in {field_name!r}")

        old_nf, new_nf = old_identity.get("numeric_files"), new_identity.get("numeric_files")
        if not isinstance(old_nf, dict) or not isinstance(new_nf, dict):
            raise journaling.JournalCorrupt("saved identity.json has invalid numeric_files")
        added_nf = set(new_nf) - set(old_nf)
        dropped_nf = set(old_nf) - set(new_nf)
        if added_nf or not (dropped_nf <= _MIX_NUMERIC_FILES):
            raise journaling.IdentityMismatch(
                f"numeric_files differ beyond dropping mix files: added={sorted(added_nf)} "
                f"dropped={sorted(dropped_nf)}")
        changed_nf = [name for name in new_nf if old_nf[name] != new_nf[name]]
        if changed_nf:
            raise journaling.IdentityMismatch(
                f"numeric_files changed since the saved run: {sorted(changed_nf)}")

        old_rec, new_rec = old_identity.get("recipe"), new_identity.get("recipe")
        if not isinstance(old_rec, dict) or not isinstance(new_rec, dict):
            raise journaling.JournalCorrupt("saved identity.json has invalid recipe")
        for key in _FIXED_RECIPE_KEYS:
            if old_rec.get(key) != new_rec.get(key):
                raise journaling.IdentityMismatch(
                    f"new recipe differs from saved run in recipe.{key}: {new_rec.get(key)!r} != {old_rec.get(key)!r}")
        for key in sorted((set(old_rec) | set(new_rec)) - set(_FIXED_RECIPE_KEYS) - _PACKAGE_RECIPE_KEYS):
            if old_rec.get(key) != new_rec.get(key):
                raise journaling.IdentityMismatch(
                    f"new recipe differs from saved run in recipe.{key}: {new_rec.get(key)!r} != {old_rec.get(key)!r}")

        old_specs = _recipe_package_specs(old_rec)
        new_specs = _recipe_package_specs(new_rec)
        if not new_specs or not (set(new_specs) < set(old_specs)):
            raise journaling.IdentityMismatch(
                f"new recipe packages {new_specs} must be a non-empty strict subset of saved packages {old_specs}")

        old_by_pkg = _group_package_files(old_files, corrupt_error=journaling.JournalCorrupt)
        new_by_pkg = _group_package_files(new_files, corrupt_error=journaling.JournalCorrupt)
        if not new_by_pkg or not (set(new_by_pkg) < set(old_by_pkg)):
            raise journaling.IdentityMismatch(
                f"new recipe package directories {sorted(new_by_pkg)} must be a non-empty strict subset of "
                f"saved packages {sorted(old_by_pkg)}")
        for pkg, pkg_files in new_by_pkg.items():
            if pkg_files != old_by_pkg[pkg]:
                raise journaling.IdentityMismatch(
                    f"surviving package {pkg!r} file plan differs from the saved journal")
        dropped_pkgs = [pkg for pkg in old_by_pkg if pkg not in new_by_pkg]

        frontier = _load_json_dict(source_journal / "frontier.json", "frontier.json",
                                   corrupt_error=journaling.JournalCorrupt)
        if frontier.get("key") != old_key:
            raise journaling.IdentityMismatch("frontier.json belongs to a different numeric identity")
        sealed_units = frontier.get("units")
        if (not isinstance(sealed_units, list) or not sealed_units
                or not all(isinstance(u, str) for u in sealed_units)
                or adapter.units()[:len(sealed_units)] != sealed_units):
            raise journaling.JournalCorrupt("frontier.json has empty or invalid sealed units")
        frontier_files = frontier.get("files")
        if (not isinstance(frontier_files, dict) or set(frontier_files) != set(old_files)
                or not all(type(v) is int and v >= 0 for v in frontier_files.values())):
            raise journaling.JournalCorrupt("frontier.json files do not match the saved file plan")

        layers_dir = journal_root / "layers"
        source_layers_dir = source_journal / "layers"
        if not layers_dir.is_dir() or not source_layers_dir.is_dir():
            raise journaling.JournalCorrupt("journal layers directory is missing")
        loaded_layers = []
        for ordinal, unit in enumerate(sealed_units):
            src_layer_path = source_layers_dir / f"{ordinal:05d}.json"
            layer = _load_json_dict(src_layer_path, f"layers/{ordinal:05d}.json",
                                    corrupt_error=journaling.JournalCorrupt)
            if (layer.get("key") != old_key or layer.get("unit") != unit or layer.get("ordinal") != ordinal
                    or not isinstance(layer.get("files"), dict) or not (set(layer["files"]) <= set(old_files))):
                raise journaling.JournalCorrupt(
                    f"layer manifest {src_layer_path.name} disagrees with saved identity or frontier")
            loaded_layers.append((layers_dir / f"{ordinal:05d}.json", layer))
        last_layer = loaded_layers[-1][1]
        if last_layer.get("chain") != frontier.get("chain"):
            raise journaling.JournalCorrupt("last layer manifest chain disagrees with frontier.json")

        # Compute exact target journal documents; when resuming an interrupted narrow, verify every live
        # journal file matches either its original backup state or its expected narrowed state.
        target_layers = [
            (layer_path, dict(layer, key=new_key, files={n: s for n, s in layer["files"].items() if n in new_file_set}))
            for layer_path, layer in loaded_layers
        ]
        target_frontier = dict(frontier, key=new_key, files={name: frontier_files[name] for name in new_files})
        target_identity = dict(schema=journaling.SCHEMA, key=new_key, identity=new_identity, files=new_files)

        live_identity = _load_json_dict(journal_root / "identity.json", "live identity.json",
                                        corrupt_error=journaling.JournalCorrupt)
        live_frontier = _load_json_dict(journal_root / "frontier.json", "live frontier.json",
                                        corrupt_error=journaling.JournalCorrupt)
        live_layers = []
        if resuming:
            stale_hint = (
                f" (an encode may have continued past the interrupted narrow in {backup_dir}; "
                "inspect the live journal and move or remove the stale backup directory once verified "
                "rather than restoring it)"
            )
            if live_identity not in (saved, target_identity):
                raise journaling.JournalCorrupt(
                    f"live identity.json matches neither original backup nor target narrow{stale_hint}")
            if live_frontier not in (frontier, target_frontier):
                raise journaling.JournalCorrupt(
                    f"live frontier.json matches neither original backup nor target narrow{stale_hint}")
            for (layer_path, orig_layer), (_, tgt_layer) in zip(loaded_layers, target_layers):
                live_layer = _load_json_dict(layer_path, f"live layers/{layer_path.name}",
                                             corrupt_error=journaling.JournalCorrupt)
                if live_layer not in (orig_layer, tgt_layer):
                    raise journaling.JournalCorrupt(
                        f"live {layer_path.name} matches neither original backup nor target narrow{stale_hint}")
                live_layers.append(live_layer)
        else:
            live_layers = [layer for _, layer in loaded_layers]

        edge_unit = frontier.get("edge")
        if edge_unit is not None:
            if not isinstance(edge_unit, str):
                raise journaling.JournalCorrupt("frontier.json edge is not a string")
            edge_index = journal_root / "edge" / journaling.Journal._edge_name(edge_unit) / "index.json"
            if not edge_index.is_file():
                raise journaling.JournalCorrupt(f"committed activation edge index is missing: {edge_index}")

        # Verify surviving output files exist, meet committed length, and pass last-layer XXH3 checks.
        for name in new_files:
            committed = frontier_files[name]
            path = output_dir / name
            if not path.exists():
                if committed:
                    raise journaling.JournalCorrupt(f"committed surviving output file is missing: {name}")
                continue
            size = path.stat().st_size
            if size < committed:
                raise journaling.JournalCorrupt(
                    f"surviving output file {name} is shorter ({size}) than committed length ({committed})")
        for name, segment in last_layer["files"].items():
            if name in new_file_set:
                _verify_segment(output_dir, name, segment, corrupt_error=journaling.JournalCorrupt)

        # Verify surviving packages' per-unit metrics are intact.
        is_forward_only = getattr(adapter, "is_forward_only", lambda u: False)
        for pkg in new_by_pkg:
            pkg_metrics = journal_root / "metrics" / pkg
            for unit in sealed_units:
                if is_forward_only(unit):
                    continue
                if recipe.is_fitq2:
                    _load_json_dict(pkg_metrics / f"{unit}.fitq2.json", f"metrics/{pkg}/{unit}.fitq2.json",
                                    corrupt_error=journaling.JournalCorrupt)
                elif splits.get(pkg) is not None:
                    if not (pkg_metrics / f"{unit}.json").is_file():
                        raise journaling.JournalCorrupt(f"surviving mix metrics missing: metrics/{pkg}/{unit}.json")

        # Plan non-destructive renames for dropped packages, their metrics/receipts, and stale probe.json.
        tag = f"dropped-{old_key[:12]}"
        candidate_renames = []
        for pkg in dropped_pkgs:
            candidate_renames.append((output_dir / pkg, output_dir / f"{pkg}.{tag}"))
            candidate_renames.append((journal_root / "metrics" / pkg, backup_dir / "metrics" / pkg))
            candidate_renames.append((root / "packages" / pkg, backup_dir / "packages" / pkg))
        candidate_renames.append((root / "probe.json", backup_dir / "probe.json"))

        planned_renames = []
        for src, dst in candidate_renames:
            if src.exists() and dst.exists():
                raise ValueError(f"refusing to clobber existing dropped backup path: {dst}")
            if not resuming and dst.exists():
                raise ValueError(f"refusing to clobber existing dropped backup path: {dst}")
            if src.exists() or (resuming and dst.exists()):
                planned_renames.append((src, dst))

        dropped_output_dirs = [
            dst for src, dst in planned_renames if src.parent == output_dir and dst.parent == output_dir
        ]
        disk_space_note = None
        if dropped_output_dirs:
            rm_cmd = " ".join(shlex.quote(str(path)) for path in dropped_output_dirs)
            verb = "will still occupy" if dry_run else "still occupy"
            disk_space_note = (
                f"renamed dropped package directories {verb} disk space; once verified, "
                f"reclaim space manually with: rm -rf {rm_cmd}"
            )

        report = dict(
            status="dry-run" if dry_run else "narrowed",
            root=str(root),
            output=str(output_dir),
            old_key=old_key,
            new_key=new_key,
            sealed_units=len(sealed_units),
            last_unit=sealed_units[-1],
            kept_packages=list(new_by_pkg),
            dropped_packages=dropped_pkgs,
            backup_dir=str(backup_dir),
            renamed_paths=[dict(src=str(src), dst=str(dst)) for src, dst in planned_renames],
            resumed=resuming,
        )
        if disk_space_note is not None:
            report["disk_space_note"] = disk_space_note
        if dry_run:
            return report

        # 1. Save untouched backup of original journal metadata before modifying any live file.
        if not resuming:
            _write_backup_dir(
                journal_root, backup_dir,
                saved=saved, frontier=frontier, loaded_layers=loaded_layers,
                old_key=old_key, new_key=new_key, kept_packages=list(new_by_pkg), dropped_packages=dropped_pkgs,
            )

        # 2. Rewrite all live journal manifests atomically BEFORE renaming any dropped package or metrics.
        keep_layer_names = set()
        for (layer_path, tgt_layer), cur_layer in zip(target_layers, live_layers):
            keep_layer_names.add(layer_path.name)
            if cur_layer != tgt_layer:
                journaling.atomic_json(layer_path, tgt_layer)
        removed_stray = False
        for stray in layers_dir.iterdir():
            if stray.name not in keep_layer_names:
                stray.unlink()
                removed_stray = True
        if removed_stray:
            journaling.fsync_directory(layers_dir)
        if live_frontier != target_frontier:
            journaling.atomic_json(journal_root / "frontier.json", target_frontier)
        if live_identity != target_identity:
            journaling.atomic_json(journal_root / "identity.json", target_identity)

        # 3. Non-destructively rename dropped package outputs, metrics, receipts, and stale probe.json.
        for src, dst in planned_renames:
            if src.exists():
                _rename_path(src, dst)

        with (journal_root / "events.jsonl").open("a") as events:
            events.write(journaling.canonical(dict(
                event="narrow",
                time=time.time(),
                old_key=old_key,
                new_key=new_key,
                sealed_units=len(sealed_units),
                kept_packages=list(new_by_pkg),
                dropped_packages=dropped_pkgs,
                backup_dir=str(backup_dir),
                renamed_paths=report["renamed_paths"],
                resumed=resuming,
            )) + "\n")
            events.flush()
            os.fsync(events.fileno())

        # 4. Mark backup transition complete last (any earlier crash remains resumable via mcq narrow).
        journaling.atomic_json(backup_dir / "narrow.json", dict(
            schema="mcq-narrow-v1",
            old_key=old_key,
            new_key=new_key,
            kept_packages=list(new_by_pkg),
            dropped_packages=dropped_pkgs,
            renamed_paths=report["renamed_paths"],
            completed=True,
        ))
        if disk_space_note is not None:
            print(f"mcq narrow: {disk_space_note}", file=sys.stderr, flush=True)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m quantization.mcq", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("audit", "corpus", "fitq2-card", "narrow", "postpublish-inputs", "probe",
                                            "publish", "release", "run", "verify", "verify-fitq2"))
    parser.add_argument("--recipe", type=Path, help="every command but publish and postpublish-inputs")
    parser.add_argument("--width-map", type=Path,
                        help="audit, probe, run: FITQ 2.0 qf-widthmap/1 JSON width map")
    parser.add_argument("--root", type=Path, help="this run's journal, scratch, corpus and receipts (every command but "
                                                  "verify-fitq2)")
    parser.add_argument("--name", help="verify-fitq2: expected name (<Model>-FITQ2-K<width> or "
                                       "<Model>-FITQ2-<bpw>bpw, append -<core_code> unless fq6)")
    parser.add_argument("--sample", type=int, default=2, help="verify-fitq2: records decoded per code")
    parser.add_argument("--receipts", type=Path, help="verify-fitq2: write the report with the package's file "
                                                      "inventory as RECEIPTS/verify-fitq2.json (the run's receipt, "
                                                      "RUN_ROOT/packages/NAME), which release checks")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-share", type=float, default=profiles.GPU_SHARE,
                        help="probe, run, verify: this process's share of the card's memory (default %(default)s); "
                             "on a GB10 of the unified memory")
    parser.add_argument("--layers", type=int, help="audit, narrow, run, verify: a pilot of the embedding and the first N layers")
    parser.add_argument("--panel", type=Path, help="corpus: the pinned panel dataset snapshot")
    parser.add_argument("--workers", type=int, help="probe, run: expert slot workers (default: the memory profile's)")
    parser.add_argument("--codebook", help="verify: the package to check, by codebook (needed when the recipe "
                                           "names more than one)")
    parser.add_argument("--witness", action="store_true",
                        help="run: record raw Hessian, route and boundary digests per layer (determinism matrix)")
    parser.add_argument("--planner", type=Path, help="cuteafd binary for verify (readiness) or "
                        "verify-fitq2 (local loader inventory only, no serving readiness check)")
    parser.add_argument("--plan-args", default="", help="verify: layout arguments passed to cuteafd plan")
    parser.add_argument("--exhaustive", action="store_true",
                        help="verify: compare every native byte with the source, not its first and last "
                             "megabyte (always, for a plain package)")
    publication = parser.add_argument_group("publish")
    publication.add_argument("output", nargs="?", type=Path,
                             help="publish, verify-fitq2: the finished package directory")
    publication.add_argument("--repo", help="publish, release, fitq2-card: target Hub repository, ORG/NAME")
    publication.add_argument("--curve-receipts", type=Path,
                             help="publish: original Panel v5 receipts directory (complete.json or run.json, and packages/)")
    publication.add_argument("--baseline", type=Path, help="publish: the package's sha256sum baseline file; verify: record the package inventory from it")
    publication.add_argument("--dry-run", action="store_true",
                             help="narrow: validate and report without modifying disk state; "
                                  "publish: print files, sizes and batches only; release: print the plan only")
    hub_lfs.add_arguments(publication)
    publication.add_argument("--package", help="release: the package to release, by name (run.json)")
    publication.add_argument("--card", type=Path, help="release: the approved model card, installed as README.md; "
                                                       "fitq2-card: where the card is written")
    publication.add_argument("--fidelity", type=Path, help="fitq2-card: the engine fidelity receipt of this package "
                                                           "(else the card says fidelity is not measured yet)")
    publication.add_argument("--discard", action="append", default=[],
                             help="release: another package of the run that is removed unpublished (repeat)")
    args = parser.parse_args(argv)
    if args.curve_receipts is not None and args.command != "publish":
        parser.error("--curve-receipts applies to publish only")
    if args.command == "verify-fitq2":
        if args.output is None:
            parser.error("verify-fitq2 needs PACKAGE")
        if args.plan_args:
            parser.error("--plan-args applies to verify only; verify-fitq2 checks the local inventory")
        from . import fitq2_verify

        def fork_decode(streams, s_row, code):
            # The fork loads on the first packed sample: --sample 0 and plain8 records decode nothing through it.
            return fitq2_verify.fork_decoder()(streams, s_row, code)
        report = fitq2_verify.verify(args.output, sample=args.sample, name=args.name, planner=args.planner,
                                     fork_decode=fork_decode)
        if args.receipts is not None:
            # The run's receipt, as the MCQ run writes it: the report with the verify-time file inventory.
            if args.name is None:
                parser.error("verify-fitq2 --receipts needs --name")
            from . import journal as journaling
            report["inventory"] = publishing.fitq2_inventory(args.output)
            args.receipts.mkdir(parents=True, exist_ok=True)
            journaling.atomic_json(args.receipts / FITQ2_RECEIPT, report)
        print(json.dumps(report, sort_keys=True), flush=True)
        return
    if args.root is None:
        parser.error(f"{args.command} needs --root")
    if args.command == "fitq2-card":
        if not (args.recipe and args.package and args.card):
            parser.error("fitq2-card needs --recipe, --root, --package and --card")
        from . import fitq2_card
        print(json.dumps(fitq2_card.main(args), sort_keys=True), flush=True)
        return
    if args.command == "release":
        if not (args.recipe and args.package and args.repo and args.card):
            parser.error("release needs --recipe, --package, --repo and --card")
        print(json.dumps(release.main(args), sort_keys=True), flush=True)
        return
    if args.command == "publish":
        if not (args.output and args.repo and args.baseline):
            parser.error("publish needs OUTPUT, --repo and --baseline")
        print(json.dumps(publishing.main(args), sort_keys=True), flush=True)
        return
    if args.command == "postpublish-inputs":
        print(json.dumps(postpublish_inputs.main(args), sort_keys=True), flush=True)
        return
    if args.width_map is not None and args.command not in ("audit", "probe", "run"):
        parser.error("--width-map applies to audit, probe, and run only")
    if args.recipe is None:
        parser.error(f"{args.command} needs --recipe")
    recipe = Recipe.load(args.recipe) if args.width_map is None else Recipe.load(args.recipe, width_map=args.width_map)
    if args.command == "narrow":
        result = narrow(recipe, args.root, layers=args.layers, dry_run=args.dry_run)
        print(json.dumps(result, sort_keys=True), flush=True)
        return
    args.root.mkdir(parents=True, exist_ok=True)
    if args.command == "corpus":
        if args.panel is None:
            parser.error("corpus needs --panel")
        result = corpus(recipe, args.root, args.panel)
    elif args.command == "audit":
        result = audit(recipe, args.root, layers=args.layers)
    elif args.command == "probe":
        result = probe(recipe, args.root, device=args.device, workers=args.workers, gpu_share=args.gpu_share)
    elif args.command == "run":
        if not supervise.is_attempt():
            raise SystemExit(supervise.run(sys.argv[1:] if argv is None else argv, args.root))
        with supervise.report(args.root, _indexed(args.device)):
            result = run(recipe, args.root, device=args.device, layers=args.layers, workers=args.workers,
                         witness=args.witness, gpu_share=args.gpu_share)
    else:
        result = verify(recipe, args.root, device=args.device, layers=args.layers, codebook=args.codebook,
                        planner=args.planner, gpu_share=args.gpu_share,
                        plan_arguments=shlex.split(args.plan_args), exhaustive=args.exhaustive, baseline=args.baseline)
    sort_keys = not (args.command == "audit" and isinstance(result, dict) and "summary" in result)
    print(json.dumps(result, sort_keys=sort_keys), flush=True)
