"""Package and Hub repository names (TJ #18966, 2026-12-11).

The codebook takes the place of the old ``EXL3`` token: ``<Model>-<CODEBOOK>-K<bits>-MC`` for an MC
package and ``<Model>-<CODEBOOK>-K<bits>`` for a plain one, for example
``Qwen4-35B-A3B-MUL1-K4-MC``; a non-integer width is spelled with ``P``
(``-MUL1-K2P5-MC``). Routed experts at two widths name both and then their mean.
``<Model>`` is the source repository's name without a ``-BF16`` suffix. A package whose scales were refitted to its
codes (#780, a pass with ``refit_scales``) adds ``-REFIT`` after the width: ``Qwen4-35B-A3B-MUL1-K2-REFIT-MC``. FITQ
always refits and says nothing.
A FITQ 2.0 package (codebook ``fitq2``, #1030) is a plain FITQ 2.0 checkpoint with its core quantized in place: one
core (default fq6), no MC views and no refit pair, so never ``-MC`` and never ``-REFIT``, and the token ``FITQ2`` (TJ #34195,
#34217, replacing #33515). A package that mixes codes is named by its mean expert bits per weight, ``<Model>-FITQ2-<bpw>bpw``
(``Qwen4-35B-A3B-FITQ2-3bpw``, ``-FITQ2-1.5bpw``, ``-FITQ2-0.75bpw``, ``NemoChonk-Flash-422B-A24B-Preview-FITQ2-2.75bpw``);
a single-code package is ``<Model>-FITQ2-K<width>`` (``-FITQ2-K4``, ``-FITQ2-K1.25``, ``-FITQ2-K0.5``). Both use the decimal
form (``.``, no ``P``, no trailing zeros). A non-default core adds its exact code, e.g. ``-FITQ2-K4-fq5p5``.
The same name is the package directory under the recipe's ``output`` and the repository under
``ORGANIZATION``. A publication-only calibration suffix leaves the verified directory and receipts unchanged.
"""
from __future__ import annotations

import math
import re

ORGANIZATION = "wrldsuksgo2mars"
_PRECISION = re.compile(r"-bf16$", re.IGNORECASE)
_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

def model_name(source_repo):
    """``ORG/Name-BF16`` -> ``Name``."""
    name = _PRECISION.sub("", str(source_repo).rsplit("/", 1)[-1])
    if not _SAFE.fullmatch(name):
        raise ValueError(f"cannot name a package after source repository {source_repo!r}")
    return name


def is_width(bits):
    """A routed-expert width: a positive integer, or a non-integer rate whose 16x16 tile is a whole number of int16
    (16 * bits), such as 2.5. Whether a codebook encodes it is the codebook's call."""
    if type(bits) is int:
        return bits > 0
    return type(bits) is float and bits > 0 and not bits.is_integer() and (16 * bits).is_integer()


def is_mean(bits):
    """A width, or the mean of routed experts at two widths, such as 4.125. Whether a model's layers can meet it is
    ``allocate``'s call."""
    return is_width(bits) or type(bits) is float and 1 < bits < math.inf and not bits.is_integer()


def width_tag(bits):
    """``bits`` in names and keys: ``4`` -> ``"4"``, ``2.5`` -> ``"2p5"`` (no dot in a name or a path)."""
    if not is_mean(bits):
        raise ValueError(f"invalid expert width {bits!r}")
    return str(bits) if type(bits) is int else str(bits).replace(".", "p")


# A FITQ 2.0 number in a name: decimal, no trailing zeros, not zero.
_NUMBER = r"(?=[0-9.]*[1-9])[0-9]+(?:\.[0-9]*[1-9])?"
FITQ2_SUFFIX = rf"-FITQ2-(?:K{_NUMBER}|{_NUMBER}bpw)"


# Shared with the encoder. Card generation and publication run without numpy.
FITQ2_DEFAULT_CORE = "fq6"
FITQ2_PACKED_CORES = ("fq4p5", "fq5", "fq5p5", FITQ2_DEFAULT_CORE)
FITQ2_CORES = (*FITQ2_PACKED_CORES, "plain8")


def _core_suffix(code):
    if code not in FITQ2_CORES:
        raise ValueError(f"unknown FITQ 2.0 core code {code!r}")
    return "" if code == FITQ2_DEFAULT_CORE else f"-{code}"


def fitq2_name_pattern(model):
    suffixes = "|".join(_core_suffix(code) for code in FITQ2_CORES)
    return re.escape(model) + FITQ2_SUFFIX + f"(?:{suffixes})"


# Qwen4-35B-A3B Panel v5 publication alias (-cal-v5):
# - Legacy Dec 22 curve encoder stores the source journal key in recipe.panel_revision
#   (binding the prepared Panel v5 manifest 96e1d8310bfdd108… and its single V tranche,
#   with no dataset object in provenance).
# - Native dev-MCQ runs record the pinned Panel v5 dataset, Qwen4 prepared manifest digest,
#   all 8 v5 components (2,322 records / 2,003,674 tokens), original activations, and a clean tool commit.
PANEL_V5_SOURCE = dict(repo="Qwen/Qwen4-35B-A3B", revision="c93e56b88723044caa5fb44d752795e41f7a0cc8")
PANEL_V5_CURVE = "c3b001922ca68309bc32a7a3a2e56aa3"
PANEL_V5_DATASET = "wrldsuksgo2mars/agentic-quant-panel-v5"
PANEL_V5_REVISION = "daf732cd9b1e0181b2326a75f49f334f82c7ec2f"
PANEL_V5_SHA256SUMS = "6c864821bf893a6b2956c39ff99713ecc89ef15a01d8ed32360b64c00dc2dffe"
PANEL_V5_QWEN4_MANIFEST_SHA256 = "96e1d8310bfdd1089ebf7d4f2fa02b78fcceda436892bd53a19e55a4f022acf4"
PANEL_V5_COMPONENTS = frozenset({"code", "tools", "chat", "structured", "exam", "long_context", "multilingual", "raw"})
PANEL_V5_QWEN4_RECORDS = 2322
PANEL_V5_QWEN4_TOKENS = 2003674
CAL_V5 = "-cal-v5"
_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX40 = re.compile(r"[0-9a-f]{40}")


def panel_v5_provenance_kind(addendum):
    """Return ``'curve'`` (legacy Dec 22 curve) or ``'native'`` (clean dev-MCQ Panel v5 run), else None."""
    if (not isinstance(addendum, dict)
            or ("schema" in addendum and addendum.get("schema") != "cuteafd-fitq-v1")
            or addendum.get("source") != PANEL_V5_SOURCE):
        return None
    provenance = addendum.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("codebook") != "fitq2":
        return None
    recipe = provenance.get("recipe")
    if not isinstance(recipe, dict):
        return None
    tool = provenance.get("tool")
    if "dataset" not in provenance:
        if recipe.get("panel_revision") != PANEL_V5_CURVE:
            return None
        if tool is not None and (not isinstance(tool, dict) or tool.get("dirty")):
            return None
        return "curve"
    dataset = provenance.get("dataset")
    components = provenance.get("components")
    expected_dataset = dict(
        repo_id=PANEL_V5_DATASET,
        revision=PANEL_V5_REVISION,
        sha256sums_sha256=PANEL_V5_SHA256SUMS,
        manifest_sha256=PANEL_V5_QWEN4_MANIFEST_SHA256,
    )
    if (provenance.get("schema") != "cuteafd-mcq-v1"
            or provenance.get("source") != PANEL_V5_SOURCE
            or provenance.get("activations") != "original"
            or not isinstance(provenance.get("identity"), str)
            or not _HEX32.fullmatch(provenance["identity"])
            or recipe.get("adapter") != "qwen4_moe"
            or recipe.get("codebooks") != ["fitq2"]
            or recipe.get("activations") != "original"
            or recipe.get("long_context") != "full"
            or recipe.get("panel_revision") != PANEL_V5_REVISION
            or dataset != expected_dataset
            or not isinstance(tool, dict)
            or not isinstance(tool.get("commit"), str)
            or not _HEX40.fullmatch(tool["commit"])
            or tool.get("dirty") is not False
            or not isinstance(components, dict)
            or set(components) != PANEL_V5_COMPONENTS
            or any(not isinstance(row, dict)
                   or type(row.get("count")) is not int or row["count"] <= 0
                   or type(row.get("tokens")) is not int or row["tokens"] <= 0
                   for row in components.values())
            or sum(row["count"] for row in components.values()) != PANEL_V5_QWEN4_RECORDS
            or sum(row["tokens"] for row in components.values()) != PANEL_V5_QWEN4_TOKENS):
        return None
    reply_ref = addendum.get("reply_ref")
    if reply_ref is not None and not isinstance(reply_ref, dict):
        return None
    if isinstance(reply_ref, dict) and "calibration" in reply_ref:
        cal = reply_ref.get("calibration")
        expected_reply_dataset = dict(
            repo_id=PANEL_V5_DATASET,
            revision=PANEL_V5_REVISION,
            sha256sums_sha256=PANEL_V5_SHA256SUMS,
        )
        if (not isinstance(cal, dict)
                or cal.get("dataset") != expected_reply_dataset
                or cal.get("tokens") != PANEL_V5_QWEN4_TOKENS
                or ("source" in reply_ref and reply_ref.get("source") != PANEL_V5_SOURCE)):
            return None
    return "native"


def fitq2_public_name(name, repo, addendum):
    """Allow exactly one opt-in Hub alias, bound to the verified package's calibration."""
    public = name if repo is None else repo.rsplit("/", 1)[-1]
    if public == name:
        return name
    if public != name + CAL_V5:
        raise ValueError(f"FITQ 2.0 repository {repo!r} must match the package name {name!r}")
    if panel_v5_provenance_kind(addendum) is None:
        raise ValueError(f"{CAL_V5} requires the pinned Qwen4 Panel v5 calibration (legacy curve or clean native MCQ)")
    return public


def fitq2_core(name, source_repo, tensors):
    """Bind the name to the stored core, including packages verified before core suffixes existed
    and width-map packages with mixed or exact cores."""
    codes = {r["code"] if r["kind"] == "packed" else "plain8" for r in tensors.values()
             if r.get("role") in ("core", "head") and r.get("kind") in ("packed", "plain8")}
    model = re.escape(model_name(source_repo))
    if len(codes) == 1:
        code = codes.pop()
        if code in FITQ2_CORES:
            pattern = model + FITQ2_SUFFIX + _core_suffix(code)
            if not re.fullmatch(pattern, name):
                raise ValueError(f"invalid FITQ2 package name {name!r} for {source_repo} with core {code}")
            return code
        pattern = model + FITQ2_SUFFIX + f"(?:-{re.escape(code)})?"
        if not re.fullmatch(pattern, name):
            raise ValueError(f"invalid FITQ2 package name {name!r} for {source_repo} with core {code}")
        return code
    pattern = model + FITQ2_SUFFIX
    if not re.fullmatch(pattern, name):
        kind = "exact" if not codes else f"mixed ({', '.join(sorted(codes))})"
        raise ValueError(f"invalid FITQ2 package name {name!r} for {source_repo} with {kind} core")
    return "exact" if not codes else "mixed"


def fitq2_width_map_name(source_repo, bpw, *, core_codes=(), package_name=None):
    """Package name for a width-map FITQ 2.0 run: explicit ``package_name`` or ``<Model>-FITQ2-<bpw>bpw``
    (with a non-default single core suffix only when all quantized core/head modules share one ``FITQ2_CORES`` code)."""
    model = model_name(source_repo)
    codes = sorted(set(core_codes))
    if package_name is not None:
        if not isinstance(package_name, str) or not package_name:
            raise ValueError("package_name must be a non-empty string")
        if len(codes) == 1 and codes[0] in FITQ2_CORES:
            pattern = re.escape(model) + FITQ2_SUFFIX + _core_suffix(codes[0])
        elif len(codes) == 1:
            pattern = re.escape(model) + FITQ2_SUFFIX + f"(?:-{re.escape(codes[0])})?"
        else:
            pattern = re.escape(model) + FITQ2_SUFFIX
        if not re.fullmatch(pattern, package_name):
            raise ValueError(
                f"invalid FITQ2 package_name {package_name!r} for {source_repo} "
                f"(expected {model}-FITQ2-<bpw>bpw or {model}-FITQ2-K<width> matching core {codes or ['exact']})"
            )
        return package_name
    number = _decimal(bpw)
    suffix = _core_suffix(codes[0]) if len(codes) == 1 and codes[0] in FITQ2_CORES else ""
    return f"{model}-FITQ2-{number}bpw{suffix}"


def _decimal(bits):
    """``bits`` as a name states it: ``3`` -> ``"3"``, ``2.75`` -> ``"2.75"``, ``1.5`` -> ``"1.5"``."""
    if type(bits) not in (int, float) or not 0 < bits < math.inf:
        raise ValueError(f"invalid codebook or expert width {bits!r}")
    text = str(int(bits)) if float(bits).is_integer() else repr(float(bits))
    if "e" in text:
        raise ValueError(f"invalid codebook or expert width {bits!r}")
    return text


def package_name(source_repo, codebook, expert_bits, *, mc, refit=False, widths=None, core_code=None):
    """``expert_bits``: the width, or with ``widths`` (the lower, the upper) the mean."""
    if codebook == "fitq2":
        if mc or refit:
            raise ValueError("a fitq2 package has no MC views and no refit pair")
        number = _decimal(expert_bits)
        experts = f"K{number}" if widths is None else f"{number}bpw"
        suffix = _core_suffix(FITQ2_DEFAULT_CORE if core_code is None else core_code)
        return f"{model_name(source_repo)}-FITQ2-{experts}{suffix}"
    if codebook == "fitq" or not re.fullmatch(r"[a-z0-9]+", codebook) or not is_mean(expert_bits):
        raise ValueError(f"invalid codebook {codebook!r} or expert width {expert_bits!r}")
    token = codebook.upper()
    tag = width_tag(expert_bits) if widths is None else "-".join(map(width_tag, widths)) + f"m{width_tag(expert_bits)}"
    return (f"{model_name(source_repo)}-{token}-K{tag.upper()}"
            + ("-REFIT" if refit else "") + ("-MC" if mc else ""))


def repo_id(source_repo, codebook, expert_bits, **options):
    return f"{ORGANIZATION}/{package_name(source_repo, codebook, expert_bits, **options)}"
