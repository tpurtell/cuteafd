"""Package and Hub repository names (TJ #18966, 2026-12-11).

The codebook takes the place of the old ``EXL3`` token: ``<Model>-<CODEBOOK>-K<bits>-MC`` for an MC
package and ``<Model>-<CODEBOOK>-K<bits>`` for a plain one, for example
``Qwen4-35B-A3B-MUL1-K4-MC``; a non-integer width is spelled with ``P``
(``-FITQp-K2P5-MC``). Routed experts at two widths name both and then their mean:
``-FITQp-K3-4M3P25-MC`` is 3 and 4 bits with a mean of 3.25. The ``fitq``
codebook is FITQp, spelled ``FITQp`` (TJ, CuteAFD #797): ``Qwen4-35B-A3B-FITQp-K4-MC``.
``<Model>`` is the source repository's name without a ``-BF16`` suffix. A package whose scales were refitted to its
codes (#780, a pass with ``refit_scales``) adds ``-REFIT`` after the width: ``Qwen4-35B-A3B-MUL1-K2-REFIT-MC``. FITQ
always refits and says nothing.
A FITQ 2.0 package (codebook ``fitq2``, #1030) is a plain FITQ 2.0 checkpoint with its core quantized in place: no MC
views, so no ``-MC``, and the token ``FITQ`` (TJ #33515): ``Qwen4-35B-A3B-FITQ-K4``, a mix ``-FITQ-K3-4M3P25``.
The same name is the package directory under the recipe's ``output`` and the repository under
``ORGANIZATION``.
"""
from __future__ import annotations

import math
import re

ORGANIZATION = "wrldsuksgo2mars"
_PRECISION = re.compile(r"-bf16$", re.IGNORECASE)
_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_TOKENS = {"fitq": "FITQp", "fitq2": "FITQ"}   # a codebook's name token where it is not the upper-cased codebook
_PLAIN_ONLY = {"fitq2"}       # codebooks whose packages are never MC and never a refit pair


def model_name(source_repo):
    """``ORG/Name-BF16`` -> ``Name``."""
    name = _PRECISION.sub("", str(source_repo).rsplit("/", 1)[-1])
    if not _SAFE.fullmatch(name):
        raise ValueError(f"cannot name a package after source repository {source_repo!r}")
    return name


def is_width(bits):
    """A routed-expert width: a positive integer, or a non-integer rate whose 16x16 tile is a whole number of int16
    (16 * bits), such as FITQp's 2.5. Whether a codebook encodes it is the codebook's call."""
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


def package_name(source_repo, codebook, expert_bits, *, mc, refit=False, widths=None):
    """``expert_bits``: the width, or with ``widths`` (the lower, the upper) the mean."""
    if not re.fullmatch(r"[a-z0-9]+", codebook) or not is_mean(expert_bits):
        raise ValueError(f"invalid codebook {codebook!r} or expert width {expert_bits!r}")
    if codebook in _PLAIN_ONLY and (mc or refit):
        raise ValueError(f"a {codebook} package has no MC views and no refit pair")
    token = _TOKENS.get(codebook, codebook.upper())
    tag = width_tag(expert_bits) if widths is None else "-".join(map(width_tag, widths)) + f"m{width_tag(expert_bits)}"
    return (f"{model_name(source_repo)}-{token}-K{tag.upper()}"
            + ("-REFIT" if refit else "") + ("-MC" if mc else ""))


def repo_id(source_repo, codebook, expert_bits, **options):
    return f"{ORGANIZATION}/{package_name(source_repo, codebook, expert_bits, **options)}"
