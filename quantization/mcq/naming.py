"""Package and Hub repository names (TJ #18966, 2026-12-11).

The codebook takes the place of the old ``EXL3`` token: ``<Model>-<CODEBOOK>-K<bits>-MC`` for an MC
package and ``<Model>-<CODEBOOK>-K<bits>`` for a plain one, for example
``Qwen4-35B-A3B-MCG-K4-MC``. ``<Model>`` is the source repository's name without a ``-BF16`` suffix.
The same name is the package directory under the recipe's ``output`` and the repository under
``ORGANIZATION``.
"""
from __future__ import annotations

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


def package_name(source_repo, codebook, expert_bits, *, mc):
    if not re.fullmatch(r"[a-z0-9]+", codebook) or type(expert_bits) is not int or expert_bits <= 0:
        raise ValueError(f"invalid codebook {codebook!r} or expert width {expert_bits!r}")
    return f"{model_name(source_repo)}-{codebook.upper()}-K{expert_bits}" + ("-MC" if mc else "")


def repo_id(source_repo, codebook, expert_bits, *, mc):
    return f"{ORGANIZATION}/{package_name(source_repo, codebook, expert_bits, mc=mc)}"
