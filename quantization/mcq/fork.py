"""The pinned GPTQModel fork, imported without its package ``__init__`` (no model imports)."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

REPOSITORY = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("MCQ_GPTQMODEL_ROOT", str(REPOSITORY / "third_party/gptqmodel"))) / "gptqmodel"


def fork_module(name):
    for package, path in (("gptqmodel", ROOT), ("gptqmodel.utils", ROOT / "utils")):
        if package not in sys.modules:
            module = types.ModuleType(package)
            module.__path__ = [str(path)]
            module.__spec__ = importlib.util.spec_from_loader(package, loader=None, is_package=True)
            sys.modules[package] = module
        elif Path(next(iter(sys.modules[package].__path__))).resolve() != path.resolve():
            raise ValueError("a different GPTQModel source is already imported")
    return importlib.import_module("gptqmodel." + name)


def pin():
    """The fork revision this checkout pins: part of the numeric identity."""
    lock = json.loads((REPOSITORY / "third_party/gptqmodel.lock.json").read_text())
    return dict(revision=lock["revision"], source_tree_sha256=lock["source_tree_sha256"])


def codebook(name):
    """Look a codebook up in the fork's registry (``exl3_lib/codebooks``)."""
    try:
        registry = fork_module("exllamav3.modules.quant.exl3_lib.codebooks")
    except ModuleNotFoundError as error:
        raise RuntimeError("the pinned GPTQModel fork has no codebook registry") from error
    return registry.get_codebook(name)
