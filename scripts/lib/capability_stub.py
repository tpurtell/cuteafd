"""A stand-in for `_sparkinfer_capabilities` in tests that run exporters without a SparkInfer tree."""
import ast
from pathlib import Path
from types import ModuleType

PROBES = Path(__file__).resolve().parents[2] / "python/tools/lib/_sparkinfer_capabilities.py"


def capability_stub(**supported) -> ModuleType:
    """Every `supports_*` probe of the real module, False unless `supported` names it. The exporters take a missing
    probe for an error, so a stub has them all; a name the real module lacks is an error here too."""
    names = {node.name for node in ast.parse(PROBES.read_text(encoding="utf-8")).body
             if isinstance(node, ast.FunctionDef) and node.name.startswith("supports_")}
    unknown = set(supported) - names
    if unknown:
        raise ValueError(f"{PROBES.name} has no probe {sorted(unknown)}")
    stub = ModuleType("_sparkinfer_capabilities")
    for name in names:
        setattr(stub, name, lambda source=None, value=bool(supported.get(name)): value)
    return stub
