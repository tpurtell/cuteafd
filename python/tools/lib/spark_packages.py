"""Shared, checkpoint-provenanced Spark package coverage (no CUDA imports)."""
from __future__ import annotations

import importlib.util
import json
from typing import NamedTuple
from pathlib import Path

RANGES_PATH = Path(__file__).resolve().parents[3] / 'scripts/build/spark-package-ranges.json'


LING33_FP8_GEOMETRIES = ('ling33', 'ling33_post10')
LING33_FP8_CAPACITIES = '1,16,64,128,256,1024,2752,4096'


def layout_policy():
    spec = importlib.util.spec_from_file_location(
        "spark_mxfp4_layouts", Path(__file__).with_name("mxfp4_layouts.py"))
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    return policy


def package_entry(family: str, format: str) -> dict:
    format = 'exl3' if format.startswith('exl3') else format.removesuffix('a4')
    return json.loads(RANGES_PATH.read_text())['entries'][f'{family}:{format}']


def native_layout(family: str, format: str) -> dict:
    """Shared format units/storage; no family-width dispatch in callers."""
    return package_entry(family, format)['native_layout']


_FORMAT_SUFFIXES = frozenset({'fp8', 'bf16', 'mxfp4', 'mxfp8', 'nvfp4', 'nvfp4a4', 'exl3'})


def _load_entries() -> dict[str, dict]:
    return json.loads(RANGES_PATH.read_text())['entries']


def _split_geometry(geometry: str) -> tuple[str, str]:
    family, sep, fmt = geometry.rpartition('_')
    if sep and fmt in _FORMAT_SUFFIXES:
        return (family, fmt)
    entries = _load_entries()
    if f'{geometry}:fp8' in entries:
        return (geometry, 'fp8')
    native_formats = [
        key.split(':', 1)[1]
        for key in entries
        if key.startswith(f'{geometry}:') and not key.split(':', 1)[1].startswith('exl3')
    ]
    if len(native_formats) == 1:
        return (geometry, native_formats[0])
    return (geometry, 'fp8')


def geometry_native_layout(geometry: str) -> dict | None:
    family, format = _split_geometry(geometry)
    format = format.removesuffix('a4')
    entry = _load_entries().get(f'{family}:{format}')
    return entry['native_layout'] if entry else None


def ownership_unit(family: str, format: str, world: int) -> int:
    policy = native_layout(family, format)
    return layout_ownership_unit(policy, package_entry(family, format)['intermediate'], world)



def nvfp4_ownership_unit(intermediate: int, world: int) -> int:
    """Same integer minimax rule as cuteafd_core::tp_units; never stored padding.

    Coarse alignment costs: builds/nvfp4-duel-astra/results/paired-summary.json
    (2026-11-16, fork PR #360). Not fitted absolute latency predictions.
    """
    def cost(width):
        return width * (100 if width % 128 == 0 else 103 if width % 64 == 0
                        else 106 if width % 32 == 0 else 112)
    def score(unit):
        units = intermediate // unit
        return max(cost(units // world * unit), cost(-(-units // world) * unit)), -unit
    candidates = [unit for unit in (16, 32, 64, 128)
                  if 1 <= world <= 8 and intermediate % unit == 0 and intermediate // unit >= world]
    return min(candidates, key=score) if candidates else 16


def layout_ownership_unit(policy: dict, intermediate: int, world: int) -> int:
    if world not in policy['exact_worlds']:
        return policy['legacy_unit_columns']
    return (nvfp4_ownership_unit(intermediate, world) if policy['unit_columns'] == 16
            else policy['unit_columns'])

def checkpoint_expert_format(model: str) -> str | None:
    target = model.strip().lower()
    if not target:
        return None
    entries = json.loads(RANGES_PATH.read_text())['entries']
    for key, entry in entries.items():
        if entry.get('basis') == 'companion' or key == 'step5:nvfp4':
            continue
        fmt = key.split(':', 1)[1]
        for item in entry.get('checkpoints', ()):
            ckpt = (item.get('model', '') if isinstance(item, dict) else str(item)).lower()
            if ckpt == target:
                return 'exl3' if fmt.startswith('exl3') else ('nvfp4' if fmt.startswith('nvfp4') else 'fp8')
    return None


def width_keys(intermediate: int, unit: int, world: int, *, exl3: bool = False,
               native: bool = False, nvfp4: bool = False) -> set[tuple[bool, int]]:
    """Descriptor ABI and stored columns; world/rank do not determine code."""
    if native and not exl3 and not nvfp4:
        unit = layout_policy().ownership_unit(intermediate, world)
    if not 1 <= world <= 8 or intermediate % unit or intermediate // unit < world:
        return set()
    units = intermediate // unit
    if exl3 and units % world:
        return {(True, -(-units // world) * unit)}
    if nvfp4 and intermediate % (128 * world):
        widest = -(-units // world) * unit
        return {(False, -(-widest // 128) * 128)}
    return {(False, units // world * unit), (False, -(-units // world) * unit)}


def package_worlds(family: str, format: str) -> list[int]:
    # Both activation packages use the same ten whole H128 blocks. These
    # are geometrically valid exports, independent of runtime admission.
    if family in LING33_FP8_GEOMETRIES and format == 'fp8':
        return [n for n in range(1, 9) if width_keys(1280, 128, n)]
    entry = package_entry(family, format)
    if entry.get('deprecated'):
        return entry['worlds']
    exl3 = format.startswith('exl3')
    native = family in ('v41', 'dsv4f', 'dsv4p') and not exl3
    nvfp4 = format in ('nvfp4', 'nvfp4a4')
    unit = native_layout(family, format)['coverage_unit_columns']
    intermediate = entry['intermediate']
    options = dict(exl3=exl3, native=native, nvfp4=nvfp4)
    available = set().union(*(width_keys(intermediate, unit, n, **options) for n in entry['worlds']))
    # Emit every metadata alias the planner can admit using these same objects.
    return [n for n in range(1, 9)
            if (needed := width_keys(intermediate, unit, n, **options))
            and needed <= available]


def geometry_worlds(geometry: str) -> list[int]:
    family, format = _split_geometry(geometry)
    return package_worlds(family, format)


# Stable legacy ABI ids. Unequal source ownership selects width-keyed artifacts.
NATIVE_SPARK_ROLE_IDS = {2: 5, 3: 6, 4: 1, 6: 7, 8: 8}
NATIVE_WIDTH_ROLE_BASE = 65536


def _native_widths(intermediate: int, world: int) -> list[int]:
    unit = layout_policy().ownership_unit(intermediate, world)
    if not 1 <= world <= 8 or intermediate <= 0 or intermediate % unit or intermediate // unit < world:
        raise ValueError("invalid native shard geometry")
    units = intermediate // unit
    return sorted({unit * (units // world), unit * -(-units // world)}, reverse=True)


def native_width_role(width: int) -> int:
    if width <= 0 or width % 32 or width > 8192:
        raise ValueError("invalid native artifact width")
    return NATIVE_WIDTH_ROLE_BASE + width


class NativeArtifact(NamedTuple):
    role: int
    logical: int
    stored: int
    name: str

    def prefix(self, family: str = "v41") -> str:
        suffix = "" if self.name == "spark" else "_" + self.name
        return f"cuteafd_{family}{suffix}_expert_"


def native_spark_artifacts(family: str = "v41") -> dict[int, tuple[NativeArtifact, ...]]:
    """World -> distinct adjacent executable artifacts, including equal worlds.

    Legacy equal-world symbol identities are retained. Source ownership is not
    an executable key: unequal ranks rotate between these same two artifacts.
    Load the adjacent policy file explicitly so isolated release archives use
    their own inputs rather than a publisher checkout on sys.path.
    """
    policy = layout_policy()
    hidden = {"v41": 5120, "dsv4f": 4096, "dsv4p": 7168}[family]
    intermediate = package_entry(family, "mxfp4")["intermediate"]
    result = {}
    for world in package_worlds(family, "mxfp4"):
        widths = _native_widths(intermediate, world)
        unequal = len(widths) > 1
        result[world] = tuple(NativeArtifact(
            native_width_role(width) if unequal else NATIVE_SPARK_ROLE_IDS[world],
            width, policy.stored_width(hidden, width),
            f"spark_w{width}" if unequal else "spark" if world == 4 else f"spark_tp{world}")
            for width in widths)
    return result


def native_shard(world: int, rank: int, layer: int, family: str = "v41") -> tuple[int, NativeArtifact]:
    """Actual checkpoint source offset and artifact for one absolute layer."""
    artifacts = native_spark_artifacts(family)[world]
    intermediate = package_entry(family, "mxfp4")["intermediate"]
    if not 0 <= rank < world or layer < 0:
        raise ValueError("invalid native shard rank/layer")
    unit = layout_policy().ownership_unit(intermediate, world)
    units = intermediate // unit
    base, extra = divmod(units, world)
    canonical = (rank - layer) % world if extra else rank
    width = unit * (base + (canonical < extra))
    first = unit * (canonical * base + min(canonical, extra))
    return first, next(artifact for artifact in artifacts if artifact.logical == width)


def cmake_artifacts() -> str:
    """Build consumers select the same world artifacts as staging and admission."""
    lines = ["# Generated from spark_packages.native_spark_artifacts."]
    for family in ("v41", "dsv4f", "dsv4p"):
        for world, artifacts in native_spark_artifacts(family).items():
            names = ";".join(artifact.name for artifact in artifacts)
            lines.append(f'set(CUTEAFD_NATIVE_ARTIFACTS_{family}_{world} "{names}")')
    return "\n".join([*lines, ""])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmake", type=Path, required=True)
    args = parser.parse_args()
    args.cmake.write_text(cmake_artifacts())
