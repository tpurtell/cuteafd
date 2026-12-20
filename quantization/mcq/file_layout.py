"""Quant output file layout: whole layers per file, one stack per file.

TJ's rule (ask #132, 2026-12-07) for every published quant:
- routed experts: at most one file per layer;
- core (everything that is not a routed expert): at most one file per layer;
- files ideally hold several layers and land between 2 and 5 GB;
- each stack (shared experts, shared native core, original core, each stored
  compact core, PLE/Engram tables) has its own files and never mixes with
  another stack in one file.

Encoders may still compute and seal experts in blocks; only the output files
change. Planning works from tensor names and payload sizes only. The checker
works from index weight maps only, so it can audit any published snapshot.
Pure standard library: no tensor reads, no hashing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

from .mc_package import mc_manifest

MIN_FILE_BYTES = 2_000_000_000
MAX_FILE_BYTES = 5_000_000_000
VIEWS = tuple(mc_manifest.FILES)
INDEXES = {view: files[0] for view, files in mc_manifest.FILES.items()}
MC_MANIFEST = mc_manifest.MANIFEST

# The first `<container>.<n>.` segment names the layer: decoder `layers`,
# vision `blocks`, GPT-style `h`, and drafter `mtp`/`mtp_layers` containers.
_LAYER = re.compile(r'(?:^|\.)((?:[a-z_]*layers?|[a-z_]*blocks?|h|mtp[a-z_]*)\.(\d+))\.')
_EXPERT = re.compile(r'\.experts\.')
# Per-layer embedding lookup tables (V4.1 PLE, Hy4 Engram, Qwen PLE n-gram
# shards) are huge whole tensors that serve from their own mapping; each may sit
# in its own file. Their projections and norms are ordinary core.
_TABLE = re.compile(r'\.(?:engram\.embed|engram_layer\.multi_head_embedding\.embedding'
                    r'|ple_embedding\.ngram_embedding)\.')
_SAFE_STACK = re.compile(r'[a-z0-9][a-z0-9-]{0,31}')


def layer_unit(name):
    """Return ``(prefix, index)`` for a layer tensor, or ``None`` for outer tensors."""
    match = _LAYER.search(name)
    if match is None:
        return None
    return (name[:match.start(2)], int(match[2]))


def is_expert(name):
    return _EXPERT.search(name) is not None


def is_table(name):
    return _TABLE.search(name) is not None


def tensor_stack(name, *, shared=True, view=None):
    """Stack for one tensor: shared tensors split by role; view tensors by view."""
    if not shared:
        if view not in VIEWS:
            raise ValueError(f'unknown core view {view!r}')
        return view
    if is_table(name):
        return 'tables'
    return 'experts' if is_expert(name) else 'native'


def _unit_key(name):
    if is_table(name):
        return ('table', name)  # one table tensor is the indivisible unit
    unit = layer_unit(name)
    return ('layer', unit) if unit is not None else ('outer', name)


def _order(key):
    kind, value = key
    if kind == 'layer':
        return (0, value[0], value[1], '')
    return (1, '', 0, value)


def pack_stack(sizes, *, min_bytes=MIN_FILE_BYTES, max_bytes=MAX_FILE_BYTES, unit_of=None):
    """Pack one stack into ordered files of whole layers.

    ``sizes`` maps tensor names to payload bytes. A layer is never split; a
    layer larger than ``max_bytes`` gets a file of its own. Outer tensors
    (embeddings, final norm, head) pack after the last layer at tensor
    granularity. Files are balanced toward ``total / ceil(total / max_bytes)``.
    ``unit_of`` maps a name to its unit key (``('layer', (prefix, index))``,
    ``('table', name)`` or ``('outer', name)``) where the name alone does not
    say it (FITQ 2.0 sign records carry their layer in the record).
    """
    unit_of = unit_of or _unit_key
    if (type(min_bytes) is not int or type(max_bytes) is not int
            or not 0 < min_bytes <= max_bytes):
        raise ValueError('invalid file size bounds')
    if not sizes:
        return []
    units = {}
    for name, size in sizes.items():
        if not isinstance(name, str) or not name or name == '__metadata__':
            raise ValueError('invalid tensor name')
        if type(size) is not int or size < 0:
            raise ValueError(f'invalid payload size for {name}')
        units.setdefault(unit_of(name), []).append(name)
    ordered = sorted(units, key=_order)
    total = sum(sizes.values())
    target = total / max(1, math.ceil(total / max_bytes))
    files, current = [], []
    used = 0
    for key in ordered:
        names = sorted(units[key])
        size = sum(sizes[n] for n in names)
        if current and (used + size > max_bytes or used >= target):
            files.append(current)
            current, used = [], 0
        current.append((names, size))
        used += size
    if current:
        files.append(current)
    if len(files) > 1 and sum(s for _, s in files[-1]) < min_bytes:
        # Re-split the last two files at the whole-unit boundary that is most
        # even within max_bytes; this merges them when one file fits.
        tail = files[-2] + files[-1]
        total_tail = sum(s for _, s in tail)
        best, prefix = None, 0
        for cut in range(1, len(tail) + 1):
            prefix += tail[cut - 1][1]
            rest = total_tail - prefix
            if prefix > max_bytes or (cut < len(tail) and rest > max_bytes):
                continue
            score = (cut < len(tail), abs(prefix - rest))
            if best is None or score < best[0]:
                best = (score, cut)
        if best is not None:
            cut = best[1]
            files[-2:] = [part for part in (tail[:cut], tail[cut:]) if part]
    return [[n for names, _ in part for n in names] for part in files]


def plan_files(stacks, *, min_bytes=MIN_FILE_BYTES, max_bytes=MAX_FILE_BYTES):
    """Plan ``{filename: (stack, names)}`` for ``{stack: {name: bytes}}``.

    Filenames are ``<stack>-<i>-of-<n>.safetensors``; loaders find tensors
    only through the index, never through these names.
    """
    plan = {}
    for stack in sorted(stacks):
        if not _SAFE_STACK.fullmatch(stack):
            raise ValueError(f'unsafe stack name {stack!r}')
        files = pack_stack(stacks[stack], min_bytes=min_bytes, max_bytes=max_bytes)
        for number, names in enumerate(files, 1):
            plan[f'{stack}-{number:05d}-of-{len(files):05d}.safetensors'] = (stack, names)
    return plan


def mc_tensor_stacks(weight_maps):
    """Assign each physical tensor ``(file, name)`` of an MC package to its stack.

    Compact views reuse tensor names, so a tensor is identified by its file too.
    Tensors that every view maps to the same file are shared (experts, native
    core, tables). Others belong to the lowest view that maps them there, so a
    K6 drafter fallback that aliases K8 bytes stays in the K8 stack.
    """
    views = [v for v in VIEWS if v in weight_maps]
    if 'original' not in views or len(views) < 2:
        raise ValueError('MC layout check needs the original and a compact index')
    stacks = {}
    for view in views:
        for name, filename in weight_maps[view].items():
            if (filename, name) in stacks:
                continue
            present = [v for v in views if weight_maps[v].get(name) == filename]
            shared = len(present) == len(views)
            stacks[filename, name] = tensor_stack(name, shared=shared, view=None if shared else present[0])
    return stacks


def plain_tensor_stacks(weight_map):
    """Stacks for an ordinary single-index checkpoint: experts, core, tables."""
    return {(filename, name): ('tables' if is_table(name) else 'experts' if is_expert(name) else 'core')
            for name, filename in weight_map.items()}


def check_layout(file_tensors, stacks):
    """Rule violations for ``{filename: names}`` under ``{(filename, name): stack}``."""
    errors = []
    spans = {}
    for filename, names in sorted(file_tensors.items()):
        present = sorted({stacks[filename, n] for n in names})
        if len(present) > 1:
            errors.append(f'{filename} mixes stacks {", ".join(present)}')
        for name in names:
            unit = layer_unit(name)
            if unit is not None and not is_table(name):
                spans.setdefault((stacks[filename, name], unit), set()).add(filename)
    for (stack, (prefix, index)), files in sorted(spans.items()):
        if len(files) > 1:
            errors.append(f'{stack} {prefix}{index} spans {len(files)} files')
    return errors


def require_layout(file_tensors, stacks, *, what='export'):
    errors = check_layout(file_tensors, stacks)
    if errors:
        shown = '; '.join(errors[:4]) + (f'; and {len(errors) - 4} more' if len(errors) > 4 else '')
        raise ValueError(f'{what} file layout breaks the one-file-per-layer stack rule: {shown}')


def files_of(weight_maps):
    """Invert one or more weight maps into ``{filename: names}``."""
    files = {}
    for weight_map in weight_maps:
        for name, filename in weight_map.items():
            files.setdefault(filename, set()).add(name)
    return {filename: sorted(names) for filename, names in files.items()}


def snapshot_layout(root):
    """Read a snapshot's index files and return ``(file_tensors, stacks)``."""
    root = Path(root)
    maps = {}
    for view, index in INDEXES.items():
        path = root / index
        if path.is_file():
            maps[view] = json.loads(path.read_text())['weight_map']
    if 'original' not in maps:
        raise ValueError('snapshot has no model.safetensors.index.json')
    if (root / MC_MANIFEST).is_file() or len(maps) > 1:
        stacks = mc_tensor_stacks(maps)
    else:
        stacks = plain_tensor_stacks(maps['original'])
    return files_of(maps.values()), stacks


def require_snapshot_layout(root, *, what='package'):
    file_tensors, stacks = snapshot_layout(root)
    require_layout(file_tensors, stacks, what=what)
    return dict(files=len(file_tensors), stacks=sorted(set(stacks.values())))


def audit(root):
    """Per-stack file counts, layer spans and file sizes for one snapshot."""
    root = Path(root)
    file_tensors, stacks = snapshot_layout(root)
    rows = {}
    for filename, names in file_tensors.items():
        stack = '+'.join(sorted({stacks[filename, n] for n in names}))
        row = rows.setdefault(stack, dict(files=0, bytes=0, min_file=None, max_file=0, layers={}))
        size = (root / filename).stat().st_size
        row['files'] += 1
        row['bytes'] += size
        row['min_file'] = size if row['min_file'] is None else min(row['min_file'], size)
        row['max_file'] = max(row['max_file'], size)
        for unit in {layer_unit(n) for n in names} - {None}:
            row['layers'].setdefault(f'{unit[0]}{unit[1]}', set()).add(filename)
    for row in rows.values():
        spans = [len(files) for files in row.pop('layers').values()]
        row['layers'] = len(spans)
        row['max_files_per_layer'] = max(spans, default=0)
    return dict(files=len(file_tensors), stacks=rows, violations=check_layout(file_tensors, stacks))
