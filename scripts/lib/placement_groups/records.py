"""Projection of measured kernel records. Never manufacture a missing SM170 comparison."""
from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
import json
from os.path import commonprefix
from pathlib import Path
import zlib

from .identity import canonical, hexdigest, key, parse, relative, xxh128

# GROUP schema 3 seals exactly one zlib stream of the canonical schema 3
# index. Bound decoded memory independently of the aggregate wire budget.
MAX_INDEX_BYTES = 5 * 1024**2
COMPRESSION_LEVEL = 6


def encoder_identity():
    # zlib-ng compatibility mode can report a zlib API version. Include its
    # separate version when Python exposes it, plus the actual encoder output
    # on this normalizer source to distinguish builds sharing a version string.
    probe = zlib.compress(Path(__file__).read_bytes(), level=COMPRESSION_LEVEL)
    return key("record-encoder", dict(runtime=zlib.ZLIB_RUNTIME_VERSION,
                                      zlib_ng=getattr(zlib, "ZLIBNG_VERSION", None),
                                      level=COMPRESSION_LEVEL, probe=xxh128(probe)))


def envelope(index):
    if len(index) > MAX_INDEX_BYTES:
        raise ValueError("oversized placement record index")
    return zlib.compress(index, level=COMPRESSION_LEVEL)


def unpack(compressed):
    stream = zlib.decompressobj()
    try:
        body = stream.decompress(compressed, MAX_INDEX_BYTES + 1)
    except zlib.error as exc:
        raise ValueError("invalid placement record stream") from exc
    if len(body) > MAX_INDEX_BYTES or not stream.eof or stream.unused_data:
        raise ValueError("oversized, truncated or trailing placement record stream")
    index = parse(body)
    if canonical(index) != body:
        raise ValueError("noncanonical placement record index")
    return index


def _encode(digest):
    return urlsafe_b64encode(bytes.fromhex(hexdigest(digest, 64))).decode().rstrip("=")


def _decode(text):
    if type(text) is not str or len(text) != 43:
        raise ValueError("invalid SHA-256 encoding")
    digest = urlsafe_b64decode(text + "=").hex()
    if _encode(digest) != text:
        raise ValueError("noncanonical SHA-256 encoding")
    return digest


def _prefixes(values):
    previous = ""
    for value in values:
        length = len(commonprefix([previous, value]))
        yield [length, value[length:]]
        previous = value


def _resources(kernels, symbols):
    rows = []
    for symbol, attributes in sorted(kernels.items()):
        if not symbol or set(attributes) != {"max_threads", "registers", "static_smem_bytes"}:
            raise ValueError("unsupported kernel resource record")
        values = [attributes[k] for k in ("max_threads", "registers", "static_smem_bytes")]
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError(f"invalid resources for {symbol}")
        rows.append([symbols.setdefault(symbol, len(symbols)), *values])
    if not rows:
        raise ValueError("missing kernel resources")
    return rows


def pack(records):
    """Keep external SHA-256 identities intact and intern repeated per-job evidence.

    All SHA-256 values use unpadded base64url. Paths, labels and symbols share prefixes
    with their predecessor (Unicode code points). Row = label, read set, IR kind,
    IR index, ABI, object, ordered cubin IDs, plan digest,
    exact 170/188 parity. A PTX object can legitimately lack a C header.
    """
    if not records:
        raise ValueError("empty group")
    read_sets, symbols, cubins, rows = {}, {}, {}, []
    path_ids = {path: i for i, path in enumerate(sorted({p for r in records.values()
                                                       for p in r["source_reads_sha256"]}))}
    sources, images, ir = {}, [], {}
    for (label, record), prefix in zip(records.items(), _prefixes(records), strict=True):
        relative(label)
        obj = hexdigest(record["object_sha256"], 64)
        if record.get("sm170_object_sha256") != obj:
            raise ValueError(f"{label}: missing or different SM170 evidence")
        kind = record["ir_kind"]
        if kind not in ("original_mlir", "ptx"):
            raise ValueError(f"unknown IR kind {kind}")
        abi = record["abi_sha256"]
        if abi is not None or kind != "ptx":
            hexdigest(abi, 64)
        reads = record["source_reads_sha256"]
        if not reads:
            raise ValueError(f"{label}: missing source reads")
        for path, digest in reads.items():
            if path not in sources:
                sources[relative(path)] = hexdigest(digest, 64)
            elif sources[path] != digest:
                raise ValueError(f"{path}: inconsistent source reads")
        indices = tuple(sorted(path_ids[p] for p in reads))
        refs = []
        for resource in record["resources"]:
            digest = hexdigest(resource["cubin_sha256"], 64)
            kernels = _resources(resource["kernels"], symbols)
            if digest not in cubins:
                cubins[digest] = len(images)
                images.append([digest, kernels])
            elif images[cubins[digest]][1] != kernels:
                raise ValueError(f"{label}: conflicting cubin resources")
            refs.append(cubins[digest])
        if not refs or [images[i][0] for i in refs] != record["cubin_sha256"]:
            raise ValueError(f"{label}: inconsistent cubin inventory")
        # Plans are payloads, not key JSON. Measured launch parameters can be fractional.
        plan = record["plan"]
        plan_id = None if plan is None else xxh128(json.dumps(
            plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        rows.append([prefix, read_sets.setdefault(indices, len(read_sets)), int(kind == "ptx"),
                     ir.setdefault(record["ir_sha256"], len(ir)), _encode(abi) if abi else None,
                     _encode(obj), refs, plan_id, 1])
    paths = [[n, tail, _encode(sources[path])] for path, (n, tail) in zip(path_ids, _prefixes(path_ids))]
    return canonical(dict(schema=3, paths=paths, reads=[list(r) for r in read_sets],
                          sources_xxh128=key("read-results", sources), symbols=list(_prefixes(symbols)),
                          images=[[_encode(digest), kernels] for digest, kernels in images],
                          ir=[_encode(digest) for digest in ir], rows=rows))


def labels(index):
    """Expand labels in original catalog order, including package subdirectories."""
    previous = ""
    for row in index["rows"]:
        length, suffix = row[0]
        if type(length) is not int or not 0 <= length <= len(previous) or not isinstance(suffix, str):
            raise ValueError("invalid label prefix")
        label = relative(previous[:length] + suffix)
        if len(commonprefix([previous, label])) != length:
            raise ValueError("noncanonical label prefix")
        yield label
        previous = label


def labels_xxh128(labels):
    labels = list(labels)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("empty or duplicate label inventory")
    return key("labels", [relative(v) for v in labels])


def source_results(index):
    previous, paths = "", {}
    for length, suffix, digest in index["paths"]:
        if type(length) is not int or not 0 <= length <= len(previous):
            raise ValueError("invalid source path prefix")
        path = relative(previous[:length] + suffix)
        if path <= previous or len(commonprefix([previous, path])) != length:
            raise ValueError("noncanonical source path order")
        paths[path] = _decode(digest)
        previous = path
    if not paths or key("read-results", paths) != index["sources_xxh128"]:
        raise ValueError("inconsistent source coverage")
    for reads in index["reads"]:
        if (not reads or reads != sorted(set(reads))
                or any(type(i) is not int or i < 0 or i >= len(paths) for i in reads)):
            raise ValueError("invalid source references")
    return paths
