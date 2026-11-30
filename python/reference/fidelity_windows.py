"""Host-only contracts shared by the set builder, goldens and converter."""
from __future__ import annotations

import contextvars
import copy
import ctypes
import gc
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/lib'))
from allocatable_memory import cuda_allocatable_memory_info

SET_SCHEMA = "cuteafd.fidelity.set/1"
MAX_TOKENS = 16384

LONGCTX_PROFILE = "longctx-v1"
LONGCTX_PREFIX_SCHEMA = "cuteafd.fidelity.prefix/2"
LONGCTX_PREFIX_PROBE_SCHEMA = "cuteafd.fidelity.prefix-probe/2"
LONGCTX_WINDOWS = 32
LONGCTX_CELL_WINDOWS = 8
LONGCTX_SCORED_ROWS = 512
LONGCTX_MIN_SCORE_FROM = 16384
LONGCTX_BAND_SPLIT = 24576
LONGCTX_MAX_SCORE_FROM = 32256
LONGCTX_MAX_TOKENS = 32768
LONGCTX_PROOF_SHIFT = 64
LONGCTX_BAND_PROOF_MIN_CANONICAL_SCORE_FROM = {
    "16-24K": LONGCTX_MIN_SCORE_FROM + LONGCTX_PROOF_SHIFT,   # 16448 -> proof_score_from >= 16384
    "24-32K": LONGCTX_BAND_SPLIT + LONGCTX_PROOF_SHIFT,       # 24640 -> proof_score_from >= 24576
}
LONGCTX_DOMAINS = {"A": "long_reasoning_retrieval", "B": "long_code"}
LONGCTX_UPPER_EDGE_SCORE_FROM = 30720
LONGCTX_UPPER_EDGE_PER_DOMAIN = 2
LONGCTX_CEILING_MIN_SCORE_FROM = 32000
LONGCTX_MIN_VOCAB = 1025
LONGCTX_PROOF_RANGE_NOTE = (
    "64-token-shifted prefix check on actual full-length canonical window; "
    "not asserted to be its canonical scored suffix"
)


def validate_public_text(text: str, *, scored_text: bool = False) -> None:
    """Reject publication blockers without changing text or blocking public fabric names."""
    credentials = re.compile(
        r"\bhf_[A-Za-z0-9]{20,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
        r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b|\bsk-[A-Za-z0-9_-]{20,}\b"
        r"|-----BEGIN (?:[A-Z0-9 ]*PRIVATE KEY|OPENSSH PRIVATE KEY)-----"
        r"|\b(?:api[_-]?key|access[_-]?token|authorization|password|secret)"
        r"\s*[=:]\s*[\"']?[A-Za-z0-9_+/.-]{20,}", re.I)
    if credentials.search(text):
        raise ValueError("credential or private-key publication blocker")
    if re.search(r"\b(?:tj|tpurtell)\b", text, re.I):
        raise ValueError("personal-data publication blocker")


def validate_public_metadata(value) -> None:
    """Reject credentials and our own identity in public text and metadata."""
    if isinstance(value, str):
        validate_public_text(value)
    elif isinstance(value, list):
        for item in value:
            validate_public_metadata(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            validate_public_text(key)
            validate_public_metadata(item)


def validate_text_source(panel: dict) -> None:
    """Only own-model text or an explicitly declared higher-fidelity source may ship."""
    scored = panel.get("checkpoint")
    arm = panel.get("generation_arm", {})
    source = arm.get("checkpoint")
    if not scored or not source:
        raise ValueError("fidelity text source and scored checkpoint are required")
    if source == scored:
        return
    declaration = panel.get("text_source_declaration", {})
    if (declaration.get("scored_checkpoint") != scored or declaration.get("text_checkpoint") != source
            or declaration.get("relationship") != "higher_fidelity_same_model"
            or declaration.get("source_kind") not in ("official_api", "original_checkpoint")
            or not declaration.get("evidence")):
        raise ValueError("borrowed window text is not a declared higher-fidelity source of the scored model")


def rss_bytes() -> int:
    """Current Linux RSS, not ru_maxrss's irreversible peak."""
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def release_checkpoint(cuda, *readers):
    # Copy completion precedes releasing mapped checkpoint backing storage.
    if cuda is not None:
        cuda.synchronize()
    for reader in readers:
        for handle in reader.files.values():
            handle.__exit__(None, None, None)
            del handle
        reader.files.clear()
    gc.collect()
    # glibc may retain freed CPU staging arenas, especially on unified-memory ARM.
    # Return them to the OS so the next layer's admission sees actual live storage.
    libc = ctypes.CDLL(None)
    trim = getattr(libc, "malloc_trim", None)
    if trim is not None:
        trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int
        trim(0)
    if cuda is not None:
        cuda.empty_cache()


class LayerCheckpoints:
    """Keep a complete hash-sealed BF16 layer until its successor is committed."""

    def __init__(self, root: Path, binding: dict, shapes: dict, *, resume: Path | None = None,
                 streaming: bool = False, resume_binding: dict | None = None,
                 retain_previous: bool = False):
        import shutil
        self.root, self.binding, self.shapes = root, binding, shapes
        self.streaming = streaming
        self.resume_binding = binding if resume_binding is None else resume_binding
        self.retain_previous = retain_previous
        self.retained = []
        self.bytes_per_layer = sum(int(np.prod(shape)) * 2 for shape in shapes.values())
        root.mkdir(parents=True, exist_ok=False)
        if shutil.disk_usage(root).free < (3 if retain_previous else 2) * self.bytes_per_layer + 100 * 2**30:
            raise RuntimeError("layer checkpoints require retained layers plus100GiB NVMe headroom")
        self.previous = None
        self.resumed = None if resume is None else self.read(resume, binding=self.resume_binding)

    def read(self, root: Path, *, binding=None):
        pointer = json.loads((root / "latest.json").read_text())
        folder = root / pointer["layer"]
        if folder.parent != root or not re.fullmatch(r"layer[0-9]+", folder.name):
            raise ValueError("unsafe layer checkpoint path")
        seal_bytes = (folder / "seal.json").read_bytes()
        if hashlib.sha256(seal_bytes).hexdigest() != pointer["seal_sha256"]:
            raise ValueError("layer checkpoint seal changed")
        seal = json.loads(seal_bytes)
        if (type(seal["layer_id"]) is not int or seal["layer_id"] < 0
                or folder.name != f"layer{seal['layer_id']:02d}"
                or len(seal["seconds_per_layer"]) != seal["layer_id"] + 1):
            raise ValueError("invalid layer checkpoint extent")
        if seal["binding"] != (self.binding if binding is None else binding) or seal["shapes"] != self.shapes:
            raise ValueError("layer checkpoint source/set/snapshot/shape identity differs")
        if set(seal["files"]) != set(self.shapes):
            raise ValueError("incomplete layer checkpoint window set")
        states = []
        for name, shape in self.shapes.items():
            entry = seal["files"][name]
            path = folder / (name + ".bin")
            if path.resolve().parent != folder.resolve():
                raise ValueError("layer checkpoint escapes its directory")
            size = int(np.prod(shape)) * 2
            if self.streaming:
                state = WindowCheckpoint(path, shape, entry)
                state.verify()
                states.append(state)
            else:
                data = path.read_bytes()
                if len(data) != size or entry["bytes"] != size or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                    raise ValueError("layer checkpoint bytes changed")
                states.append(np.frombuffer(data, dtype="<u2").reshape(shape).copy())
        return seal["layer_id"], states, seal["seconds_per_layer"]

    def commit(self, layer_id: int, states, seconds_per_layer):
        import shutil
        if shutil.disk_usage(self.root).free < self.bytes_per_layer + 100 * 2**30:
            raise RuntimeError("layer checkpoint write would violate100GiB NVMe headroom")
        folder = self.root / f"layer{layer_id:02d}"
        if getattr(self, "pending", None) != folder:
            folder.mkdir(exist_ok=False)
        files = {}
        if len(states) != len(self.shapes):
            raise ValueError("incomplete layer checkpoint state set")
        for (name, shape), state in zip(self.shapes.items(), states):
            if isinstance(state, WindowCheckpoint):
                if state.path != folder / (name + ".bin") or state.shape != shape:
                    raise ValueError("streamed checkpoint belongs to a different layer/window")
                state.verify()
                files[name] = state.entry
            else:
                if list(state.shape) != shape or state.dtype != np.dtype("uint16"):
                    raise ValueError("layer checkpoint requires exact BF16 bits/shape")
                files[name] = self.write_window(folder, name, state).entry
        seal = {"layer_id": layer_id, "binding": self.binding, "shapes": self.shapes,
                "seconds_per_layer": seconds_per_layer, "files": files}
        seal_bytes = canonical(seal) + b"\n"
        with (folder / "seal.json").open("xb") as stream:
            stream.write(seal_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        pointer = {"layer": folder.name, "seal_sha256": hashlib.sha256(seal_bytes).hexdigest()}
        temporary = self.root / "latest.pending"
        with temporary.open("xb") as stream:
            stream.write(canonical(pointer) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        for directory in (folder, self.root):
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        temporary.replace(self.root / "latest.json")
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        self.retained.append(folder)
        while len(self.retained) > (2 if self.retain_previous else 1):
            shutil.rmtree(self.retained.pop(0))
        self.previous = folder
        self.pending = None
        print(f"layer checkpoint committed: layer={layer_id} bytes={self.bytes_per_layer}", flush=True)

    def begin(self, layer_id):
        import shutil
        if shutil.disk_usage(self.root).free < self.bytes_per_layer + 100 * 2**30:
            raise RuntimeError("layer checkpoint write would violate100GiB NVMe headroom")
        self.pending = self.root / ("embedding" if layer_id == -1 else f"layer{layer_id:02d}")
        self.pending.mkdir(exist_ok=False)
        return self.pending

    def write_window(self, folder, name, state):
        shape = self.shapes[name]
        if list(state.shape) != shape or state.dtype != np.dtype("uint16"):
            raise ValueError("layer checkpoint requires exact BF16 bits/shape")
        path = folder / (name + ".bin")
        # memoryview avoids a second window-sized anonymous copy during persistence.
        data = memoryview(np.ascontiguousarray(state, dtype="<u2")).cast("B")
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return WindowCheckpoint(path, shape, {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})


class WindowCheckpoint:
    """An immutable window descriptor; only one payload enters anonymous RAM at a time."""

    def __init__(self, path, shape, entry):
        self.path, self.shape, self.entry = path, shape, entry

    def verify(self):
        digest = hashlib.sha256()
        with self.path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 2**20), b""):
                digest.update(chunk)
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if (self.path.stat().st_size != int(np.prod(self.shape)) * 2
                or self.path.stat().st_size != self.entry["bytes"]
                or digest.hexdigest() != self.entry["sha256"]):
            raise ValueError("layer checkpoint bytes changed")

    def load(self):
        self.verify()
        with self.path.open("rb") as stream:
            value = np.fromfile(stream, dtype="<u2").reshape(self.shape)
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return value


def release_reference_page_cache(request: Path, response: Path, label: str, *, timeout=180):
    """Ask the lock-owning host runner to release clean FUSE backing pages."""
    token = f"{os.getpid()}-{time.monotonic_ns()}"
    request.mkdir(parents=True, exist_ok=True)
    response.mkdir(parents=True, exist_ok=True)
    (request / token).write_bytes(canonical({"token": token, "label": label}) + b"\n")
    print(f"REFERENCE_CACHE_REQUEST {token}", flush=True)
    deadline = time.monotonic() + timeout
    reply_path = response / token
    while not reply_path.exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("host page-cache release timed out")
        time.sleep(0.1)
    reply = json.loads(reply_path.read_bytes())
    if reply.get("token") != token or reply.get("complete") is not True:
        raise RuntimeError("host page-cache release failed")
    print(f"reference page cache released: {label}", flush=True)


def log_reference_cuda_memory(cuda, label):
    """Separate live tensors, allocator cache and driver-visible unified memory."""
    cuda.synchronize()
    free, total = cuda.mem_get_info()
    stats = {"allocated": cuda.memory_allocated(), "reserved": cuda.memory_reserved(),
             "free": free, "total": total, "rss": rss_bytes()}
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    stats.update({name: int(info[name].split()[0]) * 1024
                  for name in ("MemFree", "MemAvailable", "Cached", "AnonPages")})
    print(f"reference CUDA {label}: " + " ".join(
        f"{name}={value / 2**30:.3f}GiB" for name, value in stats.items()) +
        " (raw cudaMemGetInfo; GB10 under-reports reclaimable page cache)", flush=True)
    return stats


def admit_reference_memory(cuda, required_peak_bytes, *, margin_bytes=4 * 2**30):
    """GB10 reclaims page cache; discrete devices retain CUDA free admission."""
    cuda.synchronize()
    available, _, measure = cuda_allocatable_memory_info(cuda)
    required = required_peak_bytes + margin_bytes
    print(f"reference admission allocatable={available / 2**30:.3f}GiB measure={measure} "
          f"required={required / 2**30:.3f}GiB RSS={rss_bytes() / 2**30:.3f}GiB", flush=True)
    if available < required:
        raise RuntimeError("reference unified CUDA/host admission failed before allocation")


def read_tokens_file(path, vocab=None):
    """A ``tokens.bin`` (little-endian u32 ids) exactly as written, never re-tokenized."""
    data = Path(path).read_bytes()
    if not data or len(data) % 4:
        raise ValueError(f"{path}: {len(data)} bytes is not a nonempty little-endian u32 token file")
    tokens = np.frombuffer(data, dtype="<u4").tolist()
    if vocab is not None and max(tokens) >= vocab:
        raise ValueError(f"{path}: token id {max(tokens)} is outside the vocabulary ({vocab})")
    return tokens


def write_tokens_file(path, tokens):
    """The u32 ``tokens.bin`` layout ``read_tokens_file`` reads and the goldens emit."""
    Path(path).write_bytes(np.asarray(tokens, dtype="<u4").tobytes())


def log_checkpoint_reads(label, readers, before, started):
    """Logical cloned/sliced tensor bytes, not physical FUSE or archive traffic."""
    elapsed = time.monotonic() - started
    size = sum(reader.read_bytes for reader in readers) - before
    read_seconds = sum(reader.read_seconds for reader in readers)
    print(f"checkpoint reads {label}: utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
          f"bytes={size} elapsed={elapsed:.3f}s MB/s={size / 1e6 / max(elapsed, 1e-9):.3f} "
          f"cumulative_read_seconds={read_seconds:.3f}", flush=True)


class CheckpointStorage:
    """Bound CPU shard lifetimes; CUDA is injected so CPU contracts stay host-only."""

    def __init__(self, cuda, *readers, max_rss_gib=80, max_growth_gib=8):
        self.cuda, self.readers = cuda, readers
        self.max_rss = int(max_rss_gib * 2**30)
        self.max_growth = int(max_growth_gib * 2**30)
        if self.max_rss <= 0 or self.max_growth < 0:
            raise ValueError("invalid checkpoint RSS bounds")
        self.release()
        self.baseline = rss_bytes()
        self.check("embedding")

    def release(self):
        release_checkpoint(self.cuda, *self.readers)

    def check(self, label):
        current = rss_bytes()
        limit = min(self.max_rss, self.baseline + self.max_growth)
        print(f"checkpoint memory {label}: RSS={current / 2**30:.3f} GiB "
              f"baseline={self.baseline / 2**30:.3f} limit={limit / 2**30:.3f}", flush=True)
        if current > limit:
            raise RuntimeError(f"checkpoint RSS bound exceeded after {label}: {current} > {limit}")
        self.baseline = min(self.baseline, current)
        return current


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode()


def load_json_strict(raw: bytes | str, label: str = "json") -> object:
    """Parse JSON while refusing any duplicate object keys (Review #363 NIT 4)."""
    def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
        out: dict = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key {key!r} in {label}")
            out[key] = value
        return out

    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    return json.loads(text, object_pairs_hook=_no_duplicate_keys)


def set_hash(manifest: dict) -> str:
    return hashlib.sha256(canonical({k: v for k, v in manifest.items() if k != "set_sha256"})).hexdigest()


def tokens_sha256(tokens: list[int]) -> str:
    return hashlib.sha256(canonical(tokens)).hexdigest()


def _is_sha256_hex(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _is_revision_hex(value) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(c in "0123456789abcdef" for c in value)


_ACTIVE_LONGCTX_PROBE_CTX: contextvars.ContextVar[tuple | None] = contextvars.ContextVar(
    "_ACTIVE_LONGCTX_PROBE_CTX", default=None
)


def is_constructed_fixture_flag(doc: dict, label: str = "document") -> bool:
    """Return True iff `non_quality_constructed_fixture` is present and literal True.

    Rejects key presence with any other value (including None/null, False, 1, 1.0, or strings).
    """
    if "non_quality_constructed_fixture" not in doc:
        return False
    val = doc["non_quality_constructed_fixture"]
    if val is not True:
        raise ValueError(f"{label} non_quality_constructed_fixture must be literal true when present")
    return True


def _validate_longctx_pinned_snapshot(manifest: dict) -> dict:
    """Require complete pinned reference_snapshot identity on longctx-v1 panels (Finding #6)."""
    pinned = manifest.get("reference_snapshot")
    if not isinstance(pinned, dict):
        raise ValueError("longctx-v1 panel requires explicit reference_snapshot mapping")
    ckpt = pinned.get("checkpoint")
    rev = pinned.get("snapshot_revision")
    cfg_sha = pinned.get("config_sha256")
    tok_sha = pinned.get("tokenizer_sha256")
    if (not isinstance(ckpt, str) or not ckpt.strip()
            or not _is_revision_hex(rev)
            or not _is_sha256_hex(cfg_sha)
            or not _is_sha256_hex(tok_sha)):
        raise ValueError(
            "longctx-v1 reference_snapshot must pin checkpoint, 40-hex snapshot_revision, "
            "64-hex config_sha256, and 64-hex tokenizer_sha256"
        )
    if manifest.get("tokenizer_sha256") not in (None, tok_sha):
        raise ValueError("longctx-v1 panel tokenizer_sha256 differs from reference_snapshot.tokenizer_sha256")
    return pinned


def validate_snapshot_binding(manifest: dict, identity: dict) -> None:
    """Verify golden snapshot_identity matches the longctx-v1 panel's pinned reference_snapshot."""
    if manifest.get("profile") != LONGCTX_PROFILE:
        raise ValueError("validate_snapshot_binding applies only to longctx-v1 panels")
    if not isinstance(identity, dict) or not identity.get("snapshot_revision"):
        raise ValueError("reference prefix/2 qualification lacks snapshot identity")
    pinned = _validate_longctx_pinned_snapshot(manifest)
    for key, expected in pinned.items():
        if identity.get(key) != expected:
            raise ValueError(f"golden snapshot_identity.{key} differs from panel pinned snapshot")


def longctx_bucket(position: int) -> str:
    if type(position) is not int:
        raise ValueError("longctx-v1 score_from must be an integer")
    if LONGCTX_MIN_SCORE_FROM <= position < LONGCTX_BAND_SPLIT:
        return "16-24K"
    if LONGCTX_BAND_SPLIT <= position <= LONGCTX_MAX_SCORE_FROM:
        return "24-32K"
    raise ValueError("longctx-v1 score_from outside 16384..=32256")


def _validate_longctx_v1_set(manifest: dict, *, allow_constructed_fixture: bool = False) -> dict:
    if manifest.get("schema") != SET_SCHEMA or manifest.get("profile") != LONGCTX_PROFILE:
        raise ValueError("unsupported longctx-v1 fidelity set schema or profile")
    if manifest.get("set_sha256") != set_hash(manifest):
        raise ValueError("fidelity set hash mismatch")
    if is_constructed_fixture_flag(manifest, "longctx-v1 manifest") and not allow_constructed_fixture:
        raise ValueError("non_quality_constructed_fixture is refused outside explicit mock-test mode")
    _validate_longctx_pinned_snapshot(manifest)
    if manifest.get("quick_windows") != []:
        raise ValueError("longctx-v1 sets must have empty quick_windows")
    windows = manifest.get("windows")
    if not isinstance(windows, list) or len(windows) != LONGCTX_WINDOWS:
        raise ValueError(f"longctx-v1 requires exactly {LONGCTX_WINDOWS} windows")
    seen_ids = set()
    seen_prompt_ids = set()
    seen_prompt_hashes = set()
    seen_window_hashes = set()
    seen_scored_context_prefixes = set()
    cell_counts = {(b, band): 0 for b in LONGCTX_DOMAINS for band in ("16-24K", "24-32K")}
    upper_edge_counts = {b: 0 for b in LONGCTX_DOMAINS}
    has_ceiling_window = False
    has_band_proof_candidate = {"16-24K": False, "24-32K": False}
    for w in windows:
        if not isinstance(w, dict):
            raise ValueError("longctx-v1 window must be a mapping")
        name = w.get("id")
        if not isinstance(name, str) or not name or any(
                c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in name):
            raise ValueError("unsafe window id")
        if name in seen_ids:
            raise ValueError("duplicate window id")
        seen_ids.add(name)
        if w.get("media", []) != []:
            raise ValueError("longctx-v1 is text-only and forbids media spans")
        block = w.get("block")
        if block == "C" or block not in LONGCTX_DOMAINS:
            raise ValueError("longctx-v1 forbids block C and requires block in {'A', 'B'}")
        if w.get("domain") != LONGCTX_DOMAINS[block]:
            raise ValueError("longctx-v1 window domain does not match block")
        tokens, roles, start = w.get("tokens"), w.get("roles"), w.get("score_from")
        if type(start) is not int or not isinstance(tokens, list) or not isinstance(roles, list):
            raise ValueError("longctx-v1 window tokens/roles/score_from malformed")
        if not LONGCTX_MIN_SCORE_FROM <= start <= LONGCTX_MAX_SCORE_FROM:
            raise ValueError("longctx-v1 score_from outside 16384..=32256")
        if len(tokens) != start + LONGCTX_SCORED_ROWS or len(tokens) > LONGCTX_MAX_TOKENS:
            raise ValueError("longctx-v1 requires len(tokens) == score_from + 512 <= 32768")
        if "prompt_len" in w and (type(w["prompt_len"]) is not int or w["prompt_len"] != start):
            raise ValueError("longctx-v1 requires integer score_from == prompt_len")
        if "generation_limit" in w and (type(w["generation_limit"]) is not int or w["generation_limit"] != LONGCTX_SCORED_ROWS):
            raise ValueError("longctx-v1 requires integer generation_limit == 512")
        if any(type(t) is not int or not 0 <= t <= 2147483647 for t in tokens):
            raise ValueError("token ids must be nonnegative i32")
        if len(roles) != len(tokens):
            raise ValueError("one ctx/gen role is required per token")
        if any(r != "ctx" for r in roles[:start]):
            raise ValueError("longctx-v1 prompt prefix roles must all be ctx")
        if any(r != "gen" for r in roles[start:]):
            raise ValueError("longctx-v1 requires 100% role == 'gen' across all 512 scored rows")
        band = longctx_bucket(start)
        if w.get("bucket") != band or w.get("length_band") != band:
            raise ValueError("longctx-v1 bucket and length_band must match score_from band")
        prompt_id = w.get("source_prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise ValueError("longctx-v1 requires non-empty source_prompt_id per window")
        if prompt_id in seen_prompt_ids:
            raise ValueError("longctx-v1 requires distinct source_prompt_id per window")
        seen_prompt_ids.add(prompt_id)
        prompt_sha = tokens_sha256(tokens[:start])
        if "source_prompt_sha256" in w and w["source_prompt_sha256"] != prompt_sha:
            raise ValueError("longctx-v1 source_prompt_sha256 mismatch")
        if prompt_sha in seen_prompt_hashes:
            raise ValueError("longctx-v1 requires distinct prompt token hashes per window")
        seen_prompt_hashes.add(prompt_sha)
        win_sha = tokens_sha256(tokens)
        if win_sha in seen_window_hashes:
            raise ValueError("longctx-v1 requires distinct window token hashes")
        seen_window_hashes.add(win_sha)
        # Review #363 #6: refuse prefix-overlapping windows that repeat scored positions & earlier context.
        prefix_hasher = hashlib.sha256()
        prefix_hasher.update(np.asarray(tokens[:start], dtype="<i4").tobytes())
        for pos in range(start, len(tokens)):
            ctx_digest = prefix_hasher.digest()
            if ctx_digest in seen_scored_context_prefixes:
                raise ValueError(
                    f"longctx-v1 windows repeat scored position context prefix (window {name} pos {pos})"
                )
            seen_scored_context_prefixes.add(ctx_digest)
            prefix_hasher.update(int(tokens[pos]).to_bytes(4, "little"))
        cell_counts[(block, band)] += 1
        if start >= LONGCTX_UPPER_EDGE_SCORE_FROM:
            upper_edge_counts[block] += 1
        if start >= LONGCTX_CEILING_MIN_SCORE_FROM:
            has_ceiling_window = True
        if start >= LONGCTX_BAND_PROOF_MIN_CANONICAL_SCORE_FROM[band]:
            has_band_proof_candidate[band] = True
    if any(count != LONGCTX_CELL_WINDOWS for count in cell_counts.values()):
        raise ValueError(f"longctx-v1 requires exactly {LONGCTX_CELL_WINDOWS} windows in each (block, length_band) cell")
    if any(count < LONGCTX_UPPER_EDGE_PER_DOMAIN for count in upper_edge_counts.values()):
        raise ValueError("longctx-v1 requires at least 2 upper-edge windows (>=30720) per domain")
    if not has_ceiling_window:
        raise ValueError("longctx-v1 requires at least 1 window with score_from >= 32000")
    if not all(has_band_proof_candidate.values()):
        raise ValueError("longctx-v1 requires band-contained prefix proof candidates in both bands")
    return manifest


def validate_set(manifest: dict, *, allow_constructed_fixture: bool = False) -> dict:
    if manifest.get("schema") != SET_SCHEMA:
        raise ValueError("unsupported fidelity set schema")
    if manifest.get("set_sha256") != set_hash(manifest):
        raise ValueError("fidelity set hash mismatch")
    profile = manifest.get("profile")
    if profile == LONGCTX_PROFILE:
        return _validate_longctx_v1_set(manifest, allow_constructed_fixture=allow_constructed_fixture)
    if profile is not None:
        raise ValueError(f"unsupported fidelity set profile: {profile}")
    if "non_quality_constructed_fixture" in manifest:
        raise ValueError("non_quality_constructed_fixture is not permitted on standard sets")
    seen = set()
    for w in manifest["windows"]:
        name = w["id"]
        if not isinstance(name, str) or not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            raise ValueError("unsafe window id")
        if name in seen:
            raise ValueError("duplicate window id")
        seen.add(name)
        tokens, roles, start = w["tokens"], w["roles"], w["score_from"]
        if not 1 <= start < len(tokens) <= MAX_TOKENS:
            raise ValueError("window length/score_from exceeds the 16K contract")
        if any(type(t) is not int or not 0 <= t <= 2147483647 for t in tokens):
            raise ValueError("token ids must be nonnegative i32")
        if len(roles) != len(tokens) or any(r not in ("ctx", "gen") for r in roles):
            raise ValueError("one ctx/gen role is required per token")
        if w["bucket"] != bucket(start):
            raise ValueError("context bucket does not match first scored position")
        from fidelity_media import validate_media
        validate_media(w.get("media", []), tokens, roles, start, processor=manifest.get("image_processor"),
                       audio_processor=manifest.get("audio_processor"))
    if not seen or len(set(manifest["quick_windows"])) != len(manifest["quick_windows"]) or not set(manifest["quick_windows"]) <= seen:
        raise ValueError("invalid quick subset")
    return manifest


def load_set(path: Path, family: str | None = None, *, allow_constructed_fixture: bool = False) -> dict:
    raw = path.read_bytes()
    payload = json.loads(raw)
    if (isinstance(payload, dict)
            and (payload.get("profile") == LONGCTX_PROFILE
                 or payload.get("schema") == LONGCTX_PREFIX_PROBE_SCHEMA)):
        payload = load_json_strict(raw, str(path.name))
    active_probe = _ACTIVE_LONGCTX_PROBE_CTX.get()
    if (active_probe is not None
            and payload.get("schema") == LONGCTX_PREFIX_PROBE_SCHEMA
            and path.resolve() == active_probe[0]
            and payload.get("set_sha256") == active_probe[2]):
        manifest = validate_longctx_prefix_probe(
            payload, active_probe[1], allow_constructed_fixture=active_probe[3]
        )
    else:
        manifest = (validate_set(payload, allow_constructed_fixture=True)
                    if allow_constructed_fixture else validate_set(payload))
    if family is not None and manifest["family"] != family:
        raise ValueError(f"set family {manifest['family']} does not match {family}")
    from fidelity_media import has_media_adapter
    if (family is not None and not has_media_adapter(family)
            and any(w.get("media") for w in manifest["windows"])):
        raise ValueError(f"{family} golden does not support media; refusing text-only scoring")
    return manifest


def bucket(position: int) -> str:
    return "0-2K" if position <= 2048 else "2-8K" if position <= 8192 else "8-16K" if position < MAX_TOKENS else "16K+"


def verify_snapshot(manifest: dict, snapshot: Path) -> dict:
    """Check cheap, stable identities without hashing hundreds of GB of weights."""
    from checkpoint_tokenizer import tokenizer_identity
    tokenizer = tokenizer_identity(snapshot)
    tokenizer_sha = tokenizer["tokenizer_sha256"]
    config_sha = hashlib.sha256((snapshot / "config.json").read_bytes()).hexdigest()
    if manifest.get("tokenizer_sha256") not in (None, tokenizer_sha):
        raise ValueError("snapshot tokenizer differs from the pinned fidelity set")
    arm = manifest.get("reference_snapshot", manifest.get("generation_arm", {}))
    if tokenizer.get("tokenizer_kind") == "checkpoint_python":
        for source in (arm, manifest.get("generation_arm", {})):
            if source.get("tokenizer_files") != tokenizer["tokenizer_files"]:
                raise ValueError("snapshot native tokenizer source/resource hashes differ")
    generation = manifest.get("generation_arm", {})
    if generation.get("chat_template_kind") == "checkpoint_encoder":
        encoder_file = generation.get("chat_encoder_file")
        if encoder_file not in ("encoding/encoding.py", "encoding_ernie.py"):
            raise ValueError("unsupported checkpoint chat encoder path")
        encoder = snapshot / encoder_file
        if (not encoder.is_file() or hashlib.sha256(encoder.read_bytes()).hexdigest()
                != generation.get("chat_template_sha256")):
            raise ValueError("snapshot checkpoint chat encoder differs")
    revision = arm.get("snapshot_revision")
    if revision is not None and snapshot.name != revision:
        raise ValueError("snapshot revision differs from the pinned reference identity")
    if arm.get("config_sha256") not in (None, config_sha):
        raise ValueError("snapshot config differs from the pinned reference identity")
    if "reference_snapshot" in manifest and (
            not revision or arm.get("config_sha256") != config_sha
            or arm.get("tokenizer_sha256") != tokenizer_sha):
        raise ValueError("explicit reference snapshot requires all identity hashes")
    identity = {"snapshot_revision": snapshot.name, **tokenizer,
                "config_sha256": config_sha}
    for field in ("checkpoint", "precision"):
        if field in arm:
            identity[field] = arm[field]
    return identity


def prefix_comparison(short: np.ndarray, extended: np.ndarray) -> dict:
    """Require finite, bit-identical f32 common-prefix rows, not just argmax."""
    if short.ndim != 2 or extended.ndim != 2 or short.shape[1] != extended.shape[1] or extended.shape[0] < short.shape[0]:
        raise ValueError("prefix qualification logits have incompatible shapes")
    left = np.asarray(short, dtype="<f4")
    right = np.asarray(extended[:len(short)], dtype="<f4")
    finite = bool(np.isfinite(left).all() and np.isfinite(right).all())
    changed = np.any(left.view("<u4") != right.view("<u4"), axis=1)
    return {"passed": finite and not bool(changed.any()), "finite": finite,
            "rows": len(left), "vocab": left.shape[1],
            "different_rows": np.flatnonzero(changed).tolist(),
            "argmax_disagreements": int(np.count_nonzero(left.argmax(1) != right.argmax(1)))}


def _qualify_longctx_prefix2(a, manifest: dict, execute) -> dict:
    """Execute both band-contained longctx-v1 prefix/2 probes through the family golden runner."""
    allow_constructed = is_constructed_fixture_flag(manifest, "longctx-v1 manifest")
    validate_set(manifest, allow_constructed_fixture=allow_constructed)
    bands_proof: dict[str, dict] = {}
    shared_identity = None
    shared_pin = None
    shared_vocab = None
    longest_window = max(manifest["windows"], key=lambda w: (len(w["tokens"]), w["id"]))
    longest_ext_array = None

    for band in ("16-24K", "24-32K"):
        source_wid = longest_window["id"] if band == "24-32K" else None
        probe_panel = build_longctx_prefix_probe(
            manifest, band, source_wid, allow_constructed_fixture=allow_constructed
        )
        root = a.out / f"prefix-gate-{band}"
        if root.exists():
            raise ValueError(f"longctx-v1 prefix probe output directory already exists: {root}")
        root.mkdir(parents=True)
        windows_path = root / "input.json"
        windows_path.write_bytes(canonical(probe_panel) + b"\n")
        probe = copy.copy(a)
        probe.windows, probe.out, probe.layers, probe._prefix_probe = windows_path, root, None, True
        ctx_token = _ACTIVE_LONGCTX_PROBE_CTX.set(
            (windows_path.resolve(), manifest, probe_panel["set_sha256"], allow_constructed)
        )
        try:
            execute(probe)
        finally:
            _ACTIVE_LONGCTX_PROBE_CTX.reset(ctx_token)
        # Ensure the sealed probe panel is preserved verbatim at root/windows.json for downstream validation.
        (root / "windows.json").write_bytes(canonical(probe_panel) + b"\n")
        meta = json.loads((root / "meta.json").read_text())
        if (meta.get("set_sha256") != probe_panel["set_sha256"]
                or meta.get("family") != manifest["family"]
                or meta.get("checkpoint") != manifest["checkpoint"]):
            raise ValueError(f"longctx-v1 {band} prefix probe provenance mismatch")
        if (meta.get("mtp") is not False or meta.get("use_cache") is not False
                or meta.get("attention") != "eager"
                or meta.get("geometry", "tiled") != "tiled"
                or "official_full" in meta):
            raise ValueError(f"longctx-v1 {band} prefix probe execution policy differs")
        snap = meta.get("snapshot_identity")
        validate_snapshot_binding(manifest, snap)
        pin = meta.get("source_pin")
        if not isinstance(pin, dict) or not pin:
            raise ValueError(f"longctx-v1 {band} prefix probe missing source_pin")
        if shared_identity is None:
            shared_identity, shared_pin = snap, pin
        else:
            if snap != shared_identity or pin != shared_pin:
                raise ValueError("longctx-v1 prefix/2 probes disagree on snapshot_identity or source_pin")
        entries = {w["id"]: w for w in meta["windows"]}
        if len(entries) != 2 or set(entries) != {"prefix_short", "prefix_extended"}:
            raise ValueError(f"longctx-v1 {band} prefix probe window coverage mismatch")
        arrays, hashes = [], []
        for window in probe_panel["windows"]:
            entry = entries[window["id"]]
            if entry.get("media", []) != []:
                raise ValueError("longctx-v1 prefix probe forbids media")
            positions = list(range(window["score_from"], len(window["tokens"])))
            if entry["positions"] != positions:
                raise ValueError(f"longctx-v1 {band} prefix probe positions mismatch")
            vocab = entry.get("vocab")
            if type(vocab) is not int or vocab < LONGCTX_MIN_VOCAB:
                raise ValueError(f"longctx-v1 {band} prefix probe requires vocab > 1024")
            if shared_vocab is None:
                shared_vocab = vocab
            elif vocab != shared_vocab:
                raise ValueError("longctx-v1 prefix/2 probes disagree on vocabulary size")
            rel_entry = Path(entry["path"])
            if rel_entry.is_absolute() or not rel_entry.parts or any(p in (".", "..") for p in rel_entry.parts):
                raise ValueError("longctx-v1 prefix probe path escapes output")
            folder_raw = root / rel_entry
            _no_symlink_under(root, folder_raw)
            tokens_path = _no_symlink_under(root, folder_raw / "tokens.bin")
            if not np.array_equal(np.fromfile(tokens_path, dtype="<i4"), window["tokens"]):
                raise ValueError(f"longctx-v1 {band} prefix probe tokens mismatch")
            path = _no_symlink_under(root, folder_raw / "logits.bin")
            if path.stat().st_size != len(positions) * vocab * 4:
                raise ValueError(f"longctx-v1 {band} prefix probe logits extent mismatch")
            arr = np.memmap(path, dtype="<f4", mode="r", shape=(len(positions), vocab))
            arrays.append(arr)
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        result = prefix_comparison(*arrays)
        if not result["passed"]:
            raise ValueError(f"longctx-v1 {band} prefix/2 invariance failed; see {root}")
        bands_proof[band] = {
            "length_band": band,
            "source_window": probe_panel["source_window"],
            "source_window_tokens_sha256": probe_panel["source_window_tokens_sha256"],
            "canonical_score_from": probe_panel["canonical_score_from"],
            "proof_score_from": probe_panel["proof_score_from"],
            "lengths": probe_panel["lengths"],
            "slice_tokens_sha256": probe_panel["slice_tokens_sha256"],
            "proof_range_note": probe_panel["proof_range_note"],
            "fixed_rows": 128,
            "logits_sha256": hashes,
            **result,
        }
        if band == "24-32K":
            longest_ext_array = np.array(arrays[1][LONGCTX_PROOF_SHIFT:], dtype="<f4", copy=True)

    assert longest_ext_array is not None and shared_vocab is not None
    if (longest_ext_array.shape != (LONGCTX_SCORED_ROWS, shared_vocab)
            or not bool(np.isfinite(longest_ext_array).all())):
        raise ValueError("longctx-v1 longest_boundary tail logits invalid or non-finite")
    # Review #363 #2: never fabricate passed=True / bit_exact=True before the canonical longest
    # window has been computed and compared bit-for-bit against the 24-32K extended probe tail.
    # finish_golden() performs the real canonical-vs-probe comparison once canonical logits exist.
    longest_boundary = {
        "source_window": longest_window["id"],
        "source_window_tokens_sha256": tokens_sha256(longest_window["tokens"]),
        "canonical_score_from": longest_window["score_from"],
        "length": len(longest_window["tokens"]),
        "rows": LONGCTX_SCORED_ROWS,
        "vocab": shared_vocab,
        "comparison_status": "pending_canonical_comparison",
        "passed": False,
        "finite": True,
        "bit_exact": False,
        "different_rows": [],
        "argmax_disagreements": 0,
        "probe_tail_logits_sha256": hashlib.sha256(longest_ext_array.tobytes()).hexdigest(),
    }
    proof = {
        "schema": LONGCTX_PREFIX_SCHEMA,
        "profile": LONGCTX_PROFILE,
        "family": manifest["family"],
        "set_sha256": manifest["set_sha256"],
        "snapshot_identity": shared_identity,
        "source_pin": shared_pin,
        "fixed_rows": 128,
        "vocab": shared_vocab,
        "passed": False,
        "finite": True,
        "bands": bands_proof,
        "longest_boundary": longest_boundary,
    }
    if allow_constructed:
        proof["non_quality_constructed_fixture"] = True
    return proof


def _no_symlink_under(base: Path, target: Path) -> Path:
    rel = target.relative_to(base)
    cur = base
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlinked golden path refused: {cur.relative_to(base)}")
    resolved = target.resolve()
    if not resolved.is_relative_to(base.resolve()):
        raise ValueError(f"golden path escapes root: {target}")
    return resolved


def verify_longctx_longest_boundary_raw(
    golden_dir: Path,
    manifest: dict,
    meta: dict,
    *,
    require_proof_match: bool = True,
    allow_constructed_fixture: bool = False,
) -> dict:
    """Compare on-disk canonical longest-window F32 logits against the 24-32K extended probe tail."""
    golden_dir = golden_dir.resolve()
    proof = meta.get("prefix_qualification")
    if not isinstance(proof, dict):
        raise ValueError("longctx-v1 missing prefix_qualification for longest_boundary check")
    lb = proof.get("longest_boundary")
    band2 = proof.get("bands", {}).get("24-32K")
    if not isinstance(lb, dict) or not isinstance(band2, dict):
        raise ValueError("longctx-v1 prefix/2 missing longest_boundary or 24-32K band proof")
    vocab = proof.get("vocab")
    if type(vocab) is not int or vocab < LONGCTX_MIN_VOCAB:
        raise ValueError("longctx-v1 longest_boundary requires vocab > 1024")
    source_wid = lb.get("source_window")
    if band2.get("source_window") != source_wid:
        raise ValueError("prefix/2 24-32K band probe must target the same longest canonical window as longest_boundary")
    entries = {w["id"]: w for w in meta.get("windows", []) if isinstance(w, dict) and "id" in w}
    lb_entry = entries.get(source_wid)
    if lb_entry is None or not isinstance(lb_entry.get("path"), str):
        raise ValueError("longctx-v1 golden meta missing longest_boundary canonical window entry")
    canon_path = golden_dir / lb_entry["path"] / "logits.bin"
    _no_symlink_under(golden_dir, canon_path)
    expected_canon_bytes = LONGCTX_SCORED_ROWS * vocab * 4
    if not canon_path.is_file() or canon_path.stat().st_size != expected_canon_bytes:
        raise ValueError("longctx-v1 canonical longest_boundary logits.bin missing or wrong size")
    canon_bytes = canon_path.read_bytes()
    canon_sha = hashlib.sha256(canon_bytes).hexdigest()
    canon_arr = np.frombuffer(canon_bytes, dtype="<f4").reshape(LONGCTX_SCORED_ROWS, vocab)

    # Locate the raw 24-32K probe under golden_dir/prefix-gate-*/
    probe_metas = sorted(golden_dir.glob("prefix-gate-*/meta.json"))
    ext_bytes = None
    ext_sha = None
    for pm_path in probe_metas:
        probe_root = pm_path.parent
        _no_symlink_under(golden_dir, probe_root)
        _no_symlink_under(golden_dir, pm_path)
        pw_path = probe_root / "windows.json"
        _no_symlink_under(golden_dir, pw_path)
        probe_set = load_json_strict(pw_path.read_bytes(), str(pw_path.name))
        if probe_set.get("length_band") != "24-32K":
            continue
        validate_longctx_prefix_probe(
            probe_set, manifest, allow_constructed_fixture=allow_constructed_fixture
        )
        probe_meta = load_json_strict(pm_path.read_bytes(), str(pm_path.name))
        if (probe_set.get("source_window") != source_wid
                or probe_meta.get("set_sha256") != probe_set.get("set_sha256")
                or probe_meta.get("source_pin") != meta.get("source_pin")
                or probe_meta.get("snapshot_identity") != meta.get("snapshot_identity")
                or probe_meta.get("mtp") is not False
                or probe_meta.get("use_cache") is not False
                or probe_meta.get("attention") != "eager"
                or probe_meta.get("geometry", "tiled") != "tiled"
                or "official_full" in probe_meta
                or len(probe_meta.get("windows", [])) != 2):
            raise ValueError("longctx-v1 24-32K probe provenance or execution policy mismatch")
        probe_entries = {w.get("id"): w for w in probe_meta["windows"] if isinstance(w, dict)}
        if set(probe_entries) != {"prefix_short", "prefix_extended"}:
            raise ValueError("longctx-v1 24-32K probe window coverage mismatch")
        ext_entry = probe_entries["prefix_extended"]
        if not isinstance(ext_entry.get("path"), str):
            raise ValueError("longctx-v1 24-32K extended probe missing path")
        ext_rel = Path(ext_entry["path"])
        if ext_rel.is_absolute() or not ext_rel.parts or any(p in (".", "..") for p in ext_rel.parts):
            raise ValueError("longctx-v1 24-32K extended probe path unsafe")
        ext_path = probe_root / ext_rel / "logits.bin"
        _no_symlink_under(golden_dir, ext_path)
        ext_rows = band2["lengths"][1] - band2["proof_score_from"]
        if not ext_path.is_file() or ext_path.stat().st_size != ext_rows * vocab * 4:
            raise ValueError("longctx-v1 24-32K extended probe logits.bin missing or wrong size")
        ext_bytes = ext_path.read_bytes()
        ext_sha = hashlib.sha256(ext_bytes).hexdigest()
        if ext_sha != band2["logits_sha256"][1]:
            raise ValueError("longctx-v1 24-32K extended probe logits.bin sha256 mismatch")
        break
    if ext_bytes is None or ext_sha is None:
        raise ValueError("longctx-v1 24-32K extended probe missing for longest_boundary comparison")
    ext_rows = band2["lengths"][1] - band2["proof_score_from"]
    ext_arr = np.frombuffer(ext_bytes, dtype="<f4").reshape(ext_rows, vocab)
    tail_arr = ext_arr[LONGCTX_PROOF_SHIFT:]
    observed = prefix_comparison(canon_arr, tail_arr)
    bit_exact = bool(observed["passed"] and observed["different_rows"] == [])
    if require_proof_match:
        if (lb.get("logits_sha256") != canon_sha
                or not observed["passed"]
                or not observed["finite"]
                or not bit_exact
                or observed["rows"] != LONGCTX_SCORED_ROWS
                or observed["different_rows"] != []
                or observed["argmax_disagreements"] != 0):
            raise ValueError("prefix/2 longest_boundary canonical F32 rows disagree with independent 24-32K extended probe")
    return {
        "source_window": source_wid,
        "canonical_logits_sha256": canon_sha,
        "probe_extended_logits_sha256": ext_sha,
        "probe_tail_logits_sha256": hashlib.sha256(tail_arr.tobytes()).hexdigest(),
        "bit_exact": bit_exact,
        **observed,
    }


def finalize_longctx_longest_boundary(
    golden_dir: Path,
    manifest: dict,
    rows: list[dict],
    proof: dict,
    meta_fields: dict,
) -> dict:
    """Resolve pending longest_boundary claims using the real canonical-vs-probe F32 comparison."""
    probe_meta_view = {
        "family": manifest["family"],
        "checkpoint": manifest["checkpoint"],
        "set_sha256": manifest["set_sha256"],
        "windows": rows,
        "prefix_qualification": proof,
        **meta_fields,
    }
    allow_constructed = is_constructed_fixture_flag(manifest, "manifest")
    observed = verify_longctx_longest_boundary_raw(
        golden_dir,
        manifest,
        probe_meta_view,
        require_proof_match=False,
        allow_constructed_fixture=allow_constructed,
    )
    updated = copy.deepcopy(proof)
    lb = updated["longest_boundary"]
    lb.update({
        "passed": observed["passed"],
        "finite": observed["finite"],
        "bit_exact": observed["bit_exact"],
        "different_rows": observed["different_rows"],
        "argmax_disagreements": observed["argmax_disagreements"],
        "logits_sha256": observed["canonical_logits_sha256"],
        "probe_extended_logits_sha256": observed["probe_extended_logits_sha256"],
        "comparison_status": "verified_against_24_32k_extended_probe" if observed["bit_exact"] else "failed_canonical_comparison",
    })
    bands_ok = all(
        updated["bands"][b].get("passed") is True and updated["bands"][b].get("finite") is True
        for b in ("16-24K", "24-32K")
    )
    updated["passed"] = bool(bands_ok and observed["passed"] and observed["bit_exact"])
    updated["finite"] = bool(bands_ok and observed["finite"])
    (golden_dir / "prefix-qualification.json").write_bytes(canonical(updated) + b"\n")
    if not updated["passed"]:
        raise ValueError("longctx-v1 longest_boundary canonical F32 rows disagree with independent 24-32K extended probe")
    return updated


def qualify_prefix(a, manifest: dict, execute) -> dict:
    """Fail closed before the full panel; execute the family's actual golden loop."""
    if manifest.get("profile") == LONGCTX_PROFILE:
        return _qualify_longctx_prefix2(a, manifest, execute)
    def gate_start(w):
        return max([64] + [s["start"] + s["len"] for s in w.get("media", [])])
    media_panel = any(w.get("media") for w in manifest["windows"])
    source = next((w for w in manifest["windows"]
                   if (not media_panel or w.get("media"))
                   and len(w["tokens"]) >= gate_start(w) + 576), None)
    if source is None:
        raise ValueError("prefix qualification requires 576 text tokens after media (640 for text)")
    score_from = gate_start(source)
    lengths = [score_from + 512, score_from + 576]
    root = Path(tempfile.mkdtemp(prefix="prefix-gate-", dir=a.out))
    panel = copy.deepcopy(manifest)
    panel["windows"] = []
    for size, name in zip(lengths, ("prefix_short", "prefix_extended")):
        window = copy.deepcopy(source)
        window.update(id=name, tokens=source["tokens"][:size], roles=["ctx"] * size,
                      score_from=score_from, bucket=bucket(score_from))
        panel["windows"].append(window)
    panel["quick_windows"] = ["prefix_short", "prefix_extended"]
    panel["set_sha256"] = set_hash(panel)
    validate_set(panel)
    windows = root / "input.json"
    windows.write_bytes(canonical(panel) + b"\n")
    probe = copy.copy(a)
    probe.windows, probe.out, probe.layers, probe._prefix_probe = windows, root, None, True
    if media_panel and not getattr(probe, "media_root", None):
        probe.media_root = a.windows.parent
    execute(probe)
    meta = json.loads((root / "meta.json").read_text())
    if meta.get("set_sha256") != panel["set_sha256"] or meta.get("family") != manifest["family"]:
        raise ValueError("prefix golden provenance mismatch")
    entries = {w["id"]: w for w in meta["windows"]}
    arrays, hashes = [], []
    for window in panel["windows"]:
        entry = entries[window["id"]]
        if entry.get("media", []) != window.get("media", []):
            raise ValueError("prefix golden media identity mismatch")
        positions = list(range(window["score_from"], len(window["tokens"])))
        if entry["positions"] != positions:
            raise ValueError("prefix golden positions mismatch")
        folder = (root / entry["path"]).resolve()
        if not folder.is_relative_to(root.resolve()):
            raise ValueError("prefix golden path escapes output")
        if not np.array_equal(np.fromfile(folder / "tokens.bin", dtype="<i4"), window["tokens"]):
            raise ValueError("prefix golden tokens mismatch")
        path = folder / "logits.bin"
        if path.stat().st_size != len(positions) * entry["vocab"] * 4:
            raise ValueError("prefix golden logits extent mismatch")
        arrays.append(np.memmap(path, dtype="<f4", mode="r", shape=(len(positions), entry["vocab"])))
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    result = prefix_comparison(*arrays)
    proof = {"schema": "cuteafd.fidelity.prefix/1", "family": manifest["family"],
             "set_sha256": manifest["set_sha256"], "source_window": source["id"],
             "lengths": lengths, "score_from": score_from, "fixed_rows": 128,
             **({"media": source["media"]} if source.get("media") else {}),
             "snapshot_identity": meta["snapshot_identity"], "logits_sha256": hashes,
             "seconds": meta["seconds"], **result}
    (root / "qualification.json").write_bytes(canonical(proof) + b"\n")
    print(f"prefix qualification: {len(result['different_rows'])}/{result['rows']} different rows; {root}", flush=True)
    if not result["passed"]:
        raise ValueError(f"reference prefix invariance failed; see {root / 'qualification.json'}")
    return proof


def build_longctx_prefix_probe(
    full_panel: dict,
    band: str,
    source_window_id: str | None = None,
    *,
    allow_constructed_fixture: bool = False,
) -> dict:
    """Build a typed proof-only two-window prefix probe bound to a sealed longctx-v1 panel."""
    validate_set(full_panel, allow_constructed_fixture=allow_constructed_fixture)
    if full_panel.get("profile") != LONGCTX_PROFILE:
        raise ValueError("build_longctx_prefix_probe requires a longctx-v1 panel")
    if band not in LONGCTX_BAND_PROOF_MIN_CANONICAL_SCORE_FROM:
        raise ValueError(f"unsupported longctx-v1 band: {band}")
    min_canonical = LONGCTX_BAND_PROOF_MIN_CANONICAL_SCORE_FROM[band]
    if source_window_id is not None:
        source = next((w for w in full_panel["windows"] if w["id"] == source_window_id), None)
        if source is None:
            raise ValueError(f"unknown longctx-v1 source window: {source_window_id}")
        if source["length_band"] != band:
            raise ValueError(f"window {source_window_id} is in band {source['length_band']}, expected {band}")
        if source["score_from"] < min_canonical:
            raise ValueError(
                f"longctx-v1 {band} prefix proof requires canonical_score_from >= {min_canonical}, "
                f"got {source['score_from']}"
            )
    else:
        candidates = [
            w for w in full_panel["windows"]
            if w["length_band"] == band and w["score_from"] >= min_canonical
        ]
        if not candidates:
            raise ValueError(f"no band-contained prefix proof candidate in {band} (>= {min_canonical})")
        # Prefer longest eligible window in band (for 24-32K this naturally hits the longest boundary).
        source = max(candidates, key=lambda w: (len(w["tokens"]), w["id"]))
    l_ext = len(source["tokens"])
    l_short = l_ext - LONGCTX_PROOF_SHIFT
    proof_score_from = l_short - LONGCTX_SCORED_ROWS
    canonical_score_from = source["score_from"]
    if proof_score_from != canonical_score_from - LONGCTX_PROOF_SHIFT:
        raise ValueError("inconsistent longctx-v1 prefix proof geometry")
    short_tokens = list(source["tokens"][:l_short])
    ext_tokens = list(source["tokens"][:l_ext])
    probe_windows = []
    for size, name, slice_tokens in (
        (l_short, "prefix_short", short_tokens),
        (l_ext, "prefix_extended", ext_tokens),
    ):
        probe_windows.append({
            "id": name,
            "block": source["block"],
            "domain": source["domain"],
            "bucket": longctx_bucket(proof_score_from),
            "length_band": band,
            "tokens": slice_tokens,
            "roles": ["ctx"] * size,
            "score_from": proof_score_from,
            "source_window": source["id"],
        })
    probe = {
        "schema": LONGCTX_PREFIX_PROBE_SCHEMA,
        "profile": LONGCTX_PROFILE,
        "proof_only": True,
        "family": full_panel["family"],
        "checkpoint": full_panel["checkpoint"],
        "reference_snapshot": copy.deepcopy(full_panel["reference_snapshot"]),
        **({"tokenizer_sha256": full_panel["tokenizer_sha256"]} if "tokenizer_sha256" in full_panel else {}),
        **({"generation_arm": copy.deepcopy(full_panel["generation_arm"])} if "generation_arm" in full_panel else {}),
        "parent_set_sha256": full_panel["set_sha256"],
        "length_band": band,
        "source_window": source["id"],
        "source_window_tokens_sha256": tokens_sha256(source["tokens"]),
        "canonical_score_from": canonical_score_from,
        "proof_score_from": proof_score_from,
        "lengths": [l_short, l_ext],
        "slice_tokens_sha256": [tokens_sha256(short_tokens), tokens_sha256(ext_tokens)],
        "proof_range_note": LONGCTX_PROOF_RANGE_NOTE,
        "quick_windows": [],
        "windows": probe_windows,
    }
    if full_panel.get("non_quality_constructed_fixture") is True:
        probe["non_quality_constructed_fixture"] = True
    probe["set_sha256"] = set_hash(probe)
    return validate_longctx_prefix_probe(probe, full_panel, allow_constructed_fixture=allow_constructed_fixture)


def validate_longctx_prefix_probe(
    probe_panel: dict,
    full_panel: dict,
    *,
    allow_constructed_fixture: bool = False,
) -> dict:
    """Typed proof-only internal validation entry bound to the full sealed longctx-v1 panel."""
    validate_set(full_panel, allow_constructed_fixture=allow_constructed_fixture)
    if full_panel.get("profile") != LONGCTX_PROFILE:
        raise ValueError("validate_longctx_prefix_probe requires a longctx-v1 full panel")
    if not isinstance(probe_panel, dict) or probe_panel.get("schema") != LONGCTX_PREFIX_PROBE_SCHEMA:
        raise ValueError("expected typed cuteafd.fidelity.prefix-probe/2 proof-only panel")
    if probe_panel.get("profile") != LONGCTX_PROFILE or probe_panel.get("proof_only") is not True:
        raise ValueError("longctx-v1 prefix probe must declare profile=longctx-v1 and proof_only=true")
    if probe_panel.get("set_sha256") != set_hash(probe_panel):
        raise ValueError("longctx-v1 prefix probe set_sha256 mismatch")
    parent_constructed = is_constructed_fixture_flag(full_panel, "full panel")
    probe_constructed = is_constructed_fixture_flag(probe_panel, "prefix probe")
    if parent_constructed != probe_constructed:
        raise ValueError("longctx-v1 prefix probe constructed-fixture stamp differs from full panel")
    if probe_constructed and not allow_constructed_fixture:
        raise ValueError("non_quality_constructed_fixture prefix probe refused outside mock-test mode")
    if (probe_panel.get("parent_set_sha256") != full_panel["set_sha256"]
            or probe_panel.get("family") != full_panel["family"]
            or probe_panel.get("checkpoint") != full_panel["checkpoint"]
            or probe_panel.get("reference_snapshot") != full_panel["reference_snapshot"]):
        raise ValueError("longctx-v1 prefix probe parent identity mismatch")
    band = probe_panel.get("length_band")
    if band not in LONGCTX_BAND_PROOF_MIN_CANONICAL_SCORE_FROM:
        raise ValueError("longctx-v1 prefix probe band invalid")
    source = next((w for w in full_panel["windows"] if w["id"] == probe_panel.get("source_window")), None)
    if source is None or source["length_band"] != band:
        raise ValueError("longctx-v1 prefix probe source_window missing or wrong band")
    canonical_score_from = source["score_from"]
    if canonical_score_from < LONGCTX_BAND_PROOF_MIN_CANONICAL_SCORE_FROM[band]:
        raise ValueError("longctx-v1 prefix probe canonical_score_from falls outside band-contained proof floor")
    l_ext = len(source["tokens"])
    l_short = l_ext - LONGCTX_PROOF_SHIFT
    proof_score_from = l_short - LONGCTX_SCORED_ROWS
    if longctx_bucket(proof_score_from) != band:
        raise ValueError("longctx-v1 prefix proof_score_from escapes its band")
    expected_slices = [source["tokens"][:l_short], source["tokens"][:l_ext]]
    expected_hashes = [tokens_sha256(s) for s in expected_slices]
    probe_lengths = probe_panel.get("lengths")
    if (probe_panel.get("source_window_tokens_sha256") != tokens_sha256(source["tokens"])
            or type(probe_panel.get("canonical_score_from")) is not int
            or probe_panel.get("canonical_score_from") != canonical_score_from
            or type(probe_panel.get("proof_score_from")) is not int
            or probe_panel.get("proof_score_from") != proof_score_from
            or not isinstance(probe_lengths, list)
            or not all(type(x) is int for x in probe_lengths)
            or probe_lengths != [l_short, l_ext]
            or probe_panel.get("slice_tokens_sha256") != expected_hashes
            or probe_panel.get("quick_windows") != []):
        raise ValueError("longctx-v1 prefix probe geometry or slice hashes mismatch")
    windows = probe_panel.get("windows")
    if not isinstance(windows, list) or len(windows) != 2:
        raise ValueError("longctx-v1 prefix probe must contain exactly 2 windows")
    for w, expected_id, expected_tokens, expected_hash in zip(
        windows, ("prefix_short", "prefix_extended"), expected_slices, expected_hashes
    ):
        if not isinstance(w, dict):
            raise ValueError("longctx-v1 prefix probe window must be a mapping")
        if w.get("media", []) != []:
            raise ValueError("longctx-v1 prefix probe is text-only and forbids media spans")
        toks = w.get("tokens")
        if (not isinstance(toks, list)
                or any(type(t) is not int or not 0 <= t <= 2147483647 for t in toks)
                or tokens_sha256(toks) != expected_hash
                or toks != expected_tokens
                or type(w.get("score_from")) is not int
                or w.get("score_from") != proof_score_from
                or w.get("id") != expected_id
                or w.get("roles") != ["ctx"] * len(expected_tokens)
                or w.get("bucket") != band or w.get("length_band") != band
                or w.get("block") != source["block"] or w.get("domain") != source["domain"]
                or w.get("source_window") != source["id"]):
            raise ValueError("longctx-v1 prefix probe window content differs from canonical literal prefix slice")
    return probe_panel


def validate_longctx_prefix_qualification(
    proof: dict | None,
    manifest: dict,
    identity: dict,
    source_pin: dict | None = None,
    *,
    allow_constructed_fixture: bool = False,
) -> None:
    if manifest.get("profile") != LONGCTX_PROFILE:
        raise ValueError("prefix/2 qualification applies only to longctx-v1 manifests")
    validate_snapshot_binding(manifest, identity)
    if not isinstance(proof, dict) or proof.get("schema") != LONGCTX_PREFIX_SCHEMA:
        raise ValueError("longctx-v1 reference requires cuteafd.fidelity.prefix/2 qualification")
    if proof.get("profile") != LONGCTX_PROFILE:
        raise ValueError("prefix/2 proof profile must be longctx-v1")
    manifest_constructed = is_constructed_fixture_flag(manifest, "manifest")
    proof_constructed = is_constructed_fixture_flag(proof, "prefix/2 proof")
    if manifest_constructed != proof_constructed:
        raise ValueError("prefix/2 constructed-fixture stamp mismatches manifest")
    if proof_constructed and not allow_constructed_fixture:
        raise ValueError("non_quality_constructed_fixture prefix/2 proof refused outside mock-test mode")
    vocab = proof.get("vocab")
    if type(vocab) is not int or vocab < LONGCTX_MIN_VOCAB:
        raise ValueError("prefix/2 qualification requires vocab > 1024")
    # Once vocab is known, verify EVERY token across EVERY window (prompt + scored) is in [0, vocab).
    for w in manifest["windows"]:
        if any(type(t) is not int or not 0 <= t < vocab for t in w["tokens"]):
            raise ValueError(f"longctx-v1 window {w.get('id')} contains token outside vocabulary ({vocab})")
    if (proof.get("passed") is not True or proof.get("finite") is not True
            or type(proof.get("fixed_rows")) is not int or proof.get("fixed_rows") != 128
            or proof.get("family") != manifest["family"]
            or proof.get("set_sha256") != manifest["set_sha256"]
            or proof.get("snapshot_identity") != identity):
        raise ValueError("prefix/2 qualification failed or mismatched provenance")
    proof_pin = proof.get("source_pin")
    if not isinstance(proof_pin, dict) or not proof_pin:
        raise ValueError("prefix/2 qualification requires non-empty source_pin")
    if not isinstance(source_pin, dict) or not source_pin or proof_pin != source_pin:
        raise ValueError("prefix/2 qualification source_pin mismatches golden metadata")
    windows_by_id = {w["id"]: w for w in manifest["windows"]}
    bands = proof.get("bands")
    if not isinstance(bands, dict) or set(bands.keys()) != {"16-24K", "24-32K"}:
        raise ValueError("prefix/2 qualification must cover exact bands 16-24K and 24-32K")
    for band, min_canonical in LONGCTX_BAND_PROOF_MIN_CANONICAL_SCORE_FROM.items():
        entry = bands[band]
        if not isinstance(entry, dict):
            raise ValueError(f"prefix/2 {band} entry malformed")
        src = windows_by_id.get(entry.get("source_window"))
        if src is None or src.get("length_band") != band:
            raise ValueError(f"prefix/2 {band} source_window missing or wrong band")
        canonical_score_from = src["score_from"]
        if canonical_score_from < min_canonical:
            raise ValueError(
                f"prefix/2 {band} canonical_score_from {canonical_score_from} is below band-contained floor {min_canonical}"
            )
        l_ext = len(src["tokens"])
        l_short = l_ext - LONGCTX_PROOF_SHIFT
        proof_score_from = l_short - LONGCTX_SCORED_ROWS
        if l_ext > LONGCTX_MAX_TOKENS or longctx_bucket(proof_score_from) != band:
            raise ValueError(f"prefix/2 {band} proof length or start out of bounds")
        expected_slice_hashes = [tokens_sha256(src["tokens"][:l_short]), tokens_sha256(src["tokens"][:l_ext])]
        logits_hashes = entry.get("logits_sha256")
        entry_lengths = entry.get("lengths")
        if (entry.get("length_band") != band
                or entry.get("source_window_tokens_sha256") != tokens_sha256(src["tokens"])
                or type(entry.get("canonical_score_from")) is not int
                or entry.get("canonical_score_from") != canonical_score_from
                or type(entry.get("proof_score_from")) is not int
                or entry.get("proof_score_from") != proof_score_from
                or not isinstance(entry_lengths, list)
                or not all(type(x) is int for x in entry_lengths)
                or entry_lengths != [l_short, l_ext]
                or entry.get("slice_tokens_sha256") != expected_slice_hashes
                or type(entry.get("rows")) is not int or entry.get("rows") != LONGCTX_SCORED_ROWS
                or type(entry.get("vocab")) is not int or entry.get("vocab") != vocab
                or type(entry.get("fixed_rows")) is not int or entry.get("fixed_rows") != 128
                or entry.get("passed") is not True
                or entry.get("finite") is not True
                or entry.get("different_rows") != []
                or type(entry.get("argmax_disagreements")) is not int
                or entry.get("argmax_disagreements") != 0
                or not isinstance(logits_hashes, list) or len(logits_hashes) != 2
                or not all(_is_sha256_hex(h) for h in logits_hashes)):
            raise ValueError(f"prefix/2 {band} proof failed or mismatched literal prefix evidence")
    lb = proof.get("longest_boundary")
    if not isinstance(lb, dict):
        raise ValueError("prefix/2 qualification requires longest_boundary evidence")
    max_len = max(len(w["tokens"]) for w in manifest["windows"])
    lb_src = windows_by_id.get(lb.get("source_window"))
    if lb_src is None or len(lb_src["tokens"]) != max_len or max_len > LONGCTX_MAX_TOKENS:
        raise ValueError("prefix/2 longest_boundary must reference a longest canonical window (<= 32768)")
    if bands["24-32K"]["source_window"] != lb_src["id"]:
        raise ValueError("prefix/2 24-32K band probe must target the same longest canonical window as longest_boundary")
    if (lb.get("source_window_tokens_sha256") != tokens_sha256(lb_src["tokens"])
            or type(lb.get("canonical_score_from")) is not int
            or lb.get("canonical_score_from") != lb_src["score_from"]
            or type(lb.get("length")) is not int or lb.get("length") != max_len
            or type(lb.get("rows")) is not int or lb.get("rows") != LONGCTX_SCORED_ROWS
            or type(lb.get("vocab")) is not int or lb.get("vocab") != vocab
            or lb.get("passed") is not True
            or lb.get("finite") is not True
            or lb.get("bit_exact") is not True
            or lb.get("different_rows") != []
            or type(lb.get("argmax_disagreements")) is not int
            or lb.get("argmax_disagreements") != 0
            or not _is_sha256_hex(lb.get("logits_sha256"))):
        raise ValueError("prefix/2 longest_boundary proof failed or mismatched provenance")


def validate_qualification(
    proof: dict | None,
    manifest: dict,
    identity: dict,
    *,
    source_pin: dict | None = None,
    allow_constructed_fixture: bool = False,
) -> None:
    if manifest.get("profile") == LONGCTX_PROFILE:
        validate_longctx_prefix_qualification(
            proof, manifest, identity, source_pin, allow_constructed_fixture=allow_constructed_fixture
        )
        return
    if not isinstance(identity, dict) or not identity.get("snapshot_revision"):
        raise ValueError("reference prefix qualification lacks snapshot identity")
    if not isinstance(proof, dict) or proof.get("schema") != "cuteafd.fidelity.prefix/1":
        raise ValueError("reference lacks prefix-invariance qualification")
    required = {"passed": True, "finite": True, "rows": 512, "different_rows": [],
                "argmax_disagreements": 0, "lengths": [576, 640], "score_from": 64,
                "fixed_rows": 128, "family": manifest["family"],
                "set_sha256": manifest["set_sha256"], "snapshot_identity": identity}
    if any(w.get("media") for w in manifest["windows"]):
        source = next((w for w in manifest["windows"] if w["id"] == proof.get("source_window")), None)
        if source is None or not source.get("media") or proof.get("media") != source["media"]:
            raise ValueError("media prefix qualification lacks pinned image evidence")
        start = max([64] + [s["start"] + s["len"] for s in source["media"]])
        required.update(score_from=start, lengths=[start + 512, start + 576])
    if any(proof.get(k) != v for k, v in required.items()):
        raise ValueError("reference prefix-invariance qualification failed or mismatched provenance")


def validate_reference(meta: dict, manifest: dict, *, allow_constructed_fixture: bool = False) -> int:
    """Admit either qualified tiled replay or explicit full-sequence official arithmetic."""
    identity = meta.get("snapshot_identity")
    if manifest.get("profile") == LONGCTX_PROFILE:
        # Finding #7: longctx-v1 forbids official-full bypass; prefix/2 qualification is mandatory.
        if meta.get("geometry", "tiled") != "tiled" or "official_full" in meta:
            raise ValueError("longctx-v1 forbids official-full geometry; prefix/2 qualification is required")
        # Finding #3: reject fixture stamp on golden meta unless it matches manifest and mock mode is enabled.
        manifest_constructed = is_constructed_fixture_flag(manifest, "manifest")
        meta_constructed = is_constructed_fixture_flag(meta, "golden meta")
        if meta_constructed != manifest_constructed:
            raise ValueError("golden meta constructed-fixture stamp mismatches manifest")
        if meta_constructed and not allow_constructed_fixture:
            raise ValueError("non_quality_constructed_fixture golden meta refused outside mock-test mode")
        # Finding #1 & #8/#11: bind family/checkpoint/nonempty source_pin unconditionally.
        if meta.get("family") != manifest["family"] or meta.get("checkpoint") != manifest["checkpoint"]:
            raise ValueError("golden meta family/checkpoint differs from longctx-v1 manifest")
        source_pin = meta.get("source_pin")
        if not isinstance(source_pin, dict) or not source_pin:
            raise ValueError("longctx-v1 reference admission requires non-empty golden source_pin")
        validate_qualification(
            meta.get("prefix_qualification"),
            manifest,
            identity,
            source_pin=source_pin,
            allow_constructed_fixture=allow_constructed_fixture,
        )
        return meta["prefix_qualification"]["vocab"]
    if "non_quality_constructed_fixture" in meta:
        raise ValueError("non_quality_constructed_fixture is not permitted on standard golden meta")
    if meta.get("geometry", "tiled") != "official-full":
        if "official_full" in meta:
            raise ValueError("official-full evidence requires explicit geometry")
        validate_qualification(
            meta.get("prefix_qualification"),
            manifest,
            identity,
            source_pin=meta.get("source_pin"),
            allow_constructed_fixture=allow_constructed_fixture,
        )
        return meta["prefix_qualification"]["vocab"]
    if any(k in meta for k in ("prefix_qualification", "fixed_rows", "official_forward")):
        raise ValueError("official-full must not claim tiled qualification")
    proof = meta.get("official_full")
    if not isinstance(identity, dict) or not identity.get("snapshot_revision") or not isinstance(proof, dict):
        raise ValueError("official-full lacks snapshot or geometry evidence")
    expected = {"schema": "cuteafd.reference.official-full/1", "family": manifest["family"],
                "set_sha256": manifest["set_sha256"], "snapshot_identity": identity,
                "tiling": False, "head": "full-length",
                "windows": {w["id"]: {"tokens": len(w["tokens"]),
                    "tokens_sha256": hashlib.sha256(canonical(w["tokens"])).hexdigest()}
                            for w in manifest["windows"]}}
    layers = proof.get("layers")
    if (type(layers) is not int or layers <= 0 or proof.get("completed_layers") != layers
            or any(proof.get(k) != v for k, v in expected.items())
            or not meta.get("source_pin") or meta.get("attention") != "eager"
            or meta.get("use_cache") is not False or meta.get("mtp") is not False):
        raise ValueError("official-full evidence is incomplete or mismatched")
    vocabularies = {w.get("vocab") for w in meta.get("windows", [])}
    if len(vocabularies) != 1 or not all(type(v) is int and v > 0 for v in vocabularies):
        raise ValueError("official-full vocabulary differs")
    return vocabularies.pop()


def scored_logits_nll(logits: np.ndarray, tokens, positions, *, chunk_rows: int = 32) -> dict:
    """Score stored F32 rows in FP64 with a bounded log-softmax workspace."""
    if (logits.ndim != 2 or logits.shape[0] != len(positions)
            or not len(positions) or not logits.shape[1] or chunk_rows <= 0):
        raise ValueError("invalid scored logits geometry")
    tokens = np.asarray(tokens)
    positions = np.asarray(positions)
    if (not np.issubdtype(positions.dtype, np.integer)
            or np.any(positions < 0) or np.any(positions >= len(tokens))):
        raise ValueError("scored position outside tokens")
    targets = tokens[positions]
    if (not np.issubdtype(targets.dtype, np.integer)
            or np.any(targets < 0) or np.any(targets >= logits.shape[1])):
        raise ValueError("scored target outside vocabulary")
    loss = 0.0
    for start in range(0, len(positions), chunk_rows):
        values = np.asarray(logits[start:start + chunk_rows], dtype="<f4").astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("non-finite golden logits")
        peak = values.max(axis=1)
        normalizer = peak + np.log(np.exp(values - peak[:, None]).sum(axis=1, dtype=np.float64))
        loss += float((normalizer - values[np.arange(len(values)), targets[start:start + len(values)]]).sum())
    return {"nll": loss / len(positions), "scored_tokens": len(positions)}


def write_scored_logits(out: Path, window: dict, logits: np.ndarray) -> dict:
    """Rows are already selected: row i predicts token score_from + i."""
    positions = list(range(window["score_from"], len(window["tokens"])))
    if logits.ndim != 2 or logits.shape[0] != len(positions):
        raise ValueError("scored logits shape does not match window positions")
    stored = np.asarray(logits, dtype="<f4")
    score = scored_logits_nll(stored, window["tokens"], positions)
    folder = out / "windows" / window["id"]
    folder.mkdir(parents=True, exist_ok=True)
    np.asarray(window["tokens"], dtype="<i4").tofile(folder / "tokens.bin")
    stored.tofile(folder / "logits.bin")
    return {"id": window["id"], "path": str(folder.relative_to(out)),
            "positions": positions, "vocab": stored.shape[1], **score,
            **({"media": window["media"]} if window.get("media") else {})}


def collect_runtime_platform() -> dict:
    """Describe the running image and verify installed tokenizers against RECORD."""
    import base64
    import csv
    import importlib.metadata
    import io
    import torch

    image = os.environ.get('CUTEAFD_REFERENCE_IMAGE', '')
    image_sha = os.environ.get('CUTEAFD_REFERENCE_IMAGE_SHA256', '').removeprefix('sha256:')
    if not image or not re.fullmatch(r'[0-9a-f]{64}', image_sha):
        raise ValueError('golden requires CUTEAFD_REFERENCE_IMAGE and CUTEAFD_REFERENCE_IMAGE_SHA256')
    dist = importlib.metadata.distribution('tokenizers')
    record = dist.read_text('RECORD')
    if not record:
        raise ValueError('installed tokenizers lacks RECORD')
    files, native = [], []
    for name, encoded, size in csv.reader(io.StringIO(record)):
        if not encoded:
            continue
        algorithm, expected = encoded.split('=', 1)
        if algorithm != 'sha256':
            raise ValueError('unsupported tokenizers RECORD digest')
        path = Path(dist.locate_file(name))
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if (base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip('=') != expected
                or len(raw) != int(size)):
            raise ValueError('installed tokenizers differs from RECORD')
        files.append(dict(path=name, sha256=digest, bytes=len(raw)))
        if name.startswith('tokenizers/') and path.suffix in ('.so', '.pyd'):
            native.append(digest)
    if not files or len(native) != 1 or not any(f['path'].endswith('.dist-info/WHEEL') for f in files):
        raise ValueError('tokenizers RECORD lacks wheel/native evidence')
    runtime = dict(schema='cuteafd.fidelity.platform/1', image=image, image_sha256=image_sha,
                   compute_capability=list(torch.cuda.get_device_capability(0)),
                   tokenizers_dist_sha256=hashlib.sha256(canonical(sorted(files, key=lambda f: f['path']))).hexdigest(),
                   tokenizers_hash_kind='sha256 of canonical RECORD-verified installed file inventory',
                   tokenizers_record_sha256=hashlib.sha256(record.encode()).hexdigest(),
                   tokenizers_native_sha256=native[0],
                   dependency_install=os.environ.get('CUTEAFD_REFERENCE_DEPENDENCY_INSTALL',
                       'Pinned Transformers source; installed tokenizers files verified against dist-info/RECORD'))
    direct = json.loads(dist.read_text('direct_url.json') or '{}')
    archive = direct.get('archive_info', {})
    archive_sha = archive.get('hashes', {}).get('sha256')
    if archive_sha is None and archive.get('hash', '').startswith('sha256='):
        archive_sha = archive['hash'].split('=', 1)[1]
    if archive_sha is not None and direct.get('url', '').split('?', 1)[0].endswith('.whl'):
        if not re.fullmatch(r'[0-9a-f]{64}', archive_sha):
            raise ValueError('invalid tokenizers wheel archive digest')
        runtime['tokenizers_wheel_archive_sha256'] = archive_sha
    validate_public_metadata(runtime)
    return runtime


def expected_source_pins(meta: dict):
    """Load the identity provider recorded by the sealed golden, never a family alias."""
    import importlib
    provider = meta.get("source_identity_provider")
    if provider is None:
        return None
    if not isinstance(provider, str) or not re.fullmatch(r"families(?:\.[A-Za-z_]\w*)+", provider):
        raise ValueError("invalid reference source identity provider")
    module = importlib.import_module(provider)
    identity = getattr(module, "expected_source_identity", None)
    if identity is None:
        return None
    runtime = {key: value for key, value in meta["source_pin"].items()
               if key.endswith("_source_sha256")}
    return identity(runtime)


def finish_golden(out: Path, manifest: dict, rows: list[dict], **meta) -> None:
    if (manifest.get("profile") == LONGCTX_PROFILE
            and manifest.get("schema") == SET_SCHEMA
            and isinstance(meta.get("prefix_qualification"), dict)):
        meta = dict(meta)
        meta["prefix_qualification"] = finalize_longctx_longest_boundary(
            out, manifest, rows, meta["prefix_qualification"], meta
        )
    if os.environ.get('CUTEAFD_REFERENCE_IMAGE') or meta.get('platform', {}).get('capability') is not None:
        runtime = collect_runtime_platform()
        (out / 'platform.json').write_bytes(canonical(runtime) + b'\n')
        if out.name == 'golden':
            (out.parent / 'platform.json').write_bytes(canonical(runtime) + b'\n')
    (out / "windows.json").write_bytes(canonical(manifest) + b"\n")
    (out / "meta.json").write_bytes(canonical({"schema": "cuteafd.fidelity.golden/2",
        "set_sha256": manifest["set_sha256"], "family": manifest["family"],
        "checkpoint": manifest["checkpoint"], "windows": rows, **meta}) + b"\n")
