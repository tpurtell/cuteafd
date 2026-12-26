"""Host-only contracts shared by the set builder, goldens and converter."""
from __future__ import annotations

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
TOWER_SCHEMA = "cuteafd.media.tower-only/1"
MAX_TOKENS = 16384


def validate_public_text(text: str, *, scored_text: bool = False) -> None:
    """Reject publication blockers without changing text or blocking public fabric names."""
    # An unquoted Path.read_text() in scored source code refers to an external
    # file. Check the remainder normally, including literals later on the line.
    path_read = (r"(?![a-z_]\w*(?:\.[a-z_]\w*)*\.[a-z_]\w*_file"
                 r"\.read_text\(\)(?:\.strip\(\))?[ \t]*\r?$)" if scored_text else "")
    credentials = re.compile(
        r"\bhf_[A-Za-z0-9]{20,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
        r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b|\bsk-[A-Za-z0-9_-]{20,}\b"
        r"|-----BEGIN (?:[A-Z0-9 ]*PRIVATE KEY|OPENSSH PRIVATE KEY)-----"
        r"|\b(?:api[_-]?key|access[_-]?token|authorization|password|secret)"
        r"\s*[=:]\s*" + path_read + r"[\"']?[A-Za-z0-9_+/.-]{20,}", re.I | re.M)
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
    if panel.get("family") == "qwen4_moe" and arm.get("text_source") == "api":
        from families.qwen4_moe.hosted_text import source_declaration
        if source != scored or panel.get("text_source_declaration") != source_declaration(arm):
            raise ValueError("hosted own-text requires its separate official API declaration")
        return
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


def set_hash(manifest: dict) -> str:
    return hashlib.sha256(canonical({k: v for k, v in manifest.items() if k != "set_sha256"})).hexdigest()


def validate_set(manifest: dict) -> dict:
    if manifest.get("schema") != SET_SCHEMA:
        raise ValueError("unsupported fidelity set schema")
    if (manifest.get("family") == "glm54"
            and manifest.get("generation_arm", {}).get("head") == "fq6"):
        raise ValueError("GLM-5.4 FQ6-head generation is restricted to tower-only panels")
    return _validate_windows(manifest)


def validate_tower_panel(manifest: dict) -> dict:
    from families.glm54.tower_panel import check_panel
    if manifest.get("schema") != TOWER_SCHEMA:
        raise ValueError("unsupported tower-only panel schema")
    check_panel(_validate_windows(manifest))
    return manifest


def _validate_windows(manifest: dict) -> dict:
    if manifest.get("set_sha256") != set_hash(manifest):
        raise ValueError("fidelity set hash mismatch")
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


def load_set(path: Path, family: str | None = None, *, allow_tower=False) -> dict:
    manifest = json.loads(path.read_text())
    if allow_tower and manifest.get("schema") == TOWER_SCHEMA:
        validate_tower_panel(manifest)
    else:
        validate_set(manifest)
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
    config_name = "params.json" if tokenizer.get("tokenizer_kind") == "tekken" else "config.json"
    config_sha = hashlib.sha256((snapshot / config_name).read_bytes()).hexdigest()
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


def qualify_prefix(a, manifest: dict, execute) -> dict:
    """Fail closed before the full panel; execute the family's actual golden loop."""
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


def validate_qualification(proof: dict | None, manifest: dict, identity: dict) -> None:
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


NATIVE_QWEN4_GEOMETRY = "qwen4-native-f32-v1"
NATIVE_QWEN4_PROOF = "native_f32_qualification"
REFERENCE_PROOF_KEYS = frozenset(("prefix_qualification", "official_full", "independent_windows",
                                  NATIVE_QWEN4_PROOF, "fixed_rows", "official_forward"))


def reference_geometry(meta: dict, manifest: dict, *, require_native_qwen4: bool = False) -> str:
    """Select one explicitly versioned geometry before entering any family proof validator.

    Legacy tiled diagnostics still use their original byte-exact prefix proof.
    A new Standard-v2 Qwen4 package may only use the native F32 contract;
    neither missing nor unknown geometry can fall through to the tiled route.
    """
    geometry = meta.get("geometry", "tiled")
    family = manifest.get("family")
    qwen_roots = ("Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B-FP8")
    if family != "qwen4_moe" and (
            manifest.get("checkpoint") in qwen_roots or meta.get("checkpoint") in qwen_roots):
        raise ValueError("Qwen4 MoE root cannot use another family validator")
    allowed = {
        "tiled": {"prefix_qualification", "fixed_rows", "official_forward"},
        "official-full": {"official_full"},
        "independent-windows": {"independent_windows"},
        NATIVE_QWEN4_GEOMETRY: {NATIVE_QWEN4_PROOF},
    }
    if not isinstance(geometry, str) or geometry not in allowed:
        raise ValueError("unsupported reference geometry")
    if geometry == NATIVE_QWEN4_GEOMETRY:
        if (family != "qwen4_moe" or manifest.get("checkpoint") != qwen_roots[0]
                or meta.get("family", family) != family
                or meta.get("checkpoint", qwen_roots[0]) != qwen_roots[0]):
            raise ValueError("native F32 geometry requires the original Qwen4 MoE BF16 root")
        if NATIVE_QWEN4_PROOF not in meta:
            raise ValueError("native F32 geometry lacks its versioned qualification")
    elif family == "qwen4_moe" and (geometry != "tiled" or require_native_qwen4):
        raise ValueError("Qwen4 MoE Standard-v2 reference requires native F32 geometry")
    if (REFERENCE_PROOF_KEYS & meta.keys()) - allowed[geometry]:
        raise ValueError("geometry must not claim mixed reference geometry proofs")
    return geometry



def validate_native_standard_panel(panel: dict) -> None:
    """Qwen4's native reference is the frozen complete Standard-v2 text panel."""
    from fidelity_split import standard_ids, standard_layout
    windows = panel["windows"]
    if (standard_layout(windows) != {"A": 26, "B": 12, "C": 10, "D": 6, "E": 10}
            or windows[0]["id"] != "legacy"
            or any(w.get("media") or len(w["tokens"]) - w["score_from"] != 512 for w in windows)):
        raise ValueError("native F32 reference requires the frozen Standard-v2 layout")
    if any("gen" in w["roles"] for w in windows if w["block"] == "C" or w["id"] == "legacy"):
        raise ValueError("native F32 plain-code and legacy windows require context-only roles")
    by_id = {w["id"]: w for w in windows}
    for half in ("decode", "prefill"):
        ids = standard_ids(windows, half)
        if len(ids) != 32:
            raise ValueError("native F32 reference requires 32 windows per Standard-v2 half")
        if sum(by_id[wid]["roles"][by_id[wid]["score_from"]:].count("gen")
               for wid in ids) < 10_000:
            raise ValueError("native F32 generated-row floor differs")


def validate_reference(meta: dict, manifest: dict) -> int:
    """Validate the chosen geometry, without substituting one proof for another."""
    geometry = reference_geometry(meta, manifest)
    identity = meta.get("snapshot_identity")
    if geometry == NATIVE_QWEN4_GEOMETRY:
        from families.qwen4_moe.native_contract import validate_proof
        return validate_proof(meta, manifest, identity)
    if geometry == "independent-windows":
        from families.ergo.window_proof import validate_reference as validate_ergo_windows
        return validate_ergo_windows(meta, manifest)
    if geometry == "tiled":
        validate_qualification(meta.get("prefix_qualification"), manifest, identity)
        return meta["prefix_qualification"]["vocab"]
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


def validated_text_geometry(meta, manifest, *, require_native_qwen4=False):
    """Bind standard text rows to their actual reference arithmetic and evidence."""
    geometry = reference_geometry(meta, manifest, require_native_qwen4=require_native_qwen4)
    vocab = validate_reference(meta, manifest)
    if geometry == NATIVE_QWEN4_GEOMETRY:
        return vocab, {"geometry": geometry, NATIVE_QWEN4_PROOF: meta[NATIVE_QWEN4_PROOF]}
    if geometry == "independent-windows":
        return vocab, {"geometry": geometry, "independent_windows": meta["independent_windows"]}
    if geometry == "official-full":
        return vocab, {"geometry": geometry, "official_full": meta["official_full"]}
    return vocab, {"prefix_qualification": meta["prefix_qualification"]}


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


def finish_golden(out: Path, manifest: dict, rows: list[dict], **meta) -> None:
    if os.environ.get('CUTEAFD_REFERENCE_IMAGE') or meta.get('platform', {}).get('capability') is not None:
        runtime = collect_runtime_platform()
        (out / 'platform.json').write_bytes(canonical(runtime) + b'\n')
        if out.name == 'golden':
            (out.parent / 'platform.json').write_bytes(canonical(runtime) + b'\n')
    (out / "windows.json").write_bytes(canonical(manifest) + b"\n")
    (out / "meta.json").write_bytes(canonical({"schema": "cuteafd.fidelity.golden/2",
        "set_sha256": manifest["set_sha256"], "family": manifest["family"],
        "checkpoint": manifest["checkpoint"], "windows": rows, **meta}) + b"\n")
