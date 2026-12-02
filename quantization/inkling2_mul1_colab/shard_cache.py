"""Bounded, verified, resumable public-HF shard cache for Inkling Colab.

This cache owns only the exact pinned public shard names under an exclusive
task root. A consumer pins all shards needed by a phase before eviction. It
never touches the output, activation checkpoints, or any other HF cache.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request

from .source_manifest import REPO, REVISION, SHARDS, canonical, sha, url

CHUNK = 8 << 20


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    temp = path.with_name(path.name + ".next")
    with temp.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class ShardCache:
    def __init__(self, root, manifest, *, budget_bytes, reserve_bytes,
                 opener=urllib.request.urlopen):
        self.root = Path(root).absolute()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ValueError("cache root must be a real directory")
        self.manifest = manifest
        if (manifest.get("schema") != "inkling2-colab-source-v1"
                or manifest.get("repo") != REPO or manifest.get("revision") != REVISION
                or set(manifest.get("shards", ())) != SHARDS):
            raise ValueError("cache requires exact public source manifest")
        self.shards = manifest["shards"]
        self.identity = sha(canonical(manifest))
        self.budget = int(budget_bytes)
        self.reserve = int(reserve_bytes)
        if self.budget < max(s["bytes"] for s in self.shards.values()) or self.reserve < 0:
            raise ValueError("insufficient cache budget")
        self.opener = opener
        self.state_path = self.root / "cache-state.json"
        self.entries = {}
        self.pinned = set()
        self.phase_reserve = None
        self.phase_verified = set()
        self.clock = 0
        self.state = {"manifest": self.identity, "entries": {}}
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            if self.state.get("manifest") != self.identity:
                raise ValueError("cache manifest identity changed")
            self.entries = self.state["entries"]
            if not set(self.entries) <= SHARDS:
                raise ValueError("cache state names outside pinned inventory")
            self.clock = max((x["last"] for x in self.entries.values()), default=0)
        self._check_root()

    def _check_root(self):
        allowed = set(SHARDS) | {n + ".part" for n in SHARDS} | {"cache-state.json"}
        for p in self.root.iterdir():
            if p.name not in allowed or p.is_symlink() or not p.is_file():
                raise ValueError(f"unowned cache entry: {p.name}")

    def _stat(self, path):
        s = path.stat()
        return [s.st_ino, s.st_size, s.st_mtime_ns]

    def _save(self):
        self.state["entries"] = self.entries
        atomic_json(self.state_path, self.state)

    def _verified(self, name):
        p = self.root / name
        info = self.shards[name]
        if not p.exists():
            return False
        s = self._stat(p)
        if s[1] != info["bytes"]:
            raise ValueError(f"cached shard size differs: {name}")
        previous = self.entries.get(name)
        attested = (previous is not None and previous.get("stat") == s
                    and previous.get("sha256") == info["sha256"])
        if not attested:
            if digest_file(p) != info["sha256"]:
                raise ValueError(f"cached shard SHA differs: {name}")
        if name in self.phase_verified and attested:
            return True
        self.clock += 1
        self.entries[name] = {"stat": s, "sha256": info["sha256"], "last": self.clock}
        self._save()
        if name in self.pinned:
            self.phase_verified.add(name)
        return True

    def _physical_bytes(self):
        return sum(p.stat().st_size for p in self.root.iterdir()
                   if p.name in SHARDS or p.name.endswith(".part"))

    def _evict_for(self, needed, protected):
        if needed < 0 or needed > self.budget:
            raise ValueError("invalid cache space request")
        while (self._physical_bytes() + needed > self.budget
                or shutil.disk_usage(self.root).free < needed + (self.phase_reserve if self.phase_reserve is not None else self.reserve)):
            choices = sorted((v["last"], n) for n, v in self.entries.items()
                             if n not in protected and (self.root / n).exists())
            if not choices:
                raise RuntimeError("cache cannot fit phase with required free-space reserve")
            _, victim = choices[0]
            if not self._verified(victim):
                raise RuntimeError("eviction victim lost its verified cache receipt")
            # Only this task's verified, regenerable public source blob.
            (self.root / victim).unlink()
            self.entries.pop(victim, None)
            self._save()

    def ensure(self, name):
        if name not in self.shards:
            raise ValueError("shard outside pinned source inventory")
        if self.phase_reserve is not None and name not in self.pinned:
            raise RuntimeError(f"source read outside active phase: {name}")
        if self._verified(name):
            return self.root / name
        info = self.shards[name]
        part = self.root / (name + ".part")
        offset = part.stat().st_size if part.exists() else 0
        if offset > info["bytes"]:
            raise ValueError(f"oversized partial shard: {name}")
        remaining = info["bytes"] - offset
        self._evict_for(remaining, self.pinned | {name})
        # Hash the persisted prefix once when resuming, then hash response bytes
        # as they are written. Never reread a newly materialized 14 GiB shard.
        digest = hashlib.sha256()
        if offset:
            with part.open("rb") as stream:
                while block := stream.read(CHUNK):
                    digest.update(block)
        if remaining:
            req = urllib.request.Request(url(name), headers={
                "Range": f"bytes={offset}-{info['bytes']-1}",
                "Accept-Encoding": "identity",
            })
            with self.opener(req, timeout=90) as response:
                expected_range = f"bytes {offset}-{info['bytes']-1}/{info['bytes']}"
                ranged = response.status == 206 and response.headers.get("Content-Range") == expected_range
                whole = (offset == 0 and response.status == 200
                         and response.headers.get("Content-Length") == str(info["bytes"])
                         and response.headers.get("Content-Range") is None)
                if not (ranged or whole):
                    raise ValueError(f"source server did not honor resumed range: {name}")
                with part.open("ab") as stream:
                    written = 0
                    while block := response.read(CHUNK):
                        written += len(block)
                        if written > remaining:
                            raise ValueError(f"oversized shard response: {name}")
                        stream.write(block)
                        digest.update(block)
                    stream.flush()
                    os.fsync(stream.fileno())
                if written != remaining:
                    raise IOError(f"truncated shard response: {name}; resume required")
        if part.stat().st_size != info["bytes"] or digest.hexdigest() != info["sha256"]:
            raise ValueError(f"source shard SHA mismatch (partial preserved): {name}")
        # Check the pinned header bytes as well, not just the API identity.
        with part.open("rb") as stream:
            if sha(stream.read(info["data_offset"])) != info["header_sha256"]:
                raise ValueError(f"source shard header differs: {name}")
        final = self.root / name
        stat = self._stat(part)
        os.replace(part, final)
        if self._stat(final) != stat:
            raise RuntimeError("verified shard changed during rename")
        self.clock += 1
        self.entries[name] = {"stat": stat, "sha256": info["sha256"], "last": self.clock}
        self._save()
        if name in self.pinned:
            self.phase_verified.add(name)
        return final

    @contextmanager
    def phase(self, names, *, reserve_bytes=None):
        """Admit the full pinned phase and its independent future disk owners.

        Reserve is an absolute free-space floor after materialization (not an
        extra cache size). It protects successor, encode and output files from
        older unpinned cache entries even when every requested shard is a hit.
        The phase's caller owns those files and their explicit byte ceilings.
        """
        names = set(names)
        reserve = self.reserve if reserve_bytes is None else reserve_bytes
        if (not names or not names <= SHARDS or self.phase_reserve is not None
                or type(reserve) is not int or reserve < self.reserve):
            raise ValueError("unknown, nested, or invalid source phase")
        if sum(self.shards[n]["bytes"] for n in names) > self.budget:
            raise RuntimeError("requested phase exceeds cache budget")
        self.pinned = names
        self.phase_reserve = reserve
        try:
            missing = 0
            for name in sorted(names):
                if self._verified(name):
                    continue
                part = self.root / (name + ".part")
                have = part.stat().st_size if part.exists() else 0
                if have > self.shards[name]["bytes"]:
                    raise ValueError(f"oversized partial shard: {name}")
                missing += self.shards[name]["bytes"] - have
            self._evict_for(missing, names)
            for name in sorted(names):
                self.ensure(name)
            yield {name: self.root / name for name in names}
        finally:
            self.pinned = set()
            self.phase_reserve = None
            self.phase_verified.clear()
