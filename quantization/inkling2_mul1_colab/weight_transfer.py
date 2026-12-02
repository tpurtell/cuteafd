"""Stream generated groups to raptor for verified private HF commits with host-local auth."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import resource
import shlex
import subprocess
import struct
import time

from kimi_k3.uniform_k2.storage import atomic_json, file_identity, read_header
from .activation_transfer import REMOTE, digest_matches, immutable, real_directory
from .bundle import fsync_dir, regular
from .private_staging import _sealed_group, _validate_label, _weight_name
from .source_manifest import canonical, sha

MAX_SHARD = 4 << 30
MAX_GROUP = 32 << 30
MAX_DESCRIPTOR = 48 << 20


class RemoteWriter:
    """The VM retains the generated shards until raptor confirms HF content and privacy."""

    def __init__(self, writer, control, run_hash, *, timeout=5400):
        self.writer = writer
        self.control = real_directory(control)
        self.run_hash, self.timeout = run_hash, timeout

    def group_complete(self, label):
        _validate_label(label)
        group = self.writer.state["groups"].get(label)
        if not group or not group.get("complete"):
            return False
        path = self.control / (label + ".private-ack.json")
        if not path.is_file():
            return False
        ack = json.loads(regular(self.control, path.name).read_bytes())
        expected = group_ack(self.run_hash, label, group, ack["private_commit"], self.writer.identity["private_destination"]["repo"])
        if ack != expected:
            raise ValueError("host private group acknowledgement differs")
        return True

    def write_group(self, label, *, retire_payload, **entries):
        _validate_label(label)
        if not self.group_complete(label):
            self.writer.write_group(label, **entries)
            group = self.writer.state["groups"][label]
            if label != "native":
                metrics = regular(self.control, label + ".metrics.json").read_bytes()
                group["metrics_sha256"] = sha(metrics)
                atomic_json(self.writer.state_path, self.writer.state)
            raw = canonical(group) + b"\n"
            descriptor = self.control / (label + ".group.json")
            immutable(descriptor, raw)
            print("INKLING_WEIGHT_READY", self.run_hash, label, sha(raw), flush=True)
            deadline = time.monotonic() + self.timeout
            while not self.group_complete(label):
                if time.monotonic() >= deadline:
                    raise TimeoutError("private group acknowledgement timed out")
                time.sleep(2)
        group = self.writer.state["groups"][label]
        if retire_payload:
            leaves = []
            for name, row in _sealed_group(label, group, self.writer.identity).items():
                path = self.writer.output / name
                if path.exists() or path.is_symlink():
                    if file_identity(regular(self.writer.output, name)) != row["producer_file_identity"]:
                        raise ValueError("generated shard changed before retirement")
                    leaves.append(path)
            for path in leaves:
                path.unlink()
            fsync_dir(self.writer.output)
        return group


def group_ack(run_hash, label, group, revision, repo):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("invalid HF completion revision")
    return {"schema": "inkling2-private-host-ack-v1", "repo": repo, "private": True,
            "run_sha256": run_hash, "group": _validate_label(label),
            "group_sha256": sha(canonical(group) + b"\n"), "private_commit": revision}


def pull_weight(session, label, name, dest, size):
    """Read a single known generated shard over the supervisor's official SSH proxy.

    The provider contents API converts a complete file to base64 JSON. Its
    bounded descriptor path is inappropriate for a multi-gigabyte shard.
    OpenSSH streams the one exact file to a size-limited private output.
    """
    _weight_name(_validate_label(label), name)
    if type(size) is not int or not 0 < size <= MAX_SHARD:
        raise ValueError("invalid generated shard size")
    sess, cfg = session.live()
    key = session.state / "secrets/colab/ssh_ed25519"
    if key.resolve() != key or key.stat().st_uid != os.getuid() or key.stat().st_mode & 0o077:
        raise ValueError("Colab supervisor identity is not private")
    proxy = shlex.join(["colab", "--config", str(cfg), "ssh", "--proxy-mode", "-s", sess, "-i", str(key)])
    policy = ["IdentitiesOnly=yes", "IdentityAgent=none", "ForwardAgent=no", "ForwardX11=no",
              "ClearAllForwardings=yes", "BatchMode=yes", "StrictHostKeyChecking=no",
              "UserKnownHostsFile=/dev/null", "GlobalKnownHostsFile=/dev/null", "LogLevel=ERROR",
              "ProxyCommand=" + proxy.replace("%", "%%")]
    cmd = ["ssh", "-F", "/dev/null", *(arg for v in policy for arg in ("-o", v)), "-i", str(key),
           "-T", "root@colab-runtime", "cat -- " + shlex.quote(f"{REMOTE}/output/{name}")]
    env = {k:v for k,v in os.environ.items() if k not in ("SSH_AUTH_SOCK","SSH_AGENT_PID")}
    def size_limit():
        resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))
    with dest.open("wb") as stream:
        completed = subprocess.run(cmd, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdout=stream,
                                   env=env, timeout=1200, check=False, preexec_fn=size_limit)
        if completed.returncode or stream.tell() != size:
            raise ValueError("authenticated generated shard stream failed or size differs")
        stream.flush()
        os.fsync(stream.fileno())


def receive_group(session, backing, run_hash, label, expected_digest, stager, *, pull=pull_weight):
    _validate_label(label)
    if not re.fullmatch("[0-9a-f]{64}", run_hash) or not re.fullmatch("[0-9a-f]{64}", expected_digest):
        raise ValueError("unexpected run or group digest")
    root = real_directory(Path(backing) / run_hash / "groups" / label)
    descriptor = root / "remote.json"
    session.transfer("download", f"{REMOTE}/handoff/{label}.group.json", descriptor)
    if descriptor.is_symlink() or descriptor.stat().st_size > MAX_DESCRIPTOR:
        raise ValueError("oversized private group receipt")
    raw = descriptor.read_bytes()
    if sha(raw) != expected_digest:
        raise ValueError("group descriptor SHA differs")
    group = json.loads(raw)
    if raw != canonical(group) + b"\n":
        raise ValueError("noncanonical generated group")
    files = _sealed_group(label, group, stager.identity)
    if (not files or sum(r["bytes"] for r in files.values()) > MAX_GROUP
            or any(r["bytes"] > MAX_SHARD for r in files.values()) or stager.repo != stager.identity["private_destination"]["repo"]):
        raise ValueError("private destination or output extent differs")
    if label != "native":
        metric_path = root / "metrics.json"
        session.transfer("download", f"{REMOTE}/handoff/{label}.metrics.json", metric_path)
        if metric_path.stat().st_size > MAX_DESCRIPTOR or sha(metric_path.read_bytes()) != group["metrics_sha256"]:
            raise ValueError("per-module metrics do not match producer group")
    output = real_directory(stager.output)
    local = deepcopy(group)
    for shard in local["shards"]:
        name = shard["filename"]
        dest = output / name
        if dest.is_symlink():
            raise ValueError("refusing output symlink")
        if not dest.exists():
            partial = root / "incoming-weight"
            pull(session, label, name, partial, files[name]["bytes"])
            if not digest_matches(partial, files[name]):
                raise ValueError("generated shard transfer digest differs")
            os.replace(partial, dest)
            fsync_dir(output)
        elif not digest_matches(dest, files[name]):
            raise ValueError("existing weight differs from sealed source")
        header, base = read_header(dest)
        specs = {k: [v["dtype"], v["shape"]] for k,v in header.items() if k != "__metadata__"}
        if specs != {n: group["specs"][shard["kind"]][n] for n in shard["names"]}:
            raise ValueError("received weight header differs from producer receipt")
        with dest.open("rb") as stream:
            for tensor in shard["names"]:
                if tensor.endswith(".mcg"):
                    raise ValueError("unexpected MCG marker in MUL1 group")
                if tensor.endswith(".mul1"):
                    spec = header[tensor]
                    if spec["dtype"] != "I32" or spec["shape"] != []:
                        raise ValueError("invalid MUL1 scalar marker")
                    stream.seek(base + spec["data_offsets"][0])
                    if stream.read(4) != struct.pack("<I", 0x83DCD12D):
                        raise ValueError("invalid MUL1 multiplier in generated group")
        # Retain the complete producer descriptor. Create a derived receiver
        # receipt after checking content, since Linux inode ids are host-local.
        shard["receipt"]["file_identity"] = file_identity(dest)
    immutable(root / "host-group.json", canonical(local) + b"\n")
    committed = stager.stage_group(label, local)
    ack = root / "ack.json"
    immutable(ack, canonical(group_ack(run_hash, label, group, committed["commit"], stager.repo)) + b"\n")
    session.transfer("upload", ack, f"{REMOTE}/handoff/{label}.private-ack.json")
    return ack
