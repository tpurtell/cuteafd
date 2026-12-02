"""Verified per-stage Colab-to-raptor handoff over an existing job's authenticated session."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import time

from .bundle import attest_files, fsync_dir, regular, seal_manifest, stat_identity
from .source_manifest import canonical, sha

REMOTE = "/content/inkling170-full"
STAGE = re.compile(r"(?:boundary-(?:0[0-3]\d|04[0-8])|target-final|mtp-boundary-00[0-5])")
SEGMENT = re.compile(r"segment-[0-9]{5}\.bin")
HEX = re.compile(r"[0-9a-f]{64}")
MAX_SEGMENT = 32 << 20
MAX_MANIFEST = 8 << 20
MAX_STAGE = 20 << 30


def checked_stage(stage):
    if not isinstance(stage, str) or not STAGE.fullmatch(stage):
        raise ValueError("unexpected activation stage")
    return stage


def real_directory(root):
    root = Path(root).absolute()
    if root.resolve() != root:
        raise ValueError("activation handoff directory must have real parents")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return root


def verify_manifest(raw, stage, run_hash):
    checked_stage(stage)
    if len(raw) > MAX_MANIFEST or not HEX.fullmatch(run_hash):
        raise ValueError("invalid transfer manifest extent or run hash")
    doc = json.loads(raw)
    if (doc.get("schema") != "inkling2-colab-bundle-v1" or doc.get("generation") != stage
            or sha(canonical(doc.get("identity"))) != run_hash):
        raise ValueError("activation handoff identity differs")
    rows = doc.get("files")
    if not isinstance(rows, dict) or len(rows) < 2 or len(rows) > 10000 or stage + "/manifest.json" not in rows:
        raise ValueError("invalid stage inventory")
    for name, record in rows.items():
        directory, sep, leaf = name.partition("/")
        if (directory != stage or not sep or not (leaf == "manifest.json" or SEGMENT.fullmatch(leaf))
                or type(record.get("bytes")) is not int or not 0 < record["bytes"] <= MAX_SEGMENT
                or not HEX.fullmatch(record.get("sha256", ""))):
            raise ValueError("unexpected activation transfer file")
    total = sum(r["bytes"] for r in rows.values())
    if total != doc.get("payload_bytes") or total > MAX_STAGE:
        raise ValueError("activation transfer exceeds budget")
    return doc


def immutable(path, raw):
    if path.is_symlink():
        raise ValueError("refusing symlink in activation journal")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("immutable activation journal entry differs")
        return
    temp = path.with_name(path.name + ".partial")
    with temp.open("wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    fsync_dir(path.parent)


def ack_for(stage, run_hash, raw):
    return {"schema": "inkling2-raptor-stage-ack-v1", "stage": stage, "run_sha256": run_hash,
            "manifest_sha256": sha(raw)}


class Producer:
    def __init__(self, root, identity, timeout=3600):
        self.control = real_directory(Path(root) / "handoff")
        self.identity = identity
        self.run_hash = sha(canonical(identity))
        self.timeout = timeout

    def save(self, store, stage):
        checked_stage(stage)
        manifest = store.load(stage)
        if manifest is None or store.identity != self.identity:
            raise ValueError("cannot transfer an uncommitted or foreign stage")
        path = self.control / (stage + ".json")
        files = {stage + "/" + e["filename"] for e in manifest["entries"]} | {stage + "/manifest.json"}
        if not path.exists():
            temp = self.control / (stage + ".sealing")
            temp.unlink(missing_ok=True)
            seal_manifest(store.root, files, temp, identity=self.identity, generation=stage,
                          max_payload_bytes=MAX_STAGE)
            os.replace(temp, path)
            fsync_dir(self.control)
        raw = path.read_bytes()
        doc = verify_manifest(raw, stage, self.run_hash)
        if set(doc["files"]) != files or any(stat_identity(regular(store.root, name)) !=
                row["producer_file_identity"] for name, row in doc["files"].items()):
            raise ValueError("producer stage changed after activation seal")
        expected = ack_for(stage, self.run_hash, raw)
        print("INKLING_STAGE_READY", self.run_hash, stage, expected["manifest_sha256"], flush=True)
        ack = self.control / (stage + ".ack.json")
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if ack.is_file():
                if ack.is_symlink() or json.loads(ack.read_bytes()) != expected:
                    raise ValueError("raptor acknowledgement differs")
                return expected
            time.sleep(2)
        raise TimeoutError("private activation handoff exceeded its deadline")

    def restore(self, store, stage):
        """Import the original producer manifest and derive a local-inode stage."""
        from .reattest import restore_stage
        checked_stage(stage)
        if store.load(stage) is not None:
            return
        incoming = real_directory(self.control / "restores" / stage)
        data = real_directory(incoming / "data")
        real_directory(data / stage)
        ready = incoming / "ready.json"
        print("INKLING_STAGE_RESTORE", self.run_hash, stage, flush=True)
        deadline = time.monotonic() + self.timeout
        while not ready.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("private activation restore exceeded its deadline")
            time.sleep(2)
        descriptor = regular(incoming, "sealed.json")
        raw = descriptor.read_bytes()
        verify_manifest(raw, stage, self.run_hash)
        if json.loads(regular(incoming, "ready.json").read_bytes()) != ack_for(stage, self.run_hash, raw):
            raise ValueError("private activation restore identity differs")
        if not (data / "bundle-import-receipt.json").exists():
            attest_files(data, descriptor, expected_identity=self.identity,
                         expected_generation=stage, max_payload_bytes=MAX_STAGE)
        restore_stage(data, descriptor, stage, store, identity=self.identity, generation=stage)
        # Working records are hard links. Retire only immutable input names.
        for name in json.loads(raw)["files"]:
            regular(data, name).unlink()
        regular(data, "bundle-import-receipt.json").unlink()
        ready.unlink()
        fsync_dir(data / stage)
        fsync_dir(data)
        fsync_dir(incoming)

    def __call__(self, frontier, store, stage, tap):
        if stage != frontier.partial or (tap is not None and tap != f"boundary-{frontier.next_layer-1:03d}"):
            raise ValueError("stage differs from caller's committed frontier")
        # Every tap is the incoming partial of an earlier acknowledged stage.
        if tap is not None and not (self.control / (tap + ".ack.json")).is_file():
            raise ValueError("MTP tap has no acknowledged activation")
        return self.save(store, stage)


class JobSession:
    """Use the supervisor's private config and only the two official file commands."""

    def __init__(self, state, job_id):
        self.state = Path(state).resolve()
        self.job_id = job_id
        self.db = sqlite3.connect((self.state / "work/peerswarm.db").as_uri() + "?mode=ro", uri=True)

    def live(self):
        row = self.db.execute("""select c.state,c.session_name,c.config_path,c.endpoint,j.peer_id,j.item_id
          from colab_jobs c join jobs j on j.id=c.job_id where c.job_id=?""", (self.job_id,)).fetchone()
        if not row or row[0] != "running" or not row[1].startswith(f"ps-j{self.job_id}-") or not row[3]:
            raise ValueError("Colab job has no live owned session")
        cfg = self.state / f"work/colab/job-{self.job_id}/sessions.json"
        if row[4:] != ("codex",170) or Path(row[2]) != cfg or cfg.resolve() != cfg:
            raise ValueError("Colab task or private session config differs")
        return row[1], cfg

    def transfer(self, command, src, dst):
        if command not in ("upload", "download"):
            raise ValueError("unexpected Colab operation")
        session, cfg = self.live()
        # Provider HTTP exceptions can include its proxy token in the URL.
        # Do not relay CLI diagnostics or credential material into job logs.
        result = subprocess.run(["colab", "--config", str(cfg), command, "-s", session, str(src), str(dst)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=180, check=False)
        if result.returncode:
            raise RuntimeError(f"authenticated Colab {command} failed")


def receive_stage(session, backing, run_hash, stage, expected_digest):
    checked_stage(stage)
    if not HEX.fullmatch(run_hash) or not HEX.fullmatch(expected_digest):
        raise ValueError("invalid handoff hash")
    root = real_directory(Path(backing) / run_hash / stage)
    tmp = root / "incoming-manifest"
    session.transfer("download", f"{REMOTE}/handoff/{stage}.json", tmp)
    if tmp.is_symlink() or tmp.stat().st_size > MAX_MANIFEST:
        raise ValueError("oversized handoff descriptor")
    raw = tmp.read_bytes()
    if sha(raw) != expected_digest:
        raise ValueError("downloaded activation descriptor differs from advertised SHA")
    doc = verify_manifest(raw, stage, run_hash)
    descriptor = root / "sealed.json"
    immutable(descriptor, raw)
    dest = real_directory(root / "data")
    real_directory(dest / stage)
    receipt_path = dest / "bundle-import-receipt.json"
    if not receipt_path.exists():
        for name, info in doc["files"].items():
            p = dest / name
            if p.is_symlink():
                raise ValueError("refusing receiver symlink")
            if p.exists() and digest_matches(p, info):
                continue
            partial = root / "incoming-payload"
            session.transfer("download", f"{REMOTE}/activations/{name}", partial)
            if not digest_matches(partial, info):
                raise ValueError("transferred activation size or SHA differs")
            os.replace(partial, p)
        receipt = attest_files(dest, descriptor, expected_identity=doc["identity"],
                               expected_generation=stage, max_payload_bytes=MAX_STAGE)
    else:
        receipt = json.loads(regular(dest, "bundle-import-receipt.json").read_bytes())
    if (receipt.get("manifest_sha256") != expected_digest or receipt.get("identity") != doc["identity"]
            or receipt.get("generation") != stage or set(receipt["files"]) != set(doc["files"])):
        raise ValueError("private backing receipt differs")
    for name, record in receipt["files"].items():
        if record["sha256"] != doc["files"][name]["sha256"] or stat_identity(regular(dest, name)) != record["received_file_identity"]:
            raise ValueError("private backing changed after commit")
    ack = root / "ack.json"
    immutable(ack, canonical(ack_for(stage, run_hash, raw)) + b"\n")
    session.transfer("upload", ack, f"{REMOTE}/handoff/{stage}.ack.json")
    return ack


def return_stage(session, backing, run_hash, stage):
    checked_stage(stage)
    if not HEX.fullmatch(run_hash):
        raise ValueError("invalid run hash")
    root = Path(backing).absolute() / run_hash / stage
    if root.resolve() != root:
        raise ValueError("private backing must be a real directory")
    path = regular(root, "sealed.json")
    raw = path.read_bytes()
    doc = verify_manifest(raw, stage, run_hash)
    ack = regular(root, "ack.json")
    if json.loads(ack.read_bytes()) != ack_for(stage, run_hash, raw):
        raise ValueError("no durable receipt for restored stage")
    remote = f"{REMOTE}/handoff/restores/{stage}"
    for name, info in doc["files"].items():
        src = regular(root / "data", name)
        if not digest_matches(src, info):
            raise ValueError("private backing changed before restore")
        session.transfer("upload", src, f"{remote}/data/{name}")
    session.transfer("upload", path, f"{remote}/sealed.json")
    session.transfer("upload", ack, f"{remote}/ready.json")


def prune_obsolete(backing, run_hash, latest):
    """Drop only acknowledged producer generations superseded by a durable successor."""
    from .frontier import Frontier
    checked_stage(latest)
    if not latest.startswith("boundary-") or not HEX.fullmatch(run_hash):
        raise ValueError("expected a numbered target frontier")
    generation = int(latest[-3:])
    base = Path(backing).absolute() / run_hash
    if base.resolve() != base:
        raise ValueError("private backing must be a real directory")
    keep = {f"boundary-{n:03d}" for n in range(5, 42, 6)}
    frontier = Frontier.initial()
    for _ in range(generation):
        frontier, _ = frontier.advance()
    keep.update(frontier.required_stages())
    def verified_ack(stage):
        root = base / stage
        raw = regular(root, "sealed.json").read_bytes()
        doc = verify_manifest(raw, stage, run_hash)
        if json.loads(regular(root, "ack.json").read_bytes()) != ack_for(stage, run_hash, raw):
            raise ValueError("missing activation durability barrier")
        return doc
    # Do not delete a generation when any input needed for the latest
    # checkpoint (including older MTP taps) is absent from the durable backing.
    for stage in keep:
        if int(stage[-3:]) <= generation:
            doc = verified_ack(stage)
            receipt = json.loads(regular(base / stage / "data", "bundle-import-receipt.json").read_bytes())
            for name, rec in doc["files"].items():
                if stat_identity(regular(base / stage / "data", name)) != receipt["files"][name]["received_file_identity"]:
                    raise ValueError("surviving activation input no longer matches its receipt")
    for n in range(generation):
        stage = f"boundary-{n:03d}"
        if stage in keep:
            continue
        doc = verified_ack(stage)
        data = base / stage / "data"
        receipt = json.loads(regular(data, "bundle-import-receipt.json").read_bytes())
        for name in doc["files"]:
            path = data / name
            if not path.exists():
                continue
            if stat_identity(regular(data, name)) != receipt["files"][name]["received_file_identity"]:
                raise ValueError("refuse retiring changed private activation")
            path.unlink()
        fsync_dir(data / stage)


def digest_matches(path, info):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != info["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == info["sha256"]


def watch(session, backing, run_hash, stager=None):
    """React to the foreground worker's structured messages in its durable log."""
    if not HEX.fullmatch(run_hash):
        raise ValueError("invalid run hash")
    state = real_directory(Path(backing) / run_hash / "watch")
    cursor = state / f"job-{session.job_id}.cursor"
    offset = int(cursor.read_text()) if cursor.exists() else 0
    row = session.db.execute("select log_path from jobs where id=? and item_id=170 and peer_id='codex'",
                             (session.job_id,)).fetchone()
    if not row:
        raise ValueError("missing owned Colab job")
    log = (session.state / "work" / row[0]).resolve()
    if not log.is_relative_to((session.state / "work/data").resolve()):
        raise ValueError("unexpected durable Colab log location")
    while True:
        status, = session.db.execute("select state from colab_jobs where job_id=?", (session.job_id,)).fetchone()
        if status in ("stopped", "failed", "teardown_unverified", "completed"):
            return
        if not log.exists():
            time.sleep(2)
            continue
        with log.open("rb") as stream:
            stream.seek(offset)
            line = stream.readline(65536)
            if not line or not line.endswith(b"\n"):
                if len(line) >= 65536:
                    raise ValueError("oversized Colab log line")
                time.sleep(2)
                continue
            event = line.decode(errors="replace").strip().split()
            if event[:2] == ["INKLING_STAGE_READY", run_hash] and len(event) == 4:
                _, _, stage, digest = event
                receive_stage(session, backing, run_hash, stage, digest)

            elif event[:2] == ["INKLING_WEIGHT_READY", run_hash] and len(event) == 4:
                if stager is None:
                    raise RuntimeError("weight handoff requires the approved private HF stager")
                from .weight_transfer import receive_group
                receive_group(session, backing, run_hash, event[2], event[3], stager)
                if event[2].startswith("layer-"):
                    prune_obsolete(backing, run_hash, f"boundary-{int(event[2][-3:])+1:03d}")
            elif event == ["INKLING_RESUME_READY", run_hash] and stager is not None:
                from .resume import send
                send(session, backing, run_hash, stager)
            elif event[:2] == ["INKLING_STAGE_RESTORE", run_hash] and len(event) == 3:
                return_stage(session, backing, run_hash, event[-1])
            offset = stream.tell()
            if event[:1] in (["INKLING_STAGE_READY"], ["INKLING_STAGE_RESTORE"], ["INKLING_WEIGHT_READY"], ["INKLING_RESUME_READY"]):
                from kimi_k3.uniform_k2.storage import atomic_json
                atomic_json(cursor, offset)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", required=True, type=Path)
    p.add_argument("--job-id", required=True, type=int)
    p.add_argument("--backing", required=True, type=Path)
    p.add_argument("--run-sha256", required=True)
    p.add_argument("--stage")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--manifest-sha256")
    p.add_argument("--restore", action="store_true")
    args = p.parse_args()
    session = JobSession(args.state, args.job_id)
    if args.watch:
        watch(session, args.backing, args.run_sha256)
        return
    if args.stage is None:
        p.error("--stage is required for a single transfer")
    if args.restore:
        return_stage(session, args.backing, args.run_sha256, args.stage)
    else:
        if args.manifest_sha256 is None:
            p.error("--manifest-sha256 is required for a pull")
        receive_stage(session, args.backing, args.run_sha256, args.stage, args.manifest_sha256)



if __name__ == "__main__":
    main()
