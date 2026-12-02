"""Recover only jointly acknowledged activation and weight generations on a new G4."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import time

from .activation_transfer import REMOTE, ack_for, immutable, real_directory, verify_manifest
from .bundle import fsync_dir, regular, stat_identity
from .frontier import Frontier
from .private_staging import _sealed_group, _validate_label
from .source_manifest import canonical, sha
from .weight_transfer import group_ack

TAPS = [f"boundary-{i:03d}" for i in range(5,42,6)]


def run_plan(backing, run_hash, stager):
    if not re.fullmatch("[0-9a-f]{64}", run_hash):
        raise ValueError("invalid resume run digest")
    root = Path(backing) / run_hash
    labels = sorted(p.stem for p in stager.acks.glob("*.json"))
    stager.all_groups_verified(labels)
    completed = {}
    for label in labels:
        _validate_label(label)
        loc = root / "groups" / label
        if not (loc / "remote.json").is_file():
            raise ValueError("private commit lacks its original producer descriptor")
        raw = regular(loc, "remote.json").read_bytes()
        group = json.loads(raw)
        _sealed_group(label, group, stager.identity)
        host = json.loads(regular(loc, "host-group.json").read_bytes())
        priv = json.loads(regular(stager.acks, label+".json").read_bytes())
        if priv["document"] != stager._document(label, host):
            raise ValueError("local and private producer metadata differ")
        a = group_ack(run_hash, label, group, priv["commit"], stager.repo)
        immutable(loc / "ack.json", canonical(a) + b"\n")
        completed[label] = {"sha256":sha(raw), "ack":a}
    frontier = Frontier.initial()
    for i in range(48):
        label = f"layer-{i:03d}"
        if label not in completed:
            break
        next_frontier, _ = frontier.advance()
        if not (root / next_frontier.partial / "ack.json").exists():
            raise ValueError("private layer commit lacks its earlier verified activation")
        frontier = next_frontier
    head = "head" in completed
    mtp = 0
    while f"mtp-{mtp:03d}" in completed:
        mtp += 1
    expected = {f"layer-{i:03d}" for i in range(frontier.next_layer)}
    if head:
        if frontier.next_layer != 48:
            raise ValueError("head committed before target completion")
        expected.add("head")
        expected.update(f"mtp-{i:03d}" for i in range(mtp))
    if "native" in completed and mtp == 5:
        expected.add("native")
    if set(completed) != expected or mtp > 5:
        raise ValueError("noncontiguous private encode frontier")
    active = set()
    if frontier.next_layer or (root / "boundary-000/ack.json").is_file():
        active.update(frontier.required_stages() if not head else ())
        active.update(t for t in TAPS if int(t[-3:]) <= frontier.next_layer)
    if head:
        active.add("target-final")
    mtp_stage = f"mtp-boundary-{mtp:03d}"
    if mtp or (head and (root / mtp_stage / "ack.json").is_file()):
        active.add(mtp_stage)
    stages = {}
    for stage in active:
        loc = root / stage
        raw = regular(loc, "sealed.json").read_bytes()
        doc = verify_manifest(raw, stage, run_hash)
        ack = json.loads(regular(loc, "ack.json").read_bytes())
        receipt = json.loads(regular(loc / "data", "bundle-import-receipt.json").read_bytes())
        if ack != ack_for(stage, run_hash, raw) or receipt["manifest_sha256"] != sha(raw):
            raise ValueError("activation resume receipt differs")
        for name in doc["files"]:
            if stat_identity(regular(loc / "data", name)) != receipt["files"][name]["received_file_identity"]:
                raise ValueError("activation backing changed after durable commit")
        stages[stage] = ack
    return {"schema":"inkling2-colab-resume-v1","run_sha256":run_hash,"frontier":frontier.as_dict(),
            "head_complete":head,"mtp_complete":mtp,"groups":completed,"stages":stages}


def send(session, backing, run_hash, stager):
    plan = run_plan(backing, run_hash, stager)
    root = Path(backing) / run_hash
    # A provider interruption may leave a verified successor whose weights
    # never committed. Preserve it away from the active slot before replaying
    # that one incomplete layer on the last jointly acknowledged frontier.
    n = plan["frontier"]["next_layer"]
    possible = []
    if n < 48:
        possible.append(f"boundary-{n+1:03d}")
    elif not plan["head_complete"]:
        possible.append("target-final")
    elif plan["mtp_complete"] < 5:
        possible.append(f"mtp-boundary-{plan['mtp_complete']+1:03d}")
    for stage in possible:
        loc = root/stage
        if loc.exists():
            if loc.resolve() != loc.absolute() or stage in plan["stages"]:
                raise ValueError("unexpected uncommitted activation directory")
            quarantine = real_directory(root/"uncommitted")
            dest = quarantine/(stage + "-" + str(time.time_ns()))
            os.rename(loc, dest)
            fsync_dir(quarantine)
            fsync_dir(root)
    for label in plan["groups"]:
        session.transfer("upload", root/"groups"/label/"remote.json", f"{REMOTE}/handoff/{label}.group.json")
    out = real_directory(root/"watch") / ("resume-" + sha(canonical(plan)) + ".json")
    immutable(out, canonical(plan)+b"\n")
    session.transfer("upload", out, f"{REMOTE}/handoff/resume.json")


def obtain(producer, remote_writer):
    from kimi_k3.uniform_k2.storage import atomic_json
    run_hash, control = producer.run_hash, producer.control
    path = control / "resume.json"
    # A same-VM producer restart must obtain a fresh host view.
    path.unlink(missing_ok=True)
    print("INKLING_RESUME_READY", run_hash, flush=True)
    deadline = time.monotonic() + producer.timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("host resume plan not received")
        time.sleep(2)
    plan = json.loads(regular(control, path.name).read_bytes())
    if plan.get("schema") != "inkling2-colab-resume-v1" or plan["run_sha256"] != run_hash:
        raise ValueError("host resume run differs")
    frontier = Frontier.from_dict(plan["frontier"])
    writer = remote_writer.writer
    for label, row in plan["groups"].items():
        _validate_label(label)
        raw = regular(control, label + ".group.json").read_bytes()
        group = json.loads(raw)
        _sealed_group(label, group, writer.identity)
        if sha(raw) != row["sha256"] or group_ack(run_hash,label,group,row["ack"]["private_commit"],writer.identity["private_destination"]["repo"]) != row["ack"]:
            raise ValueError("restored private group or acknowledgement changed")
        previous = writer.state["groups"].get(label)
        if previous is not None and previous != group:
            raise ValueError("VM and host private group receipt disagree")
        writer.state["groups"][label] = group
        immutable(control / (label+".private-ack.json"), canonical(row["ack"])+b"\n")
    atomic_json(writer.state_path, writer.state)
    for stage, ack in plan["stages"].items():
        from .activation_transfer import checked_stage
        checked_stage(stage)
        if ack["stage"] != stage or ack["run_sha256"] != run_hash:
            raise ValueError("restored activation ack differs")
        immutable(control / (stage+".ack.json"), canonical(ack)+b"\n")
    return frontier, plan
