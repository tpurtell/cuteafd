#!/usr/bin/env python3
"""Run the upstream capture driver in an isolated, digest-pinned container (host side, stdlib only).

Isolation: the image is addressed by digest and never pulled here (``--pull never``); no network; a
read-only root with tmpfs scratch; all capabilities dropped; no new privileges; our uid; no host
environment. The only host paths in the container are the snapshot's own files, each bound read-only
at /model/<name> (resolved through the HF cache's symlinks, so a shared blob store is never exposed),
and the capture directory.
The driver sources are copied into the capture directory and run from there; this launcher never
imports them.

    launch.py --plan plan.json --out DIR --snapshot DIR --image REPO@sha256:<digest> [--windows ID,...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
DRIVER_FILES = ("driver.py", "capture_core.py")
IMAGE_RE = re.compile(r"[a-z0-9][a-z0-9._/-]*@sha256:[0-9a-f]{64}")
PLAN_SCHEMA = "cuteafd.upstream-capture.plan.v1"
ENVIRONMENT = {
    "HOME": "/tmp/home", "USER": "capture", "LOGNAME": "capture",
    "HF_HOME": "/tmp/hf", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "TRITON_CACHE_DIR": "/tmp/triton", "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor", "XDG_CACHE_HOME": "/tmp/cache",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
    "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false",
}


def snapshot_files(snapshot: Path) -> dict:
    """{file name: resolved real path} for every file of a snapshot directory (flat, regular files only)."""
    files = {}
    for entry in sorted(Path(snapshot).iterdir()):
        real = entry.resolve(strict=True)
        if not real.is_file() or "," in str(real) or not re.fullmatch(r"[A-Za-z0-9._-]+", entry.name):
            raise ValueError(f"snapshot entry is not a plain file: {entry}")
        files[entry.name] = real
    if "config.json" not in files:
        raise ValueError(f"no config.json in snapshot {snapshot}")
    return files


def docker_argv(*, image: str, out: Path, model_files: dict, window: str, name: str, uid: int, gid: int,
                gpu: str | None = "nvidia.com/gpu=all", tmpfs_gb: int = 24, command=None) -> list[str]:
    """The complete ``docker run`` command for one window; every isolation flag is set here."""
    if not IMAGE_RE.fullmatch(image):
        raise ValueError("the image must be pinned as repository@sha256:<64 hex digits>")
    out = Path(out).resolve()
    if "," in str(out) or not out.is_dir():
        raise ValueError(f"the capture directory must exist and have no comma in its path: {out}")
    argv = [
        "docker", "run", "--rm", "--pull", "never", "--name", name,
        "--network", "none", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", f"{uid}:{gid}", "--ipc", "private", "--pids-limit", "4096",
        "--tmpfs", f"/tmp:rw,exec,nosuid,nodev,size={tmpfs_gb}g,mode=1777",
        "--tmpfs", "/dev/shm:rw,nosuid,nodev,size=2g",
        "--mount", f"type=bind,src={out},dst=/capture",
        "--workdir", "/tmp",
    ]
    for file_name, source in sorted(model_files.items()):
        argv += ["--mount", f"type=bind,src={source},dst=/model/{file_name},readonly"]
    if gpu:
        argv += ["--device", gpu]
    for key, value in sorted(ENVIRONMENT.items()):
        argv += ["--env", f"{key}={value}"]
    argv += ["--entrypoint", "python3", image]
    argv += list(command) if command is not None else ["/capture/driver/driver.py", "--plan", "/capture/plan.json",
                                                         "--window", window]
    return argv


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text())
    if plan.get("schema") != PLAN_SCHEMA or not re.fullmatch(r"vllm_[a-z0-9_]+", plan.get("family", "")):
        raise ValueError("not an upstream-capture plan")
    ids = [window["id"] for window in plan["windows"]]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"[a-z0-9-]+", i) for i in ids):
        raise ValueError("window ids must be unique lowercase slugs")
    if not ids or not plan["probes"]:
        raise ValueError("a plan needs at least one window and one probe")
    # probe ids name the tap files: a duplicate would overwrite another probe's capture (review #1491 I2)
    probe_ids = [probe["id"] for probe in plan["probes"]]
    if len(set(probe_ids)) != len(probe_ids) or not all(re.fullmatch(r"[a-z0-9-]+", i) for i in probe_ids):
        raise ValueError("probe ids must be unique lowercase slugs")
    return plan


def stage(plan_path: Path, plan: dict, out: Path, inputs) -> dict:
    """Copy the plan, the driver sources and the probe inputs into the capture directory."""
    out.mkdir(parents=True, exist_ok=True)
    driver = out / "driver"
    driver.mkdir(exist_ok=True)
    staged = {}
    for name in (*DRIVER_FILES, plan["family"] + ".py"):
        shutil.copyfile(HERE / name, driver / name)
        staged[f"driver/{name}"] = hashlib.sha256((driver / name).read_bytes()).hexdigest()
    shutil.copyfile(plan_path, out / "plan.json")
    staged["plan.json"] = hashlib.sha256((out / "plan.json").read_bytes()).hexdigest()
    for item in inputs:
        source, _, name = item.rpartition(":")
        if not source or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
            raise ValueError(f"--input takes SOURCE:NAME with a plain file name, got {item!r}")
        (out / "input").mkdir(exist_ok=True)
        shutil.copyfile(source, out / "input" / name)
        staged[f"input/{name}"] = hashlib.sha256((out / "input" / name).read_bytes()).hexdigest()
    return staged


def earlier_invocations(path: Path) -> list:
    """Earlier launches into the same capture directory (a resumed or repeated capture), oldest first, each
    with the plan and driver hashes it staged: launch.json is the whole history, not the last call."""
    if not path.exists():
        return []
    previous = json.loads(path.read_text())
    return previous.pop("earlier", []) + [previous]


def image_present(image: str) -> dict:
    """The local image must already carry the pinned digest; this launcher never pulls."""
    result = subprocess.run(["docker", "image", "inspect", "--format", "{{json .RepoDigests}} {{.Id}}", image],
                            capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"pinned image is not present locally: {image}\n{result.stderr.strip()}")
    digests, _, image_id = result.stdout.strip().rpartition(" ")
    if image not in json.loads(digests):
        raise SystemExit(f"local image does not carry the pinned digest: {digests}")
    return {"image": image, "id": image_id}


def run_container(argv: list[str], log) -> int:
    """Run one container; a signal to this launcher (job stop, max-run) stops the container too, since
    the container belongs to the docker daemon and would otherwise outlive the launcher."""
    name = argv[argv.index("--name") + 1]
    process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def stop(signum, frame):
        subprocess.run(["docker", "stop", "--time", "20", name], capture_output=True)
        raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        return process.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if process.poll() is None:
            subprocess.run(["docker", "stop", "--time", "20", name], capture_output=True)
            process.wait()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True,
                        help="snapshot directory (HF cache snapshots/<revision>); its files are bound one by one")
    parser.add_argument("--image", required=True, help="REPOSITORY@sha256:DIGEST")
    parser.add_argument("--windows", default="all", help="comma-separated window ids, in plan order (default all)")
    parser.add_argument("--input", action="append", default=[], metavar="SOURCE:NAME",
                        help="copy a probe input file to <out>/input/NAME (repeatable)")
    parser.add_argument("--gpu", default="nvidia.com/gpu=all", help="CDI device for the container")
    parser.add_argument("--resume", action="store_true",
                        help="skip windows that already have a manifest (the plan, driver and inputs are staged "
                             "again; launch.json keeps every invocation with the hashes it staged)")
    parser.add_argument("--print", action="store_true", help="print the docker commands and stop")
    a = parser.parse_args(argv)

    plan = load_plan(a.plan)
    chosen = [w["id"] for w in plan["windows"]] if a.windows == "all" else a.windows.split(",")
    unknown = set(chosen) - {w["id"] for w in plan["windows"]}
    if unknown:
        raise SystemExit(f"unknown windows: {sorted(unknown)}")
    if a.snapshot.resolve().name != plan["model"]["revision"]:
        raise SystemExit(f"snapshot directory is not revision {plan['model']['revision']}")
    if plan.get("image") and a.image != plan["image"]:      # the plan's pin wins (review #1491 I5)
        raise SystemExit(f"--image {a.image!r} does not match plan image {plan['image']!r}")
    model_files = snapshot_files(a.snapshot)
    staged = stage(a.plan, plan, a.out, a.input)
    out = a.out.resolve()
    commands = {window: docker_argv(image=a.image, out=out, model_files=model_files, window=window,
                                    name=f"upstream-capture-{os.getpid()}-{window}", uid=os.getuid(),
                                    gid=os.getgid(), gpu=a.gpu) for window in chosen}
    if a.print:
        for command in commands.values():
            print(" ".join(command))
        return 0
    record = {"schema": "cuteafd.upstream-capture.launch.v1", "host": socket.gethostname(), "uid": os.getuid(),
              "image": image_present(a.image), "staged": staged, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "runs": [], "earlier": earlier_invocations(out / "launch.json")}
    for window in [w["id"] for w in plan["windows"] if w["id"] in chosen]:
        manifest = out / "windows" / f"{window}.json"
        if a.resume and manifest.exists():
            print(f"window {window}: manifest exists, skipped", flush=True)
            continue
        tick = time.monotonic()
        with open(out / f"log-{window}.txt", "w") as log:
            code = run_container(commands[window], log)
        record["runs"].append({"window": window, "argv": commands[window], "exit": code,
                               "seconds": round(time.monotonic() - tick, 1)})
        (out / "launch.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        print(f"window {window}: exit {code} in {record['runs'][-1]['seconds']} s", flush=True)
        if code or not manifest.exists():
            print(f"window {window} failed; see {out}/log-{window}.txt", file=sys.stderr, flush=True)
            return code or 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
