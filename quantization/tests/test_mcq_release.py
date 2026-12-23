"""``mcq release`` against a fake Hub and a fake ``nest``: every step resumes after a crash, nothing is uploaded or
imported twice, and nothing is removed while any check fails."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import cli, hub_lfs, hub_requirements, mc_postpublish as post, publish, release

pytestmark = pytest.mark.skipif(importlib.metadata.version("huggingface_hub") != hub_requirements.HUB_VERSION,
                                reason="needs the pinned huggingface_hub (gate venv)")

REPO = "org/model-K3.25-MC"
NAME, OTHER = "Model-FITQp-K3-4M3P25-MC", "Model-FITQp-K3-3P5M3P25-MC"
ATTRIBUTES = b"*.safetensors filter=lfs diff=lfs merge=lfs -text\n"
CARD = """---
library_name: cuteafd
license: mit
base_model: org/Model-BF16
tags:
- exl3
- fitq
- mixture-of-experts
---

# Model FITQp K3.25 MC
"""

FAKE_NEST = r'''
import json, os, shutil, sys
from pathlib import Path
hub, state = Path(os.environ["FAKE_NEST_HUB"]), Path(os.environ["FAKE_NEST_STATE"])
args = sys.argv[1:]
log = json.loads(state.read_text()) if state.exists() else dict(imports=[], waits=[])
def save():
    state.write_text(json.dumps(log))
if args[:2] == ["hf", "import"]:
    assert "--offline" in args and "--no-copy" in args
    source = Path(args[2])
    target = hub / source.name
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if relative.parts[:2] == ("refs", "keep") and os.environ.get("FAKE_NEST_DROP_KEEP"):
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            destination.symlink_to(os.readlink(path))
        elif path.is_file():
            shutil.copyfile(path, destination)      # separate objects, as on maxq
    log["imports"].append(str(source))
    save()
    print(json.dumps(dict(job=len(log["imports"]))))
elif args[0] == "jobs":
    if os.environ.get("FAKE_NEST_FAIL_WAIT"):
        sys.exit("killed while waiting")
    log["waits"].append(int(args[1]))
    save()
    print(json.dumps(dict(job=dict(finished=True, cancelled=False, error=None),
                          **{"import": dict(copied_bytes=0, errors=[], cancelled=False)})))
elif args[:2] == ["--json", "ls"]:
    path = Path(args[2])
    sealed = path.name != os.environ.get("FAKE_NEST_UNSEALED")
    print(json.dumps(dict(entries=[dict(kind="regular", name=path.name, sealed=sealed, hosts=["testhost"],
                                        size=path.stat().st_size, writing_on=os.environ.get("FAKE_NEST_WRITING"))])))
else:
    sys.exit("fake nest: unexpected " + " ".join(args))
'''


def _run_fake_nest(args, env):
    """In-process equivalent of ``FAKE_NEST`` so unit tests avoid spawning 1000+ Python subprocesses."""
    hub, state = Path(env["FAKE_NEST_HUB"]), Path(env["FAKE_NEST_STATE"])
    log = json.loads(state.read_text()) if state.exists() else dict(imports=[], waits=[])

    def save():
        state.write_text(json.dumps(log))

    if args[:2] == ["hf", "import"]:
        assert "--offline" in args and "--no-copy" in args
        source = Path(args[2])
        target = hub / source.name
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            if relative.parts[:2] == ("refs", "keep") and env.get("FAKE_NEST_DROP_KEEP"):
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                destination.symlink_to(os.readlink(path))
            elif path.is_file():
                shutil.copyfile(path, destination)
        log["imports"].append(str(source))
        save()
        return 0, json.dumps(dict(job=len(log["imports"]))) + "\n", ""
    if args[0] == "jobs":
        if env.get("FAKE_NEST_FAIL_WAIT"):
            return 1, "", "killed while waiting\n"
        log["waits"].append(int(args[1]))
        save()
        return 0, json.dumps(dict(job=dict(finished=True, cancelled=False, error=None),
                                  **{"import": dict(copied_bytes=0, errors=[], cancelled=False)})) + "\n", ""
    if args[:2] == ["--json", "ls"]:
        path = Path(args[2])
        sealed = path.name != env.get("FAKE_NEST_UNSEALED")
        return 0, json.dumps(dict(entries=[dict(kind="regular", name=path.name, sealed=sealed, hosts=["testhost"],
                                                size=path.stat().st_size, writing_on=env.get("FAKE_NEST_WRITING"))])) + "\n", ""
    return 1, "", "fake nest: unexpected " + " ".join(args) + "\n"


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class FakeHub:
    """The HfApi calls publish and the token-free audit make; the Hub adds its own attributes file on creation."""

    def __init__(self):
        self.private, self.tree, self.head, self.adds, self.fail_at, self.commits = None, {}, "0" * 40, [], None, 0

    def create_repo(self, repo, repo_type, exist_ok, private):
        if self.private is None:
            self.private = private
            self.tree[".gitattributes"] = dict(bytes=len(ATTRIBUTES), git=blob(ATTRIBUTES), lfs=None)

    def repo_info(self, repo, **kwargs):
        return SimpleNamespace(sha=self.head, private=self.private)

    def list_repo_tree(self, repo, revision=None, **kwargs):
        from huggingface_hub.hf_api import RepoFile
        return [RepoFile(path=n, size=r["bytes"], oid=r["git"],
                         lfs=dict(oid=r["lfs"], size=r["bytes"], pointerSize=130) if r["lfs"] else None)
                for n, r in self.tree.items()]

    def create_commit(self, repo, operations, *, parent_commit, num_threads, **kwargs):
        assert parent_commit == self.head
        if self.fail_at is not None and self.commits == self.fail_at:
            raise OSError("connection reset during the batch")
        for op in operations:
            data = Path(op.path_or_fileobj).read_bytes()
            lfs = hashlib.sha256(data).hexdigest() if op.path_in_repo.endswith(".safetensors") else None
            self.tree[op.path_in_repo] = dict(bytes=len(data), git=blob(data), lfs=lfs)
            self.adds.append(op.path_in_repo)
        self.commits += 1
        self.head = f"{self.commits:040x}"
        return SimpleNamespace(oid=self.head)


class Crash(BaseException):
    """The process dies here (BaseException: nothing in the code under test catches it)."""


def fake_tools(tmp_path, monkeypatch):
    """The fake ``nest`` (a shell wrapper, dispatched in process) and its SparkNest hub."""
    bin_dir, hub = tmp_path / "bin", tmp_path / "sparknest/hub"
    bin_dir.mkdir()
    hub.mkdir(parents=True)
    script = bin_dir / "fake_nest.py"
    script.write_text(FAKE_NEST)
    nest = bin_dir / "nest"
    nest.write_text(f"#!/bin/sh\nexec {sys.executable} -I {script} \"$@\"\n")
    nest.chmod(0o755)
    monkeypatch.setenv("FAKE_NEST_HUB", str(hub))
    monkeypatch.setenv("FAKE_NEST_STATE", str(tmp_path / "fake-nest.json"))
    real_subprocess_run = subprocess.run

    def dispatch_subprocess(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and command and str(command[0]) == str(nest):
            env = kwargs.get("env") or os.environ
            rc, out, err = _run_fake_nest([str(part) for part in command[1:]], env)
            if kwargs.get("check") and rc != 0:
                raise subprocess.CalledProcessError(rc, command, output=out, stderr=err)
            return subprocess.CompletedProcess(command, rc, stdout=out, stderr=err)
        return real_subprocess_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", dispatch_subprocess)
    return nest, hub, real_subprocess_run


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(post, "current_jobs", lambda: [])
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    scratch = tmp_path / "Developer/cuteafd/peerswarm.state/work/scratch/run1"
    output, root = scratch / "output", scratch / "run"
    package, other = output / NAME, output / OTHER
    for directory in (package, other, root / "journal/edge", root / f"packages/{OTHER}", root / "heldout/layer-00"):
        directory.mkdir(parents=True)
    (package / "config.json").write_text('{"model_type": "x"}\n')
    (package / "cuteafd-mc.json").write_text('{"schema": "cuteafd-mc-v1"}\n')
    (package / "LICENSE").write_text("MIT\n")
    (package / "per-module-errors.csv").write_text("module,error\nlayers.0,0.01\n")
    for i in range(5):
        (package / f"experts-{i:05d}-of-00005.safetensors").write_bytes(bytes([i + 1]) * (1000 + i))
    (other / "experts-00000-of-00001.safetensors").write_bytes(b"unpublished sibling")
    (root / "journal/edge/boundary.bin").write_bytes(b"\0" * 4096)
    (root / "journal/events.jsonl").write_text('{"event": "sealed"}\n')
    (root / "heldout/layer-00/rows.bin").write_bytes(b"\1" * 512)
    (root / "probe.json").write_text("{}\n")
    (root / f"packages/{OTHER}/verification.json").write_text('{"status": "loader-pending"}\n')
    packages = {name: dict(output=str(output / name), receipts=str(root / "packages" / name), repo="org/" + name,
                           status="complete") for name in (NAME, OTHER)}
    (root / "run.json").write_text(json.dumps(dict(status="complete", output=str(output), packages=packages)))
    kit = tmp_path / "Developer/cuteafd/peerswarm.state/work/data/kit"     # the container verify sees work/
    kit.mkdir(parents=True)
    (kit / "README.md").write_text(CARD)
    (kit / "recipe.toml").write_text('output = "%s"\n[numerics]\nhost_class = "rtx"\n' % output)
    nest, hub, real_subprocess_run = fake_tools(tmp_path, monkeypatch)
    verifies = []

    def run_verify(subject):
        verifies.append(subject.name)
        report = dict(status="loader-pending", loader="not run", output=str(subject.output), heldout=[{"ok": 1}],
                      package={"ok": 1}, golden_decode=[{"ok": 1}],
                      inventory=publish.inventory(subject.output, subject.baseline))
        subject.receipts.mkdir(parents=True, exist_ok=True)
        (subject.receipts / "verification.json").write_text(json.dumps(report))

    hub_api = FakeHub()
    ns = SimpleNamespace(tmp=tmp_path, scratch=scratch, output=output, root=root, package=package, other=other,
                         card=kit / "README.md", recipe=kit / "recipe.toml", nest=str(nest), hub=hub, api=hub_api,
                         verifies=verifies, run_verify=run_verify,
                         use_real_nest=lambda: monkeypatch.setattr(subprocess, "run", real_subprocess_run),
                         record=tmp_path / f"Developer/cuteafd/peerswarm.state/work/data/mcq-releases/{NAME}")

    def make(**changes):
        arguments = dict(discard=[OTHER], api=ns.api, fetch=lambda repo, revision: ATTRIBUTES,
                         run_verify=ns.run_verify, nest=ns.nest, hub=ns.hub,
                         options=hub_lfs.UploadOptions(workers=4, batch_files=3))
        arguments.update(changes)
        return release.Release(ns.recipe, ns.root, NAME, REPO, ns.card, **arguments)

    ns.make = make
    ns.nest_log = lambda: json.loads((tmp_path / "fake-nest.json").read_text())
    ns.files = sorted(path.name for path in package.iterdir()) + ["README.md"]
    return ns


def stage_dir(world):
    return world.root / f"packages/{NAME}/stage"


def assert_released(world):
    record = json.loads((world.record / "release.json").read_text())
    assert record["status"] == "released"
    assert [(row["kind"], row["status"]) for row in record["removals"]] == [
        ("package", "removed"), ("stage", "removed"), ("discarded", "removed"), ("run-root", "removed"),
        ("empty-dir", "removed")]
    assert not world.scratch.joinpath("output").exists() and not world.root.exists()
    assert sorted(path.name for path in world.scratch.iterdir()) == []
    # Published once, imported once, verified once; SparkNest holds the package and the keep pin.
    assert sorted(world.api.adds) == sorted(world.files)
    assert len(world.nest_log()["imports"]) == 1 and world.verifies == [NAME]
    repo = world.hub / "models--org--model-K3.25-MC"
    commit = (repo / "refs/main").read_text()
    assert (repo / "refs" / post.keep_ref(commit)).read_text() == commit
    snapshot = repo / "snapshots" / commit
    assert sorted(p.name for p in snapshot.iterdir()) == sorted([*world.files, ".gitattributes"])
    # The evidence outlives the run root.
    evidence = world.record / "evidence"
    assert (evidence / "package/per-module-errors.csv").is_file() and (evidence / "card/README.md").is_file()
    for name in ("run.json", "probe.json", "journal/events.jsonl", f"packages/{NAME}/publish-receipt.json",
                 f"packages/{NAME}/postpublish/verify-receipt.json", f"packages/{OTHER}/verification.json"):
        assert (evidence / "run" / name).is_file(), name
    assert not (evidence / f"run/packages/{NAME}/stage").exists()
    return record


def test_one_command_takes_a_finished_package_to_a_released_one(world):
    world.use_real_nest()      # keep one full end-to-end test invoking the real nest shell wrapper subprocess
    result = world.make().run()
    assert result["status"] == "released" and result["kept"] == []
    record = assert_released(world)
    assert set(record["steps"]) == set(release.STEPS)
    assert world.api.private is False
    # A rerun after the release changes nothing and runs nothing.
    world.make(api=None, run_verify=lambda subject: pytest.fail("verify ran again")).run()
    assert world.make().dry_run()["status"] == "dry-run: released"


def test_dry_run_prints_the_plan_and_changes_nothing(world):
    def snapshot():
        return sorted((str(p), p.lstat().st_size) for p in world.tmp.rglob("*") if "fake-nest" not in p.name)

    before = snapshot()
    plan = world.make().dry_run()
    assert snapshot() == before and not world.api.adds and world.verifies == []
    assert plan["steps"]["card"].startswith("pending") and plan["steps"]["hub"] == "after an earlier step"
    assert [(row["kind"], row["path"]) for row in plan["removals"]] == [
        ("package", str(world.package)), ("discarded", str(world.other)), ("run-root", str(world.root)),
        ("empty-dir", str(world.output))]
    assert plan["removals"][0]["entries"] == 9 and plan["kept"] == []
    assert plan["removals"][-1]["entries"] == plan["removals"][-1]["bytes"] == 0
    assert plan["bytes"] == sum(row["bytes"] for row in plan["removals"][:-1])
    # Once published and imported, the plan names the stage too, with its size.
    with pytest.raises(Crash):
        crash_after(world, "hub")
    plan = world.make().dry_run()
    assert all(state == "done" for state in plan["steps"].values())
    kinds = [(row["kind"], row["path"]) for row in plan["removals"]]
    assert kinds[:2] == [("package", str(world.package)), ("stage", str(stage_dir(world)))]
    assert plan["removals"][1]["entries"] == 2 * (len(world.files) + 1) + 2   # blob and link per file, two refs
    assert plan["last_link_bytes"] > 0 and world.package.exists()


def crash_after(world, step, **changes):
    subject = world.make(**changes)
    original = getattr(subject, "do_" + step)

    def crash():
        original()
        raise Crash(step)

    setattr(subject, "do_" + step, crash)
    subject.run()


@pytest.mark.parametrize("step", release.STEPS)
def test_a_crash_after_any_step_resumes_without_repeating_it(world, step):
    with pytest.raises(Crash):
        crash_after(world, step)
    assert world.package.exists() and world.root.exists()
    world.make().run()
    assert_released(world)


def test_an_interrupted_upload_resumes_without_resending_committed_files(world):
    world.api.fail_at = 1
    with pytest.raises(OSError, match="connection reset"):
        world.make().run()
    sent = list(world.api.adds)
    assert len(sent) == 3
    world.api.fail_at = None
    world.make().run()
    assert world.api.adds[:3] == sent
    assert_released(world)


def test_an_interrupted_stage_is_completed(world, monkeypatch):
    real = Path.symlink_to
    links = []

    def die_on_third(self, target):
        links.append(self)
        if len(links) == 3:
            raise Crash("killed while linking")
        real(self, target)

    monkeypatch.setattr(Path, "symlink_to", die_on_third)
    with pytest.raises(Crash):
        world.make().run()
    assert stage_dir(world).exists() and not (world.root / f"packages/{NAME}/postpublish/stage-receipt.json").exists()
    monkeypatch.setattr(Path, "symlink_to", real)
    world.make().run()
    assert_released(world)


def test_an_import_interrupted_in_its_wait_waits_on_the_same_job(world, monkeypatch):
    monkeypatch.setenv("FAKE_NEST_FAIL_WAIT", "1")
    with pytest.raises(subprocess.CalledProcessError):
        world.make().run()
    assert len(world.nest_log()["imports"]) == 1
    monkeypatch.delenv("FAKE_NEST_FAIL_WAIT")
    world.make().run()
    assert world.nest_log()["waits"] == [1]
    assert_released(world)


@pytest.mark.parametrize("moment", ["before-rename", "after-rename", "during-removal"])
def test_a_crash_while_removing_finishes_only_the_logged_path(world, monkeypatch, moment):
    real_rename, real_rmtree = os.rename, shutil.rmtree
    state = dict(armed=True)

    def rename(source, target):
        if state["armed"] and moment == "before-rename":
            state["armed"] = False
            raise Crash("killed before the rename")
        real_rename(source, target)
        if state["armed"] and moment == "after-rename":
            state["armed"] = False
            raise Crash("killed after the rename")

    def rmtree(path, **options):
        if state["armed"] and moment == "during-removal" and Path(path).name.endswith(".release-removing"):
            state["armed"] = False
            next(p for p in Path(path).rglob("*") if p.is_file()).unlink()
            raise Crash("killed while removing")
        real_rmtree(path, **options)

    monkeypatch.setattr(release.os, "rename", rename)
    monkeypatch.setattr(release.shutil, "rmtree", rmtree)
    with pytest.raises(Crash):
        world.make().run()
    record = json.loads((world.record / "release.json").read_text())
    assert [row["kind"] for row in record["removals"]] == ["package"]
    assert world.root.exists() and stage_dir(world).exists()
    world.make().run()
    assert_released(world)


def test_a_stage_outside_the_run_root_is_found_from_its_receipt(world):
    """As GLM K3.25: baseline and stage beside the run root, made before the release."""
    pub = world.scratch / "pub"
    pub.mkdir()
    with pytest.raises(Crash):
        crash_after(world, "inputs", baseline=pub / f"{NAME}.sha256")
    postpublish = world.root / f"packages/{NAME}/postpublish"
    post.stage(world.package, pub / "stage-K3.25", postpublish / "packet.json", postpublish / "audit.json",
               postpublish / "gitattributes", postpublish / "stage-receipt.json")
    plan = world.make().dry_run()
    assert ("stage", str(pub / "stage-K3.25")) in [(row["kind"], row["path"]) for row in plan["removals"]]
    world.make().run()
    assert not (pub / "stage-K3.25").exists()
    assert sorted(p.name for p in pub.iterdir()) == [f"{NAME}.sha256"]      # not the run's: kept
    assert (world.record / f"evidence/baseline/{NAME}.sha256").is_file()


def test_the_run_root_stays_until_every_package_is_released_or_discarded(world):
    result = world.make(discard=[]).run()
    assert result["status"] == "released" and not world.package.exists() and not stage_dir(world).exists()
    assert world.root.exists() and world.other.exists()
    assert result["kept"] == [dict(path=str(world.root),
                                   reason=f"packages of the run not released or discarded: ['{OTHER}']")]
    # Discarding the sibling later removes the rest.
    world.make().run()
    assert not world.root.exists() and not world.output.exists()


def everything_kept(world):
    assert world.package.is_dir() and world.root.is_dir() and world.other.is_dir()
    record = world.record / "release.json"
    assert not record.exists() or not json.loads(record.read_text())["removals"]


def damage_hub_blob(world):
    repo = world.hub / "models--org--model-K3.25-MC"
    snapshot = repo / "snapshots" / (repo / "refs/main").read_text()
    target = (snapshot / "experts-00002-of-00005.safetensors").resolve()
    target.write_bytes(b"\0" * target.stat().st_size)


@pytest.mark.parametrize("failure", ["keep-ref", "unsealed", "writing", "hub-bytes", "package-file-added",
                                     "package-dir-added", "package-symlink", "stage-foreign", "active-job",
                                     "card-other", "card-front-matter", "packet-repo", "mount-point", "trash-taken",
                                     "outside-scratch"])
def test_nothing_is_removed_when_any_check_fails(world, monkeypatch, failure):
    if failure == "keep-ref":
        monkeypatch.setenv("FAKE_NEST_DROP_KEEP", "1")
    elif failure == "unsealed":
        monkeypatch.setenv("FAKE_NEST_UNSEALED", hashlib.sha256((world.package / "experts-00001-of-00005.safetensors")
                                                                .read_bytes()).hexdigest())
    elif failure == "writing":
        monkeypatch.setenv("FAKE_NEST_WRITING", "testhost")
    elif failure == "mount-point":
        monkeypatch.setattr(release, "mount_points", lambda: [Path("/"), world.root / "journal"])
    elif failure == "trash-taken":
        (world.output / f".{NAME}.release-removing").mkdir()
    elif failure == "outside-scratch":
        monkeypatch.setattr(release, "scratch_root", lambda: world.tmp / "elsewhere")
    elif failure == "card-other":
        (world.package / "README.md").write_text(CARD + "\nanother text\n")
    elif failure == "card-front-matter":
        world.card.write_text(CARD.replace("- mixture-of-experts\n", ""))
    elif failure in ("hub-bytes", "package-file-added", "package-dir-added", "package-symlink", "stage-foreign",
                     "active-job", "packet-repo"):
        with pytest.raises(Crash):
            crash_after(world, "hub")
        if failure == "hub-bytes":
            damage_hub_blob(world)
        elif failure == "package-file-added":
            (world.package / "notes.txt").write_text("written after the release was published")
        elif failure == "package-dir-added":
            (world.package / "empty").mkdir()
        elif failure == "package-symlink":
            weight = world.package / "experts-00001-of-00005.safetensors"
            weight.unlink()
            weight.symlink_to(world.other / "experts-00000-of-00001.safetensors")
        elif failure == "packet-repo":
            packet = world.root / f"packages/{NAME}/postpublish/packet.json"
            packet.write_text(packet.read_text().replace(REPO, "org/another"))
        elif failure == "stage-foreign":
            (stage_dir(world) / "stray.bin").write_bytes(b"x")
        else:
            monkeypatch.setattr(post, "current_jobs", lambda: [dict(
                id=7, status="running", unit_name="other.service", command=f"reader {world.scratch}/run")])
    reasons = {"keep-ref": "keep", "unsealed": "not one sealed file", "writing": "not one sealed file",
               "hub-bytes": "differs", "package-file-added": "other files than the (package|publication)",
               "package-dir-added": "empty directory", "package-symlink": "regular files", "stage-foreign":
               "did not create", "active-job": "active job", "card-other": "another README", "card-front-matter":
               "front matter", "packet-repo": "packet|another publication", "mount-point": "mount point",
               "trash-taken": "removal name is taken", "outside-scratch": "not a path this run owns"}
    with pytest.raises(ValueError, match=reasons[failure]):
        world.make().run()
    assert world.package.is_dir() and world.root.is_dir() and world.other.is_dir()
    record = world.record / "release.json"
    assert not record.exists() or all(row["status"] == "planned" for row in json.loads(record.read_text())["removals"])


def test_the_license_file_keeps_the_source_name(world):
    (world.package / "LICENSE").rename(world.package / "LICENSE.md")    # NemoChonk's source names it so
    world.files = sorted(path.name for path in world.package.iterdir()) + ["README.md"]
    assert world.make().run()["status"] == "released"
    assert_released(world)


@pytest.mark.parametrize("license", ["absent", "empty", "symlink", "partial", "readme-symlink"])
def test_a_package_without_a_published_license_file_is_refused(world, license):
    path = world.package / "LICENSE"
    if license == "absent":
        path.unlink()
    elif license == "empty":
        path.write_bytes(b"")
    elif license == "symlink":
        path.unlink()
        path.symlink_to(world.tmp / "kit-license")
        (world.tmp / "kit-license").write_text("MIT\n")
    elif license == "partial":
        path.rename(world.package / "LICENSE.partial")                  # never uploaded
    else:
        (world.package / "README.md").symlink_to(world.card)
    with pytest.raises(ValueError, match="license file|regular files|symlink"):
        world.make().run()
    everything_kept(world)
    assert not world.api.adds


def test_a_job_holding_the_gpu_lock_stops_after_verify_and_one_without_it_does_the_rest(world, monkeypatch):
    monkeypatch.setenv("PEERSWARM_REMOTE_HOST", "maxq")
    monkeypatch.setenv("PEERSWARM_LOCKS_HELD", "maxq")
    result = world.make().run()
    assert result["status"] == "verified" and "without locks" in result["next"]
    assert world.verifies == [NAME] and not world.api.adds and world.package.exists()
    plan = world.make().dry_run()
    assert plan["steps"]["verify"] == "done" and plan["verify_locks"] == dict(host="maxq", locks=["maxq"], held=["maxq"])
    monkeypatch.delenv("PEERSWARM_LOCKS_HELD")
    world.make().run()
    assert_released(world)


def test_a_cleanup_resumed_under_the_gpu_lock_stops(world, monkeypatch):
    real_rename = os.rename

    def rename(source, target):
        if str(target).endswith(".release-removing"):
            raise Crash("killed before the rename")
        real_rename(source, target)

    monkeypatch.setattr(release.os, "rename", rename)
    with pytest.raises(Crash):
        world.make().run()
    monkeypatch.setattr(release.os, "rename", real_rename)          # only the crash; the fixture's home stays private
    monkeypatch.setenv("PEERSWARM_REMOTE_HOST", "maxq")
    monkeypatch.setenv("PEERSWARM_LOCKS_HELD", "maxq")
    assert world.make().run()["status"] == "verified" and world.package.exists()


@pytest.mark.parametrize("tamper", ["schema", "outside", "sibling", "trash-name", "empty-dir-renamed", "kind"])
def test_a_tampered_record_is_refused_and_removes_nothing(world, tamper):
    with pytest.raises(Crash):
        crash_after(world, "hub")
    path = world.record / "release.json"
    record = json.loads(path.read_text())
    victim = world.scratch / "keep-me"
    victim.mkdir()
    row = dict(kind="package", path=str(world.package), trash=str(world.output / f".{NAME}.release-removing"),
               status="renamed", entries=0, bytes=0)
    if tamper == "schema":
        record["schema"] = "another"
    elif tamper == "outside":
        row.update(path=str(world.tmp / "elsewhere"), trash=str(world.tmp / ".elsewhere.release-removing"))
    elif tamper == "sibling":
        row.update(kind="discarded", path=str(victim), trash=str(world.scratch / ".keep-me.release-removing"))
    elif tamper == "trash-name":
        row.update(trash=str(victim))
    elif tamper == "empty-dir-renamed":
        row.update(kind="empty-dir", path=str(world.output), trash=str(victim))
    else:
        row.update(kind="anything")
    record["removals"] = [] if tamper == "schema" else [row]
    path.write_text(json.dumps(record))
    with pytest.raises(release.Refused, match="another release" if tamper == "schema" else "does not plan"):
        world.make().run()
    assert victim.is_dir() and world.package.is_dir() and world.root.is_dir() and world.other.is_dir()


def test_a_resume_with_another_baseline_or_one_inside_the_package_is_refused(world):
    with pytest.raises(Crash):
        crash_after(world, "baseline")
    with pytest.raises(release.Refused, match="not the baseline of this release"):
        world.make(baseline=world.scratch / "other.sha256")
    world.record.joinpath("release.json").unlink()
    with pytest.raises(release.Refused, match="inside the package"):
        world.make(baseline=world.package / "inside.sha256")


@pytest.mark.parametrize("other", ["another-root", "output-still-there"])
def test_another_release_of_the_sibling_counts_only_from_this_run_root_with_its_output_gone(world, other):
    record = dict(schema=release.SCHEMA, status="released", package=OTHER, root=str(world.root), output=str(world.other))
    if other == "another-root":
        record["root"] = str(world.tmp / "an-earlier-run")
        shutil.rmtree(world.other)
    path = release.records_root() / OTHER / "release.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record))
    result = world.make(discard=[]).run()
    assert result["status"] == "released" and world.root.exists() and result["kept"][0]["path"] == str(world.root)


def test_discarding_later_proves_the_publication_again(world):
    world.make(discard=[]).run()
    assert world.root.exists() and world.other.exists()
    damage_hub_blob(world)
    with pytest.raises(ValueError, match="differs"):
        world.make().run()
    assert world.root.exists() and world.other.exists()


def test_the_output_directory_and_what_else_it_holds_stay(world):
    keep = world.output / "notes"
    keep.mkdir()
    (keep / "readme.txt").write_text("not the run's")
    assert world.make().run()["status"] == "released"
    assert (keep / "readme.txt").read_text() == "not the run's" and not world.package.exists()


def test_the_record_keeps_no_stage_of_any_package(world):
    sibling_stage = world.root / f"packages/{OTHER}/stage/blobs"
    sibling_stage.mkdir(parents=True)
    (sibling_stage / ("b" * 64)).write_bytes(b"a large blob")
    world.make().run()
    evidence = world.record / "evidence/run/packages"
    assert (evidence / OTHER / "verification.json").is_file() and not (evidence / OTHER / "stage").exists()
    assert not (evidence / NAME / "stage").exists()


def test_the_card_tags_may_be_indented():
    keys = release.front_matter("---\nlibrary_name: cuteafd\ntags:\n  - exl3\n  - mixture-of-experts\n---\n")
    assert keys["tags"] == ["exl3", "mixture-of-experts"]


def test_discard_must_name_another_package_of_the_run(world):
    for names in ([NAME], ["Not-In-The-Run"]):
        with pytest.raises(release.Refused, match="--discard"):
            world.make(discard=names)


def test_a_removal_holds_the_package_fence(world, monkeypatch):
    real_rename = os.rename
    seen = []

    def rename(source, target):
        if Path(source) == world.package:
            with pytest.raises(ValueError, match="MCQ package directory busy"):
                publish.publish(world.package, REPO, None, world.root)
            seen.append(source)
        real_rename(source, target)

    monkeypatch.setattr(release.os, "rename", rename)
    world.make().run()
    assert seen == [world.package]


def test_cli_release_reads_its_arguments_and_refuses_small_batches(world, monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(release, "Release", lambda *a, **k: seen.update(args=a, **k) or SimpleNamespace(
        dry_run=lambda: dict(status="dry-run"), run=lambda: dict(status="released")))
    cli.main(["release", "--recipe", str(world.recipe), "--root", str(world.root), "--package", NAME, "--repo",
              REPO, "--card", str(world.card), "--discard", OTHER, "--dry-run"])
    assert json.loads(capsys.readouterr().out) == dict(status="dry-run")
    assert seen["discard"] == [OTHER] and seen["options"].workers == 16 and seen["options"].batch_files == 48
    with pytest.raises(ValueError, match="32 to 64"):
        cli.main(["release", "--recipe", str(world.recipe), "--root", str(world.root), "--package", NAME,
                  "--repo", REPO, "--card", str(world.card), "--upload-batch-files", "8"])
    with pytest.raises(SystemExit):
        cli.main(["release", "--recipe", str(world.recipe), "--root", str(world.root), "--repo", REPO])


def test_the_container_verify_needs_the_job_to_hold_the_host_gpu_lock(world, monkeypatch):
    monkeypatch.setattr(release.subprocess, "run", lambda *a, **k: pytest.fail("ran without the lock"))
    monkeypatch.delenv("PEERSWARM_REMOTE_HOST", raising=False)
    monkeypatch.setattr(release.socket, "gethostname", lambda: "oliver")          # maxq's WSL name
    with pytest.raises(release.Refused, match="--locks maxq "):
        release.container_verify(world.make())
    monkeypatch.setenv("PEERSWARM_REMOTE_HOST", "kakapo")
    monkeypatch.setenv("PEERSWARM_LOCKS_HELD", "kakapo")
    with pytest.raises(release.Refused, match="kakapo,kakapo-gpu --exclusive"):
        release.container_verify(world.make())
    monkeypatch.setenv("PEERSWARM_REMOTE_HOST", "raptor")
    with pytest.raises(release.Refused, match="not on raptor"):
        release.container_verify(world.make())


def test_the_container_verify_runs_under_the_held_lock_and_stops_its_container(world, monkeypatch):
    calls = []
    monkeypatch.setenv("PEERSWARM_REMOTE_HOST", "maxq")
    monkeypatch.setenv("PEERSWARM_LOCKS_HELD", "maxq")
    monkeypatch.setenv("PEERSWARM_JOB_ID", "42")

    def run(command, **kwargs):
        calls.append((command, kwargs.get("env", {}), kwargs.get("timeout")))
        return SimpleNamespace(stdout="f" * 40 + "\n", returncode=0)

    monkeypatch.setattr(release.subprocess, "run", run)
    subject = world.make()
    release.container_verify(subject)
    command, env, timeout = calls[1]
    assert command[0].endswith("scripts/build/cuteafd-dev.sh") and command[1:4] == ["dev", "--", "bash"]
    assert timeout == release.VERIFY_MAX_RUN
    script = command[-1]
    for needle in ("NVIDIA_TF32_OVERRIDE=0", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0", "TORCH_CUDA_ARCH_LIST=12.0",
                   f"--codebook {NAME}", f"--baseline {subject.baseline}", "pypcre==0.6.6 logbar==0.4.16",
                   "pypcre-0.6.6.dist-info", "logbar-0.4.16.dist-info",
                   "third_party/transformers/src", "MCQ_TOOL_COMMIT=" + "f" * 40):
        assert needle in script, needle
    assert env["CUTEAFD_DEV_CONTAINER_NAME"] == "mcq-release-42-verify" and env["CUTEAFD_DEV_MEMORY"] == "60g"
    assert env["PEERSWARM_ROOT"] == str(world.tmp / "Developer/cuteafd")
    assert calls[-1][0] == ["docker", "stop", "-t", "30", "mcq-release-42-verify"]
    # Every path the container reads is under peerswarm.state/work, which it mounts at its own path.
    calls.clear()
    outside = world.tmp / "recipe.toml"
    outside.write_text(world.recipe.read_text())
    with pytest.raises(release.Refused, match="outside it"):
        release.container_verify(release.Release(outside, world.root, NAME, REPO, world.card, discard=[OTHER]))
    assert calls == []


# ---- FITQ 2.0 packages (#1065): the run's verify-fitq2 report is the verification, and the run lives under
# work/data/<YYYY>/<MM>/<DD>/<run>, where only out/ and the stage go and the run root stays.

F2REPO, F2NAME, F2OTHER = "org/Model-FITQ2-3bpw", "Model-FITQ2-3bpw", "Model-FITQ2-K3.5"
F2SOURCE = dict(repo="org/Model-BF16", revision="0123456789abcdef0123456789abcdef01234567")
F2CARD = """---
library_name: cuteafd
license: apache-2.0
base_model: org/Model-BF16
base_model_relation: quantized
tags:
- fitq
- fitq2
- quantized
- mixture-of-experts
---

# Model FITQ2 3bpw

Built for cuteafd. **Loading it needs CuteAFD's FITQ 2.0 loader.**

**Engine fidelity is not measured yet.** This card makes no quality claim.
"""
F2RUN = "Developer/cuteafd/peerswarm.state/work/data/2026/12/20/fitq2-run-test"


def fitq2_package(package, weights="ab" * 32):
    """A FITQ 2.0 package as release reads it: addendum, manifest shards (with each file's sha256), index, weights."""
    package.mkdir(parents=True)
    (package / "config.json").write_text('{"model_type": "qwen4_moe"}\n')
    (package / "LICENSE").write_text("Apache 2.0\n")
    (package / "per-module-errors.csv").write_text("module,error\nlayers.0,0.01\n")
    shards, weight_map = [], {}
    for i in range(3):
        file = f"model-{i + 1:05d}-of-00003.safetensors"
        data = bytes([i + 7]) * (2048 + 512 * i)
        (package / file).write_bytes(data)
        shards.append(dict(file=file, bytes=len(data), data_offset=256, sha256=hashlib.sha256(data).hexdigest(),
                           group=("core", "experts", "mtp")[i]))
        weight_map[f"tensor.{i}"] = file
    (package / "fitq_manifest.json").write_text(json.dumps(dict(
        format="FITQ", version=2, tile_order="input_major",
        tensors={"tensor.0": dict(kind="packed", role="core", code="fq6")},
        meta=dict(shards=shards, weights_sha256=weights))))
    (package / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map)))
    (package / "cuteafd.json").write_text(json.dumps(dict(schema="cuteafd-fitq-v1", source=F2SOURCE,
                                                          base=dict(weights_sha256=weights), provenance={})))
    return dict(shards=len(shards), bytes=sum(row["bytes"] for row in shards), weights=weights)


def write_verify_fitq2(package, receipts, facts, **changes):
    """The run's verify-fitq2 report, written after every package file (older mtimes than the report)."""
    old = time.time() - 600
    for path in package.rglob("*"):
        os.utime(path, (old, old))
    report = dict(status="passed", name=package.name, output=str(package), shards=facts["shards"],
                  bytes=facts["bytes"], weights_sha256=facts["weights"], records=3, codes=["fq2p5", "fq3p5", "fq6"],
                  inventory=publish.fitq2_inventory(package))
    report.update(changes)
    receipts.mkdir(parents=True, exist_ok=True)
    (receipts / "verify-fitq2.json").write_text(json.dumps(report))


def build_fitq2_world(tmp_path, monkeypatch, run=F2RUN, root="root", output="out"):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(post, "current_jobs", lambda: [])
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    run_dir = tmp_path / run
    output, root = run_dir / output, run_dir / root
    package, other = output / F2NAME, output / F2OTHER
    facts = {name: fitq2_package(output / name, weights=digit * 64) for name, digit in ((F2NAME, "a"), (F2OTHER, "b"))}
    rows = {}
    for name in (F2NAME, F2OTHER):
        receipts = root / "packages" / name
        write_verify_fitq2(output / name, receipts, facts[name])
        rows[name] = dict(output=str(output / name), receipts=str(receipts), repo="org/" + name, status="complete",
                          kind="fitq2", verify_fitq2="passed", weight_files=facts[name]["shards"],
                          weight_bytes=facts[name]["bytes"], weights_sha256=facts[name]["weights"])
    (root / "journal").mkdir(parents=True)
    (root / "journal/events.jsonl").write_text('{"event": "sealed"}\n')
    (run_dir / "sha256").mkdir()
    (run_dir / "sha256" / f"{F2NAME}.sha256").write_text("export list\n")
    (root / "run.json").write_text(json.dumps(dict(status="complete", output=str(output), packages=rows)))
    kit = run_dir / "kit"
    kit.mkdir()
    (kit / "README.md").write_text(F2CARD)
    (kit / "recipe.toml").write_text('output = "%s"\n[numerics]\nhost_class = "rtx"\n' % output)
    nest, hub, _ = fake_tools(tmp_path, monkeypatch)
    ns = SimpleNamespace(tmp=tmp_path, run=run_dir, output=output, root=root, package=package, other=other,
                         receipts=root / "packages" / F2NAME, facts=facts, card=kit / "README.md",
                         recipe=kit / "recipe.toml", nest=str(nest), hub=hub, api=FakeHub(),
                         record=tmp_path / f"Developer/cuteafd/peerswarm.state/work/data/mcq-releases/{F2NAME}")

    def make(**changes):
        arguments = dict(discard=[F2OTHER], api=ns.api, fetch=lambda repo, revision: ATTRIBUTES,
                         run_verify=lambda subject: pytest.fail("mcq verify started for a FITQ 2.0 package"),
                         nest=ns.nest, hub=ns.hub, options=hub_lfs.UploadOptions(workers=4, batch_files=3))
        arguments.update(changes)
        return release.Release(ns.recipe, ns.root, F2NAME, F2REPO, ns.card, **arguments)

    ns.make = make
    ns.files = sorted(path.name for path in package.iterdir()) + ["README.md"]
    return ns


@pytest.fixture
def fitq2_world(tmp_path, monkeypatch):
    return build_fitq2_world(tmp_path, monkeypatch)


def test_a_fitq2_package_is_released_from_its_verify_fitq2_report_and_its_run_outputs_removed(fitq2_world, monkeypatch):
    w = fitq2_world
    monkeypatch.setenv("PEERSWARM_REMOTE_HOST", "maxq")     # no GPU lock held or needed
    plan = w.make().dry_run()
    assert plan["verify_locks"] == dict(host="maxq", locks=[], held=[], check="verify-fitq2.json")
    assert [(row["kind"], row["path"]) for row in plan["removals"]] == [
        ("package", str(w.package)), ("discarded", str(w.other)), ("empty-dir", str(w.output))]
    assert plan["kept"] == [dict(path=str(w.root), reason="the run root under work/data stays: its receipts, sha256 "
                                                          "lists and logs")]
    result = w.make().run()
    assert result["status"] == "released" and result["kept"][0]["path"] == str(w.root)
    record = json.loads((w.record / "release.json").read_text())
    assert record["fitq2"] is True and set(record["steps"]) == set(release.STEPS)
    assert [(row["kind"], row["status"]) for row in record["removals"]] == [
        ("package", "removed"), ("stage", "removed"), ("discarded", "removed"), ("empty-dir", "removed")]
    receipt = json.loads((w.receipts / "publish-receipt.json").read_text())
    report = w.receipts / "verify-fitq2.json"
    assert receipt["verification"] == dict(status="passed", loader="not run", check="verify-fitq2", report=str(report),
                                           report_sha256=hashlib.sha256(report.read_bytes()).hexdigest())
    assert sorted(w.api.adds) == sorted(w.files) and w.api.private is False
    # out/ is gone; the run root, its receipts, the baseline (sha256 list), the logs and the run's other files stay.
    assert not w.output.exists() and w.root.is_dir()
    for kept in (report, w.receipts / f"{F2NAME}.sha256", w.receipts / "postpublish/verify-receipt.json",
                 w.root / "run.json", w.root / "journal/events.jsonl", w.run / "sha256" / f"{F2NAME}.sha256",
                 w.root / f"packages/{F2OTHER}/verify-fitq2.json"):
        assert kept.is_file(), kept
    assert not (w.receipts / "stage").exists()
    assert (w.record / "evidence/package/cuteafd.json").is_file()
    # A rerun changes nothing.
    assert w.make().run()["status"] == "released"


def corrupt(w, failure):
    """One mismatch between the verify-fitq2 report, the package, run.json and the baseline."""
    report_path = w.receipts / "verify-fitq2.json"
    report = json.loads(report_path.read_text())
    run_path = w.root / "run.json"
    run = json.loads(run_path.read_text())
    row = run["packages"][F2NAME]
    facts = w.facts[F2NAME]
    weight = w.package / "model-00002-of-00003.safetensors"
    if failure == "absent":
        report_path.unlink()
    elif failure == "status":
        write_verify_fitq2(w.package, w.receipts, facts, status="failed")
    elif failure == "name":
        write_verify_fitq2(w.package, w.receipts, facts, name=F2OTHER)
    elif failure == "path":
        write_verify_fitq2(w.package, w.receipts, facts, output=str(w.other))
    elif failure == "unnamed-core":
        # A passed receipt from before the naming change still cannot publish over fq6.
        path = w.package / "fitq_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["tensors"]["tensor.0"]["code"] = "fq5"
        path.write_text(json.dumps(manifest))
        write_verify_fitq2(w.package, w.receipts, facts)
    elif failure == "shard-count":
        write_verify_fitq2(w.package, w.receipts, facts, shards=facts["shards"] + 1)
    elif failure == "weight-bytes":
        write_verify_fitq2(w.package, w.receipts, facts, bytes=facts["bytes"] - 1)
    elif failure == "report-sha":
        write_verify_fitq2(w.package, w.receipts, facts, weights_sha256="c" * 64)
    elif failure in ("run-sha", "run-verify", "run-receipts", "run-files"):
        key, value = dict(zip(("run-sha", "run-verify", "run-receipts", "run-files"),
                              (("weights_sha256", "c" * 64), ("verify_fitq2", "failed"),
                               ("receipts", str(w.root / "packages" / F2OTHER)), ("weight_files", 2))))[failure]
        row[key] = value
        run_path.write_text(json.dumps(run))
    elif failure == "addendum-sha":
        addendum = w.package / "cuteafd.json"
        document = json.loads(addendum.read_text())
        document["base"]["weights_sha256"] = "c" * 64
        addendum.write_text(json.dumps(document))
        write_verify_fitq2(w.package, w.receipts, facts)
    elif failure == "file-size":
        weight.write_bytes(weight.read_bytes() + b"\0")
    elif failure == "restored-old-file":
        config, stat = w.package / "config.json", (w.package / "config.json").stat()
        config.write_text('{"model_type": "qwen4_xxx"}\n')         # same size, its old timestamp kept
        os.utime(config, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert config.stat().st_size == stat.st_size
    elif failure == "file-added":
        (w.package / "notes.txt").write_text("written after verify-fitq2")
    elif failure == "file-missing":
        (w.package / "per-module-errors.csv").unlink()
    elif failure == "no-inventory":
        del report["inventory"]
        report_path.write_text(json.dumps(report))
    elif failure == "inventory-weight-sha":
        report["inventory"]["model-00002-of-00003.safetensors"]["sha256"] = "c" * 64
        report_path.write_text(json.dumps(report))
    elif failure == "baseline-sha":
        data = weight.read_bytes()
        weight.write_bytes(bytes([data[0] ^ 1]) + data[1:])            # same size, other bytes than the manifest's
        write_verify_fitq2(w.package, w.receipts, facts)
    elif failure == "index":
        index = w.package / "model.safetensors.index.json"
        index.write_text(json.dumps(dict(weight_map={"tensor.0": "model-00001-of-00003.safetensors"})))
        write_verify_fitq2(w.package, w.receipts, facts)
    else:
        raise AssertionError(failure)


FITQ2_MISMATCHES = {
    "unnamed-core": "with core fq5",
    "absent": "no report", "status": "status 'failed'", "name": "names the package", "path": "it verified",
    "shard-count": "weight files of", "weight-bytes": "weight files of", "report-sha": "weights_sha256 differs",
    "run-sha": "weights_sha256 differs", "addendum-sha": "weights_sha256 differs", "run-verify": "row for",
    "run-receipts": "row for|names the package", "run-files": "row for", "file-size": "bytes the manifest records",
    "restored-old-file": "changed since it", "file-added": "other files than it verified",
    "file-missing": "other files than it verified", "no-inventory": "no file inventory",
    "inventory-weight-sha": "not the one the manifest records",
    "baseline-sha": "changed since it", "index": "index and the manifest"}


@pytest.mark.parametrize("failure", sorted(FITQ2_MISMATCHES))
def test_a_fitq2_verify_mismatch_fails_closed_before_anything_is_published(fitq2_world, failure):
    w = fitq2_world
    corrupt(w, failure)
    with pytest.raises(release.Refused, match="FITQ 2.0 package's verification") as error:
        w.make().run()
    assert re.search(FITQ2_MISMATCHES[failure], str(error.value)), str(error.value)
    assert not w.api.adds and w.package.is_dir() and w.other.is_dir() and w.root.is_dir()
    assert not (w.receipts / "publish-receipt.json").exists()
    # mcq publish refuses it on its own as well, for the same reason (release reads the receipts run.json names).
    with pytest.raises(ValueError, match="verify-fitq2") as direct:
        publish.require_verified(w.receipts, w.package, w.receipts / f"{F2NAME}.sha256")
    assert re.search(FITQ2_MISMATCHES[failure].replace("|names the package", ""), str(direct.value)), str(direct.value)


def test_a_fitq2_package_changed_after_publication_is_not_removed(fitq2_world):
    w = fitq2_world
    with pytest.raises(Crash):
        crash_after_on(w, "hub")
    (w.package / "notes.txt").write_text("written after the publication")
    with pytest.raises(ValueError, match="other files than"):
        w.make().run()
    assert w.package.is_dir() and w.other.is_dir() and (w.receipts / "stage").is_dir()


def crash_after_on(w, step):
    subject = w.make()
    original = getattr(subject, "do_" + step)

    def crash():
        original()
        raise Crash(step)

    setattr(subject, "do_" + step, crash)
    subject.run()


def test_a_fitq2_run_with_out_inside_the_run_root_is_released_and_cleaned_up(tmp_path, monkeypatch):
    w = build_fitq2_world(tmp_path, monkeypatch, output="root/out")
    plan = w.make().dry_run()
    assert [(row["kind"], row["path"]) for row in plan["removals"]] == [
        ("package", str(w.package)), ("discarded", str(w.other)), ("empty-dir", str(w.output))]
    assert w.make().run()["status"] == "released"
    record = json.loads((w.record / "release.json").read_text())
    assert [(row["kind"], row["status"]) for row in record["removals"]] == [
        ("package", "removed"), ("stage", "removed"), ("discarded", "removed"), ("empty-dir", "removed")]
    assert not w.output.exists() and not (w.receipts / "stage").exists()
    for kept in (w.receipts / "verify-fitq2.json", w.receipts / "publish-receipt.json", w.root / "run.json",
                 w.root / "journal/events.jsonl", w.run / "sha256" / f"{F2NAME}.sha256",
                 w.run / "kit/recipe.toml"):
        assert kept.is_file(), kept


def test_owned_allows_only_out_its_packages_and_the_stage_of_a_nested_layout(tmp_path, monkeypatch):
    w = build_fitq2_world(tmp_path, monkeypatch, output="root/out")
    subject = w.make()
    stage = w.receipts / "stage"
    for path in (w.output, w.package, w.other, stage, release.trash_of(stage), release.trash_of(w.package)):
        subject.owned(path)
    link = w.output / "link"
    link.symlink_to(w.other)
    refused = (w.root, w.run, w.root / "journal", w.root / "packages", w.receipts, w.root / "run.json",
               w.root / "out-old", w.run / "out", w.run / "sha256", release.trash_of(w.output), w.package / "config.json",
               w.package / "out", w.output / "out" / F2NAME, link, w.output / "..")
    for path in refused:
        with pytest.raises(release.Refused, match="not a path this run owns"):
            subject.owned(path)


@pytest.mark.parametrize("layout", [dict(output="root/more/out"), dict(root="more/root", output="more/root/out"),
                                    dict(output="root/output"), dict(output="other/out")])
def test_an_unknown_layout_is_refused_before_anything_is_published(tmp_path, monkeypatch, layout):
    w = build_fitq2_world(tmp_path, monkeypatch, **layout)
    for command in (w.make().dry_run, w.make().run):
        with pytest.raises(release.Refused, match="not a path this run owns"):
            command()
    assert not w.api.adds and not (w.package / "README.md").exists() and not w.record.exists()
    assert w.package.is_dir() and w.other.is_dir() and w.root.is_dir()


def test_a_dry_run_refuses_an_undated_run(tmp_path, monkeypatch):
    w = build_fitq2_world(tmp_path, monkeypatch, run="Developer/cuteafd/peerswarm.state/work/data/fitq2-run-test")
    with pytest.raises(release.Refused, match="not a path this run owns"):
        w.make().dry_run()
    assert not w.api.adds and not w.record.exists() and w.package.is_dir()


@pytest.mark.parametrize("failure", ["active-job", "run-root-row", "outside-out"])
def test_fitq2_cleanup_removes_only_out_and_the_stage_and_nothing_a_job_reads(tmp_path, monkeypatch, failure):
    w = build_fitq2_world(tmp_path, monkeypatch)
    with pytest.raises(Crash):
        crash_after_on(w, "hub")
    if failure == "active-job":
        monkeypatch.setattr(post, "current_jobs", lambda: [dict(
            id=7, status="running", unit_name="other.service", command=f"reader {w.run}/root/journal")])
        reason = "active job"
    elif failure in ("run-root-row", "outside-out"):
        path = w.record / "release.json"
        record = json.loads(path.read_text())
        target = w.root if failure == "run-root-row" else w.run / "sha256"
        kind = "run-root" if failure == "run-root-row" else "package"
        if failure == "outside-out":
            record["output"] = record["run_packages"][F2NAME]["output"] = str(target)
        record["removals"] = [dict(kind=kind, path=str(target), trash=str(release.trash_of(target)), status="planned",
                                   entries=0, bytes=0)]
        path.write_text(json.dumps(record))
        reason = "not a path this run owns|does not name this package"
    with pytest.raises(ValueError, match=reason):
        w.make().run()
    assert w.package.is_dir() and w.other.is_dir() and w.root.is_dir() and (w.run / "sha256").is_dir()


def test_a_package_that_is_not_fitq2_is_still_never_removed_from_work_data(tmp_path, monkeypatch):
    w = build_fitq2_world(tmp_path, monkeypatch)
    (w.package / "cuteafd.json").write_text('{"schema": "cuteafd-mc-v1"}\n')
    w.card.write_text(F2CARD.replace("- fitq\n", "- exl3\n- fitq\n"))

    def run_verify(subject):
        report = dict(status="loader-pending", loader="not run", output=str(subject.output), heldout=[{"ok": 1}],
                      package={"ok": 1}, golden_decode=[{"ok": 1}],
                      inventory=publish.inventory(subject.output, subject.baseline))
        (subject.receipts / "verification.json").write_text(json.dumps(report))

    with pytest.raises(release.Refused, match="not a path this run owns"):
        w.make(run_verify=run_verify).run()
    assert w.make().record["fitq2"] is False and not w.api.adds and not w.record.exists()
    assert w.package.is_dir() and w.other.is_dir() and w.root.is_dir()


@pytest.mark.parametrize("card", ["no-fitq2-tag", "fitqp", "mc-suffix", "no-loader", "no-fidelity"])
def test_a_fitq2_card_without_the_fitq2_fields_is_refused(fitq2_world, card):
    w = fitq2_world
    text = {"no-fitq2-tag": F2CARD.replace("- fitq2\n", ""),
            "fitqp": F2CARD + "\nSiblings: Model-FITQp-K3-4M3P25-MC.\n",
            "mc-suffix": F2CARD.replace("# Model FITQ2 3bpw", "# Model-FITQ2-3bpw-MC"),
            "no-loader": F2CARD.replace("CuteAFD's FITQ 2.0 loader", "a loader"),
            "no-fidelity": F2CARD.replace("Engine fidelity is not measured yet.", "")}[card]
    w.card.write_text(text)
    with pytest.raises(release.Refused, match={"no-fitq2-tag": "fitq2", "fitqp": "never.*FITQp", "mc-suffix": "never -MC",
                                               "no-loader": "FITQ 2.0 loader", "no-fidelity": "FITQ 2.0 loader"}[card]):
        w.make().run()
    assert not (w.package / "README.md").exists() and not w.api.adds


@pytest.mark.parametrize("case", ["missing", "corrupt-json", "invalid-utf8", "missing-tensors", "list-tensors"])
def test_fitq2_has_experts_fails_closed_when_manifest_missing_or_corrupt(fitq2_world, case):
    w = fitq2_world
    manifest = w.package / "fitq_manifest.json"
    if case == "missing":
        manifest.unlink()
        match = "is missing"
    elif case == "corrupt-json":
        manifest.write_text("{not valid json")
        match = "not readable JSON"
    elif case == "invalid-utf8":
        manifest.write_bytes(b"\xff\xfe\x00")
        match = "not readable JSON"
    elif case == "missing-tensors":
        manifest.write_text("{}")
        match = "no tensors object"
    else:
        manifest.write_text('{"tensors": []}')
        match = "no tensors object"
    with pytest.raises(release.Refused, match=match):
        release.fitq2_has_experts(w.package)
    with pytest.raises(release.Refused, match=match):
        release.check_card(w.card, w.package, F2NAME)


@pytest.fixture
def v5_stage(tmp_path):
    name = "Qwen4-35B-A3B-FITQ2-K3"
    curve = tmp_path / "V/3"
    package = tmp_path / "stage/out" / name
    receipts = tmp_path / "stage/packages" / name
    facts = fitq2_package(package)
    source = dict(repo="Qwen/Qwen4-35B-A3B", revision="c93e56b88723044caa5fb44d752795e41f7a0cc8")
    provenance = dict(identity="a" * 32, recipe=dict(panel_revision="c3b001922ca68309bc32a7a3a2e56aa3"),
                      codebook="fitq2")
    addendum = package / "cuteafd.json"
    addendum.write_text(json.dumps(dict(json.loads(addendum.read_text()), source=source, provenance=provenance)))
    card = F2CARD.replace("org/Model-BF16", source["repo"]).replace("Model FITQ2 3bpw", "Qwen4-35B-A3B FITQ2 K3-cal-v5")
    (package / "README.md").write_text(card.replace("tags:", "datasets:\n- wrldsuksgo2mars/agentic-quant-panel-v5\ntags:"))
    original = f"/out/V/3/weights/{name}"
    report = dict(addendum=dict(source=source), codes=["fq3", "fq6"],
                  decode=[dict(code=code, comparison="mcq-reference+fork-v2-decoder-exact")
                          for code in ("fq3", "fq6") for _ in range(2)])
    write_verify_fitq2(package, curve / "packages" / name, facts, output=original, **report)
    write_verify_fitq2(package, receipts, facts, **report)
    complete = dict(status="complete", kind="fitq2", output=original, identity=provenance["identity"], variant="V",
                    verification="passed", weight_bytes=facts["bytes"], weight_files=facts["shards"],
                    weights_sha256=facts["weights"])
    (curve / "complete.json").write_text(json.dumps(complete))
    baseline = receipts / f"{name}.sha256"
    baseline.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {n}\n"
                                for n, p in publish.package_files(package).items()))
    return dict(output=package, root=receipts, repo="org/" + name + "-cal-v5", baseline=baseline, curve_receipts=curve)


def test_panel_v5_publish_dry_run_keeps_original_receipts(v5_stage, capsys):
    w = v5_stage
    original = w["curve_receipts"] / "packages" / w["output"].name / publish.FITQ2_RECEIPT
    before = original.read_bytes()
    cli.main(["publish", str(w["output"]), "--root", str(w["root"]), "--repo", w["repo"], "--baseline",
              str(w["baseline"]), "--curve-receipts", str(w["curve_receipts"]), "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["repo"] == w["repo"] and plan["verification"]["report"] == str(w["root"] / publish.FITQ2_RECEIPT)
    assert not (w["root"] / "publish-receipt.json").exists()
    hub = FakeHub()
    receipt = publish.publish(**w, api=hub)
    assert receipt["repo"] == w["repo"] and receipt["verification"] == plan["verification"] and hub.adds
    assert original.read_bytes() == before
    with pytest.raises(ValueError, match="not a complete run"):
        publish.require_verified(**dict(w, curve_receipts=None))


@pytest.mark.parametrize("failure", ["v4", "source", "arbitrary", "no-suffix", "variant", "identity", "inventory",
                                     "fresh", "original", "decode", "weight", "card", "run"])
def test_panel_v5_refuses_unrelated_or_unverified_packages(v5_stage, failure):
    w = v5_stage

    def change(path, **changes):
        path.write_text(json.dumps(dict(json.loads(path.read_text()), **changes)))

    package, curve = w["output"], w["curve_receipts"]
    report = curve / "packages" / package.name / publish.FITQ2_RECEIPT
    if failure == "v4":
        change(package / "cuteafd.json", provenance=dict(codebook="fitq2",
               recipe=dict(panel_revision="c3d2dcc6ba787c01d0a1fe6d6e13c655"), identity="a" * 32))
    elif failure == "source":
        change(package / "cuteafd.json", source=dict(repo="Qwen/Qwen4-35B-A3B", revision="d" * 40))
    elif failure in ("arbitrary", "no-suffix"):
        w["repo"] = "org/" + package.name + ("-other" if failure == "arbitrary" else "")
    elif failure in ("variant", "identity"):
        change(curve / "complete.json", **{failure: "AD"})
    elif failure == "inventory":
        change(report, inventory={})
    elif failure == "fresh":
        change(w["root"] / publish.FITQ2_RECEIPT, output=json.loads(report.read_text())["output"])
    elif failure == "original":
        change(report, status="failed")
    elif failure == "decode":
        change(w["root"] / publish.FITQ2_RECEIPT, decode=[dict(note="skipped")])
    elif failure == "weight":
        shard = next(package.glob("*.safetensors"))
        shard.write_bytes(b"x" * shard.stat().st_size)
    elif failure == "card":
        card = package / "README.md"
        card.write_text(card.read_text().replace("cal-v5", "cal-v4"))
    elif failure == "run":
        (w["root"].parent.parent / "run.json").write_text("{}")
    with pytest.raises(ValueError):
        publish.publish(**w, api=object())


def _native_v5_provenance(source):
    return dict(
        schema="cuteafd-mcq-v1",
        identity="9a275c65fb933523a77ae63981aa845f",
        codebook="fitq2",
        expert_bits=3,
        activations="original",
        source=dict(source),
        tool=dict(commit="4c86ea9940da9eabf5b7509402df0fad777a9ed9", dirty=False),
        fork=dict(revision="bc982122b6f787bc1579e30c86780741a9597f91"),
        dataset=dict(
            repo_id="wrldsuksgo2mars/agentic-quant-panel-v5",
            revision="daf732cd9b1e0181b2326a75f49f334f82c7ec2f",
            sha256sums_sha256="6c864821bf893a6b2956c39ff99713ecc89ef15a01d8ed32360b64c00dc2dffe",
            manifest_sha256="96e1d8310bfdd1089ebf7d4f2fa02b78fcceda436892bd53a19e55a4f022acf4",
        ),
        components=dict(
            chat=dict(count=620, tokens=278861),
            code=dict(count=40, tokens=319884),
            exam=dict(count=259, tokens=239769),
            long_context=dict(count=10, tokens=245106),
            multilingual=dict(count=676, tokens=199994),
            raw=dict(count=197, tokens=159899),
            structured=dict(count=366, tokens=259966),
            tools=dict(count=154, tokens=300195),
        ),
        recipe=dict(
            activations="original",
            adapter="qwen4_moe",
            codebooks=["fitq2"],
            core_code="fq6",
            core_widths=[],
            expert_bits=3,
            expert_target=[3],
            expert_widths=[[3]],
            long_context="full",
            panel_revision="daf732cd9b1e0181b2326a75f49f334f82c7ec2f",
        ),
    )


def _native_v5_card(source):
    card = F2CARD.replace("org/Model-BF16", source["repo"]).replace("Model FITQ2 3bpw", "Qwen4-35B-A3B FITQ2 K3-cal-v5")
    return card.replace("tags:", "datasets:\n- wrldsuksgo2mars/agentic-quant-panel-v5\ntags:")


def _native_v5_report(source):
    return dict(
        addendum=dict(source=source),
        codes=["fq3", "fq6"],
        decode=[dict(code=code, comparison="mcq-reference+engine-oracle-exact+fork-v2-decoder-exact")
                for code in ("fq3", "fq6") for _ in range(2)],
    )


def _write_baseline(package, path):
    path.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {n}\n"
                            for n, p in publish.package_files(package).items()))


@pytest.fixture
def native_v5_run(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(post, "current_jobs", lambda: [])
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    name = "Qwen4-35B-A3B-FITQ2-K3"
    run_dir = tmp_path / "Developer/cuteafd/peerswarm.state/work/data/2026/12/23/qwen4-cal-v5-native"
    output, root = run_dir / "out", run_dir / "run"
    package, receipts = output / name, root / "packages" / name
    facts = fitq2_package(package)
    source = dict(repo="Qwen/Qwen4-35B-A3B", revision="c93e56b88723044caa5fb44d752795e41f7a0cc8")
    provenance = _native_v5_provenance(source)
    addendum = package / "cuteafd.json"
    addendum.write_text(json.dumps(dict(json.loads(addendum.read_text()), source=source, provenance=provenance)))
    write_verify_fitq2(package, receipts, facts, **_native_v5_report(source))
    card_text = _native_v5_card(source)
    (package / "README.md").write_text(card_text)
    baseline = receipts / f"{name}.sha256"
    _write_baseline(package, baseline)
    run_doc = dict(
        status="complete",
        identity=provenance["identity"],
        output=str(output),
        provenance={k: v for k, v in provenance.items() if k not in ("codebook", "expert_bits")},
        packages={
            name: dict(
                codebook="fitq2",
                expert_bits=3,
                kind="fitq2",
                output=str(package),
                receipts=str(receipts),
                repo="wrldsuksgo2mars/" + name,
                status="complete",
                verify_fitq2="passed",
                weight_bytes=facts["bytes"],
                weight_files=facts["shards"],
                weights_sha256=facts["weights"],
            )
        },
    )
    (root / "run.json").write_text(json.dumps(run_doc))
    kit = run_dir / "kit"
    kit.mkdir(parents=True)
    (kit / "README.md").write_text(card_text)
    (kit / "recipe.toml").write_text(f'output = "{output}"\n[numerics]\nhost_class = "rtx"\n')
    nest, hub, _ = fake_tools(tmp_path, monkeypatch)
    return SimpleNamespace(
        name=name, repo="wrldsuksgo2mars/" + name + "-cal-v5", output=package, root=receipts,
        run_root=root, baseline=baseline, card=kit / "README.md", recipe=kit / "recipe.toml",
        nest=str(nest), hub=hub, api=FakeHub(), facts=facts, source=source,
    )


def test_native_panel_v5_inplace_publish_and_release(native_v5_run, capsys):
    w = native_v5_run
    cli.main(["publish", str(w.output), "--root", str(w.root), "--repo", w.repo, "--baseline",
              str(w.baseline), "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["repo"] == w.repo
    assert plan["verification"]["identity"] == "9a275c65fb933523a77ae63981aa845f"
    assert "curve_receipts" not in plan["verification"]
    rel = release.Release(
        w.recipe, w.run_root, w.name, w.repo, w.card, baseline=w.baseline,
        api=w.api, fetch=lambda repo, revision: ATTRIBUTES,
        run_verify=lambda subject: pytest.fail("mcq verify must not start for FITQ 2.0"),
        nest=w.nest, hub=w.hub, options=hub_lfs.UploadOptions(workers=4, batch_files=3),
    )
    assert rel.run()["status"] == "released"
    receipt = json.loads((w.root / "publish-receipt.json").read_text())
    assert receipt["repo"] == w.repo and receipt["verification"]["identity"] == "9a275c65fb933523a77ae63981aa845f"


@pytest.mark.parametrize("failure", [
    "tool-dirty", "run-prov-mismatch", "run-identity-mismatch", "run-packages-list", "run-packages-str",
    "missing-decode", "missing-card", "wrong-card-dataset", "legacy-with-fake-run-json",
    "spoofed-v3-dataset", "wrong-repo-suffix", "tampered-addendum",
])
def test_native_panel_v5_inplace_refuses_tampered_run_or_provenance(native_v5_run, failure):
    w = native_v5_run

    def edit_json(path, mutator):
        doc = json.loads(path.read_text())
        mutator(doc)
        path.write_text(json.dumps(doc))

    def resync():
        write_verify_fitq2(w.output, w.root, w.facts, **_native_v5_report(w.source))
        _write_baseline(w.output, w.baseline)

    repo = w.repo
    if failure == "tool-dirty":
        edit_json(w.output / "cuteafd.json", lambda d: d["provenance"]["tool"].update(dirty=True))
        edit_json(w.run_root / "run.json", lambda d: d["provenance"]["tool"].update(dirty=True))
        resync()
    elif failure == "run-prov-mismatch":
        edit_json(w.run_root / "run.json", lambda d: d["provenance"]["dataset"].update(revision="e" * 40))
    elif failure == "run-identity-mismatch":
        edit_json(w.run_root / "run.json", lambda d: d.update(identity="0" * 32))
    elif failure == "run-packages-list":
        edit_json(w.run_root / "run.json", lambda d: d.update(packages=[w.name]))
    elif failure == "run-packages-str":
        edit_json(w.run_root / "run.json", lambda d: d.update(packages=w.name))
    elif failure == "missing-decode":
        edit_json(w.root / publish.FITQ2_RECEIPT, lambda d: d.update(decode=[dict(note="skipped")]))
    elif failure == "missing-card":
        (w.output / "README.md").unlink()
        _write_baseline(w.output, w.baseline)
    elif failure == "wrong-card-dataset":
        card = w.output / "README.md"
        card.write_text(card.read_text().replace("panel-v5", "panel-v3"))
        _write_baseline(w.output, w.baseline)
    elif failure == "legacy-with-fake-run-json":
        edit_json(w.output / "cuteafd.json", lambda d: d.update(
            provenance=dict(identity="9a275c65fb933523a77ae63981aa845f", codebook="fitq2",
                            recipe=dict(panel_revision="c3b001922ca68309bc32a7a3a2e56aa3"))))
        resync()
    elif failure == "spoofed-v3-dataset":
        edit_json(w.output / "cuteafd.json", lambda d: d["provenance"]["dataset"].update(
            repo_id="wrldsuksgo2mars/agentic-quant-panel-v3"))
        edit_json(w.run_root / "run.json", lambda d: d["provenance"]["dataset"].update(
            repo_id="wrldsuksgo2mars/agentic-quant-panel-v3"))
        resync()
    elif failure == "wrong-repo-suffix":
        repo = "wrldsuksgo2mars/" + w.name + "-cal-v4"
    elif failure == "tampered-addendum":
        p = w.output / "cuteafd.json"
        raw = p.read_text()
        p.write_text(raw[:-1] + " " + raw[-1:])  # alters sha256 without changing parsed JSON
    match = "not a complete run with this package" if failure in ("run-packages-list", "run-packages-str") else None
    with pytest.raises(ValueError, match=match):
        publish.require_verified(w.root, w.output, w.baseline, repo=repo)


@pytest.fixture
def native_v5_relocated(tmp_path):
    """A container-mounted native dev-MCQ Panel v5 run (#33820 layout: /out and /run-root in original receipts)."""
    name = "Qwen4-35B-A3B-FITQ2-K3"
    orig_run = tmp_path / "orig/run"
    package = tmp_path / "stage/out" / name
    receipts = tmp_path / "stage/packages" / name
    facts = fitq2_package(package)
    source = dict(repo="Qwen/Qwen4-35B-A3B", revision="c93e56b88723044caa5fb44d752795e41f7a0cc8")
    provenance = _native_v5_provenance(source)
    addendum = package / "cuteafd.json"
    addendum.write_text(json.dumps(dict(json.loads(addendum.read_text()), source=source, provenance=provenance)))
    report = _native_v5_report(source)
    orig_output = f"/out/{name}"
    orig_receipts = f"/run-root/packages/{name}"
    write_verify_fitq2(package, orig_run / "packages" / name, facts, output=orig_output, **report)
    write_verify_fitq2(package, receipts, facts, **report)
    run_doc = dict(
        status="complete",
        identity=provenance["identity"],
        output="/out",
        provenance={k: v for k, v in provenance.items() if k not in ("codebook", "expert_bits")},
        packages={
            name: dict(
                codebook="fitq2",
                expert_bits=3,
                kind="fitq2",
                output=orig_output,
                receipts=orig_receipts,
                repo="wrldsuksgo2mars/" + name,
                status="complete",
                verify_fitq2="passed",
                weight_bytes=facts["bytes"],
                weight_files=facts["shards"],
                weights_sha256=facts["weights"],
            )
        },
    )
    (orig_run / "run.json").write_text(json.dumps(run_doc))
    (package / "README.md").write_text(_native_v5_card(source))
    baseline = receipts / f"{name}.sha256"
    _write_baseline(package, baseline)
    return dict(output=package, root=receipts, repo="wrldsuksgo2mars/" + name + "-cal-v5",
                baseline=baseline, curve_receipts=orig_run)


def test_native_panel_v5_relocated_publish_dry_run_keeps_original_receipts(native_v5_relocated, capsys):
    w = native_v5_relocated
    orig_verify = w["curve_receipts"] / "packages" / w["output"].name / publish.FITQ2_RECEIPT
    before = orig_verify.read_bytes()
    cli.main(["publish", str(w["output"]), "--root", str(w["root"]), "--repo", w["repo"], "--baseline",
              str(w["baseline"]), "--curve-receipts", str(w["curve_receipts"]), "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["repo"] == w["repo"]
    assert plan["verification"]["identity"] == "9a275c65fb933523a77ae63981aa845f"
    assert plan["verification"]["curve_receipts"] == str(w["curve_receipts"].resolve())
    hub = FakeHub()
    receipt = publish.publish(**w, api=hub)
    assert receipt["repo"] == w["repo"] and receipt["verification"] == plan["verification"] and hub.adds
    assert orig_verify.read_bytes() == before
    with pytest.raises(ValueError, match="not a complete run"):
        publish.require_verified(**dict(w, curve_receipts=None))


@pytest.mark.parametrize("failure", [
    "orig-run-dirty", "orig-run-identity", "orig-run-packages-list", "orig-run-packages-str",
    "orig-run-output-dir", "orig-row-receipts", "orig-verify-failed", "orig-inventory-diff",
    "stage-same-output", "complete-instead-of-run", "decode-missing", "weight-corrupted", "stage-has-run-json",
])
def test_native_panel_v5_relocated_refuses_tampering(native_v5_relocated, failure):
    w = native_v5_relocated
    package, orig_run = w["output"], w["curve_receipts"]
    orig_verify = orig_run / "packages" / package.name / publish.FITQ2_RECEIPT

    def edit_json(path, mutator):
        doc = json.loads(path.read_text())
        mutator(doc)
        path.write_text(json.dumps(doc))

    if failure == "orig-run-dirty":
        edit_json(orig_run / "run.json", lambda d: d["provenance"]["tool"].update(dirty=True))
    elif failure == "orig-run-identity":
        edit_json(orig_run / "run.json", lambda d: d.update(identity="0" * 32))
    elif failure == "orig-run-packages-list":
        edit_json(orig_run / "run.json", lambda d: d.update(packages=[package.name]))
    elif failure == "orig-run-packages-str":
        edit_json(orig_run / "run.json", lambda d: d.update(packages=package.name))
    elif failure == "orig-run-output-dir":
        edit_json(orig_run / "run.json", lambda d: d.update(output="/wrong"))
    elif failure == "orig-row-receipts":
        edit_json(orig_run / "run.json", lambda d: d["packages"][package.name].update(receipts="/run-root/other"))
    elif failure == "orig-verify-failed":
        edit_json(orig_verify, lambda d: d.update(status="failed"))
    elif failure == "orig-inventory-diff":
        edit_json(orig_verify, lambda d: d.update(inventory={}))
    elif failure == "stage-same-output":
        edit_json(orig_verify, lambda d: d.update(output=str(package)))
        edit_json(orig_run / "run.json", lambda d: (
            d.update(output=str(package.parent)),
            d["packages"][package.name].update(output=str(package)),
        ))
    elif failure == "complete-instead-of-run":
        (orig_run / "run.json").unlink()
        (orig_run / "complete.json").write_text(json.dumps(dict(
            status="complete", kind="fitq2", variant="V", verification="passed",
            identity="9a275c65fb933523a77ae63981aa845f", output=f"/out/{package.name}")))
    elif failure == "decode-missing":
        edit_json(orig_verify, lambda d: d.update(decode=[dict(note="skipped")]))
    elif failure == "weight-corrupted":
        shard = next(package.glob("*.safetensors"))
        shard.write_bytes(b"x" * shard.stat().st_size)
    elif failure == "stage-has-run-json":
        (w["root"].parent.parent / "run.json").write_text("{}")
    match = "original run.json has no package row" if failure in ("orig-run-packages-list", "orig-run-packages-str") else None
    with pytest.raises(ValueError, match=match):
        publish.publish(**w, api=object())
