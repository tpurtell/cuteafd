"""``mcq release`` against a fake Hub and a fake ``nest``: every step resumes after a crash, nothing is uploaded or
imported twice, and nothing is removed while any check fails."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hub_lfs
import hub_requirements
import mc_postpublish as post
from mcq import cli, publish, release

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
    verifies = []

    def run_verify(subject):
        verifies.append(subject.name)
        report = dict(status="loader-pending", loader="not run", output=str(subject.output), heldout=[{"ok": 1}],
                      package={"ok": 1}, golden_decode=[{"ok": 1}],
                      inventory=publish.inventory(subject.output, subject.baseline))
        subject.receipts.mkdir(parents=True, exist_ok=True)
        (subject.receipts / "verification.json").write_text(json.dumps(report))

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
