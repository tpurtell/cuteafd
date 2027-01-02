"""run.sh hands every family but DeepSeek V4.1 to scripts/launch/run-family.sh."""
from __future__ import annotations

import contextlib
import ctypes
import errno
import functools
import json
import os
import re
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from launcher_sandbox import DOCKER_STARTED_CONTAINER, copy_input, serialized_stub_log

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "scripts" / "lib").mkdir(parents=True)
    (repo / "scripts" / "launch").mkdir(parents=True)
    copy_input(ROOT / "run.sh", repo / "run.sh")
    for name in ("release-common.sh", "checkpoint-family.py", "cdi-gpus.sh"):
        copy_input(ROOT / "scripts" / "lib" / name, repo / "scripts" / "lib" / name)
    fake = repo / "scripts" / "launch" / "run-family.sh"
    fake.write_text('#!/usr/bin/env bash\nprintf "run-family %s\\n" "$*"\n')
    fake.chmod(0o755)
    return repo


def _snapshot(hf: Path, model: str, config: dict, revision: str = "abc") -> None:
    root = hf / "hub" / f"models--{model.replace('/', '--')}"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text(revision)
    (root / "snapshots" / revision).mkdir(parents=True)
    (root / "blobs").mkdir(exist_ok=True)
    (root / "blobs" / f"config-{revision}").write_text(json.dumps(config))
    (root / "snapshots" / revision / "config.json").symlink_to(f"../../blobs/config-{revision}")
    if config.get("audio_config"):
        audio = root / "snapshots" / revision / "audio_tokenizer"
        audio.mkdir()
        (audio / "config.json").write_text("{}")
        (audio / "model.safetensors").write_bytes(b"stub")


def _namespace(tmp_path: Path) -> Path:
    """A SparkNest-style namespace root whose hf-home is the test hub.

    The launcher only takes the site-hub fallback when no namespace exists, so a
    test that asserts the namespace mount must provide one explicitly; otherwise
    the result depends on whether the host running the suite has /mnt/sparknest."""
    namespace = tmp_path / "sparknest"
    namespace.mkdir()
    (namespace / "hf-home").symlink_to(tmp_path / "hf")
    return namespace


def _run(repo: Path, hf: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**minimal_env(), "HF_HOME": str(hf), "CUTEAFD_NAMESPACE_ROOT": str(repo / "empty-namespace")}
    return subprocess.run(["bash", str(repo / "run.sh"), *args], cwd=repo, env=env,
                          capture_output=True, text=True, timeout=60)


def test_core_view_refuses_unknown_value(tmp_path):
    result = _family_launch_result(tmp_path, {"model_type": "glm5_next"}, "test/mc",
                                  "CORE_VIEW=unknown\nSPECULATOR=off\nVISION=off\nAUDIO=off\n")
    assert result.returncode != 0
    assert "CORE_VIEW" in result.stderr


def test_spark_workers_keep_distinct_per_rank_planner_budgets(tmp_path):
    devices = [{"kind": "spark", "index": i, "worker_budget_bytes": (116 - i) << 30}
               for i in range(4)]
    result = _family_launch_result(tmp_path,
        {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "test/budget",
        "SPARK_COUNT=4\nRTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        deployment_overrides={"memory_layout": {"devices": [
            {"kind": "rtx", "index": 0, "capacity_bytes": 96 << 30, "worker_budget_bytes": 0,
             "items": [], "kv_tokens": 0}, *devices]}})
    assert result.returncode == 0, result.stderr
    workers = [line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line]
    assert len(workers) == 4
    for rank in range(4):
        assert any(f"--rank {rank} " in worker and f"--device-budget-bytes {(116 - rank) << 30}" in worker
                   for worker in workers)


def _refused_by_the_real_launcher(tmp_path: Path, hf: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the checkout's run-family.sh with options that it refuses. Once it reads its configuration, it
    removes stale container markers from its HOME, and checks their containers with docker or ssh. So this has its own
    HOME with no markers, and its PATH has only fake docker and ssh and the tools it needs. It must not
    use either fake or change any file."""
    own, outside, tools, calls = (tmp_path / name for name in ("own-home", "outside-home", "own-tools", "docker-or-ssh-calls"))
    for folder in (own, outside, tools):
        folder.mkdir()
    (own / "kept").write_text("in its own HOME")
    # With this HOME, the launcher would remove this marker. Its container is made up, and it has no remote host.
    marker = outside / ".cache/cuteafd/instances/made-up/unconfirmed-containers.json"
    assert marker.resolve().is_relative_to(tmp_path.resolve()), "refusing to run: this marker isn't in the test's own folder"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps([{"host": "raptor", "container": "made-up-container"}]))
    for name in ("cat", "dirname", "python3", "readlink", "rm", "timeout"):
        (tools / name).symlink_to(shutil.which(name))
    for name in ("docker", "ssh"):
        # It records the call and prints nothing, so the container would look like it's gone.
        (tools / name).write_text(f'#!{shutil.which("bash")}\necho "{name} $*" >> {shlex.quote(str(calls))}\n')
        (tools / name).chmod(0o755)
    env = {"HOME": str(own), "HF_HOME": str(hf), "CUTEAFD_NAMESPACE_ROOT": str(tmp_path / "empty-namespace"),
           "LANG": "C.UTF-8", "PATH": str(tools)}
    _check_launch(env, tmp_path)
    before = _files(own, folders=True), _files(outside, folders=True)
    result = subprocess.run([shutil.which("bash"), str(ROOT / "scripts/launch/run-family.sh"), *args],
                            env=env, capture_output=True, text=True, timeout=60)
    assert _files(outside, folders=True) == before[1], "the launcher changed a HOME that isn't its own"
    assert _files(own, folders=True) == before[0], "the launcher changed its own HOME"
    assert not calls.exists(), "the launcher used docker or ssh"
    return result


def _write_cleanup_marker(folder: Path, entries: list[dict]) -> Path:
    """Another instance's unconfirmed teardown, in the HOME of a launch in `folder` (see _launch_environment)."""
    marker = folder / "home/.cache/cuteafd/instances/other-run/unconfirmed-containers.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps(entries))
    return marker


_GLMF_SPARKS = "RTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\nSPARK_COUNT={}\n"
_DOWN_WORKER = {"host": "h1", "container": "cuteafd-spark-expert-h1-19441", "error": "removal unconfirmed"}


@pytest.mark.parametrize("keys", [_GLMF_SPARKS.format(1), _GLMF_SPARKS.format(0) + "EXPERT_BACKEND=local\n"])
def test_unconfirmed_teardown_on_an_unused_host_does_not_block_a_launch(tmp_path, keys):
    """#682: a Spark that went down with another instance's worker on it blocks only launches that use it."""
    marker = _write_cleanup_marker(tmp_path, [_DOWN_WORKER])
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", keys,
                                   extra_env={"STUB_SSH_DOWN": "h1"})
    assert result.returncode == 0, result.stderr
    assert "other-run has unconfirmed container cuteafd-spark-expert-h1-19441 on host h1" in result.stderr
    assert json.loads(marker.read_text()) == [_DOWN_WORKER], "an unverified entry stays for launches on h1"


def test_unconfirmed_teardown_refuses_a_launch_on_its_host(tmp_path):
    marker = _write_cleanup_marker(tmp_path, [_DOWN_WORKER])
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", _GLMF_SPARKS.format(2),
                                   extra_env={"STUB_SSH_DOWN": "h1"})
    assert result.returncode == 2, result.stderr
    assert ("refusing launch on raptor, h0, h1: unconfirmed container teardown: instance other-run: "
            "container cuteafd-spark-expert-h1-19441 on host h1") in result.stderr, result.stderr
    assert "expertd-native" not in result.stderr
    assert marker.exists()
    # Reachable, but the container is still there: the refusal stays.
    marker = _write_cleanup_marker(tmp_path / "present", [_DOWN_WORKER])
    result = _family_launch_result(tmp_path / "present", GLMF_CONFIG, "test/glmf", _GLMF_SPARKS.format(2),
                                   extra_env={"STUB_CONTAINER_PRESENT": "abc123"})
    assert result.returncode == 2 and "host h1" in result.stderr, result.stderr
    assert marker.exists()


def test_recovered_host_clears_the_unconfirmed_teardown(tmp_path):
    down = {"host": "h3", "container": "cuteafd-spark-expert-h3-19441"}
    marker = _write_cleanup_marker(tmp_path, [_DOWN_WORKER, down])
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", _GLMF_SPARKS.format(2),
                                   extra_env={"STUB_SSH_DOWN": "h3"})
    assert result.returncode == 0, result.stderr
    assert json.loads(marker.read_text()) == [down], "h1 answered without the container; h3 is still down"
    marker = _write_cleanup_marker(tmp_path / "again", [down])
    result = _family_launch_result(tmp_path / "again", GLMF_CONFIG, "test/glmf", _GLMF_SPARKS.format(2))
    assert result.returncode == 0, result.stderr
    assert not marker.exists()


def test_cleanup_marker_rewritten_after_the_probe_is_kept(tmp_path):
    """A verdict applies only to the marker generation it was probed against: a teardown that
    rewrote the marker since (a fresh failure for the same container) keeps it whole."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("cleanup_markers", ROOT / "scripts/lib/cleanup-markers.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    marker = _write_cleanup_marker(tmp_path, [_DOWN_WORKER])
    probed = helper.generation(marker)
    fresh = marker.with_name("fresh")
    fresh.write_text(json.dumps([_DOWN_WORKER]))
    fresh.replace(marker)
    absent = {(_DOWN_WORKER["host"], _DOWN_WORKER["container"])}
    assert helper.prune(marker, absent, probed) == [_DOWN_WORKER]
    assert marker.exists()
    assert helper.prune(marker, absent, helper.generation(marker)) == []
    assert not marker.exists()


def test_unreadable_cleanup_marker_refuses_every_launch(tmp_path):
    marker = _write_cleanup_marker(tmp_path, [])
    marker.write_text("{truncated")
    result = subprocess.run(["python3", "-I", str(ROOT / "scripts/lib/cleanup-markers.py"),
                             "--instances", str(marker.parent.parent), "--hosts", "raptor"],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 1
    assert result.stdout.strip() == f"instance other-run: unreadable teardown marker {marker}"
    assert marker.read_text() == "{truncated"


def _fake_nest(folder: Path, down: dict[str, str], holders: dict[str, list[str]],
               archives: tuple[str, ...] = ()) -> Path:
    """A `nest` JSON answer: `down` nodes report errors; a listed file's holders come from the
    first `holders` key in its name (default h0). `archives` are off-fabric nodes; every other
    node is on the fabric, h0 is the launching host. The mount is `folder`."""
    script = folder / "fake-nest.py"
    script.write_text(f"""import json, os, sys
down, holders, archives, mount = {down!r}, {holders!r}, {archives!r}, {str(folder)!r}
args = sys.argv[1:]
with open(os.path.join(mount, "nest-calls"), "a") as calls:
    calls.write(" ".join(args[:2]) + "\\n")
if args[:2] == ["--json", "status"]:
    names = ["h0", *down, *archives]
    print(json.dumps({{"mountpoint": mount, "me": 1, "nodes": [
        {{"name": h, "node": i + 1, "error": down.get(h), "offgrid": h in archives}} for i, h in enumerate(names)]}}))
elif args[:2] == ["--json", "ls"]:
    entries = [{{"name": n, "kind": "regular", "size": 1 << 30,
                 "hosts": next((v for k, v in holders.items() if k in n), ["h0"])}} for n in os.listdir(args[2])]
    print(json.dumps({{"entries": entries}}))
""")
    return script


def test_checkpoint_on_an_unreachable_spark_fails_fast_naming_the_host(tmp_path):
    """#682: a spread checkpoint with files only on a down Spark hangs the CPU planner's header reads;
    the launcher names the host before the planner instead."""
    fake = _fake_nest(tmp_path, {"h1": "data unavailable: peer 3 unreachable: connect timeout"}, {"config": ["h1"]})
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", _GLMF_SPARKS.format(1),
                                   extra_env={"STUB_NEST_JSON": str(fake)})
    assert result.returncode == 2, result.stderr
    assert "checkpoint unavailable: 1 file(s) (1.0 GiB) of " in result.stderr
    assert "are stored only on h1, which SparkNest cannot reach (data unavailable: peer 3 unreachable" in result.stderr
    assert not any("cuteafd plan" in line and "--deployment" in line for line in result.stderr.splitlines())


def test_checkpoint_on_the_archive_only_refuses_naming_the_replicate_command(tmp_path):
    """#694: a file held only off the fabric (eyrie) would be read at archive speed and miss the
    readiness deadline; the launcher refuses before the planner with the fix."""
    fake = _fake_nest(tmp_path, {}, {"config": ["eyrie"]}, archives=("eyrie",))
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", _GLMF_SPARKS.format(1),
                                   extra_env={"STUB_NEST_JSON": str(fake)})
    assert result.returncode == 2, result.stderr
    assert "checkpoint unavailable: 1 file(s) (1.0 GiB) of " in result.stderr
    assert "have no reachable copy on a fabric host (a Spark or raptor), only on eyrie" in result.stderr
    assert re.search(r"\n  nest replicate --hosts h0 \S+/blobs/config-abc  # 1\.0 GiB\n", result.stderr), result.stderr
    assert not any("cuteafd plan" in line and "--deployment" in line for line in result.stderr.splitlines())


def test_down_spark_holding_none_of_the_checkpoint_does_not_block(tmp_path):
    fake = _fake_nest(tmp_path, {"h1": "data unavailable: peer 3 unreachable: connect timeout"},
                      {"config": ["h0", "h1"]})
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", _GLMF_SPARKS.format(1),
                                   extra_env={"STUB_NEST_JSON": str(fake)})
    assert result.returncode == 0, result.stderr
    assert "--json ls" in (tmp_path / "nest-calls").read_text(), "the down host made the launcher list the holders"


def _nest_helper(tmp_path, monkeypatch, status: str, listing: str, files=("model.safetensors",)):
    """nest-availability.py in-process, with a `nest` on PATH that answers `status` and `ls` (JSON,
    or "fail") and a SparkNest namespace at tmp_path/nest holding one snapshot with `files`."""
    import importlib.util
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "nest").write_text("#!/usr/bin/env bash\n"
                                'case "$2" in status) answer="$FAKE_NEST_STATUS" ;; *) answer="$FAKE_NEST_LS" ;; esac\n'
                                '[[ "$answer" != fail ]] || { echo "nest: peer 3 unreachable" >&2; exit 1; }\n'
                                'printf "%s\\n" "$answer"\n')
    (tools / "nest").chmod(0o755)
    namespace = tmp_path / "nest"
    snapshot = namespace / "hf-home/hub/models--x--y/snapshots/abc"
    snapshot.mkdir(parents=True)
    for name in files:
        (snapshot / name).write_text("x")
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(namespace))
    monkeypatch.setenv("FAKE_NEST_STATUS", status)
    monkeypatch.setenv("FAKE_NEST_LS", listing)
    spec = importlib.util.spec_from_file_location("nest_availability", ROOT / "scripts/lib/nest-availability.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.DEADLINE = time.monotonic() + 20
    return helper, str(snapshot.resolve())


def _nest_status(down: dict[str, str] | None = None, **extra) -> str:
    """`nest status` for the real cluster's shape: raptor (the launching host, node 1) and the six
    Sparks on the fabric; kakapo and the eyrie archive off it. `extra` adds nodes as given."""
    down = down or {}
    fabric = ["raptor", "ostrich", "dodo", "emu", "kiwi", "rhea", "moa"]
    nodes = [{"name": h, "node": i + 1, "error": down.get(h), "offgrid": False} for i, h in enumerate(fabric)]
    nodes += [{"name": "kakapo", "node": 8, "error": None, "offgrid": True},
              {"name": "eyrie", "node": 13, "error": None, "offgrid": True}]
    nodes += [{"name": name, **node} for name, node in extra.items()]
    return json.dumps({"me": 1, "nodes": nodes})


def _nest_ls(**holders) -> str:
    return json.dumps({"entries": [{"name": name.replace("__", "."), "kind": "regular", "size": size, "hosts": hosts}
                                   for name, (hosts, size) in holders.items()]})


_DODO_DOWN = _nest_status({"dodo": "data unavailable: peer 3 unreachable"})
_GIB = 1 << 30


def test_nest_availability_unknown_refuses_only_snapshots_on_sparknest(tmp_path, monkeypatch):
    """#682 review: a failed `nest status` is unknown, not healthy, for a checkpoint on SparkNest."""
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, "fail", "fail")
    found = helper.problems([snapshot])
    assert len(found) == 1 and "availability of" in found[0] and "is unknown: `nest status` failed" in found[0]
    # A snapshot elsewhere (a site HF_HOME) does not depend on SparkNest.
    elsewhere = tmp_path / "site-hub"
    elsewhere.mkdir()
    assert helper.problems([str(elsewhere)]) == []
    # Invalid JSON is unknown too.
    monkeypatch.setenv("FAKE_NEST_STATUS", "not json")
    assert "returned no JSON object" in helper.problems([snapshot])[0]


def test_nest_availability_failed_listing_with_a_down_host_is_unknown(tmp_path, monkeypatch):
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _DODO_DOWN, "fail")
    found = helper.problems([snapshot])
    assert len(found) == 1 and "may be held only by dodo" in found[0] and "dodo: data unavailable" in found[0]
    # Healthy listing, file held by a reachable host: nothing to report.
    monkeypatch.setenv("FAKE_NEST_LS", json.dumps({"entries": [{"name": "model.safetensors", "hosts": ["moa"]}]}))
    assert helper.problems([snapshot]) == []


def test_nest_availability_unreadable_snapshot_is_unknown(tmp_path, monkeypatch):
    """A walk error must not leave a partial (possibly empty) file set that reports no problem."""
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _DODO_DOWN, json.dumps({"entries": []}))
    found = helper.problems([snapshot + "-missing"])
    assert len(found) == 1 and "is unknown" in found[0] and "No such file or directory" in found[0], found
    usage = subprocess.run(["python3", "-I", str(ROOT / "scripts/lib/nest-availability.py")],
                           capture_output=True, text=True, timeout=60)
    assert usage.returncode == 2 and "usage:" in usage.stderr


def test_nest_availability_file_missing_from_the_listing_is_unknown(tmp_path, monkeypatch):
    """#692: a walked file that a successful `nest ls` omits has no known holder, so its availability
    is unknown, not "available"."""
    other = json.dumps({"entries": [{"name": "other.safetensors", "hosts": ["moa"]}]})
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _DODO_DOWN, other)
    found = helper.problems([snapshot])
    assert len(found) == 1 and "is unknown" in found[0], found
    assert "did not list 1 walked file(s) (model.safetensors)" in found[0] and "may be held only by dodo" in found[0]
    # Listed with a reachable holder: available.
    monkeypatch.setenv("FAKE_NEST_LS", json.dumps({"entries": [{"name": "model.safetensors", "hosts": ["moa"]}]}))
    assert helper.problems([snapshot]) == []


def test_nest_availability_archive_only_file_refuses_with_the_replicate_command(tmp_path, monkeypatch):
    """#694: a file held only off the fabric (eyrie, kakapo, the scratch store) refuses, naming the
    file, the total size and the `nest replicate` that gives it a fabric copy."""
    listing = _nest_ls(model__safetensors=(["eyrie"], 15 * _GIB))
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _nest_status(), listing)
    found = helper.problems([snapshot])
    assert len(found) == 1, found
    lines = found[0].splitlines()
    assert lines[0].startswith(f"1 file(s) (15.0 GiB) of {snapshot} have no reachable copy on a fabric host "
                               "(a Spark or raptor), only on eyrie: "), lines
    assert lines[1:] == [f"  nest replicate --hosts ostrich {snapshot}/model.safetensors  # 15.0 GiB"]
    # The 10 GbE hosts and archive stores do not count either.
    for holders in (["kakapo"], ["scratch"], ["kakapo", "eyrie (D2)"]):
        monkeypatch.setenv("FAKE_NEST_LS", _nest_ls(model__safetensors=(holders, _GIB)))
        assert "have no reachable copy on a fabric host" in helper.problems([snapshot])[0], holders


def test_nest_availability_down_fabric_holder_is_named_beside_the_archive_copy(tmp_path, monkeypatch):
    """#694 review #2504: a file on a down Spark and the reachable eyrie archive still refuses
    (no reachable fabric copy), and the message names the down Spark: bringing it back may
    avoid replicating."""
    listing = _nest_ls(a__safetensors=(["dodo", "eyrie"], 4 * _GIB), b__safetensors=(["eyrie"], 2 * _GIB),
                       c__safetensors=(["dodo", "rhea"], _GIB))
    files = ("a.safetensors", "b.safetensors", "c.safetensors")
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _DODO_DOWN, listing, files)
    found = helper.problems([snapshot])
    assert len(found) == 1, found
    assert found[0].splitlines() == [
        f"2 file(s) (6.0 GiB) of {snapshot} have no reachable copy on a fabric host (a Spark or raptor), only on "
        "eyrie: the load would read them at archive speed and miss the readiness deadline. 1 of them also have a "
        "copy on dodo, which SparkNest cannot reach: bringing dodo back avoids replicating those. Otherwise give "
        "each a fabric copy, then relaunch:",
        f"  nest replicate --hosts ostrich {snapshot}/a.safetensors  # 4.0 GiB, also on unreachable dodo",
        f"  nest replicate --hosts emu {snapshot}/b.safetensors  # 2.0 GiB"]
    # With every host up, no down holder is named.
    monkeypatch.setenv("FAKE_NEST_STATUS", _nest_status())
    monkeypatch.setenv("FAKE_NEST_LS", _nest_ls(a__safetensors=(["eyrie"], 4 * _GIB)))
    for name in files[1:]:
        (Path(snapshot) / name).unlink()
    found = helper.problems([snapshot])
    assert len(found) == 1 and "cannot reach" not in found[0] and "unreachable" not in found[0], found


def test_nest_availability_fabric_copies_pass(tmp_path, monkeypatch):
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _nest_status(), "fail")
    for holders in (["ostrich"], ["raptor (D3)"], ["eyrie", "raptor (D2)"], ["eyrie", "kakapo", "moa"]):
        monkeypatch.setenv("FAKE_NEST_LS", _nest_ls(model__safetensors=(holders, _GIB)))
        assert helper.problems([snapshot]) == [], holders


def test_nest_availability_mixed_checkpoint_lists_only_the_archive_only_files(tmp_path, monkeypatch):
    listing = _nest_ls(a__safetensors=(["eyrie"], 20 * _GIB), b__safetensors=(["eyrie"], 12 * _GIB),
                       c__safetensors=(["eyrie"], 10 * _GIB), d__safetensors=(["moa", "eyrie"], 30 * _GIB),
                       e__safetensors=(["raptor (D3)"], 5 * _GIB), config__json=(["eyrie", "scratch"], 4096))
    files = ("a.safetensors", "b.safetensors", "c.safetensors", "d.safetensors", "e.safetensors", "config.json")
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _nest_status(), listing, files)
    found = helper.problems([snapshot])
    assert len(found) == 1, found
    lines = found[0].splitlines()
    assert lines[0].startswith(f"4 file(s) (42.0 GiB) of {snapshot} have no reachable copy on a fabric host "
                               "(a Spark or raptor), only on eyrie, scratch: "), lines
    # Large files spread over the Sparks, small ones go to the launching host (raptor).
    assert lines[1:] == [f"  nest replicate --hosts ostrich {snapshot}/a.safetensors  # 20.0 GiB",
                         f"  nest replicate --hosts dodo {snapshot}/b.safetensors  # 12.0 GiB",
                         f"  nest replicate --hosts emu {snapshot}/c.safetensors  # 10.0 GiB",
                         f"  nest replicate --hosts raptor {snapshot}/config.json  # 0.0 GiB"]
    assert "d.safetensors" not in found[0] and "e.safetensors" not in found[0]
    # A down host's files are reported as stranded, beside the archive-only ones.
    monkeypatch.setenv("FAKE_NEST_STATUS", _nest_status({"moa": "data unavailable: peer 7 unreachable"}))
    monkeypatch.setenv("FAKE_NEST_LS", listing.replace('["moa", "eyrie"]', '["moa"]'))
    found = helper.problems([snapshot])
    assert len(found) == 2 and "stored only on moa, which SparkNest cannot reach" in found[0], found
    assert found[1].startswith("4 file(s) (42.0 GiB)") and "--hosts moa" not in found[1]


def test_nest_availability_unknown_listing_stays_unknown(tmp_path, monkeypatch):
    """#692/#694: with every host up, a listing that fails, omits a file or names no holder, and a
    holder whose fabric membership `nest status` does not report, are unknown, never available."""
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _nest_status(), "fail")
    found = helper.problems([snapshot])
    assert len(found) == 1 and "is unknown: `nest ls" in found[0] and "may have no copy on a fabric host" in found[0]
    for listing in (_nest_ls(other__safetensors=(["moa"], _GIB)), _nest_ls(model__safetensors=([], _GIB))):
        monkeypatch.setenv("FAKE_NEST_LS", listing)
        found = helper.problems([snapshot])
        assert len(found) == 1 and "is unknown" in found[0] and "model.safetensors" in found[0], found
    monkeypatch.setenv("FAKE_NEST_STATUS", _nest_status(newhost={"node": 14, "error": None}))
    monkeypatch.setenv("FAKE_NEST_LS", _nest_ls(model__safetensors=(["newhost", "eyrie"], _GIB)))
    found = helper.problems([snapshot])
    assert len(found) == 1 and "is unknown: SparkNest does not say whether 1 file(s) (model.safetensors) have a " \
        "copy on a fabric host" in found[0], found
    # A fabric copy beside it settles it.
    monkeypatch.setenv("FAKE_NEST_LS", _nest_ls(model__safetensors=(["newhost", "rhea"], _GIB)))
    assert helper.problems([snapshot]) == []


def test_nest_availability_unknown_files_do_not_hide_confirmed_findings(tmp_path, monkeypatch):
    """#694 review #2501: an unknown file refuses beside the confirmed archive-only and stranded
    files, never instead of them, so the operator still gets every replicate line."""
    listing = _nest_ls(a__safetensors=(["eyrie"], 3 * _GIB), b__safetensors=(["newhost", "eyrie"], _GIB),
                       c__safetensors=([], _GIB), d__safetensors=(["moa"], 2 * _GIB),
                       e__safetensors=(["ostrich"], _GIB))
    files = ("a.safetensors", "b.safetensors", "c.safetensors", "d.safetensors", "e.safetensors", "f.safetensors")
    status = _nest_status({"moa": "data unavailable: peer 7 unreachable"}, newhost={"node": 14, "error": None})
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, status, listing, files)
    found = helper.problems([snapshot])
    assert len(found) == 4, found
    assert found[0].startswith(f"1 file(s) (2.0 GiB) of {snapshot} are stored only on moa, which SparkNest cannot reach")
    assert found[1].splitlines() == [
        f"1 file(s) (3.0 GiB) of {snapshot} have no reachable copy on a fabric host (a Spark or raptor), only on eyrie: "
        "the load would read them at archive speed and miss the readiness deadline; give each a fabric copy, "
        "then relaunch:",
        f"  nest replicate --hosts ostrich {snapshot}/a.safetensors  # 3.0 GiB"]
    assert found[2].startswith(f"SparkNest availability of {snapshot} is unknown: `nest ls {snapshot}` did not "
                               "list 1 walked file(s) (f.safetensors), so they may be held only by moa"), found[2]
    assert found[3].startswith(f"SparkNest availability of {snapshot} is unknown: SparkNest does not say whether "
                               "2 file(s) (b.safetensors, c.safetensors) have a copy on a fabric host"), found[3]
    assert all("moa: data unavailable" in line for line in found[2:])
    # A failed listing is reported beside another directory's confirmed findings too.
    other = Path(snapshot).parent / "other"
    other.mkdir()
    (other / "g.safetensors").write_text("x")
    monkeypatch.setenv("FAKE_NEST_STATUS", _nest_status())
    monkeypatch.setenv("FAKE_NEST_LS", _nest_ls(model__safetensors=(["eyrie"], _GIB)))
    # The listing of the other directory fails; the snapshot's still answers.
    (tmp_path / "tools" / "nest").write_text("#!/usr/bin/env bash\n"
                                             'case "$2:$3" in status:*) answer="$FAKE_NEST_STATUS" ;; *"/other") '
                                             'echo "nest: peer 3 unreachable" >&2; exit 1 ;; *) answer="$FAKE_NEST_LS" ;; esac\n'
                                             'printf "%s\\n" "$answer"\n')
    (Path(snapshot) / "model.safetensors").write_text("x")
    for name in files:
        (Path(snapshot) / name).unlink()
    found = helper.problems([snapshot, str(other)])
    assert len(found) == 2, found
    assert "nest replicate --hosts ostrich " + snapshot + "/model.safetensors" in found[0]
    assert "is unknown: `nest ls " + str(other) + "` failed" in found[1] and "may have no copy on a fabric host" in found[1]


def test_nest_availability_malformed_listing_is_unknown_for_its_directory(tmp_path, monkeypatch):
    """#694 review #2507: `nest ls` JSON of the wrong shape is unknown for that directory (never a
    crash or a misread), reported beside the other directories' confirmed findings."""
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _nest_status(), _nest_ls(model__safetensors=(["eyrie"], _GIB)))
    other = Path(snapshot).parent / "other"
    other.mkdir()
    (other / "g.safetensors").write_text("x")
    (tmp_path / "tools" / "nest").write_text("#!/usr/bin/env bash\n"
                                             'case "$2:$3" in status:*) answer="$FAKE_NEST_STATUS" ;; '
                                             '*"/other") answer="$FAKE_NEST_LS_OTHER" ;; *) answer="$FAKE_NEST_LS" ;; esac\n'
                                             'printf "%s\\n" "$answer"\n')
    good = {"name": "g.safetensors", "hosts": ["moa"], "size": 1}
    for malformed in ({"entries": None}, {"entries": {"g.safetensors": ["moa"]}}, {"entries": [1]},
                      {"entries": [{**good, "hosts": "moa"}]}, {"entries": [{**good, "hosts": [None]}]},
                      {"entries": [{**good, "size": "1"}]}, {"entries": [{**good, "size": -1}]},
                      {"entries": [{**good, "size": True}]}, {"entries": [{"hosts": ["moa"]}]}):
        monkeypatch.setenv("FAKE_NEST_LS_OTHER", json.dumps(malformed))
        found = helper.problems([snapshot, str(other)])
        assert len(found) == 2, (malformed, found)
        assert f"nest replicate --hosts ostrich {snapshot}/model.safetensors  # 1.0 GiB" in found[0], malformed
        assert found[1].startswith(f"SparkNest availability of {snapshot}, {other} is unknown: `nest ls {other}` "
                                   "returned "), (malformed, found[1])
        assert f"so 1 file(s) in {other} may have no copy on a fabric host" in found[1], (malformed, found[1])
    # The well-formed answer settles that directory.
    monkeypatch.setenv("FAKE_NEST_LS_OTHER", json.dumps({"entries": [good]}))
    assert len(helper.problems([snapshot, str(other)])) == 1


def test_nest_availability_malformed_status_is_unknown(tmp_path, monkeypatch):
    """#699 (review #2508): `nest status` nodes of the wrong shape make the whole check unknown,
    never a crash or a misread host map, even when every file has a fabric copy."""
    listing = _nest_ls(model__safetensors=(["moa"], _GIB))
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _nest_status(), listing)
    assert helper.problems([snapshot]) == []
    status = json.loads(_nest_status())
    good = status["nodes"][0]
    for malformed in ({"me": 1}, {"me": 1, "nodes": None}, {"me": 1, "nodes": {"raptor": good}},
                      {"me": 1, "nodes": [1]}, {"me": 1, "nodes": [["raptor", False]]},
                      {"me": 1, "nodes": [{**good, "name": None}]}, {"me": 1, "nodes": [{**good, "name": 5}]},
                      {"me": 1, "nodes": [{**good, "name": ""}]},
                      {"me": 1, "nodes": [{k: v for k, v in good.items() if k != "name"}]},
                      {"me": 1, "nodes": [good, {**good, "offgrid": True}]},
                      {"me": 1, "nodes": [{**good, "offgrid": "false"}]}, {"me": 1, "nodes": [{**good, "offgrid": 0}]},
                      {"me": 1, "nodes": [{**good, "offgrid": None}]}, {"me": 1, "nodes": [{**good, "error": 5}]},
                      {"me": 1, "nodes": [{**good, "node": "1"}]}, {"me": 1, "nodes": [{**good, "node": True}]},
                      {"me": 1, "nodes": [{**good, "name": "raptor\0"}]},
                      {**status, "mountpoint": 5}, {**status, "mountpoint": "/mnt/sparknest\0"}):
        monkeypatch.setenv("FAKE_NEST_STATUS", json.dumps(malformed))
        found = helper.problems([snapshot])
        reason = "no nodes list" if not isinstance(malformed.get("nodes"), list) else "a malformed "
        assert len(found) == 1, (malformed, found)
        assert found[0].startswith(f"SparkNest availability of {snapshot} is unknown: `nest status` returned "
                                   + reason), (malformed, found)
    # The node list's optional fields may be absent; an empty list is well formed too.
    bare = [{"name": node["name"]} for node in status["nodes"]]
    monkeypatch.setenv("FAKE_NEST_STATUS", json.dumps({"me": 1, "nodes": bare}))
    assert "SparkNest does not say whether 1 file(s) (model.safetensors)" in helper.problems([snapshot])[0]
    monkeypatch.setenv("FAKE_NEST_STATUS", json.dumps({"me": 1, "nodes": []}))
    assert "SparkNest does not say whether" not in helper.problems([snapshot])[0]


def test_nest_availability_hung_mount_cannot_hang_the_launcher(tmp_path, monkeypatch):
    helper, snapshot = _nest_helper(tmp_path, monkeypatch, _DODO_DOWN, "fail")
    helper.DEADLINE = time.monotonic() + 0.5
    monkeypatch.setattr(helper, "resolve", lambda *args: time.sleep(30))
    started = time.monotonic()
    found = helper.problems([snapshot])
    assert time.monotonic() - started < 10
    assert len(found) == 1 and "did not answer in time" in found[0]


def test_glm_flash_config_goes_to_run_family(tmp_path: Path, monkeypatch) -> None:
    # An inherited namespace with a hub would take precedence over the fixture's HF_HOME.
    (tmp_path / "outside/hf-home").mkdir(parents=True)
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "outside"))
    repo, hf = _repo(tmp_path), tmp_path / "hf"
    _snapshot(hf, "zai-org/GLM-5.3-Flash", {"model_type": "glm5_next", "num_hidden_layers": 45,
                                           "layer_types": ["linear_attention"] * 45,
                                           "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 42})
    (repo / "glmf.config").write_text("MODEL_ID=zai-org/GLM-5.3-Flash\nSPECULATOR_MODEL_ID=incoai/x\n")
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--restart")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"run-family --config {repo / 'glmf.config'} --family glm5_flash --restart\n"
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--restart", "--all")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"run-family --config {repo / 'glmf.config'} --family glm5_flash --restart --all\n"
    # run-family.sh owns the option rules (--all needs --restart).
    real = _refused_by_the_real_launcher(tmp_path, hf, "--config", str(repo / "glmf.config"), "--all")
    assert real.returncode == 2 and real.stderr == "cuteafd release: --all requires --restart\n"
    # The former DeepSeek V4.1 options are configuration keys now, for every family.
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--concurrency", "4")
    assert result.returncode != 0 and "use --set CONCURRENCY=VALUE" in result.stderr
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--set", "CONCURRENCY=4", "--restart")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"run-family --config {repo / 'glmf.config'} --family glm5_flash --set CONCURRENCY=4 --restart\n"
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--embedding-placement", "host")
    assert result.returncode == 0, result.stderr
    assert "--embedding-placement host" in result.stdout
    for backend in ("uring", "mincore-routed"):
        result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--table-backend", backend)
        assert result.returncode != 0
        assert "unknown run argument: --table-backend" in result.stderr
    # A ./wip.sh slot reaches run-family.sh, which serves it from the development images.
    result = _run(repo, hf, "--config", str(repo / "glmf.config"), "--wip", "s1", "--restart")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"run-family --config {repo / 'glmf.config'} --family glm5_flash --wip s1 --restart\n"


def test_public_launcher_resolves_family_from_selected_namespace(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    namespace = tmp_path / "namespace"
    model = "local/flash"
    _snapshot(namespace / "hf-home", model, GLMF_TWO_LAYER)
    config = repo / "selected.config"
    config.write_text(f"MODEL_ID={model}\n")
    result = subprocess.run(["bash", str(repo / "run.sh"), "--config", str(config)],
        env={**minimal_env(), "HF_HOME": str(tmp_path / "missing"), "CUTEAFD_NAMESPACE_ROOT": str(namespace)},
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "--family glm5_flash" in result.stdout


def test_public_launcher_refuses_a_missing_pinned_snapshot(tmp_path: Path) -> None:
    """#604: the --dry-run --total-capacity preflight of an Ergo MC card whose pinned snapshot
    was removed must name the snapshot, not reach run-family.sh as deepseek_v41."""
    repo, hf = _repo(tmp_path), tmp_path / "hf"
    model, pinned, present = "test/ergo-mc", "2f920e7e" + "0" * 32, "d3406adb" + "0" * 32
    _snapshot(hf, model, ERGO_FIXTURE_CONFIG, present)
    (hf / "hub/models--test--ergo-mc/snapshots" / present / "config.k8.json").write_text(json.dumps(ERGO_FIXTURE_CONFIG))
    config = repo / "ergo.config"
    config.write_text(f"MODEL_ID={model}\nMODEL_REVISION={pinned}\n")
    args = ("--config", str(config), "--wip", "s1", "--dry-run", "--total-capacity", "--set", "CORE_VIEW=k8-compact")
    result = _run(repo, hf, *args)
    assert result.returncode == 2 and result.stdout == "", result.stderr
    assert result.stderr == (
        f"cuteafd release: model snapshot is missing: {model}@{pinned} is not in the cache "
        f"(looked for {hf}/hub/models--test--ergo-mc/snapshots/{pinned}); "
        f"fetch it with: nest hf download {model} --revision {pinned}\n")
    # The launch's own --set MODEL_REVISION is the snapshot run.sh detects from.
    result = _run(repo, hf, *args, "--set", f"MODEL_REVISION={present}")
    assert result.returncode == 0, result.stderr
    assert result.stdout == (f"run-family --config {config} --family ergo --wip s1 --dry-run --total-capacity "
                             f"--set CORE_VIEW=k8-compact --set MODEL_REVISION={present}\n")


def test_deepseek_v41_goes_to_run_family_like_every_family(tmp_path: Path) -> None:
    """run.sh is the same thin dispatcher for DeepSeek V4.1 (#82)."""
    repo, hf = _repo(tmp_path), tmp_path / "hf"
    _snapshot(hf, "deepseek-ai/DeepSeek-V4.1-Flash", {"model_type": "deepseek_v41"})
    (repo / "v41.config").write_text("MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash\n")
    result = _run(repo, hf, "--config", str(repo / "v41.config"), "--set", "DRAFT_LENGTH=7",
                  "--wip", "gate", "--restart")
    assert result.returncode == 0, result.stderr
    assert result.stdout == (f"run-family --config {repo / 'v41.config'} --family deepseek_v41 "
                             "--set DRAFT_LENGTH=7 --wip gate --restart\n")
    result = _run(repo, hf, "--config", str(repo / "v41.config"), "--dry-run")
    assert result.returncode == 0, result.stderr
    assert result.stdout.endswith("--family deepseek_v41 --dry-run\n")
    run_sh = (ROOT / "run.sh").read_text()
    # No private launch path is left in run.sh.
    for private in ("serve-native", "expertd-native", "docker run", "release_load_config"):
        assert private not in run_sh, private


def test_glm53_bare_default_uses_release_dflash2(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3,
    }, "zai-org/GLM-5.3", "")
    assert result.returncode == 0, result.stderr
    assert "GLM 5.3 drafts with DFlash2" in result.stderr
    assert "models--incoai--GLM-5.3-DFlash2/snapshots/abc" in result.stderr


def test_family_table_names_every_launchable_family() -> None:
    table = ROOT / "scripts" / "lib" / "checkpoint-family.py"
    cases = {
        "deepseek_v41": {"model_type": "deepseek_v41"},
        "deepseek_v4": {"model_type": "deepseek_v4"},
        "glm5": {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
        "glm5_flash": {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
                       "layer_types": ["linear_attention", "deepseek_sparse_attention"]},
        "mimo_v2": {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
        "qwen4": {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
                                                             "layer_types": ["linear_attention", "full_attention"]}},
    }
    for family, config in cases.items():
        path = Path(os.environ.get("TMPDIR", "/tmp")) / f"family-{os.getpid()}-{family}.json"
        path.write_text(json.dumps(config))
        try:
            out = subprocess.run(["python3", str(table), str(path)], capture_output=True, text=True, check=True)
        finally:
            path.unlink()
        assert out.stdout.split()[0] == family


DENSE_CONFIG = {"model_type": "qwen3_5", "text_config": {
    "model_type": "qwen3_5_text", "num_hidden_layers": 32,
    "hidden_size": 4096, "intermediate_size": 12288, "num_attention_heads": 16, "linear_num_value_heads": 32,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 28,
}}

DENSE_27B_CONFIG = {"model_type": "qwen3_5", "text_config": {
    "model_type": "qwen3_5_text", "num_hidden_layers": 64,
    "hidden_size": 5120, "intermediate_size": 17408, "num_attention_heads": 24, "linear_num_value_heads": 48,
    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16,
}}


def test_dense_qwen_refuses_failed_native_plan(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B", "SPARK_COUNT=0\n",
        extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": False, "fits": False, "spark_ranks": 0, "hints": ["missing export"]})
    assert result.returncode != 0
    assert "invalid deployment specification" in result.stderr
    assert "missing export" in result.stderr
    assert "docker run -d" not in result.stderr


def test_glmf_zero_spark_launch_does_not_enable_worker_selection(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf",
                                  "SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
                                  extra_env={"CUTEAFD_PLACEMENT_HANDSHAKE": "1"})
    assert result.returncode == 0, result.stderr
    assert "--placement-handshake" not in result.stderr
    assert "cuteafd expertd-native" not in result.stderr


def test_family_table_matches_the_rust_launch_fixtures(tmp_path: Path) -> None:
    """checkpoint-family.py and cuteafd-loader plan::launch read the same cases the
    same way (both spellings, exact pattern lengths, agreement)."""
    table = ROOT / "scripts" / "lib" / "checkpoint-family.py"
    fixtures = ROOT / "rust" / "crates" / "cuteafd-loader" / "tests" / "fixtures" / "launch-families.json"
    for case in json.loads(fixtures.read_text()):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(case["config"]))
        out = subprocess.run(["python3", str(table), str(path)], capture_output=True, text=True)
        got = out.stdout.strip() if out.returncode == 0 else None
        assert got == case["line"], (case["name"], out.stderr)


def _real_planner_keys(raw: str, drop: tuple[str, ...] = ()) -> str:
    """A shipped example's keys for a real-planner launch: the snapshot supplies the model.

    The launcher refuses template REPLACE-ME hosts (#2736), so the copy it reads gets
    real-looking ones; host names never reach the planner. `drop` removes further keys.
    """
    dropped = ("MODEL_ID=", "MODEL_REVISION=", *(f"{key}=" for key in drop))
    return "\n".join(line.replace("REPLACE-ME-spark-", "spark-") for line in raw.splitlines()
                     if not line.startswith(dropped)) + "\nMODEL_REVISION=\n"


# This only stops a stuck launch. Launches with the real planner run many shell and jq processes, so they
# slow down on a busy host. On a Ryzen 9 5900X, the MiMo V2.6 Pro launch took 16 s in quiet runs, and 23 s
# with other jobs running. This doesn't catch a slow launch or plan.
LAUNCH_HANG_SECONDS = 120
LAUNCH_CLEANUP_SECONDS = 10

_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.syscall.restype = ctypes.c_long


def _session_processes(session: int) -> list[int]:
    """The running processes in `session`. A new session's ID is its first process's ID."""
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat = Path("/proc", entry, "stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        # After the name, which may contain ")": state, parent, process group and session.
        state, _, _, member = stat.rpartition(")")[2].split()[:4]
        if int(member) == session and state not in ("Z", "X"):
            found.append(int(entry))
    return found


def _kernel_call(number: int, *arguments: int) -> int:
    """Some Python builds don't have the pidfd calls, so use the kernel's. Their numbers are the same on
    every architecture."""
    result = _LIBC.syscall(*(ctypes.c_long(value) for value in (number, *arguments)))
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def _has_exited(handle: int, seconds: float = 0) -> bool:
    """Wait up to `seconds` for the process that `handle` names to exit."""
    poll = select.poll()
    poll.register(handle, select.POLLIN)
    return bool(poll.poll(seconds * 1000))


def _stop(handle: int) -> None:
    try:
        _kernel_call(424, handle, signal.SIGKILL, 0, 0)  # pidfd_send_signal
    except ProcessLookupError:
        pass


def _handle_in_session(pid: int, session: int) -> int | None:
    """A pidfd for `pid`, if it's running in `session`. The handle keeps naming one process even if its
    ID is reused. That process must still be running after its session is checked. Until it's reaped,
    nothing else can have its ID, so the session is its own.

    If `pid` has stopped, or now belongs to a thread or another user's process, this returns None. EINVAL
    can also mean a wrong call, but then the process is still running and _stop_session reports it."""
    try:
        handle = _kernel_call(434, pid, 0)  # pidfd_open
    except OSError as error:
        if error.errno not in (errno.ESRCH, errno.ENOENT, errno.EINVAL):
            raise
        return None
    matches = False
    try:
        matches = os.getsid(pid) == session and not _has_exited(handle)
    except (ProcessLookupError, PermissionError):
        pass
    finally:
        if not matches:
            os.close(handle)
    return handle if matches else None


def _stop_in_session(pid: int, session: int) -> None:
    """Stop `pid` if it's still running in `session`."""
    handle = _handle_in_session(pid, session)
    if handle is None:
        return
    try:
        _stop(handle)
    finally:
        os.close(handle)


# The only setting that a launch takes from the test run: the fake host memory that the real planner uses.
# conftest.py sets it, and so do the Rust tests that start these launches. It isn't a path. The test or
# _launch_environment sets everything else, so a launch never uses a real host's folders, even without conftest.py.
LAUNCH_SETTINGS = {"CUTEAFD_TEST_HOST"}
# Settings that can choose a launch's folders. A test may set one only to a path inside its own folder.
FOLDER_SETTING = re.compile(r"HOME|HF_HOME|STUB_REMOTE_HOME|STUB_REMOTE_XDG|TMPDIR|PROFILE_DIR|(?:XDG|WIP|PEERSWARM)_\w+"
                            r"|(?:CUTEAFD|RELEASE)_\w*(?:ROOT|DIR|HOME|CACHE|BUILD|STATE|STAG|LAYOUT|VENV)\w*")
LAUNCH_CACHE = "Developer/cuteafd/peerswarm.state/caches"


class _LaunchEnvironment(dict):
    """A launcher's settings. Failure reports can print arguments and local variables, so its repr
    never shows the values."""

    def __repr__(self) -> str:
        return f"<{len(self)} settings, not shown>"


def _check_launch_folders(env: dict[str, str], folder: Path) -> None:
    """A launch deletes and replaces files in some of its folders. After following links, each one must be
    inside `folder`, the test's own folder."""
    places = {name: value for name, value in env.items() if FOLDER_SETTING.fullmatch(name) and value}
    if not env.get("CUTEAFD_NAMESPACE_ROOT"):
        raise ValueError("a launch without a namespace would probe the host's SparkNest")
    places["the namespace's hf-home"] = os.path.join(env["CUTEAFD_NAMESPACE_ROOT"], "hf-home")
    # The checkout's peerswarm.sh can use PEERSWARM_CACHES. A copied launcher doesn't have that file.
    cache = env.get("CUTEAFD_CACHE_ROOT") or env.get("PEERSWARM_CACHES") or os.path.join(env["HOME"], LAUNCH_CACHE)
    for name in ("builds", "run-config", "wip-run", "wip-slots"):
        places[f"the cache's {name}"] = os.path.join(cache, name)
    for name, value in places.items():
        if not os.path.isabs(value) or not Path(value).resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"{name} isn't inside the test's own folder")


@functools.lru_cache(maxsize=None)
def _launchers_find_programs_in_path() -> bool:
    """Whether the launch scripts find docker and ssh only through PATH, and never change it."""
    scripts = [ROOT / "run.sh", ROOT / "scripts/launch/run-family.sh", *(ROOT / "scripts/lib" / name for name in (
        "release-common.sh", "peerswarm.sh", "cdi-gpus.sh", "family-keys.sh", "attention-placement.sh"))]
    other_way = re.compile(r"(?<![\w.~])/(?:[\w.-]+/)*(?:docker|ssh)(?![\w./-])|\bcommand -p\b|^\s*(?:export )?PATH=", re.MULTILINE)
    return not any(other_way.search(script.read_text()) for script in scripts)


def _check_launch(env: dict[str, str], folder: Path) -> None:
    """Check a launch before it starts. It may only write to or delete from `folder`, the test's own folder,
    and its docker and ssh must be the test's own fakes."""
    _check_launch_folders(env, folder)
    for name in ("docker", "ssh"):
        found = shutil.which(name, path=env["PATH"])
        if found is None or not Path(found).resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"{name} isn't the test's own fake")
    if not _launchers_find_programs_in_path():
        raise ValueError("a launch script can find docker or ssh without PATH")


def _launch_environment(folder: Path, settings: dict[str, str]) -> _LaunchEnvironment:
    """The settings for a launch in `folder`, the test's own folder: `settings`, LAUNCH_SETTINGS from this
    process, and the launch's own folders and made-up host files. It never looks for a model online, and its
    Python doesn't write bytecode into the checkout."""
    from launcher_sandbox import FAKE_GPU_UUIDS
    temporary, inputs = folder / "launch-tmp", folder / "launch-inputs"
    folders = {"CUTEAFD_FUSE_SYSFS_ROOT": inputs / "fuse", "CUTEAFD_GPU_POWERD_DIR": inputs / "gpu-powerd",
               "CUTEAFD_SPARKNEST_RUN_DIR": inputs / "sparknest-run",
               # No hf-home here, so the launcher uses the fixture hub unless a test selects its own namespace.
               "CUTEAFD_NAMESPACE_ROOT": inputs / "empty-namespace"}
    for place in (temporary, *folders.values()):
        place.mkdir(parents=True, exist_ok=True)
    spec = inputs / "nvidia.yaml"
    spec.write_text("devices:\n" + "".join(f"  - name: {name}\n" for name in (*FAKE_GPU_UUIDS, "0", "1", "all")))
    return _LaunchEnvironment({name: os.environ[name] for name in LAUNCH_SETTINGS if name in os.environ}
                              | {name: str(place) for name, place in folders.items()}
                              | {"CUTEAFD_CDI_CHECK": "off", "CUTEAFD_CDI_SPECS": str(spec), "HF_HUB_OFFLINE": "1",
                                 "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
                              | settings | {"HOME": str(folder / "home"), "TMPDIR": str(temporary)})


class _LaunchCleanupError(RuntimeError):
    """A launcher's cleanup failed, so some of its processes may still be running."""


def _error_name(error: BaseException) -> str:
    """An error's type and errno name. Its own text and fields may contain settings."""
    code = errno.errorcode.get(error.errno) if isinstance(error, OSError) else None
    return f"{type(error).__name__}, {code}" if code else type(error).__name__


def _start_failure(error: BaseException) -> BaseException:
    """A new error to raise instead of `error`, which was raised while starting a launcher. Its text, fields
    and traceback can all contain settings, so this copies only its type and errno."""
    if isinstance(error, KeyboardInterrupt):
        return KeyboardInterrupt()
    if isinstance(error, SystemExit):
        return SystemExit(error.code if error.code is None or isinstance(error.code, int) else 1)
    if isinstance(error, OSError) and error.errno in errno.errorcode:
        return OSError(error.errno, os.strerror(error.errno))  # Python picks the matching type, such as FileNotFoundError.
    return RuntimeError(f"couldn't start the launcher ({_error_name(error)})")


def _stop_session(process: subprocess.Popen) -> list[str]:
    """Stop everything in a launcher's session, then stop and reap the launcher, even if something fails.
    Returns what failed. After any failure, its other processes may still be running."""
    if process.returncode is not None:
        return ["the launcher was already reaped, so its session couldn't be checked"]
    problems = []
    try:
        deadline = time.monotonic() + LAUNCH_CLEANUP_SECONDS
        while not problems and (running := _session_processes(process.pid)):
            if time.monotonic() >= deadline:
                problems.append(f"still running after {LAUNCH_CLEANUP_SECONDS} s: {len(running)}")
                break
            for pid in running:
                try:
                    _stop_in_session(pid, process.pid)
                except Exception as error:
                    problems.append(f"couldn't stop a process ({_error_name(error)})")
            time.sleep(0.02)
    except Exception as error:
        problems.append(f"couldn't list its processes ({_error_name(error)})")
    finally:
        # Nothing has reaped the launcher yet, so its ID is still its own.
        for finish in (process.kill, lambda: process.wait(timeout=LAUNCH_CLEANUP_SECONDS)):
            try:
                finish()
            except Exception as error:
                problems.append(f"couldn't stop and reap the launcher ({_error_name(error)})")
    return problems


def _run_launcher(command: list[str], *, env: dict[str, str], stdout, stderr,
                  seconds: float = LAUNCH_HANG_SECONDS) -> subprocess.CompletedProcess:
    """Run `command` in its own session. If it runs longer than `seconds`, stop everything in that
    session, then raise TimeoutExpired. Killing its process group isn't enough, because `timeout`
    starts another one. If the cleanup fails too, the error says so and keeps the first one."""
    env = _LaunchEnvironment(env)
    # `subprocess` keeps copies of the settings in its own local variables, and its errors can contain them.
    # A new error is raised outside `except`, so it doesn't keep the old one, even as a hidden context.
    failure = None
    try:
        process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
    except BaseException as error:
        failure = _start_failure(error)
    if failure is not None:
        raise failure
    reason = None
    try:
        code = process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        reason = subprocess.TimeoutExpired(command, seconds)
    except BaseException as error:
        reason = error
    if reason is None:
        return subprocess.CompletedProcess(command, code)
    problems = _stop_session(process)
    if problems:
        text = "the launcher's cleanup failed, so some of its processes may still be running: " + "; ".join(problems)
        if isinstance(reason, Exception):
            reason = ExceptionGroup("the launcher was stopped, and its cleanup failed", [reason, _LaunchCleanupError(text)])
        else:
            reason.add_note(text)  # It still stops the test run as usual.
    raise reason


def _launched_handle(name: str, pid: int, session: int, parent: int) -> int:
    """A handle for a process that a test launched, checked by its session and parent."""
    handle = _handle_in_session(pid, session)
    assert handle is not None, f"{name} stopped, or left the launcher's session, before its handle was opened"
    try:
        actual = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[1])
        stopped = _has_exited(handle)  # If it's still running, the parent above is its own.
    except OSError:
        actual, stopped = None, True
    if stopped or actual != parent:
        os.close(handle)
        raise AssertionError(f"{name} stopped while its handle was opened" if stopped else f"{name} has the wrong parent")
    return handle


# A child in the launcher's process group, then one that `timeout` runs in another group. Each ends by
# itself within 30 s, even if the cleanup is broken.
STUCK_LAUNCHER = """
sleep 30 & echo "child $!" >> "$1"
timeout 30 bash -c 'echo "grandchild $$" >> "$1"; exec sleep 30' _ "$1" & echo "timeout $!" >> "$1"
echo "launcher $$" >> "$1"; wait"""
STUCK_PARENTS = {"launcher": None, "child": "launcher", "timeout": "launcher", "grandchild": "timeout"}


def _open_stuck_handles(started: Path, handles: dict[str, int]) -> dict[str, int]:
    """Open a handle for each process in STUCK_LAUNCHER while it's running. Returns their IDs."""
    deadline = time.monotonic() + 4
    while not started.exists() or started.read_text().count("\n") < len(STUCK_PARENTS):
        assert time.monotonic() < deadline, "the processes didn't all start"
        time.sleep(0.02)
    pids = {name: int(pid) for name, pid in (line.split() for line in started.read_text().splitlines())}
    assert set(pids) == set(STUCK_PARENTS) and len(set(pids.values())) == len(pids), "the processes aren't all different"
    for name, parent in STUCK_PARENTS.items():
        handles[name] = _launched_handle(name, pids[name], pids["launcher"], pids[parent] if parent else os.getpid())
    return pids


def _still_running(handles: dict[str, int], seconds: float) -> list[str]:
    """Wait up to `seconds` for every process, then return the names of those still running."""
    deadline = time.monotonic() + seconds
    return sorted(name for name, handle in handles.items()
                  if not _has_exited(handle, max(0.0, deadline - time.monotonic())))


def _stop_handles(handles: dict[str, int]) -> None:
    """Stop every process that's still running. This uses only the handles, so it can't stop any other process."""
    try:
        for handle in handles.values():
            _stop(handle)
        left = _still_running(handles, 10)
    finally:
        for handle in handles.values():
            os.close(handle)
    assert not left, f"couldn't stop: {left}"


def _assert_launcher_is_gone(handle: int) -> None:
    assert _has_exited(handle, 5), "the launcher is still running"
    try:
        os.waitid(3, handle, os.WEXITED | os.WNOHANG | os.WNOWAIT)  # 3 is P_PIDFD, which some Python builds don't have.
    except ChildProcessError:
        return
    raise AssertionError("the launcher wasn't reaped")


@contextlib.contextmanager
def _stuck_launcher(tmp_path: Path):
    """A running launcher, its processes' IDs and their handles. Anything left is stopped at the end."""
    started, handles = tmp_path / "started", {}
    process = subprocess.Popen(["bash", "-c", STUCK_LAUNCHER, "launcher", str(started)],
                               env={"PATH": os.environ["PATH"]}, start_new_session=True)
    try:
        yield process, _open_stuck_handles(started, handles), handles
    finally:
        try:
            _stop_handles(handles)
        finally:
            process.kill()  # If it's already reaped, this does nothing.
            process.wait(timeout=10)


def test_a_finished_launcher_returns_its_exit_code(tmp_path: Path) -> None:
    with (tmp_path / "output").open("wb") as output:
        result = _run_launcher(["bash", "-c", "echo done; exit 3"], env={"PATH": os.environ["PATH"]}, stdout=output, stderr=output)
    assert (result.returncode, (tmp_path / "output").read_text()) == (3, "done\n")


def _made_up_key() -> str:
    return "-".join(["made", "up", "launcher", "key"])  # So source lines in a report don't contain it.


def _everything_kept_by(error: BaseException) -> str:
    """The text, fields and notes of an error and every error linked to it."""
    texts, todo, seen = [], [error], set()
    while todo:
        error = todo.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        fields = {name: getattr(error, name, None) for name in dir(error) if not name.startswith("__")}
        texts.append(f"{error} {error!r} {error.args!r} {fields!r} {getattr(error, '__notes__', None)!r}")
        todo += [linked for linked in (error.__cause__, error.__context__, *getattr(error, "exceptions", ())) if linked is not None]
    return "\n".join(texts)


def _made_up_settings(failure: str) -> dict:
    """Two made-up private settings. For some failures, one of them can't be passed to a program."""
    key = _made_up_key()
    bad = {"character": {"BAD": key + "\ud800"}, "nul": {"BAD": key + "\0"}, "name": {f"BAD={key}": key},
           "type": {"BAD": [key]}}.get(failure, {})
    return {"PATH": "/usr/bin:/bin", "MADE_UP_KEY": key, **bad}


def _fail_to_start(failure: str):
    """Stands in for Popen. It raises an error that holds the settings, from a frame that holds them too."""
    def popen(command, *, env, **options):
        env_list = [f"{name}={value}" for name, value in env.items()]
        error = {"os": OSError(errno.EACCES, env_list[-1], env_list[-1], None, env_list[-1]),
                 "interrupt": KeyboardInterrupt(env_list[-1]), "exit": SystemExit(env_list[-1])}[failure]
        error.settings = env_list
        raise error
    return popen


START_FAILURES = {"start": FileNotFoundError, "character": RuntimeError, "nul": RuntimeError, "name": RuntimeError,
                  "type": RuntimeError, "os": PermissionError, "interrupt": KeyboardInterrupt, "exit": SystemExit}


# Settings that a real run may have. None of them may reach a launch from the test run.
OUTSIDE_SETTINGS = (
    "CUTEAFD_KERNEL_CACHE_DIR",
    "CUTEAFD_BUILD_ROOT", "CUTEAFD_CACHE_ROOT", "CUTEAFD_GATE_VENV", "CUTEAFD_KACHE_CACHE_DIR", "CUTEAFD_LOCK_DIR",
    "CUTEAFD_MADE_UP_ROOT", "CUTEAFD_NAMESPACE_ROOT", "CUTEAFD_PROFILE_DIR", "CUTEAFD_REMOTE_CACHE_ROOT",
    "CUTEAFD_SITE_HUB", "CUTEAFD_SOURCE_ROOT", "CUTEAFD_TEST_BUILD_ROOT", "HF_HOME", "HOME", "PEERSWARM_CACHES",
    "PEERSWARM_MADE_UP_DIR", "PEERSWARM_ROOT", "PEERSWARM_STATE_DIR", "PROFILE_DIR", "RELEASE_PROFILE_NSYS_ROOT",
    "TMPDIR", "WIP_LAYOUT_SLOT", "WIP_ROOT", "XDG_CACHE_HOME", "XDG_STATE_HOME",
    # Launches only read these, but they must never be real folders or files.
    "CUTEAFD_CDI_SPECS", "CUTEAFD_FUSE_SYSFS_ROOT", "CUTEAFD_GPU_POWERD_DIR", "CUTEAFD_SPARKNEST_RUN_DIR")


def test_a_launcher_takes_only_the_settings_it_needs(tmp_path: Path, monkeypatch) -> None:
    unwanted = (*OUTSIDE_SETTINGS, "MADE_UP_API_KEY", "MADE_UP_SETTING", "CUTEAFD_MADE_UP_SETTING",
                "CUTEAFD_MADE_UP_TOKEN", "RELEASE_PROFILE_MADE_UP", "AWS_SECRET_ACCESS_KEY")
    for name in unwanted:
        monkeypatch.setenv(name, _made_up_key())
    env = _launch_environment(tmp_path, {"PATH": "/usr/bin:/bin", "HF_HOME": str(tmp_path / "hf"), "STUB_MADE_UP": "added"})
    assert env["STUB_MADE_UP"] == "added"
    taken = sorted(name for name, value in env.items() if value == _made_up_key())
    assert not taken, f"the launch took settings it doesn't need: {taken}"
    assert sorted(set(env) - LAUNCH_SETTINGS) == [
        "CUTEAFD_CDI_CHECK", "CUTEAFD_CDI_SPECS", "CUTEAFD_FUSE_SYSFS_ROOT", "CUTEAFD_GPU_POWERD_DIR",
        "CUTEAFD_NAMESPACE_ROOT", "CUTEAFD_SPARKNEST_RUN_DIR", "HF_HOME", "HF_HUB_OFFLINE", "HOME", "LANG", "PATH",
        "PYTHONDONTWRITEBYTECODE", "STUB_MADE_UP", "TMPDIR"]
    assert not (Path(env["CUTEAFD_NAMESPACE_ROOT"]) / "hf-home").exists()
    for name in ("CUTEAFD_CDI_SPECS", "CUTEAFD_FUSE_SYSFS_ROOT", "CUTEAFD_GPU_POWERD_DIR",
                 "CUTEAFD_NAMESPACE_ROOT", "CUTEAFD_SPARKNEST_RUN_DIR"):
        assert Path(env[name]).is_relative_to(tmp_path), f"{name} isn't the test's own"


def _files(folder: Path, folders: bool = False) -> dict[str, tuple]:
    """Every file in `folder`, with its contents and when it last changed. With `folders`, this includes
    folders, so it finds files that were made and then deleted."""
    return {str(path.relative_to(folder)): (path.read_bytes() if path.is_file() else None, path.stat().st_mtime_ns)
            for path in sorted((folder, *folder.rglob("*"))) if path.is_file() or (folders and path.is_dir())}


def _build_wip_native_fixture(path: Path) -> Path:
    exports = ('_mlir_cuteafd_vision_attention_d64_cuda_init', '_mlir_cuteafd_vision_attention_d72_cuda_init',
               'cuteafd_audio_create', '_mlir_cuteafd_audio_layer_norm_1024_1_1_cuda_init',
               'cuteafd_pcm_create', '_mlir_cuteafd_audio_pcm_causal_conv7_h256_cuda_init')
    subprocess.run(['cc', '-shared', '-fPIC', '-x', 'c', '-', '-o', str(path)],
                   input=''.join(f'void {name}(void) {{}}\n' for name in exports), text=True, check=True)
    return path


def _family_launch_result(tmp_path: Path, family_config: dict, model: str, keys: str,
                          physical_gpus: tuple[int, ...] | None = None, *, preflight_error: bool = False,
                          busy_gpus: tuple[int, ...] = (), plan_rtx_bytes: int | None = None,
                          restart: bool = False, preferred_ranks: int | None = None,
                          gpu_free_mib: int = 97000, gpu_total_mib: int = 98304,
                          cuda_total_bytes: int | None = None,
                          container_pids: tuple[int, ...] = (),
                          gpu_allocations: tuple[tuple[int, int], ...] = (),
                          previous_peers: str | None = None,
                          previous_cmd: list[str] | None = None,
                          encoder_plan: dict | None = None,
                          extra_args: tuple[str, ...] = (), with_nest: bool = True,
                          extra_env: dict[str, str] | None = None,
                          program_manifest: dict | None = None,
                          deployment_overrides: dict | None = None,
                          probe_fails: bool = False, root_launcher: bool = False,
                          checkpoint_source: Path | None = None,
                          execute_workers: bool = False,
                          native_fixture: Path | None = None,
                          addendum: dict | None = None,
                          stage_qwen4_dflash2: bool = True,
                          stage_ling33_dspark: bool = False,
                          stage_lfm3_dflash2: bool = True,
                          spark_inventory: int | None = None,
                          saves_at_stop: Path | None = None,
                          launch_timeout: int = LAUNCH_HANG_SECONDS) -> subprocess.CompletedProcess[str]:
    """Run the real run-family.sh up to its docker calls (docker/ssh/nest/curl are stubs
    that print their argv) and return what it would launch. nvidia-smi reports
    PHYSICAL_GPUS (default 0 and 1, V4.1 0 alone; BUSY_GPUS with 2 GiB free); the deployment plan charges each
    coordinator GPU PLAN_RTX_BYTES of fixed owners (default 8 GiB)."""
    repo = tmp_path / "repo"
    (repo / "scripts" / "lib").mkdir(parents=True)
    (repo / "scripts" / "launch").mkdir(parents=True)
    if root_launcher:
        copy_input(ROOT / "run.sh", repo / "run.sh")
    copy_input(ROOT / "scripts" / "launch" / "run-family.sh", repo / "scripts" / "launch")
    copy_input(ROOT / "scripts" / "launch" / "preflight-native-media.py", repo / "scripts" / "launch")
    copy_input(ROOT / "scripts" / "launch" / "preflight-fp8-bf16.py", repo / "scripts" / "launch")
    copy_input(ROOT / "scripts" / "launch" / "spark-memory-probe.py", repo / "scripts" / "launch")
    copy_input(ROOT / "scripts" / "lib" / "checkpoint-family.py", repo / "scripts" / "lib")
    copy_input(ROOT / "scripts" / "lib" / "release-common.sh", repo / "scripts" / "lib")
    from launcher_sandbox import stub_cuda_capacity
    stub_cuda_capacity(repo / "scripts/lib/release-common.sh",
                       cuda_total_bytes if cuda_total_bytes is not None else gpu_total_mib * 2**20)
    copy_input(ROOT / "scripts" / "lib" / "cdi-gpus.sh", repo / "scripts" / "lib")
    copy_input(ROOT / "scripts" / "lib" / "coordinator-gpus.py", repo / "scripts" / "lib")
    copy_input(ROOT / "scripts" / "lib" / "cleanup-markers.py", repo / "scripts" / "lib")
    copy_input(ROOT / "scripts" / "lib" / "nest-availability.py", repo / "scripts" / "lib")
    # release-common.sh stages serving_capacity.rs through shared_inputs.
    native_v41 = family_config.get("model_type") == "deepseek_v41"
    if native_v41:
        programs = Path("rust/crates/cuteafd-core/src/coordinator_programs.rs")
        copy_input(ROOT / programs, repo / programs)
        (repo / "scripts" / "build").mkdir(exist_ok=True)
        (repo / "scripts" / "build" / "verify-sparkinfer-source.py").write_text("print('test-pin')\n")
    wip = "--wip" in extra_args
    exact_count = 0 if "EXPERT_BACKEND=local" in keys else 1
    for line in keys.splitlines():
        if line.startswith("SPARK_COUNT="):
            exact_count = int(line.split("=", 1)[1])
    if encoder_plan is not None:
        encoder_plan = {**encoder_plan, "spark_ranks": exact_count}
    if wip:
        (repo / "scripts" / "build").mkdir(exist_ok=True)
        (repo / "scripts" / "build" / "verify-sparkinfer-source.py").write_text("print('test-pin')\n")
    hf = tmp_path / "hf"
    _snapshot(hf, model, family_config, "a" * 40 if native_v41 else "abc")
    if addendum is not None:
        (hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / "abc" / "cuteafd.json").write_text(json.dumps(addendum))
    if family_config.get("model_type") == "mimo_v2":
        (hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots/abc/dflash").mkdir(exist_ok=True)

    if "CORE_VIEW=k6-compact" in keys:
        selected = hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / ("a" * 40 if native_v41 else "abc")
        (selected / "config.k6.json").write_text(json.dumps(family_config))
    if "CORE_VIEW=k8-compact" in keys:
        selected = hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / ("a" * 40 if native_v41 else "abc")
        (selected / "config.k8.json").write_text(json.dumps(family_config))
    if "SPECULATOR_MODEL_ID=test/draft" in keys:
        _snapshot(hf, "test/draft", {"speculators_model_type":"dspark"})
    if model == "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC" and not (
            hf / "hub/models--Inferact--Kimi-K3.1-Pro-DSpark").exists():
        _snapshot(hf, "Inferact/Kimi-K3.1-Pro-DSpark", {"speculators_model_type": "dspark"},
                  "c197a09072916cf63172df2d9d4baef0b77ed83a")
    if checkpoint_source is not None:
        staged = hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / ("a" * 40 if native_v41 else "abc")
        # Header fixtures have huge sparse tensor payloads; never materialize them.
        for child in staged.iterdir():
            if child.is_file():
                child.unlink()
        shutil.copytree(checkpoint_source, staged, dirs_exist_ok=True, copy_function=os.link)
    if family_config.get("model_type") == "glm_moe_dsa" and not (hf / "hub/models--incoai--GLM-5.3-DFlash2").exists():
        _snapshot(hf, "incoai/GLM-5.3-DFlash2", {"architectures": ["DFlash2DraftModel"]})
    if stage_ling33_dspark:
        _snapshot(hf, "inclusionAI/Ling-3.3-flash-dspark", _ling33_config("-dspark"),
                  "75169994ab632375fed7c84011b090390ab04abc")
    if stage_lfm3_dflash2 and (family_config.get("model_type") == "lfm3" or "SIDECAR_LFM3=" in keys):
        _snapshot(hf, "LiquidAI/LFM3-1.7B-DFlash2", {"architectures": ["DFlash2DraftLfm3"]},
                  "2e5428869729d8afd7824b06d88c531d06593a92")
    if family_config.get("model_type") == "glm_loop":
        _snapshot(hf, "Inferact/GLM-5.4-DFlash2", {"architectures": ["DFlash2DraftModel"]},
                  "428b793910c9be5b32fe2113d88fd7c65943a44d")
    if family_config.get("model_type") == "inkling2_loop" and not (
            hf / "hub/models--incoai--Inkling-2-Mini-DFlash2").exists():
        _snapshot(hf, "incoai/Inkling-2-Mini-DFlash2", {"architectures": ["DFlash2DraftModel"]},
                  "4f9088ea66c21f2b99ed657d1941c306b03e84d2")
    if family_config.get("model_type") == "muse_spark" and not (
            hf / "hub/models--nvidia--Muse-Spark-Open-816B-A42B-DFlash2").exists():
        # Muse's plan reads the drafter it charges, so stage the shipped
        # DFlash2 drafter's header-exact config (the same fixture the loader
        # test uses) at the revision the shipped config names.
        _snapshot(hf, "nvidia/Muse-Spark-Open-816B-A42B-DFlash2",
                  json.loads((ROOT / "rust/crates/cuteafd-family-muse-spark/src/families/muse_spark/fixtures"
                              "/drafters/nvidia.json").read_text()),
                  "22e2669e4c60689f9bff0749a34d9d8e59ce7cd6")
    if family_config.get("model_type") == "muse_glimmer" and not (
            hf / "hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant").exists():
        _snapshot(hf, "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
                  {"architectures": ["DFlash2DraftModel"]},
                  "29586efd3008f8df8f0c6fd573ec283e3cd85e43")
    if (stage_qwen4_dflash2 and model == "Qwen/Qwen4-35B-A3B-FP8"
            and not (hf / "hub/models--RadixArk--Qwen4-35B-A3B-Dflash2").exists()):
        _snapshot(hf, "RadixArk/Qwen4-35B-A3B-Dflash2",
                  json.loads((ROOT / "rust/crates/cuteafd-loader/tests/fixtures"
                              "/qwen4_dflash2_config.json").read_text()),
                  "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8")
    if family_config.get("model_type") == "glm5_next" and (extra_env or {}).get("STUB_REAL_PLANNER"):
        # Split DFlash admission reads the draft config and tensor headers.
        cache = "models--incoai--GLM-5.3-Flash-DFlash2"
        staged = hf / "hub" / cache
        if not staged.exists():
            source = Path(extra_env["STUB_REAL_HF_HOME"]) / "hub" / cache
            staged.symlink_to(source.resolve(strict=True), target_is_directory=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Launcher tests model an idle host, independent of real API listeners.
    (bin_dir / "ss").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "ss").chmod(0o755)
    if native_fixture is None and wip:
        native_fixture = _build_wip_native_fixture(tmp_path / 'fixture-native.so')
    audio_backend = ("pcm-bf16-aot-v1" if family_config.get("model_type") == "muse_spark" else
                     "mimo_audio_fp32_v1/cuda13000/cufft12000/cublas13.0.0/cute_aot_sm121/export" + "cd" * 32)
    stub_log = serialized_stub_log(tmp_path / "stub-stderr.lock")
    for tool in ("docker", "ssh", "nest") if with_nest else ("docker", "ssh"):
        # Serialize stub stderr logging with flock: concurrent worker legs
        # share one stderr fd, and bash's printf builtin flushes stdio across
        # multiple write(2) calls for multiline args (declare -f) or long
        # lines (2016 B on Homebrew bash 5.3.20, 4096 B on system bash).
        (bin_dir / tool).write_text('#!/usr/bin/env bash\n' + stub_log
                                    # The launch preflight's container checks: STUB_SSH_DOWN is unreachable,
                                    # STUB_CONTAINER_PRESENT is still listed on every host.
                                    + ('case "$*" in *"docker ps -aq --filter name=^"*) '
                                       '[[ -z "${STUB_SSH_DOWN:-}" || " $* " != *" $STUB_SSH_DOWN "* ]] || exit 255; '
                                       '[[ -z "${STUB_CONTAINER_PRESENT:-}" ]] || echo "$STUB_CONTAINER_PRESENT"; exit 0 ;; esac\n'
                                       if tool == "ssh" else '')
                                    # SparkNest's view for the availability check (STUB_NEST_JSON answers it).
                                    + ('case "$*" in "--json status"|"--json ls "*) '
                                       '[[ -z "${STUB_NEST_JSON:-}" ]] || exec python3 "$STUB_NEST_JSON" "$@"; '
                                       'echo \'{"nodes": []}\'; exit 0 ;; esac\n'
                                       if tool == "nest" else '')
                                    + ('case "$*" in *"python3 -I -"*) echo ' + repr(json.dumps({"bytes": 124211863552, "boot_id": "fixture", "age_seconds": 0, "cached": False})) + '; exit 0 ;; esac\n' if tool == "ssh" else '')
                                    + ('case "$*" in *"docker run --rm"*"python3"*) exit 2 ;; esac\n'
                                       if preflight_error and tool == "ssh" else '') +
                                    'case "$*" in *"docker logs"*) echo "${STUB_WORKER_READY:-worker bootstrap ready}"; echo "vision encoder ready"; '
                                    'printf "audio encoder ready \\033[3mbackend\\033[0m\\033[2m=\\033[0m%s\\n" '
                                    '"${STUB_AUDIO_BACKEND:-' + audio_backend + '}" ;; esac\n' +
                                    ('case "$*" in image\\ inspect*) echo test-pin ;; '
                                     'cp\\ *) dst="${@: -1}"; mkdir -p "$dst"; '
                                     'touch "$dst/cuteafd" "$dst/release-entrypoint.sh"; '
                                     f'cp {shlex.quote(str(native_fixture))} "$dst/libcuteafd_native.so"; '
                                     'if [[ "$2" == *verify-sparkinfer-source.py ]]; then printf "print(42)\\n" > "$dst/verify-sparkinfer-source.py"; fi ;; esac\n'
                                     if tool == "docker" and wip else '') +
                                    (f"case \"$*\" in *\"cuteafd plan\"*) echo '{{\"spark_ranks\":{preferred_ranks}}}' ;; esac\n"
                                     if tool == "docker" and preferred_ranks is not None and encoder_plan is None else '') +
                                    ('case "$*" in *"cuteafd plan"*) n=1; prev=""; for a in "$@"; do '
                                     '[[ "$prev" != --spark-ranks ]] || n="$a"; prev="$a"; done; '
                                     'printf \'{"spark_ranks":%s}\\n\' "$n" ;; esac\n'
                                     if tool == "docker" and preferred_ranks is None and encoder_plan is None and not native_v41 else '') +
                                    (f"case \"$*\" in *\"cuteafd plan\"*) printf '%s\\n' '{json.dumps(encoder_plan)}' ;; esac\n"
                                     if tool == "docker" and encoder_plan is not None else '') +
                                    ("case \"$*\" in top*) printf '%s\\n' PID " +
                                     " ".join(map(str, container_pids)) + " ;; esac\n"
                                     if tool == "docker" and container_pids else '') +
                                    (f"case \"$*\" in inspect*) echo '[\"serve-qwen4\",\"--peers\",\"{previous_peers}\"]' ;; esac\n"
                                     if tool == "docker" and previous_peers is not None else '') +
                                    ((f"coord_removed={shlex.quote(str(tmp_path / 'coord-removed'))}\n"
                                      f"coord_events={shlex.quote(str(tmp_path / 'coord-events.log'))}\n"
                                      'case "$*" in\n'
                                      '  rm\\ *cuteafd-coordinator*) echo rm >> "$coord_events"; touch "$coord_removed" ;;\n'
                                      '  inspect\\ *Config.Cmd*) echo inspect >> "$coord_events"; '
                                      'if [[ -f "$coord_removed" ]]; then exit 1; fi; '
                                      f'printf \'%s\\n\' {shlex.quote(json.dumps(previous_cmd))} ;;\n'
                                      'esac\n')
                                     if tool == "docker" and previous_cmd is not None else ''))
        if tool == "ssh" and execute_workers:
            with (bin_dir / tool).open("a") as stream:
                stream.write('if [[ "$*" == *"release_hub_mounts ()"* ]]; then while [[ "$1" == -* ]]; do shift 2; done; shift; command="$*"; '
                             'if [[ -n "${STUB_REMOTE_HF_HOME:-}" ]]; then command="${command//${HF_HOME}/${STUB_REMOTE_HF_HOME}}"; fi; '
                             'if [[ -n "${STUB_REMOTE_HOME:-}" ]]; then unset CUTEAFD_KERNEL_CACHE_DIR; '
                             'export HOME="$STUB_REMOTE_HOME" XDG_CACHE_HOME="${STUB_REMOTE_XDG:-}"; fi; '
                             'exec bash -c "$command"; fi\n')
        if tool == "ssh" and wip:
            with (bin_dir / tool).open("a") as stream:
                stream.write(
                    'if [[ "$*" != *"release_hub_mounts ()"* ]]; then\n'
                    '  while [[ $# -gt 0 ]]; do\n'
                    '    case "$1" in -o|-F) shift 2 ;; -T|-n) shift ;; *) break ;; esac\n'
                    '  done\n'
                    '  if [[ $# -ge 4 && "$2" == bash && "$3" == -s && "$4" == -- ]]; then\n'
                    '    shift 4\n'
                    '    if [[ $# -eq 15 && "$6" != __none__ && "${14}" == 0 && "${15}" =~ ^(none|[0-9a-f]{64})$ ]]; then\n'
                    '      printf \'WIP_STAGED_LAYOUT_SLOT=%s@0123456789abcdef\\n\' "$8"\n'
                    '    elif [[ $# -eq 8 && "$5" != __none__ ]]; then\n'
                    '      printf \'WIP_STAGED_LAYOUT_SLOT=%s@0123456789abcdef\\n\' "$5"\n'
                    '    fi\n'
                    '    exit 0\n'
                    '  fi\n'
                    'fi\n'
                )
        if tool == "ssh" and native_v41:
            with (bin_dir / tool).open("a") as stream:
                stream.write('case "$*" in *spark_tp_roles*|*"python3 -"*"tp"[1-8]*) echo "${STUB_SPARK_ROLES:-tp2}" ;; *"docker container inspect"*) exit 1 ;; esac\n')
        if tool == "docker":
            stub = (bin_dir / tool).read_text()
            intercept = DOCKER_STARTED_CONTAINER + ('case "$*" in *" plan "*"--resolve-settings-only"*|*" plan "*"--deployment"*) exec python3 "$STUB_DEPLOYMENT" "$@" ;; '
                         'logs\\ *) [[ -z "${STUB_COORDINATOR_LOGS:-}" ]] || printf "%s\\n" "$STUB_COORDINATOR_LOGS"; '
                         'exit "${STUB_COORDINATOR_LOGS_EXIT:-0}" ;; esac\n')
            if saves_at_stop is not None:
                # A coordinator runs and writes this file when it is asked to stop; killed, it writes nothing.
                saved, running = shlex.quote(str(saves_at_stop)), shlex.quote(str(tmp_path / "old-server-runs"))
                (tmp_path / "old-server-runs").touch()
                intercept += (f'case "$*" in *cuteafd-coordinator*) case "$*" in container\\ inspect*) [[ -e {running} ]]; exit ;; '
                              f'inspect*State.Running*) [[ -e {running} ]] && echo true; exit ;; '
                              f'stop\\ *) [[ ! -e {running} ]] || {{ rm {running}; mkdir -p "$(dirname {saved})"; echo "{{}}" > {saved}; }}; exit 0 ;; '
                              f'rm\\ *) rm -f {running}; exit 0 ;; esac ;; esac\n')
            if native_fixture is not None and not wip:
                intercept += ('case "$*" in *"python3"*"/opt/cuteafd/lib/libcuteafd_native.so RELEASE"*) '
                              'while [[ $1 != /opt/cuteafd/lib/libcuteafd_native.so ]]; do shift; done; shift; '
                              f'exec python3 - {shlex.quote(str(native_fixture))} "$@" ;; esac\n')
            if probe_fails:
                # A slot binary that predates the family's serve command rejects it.
                intercept += 'case "$*" in *"/opt/cuteafd-serve-probe"*) exit 2 ;; esac\n'
            stub = stub.replace('case "$*" in', intercept + 'case "$*" in', 1)
            if native_v41:
                stub += ('case "$*" in container\\ inspect*|inspect\\ *) ' + ('if [[ "$*" == *-wip* ]]; then exit 0; else exit 1; fi' if wip else 'exit 1') + ' ;; image\\ inspect*) echo test-pin ;; esac\n'
                         'case "$*" in *"cuteafd plan"*) printf \'{"spark_ranks":%s,"prefill_unit_rows":4096,"prefill_waves":1,"prefill_span_rows":4096}\\n\' '
                         '"$STUB_SPARK_COUNT" ;; esac\n')
            if program_manifest is None:
                stub += 'case "$*" in *"PROGRAMS.json"*) exit 1 ;; esac\n'
            else:
                manifest_path = tmp_path / "PROGRAMS.json"
                manifest_path.write_text(json.dumps(program_manifest))
                stub += '''case "$*" in *"PROGRAMS.json"*)
while [[ $1 != -c ]]; do shift; done
code="${2//\\/opt\\/cuteafd\\/share\\/PROGRAMS.json/$STUB_PROGRAMS}"
shift 2
exec python3 -c "$code" "$@"
;; esac
'''
            (bin_dir / tool).write_text(stub)
        (bin_dir / tool).chmod(0o755)
    (bin_dir / "curl").write_text('#!/usr/bin/env bash\nprintf \'%s\\n\' \'{"data":[{"id":"test/model"}]}\'\n')
    (bin_dir / "curl").chmod(0o755)
    from launcher_sandbox import fake_gpus, fake_nvidia_smi
    fake_nvidia_smi(bin_dir)
    if physical_gpus is None:
        physical_gpus = (0,) if native_v41 else (0, 1)
    gpus = fake_gpus(max(physical_gpus) + 1, gpu_total_mib, gpu_free_mib, busy_gpus,
                     tuple((0, pid, mib) for pid, mib in gpu_allocations))
    gpus = [gpu for gpu in gpus if gpu["index"] in physical_gpus]
    if native_v41:
        (bin_dir / "curl").write_text(
            '#!/usr/bin/env bash\nprintf \'{"object":"list","data":[{"id":"%s"}]}\\n\' '
            '"${STUB_SERVED_MODEL_ID:-deepseek-ai/DeepSeek-V4.1-Flash}"\n')
    deployment_stub = tmp_path / "deployment-stub.py"
    import inspect
    from launcher_sandbox import fake_lfm3_sizing, fake_resolved_settings
    deployment_stub.write_text(inspect.getsource(fake_lfm3_sizing) + inspect.getsource(fake_resolved_settings) + "\n" + """import json, os, re, subprocess, sys
args = sys.argv[1:]
def check_exl3_prefill(request):
    # Request::check_checkpoint permits both codebooks for GLM Flash and Qwen4 MoE.
    checkpoint = json.loads(os.environ["STUB_CHECKPOINT"])
    qcfg = checkpoint.get("quantization_config") or {}
    codebook = "mul1" if checkpoint.get("model_type") == "deepseek_v41" and qcfg.get("quant_method") != "fitq" else "fitq"
    declared = "fitq" if qcfg.get("quant_method") == "fitq" else qcfg.get("codebook")
    mul1 = declared == "mul1" and checkpoint.get("model_type") in ("glm5_next", "glm5_flash", "qwen4_moe")
    if request == "int8" and declared != codebook and not mul1:
        print("Error: test/model: EXL3_PREFILL=int8 needs int8 prefill programs", file=sys.stderr)
        sys.exit(2)
    # Request::from_str: a part given twice, and rtx and sparks apart, are refused.
    items = [item.split(":", 1) for item in (request or "").split(",") if ":" in item]
    names = [part for part, _ in items]
    modes = dict(items)
    refused = next((f"{part} given twice" for part in names if names.count(part) > 1), None)
    if refused is None and modes.get("rtx", modes.get("sparks")) != modes.get("sparks", modes.get("rtx")):
        refused = f"rtx:{modes['rtx']} and sparks:{modes['sparks']} differ"
    if refused:
        print(f"Error: EXL3_PREFILL must be auto, int8 or exact, or part:mode items separated by commas, got {request!r}: {refused}", file=sys.stderr)
        sys.exit(2)
def check_exl3_decode(request):
    # fitq_decode::Request::check_checkpoint: Qwen4 MoE, GLM 5.3 Flash, Hy4-flash,
    # NemoChonk, GLM-5.4 and Ling-3.3 FITQ 2.0 (core and/or routed), and
    # Muse-Glimmer FITQ 2.0 (core-only via int8 / core:int8 / core:int8,rtx:exact).
    if request in (None, "", "auto", "exact"):
        return
    if request not in ("int8",):
        parts = [item.split(":", 1) for item in request.split(",") if ":" in item]
        if not parts or len(parts) != len(request.split(",")):
            print(f"Error: EXL3_DECODE must be auto, exact or int8, or part:mode items, got {request!r}", file=sys.stderr)
            sys.exit(2)
        names = [p for p, _ in parts]
        modes = dict(parts)
        if any(p not in ("core", "rtx", "sparks") or m not in ("auto", "exact", "int8") for p, m in parts):
            print(f"Error: EXL3_DECODE invalid part:mode {request!r}", file=sys.stderr)
            sys.exit(2)
        if any(names.count(p) > 1 for p in names) or modes.get("rtx", modes.get("sparks")) != modes.get("sparks", modes.get("rtx")):
            print(f"Error: EXL3_DECODE conflicting parts {request!r}", file=sys.stderr)
            sys.exit(2)
        core_i8 = modes.get("core") == "int8"
        routed_i8 = (modes.get("rtx") or modes.get("sparks")) == "int8"
    else:
        core_i8 = True
        routed_i8 = True
    if not (core_i8 or routed_i8):
        return
    checkpoint = json.loads(os.environ["STUB_CHECKPOINT"])
    model_type = checkpoint.get("model_type")
    if model_type is None and "gdp" in checkpoint and "hybrid_layer_pattern" in checkpoint:
        model_type = "nemochonk"
    qcfg = checkpoint.get("quantization_config") or {}
    codebook = "fitq" if qcfg.get("quant_method") == "fitq" else qcfg.get("codebook")
    if model_type == "deepseek_v41" and (codebook == "fitq" or (codebook == "mul1" and routed_i8 and not core_i8)):
        return
    if model_type == "muse_glimmer" and codebook == "fitq":
        if not core_i8:
            print(f"Error: test/model: EXL3_DECODE={request} asks for routed int8 decode, and muse_glimmer is a dense model", file=sys.stderr)
            sys.exit(2)
        return
    if model_type in ("qwen4_moe", "nemochonk", "glm5_next", "glm5_flash", "hy_v4_flash", "glm_loop", "ling33") and codebook == "fitq":
        if model_type in ("glm5_next", "glm5_flash") and "--sparks" in args:
            sparks = args[args.index("--sparks") + 1]
            if sparks not in ("0", ""):
                print(f"Error: EXL3_DECODE={request} refused: experts on Sparks have no int8 decode path yet", file=sys.stderr)
                sys.exit(2)
        return
    print(f"Error: test/model: EXL3_DECODE={request} needs int8 decode programs; set EXL3_DECODE to exact", file=sys.stderr)
    sys.exit(2)
if "--exl3-decode" in args:
    check_exl3_decode(args[args.index("--exl3-decode") + 1])
if "--resolve-settings-only" in args:
    from pathlib import Path
    checkpoint = json.loads(os.environ["STUB_CHECKPOINT"])
    if checkpoint.get("model_type") == "deepseek_v41" and checkpoint.get("quantization_config", {}).get("quant_method") == "fitq":
        drafts = args[args.index("--speculator") + 1] == "dspark"
        assert drafts == ("--drafter-snapshot" in args)
        if drafts:  # what the planner checks of a drafter, in short
            drafter = Path(args[args.index("--drafter-snapshot") + 1])
            named = json.loads((drafter / "model.safetensors.index.json").read_text())["weight_map"] if (drafter / "model.safetensors.index.json").is_file() else {}
            shards = {shard for name, shard in named.items() if name.startswith("mtp.")}
            absent = sorted(file for file in {"config.json", "model.safetensors.index.json", *shards} if not (drafter / file).is_file())
            stages = {name.split(".")[1] for name in named if name.startswith("mtp.")}
            wrong = f"lacks {', '.join(absent)}" if absent else "inventory count mismatch" if stages != {"0", "1", "2"} else \
                "pairing mismatch: hidden_size" if "hidden_size" in json.loads((drafter / "config.json").read_text()) else ""
            if wrong:
                print(f"Error: drafter {drafter} {wrong}", file=sys.stderr)
                sys.exit(2)
        if "--exl3-prefill" not in args:
            print(json.dumps(dict(speculator="off")))
            sys.exit(0)
    if "--exl3-prefill" in args or "--exl3-decode" in args:
        if "--exl3-prefill" in args:
            check_exl3_prefill(args[args.index("--exl3-prefill") + 1])
        print(json.dumps(dict(speculator="off")))
        sys.exit(0)
    hf = Path(os.environ["HF_HOME"])
    if "STUB_LING_SPECULATOR" in os.environ and args[args.index("--speculator") + 1] == "auto":
        if not os.environ["STUB_LING_SPECULATOR"]:
            sys.exit(2)
        print(json.dumps(dict(speculator=os.environ["STUB_LING_SPECULATOR"])))
        sys.exit(0)
    if "/run/cuteafd-p3d-kv-check.config" in args:
        source = next(a.split(":")[0] for a in args if a.endswith(":/run/cuteafd-p3d-kv-check.config:ro"))
        named = dict(line.split("=", 1) for line in Path(source).read_text().splitlines() if "=" in line)
        model_type = checkpoint.get("model_type","")
        draft = named.get("DRAFT_KV_CACHE")
        drafter = args[args.index("--speculator") + 1]
        if draft == "i4" or (draft == "i8" and drafter == "mtp"):
            print("Error: unsupported DRAFT_KV_CACHE",file=sys.stderr)
            sys.exit(2)
        if model_type == "qwen3_5" and named.get("GQA_KV_CACHE") == "i4mr":
            text = checkpoint.get("text_config", checkpoint)
            dims = (
                text.get("hidden_size"),
                text.get("intermediate_size"),
                text.get("num_attention_heads"),
                text.get("linear_num_value_heads"),
                text.get("num_key_value_heads", 4),
                text.get("head_dim", 256),
            )
            is_wave1_dense = dims in (
                (5120, 17408, 24, 48, 4, 256),
                (4096, 12288, 16, 32, 4, 256),
            )
            rtx_gpus = int(named.get("RTX_GPUS", "1"))
            if not (is_wave1_dense and rtx_gpus == 1):
                print("Error: GQA KV cache i4mr is a BMS page format (Design B i4m) that no family serves in this build yet", file=sys.stderr)
                sys.exit(2)
            if drafter == "mtp":
                print("Error: dense Qwen BMS KV cache refuses native MTP (RFC #402 C2)", file=sys.stderr)
                sys.exit(2)
            decode_rows = named.get("DECODE_ROWS", "")
            if decode_rows.isdigit() and int(decode_rows) > 64:
                print(f"Error: unsupported --decode-rows={decode_rows} for qwen3_5 (supported up to 64)", file=sys.stderr)
                sys.exit(1)
        if model_type == "qwen4_moe" and named.get("GQA_KV_CACHE", "") in ("i4m", "i8:i4m", "i4mr"):
            kv_val = named.get("GQA_KV_CACHE", "")
            rtx_gpus = int(named.get("RTX_GPUS", "1"))
            spark_hosts = [h for h in named.get("SPARK_HOSTS", "").split(",") if h.strip()]
            spark_count = int(named.get("SPARK_COUNT", "0")) if named.get("SPARK_COUNT", "").isdigit() else len(spark_hosts)
            if kv_val == "i4mr" and not (1 <= rtx_gpus <= 2 and spark_count <= 8):
                print("Error: GQA KV cache i4mr is a BMS page format (Design B i4m) that no family serves in this build yet", file=sys.stderr)
                sys.exit(2)
            if drafter == "mtp":
                print("Error: Qwen4 MoE BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=dflash2 or off", file=sys.stderr)
                sys.exit(2)
            decode_rows = named.get("DECODE_ROWS", "")
            if decode_rows.isdigit() and int(decode_rows) > 64:
                print(f"Error: unsupported --decode-rows={decode_rows} for qwen4_moe (supported up to 64)", file=sys.stderr)
                sys.exit(1)
            if named.get("DECODE_GRAPH_BUCKETS") == "on":
                print("Error: Qwen4 BMS live decode is unqualified", file=sys.stderr)
                sys.exit(2)
            if drafter == "auto" and 1 <= rtx_gpus <= 2 and spark_count == 0:
                d_model = named.get("SPECULATOR_MODEL_ID") or "RadixArk/Qwen4-35B-A3B-Dflash2"
                d_rev = named.get("SPECULATOR_MODEL_REVISION") or (
                    "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8" if d_model == "RadixArk/Qwen4-35B-A3B-Dflash2" else ""
                )
                repo_dir = hf / "hub" / ("models--" + d_model.replace("/", "--"))
                resolved_rev = d_rev
                if not resolved_rev and (repo_dir / "refs/main").is_file():
                    resolved_rev = (repo_dir / "refs/main").read_text().strip()
                snap_dir = repo_dir / "snapshots" / resolved_rev if resolved_rev else None
                if snap_dir is None or not (snap_dir / "config.json").is_file():
                    rev_flag = f" --revision {d_rev}" if d_rev else ""
                    print(
                        f"Error: default drafter {d_model}@{d_rev or 'main'} is unavailable or missing config.json; "
                        f"run `nest hf download {d_model}{rev_flag}` or set SPECULATOR=off",
                        file=sys.stderr,
                    )
                    sys.exit(2)
        if model_type == "minimax_m3_vl" and named.get("GQA_KV_CACHE") in ("i4m", "i8:i4m", "i4mr"):
            decode_rows = named.get("DECODE_ROWS", "")
            if decode_rows.isdigit() and int(decode_rows) > 64:
                print(f"Error: BMS KV pages need DECODE_ROWS of at most 64 (got {decode_rows})", file=sys.stderr)
                sys.exit(2)
        print(json.dumps(dict(speculator="off")))
        sys.exit(0)
    if "/run/cuteafd-kv-check.config" in args:
        # The launcher's early record check, like the Rust resolver: GLM 5.3 and ML4 serve
        # every record (MlaKvLayout::glm), GLM Flash fp8, bf16, i8 and i4 (MlaKvLayout::glm_flash), Kimi also
        # bf16 and integer records on qualified setups (MlaKvLayout::kimi + KvFormats::require_qualified_setup),
        # Hy4-flash serves matched fp8/fp8, bf16/bf16, and the 4 qualified integer pairs (HY4_FLASH_K2_MLA_KV_SERVING),
        # and Hy4 serves fp8, bf16 and integer records on qualified setups (HY4_K2_MLA_KV_SERVING);
        # every other record is refused unless the fixture says this build serves its K2 lane.
        source = next(a.split(":")[0] for a in args if a.endswith(":/run/cuteafd-kv-check.config:ro"))
        named = dict(line.split("=", 1) for line in Path(source).read_text().splitlines() if "=" in line)
        if checkpoint.get("model_type") == "lfm3":
            if os.environ.get("STUB_NO_RECORD_PROGRAMS"):
                print("missing lfm3_tp1_conv_commit", args[args.index("--speculator") + 1], named, file=sys.stderr)
                sys.exit(2)
            print(json.dumps({}))
            sys.exit(0)
        if "gdp" in checkpoint and "hybrid_layer_pattern" in checkpoint and "GQA_KV_CACHE" in named:
            if os.environ.get("STUB_NO_RECORD_PROGRAMS"):
                print(f"Error: missing NemoChonk K1 export for {named}", file=sys.stderr)
                sys.exit(2)
            print(json.dumps(dict(speculator="off")))
            sys.exit(0)
        if "EXL3_PREFILL" in named:
            check_exl3_prefill(named["EXL3_PREFILL"])
            check_exl3_decode(named.get("EXL3_DECODE", "auto"))
            print(json.dumps(dict(speculator="off")))
            sys.exit(0)
        if "EXL3_DECODE" in named:
            check_exl3_decode(named["EXL3_DECODE"])
            print(json.dumps(dict(speculator="off")))
            sys.exit(0)
        family = {"glm_moe_dsa": "glm5", "glm5_next": "glm5_flash", "mistral_large4": "mistral_large4",
                  "kimi_k3": "kimi_k3", "kimi_k31": "kimi_k3", "hy_v4_vl": "hy4",
                  "hy_v4_flash": "hy4_flash", "glm_loop": "glm54"}[checkpoint.get("model_type", "")]
        glm = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")
        served = {"glm5": glm, "mistral_large4": glm, "glm54": glm,
                  "glm5_flash": ("fp8", "bf16", "i8", "i4"),
                  "kimi_k3": ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
                  "hy4_flash": ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
                  "hy4": ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")}.get(family, ("fp8", "bf16"))
        if family in ("glm5", "mistral_large4") and os.environ.get("STUB_NO_RECORD_PROGRAMS"):  # check_record_programs
            print(f"Error: {family} {named}: needs the missing coordinator export", file=sys.stderr)
            sys.exit(2)
        kv_named = {k: v for k, v in named.items() if k.endswith("_KV_CACHE")}
        refused = [f"{k}={v}" for k, v in kv_named.items() if v not in served]
        if refused and not os.environ.get("STUB_K2_KERNELS"):
            print(f"Error: {family} {' '.join(refused)}: MLA KV cache needs the K2 kernels", file=sys.stderr)
            sys.exit(2)
        # check_view_record_writer, for the core view the launcher passes.
        mla = named.get("MLA_KV_CACHE", "fp8")
        if family == "glm5" and mla != "fp8" and os.environ.get("STUB_FP8_ATTENTION_VIEW") == named["CORE_VIEW"]:
            print(f"Error: GLM 5.3 checkpoint test/model has FP8 attention weights, and {mla} KV "
                  "isn't available with them yet: use MLA_KV_CACHE=fp8", file=sys.stderr)
            sys.exit(2)
        # check_ml4_drafter, with the launch's own speculator and TP2 choice.
        if family == "mistral_large4" and named.get("DRAFT_KV_CACHE") != "fp8" and os.environ.get("STUB_BAD_ML4_DRAFTER"):
            final = [args[args.index("--speculator") + 1], named["TP2_DFLASH"]]
            if final == os.environ["STUB_BAD_ML4_DRAFTER"].split():
                print(f"Error: Mistral Large 4 {named['DRAFT_KV_CACHE']} drafter records: bad params.json", file=sys.stderr)
                sys.exit(2)
        if family == "kimi_k3":
            spec = args[args.index("--speculator") + 1] if "--speculator" in args else "off"
            drafter_snap = args[args.index("--drafter-snapshot") + 1] if "--drafter-snapshot" in args else None
            draft_val = named.get("DRAFT_KV_CACHE", "fp8")
            draft_is_block = False
            if spec != "off" and drafter_snap:
                dcfg_path = Path(drafter_snap) / "config.json"
                if dcfg_path.is_file():
                    dcfg = json.loads(dcfg_path.read_text())
                    draft_is_block = (dcfg.get("speculators_model_type") == "dspark"
                        or "dspark" in str(dcfg.get("model_type", "")).lower())
            elif spec == "dspark":
                draft_is_block = True
            if spec != "off" and draft_is_block and draft_val not in ("fp8", "bf16"):
                print(f"Error: Kimi block dSpark rings are GQA planes (bf16, fp8): DRAFT_KV_CACHE={draft_val} names MLA drafter records", file=sys.stderr)
                sys.exit(2)
            kv_parts = []
            if named.get("MLA_KV_CACHE", "fp8") not in ("fp8", "bf16"):
                kv_parts.append(f"MLA_KV_CACHE={named['MLA_KV_CACHE']}")
            if spec != "off" and not draft_is_block and draft_val not in ("fp8", "bf16"):
                kv_parts.append(f"DRAFT_KV_CACHE={draft_val}")
            if kv_parts:
                kv_label = ", ".join(kv_parts)
                rtx = int(named.get("RTX_GPUS", "2"))
                att = named.get("ATTENTION_PLACEMENT", "auto")
                if att == "auto":
                    att = "context" if rtx == 2 else "layers"
                raw_rows = named.get("DECODE_ROWS", "auto")
                drows = 64 if raw_rows in ("", "auto") else int(raw_rows)
                is_k31 = checkpoint.get("model_type") == "kimi_k31"
                model_id = args[args.index("--checkpoint-model-id") + 1] if "--checkpoint-model-id" in args else ""
                has_split_core = (named.get("CORE_VIEW", "original") != "original" or "Core-K6" in model_id)
                if drows > 64:
                    print(f"Error: Kimi integer KV ({kv_label}) has not been tested with DECODE_ROWS={drows} (max 64)", file=sys.stderr)
                    sys.exit(2)
                if rtx == 2 and att != "context":
                    print(f"Error: Kimi integer KV ({kv_label}) has not been tested on 2 RTX GPUs with ATTENTION_PLACEMENT={att}", file=sys.stderr)
                    sys.exit(2)
                if not is_k31 and rtx == 1:
                    print(f"Error: Kimi integer KV ({kv_label}) has not been tested on 1 RTX GPU with Kimi K3 dense (RTX_GPUS=1)", file=sys.stderr)
                    sys.exit(2)
                if not is_k31 and not has_split_core:
                    print(f"Error: Kimi integer KV ({kv_label}) has not been tested with Kimi K3 original BF16 core (has_split_core=false)", file=sys.stderr)
                    sys.exit(2)
        if family in ("hy4_flash", "hy4"):
            plan_idx = args.index("plan") if "plan" in args else -1
            snap_dir = Path(args[plan_idx + 1]) if plan_idx >= 0 and plan_idx + 1 < len(args) else None
            view_name = named.get("CORE_VIEW", "original")
            cfg_file = {"k8-compact": "config.k8.json", "k6-compact": "config.k6.json"}.get(view_name, "config.json")
            selected_ckpt = checkpoint
            if snap_dir is not None and (snap_dir / cfg_file).is_file():
                try:
                    selected_ckpt = json.loads((snap_dir / cfg_file).read_text())
                except Exception as exc:
                    print(f"Error: parsing selected CORE_VIEW={view_name} config {cfg_file}: {exc}", file=sys.stderr)
                    sys.exit(2)
            elif snap_dir is not None and view_name in ("k8-compact", "k6-compact"):
                print(f"Error: selecting CORE_VIEW={view_name}: {cfg_file} missing", file=sys.stderr)
                sys.exit(2)
        if family == "hy4_flash":
            mla = named.get("MLA_KV_CACHE", "i8")
            swa = named.get("SWA_KV_CACHE", "i8")
            mla_int = mla in ("i8", "i8:i8", "i4", "i4:i8")
            swa_int = swa == "i8"
            if swa == "fp8" and mla != "fp8":
                print("Error: hy4_flash SWA_KV_CACHE=fp8 is only the MLA layers' own FP8 record", file=sys.stderr)
                sys.exit(2)
            if mla_int != swa_int:
                print("Error: hy4_flash integer KV requires integer records on both MLA and SWA layers", file=sys.stderr)
                sys.exit(2)
            if (not mla_int and not swa_int) and swa != mla:
                print("Error: hy4_flash non-integer sliding-window layers must match MLA_KV_CACHE", file=sys.stderr)
                sys.exit(2)
            rtx = int(named.get("RTX_GPUS", "1"))
            att = named.get("ATTENTION_PLACEMENT", "auto")
            spec = args[args.index("--speculator") + 1] if "--speculator" in args else "off"
            tp2 = named.get("TP2_DFLASH", "on" if rtx == 2 and spec == "dfly2" else "off")
            raw_rows = named.get("DECODE_ROWS", "auto")
            drows = 64 if raw_rows in ("", "auto") else int(raw_rows)
            conc = int(named.get("CONCURRENCY", "16"))
            if rtx == 1 and att in ("context", "layers"):
                print(f"Error: Hy4-flash attention placement refused: {att} requires two coordinator GPUs with peer access", file=sys.stderr)
                sys.exit(2)
            if drows > 128:
                print(f"Error: --decode-rows {drows} exceeds hy4_flash program capacity 128", file=sys.stderr)
                sys.exit(2)
            if drows < conc:
                print(f"Error: --decode-rows {drows} is smaller than lane member count {conc}", file=sys.stderr)
                sys.exit(2)
            if spec == "dfly2":
                if selected_ckpt.get("dfly_num_hidden_layers") != 5:
                    print("Error: Hy4-flash SPECULATOR=dfly2 requires a bundled DFly2 drafter in the selected view config", file=sys.stderr)
                    sys.exit(2)
                if selected_ckpt.get("dfly_context_local_window") not in (None, 0):
                    print("Error: Hy4 DFly2 requires shared full recall, slot0 fusion and hidden correction", file=sys.stderr)
                    sys.exit(2)
            if mla_int or swa_int:
                if rtx == 2 and att == "layers":
                    print(f"Error: hy4_flash integer KV is not qualified with 2-GPU ATTENTION_PLACEMENT={att}", file=sys.stderr)
                    sys.exit(2)
                if rtx == 2 and spec == "dfly2" and tp2 == "off":
                    print(f"Error: hy4_flash 2-GPU integer KV (MLA_KV_CACHE={mla}, SWA_KV_CACHE={swa}) with DFly2 does not support TP2_DFLASH=off", file=sys.stderr)
                    sys.exit(2)
                if os.environ.get("STUB_HY4F_MISSING_PROGRAMS"):
                    print(f"Error: this build has no Hy4-flash programs for the selected KV records: missing hy4f_mla_dsa_decode_{mla.replace(':', '_')}", file=sys.stderr)
                    sys.exit(2)
                if os.environ.get("STUB_HY4F_MISSING_DRAFT_PROGRAMS") and spec == "dfly2":
                    pfx = "hy4f2" if (rtx == 2 and tp2 == "on") else "hy4f"
                    print(f"Error: this build has no Hy4-flash programs for the selected KV records: missing {pfx}_draft_attention_{mla.replace(':', '_')}", file=sys.stderr)
                    sys.exit(2)
        mla = named.get("MLA_KV_CACHE", "")
        if family == "hy4" and mla not in ("", "fp8", "bf16"):
            rtx = int(named.get("RTX_GPUS", "1"))
            att = named.get("ATTENTION_PLACEMENT", "auto")
            spec = args[args.index("--speculator") + 1] if "--speculator" in args else "off"
            tp2 = named.get("TP2_DFLASH", "on" if rtx == 2 and spec == "dfly2" else "off")
            raw_rows = named.get("DECODE_ROWS", "auto")
            drows = 64 if raw_rows in ("", "auto") else int(raw_rows)
            conc = int(named.get("CONCURRENCY", "16"))
            if rtx == 1 and att in ("context", "layers"):
                print(f"Error: Hy4 attention placement refused: {att} requires two coordinator GPUs with peer access", file=sys.stderr)
                sys.exit(2)
            if drows > 128:
                print(f"Error: --decode-rows {drows} exceeds hy4 program capacity 128", file=sys.stderr)
                sys.exit(2)
            if drows < conc:
                print(f"Error: --decode-rows {drows} is smaller than lane member count {conc}", file=sys.stderr)
                sys.exit(2)
            if spec == "dfly2":
                if selected_ckpt.get("dfly_num_hidden_layers") != 5:
                    print("Error: Hy4 SPECULATOR=dfly2 requires a bundled DFly2 drafter in the selected view config", file=sys.stderr)
                    sys.exit(2)
                if selected_ckpt.get("dfly_context_local_window") not in (None, 0):
                    print("Error: Hy4 DFly2 requires shared full recall, dense MLP, causal attention, slot0 fusion, and hidden correction", file=sys.stderr)
                    sys.exit(2)
            if rtx == 2 and (att == "layers" or (att == "heads" and mla.startswith("i4m"))):
                print(f"Error: Hy4 2-GPU integer MLA_KV_CACHE={mla} does not support ATTENTION_PLACEMENT={att}", file=sys.stderr)
                sys.exit(2)
            if rtx == 2 and spec == "dfly2" and tp2 == "off":
                print(f"Error: Hy4 2-GPU integer MLA_KV_CACHE={mla} with DFly2 does not support TP2_DFLASH=off", file=sys.stderr)
                sys.exit(2)
            if os.environ.get("STUB_HY4_MISSING_PROGRAMS"):
                print(f"Error: this build has no Hy4 programs for the selected KV records: missing hy4_mla_dsa_decode_{mla.replace(':', '_')}", file=sys.stderr)
                sys.exit(2)
            if os.environ.get("STUB_HY4_MISSING_DRAFT_PROGRAMS") and spec == "dfly2":
                pfx = "hy42" if (rtx == 2 and tp2 == "on") else "hy4"
                print(f"Error: this build has no Hy4 programs for the selected KV records: missing {pfx}_draft_attention_{mla.replace(':', '_')}", file=sys.stderr)
                sys.exit(2)
        print(json.dumps(dict(speculator="off")))
        sys.exit(0)
    if checkpoint.get("model_type", "") in ("kimi_k3", "kimi_k31"):
        selected = args[args.index("--speculator") + 1] if "--speculator" in args else "off"
        if selected == "auto":
            def option(flag, default): return args[args.index(flag) + 1] if flag in args else default
            qualified = (option("--checkpoint-model-id", "") == "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC"
                and option("--rtx", "1") in ("1", "2") and option("--core-view", "original") in ("original", "k6-compact")
                and option("--mla-kv-cache", "fp8") == "fp8" and option("--draft-kv-cache", "fp8") in ("fp8", "bf16"))
            selected = "dspark" if qualified else "off"
        if selected not in ("off", "dflash2", "dspark"):
            print(f"SPECULATOR={selected} does not apply to kimi_k3", file=sys.stderr)
            sys.exit(2)
        print(json.dumps(dict(speculator=selected, default_drafter="Inferact/Kimi-K3.1-Pro-DSpark",
            default_drafter_revision="c197a09072916cf63172df2d9d4baef0b77ed83a")))
        sys.exit(0)
    if checkpoint.get("model_type", "").startswith("mimo"):
        selected = "off"
        if (Path(os.environ["STUB_CONFIG_PATH"]).parent / "dflash").is_dir():
            selected = "dflash2"
    else:
        selected = "dflash2" if (hf / "hub/models--incoai--GLM-5.3-Flash-DFlash2").is_dir() else "off"
    print(json.dumps(dict(speculator=selected, default_drafter="incoai/GLM-5.3-Flash-DFlash2")))
    sys.exit(0)
if os.environ.get("STUB_REAL_PLANNER"):
    # The stub runs on the host, so honor the container's bind namespace.
    binds = []
    for index, arg in enumerate(args[:-1]):
        if arg in ("-v", "--volume"):
            source, destination, *_ = args[index + 1].split(":")
            binds.append((source, destination.rstrip("/")))
    binds.sort(key=lambda bind: len(bind[1]), reverse=True)
    args = args[args.index("plan"):]
    for index, arg in enumerate(args):
        for source, destination in binds:
            if arg == destination or arg.startswith(destination + "/"):
                args[index] = source + arg[len(destination):]
                break
    args[1] = os.environ["STUB_REAL_SNAPSHOT"]
    args += ["--workspace-manifest", os.environ["STUB_REAL_PROGRAMS"],
             "--hf-home", os.environ["STUB_REAL_HF_HOME"]]
    result = subprocess.run([os.environ["STUB_REAL_PLANNER"], *args],
        capture_output=True, text=True, timeout=int(os.environ.get("STUB_REAL_PLANNER_TIMEOUT", "30")),
        env={**os.environ, "HF_HOME": os.environ["STUB_REAL_HF_HOME"]})
    open(os.environ["STUB_REAL_PLAN_OUTPUT"], "w").write(result.stdout)
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    sys.exit(result.returncode)
if os.environ.get("STUB_REAL_DEPLOYMENT"):
    with open(os.environ["STUB_REAL_DEPLOYMENT"]) as stream:
        deployment = json.load(stream)
    if os.environ.get("STUB_APPLY_CLI_SETTINGS") == "1":
        # The Rust fixture supplies the plan; the CLI normally adds resolved settings.
        resolved = fake_resolved_settings(args, deployment["family"], deployment["spark_ranks"])
        if deployment["family"] == "glm5_flash" and deployment.get("replay_records"):
            resolved["replay_records"]["value"] = deployment["replay_records"]
        deployment.setdefault("resolved_settings", resolved)
    print(json.dumps(deployment))
    sys.exit(0)
def value(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default
check_exl3_prefill(value("--exl3-prefill"))
check_exl3_decode(value("--exl3-decode"))
config = json.loads(os.environ["STUB_CHECKPOINT"])
config_path = os.environ["STUB_CONFIG_PATH"]
params_path = os.path.join(os.path.dirname(config_path), "params.json")
if not os.path.isfile(config_path) and os.path.isfile(params_path):
    config_path = params_path
if value("--core-view") in ("k6-compact", "k8-compact"):
    bits = value("--core-view")[1]
    config_path = os.path.join(os.path.dirname(config_path), f"config.k{bits}.json")
elif not os.path.isfile(config_path) and os.path.isfile(os.path.join(os.path.dirname(config_path), "params.json")):
    config_path = os.path.join(os.path.dirname(config_path), "params.json")
described = subprocess.check_output([sys.executable, os.environ["STUB_FAMILY_READER"], config_path], text=True).split()
family, _, first, last = described
ranks = int(os.environ["STUB_PREFERRED_RANKS"] if os.environ["STUB_FORCE_PREFERRED"] else value("--spark-ranks", os.environ["STUB_PREFERRED_RANKS"]))
peers = value("--deployment-peers", "").split(",")[:ranks] if ranks else []
report = json.loads(os.environ["STUB_ENCODER_PLAN"])
if "--spark-memory-samples" not in args and os.environ.get("STUB_COLD_PLAN"):
    report = json.loads(os.environ["STUB_COLD_PLAN"])
    if report.get("error"):
        sys.exit(report["error"])
report.update(spark_ranks=ranks)
if family == "mimo_v2":
    report["prefill_lanes"] = 3
gpus = int(value("--rtx", "1"))
if family in {"glm5_flash", "kimi_k3"}:
    report.setdefault("tp2_dflash", gpus == 2 and value("--speculator") == "dflash2"
        and value("--tp2-dflash", "true") == "true")
def size_bytes(text):
    match = re.fullmatch(r"([0-9]+(?:\\.[0-9]{1,6})?)(B|MB|GB|MiB|GiB)?", text)
    return int(float(match.group(1)) * {None: 1, "B": 1, "MB": 10**6, "GB": 10**9, "MiB": 2**20, "GiB": 2**30}[match.group(2)])
spark_capacity = size_bytes(value("--spark-memory-cap")) if value("--spark-memory-cap") else (
    report.get("spark_budget_bytes", 108 << 30) if family in {"kimi_k3", "step5"} else 108 << 30)
placement_ready = report.get("placement_supported", True) and report.get("fits", True)
shared = family in {"step5", "kimi_k3", "glm5", "glm5_flash", "deepseek_v4", "qwen4", "qwen4_moe", "mistral_large4"}
# The planner's fixed depth (prefill_waves::depth): three units with Sparks.
waves = int(value("--prefill-waves", "0")) or (1 if not (shared or family in {"ernie55_flash", "ergo"}) or ranks == 0 else 3)
if family == "mimo_v2":
    waves = 3
# ERNIE without Sparks takes the measured 2048-row dSpark unit; with Sparks it cuts the shared reserve.
unit = int(value("--prefill-rows", "0")) or (2048 if family == "ernie55_flash" and value("--speculator") == "dspark" and ranks == 0 else {1: 4096, 2: 4096, 3: 2752, 4: 2048}[waves])
span = int(value("--prefill-span-rows", "0")) or (16384 if family == "mimo_v2" else unit * waves)
expert_swap = value("--expert-swap-boundary", "off")
default_lanes = ("1" if expert_swap != "off" else ("2" if gpus >= 2 else "1")) if family == "deepseek_v41" else "1"
decode_lanes = int(value("--decode-lanes", default_lanes))
if (family == "deepseek_v41" and decode_lanes not in (1, 2)) or (family != "deepseek_v41" and decode_lanes != 1):
    sys.exit("unsupported --decode-lanes for " + family)
if family == "deepseek_v41" and expert_swap != "off" and decode_lanes != 1:
    sys.exit(f"unsupported --decode-lanes={decode_lanes} for deepseek_v41: EXPERT_SWAP_BOUNDARY={expert_swap} requires 1 decode lane; set DECODE_LANES=1 or leave DECODE_LANES unset/auto")
if family in ("deepseek_v41", "mimo_v2") and int(value("--concurrency", "16")) == 1:
    decode_lanes = 1
raw_decode_rows = value("--decode-rows", "auto")
default_rows = 64
if family == "deepseek_v41" and gpus == 1 and decode_lanes == 1:
    default_rows = min(128, max(64, int(value("--concurrency", "16")) * (int(value("--draft-length", "7")) + 1)))
decode_rows = default_rows if raw_decode_rows in (None, "", "auto") else int(raw_decode_rows)
if decode_rows < 1:
    sys.exit("DECODE_ROWS must be auto or a positive integer")
if family == "glm5_flash" and decode_rows > 128:
    sys.exit(f"glm5_flash on {gpus} RTX GPU{'s' if gpus != 1 else ''} supports DECODE_ROWS up to 128 (missing {'glmf2' if gpus == 2 else 'glmf'}_*_m256)")
if family in ("glm5", "mistral_large4", "deepseek_v4") and decode_rows > 128:
    sys.exit(f"{family} supports DECODE_ROWS up to 128 (missing {family}_*_m256)")
if family == "minimax_m3" and decode_rows > 128:
    sys.exit("minimax_m3 supports DECODE_ROWS up to 128 (missing minimax_m3_*_m256)")
if family == "inkling2" and decode_rows > 128:
    sys.exit("inkling2 supports DECODE_ROWS up to 128 (missing inkling2_*_m256)")
if family == "inkling2_mini" and decode_rows > 128:
    sys.exit("inkling2_mini supports DECODE_ROWS up to 128 (missing inkling2_mini_*_m256)")
if family == "qwen4" and decode_rows > 128:
    sys.exit("qwen4 supports DECODE_ROWS up to 128 (missing qwen4_*_m256)")
if family in ("muse_spark", "muse_glimmer", "ling33") and decode_rows > 128:
    sys.exit(f"{family} supports DECODE_ROWS up to 128 (missing wider decode admission)")
if family == "hy4_flash" and decode_rows > 128:
    sys.exit("hy4_flash supports DECODE_ROWS up to 128 (missing hy4f_*_m256)")
if family == "hy4" and decode_rows > 128:
    sys.exit("hy4 supports DECODE_ROWS up to 128 (missing hy4_*_m256)")
if family == "ernie55_flash" and decode_rows > 128:
    sys.exit("ernie55_flash supports DECODE_ROWS up to 128 (missing ernie55f_*_m256)")
if family == "ergo" and decode_rows > 128:
    sys.exit("ergo supports DECODE_ROWS up to 128 (missing ergo_*_m256)")
if family == "nemochonk" and decode_rows > 128:
    sys.exit("nemochonk supports DECODE_ROWS up to 128 (missing nemochonk_*_m256)")
if family not in ("deepseek_v41", "glm5_flash", "glm5", "mistral_large4", "deepseek_v4", "minimax_m3", "inkling2", "inkling2_mini", "kimi_k3", "qwen4", "muse_spark", "muse_glimmer", "hy4_flash", "hy4", "ernie55_flash", "ergo", "nemochonk", "ling33") and decode_rows > 64:
    sys.exit(f"{family} supports DECODE_ROWS up to 64 (missing {family}_*_m128)")
if family == "kimi_k3" and decode_rows > 128:
    sys.exit("kimi_k3 supports DECODE_ROWS up to 128 (missing kimi_k3_*_m256)")
report.update(prefill_unit_rows=unit, prefill_waves=waves, prefill_span_rows=span, prefill_transports=int(ranks > 0),
    decode_lanes=decode_lanes, decode_rows=decode_rows)
expert_world = int(report.get("spark_expert_world", ranks))
roles = report.get("spark_roles", [dict(rank=i, experts=i < expert_world, layers=[], encoder=None, audio_encoder=None, drafter=None) for i in range(ranks)])
for key, field in (("encoder", "encoder"), ("audio_encoder", "audio_encoder")):
    placement = report.get(key)
    if placement and placement["kind"]["kind"] == "spark":
        for rank in [placement["kind"]["rank"], *placement.get("replicas", [])]:
            next(role for role in roles if role["rank"] == rank)[field] = placement
ranks = len(roles)
report["spark_ranks"] = ranks
peers = peers[:expert_world]
requested_replay = value("--replay-records", "own")
resolved_replay = (
    ("shared" if gpus == 1 and int(value("--pool-tokens", "0") or 0) == 0 and expert_world > 0 else "own")
    if requested_replay == "auto"
    else requested_replay
)
if family == "glm5_flash":
    report["replay_records"] = resolved_replay
qwen_mtp_layout = (gpus == 1 and expert_world == 0 and "i4m" not in value("--gqa-kv-cache", "")) or (
    value("--checkpoint-model-id") == "Qwen/Qwen4-35B-A3B-FP8"
    and value("--gqa-kv-cache") == "fp8" and value("--decode-graphs") == "off"
    and value("--vision") == value("--audio") == "off"
    and ((gpus == 2 and expert_world == 0) or
         (gpus == 1 and 1 <= expert_world <= 6 and value("--rtx-expert-layers") == "0"
          and value("--spark-ranks") == str(expert_world))))
def nemochonk_has_mtp_weights():
    if not config.get("mtp"):
        return False
    snap_dir = os.path.dirname(config_path)
    idx_path = os.path.join(snap_dir, "consolidated.safetensors.index.json")
    if os.path.isfile(idx_path):
        wm = json.loads(open(idx_path).read()).get("weight_map") or {}
        return "mtp_linear.weight" in wm
    return True
deployment = dict(encoder=report.get("encoder"), audio_encoder=report.get("audio_encoder"),
    encoder_plan_hash=report.get("encoder_plan_hash", "ab" * 32), spark_expert_world=expert_world,
    replay_records=report.get("replay_records"), spark_roles=roles, version=1, family=family, executable=family != "qwen3_5" and placement_ready, wip_launchable=placement_ready, rtx_gpus=gpus, spark_ranks=ranks,
    topology=dict(tp=expert_world), peers=peers,
    speculator=("mtp" if config.get("text_config", config).get("mtp_num_hidden_layers", 0) > 0
        else "off") if family == "qwen4" and value("--speculator") == "auto" else
        (("dflash2" if (1 <= gpus <= 2 and expert_world == 0) else "off")
         if "i4m" in value("--gqa-kv-cache", "fp8") else
         (("dflash2" if gpus == 1 and expert_world == 1 else "mtp")
          if config.get("text_config", config).get("mtp_num_hidden_layers", 0) == 1
          and config.get("quantization_config", {}).get("quant_method") == "fp8"
          and qwen_mtp_layout else "off"))
        if family == "qwen4_moe" and value("--speculator") == "auto" else
        ("mtp" if int(value("--native-mtp-layers", "3")) > 0 and nemochonk_has_mtp_weights() else "off")
        if family == "nemochonk" and value("--speculator") == "auto"
        else value("--speculator", "off"), prefill_unit_rows=unit, prefill_waves=waves, prefill_span_rows=span, prefill_reserve_rows=8192, decode_lanes=decode_lanes, decode_rows=decode_rows,
    admission=dict(kv_pool_size=value("--kv-pool-size"), memory_policy={}),
    spark_admission="coordinator_authoritative",
    launch=dict(family=family, first_expert_layer=int(first), last_expert_layer=None if last == "-1" else int(last)),
    artifact_requirements=dict(spark_tp_role=f"tp{expert_world}" if family == "deepseek_v41" and expert_world not in (0, 4) else None), report=report,
    memory_layout=dict(devices=[dict(kind="rtx", index=i, items=[dict(category="weights", bytes=int(os.environ["STUB_PLAN_RTX_BYTES"])),
                                                                 dict(category="kv", bytes=64 << 30)]) for i in range(gpus)] +
                               [dict(kind="spark", index=role["rank"], capacity_bytes=spark_capacity, worker_budget_bytes=spark_capacity, items=[]) for role in roles]))
if family in ("qwen4_moe", "nemochonk") and value("--speculator") == "auto":
    # Auto speculator resolves from the checkpoint; the depth follows the resolved drafter.
    args[args.index("--speculator") + 1] = deployment["speculator"]
if value("--sidecar-lfm3-snapshot"):
    deployment["lfm3_sizing"] = fake_lfm3_sizing(int(value("--sidecar-lfm3-pool-tokens")),
        int(value("--sidecar-lfm3-max-sequences")), int(value("--sidecar-lfm3-prefill-rows", "4096")),
        bool(value("--sidecar-lfm3-draft")), ranks=gpus)
if value("--sidecar-asr-pool-tokens"):
    pool = int(value("--sidecar-asr-pool-tokens"))
    deployment["asr_sizing"] = dict(pool_tokens=pool, native_ledger_bytes={8192: 2_604_170_240, 8256: 2_611_510_528}[pool])
if "--sidecar-tts" in args:
    tts_native = 2_845_968_640
    tts_pt = ((tts_native + 4095) // 4096) * 48
    tts_bt = 67_508_224
    tts_bi = 158_674_944
    tts_blt = 201_461_760
    tts_host = 203_751_424
    tts_rpc = 8_454_144
    tts_proc = 1_596_606_464
    def _tts_price(existing_worker, has_blas, has_lt=False):
        bi = 0 if has_blas else tts_bi
        ro = (0 if has_lt else tts_blt) + tts_host
        pr = 0 if existing_worker else tts_proc
        return dict(
            native_ledger_bytes=tts_native,
            page_table_bytes=tts_pt,
            blas_thread_bytes=tts_bt,
            blas_init_bytes=bi,
            runtime_overhead_bytes=ro,
            rpc_buffer_bytes=tts_rpc,
            process_resident_bytes=pr,
            total_bytes=tts_native + tts_pt + tts_bt + bi + ro + tts_rpc + pr,
        )
    deployment["tts_sizing"] = dict(
        native_ledger_bytes=tts_native,
        owner_bytes=dict(weights=2_268_872_960, kv=474_284_032, workspace=102_811_648, graphs=0),
        spark=dict(
            solo_existing_worker=_tts_price(True, False),
            shared_gemm_existing_worker=_tts_price(True, True),
            shared_blas_existing_worker=_tts_price(True, True, True),
            sidecar_only_new_worker=_tts_price(False, False),
        ),
    )
deployment["resolved_settings"] = fake_resolved_settings(args, family, expert_world)
if os.environ.get("STUB_PLAN_FITQ_DECODE_BY_BUCKETS") == "1":
    # Mirrors Rust planner decode resolution from `--decode-graph-buckets` and `--exl3-decode`:
    # - glm5_flash (`fitq2::resolve_decode`): buckets=on disables dense-core INT8 (auto -> core:exact,rtx:int8,
    #   explicit core int8 refused by name).
    # - hy4_flash (`fitq2::Launch::open`): buckets=on disables core and routed INT8 (auto -> exact,
    #   explicit core or routed int8 refused by name).
    # - qwen4_moe (`fitq2_plan`): buckets=on refused outright on FITQ 2.0 trellis core.
    _qcfg = config.get("quantization_config") or {}
    _codebook = "fitq" if _qcfg.get("quant_method") == "fitq" else _qcfg.get("codebook")
    _buckets = value("--decode-graph-buckets", "auto")
    _req = value("--exl3-decode", "auto")
    if _req in ("auto", "int8", "exact"):
        _core_m = _routed_m = _req
    else:
        _parts = dict(item.split(":", 1) for item in _req.split(","))
        _core_m = _parts.get("core", "exact")
        _routed_m = _parts.get("rtx", _parts.get("sparks", "exact"))
    if _codebook == "fitq" and family == "glm5_flash":
        if _buckets == "on":
            _why = "DECODE_GRAPH_BUCKETS=on needs live-row programs, which the dense core has at 16 bits only"
            if _core_m == "int8":
                deployment["executable"] = deployment["wip_launchable"] = False
                deployment["report"].setdefault("hints", []).append(
                    f"GLM Flash pool-first placement: EXL3_DECODE asks for int8 decode, but {_why}; set EXL3_DECODE=exact to decode at 16 bits"
                )
            else:
                _routed_p = "exact" if _routed_m == "exact" else "int8"
                _val = "exact" if _routed_p == "exact" else "core:exact,rtx:int8"
                if _core_m == "auto":
                    _part = "16 bits for the dense core" if _routed_p == "int8" else "16 bits"
                    _prov = f"auto: {_part}, because {_why}"
                elif _routed_m == "auto":
                    _prov = "auto: int8, which this launch and its programs can run"
                else:
                    _prov = "explicit"
                deployment["resolved_settings"]["exl3_decode"] = {"value": _val, "provenance": _prov}
        else:
            _core_p = "exact" if _core_m == "exact" else "int8"
            _routed_p = "exact" if _routed_m == "exact" else "int8"
            _val = _core_p if _core_p == _routed_p else f"core:{_core_p},rtx:{_routed_p}"
            _prov = "auto: int8, which this launch and its programs can run" if "auto" in (_core_m, _routed_m) else "explicit"
            deployment["resolved_settings"]["exl3_decode"] = {"value": _val, "provenance": _prov}
    elif _codebook == "fitq" and family == "hy4_flash":
        if _buckets == "on":
            _why = "DECODE_GRAPH_BUCKETS=on needs live-row decode programs, which Hy4-flash has at 16 bits only"
            if _core_m == "int8" or _routed_m == "int8":
                deployment["executable"] = deployment["wip_launchable"] = False
                deployment["report"].setdefault("hints", []).append(
                    f"Hy4-flash FITQ 2.0 package refused: EXL3_DECODE asks for int8 decode, but {_why}; set EXL3_DECODE=exact to decode at 16 bits"
                )
            else:
                _prov = f"auto: 16 bits, because {_why}" if "auto" in (_core_m, _routed_m) else "explicit"
                deployment["resolved_settings"]["exl3_decode"] = {"value": "exact", "provenance": _prov}
        else:
            _core_p = "exact" if _core_m == "exact" else "int8"
            _routed_p = "exact" if _routed_m == "exact" else "int8"
            _val = _core_p if _core_p == _routed_p else f"core:{_core_p},rtx:{_routed_p}"
            _prov = "auto: int8, which this launch and its programs can run" if "auto" in (_core_m, _routed_m) else "explicit"
            deployment["resolved_settings"]["exl3_decode"] = {"value": _val, "provenance": _prov}
    elif _codebook == "fitq" and family == "qwen4_moe" and _buckets == "on":
        deployment["executable"] = deployment["wip_launchable"] = False
        deployment["report"].setdefault("hints", []).append(
            "Qwen4 MoE native FITQ 2.0 trellis core requires exact-row decode graphs"
        )
if os.environ.get("STUB_PLAN_EXL3_DECODE"):
    # A plan of a checkpoint with INT8 decode reports what EXL3_DECODE resolved to.
    decoded, why = os.environ["STUB_PLAN_EXL3_DECODE"].split("|")
    deployment["resolved_settings"]["exl3_decode"] = {"value": decoded, "provenance": why}
if os.environ.get("STUB_PLAN_MARK_MIB") and value("--prefix-cache-mark-mib") is None:
    # Without a set budget a plan may give prefix marks a part of the pool.
    budget, why = os.environ["STUB_PLAN_MARK_MIB"].split("|")
    deployment["resolved_settings"]["prefix_cache_mark_mib"] = {"value": int(budget), "provenance": why}
if family == "glm5_flash":
    deployment["replay_records"] = report["replay_records"] = deployment["resolved_settings"]["replay_records"]["value"]
deployment.update(json.loads(os.environ["STUB_DEPLOYMENT_OVERRIDES"]))
if deployment.get("wip_launchable") == "absent":
    deployment.pop("wip_launchable")
print(json.dumps(deployment))
""")
    config = repo / "f.config"
    initial_count = 0 if "EXPERT_BACKEND=local" in keys else 1
    count_line = f"SPARK_COUNT={initial_count}\n" if spark_inventory is None else ""
    hosts = range(8 if spark_inventory is None else spark_inventory)
    config.write_text(f"MODEL_ID={model}\n{count_line}" + "".join(
        f"SPARK_{rank}_HOST=h{rank}\nSPARK_{rank}_LANE_A=10.0.0.{rank + 1}\n" for rank in hosts) + keys)
    env = _launch_environment(tmp_path, {"HF_HOME": str(hf), "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "STUB_PROGRAMS": str(tmp_path / "PROGRAMS.json"), "STUB_SPARK_COUNT": str(exact_count),
           "STUB_DEPLOYMENT": str(deployment_stub), "STUB_CHECKPOINT": json.dumps(family_config), "STUB_MODEL_ID": model,
           "STUB_CONFIG_PATH": str(hf / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / ("a" * 40 if native_v41 else "abc") / "config.json"),
           "STUB_FAMILY_READER": str(repo / "scripts/lib/checkpoint-family.py"),
           "STUB_PREFERRED_RANKS": str(preferred_ranks if preferred_ranks is not None else 1),
           "STUB_FORCE_PREFERRED": "1" if preferred_ranks is not None and encoder_plan is None else "",
           "STUB_ENCODER_PLAN": json.dumps(encoder_plan or {"spark_ranks": exact_count}),
           "STUB_DEPLOYMENT_OVERRIDES": json.dumps(deployment_overrides or {}),
           "STUB_PLAN_RTX_BYTES": str(plan_rtx_bytes if plan_rtx_bytes is not None else 8 << 30),
           "FAKE_GPUS": json.dumps(gpus),
           **(extra_env or {})})
    if not with_nest:
        # Hide any nest the host has, keeping only the stub directory and the system tools.
        env["PATH"] = f"{bin_dir}:/usr/bin:/bin"
    _check_launch(env, tmp_path)
    # Capture through files, not pipes: the per-host worker legs print
    # concurrently, and a pipe capture also loses a writer that is a moment
    # behind the launcher when it exits.
    stdout_path, stderr_path = tmp_path / "launch.stdout", tmp_path / "launch.stderr"
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        completed = _run_launcher(["bash", str(repo / "run.sh" if root_launcher else repo / "scripts" / "launch" / "run-family.sh"), "--config", str(config),
                                   *(["--restart"] if restart else []), *extra_args],
                                  env=env, stdout=stdout, stderr=stderr, seconds=launch_timeout)

    def read(path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="replace")

    # V4.1 launches its experts through a heredoc (the command line is stdin, so
    # it prints no worker argv); every other family prints one per host.
    roles_override = (deployment_overrides or {}).get("spark_roles")
    if roles_override is not None:
        active_count = len(roles_override)
    elif encoder_plan is not None:
        active_count = len(encoder_plan.get("spark_roles", range(exact_count)))
    else:
        active_count = exact_count
    expected = 0 if native_v41 or completed.returncode or "--dry-run" in extra_args else active_count
    deadline = time.monotonic() + 10
    while True:
        text = read(stderr_path)
        if text.count("expertd-native") >= expected or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    return subprocess.CompletedProcess(completed.args, completed.returncode, read(stdout_path), text)


def _assert_real_deployment_ledger(deployment: dict) -> None:
    """One physical device owns one allocation ceiling and one copy of each tower."""
    devices = deployment["memory_layout"]["devices"]
    identities = [(device["kind"], device["index"]) for device in devices]
    assert len(identities) == len(set(identities)), ("duplicate device ledger", devices)
    for role in deployment["spark_roles"]:
        matches = [device for device in devices
                   if device["kind"] == "spark" and device["index"] == role["rank"]]
        assert len(matches) == 1, ("missing Spark role ledger", role, devices)
        device = matches[0]
        ceiling = device.get("worker_budget_bytes")
        assert type(ceiling) is int and ceiling > 0, ("missing Spark allocation ceiling", device)
        for field, prefix in (("encoder", "vision"), ("audio_encoder", "audio")):
            placement = role.get(field)
            if placement is None:
                continue
            if prefix == "vision":
                assert not any(item["group"] in ("vision weights", "vision tower") for item in device["items"]), (role, device)
            weight_groups = ("vision packed weight arena",) if prefix == "vision" else ("audio weights", "audio tower")
            weights = [item for item in device["items"] if item["group"] in weight_groups]
            scratch = [item for item in device["items"] if item["group"] == f"{prefix} scratch"]
            overhead = [item for item in device["items"] if item["group"] == f"{prefix} CUDA overhead"]
            assert len(weights) == 1 and weights[0]["bytes"] == placement["weights"], (role, device)
            # V4.1 splits measured CUDA overhead out of its scratch reservation.
            assert len(scratch) == 1 and len(overhead) <= 1, (role, device)
            assert sum(item["bytes"] for item in scratch + overhead) == placement["scratch"], (role, device)


def _read_real_deployment(path: Path) -> dict:
    deployment = json.loads(path.read_text())
    _assert_real_deployment_ledger(deployment)
    return deployment


def test_real_deployment_ledger_accepts_shared_tower_expert_rank():
    _assert_real_deployment_ledger(_shared_tower_expert_deployment())


def _shared_tower_expert_deployment() -> dict:
    return {"spark_roles": [{"rank": 2, "experts": True,
                            "encoder": {"weights": 20, "scratch": 8}}],
            "memory_layout": {"devices": [{"kind": "spark", "index": 2,
                "worker_budget_bytes": 100, "items": [
                    {"group": "routed_expert", "bytes": 30},
                    {"group": "vision packed weight arena", "bytes": 20},
                    {"group": "vision scratch", "bytes": 6},
                    {"group": "vision CUDA overhead", "bytes": 2}]}]}}


def _capture_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                 programs: Path, hf_home: Path, temporary: Path,
                                 model: str, family: str) -> tuple:
    """Shipped config -> real launcher argv -> real CPU contract admission.

    Fakes only hardware and execution: the planner reads the actual snapshot,
    drafter and exporter metadata, not a canned deployment response.
    """
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        model, keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == family, deployment
    assert deployment["spark_ranks"] == int(config["SPARK_COUNT"]), deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    # Numeric contexts pin a floor; automatic context follows admitted capacity.
    declared = config.get("MAX_CONTEXT_TOKENS", "auto") or "auto"
    if declared != "auto":
        assert deployment["memory_layout"]["pool_tokens"] >= int(declared), deployment
    assert deployment["report"]["placement_supported"], deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert "prefill reserve does not fit" not in result.stderr
    return result, deployment


def capture_resolver_config_parity(snapshot: Path, example: Path, binary: Path,
                                   programs: Path, hf_home: Path, temporary: Path,
                                   *, native_fixture: Path | None = None,
                                   plan_timeout: int = 30) -> None:
    """Real launcher and direct config plan, identical explicit device inputs."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    hub = temporary / "hf/hub"
    hub.mkdir(parents=True)
    for model in (config.get("SPECULATOR_MODEL_ID"), "incoai/GLM-5.3-Flash-DFlash2",
                  "incoai/GLM-5.3-DFlash2", "nvidia/Muse-Spark-Open-816B-A42B-DFlash2",
                  "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
                  "Inferact/Kimi-K3.1-Pro-DSpark", "incoai/Inkling-2-Mini-DFlash2"):
        if model:
            cache = "models--" + model.replace("/", "--")
            source = hf_home / "hub" / cache
            if source.is_dir() and not (hub / cache).exists():
                (hub / cache).symlink_to(source.resolve(), target_is_directory=True)
    keys = _real_planner_keys(raw)
    if "API_KEY_FILE" not in config and "ADDR" not in config:
        key = temporary / "api-key"
        key.write_text("fixture-key\n")
        keys += f"API_KEY_FILE={key}\n"
    output = temporary / "resolver-deployment.json"
    identity = config.get("MODEL_ID", "test/resolver-parity")
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        identity, keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        cuda_total_bytes=101_973_491_712, gpu_free_mib=98304,
        native_fixture=native_fixture,
        # Leave the launcher's original setup/teardown allowance and extend
        # only by the additional child-planner wall allowance.
        launch_timeout=_planner_launch_timeout(plan_timeout),
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off",
            "STUB_REAL_PLANNER_TIMEOUT": str(plan_timeout),
            "STUB_SPARK_ROLES": f"tp{config['SPARK_COUNT']}",
            "STUB_SERVED_MODEL_ID": identity})
    assert result.returncode == 0, result.stderr
    launched = _read_real_deployment(output)
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if " plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    argv = plans[0]
    direct = subprocess.run([str(binary), "plan", str(snapshot), "--deployment", "--config", str(example),
        "--hf-home", str(hf_home), "--workspace-manifest", str(programs),
        "--gpu-memory-cap", argv[argv.index("--gpu-memory-cap") + 1],
        *(["--spark-memory-samples", json.dumps(launched["spark_memory_measurements"])]
          if "--spark-memory-samples" in argv else [])],
        capture_output=True, text=True, timeout=plan_timeout, env={**minimal_env(), "HF_HOME": str(hf_home)})
    assert direct.returncode == 0, direct.stderr
    planned = json.loads(direct.stdout)
    for key in launched["resolved_settings"]:
        assert launched["resolved_settings"][key]["value"] == planned["resolved_settings"][key]["value"], (example.name, key, launched["resolved_settings"], planned["resolved_settings"])
    assert launched["report"]["fits"] == planned["report"]["fits"], example.name
    def onboard(value):
        return (value.get("estimated_placement") or {}).get("onboard_layers", value["report"].get("onboard_layers"))
    assert onboard(launched) == onboard(planned), (example.name, onboard(launched), onboard(planned))
    assert launched["memory_layout"]["pool_tokens"] == planned["memory_layout"]["pool_tokens"], (example.name, launched["memory_layout"]["pool_tokens"], planned["memory_layout"]["pool_tokens"])


def _planner_launch_timeout(plan_timeout: int) -> int:
    # Preserve the launcher's overhead allowance as the child hang guard grows.
    return LAUNCH_HANG_SECONDS + max(0, plan_timeout - 30)


def _resolver_plan_timeout(workers: int) -> int:
    # Each real planner gets the serial 30 s wall allowance per explicitly
    # configured lane. This is a hang guard for parity, not a performance
    # test: the separate Rust planner CPU budgets remain unchanged. Bound it
    # to the same eight lanes as budget_cli_workers(). The previous 60 s
    # ceiling timed out Step-5 under six concurrent subprocesses.
    return 30 * min(max(workers, 1), 8)


@pytest.mark.parametrize(("workers", "seconds"), [(1, 30), (2, 60), (6, 180), (8, 240)])
def test_resolver_plan_timeout_scales_with_worker_budget(workers, seconds):
    assert _resolver_plan_timeout(workers) == seconds


def capture_resolver_config_parity_batch(manifest_path: Path, binary: Path,
                                         programs: Path, hf_home: Path,
                                         temporary: Path, workers: int) -> None:
    """Run capture_resolver_config_parity across all live example configs once per process.

    Reuses one read-only launcher template cache and one compiled dummy WIP native fixture
    across isolated per-config sandboxes, parallelized up to `workers` subprocess lanes.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import sys
    import launcher_sandbox

    cases = json.loads(manifest_path.read_text())
    if not cases:
        return
    templates = temporary / "sandbox-templates"
    templates.mkdir(parents=True, exist_ok=True)
    launcher_sandbox.configure(templates)
    shared_native = _build_wip_native_fixture(temporary / "fixture-native.so")

    # Schedule heaviest families first (longest-processing-time-first) to avoid tail stalls.
    heavy_prefixes = ("kimi-", "step5-", "muse-", "glm53-", "deepseek-", "v41-", "hy4-", "mistral-")
    def priority(item: tuple[int, dict]) -> tuple[int, str]:
        name = Path(item[1]["example"]).name
        rank = next((i for i, p in enumerate(heavy_prefixes) if name.startswith(p)), len(heavy_prefixes))
        return (rank, name)

    ordered = sorted(enumerate(cases), key=priority)
    plan_timeout = _resolver_plan_timeout(workers)

    def run_case(index: int, entry: dict) -> tuple[str, float]:
        case_dir = temporary / f"case-{index}"
        case_dir.mkdir(parents=True, exist_ok=True)
        example = Path(entry["example"])
        snapshot = Path(entry["snapshot"])
        started = time.monotonic()
        capture_resolver_config_parity(
            snapshot, example, binary, programs, hf_home, case_dir,
            native_fixture=shared_native, plan_timeout=plan_timeout,
        )
        return example.name, time.monotonic() - started

    if workers <= 1:
        for index, entry in ordered:
            name, elapsed = run_case(index, entry)
            print(f"resolver parity: {name} ({elapsed:.2f}s)", file=sys.stderr)
        return

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_case, index, entry): Path(entry["example"]).name for index, entry in ordered}
        for future in as_completed(futures):
            name = futures[future]
            try:
                _, elapsed = future.result()
                print(f"resolver parity: {name} ({elapsed:.2f}s)", file=sys.stderr)
            except BaseException as exc:
                failures.append((name, exc))
    if failures:
        first_name, first_exc = failures[0]
        summary = ", ".join(f"{name}: {exc}" for name, exc in failures[:5])
        raise AssertionError(f"resolver parity failed for {len(failures)} config(s) ({summary})") from first_exc


def capture_glm_flash_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                          programs: Path, hf_home: Path, temporary: Path) -> None:
    """Flash's local/Spark layouts through its actual launcher and contract."""
    _, deployment = _capture_real_planner_launch(snapshot, example, binary, programs, hf_home,
        temporary, "test/glmf-real-plan", "glm5_flash")
    local = deployment["spark_ranks"] == 0
    assert deployment["prefill_unit_rows"] == (4096 if local else 2752), deployment
    assert deployment["prefill_waves"] == (1 if local else 3), deployment
    assert deployment["report"]["phase_ledger"], deployment
    if example.name == "glm53-flash-fitq2-4bpw-auto-max.config":
        assert deployment["report"]["encoder"]["kind"]["kind"] != "off", deployment
        strict_dir = temporary / "vision-on"
        strict_dir.mkdir()
        strict_output = strict_dir / "real-deployment.json"
        raw = example.read_text()
        config = dict(line.split("=", 1) for line in raw.splitlines()
                      if line and not line.startswith("#") and "=" in line)
        keys = _real_planner_keys(raw)
        gpus = int(config["RTX_GPUS"])
        strict_keys = "\n".join(line for line in keys.splitlines()
                                if not line.startswith("VISION=")) + "\nVISION=rtx\n"
        strict = _family_launch_result(strict_dir, json.loads((snapshot / "config.json").read_text()),
            "test/glm-real-plan", strict_keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
            extra_args=("--wip", "real-planner-test"), extra_env={
                "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
                "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
                "STUB_REAL_PLAN_OUTPUT": str(strict_output), "CUTEAFD_CDI_CHECK": "off"})
        assert strict.returncode == 0, strict.stderr
        vision_on = _read_real_deployment(strict_output)
        assert deployment["memory_layout"]["pool_tokens"] == vision_on["memory_layout"]["pool_tokens"]
        assert deployment["report"]["onboard_layers"] == 42


def capture_v41_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                    programs: Path, hf_home: Path, temporary: Path) -> None:
    """A shipped V4.1 config through the real launcher argv and CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    # Fake only hardware and execution: the planner reads the actual snapshot,
    # drafter and native export manifests, not a canned deployment response.
    keys = _real_planner_keys(raw)
    if "EXL3" in config["MODEL_ID"]:  # its Engram tables come from the official checkpoint
        engram = "models--" + V41_ENGRAM[0].replace("/", "--")
        (temporary / "hf/hub").mkdir(parents=True)
        (temporary / "hf/hub" / engram).symlink_to((hf_home / "hub" / engram).resolve(), target_is_directory=True)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/v41-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_SPARK_ROLES": f"tp{config['SPARK_COUNT']}",
            "STUB_SERVED_MODEL_ID": "test/v41-real-plan",
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if " plan " in line and "--deployment" in line and "--pool-tokens" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    if "KV_POOL_SIZE" in config:
        assert plans[0][plans[0].index("--kv-pool-size") + 1] == config["KV_POOL_SIZE"]
    assert "prefill reserve does not fit" not in result.stderr
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == "deepseek_v41", deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    # One shared prefill policy sizes the reserve and cuts it into three units; without Sparks one unit runs.
    rows, waves = config.get("PREFILL_BATCH_TOKENS", "2752"), 1 if config["SPARK_COUNT"] == "0" else 3
    assert (deployment["prefill_reserve_rows"], deployment["prefill_unit_rows"],
            deployment["prefill_waves"]) == (8192, int(rows), waves), deployment
    assert deployment["memory_layout"]["pool_tokens"] >= 1048576, deployment
    serve = next(shlex.split(line) for line in result.stderr.splitlines()
                 if "serve-native" in line and "--snapshot" in line)
    assert serve[serve.index("--prefill-batch-tokens") + 1] == rows
    assert serve[serve.index("--prefill-waves") + 1] == str(waves)
    assert serve[serve.index("--prefill-reserve-rows") + 1] == "8192"


@pytest.mark.parametrize(("card", "workers", "seconds"), [("min", 1, 30), ("max", 6, 180)])
def test_kimi_real_planner_timeout(tmp_path, monkeypatch, card, workers, seconds):
    example = ROOT / "examples/configs" / f"kimi-k31-exl3-k2-mc-{card}.config"
    (tmp_path / "config.json").write_text(json.dumps(_KIMI_CARDS[f"kimi-k31-mc-{card}"][0]))

    def launch(*args, extra_env, launch_timeout, **kwargs):
        assert extra_env["STUB_REAL_PLANNER_TIMEOUT"] == str(seconds)
        assert launch_timeout == LAUNCH_HANG_SECONDS + seconds - 30
        return subprocess.CompletedProcess(args, 1, stderr="planner failed")

    monkeypatch.setattr(sys.modules[__name__], "_family_launch_result", launch)
    with pytest.raises(AssertionError, match="planner failed"):
        capture_kimi_real_planner_launch(tmp_path, example, tmp_path / "cuteafd",
                                         tmp_path / "PROGRAMS.json", tmp_path, tmp_path,
                                         workers=workers)


def capture_kimi_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                     programs: Path, hf_home: Path, temporary: Path,
                                     *, workers: int) -> None:
    """Kimi's actual launcher auto pool/attention must reach the real CPU planner."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    keys = _real_planner_keys(raw, drop=("ATTENTION_PLACEMENT",))
    # Keep actual drafter headers for speculating examples in the isolated HF root.
    if drafter_id := config.get("SPECULATOR_MODEL_ID"):
        drafter = "models--" + drafter_id.replace("/", "--")
        hub = temporary / "hf" / "hub"
        hub.mkdir(parents=True)
        (hub / drafter).symlink_to((hf_home / "hub" / drafter).resolve(), target_is_directory=True)
    output = temporary / "real-deployment.json"
    plan_timeout = _resolver_plan_timeout(workers)
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/kimi-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        launch_timeout=_planner_launch_timeout(plan_timeout),
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER_TIMEOUT": str(plan_timeout),
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    # Single-owner placement retains the solver's Heads label with Whole-only modes.
    expected = "context" if gpus == 2 else "heads"
    assert deployment["report"]["attention_placement"] == expected, deployment
    maximum = 1048576
    served = min(maximum, deployment["memory_layout"]["pool_tokens"])
    assert any(note.startswith(f"Kimi API max context: {served} tokens;")
               for note in deployment["memory_layout"]["notes"]), deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert plans[0][plans[0].index("--attention-placement") + 1] == "auto"
    serve = next(shlex.split(line) for line in result.stderr.splitlines() if "serve-kimi --snapshot" in line)
    assert "--pool-tokens" not in serve
    assert "CUTEAFD_ATTENTION_PLACEMENT=auto" in serve
    assert ("--split-device" in serve) == (gpus == 2)
    for device in deployment["memory_layout"]["devices"]:
        if device["kind"] == "rtx":
            context_items = [item for item in device["items"] if item["group"].startswith("context ")]
            assert bool(context_items) == (gpus == 2)

def capture_v4_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                   programs: Path, hf_home: Path, temporary: Path) -> None:
    """Exercise a shipped DeepSeek V4 config -> real launcher argv -> real CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    # Fake only hardware and execution: the planner reads the real checkpoint,
    # drafter and exporter metadata through the shared V4 Recipe.
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/v4-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == "deepseek_v4", deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    assert deployment["memory_layout"]["pool_tokens"] >= 1048576, deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert plans[0][plans[0].index("--spark-ranks") + 1] == config["SPARK_COUNT"]
    assert "prefill reserve does not fit" not in result.stderr


def capture_qwen_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                     programs: Path, hf_home: Path, temporary: Path) -> None:
    """Exercise a shipped dense Qwen config -> real launcher argv -> real CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    # The launcher resolves the default dSpark drafter from HF_HOME, which the
    # sandbox replaces with a stub hub; link the installed snapshot into it so
    # the real plan reads the actual drafter metadata.
    if config.get("SPECULATOR") == "dspark":
        name = config.get("SPECULATOR_MODEL_ID", "RadixArk/Qwen3.8-27B-DSpark")
        revision = config.get("SPECULATOR_MODEL_REVISION") or "85ef153be924f17ce4bf62726954eeaa4a73e854"
        installed = hf_home / "hub" / f"models--{name.replace('/', '--')}" / "snapshots" / revision
        staged = temporary / "hf" / "hub" / f"models--{name.replace('/', '--')}" / "snapshots" / revision
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.symlink_to(installed)
    # Fake only hardware and execution. The planner reads the actual snapshot
    # and exporter metadata, not a canned deployment response.
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/qwen-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    # The automatic pool still holds the checkpoint's selected context, and KV
    # pages keep the planner's page geometry.
    assert deployment["memory_layout"]["pool_tokens"] >= 262144, deployment
    assert deployment["memory_layout"]["pool_tokens"] % 64 == 0, deployment
    assert deployment["prefill_unit_rows"] == 4096 and deployment["prefill_waves"] == 1, deployment
    assert deployment["spark_ranks"] == 0 and deployment["rtx_gpus"] == 1, deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert "prefill reserve does not fit" not in result.stderr

def capture_qwen4_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                    programs: Path, hf_home: Path, temporary: Path) -> None:
    """Shipped Qwen config -> real launcher argv -> real CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    assert int(config["SPARK_COUNT"]) == 0, "Qwen shipped configs are RTX-only (0 Sparks)"
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/qwen-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == "qwen4", deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    assert deployment["prefill_waves"] == 1 and deployment["prefill_unit_rows"] == 4096, deployment
    layout = deployment["memory_layout"]
    # Automatic pool: the checkpoint's own 262144-token context, then whatever
    # the card admits on top (636672 EXL3, 439040 NVFP4).
    assert layout["pool_tokens"] >= 262144, layout
    devices = layout["devices"]
    assert [device["kind"] for device in devices] == ["rtx"], devices
    assert devices[0]["kv_tokens"] == layout["pool_tokens"], devices
    groups = {item["group"] for item in devices[0]["items"]}
    # The shared Recipe filled the layout: pool, step workspaces and graphs.
    assert {"records", "state", "decode step", "prefill step", "weight arena"} <= groups, groups
    assert "graph reserve: qwen4.graphs.0" in groups, groups
    report = deployment["report"]
    # Automatic vision uses the KV minimum, not the 2M target, and the
    # launcher passes the admitted owner (or Off) to serving.
    encoder = report["encoder"]
    assert encoder["kind"]["kind"] == "rtx", encoder
    assert "vision packed weight arena" in groups, groups
    # Host owners come from the same recipe (no charge_host pass): PLE staging
    # and row cache, retained upload bounds and logits, against a host budget.
    host = {item["group"] for item in report["host_ledger"]["items"]}
    assert {"staging/mapped-table", "mapped-table/row-cache", "staging/tables-and-sync",
            "workspace/logits-host"} <= host, host
    assert any(budget["id"] == "host" for budget in report["phase_ledger"]["budgets"]), report["phase_ledger"]
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    serve = shlex.split(next(line for line in result.stderr.splitlines()
                             if "serve-qwen4 --snapshot" in line))
    assert "--local-experts" in serve, serve
    assert serve[serve.index("--vision") + 1] == f"rtx:{encoder['kind']['gpu']}", serve
    assert serve[serve.index("--pool-tokens") + 1] == "0", serve
    assert "prefill reserve does not fit" not in result.stderr


def capture_qwen4_real_spark_launch(snapshot: Path, example: Path, binary: Path,
                                   programs: Path, hf_home: Path, temporary: Path) -> None:
    """Installed EXL3 + four Sparks must keep expert roles through launcher dispatch."""
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/qwen-real-sparks", "RTX_GPUS=1\nGPU_MEMORY_CAP=31.8GiB\nSPARK_COUNT=4\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        physical_gpus=(0,), root_launcher=True, execute_workers=True,
        extra_args=("--wip", "qwen-real-sparks"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["spark_expert_world"] == 4 and deployment["spark_ranks"] == 4, deployment
    assert deployment["speculator"] == "off", deployment
    serve = next(shlex.split(line) for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert "--local-experts" not in serve and "--mtp" not in serve, serve
    # SSH traces echo the remote shell payload as well as its Docker command.
    workers = [shlex.split(line) for line in result.stderr.splitlines()
               if line.startswith("docker run -d ") and "cuteafd expertd-native --snapshot" in line]
    assert len(workers) == 4, result.stderr
    assert all(role["experts"] and role["layers"] for role in deployment["spark_roles"]), deployment

def capture_mimo_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                     programs: Path, hf_home: Path, temporary: Path) -> None:
    """Exercise shipped config -> real launcher argv -> real CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    sparks = int(config["SPARK_COUNT"])
    # Fake only hardware and execution. The planner reads the actual snapshot
    # and exporter metadata, not a canned deployment response.
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/mimo-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == "mimo_v2", deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    assert deployment["rtx_gpus"] == gpus, deployment
    assert deployment["spark_ranks"] == sparks, deployment
    assert deployment["memory_layout"]["pool_tokens"] >= 1048576, deployment
    assert deployment["prefill_waves"] == 3, deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert "prefill reserve does not fit" not in result.stderr
    # The plan charges the native MTP depth serve-mimo receives (0 without --mtp).
    serves = [shlex.split(line) for line in result.stderr.splitlines()
              if "serve-mimo" in line and "docker run -d" in line]
    assert len(serves) == 1, result.stderr
    serve = serves[0]
    serve_mtp = serve[serve.index("--mtp") + 1] if "--mtp" in serve else "0"
    assert "--native-mtp-layers" not in plans[0], plans[0]
    assert deployment["resolved_settings"]["native_mtp_layers"]["value"] == int(serve_mtp), (deployment["resolved_settings"], serve)
    # A shipped DFlash2 config charges its drafter in the admitted layout.
    if config.get("SPECULATOR") == "dflash2":
        assert "--draft" in serve, serve
        lead = next(device for device in deployment["memory_layout"]["devices"]
                    if device["kind"] == "rtx" and device["index"] == 0)
        assert any(item["category"] == "drafter" and item["bytes"] > 0 for item in lead["items"]), lead


def capture_speculator_override_parity(checkpoint: Path, binary: Path, temporary: Path) -> None:
    """One SPECULATOR_MODEL_ID/REVISION config, one drafter snapshot (#595).

    serve's --draft, the real planner on the config run-family hands it, and a direct
    `cuteafd plan --config` on the operator's file must all resolve the pinned revision.
    The drafter's refs/main names another snapshot, so a resolver that dropped the
    revision, or read any other key, lands on a different directory. CHECKPOINT carries
    a bundled dflash/ drafter, so legacy DRAFT_MODEL_* keys must leave that one in use.
    """
    drafter, pinned, main = "test/pinned-drafter", "c" * 40, "d" * 40

    def stage(case: Path) -> Path:
        root = case / "hf" / "hub" / f"models--{drafter.replace('/', '--')}"
        for revision in (pinned, main):
            (root / "snapshots" / revision).mkdir(parents=True)
            (root / "snapshots" / revision / "config.json").write_text("{}")
        (root / "refs").mkdir()
        (root / "refs" / "main").write_text(main)
        return (root / "snapshots" / pinned).resolve()

    def launch(case: Path, keys: str) -> subprocess.CompletedProcess[str]:
        return _family_launch_result(case, json.loads((checkpoint / "config.json").read_text()),
                                     "test/mimo-drafter-pair", keys, checkpoint_source=checkpoint)

    def planned_drafters(case: Path, snapshot: Path, *args: str) -> list[Path]:
        run = subprocess.run([str(binary), "plan", str(snapshot), "--files", "--json", *args],
                             env={**minimal_env(), "HF_HOME": str(case / "hf")},
                             capture_output=True, text=True, timeout=300)
        assert run.returncode == 0, run.stderr
        return [Path(extra["snapshot"]).resolve()
                for extra in json.loads(run.stdout).get("additional_snapshots", [])
                if extra["role"] == "drafter"]

    keys = (f"SPECULATOR=dflash2\nSPECULATOR_MODEL_ID={drafter}\n"
            f"SPECULATOR_MODEL_REVISION={pinned}\nVISION=off\nAUDIO=off\n")
    case = temporary / "speculator"
    expected = stage(case)
    result = launch(case, keys)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(shlex.split(line) for line in lines if "serve-mimo --snapshot" in line)
    plan = next(shlex.split(line) for line in lines if "cuteafd plan " in line and "--deployment" in line)
    assert "--drafter-snapshot" not in plan, "the MiMo planner resolves its drafter from the config"
    assert Path(serve[serve.index("--draft") + 1]).resolve() == expected, serve
    snapshot = Path(serve[serve.index("--snapshot") + 1])
    forwarded = next(Path(mount.removesuffix(":/run/cuteafd-plan.config:ro")) for mount in plan
                     if mount.endswith(":/run/cuteafd-plan.config:ro"))
    assert planned_drafters(case, snapshot, "--config", str(forwarded),
                            "--speculator", plan[plan.index("--speculator") + 1],
                            "--vision", "off", "--audio", "off") == [expected], forwarded.read_text()
    operator = case / "operator.config"
    operator.write_text(keys)
    assert planned_drafters(case, snapshot, "--config", str(operator)) == [expected]

    legacy_keys = (f"SPECULATOR=dflash2\nDRAFT_MODEL_ID={drafter}\n"
                   f"DRAFT_MODEL_REVISION={pinned}\nVISION=off\nAUDIO=off\n")
    legacy = temporary / "legacy"
    stage(legacy)
    refused = launch(legacy, legacy_keys)
    assert refused.returncode == 2, refused.stderr
    assert "unknown configuration key: DRAFT_MODEL_ID" in refused.stderr, refused.stderr
    operator = legacy / "operator.config"
    operator.write_text(legacy_keys)
    assert planned_drafters(legacy, snapshot, "--config", str(operator)) == []


def _coordinator_launches(stderr: str) -> list[list[str]]:
    launches = []
    for line in stderr.splitlines():
        if not line.startswith("docker run -d "):
            continue
        tokens = shlex.split(line)
        if "cuteafd" in tokens and any(re.fullmatch(r"serve-[a-z0-9-]+", argument)
                                      for argument in tokens[tokens.index("cuteafd") + 1:]):
            launches.append(tokens)
    return launches


@pytest.mark.parametrize("path", ["/builds/graph-reserve-extra", "/builds/serve-fixture with spaces"])
@pytest.mark.parametrize("command", ["serve-dsv4", "--vision off --audio off serve-native"])
def test_coordinator_launch_matching_ignores_serve_in_worker_paths(path, command):
    worker = (f'ssh worker-0 docker run -d -e HF_HOME={shlex.quote(path)} '
              'image cuteafd expertd-native --rank 0')
    local_worker = f'docker run -d -e HF_HOME={shlex.quote(path)} image cuteafd expertd-native'
    coordinator = f'docker run -d -v {shlex.quote(path + ":/hf")} image cuteafd {command} --listen 127.0.0.1:1'
    assert _coordinator_launches("\n".join([worker, local_worker, coordinator])) == [shlex.split(coordinator)]
    assert not _coordinator_launches(worker + "\n" + local_worker)


def capture_real_rank_launch(snapshot: Path, deployment_path: Path, temporary: Path, ranks: int) -> dict:
    """Rust contract supplies actual headers/deployment; only hardware is stubbed."""
    deployment = json.loads(deployment_path.read_text())
    cfg_path = snapshot / "config.json"
    if not cfg_path.is_file():
        cfg_path = snapshot / "params.json"
    config = json.loads(cfg_path.read_text())
    family = deployment["family"]
    # Never probe a live server's default port on the shared gate host (#1048).
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        api_port = listener.getsockname()[1]
    keys = (f"ADDR=127.0.0.1:{api_port}\nSPARK_COUNT={ranks}\nSPECULATOR=off\nVISION=off\nAUDIO=off\nMODEL_REVISION=\n"
            "COORDINATOR_DOCKER_INFERENCE=coordinator:test\nSPARK_EXPERT_DOCKER_INFERENCE=spark:test\n"
            "MAX_CONTEXT_TOKENS=262144\nMAX_OUTPUT_TOKENS=32768\nHOST_CACHE_BYTES=0\nPOOL_TOKENS=262144\n"
            f"RTX_GPUS={deployment['rtx_gpus']}\nSPARK_HOSTS=" +
            ",".join(f"worker-{rank}" for rank in range(ranks)) + "\n")
    keys += "".join(f"SPARK_{rank}_HOST=worker-{rank}\nSPARK_{rank}_LANE_A=192.0.2.{rank + 1}\n"
                    for rank in range(ranks))
    if family == "deepseek_v41":
        keys += "RTX_EXPERT_LAYERS=auto\n"
    model = "deepseek-ai/DeepSeek-V4.1-Flash" if family == "deepseek_v41" else "test/eight-rank"
    result = _family_launch_result(temporary, config, model, keys,
        physical_gpus=tuple(range(deployment["rtx_gpus"])), root_launcher=True,
        checkpoint_source=snapshot,
        extra_env={"STUB_REAL_DEPLOYMENT": str(deployment_path),
                   "STUB_APPLY_CLI_SETTINGS": "1", "STUB_SPARK_ROLES": "tp2;tp3;tp4;tp6;tp8",
                   "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr + result.stdout
    lines = _coordinator_launches(result.stderr)
    assert len(lines) == 1, result.stderr
    tokens = lines[0]
    argv = tokens[tokens.index("cuteafd"):]
    workers = [shlex.split(line) for line in result.stderr.splitlines()
               if "cuteafd expertd-native" in line]
    if family != "deepseek_v41":
        assert len(workers) == ranks, result.stderr
        for rank, worker in enumerate(sorted(workers, key=lambda w: int(w[w.index("--rank") + 1]))):
            assert worker[worker.index("--rank") + 1] == str(rank)
            assert worker[worker.index("--world") + 1] == str(ranks)
            device = next(device for device in deployment["memory_layout"]["devices"]
                          if device["kind"] == "spark" and device["index"] == rank)
            assert int(worker[worker.index("--device-budget-bytes") + 1]) == device["worker_budget_bytes"]
    layer_bytes = None
    if family == "deepseek_v41":
        arithmetic = subprocess.run(["bash", "-euc", 'source "$1"; release_spark_layer_bytes 8',
            "eight-rank", str(ROOT / "scripts/lib/release-common.sh")], capture_output=True, text=True, check=True)
        layer_bytes = int(arithmetic.stdout)
    return {"argv": argv, "layer_bytes": layer_bytes}


@pytest.mark.parametrize("keys", ["", "PREFILL_ROWS=1024\n"])
def test_mimo_prefill_launcher_rejects_legacy_batch_key(tmp_path, keys):
    result = _family_launch_result(tmp_path,
        {"model_type": "mimo_v2", "hidden_size": 6144, "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
        "test/mimo", "SPECULATOR=off\nVISION=off\nAUDIO=off\nPREFILL_BATCH_TOKENS=2048\n" + keys)
    assert result.returncode == 2, result.stderr
    assert "unused configuration key: PREFILL_BATCH_TOKENS" in result.stderr
    assert "cuteafd plan" not in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("value", ["fp8", "invalid"])
def test_glm_attention_precision_reaches_plan_and_serve(tmp_path, value):
    result = _family_launch_result(tmp_path,
        {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
        "test/model", f"SPECULATOR=off\nVISION=off\nAUDIO=off\nATTENTION_PRECISION={value}\n")
    if value == "invalid":
        assert result.returncode != 0
        assert "ATTENTION_PRECISION must be bf16 or fp8" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in lines if "serve-glm" in line and "--snapshot" in line)
    assert "--attention-precision fp8" in plan
    assert "--attention-precision fp8" in serve


def test_mimo_worker_selection_is_default_on_both_ends(tmp_path):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(
        tmp_path, config, "test/mimo",
        "SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready"})
    assert result.returncode == 0, result.stderr
    worker = next(line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line)
    coordinator = next(line for line in result.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert "--placement-handshake" not in worker
    assert "--placement-handshake" not in coordinator
    assert "worker bootstrap ready" in result.stderr


@pytest.mark.parametrize("keys,expected_flag", [("", None), ("DECODE_ROWS=auto\n", None), ("DECODE_ROWS=64\n", "--decode-rows 64"),
                                               ("CONCURRENCY=8\nDECODE_ROWS=32\n", "--decode-rows 32")])
def test_mimo_decode_rows_are_forwarded_from_global_key(tmp_path, keys, expected_flag):
    """serve-mimo resolves DECODE_ROWS through the shared contract (#438): explicit values reach it."""
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo",
        "SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + keys)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    coordinator = next(line for line in lines if "serve-mimo --snapshot" in line)
    if expected_flag is None:
        assert "--decode-rows" not in coordinator, coordinator
    else:
        assert expected_flag in coordinator and coordinator.count("--decode-rows") == 1, coordinator
    assert not any("--decode-rows" in line for line in lines if "cuteafd expertd-native" in line)


@pytest.mark.parametrize("setting", ["int8", "fp8:bf16", "i4:i8", "i4mr", "i8:i4mr"])
def test_qwen_invalid_kv_cache_fails_before_launch(tmp_path, setting):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/qwen", f"GQA_KV_CACHE={setting}\n")
    assert result.returncode == 2
    expected = f"GQA_KV_CACHE={setting} is not a qwen4 KV cache format (supported: fp8, bf16, i8, i8:i4, i4, i4m, i8:i4m)"
    refused = expected in result.stderr
    launched = "serve-qwen4 --snapshot" in result.stderr or "docker run -d" in result.stderr
    assert refused
    assert not launched


def _kv_flag(line: str, flag: str) -> str | None:
    argv = shlex.split(line)
    return argv[argv.index(flag) + 1] if flag in argv else None


def _kv_kind_config(family: str) -> dict:
    return {
        "qwen4": SPLIT_CONFIGS["qwen4"],
        "mimo_flash": {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
        "glm5": {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
        "glm5_flash": SPLIT_CONFIGS["glm5_flash"],
        "deepseek_v4": {"model_type": "deepseek_v4"},
    }[family]


@pytest.mark.parametrize("family", ["qwen4", "mimo_flash", "glm5", "deepseek_v4"])
def test_removed_kv_cache_key_is_unknown(tmp_path, family):
    model = {"glm5": "zai-org/GLM-5.3"}.get(family, "test/model")
    result = _family_launch_result(tmp_path, _kv_kind_config(family), model, "SPECULATOR=off\nKV_CACHE=fp8\n")
    assert result.returncode == 2, result.stderr
    assert "unknown configuration key: KV_CACHE" in result.stderr
    assert "deprecated" not in result.stderr and "was removed" not in result.stderr
    assert "docker run -d" not in result.stderr


# The launcher refuses values outside the GLM registry and RoPE storage for NoPE records. Served
# records reach the plan and serve (test_glm_mla_kv_cache_reaches_the_plan_and_serve).


def test_kv_format_is_an_unknown_key(tmp_path):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/qwen", "KV_FORMAT=fp8\n")
    assert result.returncode == 2, result.stderr
    assert "unknown configuration key: KV_FORMAT" in result.stderr
    assert "deprecated" not in result.stderr and "was removed" not in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("setting", ["int8", "i8:bf16"])
def test_mimo_invalid_kv_cache_fails_before_launch(tmp_path, setting):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo", f"SPECULATOR=off\nGQA_KV_CACHE={setting}\n")
    assert result.returncode == 2, result.stderr
    assert f"GQA_KV_CACHE={setting} is not a mimo_v2 KV cache format" in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("declared", ["qwen4", "glm5"])
def test_the_declared_build_family_launches_only_when_it_matches(tmp_path, declared):
    # Draft configs name FAMILY so wip.sh can scope a build before the checkpoint's
    # metadata is local (wip_aot_scopes); the launcher must accept the same config
    # (it refused it as "unused configuration key: FAMILY") and check it at launch.
    result = _family_launch_result(
        tmp_path, SPLIT_CONFIGS["qwen4"], "test/model", f"SPECULATOR=off\nVISION=off\nAUDIO=off\nFAMILY={declared}\n")
    assert "unused configuration key" not in result.stderr
    if declared == "qwen4":
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 2, result.stderr
        assert "FAMILY=glm5 does not match the checkpoint (qwen4)" in result.stderr
        assert "docker run -d" not in result.stderr


def test_the_wip_slot_root_a_card_config_names_launches_every_family(tmp_path):
    # The card harness launches each card from a generated config that names the
    # WIP root it staged, and the shared `--wip` staging hands that root to every
    # rank's staging script. A family whose allowed set omits it dies before any
    # container runs ("unused configuration key: WIP_ROOT"), so the key must be
    # accepted here and must reach the ranks, as each Spark names it: the same
    # builds-relative root under that host's own cache root (expanded there).
    root = tmp_path / "home" / "Developer/cuteafd/peerswarm.state/caches" / "builds" / "configured" / "wip"
    result = _family_launch_result(
        tmp_path, SPLIT_CONFIGS["qwen4"], "test/model",
        f"SPECULATOR=off\nVISION=off\nAUDIO=off\nWIP_ROOT={root}\n",
        extra_args=("--wip", "slot-test"))
    assert result.returncode == 0, result.stderr
    assert "unused configuration key" not in result.stderr
    stages = [line for line in result.stderr.splitlines() if line.startswith("ssh h0 bash -s -- slot-test")]
    spark_root = "$HOME/Developer/cuteafd/peerswarm.state/caches/builds/configured/wip"
    assert any(f" {spark_root} " in line for line in stages), "\n".join(stages)
    assert not any(str(root) in line for line in stages), "\n".join(stages)


@pytest.mark.parametrize("count", [9, 10])
def test_custom_hosts_reject_out_of_transport_range_worlds(count):
    hosts = ",".join(f"spark-{rank}.example" for rank in range(count))
    result = subprocess.run(["bash", "-c", 'set -eu; source "$1"; release_spark_host_rows "$2" "$3"',
                             "test", str(ROOT / "scripts/lib/release-common.sh"), hosts, str(count)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert f"SPARK_HOSTS must name exactly SPARK_COUNT={count} hosts" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("host,lane_a,message", [
    ("spark-5.example", "", "configure SPARK_<rank>_HOST and LANE_A"),
    ("spark-5.example,spark-5.example", "192.0.2.6", "duplicate host"),
    ("spark-5.example,", "192.0.2.6", "comma-separated Spark pool host list"),
    ("spark;bad", "192.0.2.6", "comma-separated Spark pool host list"),
])
def test_explicit_custom_hosts_fail_closed(host, lane_a, message):
    env = {**minimal_env(), "SPARK_5_HOST": "spark-5.example", "SPARK_5_LANE_A": lane_a}
    result = subprocess.run(["bash", "-c", 'set -eu; source "$1"; release_spark_host_rows "$2" "$3"',
                             "test", str(ROOT / "scripts/lib/release-common.sh"), host,
                             str(len(host.split(",")))], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert message in result.stderr


def _coordinator_gpus(launch: str) -> list[int]:
    """The coordinator container's GPUs as host indices, in CUDA (logical) order."""
    from launcher_sandbox import FAKE_GPU_UUIDS
    argv = shlex.split(launch)
    cdi = [FAKE_GPU_UUIDS.index(a.split("=", 1)[1]) for a in argv if a.startswith("nvidia.com/gpu=")]
    visible = next(a.split("=", 1)[1] for a in argv if a.startswith("CUDA_VISIBLE_DEVICES="))
    assert [FAKE_GPU_UUIDS.index(u) for u in visible.split(",")] == cdi, launch
    return cdi


def _family_launch_lines(tmp_path: Path, family_config: dict, model: str, keys: str) -> str:
    return _family_launch_result(tmp_path, family_config, model, keys).stderr


@pytest.mark.parametrize("vision", ["rtx", "off"])
def test_mistral_large4_media_cache_reaches_plan_and_serve_only_with_vision(tmp_path, vision):
    config = {"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4",
              "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1},
              "vision_config": {"model_type": "pixtral", "num_hidden_layers": 30}}
    placement = {"kind": "rtx", "gpu": 0} if vision == "rtx" else {"kind": "off"}
    plan = {"placement_supported": True, "fits": True, "spark_ranks": 1, "max_image_tokens": 55 * 56,
            "encoder_plan_hash": "ab" * 32, "encoder": {"kind": placement, "replicas": []}}
    keys = f"RTX_GPUS=1\nSPECULATOR=off\nAUDIO=off\nVISION={'auto' if vision == 'rtx' else 'off'}\nMEDIA_CACHE_BYTES=2GiB\n"
    result = _family_launch_result(tmp_path, config, "test/ml4", keys, encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    serve = next(shlex.split(line) for line in result.stderr.splitlines()
                 if "docker run -d" in line and "serve-glm" in line)
    planned = next(shlex.split(line) for line in result.stderr.splitlines()
                   if "cuteafd plan" in line and "--deployment" in line)
    for argv in (serve, planned):
        assert ("--media-cache-bytes" in argv) == (vision == "rtx")
        if vision == "rtx":
            assert argv[argv.index("--media-cache-bytes") + 1] == "2GiB"


def test_glm53_all_local_two_rtx_launch_has_no_spark_peers(tmp_path):
    result = _family_launch_result(tmp_path, {
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3,
    }, "test/glm", "SPARK_COUNT=0\nRTX_GPUS=2\nRTX_EXPERT_LAYERS=all\nSPECULATOR=off\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-glm " in line)
    assert "--split-device 1" in launch
    assert "--rtx-expert-layers all" in launch
    assert "--peers" not in launch
    assert "cuteafd expertd-native" not in result.stderr
    assert "--local-experts" not in launch
    assert "--prefill-waves 1" in launch and "CUTEAFD_GLM_PREFILL_LANES" not in launch
    assert "--rdma-endpoints" not in result.stderr


GLMF_TWO_LAYER = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
                  "layer_types": ["linear_attention", "deepseek_sparse_attention"]}


MEMORY_POLICY_KEYS = {
    "GPU_MEMORY_CAP": ("--gpu-memory-cap", "80GiB"), "SPARK_MEMORY_CAP": ("--spark-memory-cap", "100GiB"),
    "GPU_RESERVE": ("--gpu-reserve", "3GiB"), "SPARK_RESERVE": ("--spark-reserve", "2.5GiB"),
    "FAMILY_RESERVE": ("--family-reserve", "512MiB"), "MEMORY_PADDING": ("--memory-padding", "100MiB"), "KV_TARGET_TOKENS": ("--kv-target-tokens", "1048576"),
    "GRAPH_DISABLE_LOW_MEM": ("--graph-disable-low-mem", "gpu0=50MiB,gpu1=0"),
    "GRAPH_NODE_PADDING": ("--graph-node-padding", "rtx=2.5%,spark=20"),
    "KV_MIN_TOKENS": ("--kv-min-tokens", "131072"), "KV_MAX_TOKENS": ("--kv-max-tokens", "4194304"),
}


GLMF_CONFIG = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
               "layer_types": ["linear_attention", "deepseek_sparse_attention"]}


@pytest.mark.parametrize("family,config,subcmd,model,rtx_gpus,keys,expected_flag", [
    ("glm5_flash", GLMF_CONFIG, "cuteafd serve-glmf", "test/glmf", 1, "", None),
    ("glm5_flash", GLMF_CONFIG, "cuteafd serve-glmf", "test/glmf", 2, "DECODE_ROWS=128\n", "--decode-rows 128"),
    ("glm5", {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
     "cuteafd serve-glm", "test/glm5", 1, "DECODE_ROWS=auto\n", None),
    ("glm5", {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
     "cuteafd serve-glm", "test/glm5", 2, "DECODE_ROWS=64\n", "--decode-rows 64"),
    ("mistral_large4", {"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4",
                        "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1}},
     "cuteafd serve-glm", "test/ml4", 1, "DECODE_ROWS=64\n", "--decode-rows 64"),
    ("mistral_large4", {"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4",
                        "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1}},
     "cuteafd serve-glm", "test/ml4", 2, "DECODE_ROWS=128\n", "--decode-rows 128"),
    ("deepseek_v4", {"model_type": "deepseek_v4"}, "cuteafd serve-dsv4", "test/dsv4", 1, "DECODE_ROWS=128\n", "--decode-rows 128"),
    ("deepseek_v4", {"model_type": "deepseek_v4"}, "cuteafd serve-dsv4", "test/dsv4", 2, "DECODE_ROWS=auto\n", None),
])
def test_track_a_mla_decode_rows_are_forwarded_from_global_key(tmp_path, family, config, subcmd, model, rtx_gpus, keys, expected_flag):
    """Track A MLA families (glm5_flash, glm5, mistral_large4, deepseek_v4) forward explicit DECODE_ROWS up to 128 on 1 or 2 RTX."""
    result = _family_launch_result(tmp_path, config, model, f"RTX_GPUS={rtx_gpus}\n" + keys)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    launch = next(line for line in lines if subcmd in line)
    if expected_flag is None:
        assert "--decode-rows" not in launch, launch
    else:
        assert expected_flag in launch and launch.count("--decode-rows") == 1, launch
    assert not any("--decode-rows" in line for line in lines if "cuteafd expertd-native" in line)


@pytest.mark.parametrize("keys,message", [
    ("RTX_GPUS=2\nDECODE_ROWS=256\n", "glmf2_*_m256"),
    ("RTX_GPUS=1\nDECODE_ROWS=256\n", "glmf_*_m256"),
    ("RTX_GPUS=1\nDECODE_ROWS=wide\n", "DECODE_ROWS must be auto or a positive integer"),
    ("RTX_GPUS=1\nGLM5_FLASH_DECODE_ROWS=128\n", "GLM5_FLASH_DECODE_ROWS"),
])
def test_glmf_decode_rows_reject_unsupported_layouts_before_launch(tmp_path, keys, message):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["glm5_flash"], "test/glmf", keys)
    assert result.returncode != 0 and message in result.stderr, result.stderr


GLMF_FITQ_CONFIG = {**GLMF_CONFIG, "quantization_config": {"quant_method": "exl3", "bits": 4, "codebook": "fitq"}}
EXL3_PREFILL_KEYS = "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"


def _deployment_plans(result: subprocess.CompletedProcess[str]) -> list[list[str]]:
    """The argv of every full plan the launcher ran, in order."""
    return [line.replace("\\", "").split() for line in result.stderr.splitlines()
            if " plan " in line and "--deployment" in line and line.startswith("docker ")]


@pytest.mark.parametrize("embedding", [None, "gpu", "host"])
def test_glmf_plan_and_server_get_the_same_embedding_placement(tmp_path, embedding):
    keys = "RTX_GPUS=2\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    if embedding:
        keys += f"EMBEDDING={embedding}\n"
    result = _family_launch_result(tmp_path, GLMF_FITQ_CONFIG, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-glmf" in line)
    for argv in [*plans, shlex.split(serve)]:
        assert argv.count("--embedding-placement") == 1, argv
        assert argv[argv.index("--embedding-placement") + 1] == (embedding or "gpu")


@pytest.mark.parametrize("value", [None, "auto", "int8", "exact", "core:int8,rtx:exact"])
def test_glmf_exl3_prefill_reaches_the_plan_and_the_coordinator_alone(tmp_path, value):
    # The plan prices and refuses what the engine will run, so it gets the same value (#898). The coordinator's
    # plan seals the resolved mode into the Spark workers' selection (#830); a worker setting would be a second
    # source for it.
    keys = EXL3_PREFILL_KEYS + ("" if value is None else f"EXL3_PREFILL={value}\n")
    result = _family_launch_result(tmp_path, GLMF_FITQ_CONFIG, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    passed = [] if value in (None, "auto") else ["--exl3-prefill", value]  # auto is the plan's own default
    assert plans, result.stderr
    for plan in plans:
        assert [word for i, word in enumerate(plan) if "--exl3-prefill" in plan[max(i - 1, 0):i + 1]] == passed, plan
    lines = result.stderr.splitlines()
    workers = [line for line in lines if "cuteafd expertd-native" in line]
    serve = next(line for line in lines if "cuteafd serve-glmf" in line)
    assert len(workers) == 2, result.stderr
    for launch, expected in [(serve, [f"CUTEAFD_EXL3_PREFILL={value or 'auto'}"]), *((worker, []) for worker in workers)]:
        assert [word for word in launch.replace("\\", "").split() if "CUTEAFD_EXL3_PREFILL=" in word] == expected, launch



@pytest.mark.parametrize("value", [None, "auto"])
def test_automatic_exl3_decode_leaves_a_launch_without_int8_decode_as_it_was(tmp_path, value):
    keys = EXL3_PREFILL_KEYS + (f"EXL3_DECODE={value}\n" if value else "")
    result = _family_launch_result(tmp_path, GLMF_FITQ_CONFIG, "test/glmf", keys)
    assert result.returncode == 0, result.stderr
    assert "exl3-decode" not in result.stderr and "EXL3_DECODE" not in result.stderr, result.stderr


def _qwen4_fitq2_launch(tmp_path, keys, planned):
    config = _qwen4_moe_config()
    config["quantization_config"] = {"quant_method": "exl3", "bits": 3, "codebook": "fitq"}
    result = _family_launch_result(tmp_path, config, "test/qwen4-fitq2",
                                   QWEN_MOE_1RTX_LOCAL + "VISION=off\nSPECULATOR=off\n" + keys,
                                   physical_gpus=(0,), root_launcher=True, extra_env={"STUB_PLAN_EXL3_DECODE": planned})
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    return result, plans, [word for word in serve.replace("\\", "").split() if "CUTEAFD_EXL3_DECODE=" in word]


@pytest.mark.parametrize("asked", ["", "EXL3_DECODE=auto\n"])
@pytest.mark.parametrize("planned,why", [("int8", "auto: int8, which this launch and its programs can run"),
                                         ("exact", "auto: 16 bits, because this launch has experts on Sparks"),
                                         ("core:int8,rtx:exact", "auto: 16 bits for the experts, because this launch has experts on Sparks")])
def test_the_server_decodes_with_what_the_plan_made_of_auto(tmp_path, asked, planned, why):
    result, plans, served = _qwen4_fitq2_launch(tmp_path, asked, f"{planned}|{why}")
    assert all("--exl3-decode" not in plan for plan in plans), "the plan's own default is auto"
    assert served == [f"CUTEAFD_EXL3_DECODE={planned}"]
    assert f"EXL3_DECODE=auto -> {planned} ({why})" in result.stderr
    # The server's own log gives the reason for 16 bits, also of one part, and there is none for int8.
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert ("CUTEAFD_EXL3_DECODE_WHY=this launch has experts on Sparks" in serve.replace("\\", "")) == (planned != "int8"), serve
    assert ("CUTEAFD_EXL3_DECODE_WHY" in serve) == (planned != "int8"), serve


@pytest.mark.parametrize("asked,planned", [("core:auto", "core:int8,rtx:exact"), ("core:exact,rtx:auto", "core:exact,rtx:int8")])
def test_the_server_gets_the_whole_answer_to_a_partly_automatic_request(tmp_path, asked, planned):
    result, plans, served = _qwen4_fitq2_launch(tmp_path, f"EXL3_DECODE={asked}\n", f"{planned}|auto: int8")
    assert all(plan[plan.index("--exl3-decode") + 1] == asked for plan in plans), plans
    assert served == [f"CUTEAFD_EXL3_DECODE={planned}"], "the container command has the plan's answer once"


@pytest.mark.parametrize("value", ["exact", "int8", "core:int8", "core:exact,rtx:int8"])
def test_exl3_decode_set_by_name_reaches_the_plan_and_the_coordinator(tmp_path, value):
    result, plans, served = _qwen4_fitq2_launch(tmp_path, f"EXL3_DECODE={value}\n", f"{value}|explicit")
    assert all(plan[plan.index("--exl3-decode") + 1] == value for plan in plans), plans
    assert served == [f"CUTEAFD_EXL3_DECODE={value}"] and "EXL3_DECODE=auto" not in result.stderr


@pytest.mark.parametrize("value", ["rtx:int8", "core:exact,rtx:int8"])
def test_routed_only_int8_decode_reaches_glmf_and_nemochonk_coordinators(tmp_path, value):
    glmf_dir = tmp_path / "glmf"
    glmf_dir.mkdir()
    glmf_keys = "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    result = _family_launch_result(glmf_dir, GLMF_FITQ_CONFIG, "test/glmf-fitq2", glmf_keys + f"EXL3_DECODE={value}\n",
                                   physical_gpus=(0,), root_launcher=True)
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all(plan[plan.index("--exl3-decode") + 1] == value for plan in plans), plans
    serve = next(line for line in result.stderr.splitlines() if "serve-glmf --snapshot" in line)
    assert f"CUTEAFD_EXL3_DECODE={value}" in serve.replace("\\", ""), serve

    nemo_dir = tmp_path / "nemochonk"
    nemo_dir.mkdir()
    nemo_cfg = {**_nemochonk_config(with_mtp=True), "quantization_config": {"quant_method": "exl3", "codebook": "fitq"}}
    ckpt = nemo_dir / "nemochonk_ckpt"
    ckpt.mkdir()
    (ckpt / "params.json").write_text(json.dumps(nemo_cfg))
    (ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    nemo_res = _family_launch_result(
        nemo_dir, nemo_cfg, NEMOCHONK_MODEL, NEMOCHONK_KEYS + f"EXL3_DECODE={value}\n",
        extra_args=("--wip", "nemochonk-test"), checkpoint_source=ckpt,
    )
    assert nemo_res.returncode == 0, nemo_res.stderr
    nemo_plans = _deployment_plans(nemo_res)
    assert nemo_plans and all(plan[plan.index("--exl3-decode") + 1] == value for plan in nemo_plans), nemo_plans
    nemo_serve = next(line for line in nemo_res.stderr.splitlines() if "serve-nemochonk --snapshot" in line)
    assert f"CUTEAFD_EXL3_DECODE={value}" in nemo_serve.replace("\\", ""), nemo_serve


@pytest.mark.parametrize("asked", ["", "EXL3_DECODE=auto\n", "EXL3_DECODE=core:auto,rtx:int8\n"])
def test_glmf_fitq2_buckets_on_reaches_plan_and_auto_falls_back_core_to_exact(tmp_path, asked):
    # #1473: run.sh must pass DECODE_GRAPH_BUCKETS=on to `cuteafd plan` so GLM Flash FITQ 2.0
    # settles EXL3_DECODE=auto to core:exact,rtx:int8 (16-bit core, INT8 experts) instead of
    # settling to int8 and colliding with the server's bucketed-graph refusal.
    glmf_keys = (
        "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\n"
        "VISION=off\nAUDIO=off\nDECODE_GRAPH_BUCKETS=on\n" + asked
    )
    result = _family_launch_result(
        tmp_path, GLMF_FITQ_CONFIG, "test/glmf-fitq2", glmf_keys,
        physical_gpus=(0, 1), root_launcher=True,
        extra_env={"STUB_PLAN_FITQ_DECODE_BY_BUCKETS": "1"},
    )
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all(plan[plan.index("--decode-graph-buckets") + 1] == "on" for plan in plans), plans
    serve = next(line for line in result.stderr.splitlines() if "serve-glmf --snapshot" in line)
    assert _kv_flag(serve, "--decode-graph-buckets") == "on", serve
    assert "CUTEAFD_EXL3_DECODE=core:exact,rtx:int8" in serve.replace("\\", ""), serve
    assert "CUTEAFD_EXL3_DECODE_WHY=DECODE_GRAPH_BUCKETS=on needs live-row programs, which the dense core has at 16 bits only" in serve.replace("\\", ""), serve
    assert "-> core:exact,rtx:int8 (auto: 16 bits for the dense core, because DECODE_GRAPH_BUCKETS=on needs live-row programs" in result.stderr


@pytest.mark.parametrize("value", ["int8", "core:int8"])
def test_glmf_fitq2_buckets_on_refuses_explicit_core_int8_by_name(tmp_path, value):
    # #1473: explicit EXL3_DECODE=int8 / core:int8 with DECODE_GRAPH_BUCKETS=on reaches the plan
    # alongside --decode-graph-buckets on and stays refused by name before serve-glmf starts.
    glmf_keys = (
        "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\n"
        f"VISION=off\nAUDIO=off\nDECODE_GRAPH_BUCKETS=on\nEXL3_DECODE={value}\n"
    )
    result = _family_launch_result(
        tmp_path, GLMF_FITQ_CONFIG, "test/glmf-fitq2", glmf_keys,
        physical_gpus=(0, 1), root_launcher=True,
        extra_env={"STUB_PLAN_FITQ_DECODE_BY_BUCKETS": "1"},
    )
    assert result.returncode != 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all(plan[plan.index("--decode-graph-buckets") + 1] == "on" for plan in plans), plans
    assert all(plan[plan.index("--exl3-decode") + 1] == value for plan in plans), plans
    assert "DECODE_GRAPH_BUCKETS=on needs live-row programs, which the dense core has at 16 bits only" in result.stderr
    assert "serve-glmf --snapshot" not in result.stderr


@pytest.mark.parametrize("value", ["rtx:int8", "core:exact,rtx:int8", "exact"])
def test_glmf_fitq2_buckets_on_allows_explicit_exact_core_modes(tmp_path, value):
    glmf_keys = (
        "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\n"
        f"VISION=off\nAUDIO=off\nDECODE_GRAPH_BUCKETS=on\nEXL3_DECODE={value}\n"
    )
    result = _family_launch_result(
        tmp_path, GLMF_FITQ_CONFIG, "test/glmf-fitq2", glmf_keys,
        physical_gpus=(0, 1), root_launcher=True,
        extra_env={"STUB_PLAN_FITQ_DECODE_BY_BUCKETS": "1"},
    )
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all(plan[plan.index("--decode-graph-buckets") + 1] == "on" for plan in plans), plans
    assert all(plan[plan.index("--exl3-decode") + 1] == value for plan in plans), plans
    serve = next(line for line in result.stderr.splitlines() if "serve-glmf --snapshot" in line)
    assert _kv_flag(serve, "--decode-graph-buckets") == "on", serve
    assert f"CUTEAFD_EXL3_DECODE={value}" in serve.replace("\\", ""), serve


@pytest.mark.parametrize("value", ["int8", "core:int8"])
def test_glmf_fitq2_explicit_core_int8_reaches_plan_and_server_without_buckets_on(tmp_path, value):
    # #1378: GLM Flash FITQ 2.0 supports dense-core INT8 decode when DECODE_GRAPH_BUCKETS != on.
    glmf_keys = (
        "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\n"
        f"VISION=off\nAUDIO=off\nEXL3_DECODE={value}\n"
    )
    result = _family_launch_result(
        tmp_path, GLMF_FITQ_CONFIG, "test/glmf-fitq2", glmf_keys,
        physical_gpus=(0, 1), root_launcher=True,
        extra_env={"STUB_PLAN_FITQ_DECODE_BY_BUCKETS": "1"},
    )
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all("--decode-graph-buckets" not in plan for plan in plans), plans
    assert all(plan[plan.index("--exl3-decode") + 1] == value for plan in plans), plans
    serve = next(line for line in result.stderr.splitlines() if "serve-glmf --snapshot" in line)
    assert f"CUTEAFD_EXL3_DECODE={value}" in serve.replace("\\", ""), serve


@pytest.mark.parametrize("asked", ["", "EXL3_DECODE=auto\n"])
def test_hy4_flash_fitq2_buckets_on_reaches_plan_and_auto_falls_back_to_exact(tmp_path, asked):
    # #1473: Hy4-flash FITQ 2.0 shared the same launcher gap as GLM Flash — passing
    # DECODE_GRAPH_BUCKETS=on to `cuteafd plan` lets EXL3_DECODE=auto resolve to exact
    # (16-bit core and experts) instead of settling on int8 and failing at server start.
    keys = HY4F_KEYS + "DECODE_GRAPH_BUCKETS=on\n" + asked
    result = _family_launch_result(
        tmp_path, HY4F_FITQ_CONFIG, "test/hy4f-fitq2", keys,
        physical_gpus=(0,), root_launcher=True, addendum={"engram_fp8": {"format": "fp8"}},
        extra_env={"STUB_PLAN_FITQ_DECODE_BY_BUCKETS": "1"},
    )
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all(plan[plan.index("--decode-graph-buckets") + 1] == "on" for plan in plans), plans
    serve = next(line for line in result.stderr.splitlines() if "serve-hy4f --snapshot" in line)
    assert _kv_flag(serve, "--decode-graph-buckets") == "on", serve
    assert "CUTEAFD_EXL3_DECODE=exact" in serve.replace("\\", ""), serve
    assert "CUTEAFD_EXL3_DECODE_WHY=DECODE_GRAPH_BUCKETS=on needs live-row decode programs, which Hy4-flash has at 16 bits only" in serve.replace("\\", ""), serve
    assert "EXL3_DECODE=auto -> exact (auto: 16 bits, because DECODE_GRAPH_BUCKETS=on needs live-row decode programs" in result.stderr


@pytest.mark.parametrize("value", ["int8", "core:int8", "rtx:int8"])
def test_hy4_flash_fitq2_buckets_on_refuses_explicit_int8_by_name(tmp_path, value):
    # #1473: explicit INT8 decode on Hy4-flash FITQ 2.0 with DECODE_GRAPH_BUCKETS=on reaches
    # the plan alongside --decode-graph-buckets on and stays refused by name before launch.
    keys = HY4F_KEYS + f"DECODE_GRAPH_BUCKETS=on\nEXL3_DECODE={value}\n"
    result = _family_launch_result(
        tmp_path, HY4F_FITQ_CONFIG, "test/hy4f-fitq2", keys,
        physical_gpus=(0,), root_launcher=True, addendum={"engram_fp8": {"format": "fp8"}},
        extra_env={"STUB_PLAN_FITQ_DECODE_BY_BUCKETS": "1"},
    )
    assert result.returncode != 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all(plan[plan.index("--decode-graph-buckets") + 1] == "on" for plan in plans), plans
    assert all(plan[plan.index("--exl3-decode") + 1] == value for plan in plans), plans
    assert "DECODE_GRAPH_BUCKETS=on needs live-row decode programs, which Hy4-flash has at 16 bits only" in result.stderr
    assert "serve-hy4f --snapshot" not in result.stderr and not _coordinator_launches(result.stderr)


def test_hy4_flash_fitq2_buckets_on_allows_explicit_exact(tmp_path):
    keys = HY4F_KEYS + "DECODE_GRAPH_BUCKETS=on\nEXL3_DECODE=exact\n"
    result = _family_launch_result(
        tmp_path, HY4F_FITQ_CONFIG, "test/hy4f-fitq2", keys,
        physical_gpus=(0,), root_launcher=True, addendum={"engram_fp8": {"format": "fp8"}},
        extra_env={"STUB_PLAN_FITQ_DECODE_BY_BUCKETS": "1"},
    )
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all(plan[plan.index("--decode-graph-buckets") + 1] == "on" for plan in plans), plans
    assert all(plan[plan.index("--exl3-decode") + 1] == "exact" for plan in plans), plans
    serve = next(line for line in result.stderr.splitlines() if "serve-hy4f --snapshot" in line)
    assert _kv_flag(serve, "--decode-graph-buckets") == "on", serve
    assert "CUTEAFD_EXL3_DECODE=exact" in serve.replace("\\", ""), serve


@pytest.mark.parametrize("buckets", [None, "auto", "on", "off"])
def test_v41_decode_graph_buckets_reaches_plan_and_coordinator(tmp_path, buckets):
    _snapshot(tmp_path / "hf", V41_ENGRAM[0], {"model_type": "deepseek_v41"}, V41_ENGRAM[1])
    keys = "SPARK_COUNT=2\nVISION=off\n" + (f"DECODE_GRAPH_BUCKETS={buckets}\n" if buckets else "")
    result = _family_launch_result(
        tmp_path, {"model_type": "deepseek_v41"}, "test/v41-buckets", keys,
        extra_args=("--wip", "v41-buckets-test"),
        extra_env={"STUB_SERVED_MODEL_ID": "test/v41-buckets"},
    )
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-native " in line)
    assert _kv_flag(plan, "--decode-graph-buckets") == buckets, plan
    assert _kv_flag(serve, "--decode-graph-buckets") == buckets, serve


def test_other_fitq2_families_decode_graph_buckets_plan_forwarding_audit(tmp_path, muse_glimmer_config):
    # #1473 audit across the remaining 4 FITQ 2.0 families:
    # 1. Qwen4 MoE FITQ 2.0: launcher forwards --decode-graph-buckets on to the plan, where
    #    the FITQ 2.0 trellis core refuses it before launch.
    qwen_dir = tmp_path / "qwen4_moe"
    qwen_dir.mkdir()
    qwen_cfg = _qwen4_moe_config()
    qwen_cfg["quantization_config"] = {"quant_method": "exl3", "bits": 3, "codebook": "fitq"}
    qwen_res = _family_launch_result(
        qwen_dir, qwen_cfg, "test/qwen4-fitq2",
        QWEN_MOE_1RTX_LOCAL + "VISION=off\nSPECULATOR=off\nDECODE_GRAPH_BUCKETS=on\n",
        physical_gpus=(0,), root_launcher=True,
        extra_env={"STUB_PLAN_FITQ_DECODE_BY_BUCKETS": "1"},
    )
    assert qwen_res.returncode != 0, qwen_res.stderr
    qwen_plans = _deployment_plans(qwen_res)
    assert qwen_plans and all(plan[plan.index("--decode-graph-buckets") + 1] == "on" for plan in qwen_plans), qwen_plans
    assert "trellis core requires exact-row decode graphs" in qwen_res.stderr
    assert "serve-qwen4 --snapshot" not in qwen_res.stderr

    # 2. NemoChonk FITQ 2.0: DECODE_GRAPH_BUCKETS=on is refused by the launcher before planning.
    nemo_dir = tmp_path / "nemochonk"
    nemo_dir.mkdir()
    nemo_cfg = {**_nemochonk_config(with_mtp=True), "quantization_config": {"quant_method": "fitq"}}
    nemo_res = _family_launch_result(
        nemo_dir, nemo_cfg, "test/nemochonk-fitq2",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nDECODE_GRAPH_BUCKETS=on\n",
        physical_gpus=(0,), root_launcher=True,
    )
    assert nemo_res.returncode == 2 and "DECODE_GRAPH_BUCKETS=on is not yet qualified for nemochonk" in nemo_res.stderr
    assert not _deployment_plans(nemo_res) and "serve-nemochonk --snapshot" not in nemo_res.stderr

    # 3. Muse-Glimmer FITQ 2.0: launcher forwards --decode-graph-buckets on to both plan and serve
    #    (Glimmer ships #1147 dense INT8 *_a8_decode_live twins).
    glimmer_dir = tmp_path / "glimmer"
    glimmer_dir.mkdir()
    glimmer_cfg = json.loads(json.dumps(muse_glimmer_config))
    glimmer_cfg["quantization_config"] = {
        "quant_method": "fitq", "version": "2.0", "tile_order": "input_major", "manifest": "fitq_manifest.json",
    }
    glimmer_res = _family_launch_result(
        glimmer_dir, glimmer_cfg, "meta-models/Muse-Glimmer-1.5-30B",
        "RTX_GPUS=1\nSPARK_COUNT=0\nVISION=off\nDECODE_GRAPH_BUCKETS=on\n",
        extra_args=("--wip", "glimmer-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0,
                      "encoder_plan_hash": "ab" * 32, "encoder": None},
        extra_env={"STUB_PLAN_EXL3_DECODE": "int8|auto: int8, which this launch and its programs can run"},
    )
    assert glimmer_res.returncode == 0, glimmer_res.stderr
    glimmer_plans = _deployment_plans(glimmer_res)
    assert glimmer_plans and all(plan[plan.index("--decode-graph-buckets") + 1] == "on" for plan in glimmer_plans), glimmer_plans
    glimmer_serve = next(line for line in glimmer_res.stderr.splitlines() if "serve-muse-glimmer --snapshot" in line)
    assert _kv_flag(glimmer_serve, "--decode-graph-buckets") == "on", glimmer_serve
    assert "CUTEAFD_EXL3_DECODE=int8" in glimmer_serve.replace("\\", ""), glimmer_serve

    # 4. Ling-3.3 FITQ 2.0: bucket-only family; launcher forwards --decode-graph-buckets on to plan
    #    when DECODE_GRAPHS=on (serve-ling33 has no switch and always records bucketed live-row graphs).
    ling_dir = tmp_path / "ling33"
    ling_dir.mkdir()
    ling_res = _ling33_launch(
        ling_dir,
        "RTX_GPUS=2\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nMLA_KV_CACHE=i8\n"
        "DECODE_GRAPHS=on\nDECODE_GRAPH_BUCKETS=on\n",
        extra_env={"STUB_PLAN_EXL3_DECODE": "int8|auto: int8, which this launch and its programs can run"},
    )
    assert ling_res.returncode == 0, ling_res.stderr
    ling_plans = _deployment_plans(ling_res)
    assert ling_plans and all(plan[plan.index("--decode-graph-buckets") + 1] == "on" for plan in ling_plans), ling_plans
    ling_serve = next(line for line in ling_res.stderr.splitlines() if "serve-ling33 --snapshot" in line)
    assert "--decode-graph-buckets" not in ling_serve
    assert "CUTEAFD_EXL3_DECODE=int8" in ling_serve.replace("\\", ""), ling_serve


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("value", ["int8", "core:int8", "rtx:int8,core:exact"])
def test_int8_decode_is_refused_where_no_checkpoint_has_it(tmp_path, value, restart):
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", EXL3_PREFILL_KEYS + f"EXL3_DECODE={value}\n",
                                   restart=restart)
    assert result.returncode != 0 and f"EXL3_DECODE={value} needs int8 decode programs" in result.stderr, result.stderr
    assert "rm -f" not in result.stderr and "cuteafd serve-glmf" not in result.stderr, result.stderr


@pytest.mark.parametrize("value", ["a8", "core:a8", "gpu:int8", "int8,"])
def test_malformed_exl3_decode_is_refused_before_launch(tmp_path, value):
    result = _family_launch_result(tmp_path, GLMF_FITQ_CONFIG, "test/glmf", EXL3_PREFILL_KEYS + f"EXL3_DECODE={value}\n")
    assert result.returncode != 0 and "EXL3_DECODE must be auto, int8 or exact, or part:mode items" in result.stderr, result.stderr


@pytest.mark.parametrize("value", ["core:int8;rtx:exact", "gpu:int8", "core:int8,"])
def test_malformed_exl3_prefill_parts_are_refused_before_launch(tmp_path, value):
    # The launcher checks the shape of part:mode items; the engine checks the rest.
    result = _family_launch_result(tmp_path, GLMF_FITQ_CONFIG, "test/glmf", EXL3_PREFILL_KEYS + f"EXL3_PREFILL={value}\n")
    assert result.returncode != 0 and "EXL3_PREFILL must be auto, int8 or exact, or part:mode items" in result.stderr, result.stderr
    assert "cuteafd serve-glmf" not in result.stderr and "expertd-native" not in result.stderr, result.stderr

def test_v41_mixed_exl3_decode_reaches_the_coordinator(tmp_path):
    config = {"model_type": "deepseek_v41", "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}}
    _snapshot(tmp_path / "hf", V41_ENGRAM[0], {"model_type": "deepseek_v41"}, V41_ENGRAM[1])
    result = _family_launch_result(tmp_path, config, "test/v41-exl3",
        "SPARK_COUNT=2\nVISION=off\nEXL3_DECODE=core:auto,rtx:int8\n", extra_args=("--wip", "v41-int8-test"),
        extra_env={"STUB_SERVED_MODEL_ID": "test/v41-exl3", "STUB_PLAN_EXL3_DECODE": "core:exact,rtx:int8|opt-in"})
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-native " in line)
    assert "CUTEAFD_EXL3_DECODE=core:exact,rtx:int8" in serve.replace("\\", ""), serve


@pytest.mark.parametrize("codebook,value", [("mul1", None), ("mul1", "auto"), ("mul1", "int8"), ("mul1", "exact"), (None, "int8")])
def test_v41_exl3_prefill_reaches_the_plan_and_the_coordinator(tmp_path, codebook, value):
    config = {"model_type": "deepseek_v41"}
    if codebook:
        config["quantization_config"] = {"quant_method": "exl3", "codebook": codebook}
    keys = "SPARK_COUNT=2\nVISION=off\n" + (f"EXL3_PREFILL={value}\n" if value else "")
    _snapshot(tmp_path / "hf", V41_ENGRAM[0], {"model_type": "deepseek_v41"}, V41_ENGRAM[1])
    result = _family_launch_result(tmp_path, config, "test/v41-exl3", keys, extra_args=("--wip", "v41-int8-test"),
                                   extra_env={"STUB_SERVED_MODEL_ID": "test/v41-exl3"})
    if not codebook:
        assert result.returncode != 0 and "EXL3_PREFILL=int8 needs int8 prefill programs" in result.stderr, result.stderr
        assert "serve-native " not in result.stderr, result.stderr
        return
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-native " in line)
    assert (f"--exl3-prefill {value}" in plan) == (value in ("int8", "exact")) == ("--exl3-prefill" in plan), plan
    assert f"CUTEAFD_EXL3_PREFILL={value or 'auto'}" in serve, serve


def test_v41_native_auto_keeps_dspark(tmp_path):
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v41"}, "deepseek-ai/DeepSeek-V4.1-Flash",
                                   "SPARK_COUNT=2\nVISION=off\nSPECULATOR=auto\n")
    assert result.returncode == 0, result.stderr
    plan, = _deployment_plans(result)
    assert plan[plan.index("--speculator") + 1] == "dspark" and "--drafter-snapshot" not in plan


V41_FITQ_CONFIG = {"model_type": "deepseek_v41", "quantization_config": {"quant_method": "fitq"}}
V41_DRAFTER = ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "8108c1f477ea07125394e8be834696f6f9b13cfe")
V41_DRAFTER_SHARDS = [f"model-000{shard}-of-00048.safetensors" for shard in (44, 45, 46)]


def _v41_drafter(tmp_path: Path, model: str = V41_DRAFTER[0], revision: str = V41_DRAFTER[1]) -> Path:
    """A snapshot with only the files of the dSpark drafter; its index names every shard of the checkpoint."""
    _snapshot(tmp_path / "hf", model, {"model_type": "deepseek_v41"}, revision)
    snapshot = tmp_path / "hf" / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / revision
    weight_map = {"layers.0.attn.wq_a.weight": "model-00001-of-00048.safetensors"}
    for stage, shard in enumerate(V41_DRAFTER_SHARDS):
        weight_map[f"mtp.{stage}.attn.wkv.weight"] = shard
        (snapshot / shard).write_bytes(b"")
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return snapshot


def test_v41_drafter_default_is_the_daemons() -> None:
    settings = (ROOT / "rust/crates/cuteafd-core/src/launch_settings.rs").read_text()
    drafter = (ROOT / "rust/crates/cuteafd-loader-placement/src/families/deepseek_v41/v41_catalog/drafter.rs").read_text()
    assert "pub const V41_FITQ_DSPARK: &str = V41_ENGRAM;" in settings
    assert "pub const V41_FITQ_DSPARK_REVISION: &str = V41_ENGRAM_REVISION;" in settings
    shell = subprocess.run(["bash", "-c", f"source {ROOT}/scripts/lib/release-common.sh; "
                            'printf "%s\\n" "$V41_FITQ_DSPARK_MODEL" "$V41_FITQ_DSPARK_MODEL_REVISION" "${V41_FITQ_DSPARK_SHARDS[@]}"'],
                           capture_output=True, text=True, check=True).stdout.split()
    assert shell == [*V41_DRAFTER, *V41_DRAFTER_SHARDS]
    assert re.findall(r'"(model-\d+-of-\d+\.safetensors)"', drafter.split("SHARDS", 1)[1].split("];", 1)[0]) == V41_DRAFTER_SHARDS


@pytest.mark.parametrize("keys, source", [
    ("", V41_DRAFTER),
    ("SPECULATOR=auto\n", V41_DRAFTER),
    ('SPECULATOR = "dspark"\n', V41_DRAFTER),
    (f"SPECULATOR_MODEL_ID={V41_DRAFTER[0]}\n", V41_DRAFTER),
    (f"SPECULATOR_MODEL_REVISION={'c' * 40}\n", (V41_DRAFTER[0], "c" * 40)),
    ("SPECULATOR_MODEL_ID=test/drafter\n", ("test/drafter", "d" * 40)),
])
@pytest.mark.parametrize("rtx", [1, 2])
def test_v41_fitq_drafts_from_one_source_for_plan_and_serve(tmp_path, keys, source, rtx):
    drafter = _v41_drafter(tmp_path, *source)
    result = _family_launch_result(tmp_path, V41_FITQ_CONFIG, "test/v41-fitq", f"RTX_GPUS={rtx}\nSPARK_COUNT=2\nVISION=off\n{keys}",
                                   tuple(range(rtx)), restart=True, extra_env={"STUB_SERVED_MODEL_ID": "test/v41-fitq"})
    assert result.returncode == 0, result.stderr
    plan, = _deployment_plans(result)
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-native " in line))
    assert plan[plan.index("--speculator") + 1] == "dspark" and "--dspark" in serve
    assert ("--tp2-dspark-experts" in serve) == (rtx == 2)
    assert {command[command.index("--drafter-snapshot") + 1] for command in (plan, serve)} == {str(drafter.resolve())}
    assert f"dSpark drafter: {source[0]}@{source[1]}" in result.stdout


V41_DRAFTER_FILES = (f"hf download {V41_DRAFTER[0]} config.json model.safetensors.index.json {' '.join(V41_DRAFTER_SHARDS)} "
                     f"--revision {V41_DRAFTER[1]}")


@pytest.mark.parametrize("config, keys, broken, error", [
    (V41_FITQ_CONFIG, "", None, f"comes from {V41_DRAFTER[0]}@{V41_DRAFTER[1]}, which is missing"),
    (V41_FITQ_CONFIG, "", V41_DRAFTER_SHARDS[1], f"lacks {V41_DRAFTER_SHARDS[1]}"),
    (V41_FITQ_CONFIG, "", "config.json", "lacks config.json"),
    (V41_FITQ_CONFIG, "", "model.safetensors.index.json", "lacks model.safetensors.index.json"),
    (V41_FITQ_CONFIG, "", "a stage", "inventory count mismatch"),
    (V41_FITQ_CONFIG, "", "the geometry", "pairing mismatch: hidden_size"),
    (V41_FITQ_CONFIG, "SPECULATOR_MODEL_ID=../drafter\n", None, "SPECULATOR_MODEL_ID must be a Hugging Face repo id"),
    (V41_FITQ_CONFIG, "SPECULATOR_MODEL_REVISION=main\n", None, "SPECULATOR_MODEL_REVISION must be 40..64 lowercase hex"),
    ({"model_type": "deepseek_v41"}, "SPECULATOR_MODEL_ID=test/drafter\n", None, "drafts with its own dSpark; unset SPECULATOR_MODEL_ID"),
    *[(config, f"SPECULATOR=off\n{key}\n", None, "does not draft with SPECULATOR=off; unset SPECULATOR_MODEL_ID")
      for config in (V41_FITQ_CONFIG, {"model_type": "deepseek_v41"})
      for key in ("SPECULATOR_MODEL_ID=test/drafter", f"SPECULATOR_MODEL_REVISION={'a' * 40}")],
])
def test_v41_refuses_an_unusable_drafter_before_a_restart_stops_anything(tmp_path, config, keys, broken, error):
    drafter = _v41_drafter(tmp_path) if broken else None
    if broken == "a stage":
        index = drafter / "model.safetensors.index.json"
        weights = json.loads(index.read_text())["weight_map"]
        index.write_text(json.dumps({"weight_map": {name: shard for name, shard in weights.items() if not name.startswith("mtp.2.")}}))
    elif broken == "the geometry":
        (drafter / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "hidden_size": 4096}))
    elif broken:
        (drafter / broken).unlink()
    result = _family_launch_result(tmp_path, config, "test/v41-fitq", f"SPARK_COUNT=2\nVISION=off\n{keys}",
                                   restart=True, extra_env={"STUB_SERVED_MODEL_ID": "test/v41-fitq"})
    assert result.returncode != 0 and error in result.stderr, result.stderr
    if broken:
        assert "refused by the plan above; nothing was stopped" in result.stderr, result.stderr
    elif config is V41_FITQ_CONFIG and not keys:
        assert f"nest hf download {V41_DRAFTER[0]} --revision {V41_DRAFTER[1]}" in result.stderr, result.stderr
        assert V41_DRAFTER_FILES in result.stderr and "SPECULATOR=off" in result.stderr, result.stderr
    assert not _deployment_plans(result)
    _nothing_stopped(result)


@pytest.mark.parametrize("fitq,rtx,rows", [(True, 1, 128), (True, 2, 65), (False, 1, 128)])
def test_v41_target_only_refuses_excess_decode_rows_before_teardown(tmp_path, fitq, rtx, rows):
    config = {"model_type": "deepseek_v41"}
    if fitq:
        config["quantization_config"] = {"quant_method": "fitq"}
    keys = f"RTX_GPUS={rtx}\nSPARK_COUNT=2\nVISION=off\nDECODE_ROWS={rows}\nSPECULATOR=off\n"
    result = _family_launch_result(tmp_path, config, "test/v41", keys, tuple(range(rtx)), restart=True)
    assert result.returncode != 0 and "Lower DECODE_ROWS to 64" in result.stderr, result.stderr
    assert not _deployment_plans(result)
    assert "bash -s -- h0 cuteafd-spark-expert-h0-" not in result.stderr


@pytest.mark.parametrize("fitq,rtx", [(True, 1), (False, 2)])
def test_v41_zero_layers_guard_only_applies_to_fitq_tp2(tmp_path, fitq, rtx):
    config = {"model_type": "deepseek_v41"}
    if fitq:
        config["quantization_config"] = {"quant_method": "fitq"}
        _v41_drafter(tmp_path)
    keys = f"RTX_GPUS={rtx}\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=2\nVISION=off\nDECODE_ROWS=64\n"
    result = _family_launch_result(tmp_path, config, "test/v41", keys, tuple(range(rtx)),
                                   extra_env={"STUB_SERVED_MODEL_ID": "test/v41"})
    assert _deployment_plans(result), result.stderr


@pytest.mark.parametrize("lanes,dry_run", [(1, True), (2, False)])
def test_v41_explicit_heads_reaches_plan_and_serve(tmp_path, lanes, dry_run):
    config = {"model_type": "deepseek_v41", "quantization_config": {"quant_method": "fitq"}}
    keys = f"RTX_GPUS=2\nDECODE_LANES={lanes}\nATTENTION_PLACEMENT=heads\nSPARK_COUNT=2\nVISION=off\n"
    _v41_drafter(tmp_path)
    result = _family_launch_result(tmp_path, config, "test/v41-fitq", keys, (0, 1),
        encoder_plan={"attention_placement": "heads"}, extra_args=("--dry-run",) if dry_run else (),
        extra_env={"STUB_SERVED_MODEL_ID": "test/v41-fitq"})
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all(plan[plan.index("--attention-placement") + 1] == "heads" for plan in plans)
    if dry_run:
        assert "TP2 attention/query/output/draft experts: on/off/off/" in result.stdout
    else:
        serve = next(line for line in result.stderr.splitlines() if "serve-native " in line)
        assert "--tp2-attention" in shlex.split(serve)
        assert "--tp2-query-projection" not in serve and "--tp2-output-projection" not in serve


@pytest.mark.parametrize("rtx,request_key,dual", [
    (1, "ATTENTION_PLACEMENT=heads", False),
    (2, "ATTENTION_PLACEMENT=auto", False),
    (2, "TP2_ATTENTION=on", True),
])
def test_v41_heads_respects_rank_count_and_explicit_tp2(tmp_path, rtx, request_key, dual):
    keys = f"RTX_GPUS={rtx}\n{request_key}\nSPARK_COUNT=2\nVISION=off\n"
    mode = "heads" if rtx == 1 or dual else "layers"
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v41"}, "test/v41", keys,
        tuple(range(rtx)), encoder_plan={"attention_placement": mode}, restart=dual,
        extra_env={"STUB_SERVED_MODEL_ID": "test/v41"})
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all(plan[plan.index("--attention-placement") + 1] == ("heads" if mode == "heads" else "auto")
                         for plan in plans)
    serve = next(line for line in result.stderr.splitlines() if "serve-native " in line)
    assert ("--tp2-attention" in shlex.split(serve)) == dual


@pytest.mark.parametrize("cold", [
    {"error": "planner exited early"},
    {"fits": False, "attention_placement": "heads", "hints": ["no room for graph reserve"]},
])
def test_v41_explicit_heads_preflight_fails_before_restart(tmp_path, cold):
    keys = "RTX_GPUS=2\nATTENTION_PLACEMENT=heads\nSPARK_COUNT=2\nVISION=off\n"
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v41"}, "test/v41", keys, (0, 1),
        restart=True, extra_env={"STUB_COLD_PLAN": json.dumps(cold)})
    assert result.returncode == 2 and "heads preflight failed; nothing was stopped" in result.stderr, result.stderr
    assert ("planner exited early" if "error" in cold else "invalid deployment specification") in result.stderr
    assert "serve-native " not in result.stderr
    assert "bash -s -- h0 cuteafd-spark-expert-h0-" not in result.stderr


def test_v41_explicit_heads_never_falls_back_to_layers(tmp_path):
    config = {"model_type": "deepseek_v41"}
    keys = "RTX_GPUS=2\nATTENTION_PLACEMENT=heads\nSPARK_COUNT=2\nVISION=off\n"
    result = _family_launch_result(tmp_path, config, "test/v41", keys, (0, 1), restart=True,
        encoder_plan={"attention_placement": "layers"})
    assert result.returncode == 2 and "did not admit ATTENTION_PLACEMENT=heads" in result.stderr, result.stderr
    assert "serve-native " not in result.stderr
    assert "bash -s -- h0 cuteafd-spark-expert-h0-" not in result.stderr


def test_v41_fitq_tp2_zero_refused_before_teardown(tmp_path):
    config = {"model_type": "deepseek_v41", "quantization_config": {"quant_method": "fitq"}}
    keys = "RTX_GPUS=2\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=2\nVISION=off\n"
    _v41_drafter(tmp_path)
    result = _family_launch_result(tmp_path, config, "test/v41-fitq", keys, (0, 1), restart=True)
    assert result.returncode != 0 and "RTX_EXPERT_LAYERS=auto or 1, or use RTX_GPUS=1" in result.stderr, result.stderr
    assert not _deployment_plans(result)
    assert "bash -s -- h0 cuteafd-spark-expert-h0-" not in result.stderr


def test_v41_fitq_tp2_zero_accepted_with_expert_swap_boundary_static_and_auto_single_lane(tmp_path):
    """#1750 / Review #6165: 2x RTX V4.1 FITQ 2.0 + EXPERT_SWAP_BOUNDARY=static accepts
    RTX_EXPERT_LAYERS=0 cleanly and auto-resolves DECODE_LANES=1 when unset; explicit
    DECODE_LANES=2 fails closed before teardown with an actionable message."""
    config = {"model_type": "deepseek_v41", "quantization_config": {"quant_method": "fitq"}}
    _v41_drafter(tmp_path)
    keys = (
        "RTX_GPUS=2\nRTX_EXPERT_LAYERS=0\nEXPERT_SWAP_BOUNDARY=static\n"
        "SPARK_COUNT=2\nSPECULATOR=off\nVISION=off\n"
    )
    ok = _family_launch_result(
        tmp_path / "ok",
        config,
        "test/v41-fitq",
        keys,
        (0, 1),
        extra_env={"STUB_SERVED_MODEL_ID": "test/v41-fitq"},
    )
    assert ok.returncode == 0, ok.stderr
    plans = _deployment_plans(ok)
    assert plans and all(
        "--expert-swap-boundary" in plan
        and plan[plan.index("--expert-swap-boundary") + 1] == "static"
        and "--decode-lanes" not in plan
        for plan in plans
    ), plans
    serve = next(line for line in ok.stderr.splitlines() if "serve-native " in line)
    assert _kv_flag(serve, "--expert-swap-boundary") == "static", serve
    assert _kv_flag(serve, "--rtx-expert-layers") == "0", serve
    assert _kv_flag(serve, "--decode-lanes") == "1", serve
    workers = [l for l in ok.stderr.splitlines() if "bash -s --" in l and "cuteafd-spark-expert-" in l]
    assert len(workers) == 2 and all("--expert-swap-boundary" not in w for w in workers), workers

    refused = _family_launch_result(
        tmp_path / "refused-2lanes",
        config,
        "test/v41-fitq",
        keys + "DECODE_LANES=2\n",
        (0, 1),
        restart=True,
    )
    assert refused.returncode == 2, (refused.returncode, refused.stderr)
    assert "requires 1 decode lane" in refused.stderr and "DECODE_LANES=1" in refused.stderr, refused.stderr
    assert not _deployment_plans(refused)
    assert "bash -s -- h0 cuteafd-spark-expert-h0-" not in refused.stderr


@pytest.mark.parametrize("mode,spec", [("auto", ""), ("auto", "SPECULATOR=auto\n"),
                                        ("int8", "SPECULATOR=off\n"), ("exact", "SPECULATOR=off\n")])
def test_v41_fitq_target_restart(tmp_path, mode, spec):
    config = {"model_type": "deepseek_v41", "quantization_config": {"quant_method": "fitq"}}
    keys = spec + f"SPARK_COUNT=2\nVISION=off\nEXL3_PREFILL={mode}\nEXL3_DECODE={mode}\n"
    drafts = "off" not in spec
    if drafts:
        _v41_drafter(tmp_path)
    result = _family_launch_result(tmp_path, config, "test/v41-fitq", keys, restart=True,
                                   extra_env={"STUB_SERVED_MODEL_ID": "test/v41-fitq"})
    assert result.returncode == 0, result.stderr
    assert "--resolve-settings-only" in result.stderr
    plan, = _deployment_plans(result)
    assert plan[plan.index("--speculator") + 1] == ("dspark" if drafts else "off")
    serve = next(line for line in result.stderr.splitlines() if "serve-native " in line)
    assert ("--dspark" in serve) == ("--drafter-snapshot" in serve) == ("--drafter-snapshot" in plan) == drafts
    assert f"CUTEAFD_EXL3_PREFILL={mode}" in serve
    if mode != "auto":
        for part in ("prefill", "decode"):
            assert plan[plan.index(f"--exl3-{part}") + 1] == mode
        assert f"CUTEAFD_EXL3_DECODE={mode}" in serve


@pytest.mark.parametrize("exl3", [False, True])
def test_v41_int8_prefill_is_refused_before_a_restart_stops_anything(tmp_path, exl3):
    _snapshot(tmp_path / "hf", V41_ENGRAM[0], {"model_type": "deepseek_v41"}, V41_ENGRAM[1])
    config = {"model_type": "deepseek_v41"}
    if exl3:
        config["quantization_config"] = {"quant_method": "exl3", "codebook": "mul1"}
    result = _family_launch_result(tmp_path, config, "test/v41-exl3", "SPARK_COUNT=2\nVISION=off\nEXL3_PREFILL=int8\n",
                                   restart=True, extra_env={"STUB_SERVED_MODEL_ID": "test/v41-exl3"})
    stopped = "bash -s -- h0 cuteafd-spark-expert-h0-" in result.stderr  # release_stop_remote_containers
    assert stopped == exl3 and bool(_deployment_plans(result)) == exl3, result.stderr
    if exl3:
        assert result.returncode == 0, result.stderr
        return
    assert result.returncode != 0 and "EXL3_PREFILL=int8: refused by the plan above; nothing was stopped" in result.stderr, result.stderr


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("value", ["auto", "int8", "exact"])
def test_int8_prefill_is_refused_before_anything_starts(tmp_path, value, dry_run):
    # MCG experts have no int8 prefill programs.
    config = {**GLMF_CONFIG, "quantization_config": {"quant_method": "exl3", "bits": 4}}
    result = _family_launch_result(tmp_path, config, "test/glmf", EXL3_PREFILL_KEYS + f"EXL3_PREFILL={value}\n",
                                   extra_args=("--dry-run",) if dry_run else ())
    if value != "int8":
        assert result.returncode == 0, result.stderr
        return
    assert result.returncode != 0 and "EXL3_PREFILL=int8 needs int8 prefill programs" in result.stderr, result.stderr
    assert "cuteafd serve-glmf" not in result.stderr and "expertd-native" not in result.stderr, result.stderr


@pytest.mark.parametrize("value,why", [("core:exact,core:auto", "core given twice"),
                                       ("rtx:exact,sparks:auto", "rtx:exact and sparks:auto differ")])
def test_parts_the_plan_refuses_are_refused_before_a_restart_stops_anything(tmp_path, value, why):
    # The launcher checks only the shape of part:mode items; the plan's refusal must come before --restart stops a
    # healthy deployment, also when no part asks for int8.
    result = _family_launch_result(tmp_path, GLMF_FITQ_CONFIG, "test/glmf", EXL3_PREFILL_KEYS + f"EXL3_PREFILL={value}\n",
                                   restart=True)
    assert result.returncode != 0 and f"EXL3_PREFILL={value}: refused by the plan above; nothing was stopped" in result.stderr, result.stderr
    assert why in result.stderr, result.stderr
    assert "rm -f" not in result.stderr and not _deployment_plans(result), result.stderr


def test_restart_preserves_workers_when_checkpoint_lacks_int8_dense_core(tmp_path):
    config = {**GLMF_CONFIG, "quantization_config": {"quant_method": "exl3", "bits": 4}}
    refusal = "test/glmf: EXL3_PREFILL=core:int8 needs an int8 dense core"
    result = _family_launch_result(tmp_path, config, "test/glmf", EXL3_PREFILL_KEYS + "EXL3_PREFILL=core:int8\n",
                                   restart=True, extra_env={"STUB_COLD_PLAN": json.dumps({"error": refusal})})
    assert result.returncode != 0 and refusal in result.stderr, result.stderr
    _nothing_stopped(result)
    assert len(_deployment_plans(result)) == 1


@pytest.mark.parametrize("value,view,why", [
    ("int8", "original", "EXL3_PREFILL=int8 needs int8 prefill programs, and the MUL1 expert package this layout runs has none"),
    ("rtx:int8", "original", "EXL3_PREFILL=int8 needs int8 prefill programs, and the MUL1 expert package this layout runs has none"),
    ("core:int8", "original", "MUL1 dense INT8 prefill requires CORE_VIEW=k6-compact or k8-compact"),
    ("core:int8,rtx:exact", "k6-compact", "int8 prefill: the dense trellis package has no MUL1 A8 prefill programs"),
])
def test_int8_prefill_is_refused_before_a_restart_stops_anything(tmp_path, value, view, why):
    config = {**GLMF_CONFIG, "quantization_config": {"quant_method": "exl3", "bits": 4, "codebook": "mul1"}}
    keys = EXL3_PREFILL_KEYS + f"RTX_EXPERT_LAYERS=0\nEXL3_PREFILL={value}\nCORE_VIEW={view}\n"
    refusal = f"test/glmf: {why}"
    cold = {"error": refusal} if value in ("int8", "core:int8") else {"fits": False, "hints": [{"what": refusal}]}
    result = _family_launch_result(tmp_path, config, "test/glmf", keys, restart=True,
        extra_env={"STUB_COLD_PLAN": json.dumps(cold)})
    assert result.returncode != 0 and refusal in result.stderr, result.stderr
    _nothing_stopped(result)
    assert "cuteafd-phase0-tcp-expertd-h0" not in result.stderr
    plan, = _deployment_plans(result)
    assert plan[plan.index("--spark-ranks") + 1] == "2" and plan[plan.index("--exl3-prefill") + 1] == value
    assert plan[plan.index("--core-view") + 1] == view
    probe = next(line for line in result.stderr.splitlines() if "--resolve-settings-only" in line)
    assert _kv_flag(probe, "--speculator") == "off"
    assert _kv_flag(probe, "--config") == "/run/cuteafd-kv-check.config"
    mount = next(arg for arg in shlex.split(probe) if arg.endswith(":/run/cuteafd-kv-check.config:ro"))
    assert not Path(mount.split(":")[0]).exists()


@pytest.mark.parametrize("fits", [True, False])
def test_int8_restart_admits_memory_only_after_stopping_old_workers(tmp_path, fits):
    keys = EXL3_PREFILL_KEYS + "EXL3_PREFILL=rtx:int8\n"
    cold = {"fits": False, "hints": [{"what": "glm5_flash coordinator host memory shortfall 1024 bytes"}]}
    final = {"fits": fits, "hints": [] if fits else [{"what": "post-stop host memory shortfall"}]}
    result = _family_launch_result(tmp_path, GLMF_FITQ_CONFIG, "test/glmf", keys, restart=True,
        encoder_plan=final, extra_env={"STUB_COLD_PLAN": json.dumps(cold)})
    assert (result.returncode == 0) == fits, result.stderr
    before, after = _deployment_plans(result)
    assert "--spark-memory-samples" not in before and after.count("--spark-memory-samples") == 1
    assert result.stderr.index("--deployment ") < result.stderr.index("cuteafd-phase0-tcp-expertd-h0") < result.stderr.index("--spark-memory-samples")
    assert ("post-stop host memory shortfall" in result.stderr) == (not fits), result.stderr


ML4_CONFIG = {"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4",
              "text_config": {"model_type": "mistral_large4_text", "num_hidden_layers": 4, "first_k_dense_replace": 1}}
ML4_KEYS = "SPECULATOR=dspark\nAUDIO=off\nVISION=off\n"


def _nothing_stopped(result):
    for line in result.stderr.splitlines():
        assert not line.startswith(("docker rm", "docker stop", "docker run -d")), line
        assert not (line.startswith("ssh ") and ("docker rm" in line or "docker stop" in line)), line


_KV_SPARKS = "".join(f"SPARK_{i}_HOST=h{i}\nSPARK_{i}_LANE_A=10.0.0.{i + 1}\n" for i in range(6))
_KV_LANES = {
    "kimi_k3": ({"model_type": "kimi_k3", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
                 "first_k_dense_replace": 1, "moe_layer_freq": 1}}, "wrldsuksgo2mars/Kimi-K3-EXL3-K2",
                "SPARK_COUNT=6\nRTX_GPUS=2\nSPECULATOR=off\n" + _KV_SPARKS),
    "hy4": ({"model_type": "hy_v4_vl", "text_config": {"model_type": "hy_v4_vl_text", "num_hidden_layers": 78,
             "mlp_layer_types": ["dense"] + ["sparse"] * 77}}, "wrldsuksgo2mars/Hy4-EXL3-K4-MC",
            "SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCORE_VIEW=original\n"),
    "hy4_flash": ({"model_type": "hy_v4_flash", "num_hidden_layers": 42, "mlp_layer_types": ["dense"] + ["sparse"] * 41},
                  "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC",
                  "SPARK_COUNT=0\nRTX_GPUS=2\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\nCORE_VIEW=original\n"),
}


def _kv_lane_launch(tmp_path, family, keys, **kwargs):
    config, model, base = _KV_LANES[family]
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, **({"spark_ranks": 0} if family != "kimi_k3" else {})}
    overrides = {"prefill_unit_rows": 2048, "prefill_waves": 1, **(kwargs.pop("deployment_overrides", None) or {})}
    return _family_launch_result(tmp_path, config, model, base + keys, physical_gpus=(0, 1),
                                 extra_args=("--wip", "kv"), encoder_plan=planned,
                                 deployment_overrides=overrides, **kwargs)


@pytest.mark.parametrize("record", ["i8", "i8:i8", "i4", "i4:i8"])
def test_hy4_flash_two_gpu_heads_forwards_integer_records(tmp_path, record):
    result = _kv_lane_launch(tmp_path, "hy4_flash", f"ATTENTION_PLACEMENT=heads\nMLA_KV_CACHE={record}\nSWA_KV_CACHE=i8\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-hy4f --snapshot" in line)
    assert "CUTEAFD_ATTENTION_PLACEMENT=heads" in launch and "--split-device 1" in launch, launch
    assert f"--mla-kv-cache {record}" in launch and "--swa-kv-cache i8" in launch, launch


@pytest.mark.parametrize("record", ["i8", "i8:i8", "i4", "i4:i8"])
def test_hy4_two_gpu_heads_forwards_integer_records(tmp_path, record):
    result = _kv_lane_launch(tmp_path, "hy4", f"ATTENTION_PLACEMENT=heads\nMLA_KV_CACHE={record}\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "serve-hy4 --snapshot" in line)
    assert "CUTEAFD_ATTENTION_PLACEMENT=heads" in launch and "--split-device 1" in launch, launch
    assert f"--mla-kv-cache {record}" in launch, launch


def test_hy4_two_gpu_heads_rejects_bms(tmp_path):
    result = _kv_lane_launch(tmp_path, "hy4", "ATTENTION_PLACEMENT=heads\nMLA_KV_CACHE=i4m:i8\n")
    assert result.returncode == 2 and "ATTENTION_PLACEMENT=heads" in result.stderr, result.stderr


@pytest.mark.parametrize("record", ["i8", "fp8"])
def test_hy4_layers_requires_an_executor_regardless_of_kv_format(tmp_path, record):
    result = _kv_lane_launch(tmp_path, "hy4", f"ATTENTION_PLACEMENT=layers\nMLA_KV_CACHE={record}\n")
    assert result.returncode == 2, result.stderr
    assert "ATTENTION_PLACEMENT=layers" in result.stderr and "ATTENTION_PLACEMENT=auto" in result.stderr
    assert "or MLA_KV_CACHE=fp8" not in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


_KIMI_CARDS = {
    "kimi-k31-mc-min": (
        {"model_type": "kimi_k31", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
         "first_k_dense_replace": 1, "moe_layer_freq": 1}},
        "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC",
        "SPARK_COUNT=6\nRTX_GPUS=1\nCORE_VIEW=k6-compact\nVISION=off\nAUDIO=off\n" + _KV_SPARKS,
    ),
    "kimi-k31-mc-max": (
        {"model_type": "kimi_k31", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
         "first_k_dense_replace": 1, "moe_layer_freq": 1}},
        "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC",
        "SPARK_COUNT=6\nRTX_GPUS=2\nCORE_VIEW=original\nVISION=off\nAUDIO=off\n" + _KV_SPARKS,
    ),
    "kimi-k3-max": (
        {"model_type": "kimi_k3", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
         "first_k_dense_replace": 1, "moe_layer_freq": 1}},
        "wrldsuksgo2mars/Kimi-K3-EXL3-K2-Core-K6",
        "SPARK_COUNT=6\nRTX_GPUS=2\nSPECULATOR=dflash2\nSPECULATOR_MODEL_ID=test/kimi-dflash2\nVISION=off\nAUDIO=off\n" + _KV_SPARKS,
    ),
    "kimi-k3-bf16-max": (
        {"model_type": "kimi_k3", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
         "first_k_dense_replace": 1, "moe_layer_freq": 1}},
        "wrldsuksgo2mars/Kimi-K3-EXL3-K2",
        "SPARK_COUNT=6\nRTX_GPUS=2\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + _KV_SPARKS,
    ),
}


def _kimi_card_launch(tmp_path, card, extra, **kwargs):
    config, model, base = _KIMI_CARDS[card]
    keys = base + extra
    if "SPECULATOR_MODEL_ID=test/kimi-dflash2" in keys:
        _snapshot(tmp_path / "hf", "test/kimi-dflash2",
                  {"architectures": ["DFlash2DraftModel"], "dflash_config": {"attention_mode": "mla"}})
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30,
               "encoder": None, "encoder_plan_hash": "ab" * 32}
    overrides = {"prefill_unit_rows": 2048, "prefill_waves": 1}
    if "deployment_overrides" in kwargs:
        overrides.update(kwargs.pop("deployment_overrides"))
    return _family_launch_result(tmp_path, config, model, keys, physical_gpus=(0, 1),
                                 extra_args=("--wip", "kv"), encoder_plan=planned,
                                 deployment_overrides=overrides, **kwargs)


@pytest.mark.parametrize("family, rtx, keys, expected_flag", [
    ("hy4_flash", 1, "", None),
    ("hy4_flash", 1, "DECODE_ROWS=auto\n", None),
    ("hy4_flash", 2, "DECODE_ROWS=128\n", "--decode-rows 128"),
    ("hy4", 1, "DECODE_ROWS=64\n", "--decode-rows 64"),
    ("hy4", 2, "DECODE_ROWS=128\n", "--decode-rows 128"),
])
def test_track_b_hy4_decode_rows_are_forwarded_from_global_key(tmp_path, family, rtx, keys, expected_flag):
    """Track B Hy4/Hy4-flash forward explicit DECODE_ROWS up to 128 on 1 or 2 RTX; auto omits it."""
    config, model, _ = _KV_LANES[family]
    subcmd = "serve-hy4f" if family == "hy4_flash" else "serve-hy4"
    full = (f"SPARK_COUNT=0\nRTX_GPUS={rtx}\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
            f"CORE_VIEW=original\nCONCURRENCY=16\n{keys}")
    planned = {"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30, "encoder": None,
               "encoder_plan_hash": "ab" * 32, "spark_ranks": 0}
    result = _family_launch_result(
        tmp_path, config, model, full, physical_gpus=(0,) if rtx == 1 else (0, 1),
        extra_args=("--wip", "kv"), encoder_plan=planned,
        deployment_overrides={"prefill_unit_rows": 2048, "prefill_waves": 1},
    )
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    launch = next(line for line in lines if f"{subcmd} --snapshot" in line)
    if expected_flag is None:
        assert "--decode-rows" not in launch, launch
    else:
        assert expected_flag in launch and launch.count("--decode-rows") == 1, launch
    assert not any("--decode-rows" in line for line in lines if "cuteafd expertd-native" in line)


@pytest.mark.parametrize("topology,keys,expected_flag", [
    ("min", "", None),
    ("min", "DECODE_ROWS=64\n", "--decode-rows 64"),
    ("max", "DECODE_ROWS=auto\n", None),
    ("max", "DECODE_ROWS=128\n", "--decode-rows 128"),
])
def test_track_b_ernie_decode_rows_are_forwarded_from_global_key(tmp_path, topology, keys, expected_flag):
    """Track B ERNIE 5.5 Flash forwards explicit DECODE_ROWS up to 128 on 1 or 2 RTX."""
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    example = ROOT / f"examples/configs/ernie55-flash-exl3-k4-mc-{topology}.config"
    full = _real_planner_keys(example.read_text(), drop=("DECODE_ROWS",)) + keys + "ADDR=127.0.0.1:8000\n"
    result = _family_launch_result(tmp_path, config, "test/ernie", full, root_launcher=True)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(line for line in lines if "serve-ernie55f --snapshot" in line)
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    if expected_flag is None:
        assert "--decode-rows" not in serve, serve
        if "DECODE_ROWS=auto" in keys:
            assert "--decode-rows auto" in plan, plan
        else:
            assert "--decode-rows" not in plan, plan
    else:
        assert expected_flag in serve and expected_flag in plan, (serve, plan)
    assert not any("--decode-rows" in line for line in lines if "cuteafd expertd-native" in line)


SPLIT_CONFIGS = {
    "qwen4": {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
               "mtp_num_hidden_layers": 1, "layer_types": ["linear_attention", "full_attention"]}},
    "glm5_flash": {"model_type": "glm5_next", "num_hidden_layers": 2,
                   "mlp_layer_types": ["sparse"] * 2,
                   "layer_types": ["linear_attention", "deepseek_sparse_attention"]},
    "mimo_flash": {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
    "mimo_pro": {"model_type": "mimo_v2", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
}


def test_memory_keys_are_accepted_for_cleanup_and_native_launchers(tmp_path):
    config = tmp_path / "budget.config"
    config.write_text("GPU_MEMORY_CAP=32GiB\nSPARK_RESERVE=3GiB\nKV_MAX_TOKENS=4194304\n")
    result = subprocess.run(["bash", "-c", 'source "$1"; release_load_config "$2" stop; '
        'release_memory_args out release_memory_variable; printf "%s " "${out[@]}"',
        "bash", str(ROOT / "scripts/lib/release-common.sh"), str(config)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["--gpu-memory-cap", "32GiB", "--spark-reserve", "3GiB",
                                     "--kv-max-tokens", "4194304"]
    assert "release_memory_args" in (ROOT / "scripts/launch/run-family.sh").read_text()


def test_family_config_reads_share_the_stop_key_grammar() -> None:
    import re

    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    # Include old spellings read by key(), plus the two generated projection loops.
    keys = set(re.findall(r'\bget ([A-Z][A-Z_0-9]+)', launcher))
    for new, old in re.findall(r'\bkey ([A-Z][A-Z_0-9]+) ([A-Z][A-Z_0-9]+)', launcher):
        if new != "NEW":
            keys.update((new, old))
    keys.update(("MIMO_FP8_HEAD", "MIMO_FP8_O_PROJ", "QWEN_FP8_DECODE", "QWEN_FP8_HEAD"))
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; shift; for key; do release_known_key "$key" || exit 1; done',
         "bash", str(ROOT / "scripts/lib/release-common.sh"), *sorted(keys)],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert 'release_known_key "$key"' in launcher


def test_family_launcher_rejects_unknown_keys_before_launching(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
                                            "moe_layer_freq": [0, 1]}, "test/mimo", "SPECULATOR_TYPO=off\n")
    assert result.returncode != 0
    assert "unknown configuration key: SPECULATOR_TYPO" in result.stderr
    assert "docker " not in result.stderr


def test_qwen_preferred_local_allows_native_mtp(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {**SPLIT_CONFIGS["qwen4"], "quantization_config": {"quant_method": "exl3"}}, "test/model",
                                  "SPARK_COUNT=0\nSPECULATOR=mtp\nSPECULATOR_DEPTH=3\n", preferred_ranks=0)
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "cuteafd serve-qwen4" in line)
    assert "--mtp 3" in launch and "--local-experts" in launch


GLMF_VISION = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
               "layer_types": ["linear_attention", "deepseek_sparse_attention"], "vision_config": {"depth": 24}}
GLMF_RTX_ENCODER_PLAN = {"placement_supported": True, "fits": True, "spark_ranks": 1, "encoder_plan_hash": "ab" * 32,
                         "encoder": {"kind": {"kind": "rtx", "gpu": 0}, "replicas": []}}


@pytest.mark.parametrize("family_config,serve", [
    ({"model_type": "deepseek_v4"}, "serve-dsv4"),
    ({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, "serve-glm"),
])
def test_towerless_families_default_to_auto_and_start_no_tower(tmp_path, family_config, serve):
    # VISION defaults to auto for every family, as the release configs set it. DeepSeek V4
    # and GLM 5.3 have no tower: no encoder plan runs and nothing is placed.
    result = _family_launch_result(tmp_path, family_config, "test/model", "SPECULATOR=off\n")
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if f"cuteafd {serve}" in line)
    assert "--vision auto" in launch
    assert "cuteafd plan" in result.stderr
    assert "--encoder-listen" not in result.stderr and "--vision-peers" not in launch


_GLMF = {"model_type": "glm5_next", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2,
         "layer_types": ["linear_attention", "deepseek_sparse_attention"]}


@pytest.mark.parametrize("slot", ["../x", "-s", "a b", ""])
def test_invalid_wip_slot_fails_before_any_container(tmp_path, slot):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf", "",
                                   extra_args=("--wip", slot))
    assert result.returncode != 0
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


def test_restart_removes_only_own_worker_port(tmp_path):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf",
                                   "EXPERT_PORT=19555\nINSTANCE=own\n", restart=True)
    assert result.returncode == 0, result.stderr
    assert "docker rm -f cuteafd-spark-expert-h0-19555" in result.stderr
    assert "docker ps -aq --filter" not in result.stderr
    assert "docker rm -f cuteafd-spark-expert-h0-19441" not in result.stderr
    assert "docker rm -f cuteafd-spark-expert-wip" not in result.stderr


def test_invalid_rdma_device_map_fails_before_workers_launch(tmp_path):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf", "",
                                   extra_env={"CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP": "10.0.0.1=dev x"})
    assert result.returncode == 2
    assert "local-ip=device" in result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


def test_serving_source_has_no_page_cache_drop():
    source = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert "drop-caches" not in source
    assert "drop_caches" not in source


def test_rdma_bond_balance_rejects_unknown_modes_before_launch(tmp_path):
    result = _family_launch_result(tmp_path, _GLMF, "test/glmf",
                                   "RDMA_BOND_BALANCE=yes\n")
    assert result.returncode == 2 and "RDMA_BOND_BALANCE must be off, labels or probe" in result.stderr, result.stderr
    assert not any(line.startswith(("docker ", "ssh ", "nest ")) and "--resolve-settings-only" not in line
                   for line in result.stderr.splitlines())


@pytest.mark.parametrize("placement,served", [("auto", "layers"), ("heads", "heads")])
def test_flash_next_pair_serves_whole_layers_unless_heads_is_asked_for(tmp_path, placement, served):
    result = _family_launch_result(tmp_path, SPLIT_CONFIGS["qwen4"], "test/qwen",
                                   f"RTX_GPUS=2\nSPECULATOR=off\nVISION=off\nATTENTION_PLACEMENT={placement}\n", physical_gpus=(0, 1))
    assert result.returncode == 0, result.stderr
    launch = next(line for line in result.stderr.splitlines() if "docker run -d" in line and " serve-qwen4 " in line)
    assert f"CUTEAFD_ATTENTION_PLACEMENT={served}" in launch and "--split-device 1" in launch
    assert ("splits every layer across both GPUs" in result.stderr) == (served == "heads")
    assert "not yet measured" not in result.stderr


@pytest.mark.parametrize("wip", [False, True])
def test_deepseek_v4_layers_is_unsupported_in_release_and_wip(tmp_path, wip):
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v4"}, "test/dsv4",
                                  "ATTENTION_PLACEMENT=layers\n",
                                  extra_args=("--wip", "slot-test") if wip else ())
    assert result.returncode != 0
    assert "deepseek_v4 cannot run attention placement layers: executor not implemented" in result.stderr
    assert not any("docker run" in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("keys,error", [("DSPARK=on\n", "unknown configuration key: DSPARK"),
    ("SPECULATOR=mtp\n", "SPECULATOR must be auto, dspark or off for DeepSeek V4.1")])
def test_v41_rejects_noncanonical_speculator(tmp_path: Path, keys: str, error: str) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash", keys)
    assert result.returncode == 2, result.stderr
    assert error in result.stderr
    assert "docker run -d" not in result.stderr


def test_console_assets_refuse_release_images(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, {"model_type": "mimo_v2_flash", "num_hidden_layers": 2,
                                            "moe_layer_freq": [0, 1]}, "XiaomiMiMo/MiMo-V2-Flash", "CONSOLE_ASSETS=on\n")
    assert result.returncode != 0
    assert "CONSOLE_ASSETS=on serves pages from a checkout and needs --wip SLOT" in result.stderr
    assert "docker run -d" not in result.stderr


def test_console_assets_rejects_unknown_value(tmp_path: Path) -> None:
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B",
        "SPARK_COUNT=0\nCONSOLE_ASSETS=maybe\n", extra_args=("--wip", "dense-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode != 0
    assert "CONSOLE_ASSETS must be on or off" in result.stderr


@pytest.mark.parametrize("rtx", [1, 2])
@pytest.mark.parametrize("rows,concurrency", [("auto", 16), ("1", 1), ("16", 16), ("32", 32), ("64", 16)])
def test_step5_decode_rows_are_forwarded_without_changing_default(tmp_path, rtx, rows, concurrency):
    config = {"model_type": "step5_vl", "text_config": {
        "model_type": "step5", "num_hidden_layers": 92, "moe_layer_list": list(range(3, 91))}}
    result = _family_launch_result(tmp_path, config, "test/step5",
        f"RTX_GPUS={rtx}\nSPECULATOR=off\nCONCURRENCY={concurrency}\nDECODE_ROWS={rows}\n")
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    launch = next(line for line in lines if "cuteafd serve-step5" in line)
    if rows == "auto":
        assert "--decode-rows" not in launch, launch
    else:
        assert f"--decode-rows {rows}" in launch and launch.count("--decode-rows") == 1, launch
    assert not any("--decode-rows" in line for line in lines if "cuteafd expertd-native" in line)


def capture_step5_real_planner_launch(snapshot: Path, example: Path, binary: Path,
                                      programs: Path, hf_home: Path, temporary: Path) -> None:
    """Exercise shipped config -> real launcher argv -> real CPU Recipe admission."""
    raw = example.read_text()
    config = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    gpus = int(config["RTX_GPUS"])
    # Fake only hardware and execution. The planner reads the actual snapshot,
    # drafter and exporter metadata, not a canned deployment response.
    keys = _real_planner_keys(raw)
    output = temporary / "real-deployment.json"
    result = _family_launch_result(temporary, json.loads((snapshot / "config.json").read_text()),
        "test/step5-real-plan", keys, physical_gpus=tuple(range(gpus)), root_launcher=True,
        extra_args=("--wip", "real-planner-test"), extra_env={
            "STUB_REAL_PLANNER": str(binary), "STUB_REAL_SNAPSHOT": str(snapshot),
            "STUB_REAL_PROGRAMS": str(programs), "STUB_REAL_HF_HOME": str(hf_home),
            "STUB_REAL_PLAN_OUTPUT": str(output), "CUTEAFD_CDI_CHECK": "off"})
    assert result.returncode == 0, result.stderr
    deployment = _read_real_deployment(output)
    assert deployment["family"] == "step5", deployment
    assert deployment["wip_launchable"] and deployment["report"]["fits"], deployment
    assert deployment["memory_layout"]["pool_tokens"] >= 262144, deployment
    assert deployment["prefill_unit_rows"] == 2752 and deployment["prefill_waves"] == 3, deployment
    assert deployment["prefill_span_rows"] == 8256, deployment
    plans = [shlex.split(line) for line in result.stderr.splitlines()
             if "cuteafd plan " in line and "--deployment" in line]
    assert len(plans) == 1, result.stderr
    assert plans[0][plans[0].index("--pool-tokens") + 1] == "0"
    assert "prefill reserve does not fit" not in result.stderr


def test_serialized_stub_log_keeps_concurrent_long_and_multiline_records_intact(tmp_path):
    """Concurrent multi-write printf records (>4 KiB lines + multiline declare -f) never interleave."""
    stub_log = serialized_stub_log(tmp_path / "stub-stderr.lock")
    for name in ("ssh", "docker"):
        stub = tmp_path / name
        stub.write_text("#!/usr/bin/env bash\n" + stub_log)
        stub.chmod(0o755)
    ssh_payload = "\n".join(f'    line_{i:03d}="declare -f body {i}";' for i in range(120))
    docker_args = [
        "run", "-d", "--name", "cuteafd-spark-expert-h0-19441",
        *[f"-v=/very/long/path/directory/num_{i}:/opt/dst_{i}:ro" for i in range(100)],
        "cuteafd", "expertd-native", "--rank", "0", "--world", "2",
    ]
    assert len(" ".join(docker_args)) > 4096
    stderr_path = tmp_path / "launch.stderr"
    for _ in range(10):
        with stderr_path.open("wb") as err:
            procs = [
                *[subprocess.Popen([str(tmp_path / "ssh"), f"h{rank}", ssh_payload], stderr=err) for rank in range(3)],
                *[subprocess.Popen([str(tmp_path / "docker"), *docker_args], stderr=err) for _ in range(3)],
            ]
            for proc in procs:
                assert proc.wait(timeout=30) == 0
        lines = stderr_path.read_text().splitlines()
        dockers = [line for line in lines if line.startswith("docker run -d") and "cuteafd expertd-native" in line]
        assert len(dockers) == 3, f"interleaved docker lines: {len(dockers)} != 3"
        assert all(line.endswith("--world 2 ") for line in dockers)


def test_glmf_refuses_removed_graph_mode_key(tmp_path):
    config = {"model_type": "glm5_next", "num_hidden_layers": 2,
              "mlp_layer_types": ["sparse"] * 2,
              "layer_types": ["linear_attention", "deepseek_sparse_attention"]}
    result = _family_launch_result(tmp_path, config, "test/glmf", "RTX_GPUS=2\nGRAPH_EXACT_ROWS=on\n")
    assert result.returncode == 2, result.stderr
    assert "serve-glmf" not in result.stderr


def test_graph_prewarm_rejects_other_values(tmp_path):
    config = {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}
    result = _family_launch_result(tmp_path, config, "test/glm", "GRAPH_PREWARM=lazy\n")
    assert result.returncode == 2, result.stderr
    assert "GRAPH_PREWARM must be on or off" in result.stderr


@pytest.mark.parametrize("window", ["0", "2048"])
def test_kimi_shared_context_window_reaches_serving_and_planning(tmp_path, window):
    config = {"model_type":"kimi_k31","text_config":{"model_type":"kimi_linear", "num_hidden_layers":93,
        "first_k_dense_replace":1,"moe_layer_freq":1}}
    result = _family_launch_result(tmp_path, config, "test/kimi",
        f"SPECULATOR=dspark\nSPECULATOR_MODEL_ID=test/draft\nDRAFT_CONTEXT_WINDOW={window}\nVISION=off\nAUDIO=off\n")
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "cuteafd serve-kimi" in line)
    assert ("--draft-context-window" in serve) == (window != "0")
    if window != "0":
        assert f"--draft-context-window {window}" in serve
    assert "CUTEAFD_DRAFT_CONTEXT_WINDOW" not in serve


def test_inkling2_mini_refuses_non_heads_attention_placement(tmp_path):
    config = {"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 24}}
    result = _family_launch_result(
        tmp_path, config, "thinkingmachines/Inkling-2-Mini",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nATTENTION_PLACEMENT=layers\nVISION=off\nAUDIO=off\n",
    )
    assert result.returncode == 2
    assert "inkling2_mini attention placement is TP1-only (heads)" in result.stderr


def test_inkling2_mini_refuses_decode_rows_above_128(tmp_path):
    config = {"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 24}}
    result = _family_launch_result(
        tmp_path, config, "thinkingmachines/Inkling-2-Mini",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=off\nAUDIO=off\nCONCURRENCY=32\nDECODE_ROWS=256\n",
        extra_args=("--wip", "inkmini-test"),
    )
    assert result.returncode != 0
    assert "inkling2_mini_*_m256" in result.stderr


@pytest.mark.parametrize("mode", ["exact", "unrestricted"])
def test_ernie_forwards_prefill_packing(tmp_path, mode):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    result = _family_launch_result(
        tmp_path, config, "test/ernie",
        f"CORE_VIEW=k8-compact\nRTX_GPUS=2\nSPARK_COUNT=0\nADDR=127.0.0.1:8000\nPREFILL_PACKING={mode}\n",
        extra_args=("--wip", "ernie-packing"),
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    assert _kv_flag(serve, "--prefill-packing") == mode


# Graphs charge the topology's working set at every prefill shape: the automatic ones
# (max 2048 x 1, min three 2752-row reserve units) and explicit pins, host tier off or on.
@pytest.mark.parametrize("graphs,buckets,expect_err", [
    ("on", None, None),
    ("on", "on", None),
    ("off", "off", None),
    ("off", "on", "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"),
])
def test_ernie_decode_graph_buckets_qualified_forwards_explicit_values(tmp_path, graphs, buckets, expect_err):
    # ERNIE 5.5 Flash is qualified (#314): unset reaches serve-ernie55f as its auto default;
    # explicit values are forwarded and DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on.
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    keys = (
        f"CORE_VIEW=k8-compact\nRTX_GPUS=2\nSPARK_COUNT=0\nADDR=127.0.0.1:8000\n"
        f"DECODE_GRAPHS={graphs}\n"
    )
    if buckets is not None:
        keys += f"DECODE_GRAPH_BUCKETS={buckets}\n"
    result = _family_launch_result(
        tmp_path, config, "test/ernie", keys,
        extra_args=("--wip", "ernie-buckets"),
    )
    if expect_err is not None:
        assert result.returncode == 2, result.stderr
        assert expect_err in result.stderr, result.stderr
        assert "serve-ernie55f --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ernie55f --snapshot" in line)
    if buckets is None:
        assert "--decode-graph-buckets" not in serve
    else:
        assert _kv_flag(serve, "--decode-graph-buckets") == buckets


@pytest.mark.parametrize("addr", ["", "ADDR=0.0.0.0:8000\n", "ADDR=[::]:8000\n"])
def test_ernie_non_loopback_without_key_refuses_before_plan(tmp_path, addr):
    config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
    result = _family_launch_result(tmp_path, config, "test/ernie",
        "CORE_VIEW=k8-compact\nRTX_GPUS=2\nSPARK_COUNT=0\n" + addr)
    assert result.returncode == 2 and "ERNIE non-loopback ADDR requires API_KEY_FILE" in result.stderr, result.stderr
    assert "cuteafd plan" not in result.stderr and "serve-ernie55f --snapshot" not in result.stderr


@pytest.fixture
def muse_glimmer_config():
    return json.loads((ROOT / "rust/crates/cuteafd-loader-muse-glimmer/tests/4bc2b405-config.json").read_text())


def test_muse_glimmer_defaults(tmp_path, muse_glimmer_config):
    result = _family_launch_result(
        tmp_path, muse_glimmer_config, "meta-models/Muse-Glimmer-1.5-30B",
        "SPARK_COUNT=0\n", extra_args=("--wip", "glimmer-test"),
        encoder_plan={"placement_supported": True, "fits": True, "encoder_plan_hash": "ab" * 32,
                      "encoder": {"kind": {"kind": "rtx", "gpu": 0}}},
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-muse-glimmer --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert "--rtx 1" in plan and "--split-device" not in serve
    assert "--vision auto" in plan and "--vision rtx:0" in serve
    assert _kv_flag(plan, "--concurrency") == _kv_flag(serve, "--max-sequences") == "16"
    assert "--decode-rows" not in serve and "--decode-graph-buckets" not in serve
    assert "--host-cache-bytes auto" in serve and "--speculator dflash2" in plan
    assert "--drafter-snapshot " in plan and "--draft " in serve
    assert _kv_flag(plan, "--draft-kv-cache") == _kv_flag(serve, "--draft-kv-cache") == "fp8"
    assert "--tp2-dflash false" in serve and "--tp2-dflash false" in plan

    # Explicit SPECULATOR=off serves cleanly without a drafter.
    off = _family_launch_result(
        tmp_path / "off", muse_glimmer_config, "meta-models/Muse-Glimmer-1.5-30B",
        "SPARK_COUNT=0\nSPECULATOR=off\n", extra_args=("--wip", "glimmer-test"),
        encoder_plan={"placement_supported": True, "fits": True, "encoder_plan_hash": "ab" * 32,
                      "encoder": {"kind": {"kind": "rtx", "gpu": 0}}},
    )
    assert off.returncode == 0, off.stderr
    off_serve = next(line for line in off.stderr.splitlines() if "serve-muse-glimmer --snapshot" in line)
    off_plan = next(line for line in off.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert "--speculator off" in off_plan and "--draft " not in off_serve and "--drafter-snapshot" not in off_plan


@pytest.mark.parametrize("rtx,extra,gqa,swa,vision", [
    (1, "", "i8", "i8", "rtx:0"),
    (2, "VISION=off\nGQA_KV_CACHE=i8:i4mr\n", "i8:i4mr", "i8", "off"),
    (2, "VISION=off\nGQA_KV_CACHE=fp8\nSWA_KV_CACHE=i8\nTP2_DFLASH=on\n", "fp8", "i8", "off"),
    (2, "VISION=rtx:0\nGQA_KV_CACHE=bf16\nSWA_KV_CACHE=fp8\n", "bf16", "fp8", "rtx:0"),
    (2, "VISION=rtx:1\n", "i8", "i8", "rtx:1"),
])
def test_muse_glimmer_launch(tmp_path, muse_glimmer_config, rtx, extra, gqa, swa, vision):
    result = _family_launch_result(
        tmp_path, muse_glimmer_config, "meta-models/Muse-Glimmer-1.5-30B",
        f"RTX_GPUS={rtx}\nSPARK_COUNT=0\nDECODE_ROWS=64\nPREFILL_PACKING=exact\nPREFILL_ROWS=2048\nPREFILL_WAVES=1\n"
        "CONCURRENCY=64\nPREFIX_CACHE_ENTRIES=12\nHOST_CACHE_BYTES=1GiB\nDECODE_GRAPH_BUCKETS=off\n" + extra,
        extra_args=("--wip", "glimmer-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0,
                      "encoder_plan_hash": "ab" * 32,
                      "encoder": None if vision == "off" else {"kind": {"kind": "rtx", "gpu": int(vision.split(":")[1])}}},
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-muse-glimmer --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    for key, value in [("gqa-kv-cache", gqa), ("swa-kv-cache", swa), ("decode-rows", "64"),
                       ("prefix-cache-entries", "12"),
                       ("host-cache-bytes", "1GiB"), ("prefill-rows", "2048"), ("prefill-waves", "1")]:
        assert _kv_flag(plan, "--" + key) == _kv_flag(serve, "--" + key) == value
    assert _kv_flag(plan, "--concurrency") == _kv_flag(serve, "--max-sequences") == "64"
    assert _kv_flag(plan, "--decode-graph-buckets") == _kv_flag(serve, "--decode-graph-buckets") == "off"
    if "VISION=" in extra:
        assert _kv_flag(plan, "--vision") == vision
    assert _kv_flag(serve, "--vision") == vision
    assert _kv_flag(serve, "--prefill-packing") == "exact"
    assert _kv_flag(serve, "--audio") == "off"
    assert "--decode-graphs true" in serve and "--decode-graphs on" in plan
    assert f"--rtx {rtx}" in plan and "--spark-ranks 0" in plan
    assert ("--split-device 1" in serve) == (rtx == 2)
    expected_tp2_dflash = "true" if "TP2_DFLASH=on" in extra else "false"
    assert f"--tp2-dflash {expected_tp2_dflash}" in serve
    assert f"--tp2-dflash {expected_tp2_dflash}" in plan
    assert "--draft " in serve and "--drafter-snapshot " in plan
    assert "--peers" not in serve and "--rtx-expert-layers" not in serve
    assert "cuteafd expertd-native" not in result.stderr


@pytest.mark.parametrize("rtx,selection,vision,wip", [
    pytest.param(1, "SPARK_COUNT=1", "auto", False, id="tp1-capped"),
    pytest.param(2, "SPARK_HOSTS=h0", "spark", False, id="tp2-live"),
    pytest.param(2, "SPARK_COUNT=1", "spark:0", True, id="tp2-wip"),
])
def test_muse_glimmer_encoder_only_spark(tmp_path, muse_glimmer_config, rtx, selection, vision, wip):
    capped = "SPARK_COUNT" in selection
    cap = "SPARK_MEMORY_CAP=12GiB\n" if capped else ""
    result = _family_launch_result(
        tmp_path, muse_glimmer_config, "meta-models/Muse-Glimmer-1.5-30B",
        f"RTX_GPUS={rtx}\n{selection}\nVISION={vision}\nEXPERT_PORT=20441\nSPARK_RESERVE=16MiB\n{cap}",
        extra_args=("--wip", "glimmer-test") if wip else (), spark_inventory=2,
        encoder_plan={"placement_supported": True, "fits": True, "spark_expert_world": 0,
                      "encoder_plan_hash": "cd" * 32, "max_image_tokens": 4096,
                      "encoder": {"kind": {"kind": "spark", "rank": 0}, "replicas": []}},
    )
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in lines if "serve-muse-glimmer --snapshot" in line)
    worker, = [line for line in lines if "expertd-native --snapshot" in line]
    assert "--spark-reserve 16MiB" in worker
    if capped:
        assert "--spark-memory-cap 12GiB" in worker
        assert f"--device-budget-bytes {12 << 30}" in worker
    else:
        assert "--spark-memory-samples" in plan and "--spark-memory-samples" in serve
        assert f"--device-budget-bytes {108 << 30}" in worker
    assert "--spark-ranks 1" in plan and _kv_flag(plan, "--vision") == vision
    assert f"--rtx {rtx}" in plan and ("--split-device 1" in serve) == (rtx == 2)
    assert "--vision spark:0" in serve and "--vision-peers 10.0.0.1:20442" in serve
    assert "--peers" not in serve and "--world" not in worker
    assert "--encoder-only --encoder-listen 0.0.0.0:20442" in worker
    assert "--encoder-max-tokens 4096" in worker
    for cmd in (serve, worker):
        assert "--encoder-plan-hash " + "cd" * 32 in cmd and "--encoder-revision abc" in cmd


def test_muse_glimmer_site_inventory_keeps_vision_local(tmp_path, muse_glimmer_config):
    result = _family_launch_result(
        tmp_path, muse_glimmer_config, "meta-models/Muse-Glimmer-1.5-30B", "",
        spark_inventory=2,
        encoder_plan={"placement_supported": True, "fits": True, "spark_roles": [],
                      "encoder_plan_hash": "ab" * 32, "encoder": {"kind": {"kind": "rtx", "gpu": 0}}},
    )
    assert result.returncode == 0, result.stderr
    assert "--spark-ranks 0" in result.stderr and "--vision rtx:0" in result.stderr
    assert "expertd-native --snapshot" not in result.stderr


def test_muse_glimmer_restart_retires_encoder_only_worker(tmp_path, muse_glimmer_config):
    result = _family_launch_result(
        tmp_path, muse_glimmer_config, "meta-models/Muse-Glimmer-1.5-30B",
        "SPARK_COUNT=0\nVISION=off\n", restart=True,
        previous_cmd=["serve-muse-glimmer", "--vision-peers",
                      "10.0.0.1:20442,10.0.0.2:21442,10.0.0.1:20442"],
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("cuteafd-spark-expert-h0-20441") == 1
    assert result.stderr.count("cuteafd-spark-expert-h1-21441") == 1
    assert "cuteafd-spark-expert-h0-20442" not in result.stderr
    assert "cuteafd-spark-expert-h1-21442" not in result.stderr
    assert "expertd-native --snapshot" not in result.stderr


@pytest.mark.parametrize("setting,error", [
    ("SPARK_COUNT=2", "at most one encoder-only Spark"),
    ("SPARK_COUNT=1\nVISION=off", "VISION=off requires SPARK_COUNT=0"),
    ("SPARK_COUNT=1\nVISION=rtx", "Spark rank 0 only serves"),
    ("SPARK_COUNT=1\nVISION=spark:1", "Spark rank 0 only serves"),
    ("EXPERT_BACKEND=spark", "no Spark experts"),
    ("VISION=spark", "vision requires VISION=auto"),
    ("VISION_REPLICAS=2", "uses one vision tower"),
    ("DECODE_LANES=2", "supports one decode lane"),
    ("PREFIX_PARTIAL=on", "requires exact prefix frontiers"),
    ("AUDIO=rtx", "no bundled audio"),
    ("SPECULATOR=dspark", "does not apply to muse_glimmer"),
    ("TP2_DFLASH=on", "two selected RTX GPUs"),
    ("DRAFT_KV_CACHE=i4", "is not a muse_glimmer KV cache format"),
    ("SWA_KV_CACHE=i4mr", "is not a muse_glimmer KV cache format"),
    ("SWA_KV_CACHE=i4", "is not a muse_glimmer KV cache format"),
])
def test_muse_glimmer_rejects_unsupported_settings(tmp_path, muse_glimmer_config, setting, error):
    result = _family_launch_result(
        tmp_path, muse_glimmer_config, "meta-models/Muse-Glimmer-1.5-30B",
        f"RTX_GPUS=1\nSPARK_COUNT=0\n{setting}\n", extra_args=("--wip", "glimmer-test"),
    )
    assert result.returncode == 2 and error in result.stderr, result.stderr
    assert "serve-muse-glimmer --snapshot" not in result.stderr
    assert "expertd-native --snapshot" not in result.stderr


@pytest.mark.parametrize("fitq,value,expect_ok", [
    (True, None, True),
    (True, "auto", True),
    (True, "exact", True),
    (True, "int8", True),
    (True, "core:int8", True),
    (False, "auto", True),
    (False, "exact", True),
    (False, "int8", False),
])
def test_muse_glimmer_exl3_prefill_dispatch(tmp_path, muse_glimmer_config, fitq, value, expect_ok):
    cfg = json.loads(json.dumps(muse_glimmer_config))
    if fitq:
        cfg["quantization_config"] = {
            "quant_method": "fitq",
            "version": "2.0",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        }
    extra = "" if value is None else f"EXL3_PREFILL={value}\n"
    result = _family_launch_result(
        tmp_path, cfg, "meta-models/Muse-Glimmer-1.5-30B",
        f"RTX_GPUS=1\nSPARK_COUNT=0\nVISION=off\n{extra}",
        extra_args=("--wip", "glimmer-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0,
                      "encoder_plan_hash": "ab" * 32, "encoder": None},
    )
    if not expect_ok:
        assert result.returncode != 0 and "EXL3_PREFILL=int8 needs int8 prefill programs" in result.stderr, result.stderr
        assert "serve-muse-glimmer --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-muse-glimmer --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    if value in (None, "auto"):
        assert "--exl3-prefill" not in shlex.split(plan), plan
    else:
        assert _kv_flag(plan, "--exl3-prefill") == value, plan
    assert f"CUTEAFD_EXL3_PREFILL={value or 'auto'}" in serve, serve


@pytest.mark.parametrize("fitq,value,expect_ok", [
    (True, None, True),
    (True, "auto", True),
    (True, "exact", True),
    (True, "int8", True),
    (True, "core:int8", True),
    (True, "core:int8,rtx:exact", True),
    (True, "rtx:int8", False),
    (False, None, True),
    (False, "auto", True),
    (False, "exact", True),
    (False, "int8", False),
    (False, "core:int8", False),
])
def test_muse_glimmer_exl3_decode_dispatch(tmp_path, muse_glimmer_config, fitq, value, expect_ok):
    cfg = json.loads(json.dumps(muse_glimmer_config))
    if fitq:
        cfg["quantization_config"] = {
            "quant_method": "fitq",
            "version": "2.0",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        }
    extra = "" if value is None else f"EXL3_DECODE={value}\n"
    result = _family_launch_result(
        tmp_path, cfg, "meta-models/Muse-Glimmer-1.5-30B",
        f"RTX_GPUS=1\nSPARK_COUNT=0\nVISION=off\n{extra}",
        extra_args=("--wip", "glimmer-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0,
                      "encoder_plan_hash": "ab" * 32, "encoder": None},
    )
    if not expect_ok:
        assert result.returncode != 0, result.stderr
        assert "serve-muse-glimmer --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-muse-glimmer --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    if value in (None, "auto"):
        assert "--exl3-decode" not in shlex.split(plan), plan
        assert "CUTEAFD_EXL3_DECODE=" not in serve, serve
    else:
        assert _kv_flag(plan, "--exl3-decode") == value, plan
        assert f"CUTEAFD_EXL3_DECODE={value}" in serve, serve


LFM3_FIXTURE_CONFIG = {
    "architectures": ["Lfm3ForCausalLM"],
    "model_type": "lfm3",
    "hidden_size": 2048,
    "intermediate_size": 7680,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "conv_L_cache": 7,
    "conv_bias": False,
    "sliding_window": 256,
    "max_position_embeddings": 131072,
    "vocab_size": 128000,
    "norm_eps": 1e-5,
    "tie_word_embeddings": True,
    "use_sandwich_norm": True,
    "layer_types": (["conv", "conv", "sliding_attention", "conv", "conv", "full_attention"] * 4),
    "rope_parameters": {
        "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
        "sliding_attention": {"rope_type": "default", "rope_theta": 100000.0, "partial_rotary_factor": 1.0},
    },
    "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
}


@pytest.mark.parametrize("topology,rtx", [("min", 1), ("max", 2)])
def test_lfm3_draft_configs_dispatch_through_run_family(tmp_path, topology, rtx):
    example = ROOT / f"examples/configs/lfm3-1.7b-nvfp4-{topology}.config"
    keys = "\n".join(
        line for line in example.read_text().splitlines()
        if line and not line.startswith("#") and not line.startswith(("MODEL_ID=", "MODEL_REVISION=", "COORDINATOR_DOCKER_INFERENCE="))
    ) + "\n"
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4", keys,
        extra_args=("--wip", "lfm3-test"),
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(serve, "--gqa-kv-cache") == _kv_flag(plan, "--gqa-kv-cache") == "fp8"
    assert _kv_flag(serve, "--swa-kv-cache") == _kv_flag(plan, "--swa-kv-cache") == "fp8"
    assert _kv_flag(serve, "--host-cache-bytes") == _kv_flag(plan, "--host-cache-bytes") == "auto"
    assert "--embedding-placement gpu" in serve
    assert "--vision off" in serve and "--audio off" in serve
    assert "--decode-graphs true" in serve and "--decode-graphs on" in plan
    assert "--prefill-rows 4096" in serve and "--prefill-waves 1" in serve
    assert f"--rtx {rtx}" in plan and "--spark-ranks 0" in plan
    assert ("--split-device 1" in serve) == (rtx == 2)
    assert "cuteafd expertd-native" not in result.stderr
    # Min leaves SPECULATOR at the default, which drafts on one RTX; max has two and names off.
    assert _kv_flag(plan, "--speculator") == ("dflash2" if rtx == 1 else "off")
    assert ("--draft " in serve) == (rtx == 1)


@pytest.mark.parametrize("extra,serve_checks,plan_checks,env_checks", [
    (
        "GQA_KV_CACHE=i8:i4\nSWA_KV_CACHE=bf16\n",
        ["--gqa-kv-cache i8:i4", "--swa-kv-cache bf16"],
        ["--gqa-kv-cache i8:i4", "--swa-kv-cache bf16"],
        [],
    ),
    (
        "DECODE_ROWS=32\nGRAPH_PREWARM=off\nPREFILL_PACKING=unrestricted\nPREFILL_ROWS=2048\nPREFIX_CACHE_MARK_MIB=256\n",
        ["--decode-rows 32", "--graph-no-prewarm", "--prefill-packing unrestricted", "--prefill-rows 2048", "--prefix-cache-mark-mib 256"],
        ["--decode-rows 32", "--prefill-rows 2048", "--prefix-cache-mark-mib 256"],
        [],
    ),
    (
        "GPU_GRAPH_RESERVE=512MiB\nGPU_GRAPH_RESERVE_EXTRA=64MiB\nDECODE_GRAPHS=off\nHOST_CACHE_BYTES=0\n",
        ["--decode-graphs false"],
        ["--decode-graphs off", "--host-cache-bytes 0"],
        ["CUTEAFD_GPU_GRAPH_RESERVE=512MiB", "CUTEAFD_GPU_GRAPH_RESERVE_EXTRA=64MiB"],
    ),
    # Exact packing runs each prompt alone; the descriptor's one-wave limit
    # refuses a wave pin in the typed shared prefill shape, not the launcher.
    (
        "PREFILL_PACKING=exact\nPREFILL_WAVES=2\nATTENTION_PRECISION=bf16\n",
        ["--prefill-packing exact", "--prefill-waves 2", "--attention-precision bf16"],
        ["--prefill-waves 2"],
        [],
    ),
])
def test_lfm3_launch_overrides_forward_to_plan_and_serve(tmp_path, extra, serve_checks, plan_checks, env_checks):
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n" + extra,
        extra_args=("--wip", "lfm3-test"),
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    for token in serve_checks:
        assert token in serve, (token, serve)
    for token in plan_checks:
        assert token in plan, (token, plan)
    for token in env_checks:
        assert token in result.stderr, (token, result.stderr)


def test_lfm3_wide_restart_checks_replay_before_stopping(tmp_path):
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nCONCURRENCY=16\nDECODE_ROWS=128\nDRAFT_LENGTH=7\n",
        restart=True, extra_env={"STUB_NO_RECORD_PROGRAMS": "1"},
    )
    assert result.returncode != 0 and "missing lfm3_tp1_conv_commit dflash2" in result.stderr, result.stderr
    for setting in ["RTX_GPUS=1", "CONCURRENCY=16", "DECODE_ROWS=128", "DRAFT_LENGTH=7"]:
        assert setting in result.stderr
    _nothing_stopped(result)
    assert not _deployment_plans(result)


def test_lfm3_peer_graph_hooks_reach_plan_and_serve(tmp_path):
    hooks = {"CUTEAFD_DIAG_PEER_WAIT": "1", "CUTEAFD_DIAG_FAULT_DROP_PEER_PUSH": "2"}
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n",
        extra_args=("--wip", "lfm3-test"),
        extra_env={**hooks, "CUTEAFD_DIAG_FAULT_GATHER_TIMEOUT": "3"},
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    for name, value in hooks.items():
        assert f"-e {name}={value}" in plan and f"-e {name}={value}" in serve
    assert "CUTEAFD_DIAG_FAULT_GATHER_TIMEOUT" not in plan


LFM3_DRAFTER = "models--LiquidAI--LFM3-1.7B-DFlash2/snapshots/2e5428869729d8afd7824b06d88c531d06593a92"


@pytest.mark.parametrize("keys,fp8,rings", [
    ("", None, None), ("SPECULATOR=\n", None, None), ("SPECULATOR=auto\n", None, None), ("SPECULATOR=dflash2\n", None, None),
    ("GQA_KV_CACHE=i8:i4\nDECODE_ROWS=64\n", None, None),
    ("SPECULATOR_FP8=off\n", "false", None), ("DRAFT_KV_CACHE=fp8\n", None, "fp8"),
    ("SPECULATOR=dflash2\nDRAFT_KV_CACHE=bf16\n", None, "bf16"), ("DRAFT_KV_CACHE=i8\n", None, "i8"),
])
def test_lfm3_drafts_by_default_on_one_rtx_and_plan_and_server_get_the_same_drafter(tmp_path, keys, fp8, rings):
    """#1581: unset, auto and dflash2 on one RTX name the official drafter at its pinned revision to the plan and to
    the server. DRAFT_KV_CACHE reaches both when it is set, and neither when it is not."""
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n" + keys,
        extra_args=("--wip", "lfm3-test"),
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(serve, "--draft").endswith(LFM3_DRAFTER) and _kv_flag(plan, "--drafter-snapshot").endswith(LFM3_DRAFTER)
    assert _kv_flag(plan, "--speculator") == "dflash2"
    assert _kv_flag(serve, "--draft-fp8") == fp8
    if rings is None:
        assert "--draft-kv-cache" not in serve and "--draft-kv-cache" not in plan
    else:
        assert _kv_flag(serve, "--draft-kv-cache") == rings and _kv_flag(plan, "--draft-kv-cache") == rings
    note = "note: LFM3 drafts with DFlash2 (LiquidAI/LFM3-1.7B-DFlash2); SPECULATOR=off disables it"
    assert result.stderr.count(note) == ("SPECULATOR=dflash2" not in keys)


@pytest.mark.parametrize("cards,drafts", [
    ("", True), ("RTX_GPUS=auto\n", True), ("COORDINATOR_GPUS=1\n", True), ("RTX_GPUS=2\nCOORDINATOR_SPLIT=off\n", True),
    ("COORDINATOR_GPUS=0,1\n", False),
])
def test_lfm3_default_drafter_follows_the_cards_the_launch_uses(tmp_path, cards, drafts):
    """On a machine with two cards, a launch that names none takes one and drafts; two named cards are two."""
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        "SPARK_COUNT=0\nEXPERT_BACKEND=local\n" + cards, extra_args=("--wip", "lfm3-test"),
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert (_kv_flag(plan, "--rtx"), _kv_flag(plan, "--speculator")) == (("1", "dflash2") if drafts else ("2", "off"))
    assert ("--draft " in serve) == drafts and ("--split-device 1" in serve) != drafts


@pytest.mark.parametrize("keys,reason", [
    ("RTX_GPUS=1\nSPECULATOR=off\n", None),
    ("RTX_GPUS=1\nSPECULATOR=off\nDRAFT_KV_CACHE=bf16\n", None),
    ("RTX_GPUS=2\n", "the drafter runs on one RTX"),
    ("RTX_GPUS=2\nSPECULATOR=auto\n", "the drafter runs on one RTX"),
    ("RTX_GPUS=2\nGQA_KV_CACHE=i4m\n", "the drafter runs on one RTX"),
    ("RTX_GPUS=2\nSPECULATOR=off\n", None),
    ("RTX_GPUS=1\nGQA_KV_CACHE=i4m\n", "the drafter does not run over BMS KV pages"),
    ("RTX_GPUS=1\nGQA_KV_CACHE=i8:i4m\nSPECULATOR=auto\n", "the drafter does not run over BMS KV pages"),
])
def test_lfm3_serves_without_its_drafter_when_off_or_where_it_does_not_run(tmp_path, keys, reason):
    """Neither the plan nor the server hears of a drafter, none has to be on the machine, and auto says why once."""
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        "SPARK_COUNT=0\nEXPERT_BACKEND=local\n" + keys,
        extra_args=("--wip", "lfm3-test"), stage_lfm3_dflash2=False,
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(plan, "--speculator") == "off" and "--drafter-snapshot" not in plan
    assert not any(flag in serve for flag in ("--draft ", "--draft-fp8", "--draft-kv-cache")) and "--draft-kv-cache" not in plan
    notes = [line for line in result.stderr.splitlines() if line.startswith("note: LFM3 ")]
    assert len(notes) == (reason is not None) and all(reason in note for note in notes), notes
    assert ("DRAFT_KV_CACHE=bf16 is ignored with SPECULATOR=off" in result.stderr) == ("DRAFT_KV_CACHE" in keys)


@pytest.mark.parametrize("keys", ["", "SPECULATOR=dflash2\n"])
def test_lfm3_without_its_drafter_on_the_machine_names_the_download(tmp_path, keys):
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n" + keys,
        extra_args=("--wip", "lfm3-test"), stage_lfm3_dflash2=False,
    )
    assert result.returncode == 1, result.stderr
    assert ("download it (hf download LiquidAI/LFM3-1.7B-DFlash2 --revision 2e5428869729d8afd7824b06d88c531d06593a92) "
            "or set SPECULATOR=off") in result.stderr
    assert "serve-lfm3 --snapshot" not in result.stderr


@pytest.mark.parametrize("speculator", ["dflash2", "off"])
def test_lfm3_passes_the_speculation_trace_to_the_server_only_when_set(tmp_path, speculator):
    """The shared scheduler writes the trace named in CUTEAFD_SPECULATION_TRACE, as for every other family; the
    card run counts accepted drafts per round from it."""
    trace = tmp_path / "trace" / "lfm3.jsonl"
    base = f"RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR={speculator}\n"
    lines = {}
    for name, keys in (("unset", base), ("set", base + f"SPECULATION_TRACE={trace}\n")):
        result = _family_launch_result(tmp_path / name, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4", keys,
                                       extra_args=("--wip", "lfm3-test"))
        assert result.returncode == 0, result.stderr
        lines[name] = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
    assert "CUTEAFD_SPECULATION_TRACE" not in lines["unset"]
    assert f"-e CUTEAFD_SPECULATION_TRACE={trace}" in lines["set"] and f"-v {trace.parent}:{trace.parent}" in lines["set"]


def test_lfm3_refuses_a_drafter_ring_format_it_does_not_have(tmp_path):
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=dflash2\nDRAFT_KV_CACHE=i4\n",
        extra_args=("--wip", "lfm3-test"),
    )
    assert result.returncode == 2, result.stderr
    assert "DRAFT_KV_CACHE" in result.stderr and "serve-lfm3 --snapshot" not in result.stderr


@pytest.mark.parametrize("graphs,buckets,expect_err", [
    ("on", None, None),
    ("on", "auto", None),
    ("on", "on", None),
    ("on", "bogus", "DECODE_GRAPH_BUCKETS must be auto, on, or off"),
])
def test_lfm3_decode_graph_buckets_wired_forwards_explicit_values(tmp_path, graphs, buckets, expect_err):
    # The loader and daemon resolve the measured profile using the selected native role.
    keys = f"RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nDECODE_GRAPHS={graphs}\n"
    if buckets is not None:
        keys += f"DECODE_GRAPH_BUCKETS={buckets}\n"
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4", keys,
        extra_args=("--wip", "lfm3-test"),
    )
    if expect_err is not None:
        assert result.returncode == 2, result.stderr
        assert expect_err in result.stderr, result.stderr
        assert "serve-lfm3 --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
    if buckets is None:
        assert "--decode-graph-buckets" not in serve
    else:
        assert _kv_flag(serve, "--decode-graph-buckets") == buckets


@pytest.mark.parametrize("base,extra,message", [
    ("RTX_GPUS=1\n", "SPARK_COUNT=1\n", "LFM3 is RTX-only and has no Spark layout"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\n", "EXPERT_BACKEND=spark\n", "LFM3 is RTX-only and has no Spark layout"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "ATTENTION_PLACEMENT=context\n", "LFM3 supports heads attention only"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "ATTENTION_PLACEMENT=layers\n", "LFM3 supports heads attention only"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "SWA_KV_CACHE=i4\n", "is not a lfm3 windowed KV cache format"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "MLA_KV_CACHE=fp8\n", "MLA_KV_CACHE does not apply to lfm3"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "DRAFT_KV_CACHE=i4\n", "DRAFT_KV_CACHE"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "ATTENTION_PRECISION=fp8\n", "LFM3 has no FP8 attention tier"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "DECODE_LANES=2\n", "LFM3 supports one decode lane"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "SPECULATOR=dspark\n", "SPECULATOR=dspark does not apply to lfm3"),
    # The official DFlash2 drafter runs on one RTX only (#1531): two are refused by reason before any plan.
    ("RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "SPECULATOR=dflash2\n", "split by vocabulary rows between the cards"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "VISION=spark\n", "LFM3 has no bundled media execution owner"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "AUDIO=rtx\n", "LFM3 has no bundled media execution owner"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "EMBEDDING=host\n", "lfm3 serves GPU token embeddings only"),
    ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", "PREFIX_PARTIAL=on\n", "LFM3 requires exact prefix frontiers"),
])
def test_lfm3_launch_refuses_unsupported_settings(tmp_path, base, extra, message):
    result = _family_launch_result(
        tmp_path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        base + extra,
        extra_args=("--wip", "lfm3-test"),
    )
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert "serve-lfm3 --snapshot" not in result.stderr


def _ling33_config(suffix=""):
    cases = json.loads((ROOT / "rust/crates/cuteafd-loader/tests/fixtures/launch-families.json").read_text())
    return next(case["config"] for case in cases if case["name"].startswith(f"Ling-3.3-flash{suffix} @"))


@pytest.mark.parametrize("rtx,sparks,spec", [
    (1, 4, ""), (1, 0, ""), (2, 4, "SPECULATOR=auto\n"), (2, 0, ""), (1, 4, "SPECULATOR=dspark\n"),
    (1, 4, "SPECULATOR=off\n"), (2, 0, "SPECULATOR=off\n"),
])
def test_ling33_launch(tmp_path, rtx, sparks, spec):
    # The dSpark drafter is the default on every layout (#1396); only SPECULATOR=off serves without it.
    drafts = "off" not in spec
    result = _family_launch_result(
        tmp_path, _ling33_config(), "inclusionAI/Ling-3.3-flash",
        f"RTX_GPUS={rtx}\nSPARK_COUNT={sparks}\n{spec}PREFILL_PACKING=exact\nPREFILL_WAVES=3\n"
        "PREFILL_ROWS=2752\nMLA_KV_CACHE=i8\nVISION=off\n", extra_args=("--wip", "ling33-test"),
        stage_ling33_dspark=drafts,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    assert ("note: Ling-3.3 drafts with dSpark" in result.stderr) == (spec in ("", "SPECULATOR=auto\n"))
    serve = next(line for line in lines if "serve-ling33 --snapshot" in line)
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    for flag, value in {"--mla-kv-cache": "i8", "--prefill-rows": "2752", "--prefill-waves": "3"}.items():
        assert _kv_flag(serve, flag) == _kv_flag(plan, flag) == value
    assert _kv_flag(plan, "--spark-ranks") == str(sparks)
    assert "--mtp" not in serve and "--native-mtp-layers" not in plan
    assert "--prefill-packing exact" in serve
    assert ("--split-device 1" in serve) == (rtx == 2)
    assert _kv_flag(plan, "--speculator") == ("dspark" if drafts else "off")
    if drafts:
        draft = _kv_flag(plan, "--drafter-snapshot")
        assert draft == _kv_flag(serve, "--draft")
        assert draft.endswith("models--inclusionAI--Ling-3.3-flash-dspark/snapshots/75169994ab632375fed7c84011b090390ab04abc")
        assert _kv_flag(plan, "--draft-kv-cache") == _kv_flag(serve, "--draft-kv-cache") == "fp8"
    else:
        assert "--drafter-snapshot" not in plan and "--draft " not in serve
        assert "--draft-kv-cache" not in plan and "--draft-kv-cache" not in serve


@pytest.mark.parametrize("spec,ring,planned", [
    ("dspark", "fp8", None), ("dspark", "bf16", "bf16"), ("dspark", "i8", "i8"), ("dspark", "i8", None), ("dspark", "fp8", "bf16"),
    ("off", "i8", None),
])
def test_ling33_drafts_only_with_the_rings_that_the_plan_sized(tmp_path, spec, ring, planned):
    settings = {"coordinator_weight_budget_gib": {"value": 96, "provenance": "auto"}}
    if planned:
        settings["draft_kv_cache"] = {"value": planned, "provenance": "explicit"}
    result = _ling33_launch(tmp_path, f"RTX_GPUS=2\nSPARK_COUNT=0\nSPECULATOR={spec}\nVISION=off\nDRAFT_KV_CACHE={ring}\n",
                            deployment_overrides={"resolved_settings": settings}, stage_ling33_dspark=True)
    serve = next((line for line in result.stderr.splitlines() if "serve-ling33 --snapshot" in line), None)
    if spec == "off":
        assert result.returncode == 0, result.stderr
        assert "--draft-kv-cache" not in serve and f"note: DRAFT_KV_CACHE={ring} is ignored with SPECULATOR=off" in result.stderr
    elif (planned or "fp8") == ring:
        assert result.returncode == 0, result.stderr
        plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
        assert _kv_flag(serve, "--draft-kv-cache") == _kv_flag(plan, "--draft-kv-cache") == ring
    else:
        assert result.returncode == 2 and serve is None, result.stderr
        assert f"the deployment plan sizes {planned or 'fp8'} drafter records, not DRAFT_KV_CACHE={ring}" in result.stderr


@pytest.mark.parametrize("key,flag", [("", "--expert-usage"), ("EXPERT_USAGE=on\n", "--expert-usage"),
                                      ("EXPERT_USAGE=off\n", "--expert-usage=false")])
def test_ling33_expert_usage_reaches_the_plan_and_the_server(tmp_path, key, flag):
    result = _ling33_launch(tmp_path, f"RTX_GPUS=2\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\n{key}")
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(line for line in lines if "serve-ling33 --snapshot" in line)
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    assert all(flag in line.split() for line in (plan, serve))


@pytest.mark.parametrize("record,planned", [("fp8", None), ("i4:i8", "i4:i8"), ("i8", None), ("i8", "bf16"), ("fp8", "i8"),
                                           ("i4m", "i4m"), ("i4m:i8", "i4m:i8"), ("i4m", "i4"), ("i4m:i8", "i4m")])
def test_ling33_starts_only_with_the_kv_record_that_the_plan_sized(tmp_path, record, planned):
    settings = {"coordinator_weight_budget_gib": {"value": 96, "provenance": "auto"}}
    if planned:
        settings["mla_kv_cache"] = {"value": planned, "provenance": "explicit"}
    result = _ling33_launch(tmp_path, f"RTX_GPUS=2\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nMLA_KV_CACHE={record}\n",
                            deployment_overrides={"resolved_settings": settings})
    serve = next((line for line in result.stderr.splitlines() if "serve-ling33 --snapshot" in line), None)
    if (planned or "fp8") == record:
        assert result.returncode == 0, result.stderr
        assert _kv_flag(serve, "--mla-kv-cache") == record
    else:
        assert result.returncode == 2 and serve is None, result.stderr
        assert f"the deployment plan sizes {planned or 'fp8'} MLA KV records, not MLA_KV_CACHE={record}" in result.stderr


def _ling33_launch(tmp_path, keys, **kwargs):
    return _family_launch_result(
        tmp_path, _ling33_config(), "inclusionAI/Ling-3.3-flash", keys,
        extra_args=("--wip", "ling33-test"), **kwargs,
    )


@pytest.mark.parametrize("rtx,selected", [(1, 4), (2, 0)])
def test_ling33_implicit_inventory_can_step_down(tmp_path, rtx, selected):
    result = _ling33_launch(tmp_path, f"RTX_GPUS={rtx}\nSPECULATOR=off\nVISION=off\n",
                            spark_inventory=6, preferred_ranks=selected)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(plan, "--available-sparks") == "6"
    assert "--spark-ranks" not in plan
    assert sum("cuteafd expertd-native" in line for line in lines) == selected


@pytest.mark.parametrize("key,serve_value,plan_value", [("", "false", "off"), ("DECODE_GRAPHS=auto\n", "auto", "on"),
                                                       ("DECODE_GRAPHS=on\n", "true", "on")])
def test_ling33_graphs_are_off_until_asked_for(tmp_path, key, serve_value, plan_value):
    result = _ling33_launch(tmp_path, f"RTX_GPUS=2\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\n{key}")
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(line for line in lines if "serve-ling33 --snapshot" in line)
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    assert (_kv_flag(serve, "--decode-graphs"), _kv_flag(plan, "--decode-graphs")) == (serve_value, plan_value)


def test_ling33_drafter_as_primary_refused(tmp_path):
    result = _family_launch_result(tmp_path, _ling33_config("-dspark"), "inclusionAI/Ling-3.3-flash-dspark", "")
    assert result.returncode != 0 and "the drafter of Ling-3.3-flash" in result.stderr, result.stderr
    assert "cuteafd plan" not in result.stderr and "serve-ling33 --snapshot" not in result.stderr


@pytest.mark.parametrize("override,model,revision", [
    ("", "inclusionAI/Ling-3.3-flash-dspark", "75169994ab632375fed7c84011b090390ab04abc"),
    ("SPECULATOR_MODEL_ID=test/draft\nSPECULATOR_MODEL_REVISION=missing\n", "test/draft", "missing"),
])
def test_ling33_missing_drafter_revision(tmp_path, override, model, revision):
    # The default drafter is required like a named one: no quiet start without it.
    result = _ling33_launch(tmp_path, "RTX_GPUS=1\nSPARK_COUNT=1\n" + override)
    assert result.returncode != 0, result.stderr
    assert f"hf download {model} --revision {revision}) or set SPECULATOR=off" in result.stderr
    assert "serve-ling33 --snapshot" not in result.stderr


@pytest.mark.parametrize("sparks", [1, 2])
def test_ling33_advanced_launch(tmp_path, sparks):
    # Exercise the launcher with the stock FITQ 2.0 writer's format declaration.
    config = _ling33_config()
    writer = ROOT / "rust/crates/cuteafd-loader-placement/tests/fixtures/fitq2_writer_3code/config.json"
    config["quantization_config"] = json.loads(writer.read_text())["quantization_config"]
    result = _family_launch_result(
        tmp_path, config, "test/ling33-fitq2", f"RTX_GPUS=2\nSPARK_COUNT={sparks}\nATTENTION_PLACEMENT=auto\n"
        "SPECULATOR_MODEL_ID=test/draft\nSPECULATOR_MODEL_REVISION=abc\n"
        f"VISION=auto\nVISION_REPLICAS={sparks}\nMEDIA_CACHE_BYTES=512MiB\n"
        "PREFILL_ROWS=2048\nPREFILL_WAVES=2\nPREFILL_SPAN_ROWS=4096\n"
        "DECODE_GRAPH_BUCKETS=auto\nDECODE_ROWS=128\nDRAFT_POLICY=clamped\n"
        "EXL3_DECODE=auto\nEXL3_PREFILL=int8\n",
        extra_args=("--wip", "ling33-test"), extra_env={"STUB_PLAN_EXL3_DECODE": "int8|auto: int8"},
        encoder_plan={"placement_supported": True, "fits": True, "encoder_plan_hash": "ab" * 32,
                      "encoder": {"kind": {"kind": "spark", "rank": 0}, "replicas": list(range(1, sparks))}},
    )
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(line for line in lines if "serve-ling33 --snapshot" in line)
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(plan, "--spark-ranks") == str(sparks)
    assert _kv_flag(plan, "--attention-placement") == "layers"
    assert _kv_flag(plan, "--vision") == "auto"
    draft = _kv_flag(plan, "--drafter-snapshot")
    assert draft == _kv_flag(serve, "--draft") and draft.endswith("models--test--draft/snapshots/abc")
    assert _kv_flag(serve, "--vision") == "spark:0"
    assert len(_kv_flag(serve, "--vision-peers").split(",")) == sparks
    for flag, value in {"--vision-replicas": str(sparks), "--media-cache-bytes": "512MiB",
                        "--prefill-span-rows": "4096", "--decode-rows": "128"}.items():
        assert _kv_flag(serve, flag) == _kv_flag(plan, flag) == value, flag
    # Forward --decode-graph-buckets "on" once serve-ling33 declares it (#1398).
    assert _kv_flag(plan, "--decode-graph-buckets") == "auto"
    assert _kv_flag(serve, "--decode-graph-buckets") is None
    assert _kv_flag(serve, "--draft-policy") == "clamped"
    assert _kv_flag(plan, "--exl3-prefill") == "int8"
    assert "EXL3_DECODE=auto -> int8" in result.stderr
    assert "CUTEAFD_EXL3_DECODE=int8" in shlex.split(serve)
    assert "CUTEAFD_EXL3_PREFILL=int8" in shlex.split(serve)


# The programs of BMS pages take no row buckets, so auto is off with them.
@pytest.mark.parametrize("record", ["i4m", "i4m:i8"])
def test_ling33_auto_graphs_are_off_with_bms_pages(tmp_path, record):
    settings = {"coordinator_weight_budget_gib": {"value": 96, "provenance": "auto"},
                "mla_kv_cache": {"value": record, "provenance": "explicit"}}
    result = _ling33_launch(tmp_path, f"RTX_GPUS=2\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nMLA_KV_CACHE={record}\nDECODE_GRAPHS=auto\n",
                            deployment_overrides={"resolved_settings": settings})
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(line for line in lines if "serve-ling33 --snapshot" in line)
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    assert (_kv_flag(serve, "--decode-graphs"), _kv_flag(plan, "--decode-graphs")) == ("auto", "off")
    assert _kv_flag(serve, "--mla-kv-cache") == _kv_flag(plan, "--mla-kv-cache") == record


# The bucket key follows the graph mode that takes effect: unset is off, and auto is on with every KV format but BMS pages.
@pytest.mark.parametrize("graphs,buckets,serve_value,refusal", [
    ("", "on", None, "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"),
    ("", "off", "false", None),
    ("DECODE_GRAPHS=off\n", "on", None, "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"),
    ("DECODE_GRAPHS=auto\n", "on", "auto", None),
    ("DECODE_GRAPHS=auto\n", "auto", "auto", None),
    ("DECODE_GRAPHS=auto\n", "off", None, "ling33 records its decode graphs per row bucket"),
    ("DECODE_GRAPHS=on\n", "on", "true", None),
    ("DECODE_GRAPHS=on\n", "off", None, "ling33 records its decode graphs per row bucket"),
])
def test_ling33_graph_buckets_follow_the_effective_graph_mode(tmp_path, graphs, buckets, serve_value, refusal):
    result = _ling33_launch(
        tmp_path, f"RTX_GPUS=2\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nMLA_KV_CACHE=i8\n{graphs}DECODE_GRAPH_BUCKETS={buckets}\n")
    if refusal:
        assert result.returncode == 2 and refusal in result.stderr, result.stderr
        assert "serve-ling33 --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ling33 --snapshot" in line)
    assert (_kv_flag(serve, "--decode-graphs"), _kv_flag(serve, "--mla-kv-cache")) == (serve_value, "i8")
    assert "--decode-graph-buckets" not in serve


@pytest.mark.parametrize("setting,message", [
    ("SPECULATOR=mtp", "SPECULATOR=mtp does not apply to ling33"),
    ("SPECULATOR=dflash2", "SPECULATOR=dflash2 does not apply to ling33"),
    ("ATTENTION_PRECISION=fp8", "Ling-3.3 attention requires ATTENTION_PRECISION=bf16"),
    ("AUDIO=rtx", "ling33 has no bundled audio"),
    ("PREFIX_PARTIAL=on", "requires exact prefix frontiers"),
    ("PREFILL_WAVES=4", "PREFILL_WAVES must be 1 to 3"),
    ("ATTENTION_PLACEMENT=context", "context is not implemented"),
    ("RTX_GPUS=1\nATTENTION_PLACEMENT=layers", "ATTENTION_PLACEMENT=layers requires two RTX"),
    ("RTX_GPUS=2\nATTENTION_PLACEMENT=heads", "ATTENTION_PLACEMENT=heads is unsupported"),
    ("MLA_KV_CACHE=i4mr", "is not a ling33 KV cache format"),
    ("GQA_KV_CACHE=fp8", "GQA_KV_CACHE does not apply to ling33"),
    ("DRAFT_KV_CACHE=i4", "DRAFT_KV_CACHE=i4 is not a ling33 KV cache format"),
    ("DECODE_LANES=2", "Ling supports one decode lane"),
    ("EMBEDDING=host", "ling33 serves GPU token embeddings only"),
    ("CORE_VIEW=k8-compact", "CORE_VIEW=k8-compact is unsupported for ling33"),
    ("SPECULATOR_DEPTH=3", "unused configuration key: SPECULATOR_DEPTH"),
])
def test_ling33_refuses_unsupported_settings(tmp_path, setting, message):
    result = _ling33_launch(tmp_path, f"RTX_GPUS=1\nSPARK_COUNT=4\n{setting}\n", stage_ling33_dspark=True)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert "serve-ling33 --snapshot" not in result.stderr


ERGO_FIXTURE_CONFIG = {
    "model_type": "ergo",
    "architectures": ["ErgoForCausalLM"],
    "hidden_size": 8192,
    "num_hidden_layers": 64,
    "num_dense_blocks": 1,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 4096,
    "first_dense_intermediate_size": 32768,
    "moe_intermediate_size": 4096,
    "shared_intermediate_size": 8192,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "global_attention_every_n_layers": 4,
    "local_attention_window": 512,
    "max_position_embeddings": 1048576,
    "vocab_size": 262144,
    "quantization_config": {"quant_method": "mxfp4"},
}


ERGO_GATE_CARDS = json.loads((ROOT / "scripts/bench/kits/gate/matrix-ergo.json").read_text())["entries"]
ERGO_DSPARK_REVISION = "dd6ea892381880c614a3b6167efb37ebd6dc781f"
ERGO_DSPARK_CONFIG = {"architectures": ["DSparkDraftModel"], "projector_type": "dspark"}


def _ergo_launch(tmp_path: Path, keys: str, *, drafter: bool = True, **kwargs) -> subprocess.CompletedProcess[str]:
    """Ergo drafts by default (#530): stage the pinned Amazon-FMR/Ergo-dspark beside the target."""
    if drafter:
        _snapshot(tmp_path / "hf", "Amazon-FMR/Ergo-dspark", ERGO_DSPARK_CONFIG, ERGO_DSPARK_REVISION)
    return _family_launch_result(tmp_path, ERGO_FIXTURE_CONFIG, "test/ergo", keys, **kwargs)


@pytest.mark.parametrize("graphs,buckets,expect_err", [
    ("on", None, None),
    ("on", "on", None),
    ("off", "on", "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"),
])
def test_ergo_decode_graph_buckets_qualified_forwards_explicit_values(tmp_path, graphs, buckets, expect_err):
    # Ergo is qualified (#651): unset leaves serve-ergo's `auto` default, which buckets an
    # eligible launch; `on` reaches serve-ergo, where the shared resolver fails closed on
    # anything missing.
    keys = f"RTX_GPUS=2\nSPARK_COUNT=6\nDECODE_GRAPHS={graphs}\n"
    if buckets is not None:
        keys += f"DECODE_GRAPH_BUCKETS={buckets}\n"
    result = _ergo_launch(tmp_path, keys)
    if expect_err is not None:
        assert result.returncode == 2, result.stderr
        assert expect_err in result.stderr, result.stderr
        assert "serve-ergo --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ergo --snapshot" in line)
    if buckets is None:
        assert "--decode-graph-buckets" not in serve
    else:
        assert _kv_flag(serve, "--decode-graph-buckets") == buckets


@pytest.mark.parametrize("value", ["i8", "i6"])
def test_i8_and_i6_spark_replies_are_ergo_only(tmp_path, value):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    for key in ("SPARK_PREFILL_REPLY_FORMAT", "SPARK_DECODE_REPLY_FORMAT"):
        result = _family_launch_result(
            tmp_path / key, config, "test/mimo",
            f"SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n{key}={value}\n")
        assert result.returncode == 2 and "i8 or i6 is an Ergo reply format" in result.stderr, result.stderr
        assert "docker run" not in result.stderr


@pytest.mark.parametrize("prefill,decode", [(None, None), ("fp8", None), ("nvfp4", "fp8"), (None, "nvfp4"), ("i8", None),
    ("i6", "i6")])
def test_spark_reply_formats_reach_the_coordinator_and_every_spark_worker(tmp_path, prefill, decode):
    # An Ergo worker binds its partial kernels at start from this selection; a worker left on
    # the BF16 default refuses the coordinator's first compressed reply plan.
    keys = "RTX_GPUS=1\nSPARK_COUNT=6\n"
    expected = []
    for name, value in (("PREFILL", prefill), ("DECODE", decode)):
        if value is not None:
            keys += f"SPARK_{name}_REPLY_FORMAT={value}\n"
            expected.append(f"CUTEAFD_SPARK_{name}_REPLY_FORMAT={value}")
    result = _ergo_launch(tmp_path, keys)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    workers = [line for line in lines if "cuteafd expertd-native" in line]
    serve = next(line for line in lines if "serve-ergo --snapshot" in line)
    assert len(workers) == 6
    for launch in [serve, *workers]:
        assert [word for word in launch.replace("\\", "").split() if "_REPLY_FORMAT=" in word] == expected, launch


@pytest.mark.parametrize("transform", [None, "off", "mean"])
def test_spark_reply_transform_reaches_the_coordinator_and_every_spark_worker(tmp_path, transform):
    # mean reaches serve-ergo and every worker, which resolve it per phase against the checkpoint.
    keys = "RTX_GPUS=1\nSPARK_COUNT=6\n" + (f"SPARK_REPLY_TRANSFORM={transform}\n" if transform else "")
    result = _ergo_launch(tmp_path, keys)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    workers = [line for line in lines if "cuteafd expertd-native" in line]
    serve = next(line for line in lines if "serve-ergo --snapshot" in line)
    assert len(workers) == 6
    expected = [f"CUTEAFD_SPARK_REPLY_TRANSFORM={transform}"] if transform else []
    for launch in [serve, *workers]:
        assert [word for word in launch.replace("\\", "").split() if "_REPLY_TRANSFORM=" in word] == expected, launch


def test_spark_reply_transform_mean_is_ergo_only(tmp_path):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(tmp_path, config, "test/mimo",
        "SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\nSPARK_REPLY_TRANSFORM=mean\n")
    assert result.returncode == 2 and "applies to Ergo's per-expert partial replies" in result.stderr, result.stderr
    assert "docker run" not in result.stderr


@pytest.mark.parametrize("transform", ["svd", "on"])
def test_spark_reply_transform_refuses_svd_and_unknown_values_before_launch(tmp_path, transform):
    result = _ergo_launch(tmp_path, f"RTX_GPUS=1\nSPARK_COUNT=6\nSPARK_REPLY_TRANSFORM={transform}\n")
    assert result.returncode == 2, result.stderr
    message = "must be off, mean or svd" if transform == "on" else "reply-transform kernels are not bound"
    assert message in result.stderr, result.stderr
    assert "docker run" not in result.stderr


@pytest.mark.parametrize("key,value,plan_flag,serve,worker", [
    ("ERGO_SPARK_EXL3", "rank", "--ergo-spark-exl3", "CUTEAFD_ERGO_SPARK_EXL3=rank", True),
    ("ERGO_SPARK_EXL3", "grouped", "--ergo-spark-exl3", "CUTEAFD_ERGO_SPARK_EXL3=grouped", True),
    ("ERGO_EXPERT_INPUT", "bf16", "--ergo-expert-input", "CUTEAFD_ERGO_EXPERT_INPUT=bf16", True),
    ("ERGO_EXPERT_ACTIVATIONS", "a4", "--ergo-expert-activations", "CUTEAFD_ERGO_EXPERT_ACTIVATIONS=a4", True),
    ("DRAFT_KV_CACHE", "bf16", "--draft-kv-cache", "--draft-kv-cache bf16", False),
    ("DRAFT_KV_CACHE", "i8", "--draft-kv-cache", "--draft-kv-cache i8", False),
])
def test_ergo_memory_and_placement_keys_reach_the_deployment_plan(tmp_path, key, value, plan_flag, serve, worker):
    # The plan sizes and admits the launch, so it needs every key that changes the memory or
    # the backend of the server and the workers. It has no config fallback for these.
    result = _ergo_launch(tmp_path, f"RTX_GPUS=1\nSPARK_COUNT=6\n{key}={value}\n")
    assert result.returncode == 0, result.stderr
    lines = result.stderr.replace("\\", "").splitlines()
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(plan, plan_flag) == value
    assert serve in next(line for line in lines if "serve-ergo --snapshot" in line)
    workers = [line for line in lines if "cuteafd expertd-native" in line]
    assert len(workers) == 6 and all((serve in line) == worker for line in workers)


@pytest.mark.parametrize("speculator", ["dspark", "off"])
def test_ergo_plan_defaults_match_the_server(tmp_path, speculator):
    result = _ergo_launch(tmp_path, f"RTX_GPUS=1\nSPARK_COUNT=6\nSPECULATOR={speculator}\n")
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in lines if "serve-ergo --snapshot" in line)
    assert "--ergo-" not in plan and "CUTEAFD_ERGO_" not in serve
    draft_kv = "fp8" if speculator == "dspark" else None
    assert _kv_flag(plan, "--draft-kv-cache") == _kv_flag(serve, "--draft-kv-cache") == draft_kv


@pytest.mark.parametrize("rtx", [1, 2])
def test_ergo_decode_rows_128_forwards_and_refuses_above_128(tmp_path, rtx):
    if rtx == 1:
        auto = _ergo_launch(tmp_path / "auto", f"RTX_GPUS={rtx}\nSPARK_COUNT=6\nCONCURRENCY=16\n")
        assert auto.returncode == 0, auto.stderr
        auto_serve = next(line for line in auto.stderr.splitlines() if "serve-ergo --snapshot" in line)
        assert "--decode-rows" not in auto_serve

    wide = _ergo_launch(tmp_path / "wide", f"RTX_GPUS={rtx}\nSPARK_COUNT=6\nCONCURRENCY=16\nDECODE_ROWS=128\n")
    assert wide.returncode == 0, wide.stderr
    wide_serve = next(line for line in wide.stderr.splitlines() if "serve-ergo --snapshot" in line)
    wide_plan = next(line for line in wide.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    assert _kv_flag(wide_serve, "--decode-rows") == "128"
    assert _kv_flag(wide_plan, "--decode-rows") == "128"

    if rtx == 2:
        too_wide = _ergo_launch(tmp_path / "too_wide", f"RTX_GPUS={rtx}\nSPARK_COUNT=6\nCONCURRENCY=32\nDECODE_ROWS=256\n")
        assert too_wide.returncode != 0
        assert "ergo_*_m256" in too_wide.stderr
        assert "serve-ergo --snapshot" not in too_wide.stderr


@pytest.mark.parametrize("keys,serve_flags,refusal", [
    # TJ #210: unset and auto draft with the pinned dSpark (FP8 pages by default).
    # #598: the drafter body is FP8 unless SPECULATOR_FP8=off.
    ("", {"--draft-kv-cache": "fp8", "--draft-fp8": "true"}, None),
    ("SPECULATOR=auto\n", {"--draft-kv-cache": "fp8", "--draft-fp8": "true"}, None),
    ("SPECULATOR=off\nDRAFT_KV_CACHE=bf16\n", {}, None),
    ("SPECULATOR=dspark\n", {"--draft-kv-cache": "fp8", "--draft-fp8": "true"}, None),
    ("SPECULATOR=dspark\nSPECULATOR_FP8=auto\n", {"--draft-kv-cache": "fp8", "--draft-fp8": "true"}, None),
    ("SPECULATOR=dspark\nDRAFT_KV_CACHE=i8\nSPECULATOR_FP8=on\n",
     {"--draft-kv-cache": "i8", "--draft-fp8": "true"}, None),
    ("SPECULATOR=dspark\nDRAFT_KV_CACHE=bf16\nSPECULATOR_FP8=off\n", {"--draft-kv-cache": "bf16"}, None),
    ("SPECULATOR=dspark\nDRAFT_KV_CACHE=i4\n", {}, "DRAFT_KV_CACHE"),
    ("SPECULATOR=off\nDRAFT_KV_CACHE=i4\n", {}, "DRAFT_KV_CACHE"),
    ("SPECULATOR=dspark\nSPECULATOR_FP8=bogus\n", {}, "Ergo SPECULATOR_FP8 must be auto, on or off"),
    ("SPECULATOR=dflash2\n", {}, "SPECULATOR=dflash2 does not apply to ergo"),
])
@pytest.mark.parametrize("rtx", [1, 2])
def test_ergo_dspark_drafts_by_default_with_the_pinned_drafter(tmp_path, rtx, keys, serve_flags, refusal):
    """#530: ergo:dspark (the default) resolves Amazon-FMR/Ergo-dspark at its pinned revision,
    sends it to serve-ergo (--draft) and the plan (--drafter-snapshot), and forwards
    DRAFT_KV_CACHE and SPECULATOR_FP8 only while drafting; DRAFT_KV_CACHE is validated either way."""
    result = _ergo_launch(tmp_path, f"RTX_GPUS={rtx}\nSPARK_COUNT=6\n{keys}")
    if refusal is not None:
        assert result.returncode != 0, result.stderr
        assert refusal in result.stderr, result.stderr
        assert "serve-ergo --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-ergo --snapshot" in line)
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    drafting = bool(serve_flags)
    if drafting:
        assert _kv_flag(serve, "--draft").endswith(
            f"models--Amazon-FMR--Ergo-dspark/snapshots/{ERGO_DSPARK_REVISION}"), serve
        assert _kv_flag(plan, "--drafter-snapshot") == _kv_flag(serve, "--draft")
    else:
        assert _kv_flag(serve, "--draft") is None and _kv_flag(plan, "--drafter-snapshot") is None
    for flag in ("--draft-kv-cache", "--draft-fp8"):
        if flag in serve_flags:
            assert _kv_flag(serve, flag) == serve_flags[flag], serve
        else:
            assert flag not in serve, serve
    if "DRAFT_KV_CACHE" in keys and not drafting:
        assert "DRAFT_KV_CACHE=bf16 is ignored with SPECULATOR=off" in result.stderr


@pytest.mark.parametrize("keys", ["", "SPECULATOR=auto\n", "SPECULATOR=dspark\n"])
def test_ergo_missing_default_drafter_refuses_before_launch(tmp_path, keys):
    """#530: the default drafter is required; a missing checkpoint names its download, never
    serving without speculation. SPECULATOR=off still launches without it."""
    result = _ergo_launch(tmp_path, f"RTX_GPUS=1\nSPARK_COUNT=6\n{keys}", drafter=False)
    assert result.returncode != 0, result.stderr
    assert ("hf download Amazon-FMR/Ergo-dspark --revision dd6ea892381880c614a3b6167efb37ebd6dc781f"
            in result.stderr), result.stderr
    assert "serve-ergo --snapshot" not in result.stderr
    off = _ergo_launch(tmp_path / "off", "RTX_GPUS=1\nSPARK_COUNT=6\nSPECULATOR=off\n", drafter=False)
    assert off.returncode == 0, off.stderr
    serve = next(line for line in off.stderr.splitlines() if "serve-ergo --snapshot" in line)
    assert _kv_flag(serve, "--draft") is None


def _qwen4_moe_config() -> dict:
    return json.loads((ROOT / "rust/crates/cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json").read_text())


@pytest.mark.parametrize("selected", [False, True])
def test_family_hub_probes_use_only_fixture_paths(tmp_path: Path, monkeypatch, selected: bool) -> None:
    (tmp_path / "outside/hf-home").mkdir(parents=True)
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "outside"))
    launch = tmp_path / "launch"
    launch.mkdir()
    # Trap the first namespace lookup even on hosts without a mounted SparkNest,
    # where a leaked probe could otherwise still produce the expected site bind.
    guard = tmp_path / "readlink"
    guard.write_text("#!/usr/bin/env bash\n"
                     f'[[ "${{@: -1}}" != /mnt/sparknest && "${{@: -1}}" != {shlex.quote(str(tmp_path / "outside"))} ]] || exit 1\n'
                     f'exec {shlex.quote(shutil.which("readlink"))} "$@"\n')
    guard.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    settings = {"CUTEAFD_NAMESPACE_ROOT": str(_namespace(launch))} if selected else {}
    result = _family_launch_result(launch, GLMF_CONFIG, "test/glmf", _GLMF_SPARKS.format(1),
                                   extra_env=settings)
    assert result.returncode == 0, result.stderr
    mount = launch / "sparknest" if selected else launch / "hf/hub"
    assert f"{mount}:{mount}:ro" in result.stderr


@pytest.mark.parametrize("mode,gpu", [("rtx:0", 0), ("rtx:1", 1), ("rtx", 1), ("auto", 1)])
def test_v41_resolved_vision_gpu_reaches_coordinator(tmp_path: Path, mode: str, gpu: int) -> None:
    result = _family_launch_result(
        tmp_path, {"model_type": "deepseek_v41"}, "deepseek-ai/DeepSeek-V4.1-Flash",
        f"RTX_GPUS=2\nCOORDINATOR_GPUS=0,1\nSPARK_COUNT=2\nVISION={mode}\n",
        physical_gpus=(0, 1), extra_args=("--wip", "v41-vision-test"),
        encoder_plan={"encoder": {"kind": {"kind": "rtx", "gpu": gpu}, "replicas": []}},
    )
    assert result.returncode == 0, result.stderr
    plan = shlex.split(next(line for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line))
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-native " in line))
    assert plan[plan.index("--vision") + 1] == mode
    assert serve[serve.index("--vision") + 1] == f"rtx:{gpu}"
    assert "--vision-peers" not in serve


def test_v41_reuses_the_bounded_snapshot_resolution(tmp_path: Path) -> None:
    """#692: the V4.1 planner and coordinator get the snapshot release_hub_mounts resolved under its
    bound; nothing resolves it again outside a timeout, so a mount that stops answering fails fast."""
    model = "deepseek-ai/DeepSeek-V4.1-Flash"
    keys = "SPARK_COUNT=2\nVISION=off\n"
    result = _family_launch_result(tmp_path / "ok", {"model_type": "deepseek_v41"}, model, keys,
                                   extra_args=("--wip", "v41-snapshot-test"))
    assert result.returncode == 0, result.stderr
    plan = shlex.split(next(line for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line))
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-native " in line))
    resolved = serve[serve.index("--snapshot") + 1]
    assert resolved == plan[plan.index("plan") + 1] and Path(resolved) == Path(resolved).resolve()
    assert resolved.endswith("/snapshots/" + "a" * 40)
    tools = tmp_path / "hang-tools"
    tools.mkdir()
    (tools / "readlink").write_text("#!/usr/bin/env bash\n"
                                    f'[[ "$*" != *"/snapshots/{"a" * 40}"* ]] || exec sleep 600\n'
                                    f'exec {shutil.which("readlink")} "$@"\n')
    (tools / "readlink").chmod(0o755)
    hung = _family_launch_result(tmp_path / "hung", {"model_type": "deepseek_v41"}, model, keys,
                                 extra_args=("--wip", "v41-snapshot-test"), launch_timeout=60,
                                 extra_env={"PATH": f"{tools}:{tmp_path / 'hung' / 'bin'}:{os.environ['PATH']}",
                                            "CUTEAFD_NEST_CHECK_SECONDS": "1"})
    assert hung.returncode == 2, hung.stderr
    assert "did not answer in time (SparkNest mount)" in hung.stderr
    assert not any(" plan " in line and "--deployment" in line for line in hung.stderr.splitlines())


def test_revision_discovery_is_bounded(tmp_path: Path) -> None:
    """#692: with MODEL_REVISION empty the launcher reads the cache's refs/main under the SparkNest
    deadline, so a mount that stalls there names the mount instead of hanging the launch."""
    tools = tmp_path / "hang-tools"
    tools.mkdir()
    # The revision helper reading refs/main never returns (a stalled mount).
    (tools / "python3").write_text("#!/usr/bin/env bash\n"
                                   '[[ "$*" != *"--resolve-revision"* ]] || exec sleep 600\n'
                                   f'exec {shutil.which("python3")} "$@"\n')
    (tools / "python3").chmod(0o755)
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", _GLMF_SPARKS.format(1), launch_timeout=60,
                                   extra_env={"PATH": f"{tools}:{tmp_path / 'bin'}:{os.environ['PATH']}",
                                              "CUTEAFD_NEST_CHECK_SECONDS": "1"})
    assert result.returncode in (1, 2), result.stderr
    assert "resolving the revision of test/glmf" in result.stderr and "did not answer in time" in result.stderr
    assert not any("cuteafd plan" in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("mode", ["auto", "local", "spark"])
def test_v41_validates_and_forwards_host_cache_placement(tmp_path: Path, mode: str) -> None:
    """Review #1301 I3 + Item #570 PR 1a: launch_deepseek_v41 forwards HOST_CACHE_PLACEMENT to both plan and serve."""
    result = _family_launch_result(
        tmp_path,
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        f"SPARK_COUNT=2\nVISION=off\nHOST_CACHE_PLACEMENT={mode}\n",
        extra_args=("--wip", "v41-hc-test"),
    )
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-native " in line)
    for command in (plan, serve):
        if mode == "auto":
            assert "--host-cache-placement" not in command, command
        else:
            assert f"--host-cache-placement {mode}" in command, command


@pytest.mark.parametrize("mode", ["auto", "local", "spark"])
def test_v41_validates_and_forwards_engram_placement_to_plan_and_serve(tmp_path: Path, mode: str) -> None:
    """Item #570 PR 1a: launch_deepseek_v41 forwards ENGRAM_PLACEMENT to both cuteafd plan and serve-native."""
    result = _family_launch_result(
        tmp_path,
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        f"SPARK_COUNT=2\nVISION=off\nENGRAM_PLACEMENT={mode}\n",
        extra_args=("--wip", "v41-engram-test"),
    )
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-native " in line)
    for command in (plan, serve):
        if mode == "auto":
            assert "--engram-placement" not in command, command
        else:
            assert f"--engram-placement {mode}" in command, command


V41_EXL3_CONFIG = {"model_type": "deepseek_v41", "quantization_config": {"quant_method": "exl3"}}
V41_ENGRAM = ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "8108c1f477ea07125394e8be834696f6f9b13cfe")


HY4F_FITQ_CONFIG = {"model_type": "hy_v4_flash", "num_hidden_layers": 42, "mlp_layer_types": ["dense"] + ["sparse"] * 41,
                    "quantization_config": {"quant_method": "fitq"}}
HY4F_ENGRAM = ("wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC", "cc72179113573d751ed3245e3e58d3640694378d")
HY4F_KEYS = "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"


def test_hy4_flash_engram_default_is_the_daemons() -> None:
    settings = (ROOT / "rust/crates/cuteafd-core/src/launch_settings.rs").read_text()
    common = (ROOT / "scripts/lib/release-common.sh").read_text()
    for (rust, shell), value in zip((("HY4_FLASH_ENGRAM", "HY4_FLASH_ENGRAM_MODEL"),
                                     ("HY4_FLASH_ENGRAM_REVISION", "HY4_FLASH_ENGRAM_MODEL_REVISION")), HY4F_ENGRAM):
        assert f'pub const {rust}: &str = "{value}";' in settings
        assert f"\n{shell}={value}\n" in common


@pytest.mark.parametrize("keys, source", [
    ("", HY4F_ENGRAM),
    (f"ENGRAM_MODEL_REVISION={'c' * 40}\n", (HY4F_ENGRAM[0], "c" * 40)),
    ("ENGRAM_MODEL_ID=test/engram\n", ("test/engram", "d" * 40)),
])
def test_hy4_flash_fitq_plans_and_serves_one_engram_source(tmp_path: Path, keys: str, source: tuple[str, str]) -> None:
    """#1158: a FITQ 2.0 package takes FP8 tables and its vision tower from one snapshot, resolved once."""
    _snapshot(tmp_path / "hf", source[0], {"model_type": "hy_v4_flash"}, source[1])
    result = _family_launch_result(tmp_path, HY4F_FITQ_CONFIG, "test/hy4f-fitq", HY4F_KEYS + keys)
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan " in line and "--resolve-settings-only" not in line)
    serve = shlex.join(_coordinator_launches(result.stderr)[0])
    snapshot = tmp_path / "hf" / "hub" / f"models--{source[0].replace('/', '--')}" / "snapshots" / source[1]
    assert {_kv_flag(line, "--engram-snapshot") for line in (plan, serve)} == {str(snapshot.resolve())}
    assert f"Engram tables: {source[0]}@{source[1]}" in result.stdout


def test_hy4_flash_can_turn_the_shared_start_snapshot_off(tmp_path: Path) -> None:
    """#1298: unset leaves the server's default (on); 0 reaches it."""
    own = {"engram_fp8": {"format": "fp8"}}
    for name, key, passed in (("unset", "", None), ("off", "PREFIX_POINT_BOUNDARIES=0\n", "0")):
        result = _family_launch_result(tmp_path / name, HY4F_FITQ_CONFIG, "test/hy41f-fitq", HY4F_KEYS + key, addendum=own)
        assert result.returncode == 0, result.stderr
        assert _kv_flag(shlex.join(_coordinator_launches(result.stderr)[0]), "--prefix-point-boundaries") == passed


def test_servers_and_launcher_agree_where_the_shared_start_is_on_by_default() -> None:
    """#1389: a server started without the launcher must not turn it on for a family that has not run it on hardware."""
    import re

    on = {path.parts[path.parts.index("families") + 1] for path in (ROOT / "rust/crates").glob("cuteafd-family-*/src/families/*/**/*.rs")
          if re.search(r"fn shared_start_by_default\(&self\) -> bool \{ true \}|MessageStarts::load\([^;]*, true\)\?\s*(?:;|\})", path.read_text())}
    assert on == {"ernie55_flash", "glm5", "glm54", "glm5_flash", "hy4_flash", "kimi_k3", "mimo_v2", "muse_glimmer", "nemochonk", "qwen3_5", "qwen4", "step5"}
    points = subprocess.run(["bash", "-c", 'source "$1"; for family in "${@:2}"; do family_prefix_points "$family"; done', "_",
                             str(ROOT / "scripts/lib/family-keys.sh"), *sorted(on - {"qwen4"}), "qwen4_moe"], capture_output=True, text=True, check=True)
    # Dense Qwen asks for one more point, which includes this one. Of the two in qwen4's server only the MoE has it.
    assert points.stdout.split() == [*["auto"] * 9, "1", "auto", "auto"]
    more = {path.parent.name: found[1] for path in (ROOT / "rust/crates").glob("cuteafd-family-*/src/families/*/*.rs")
            if (found := re.search(r"fn boundaries_by_default\(&self\) -> usize \{ (\d+) \}", path.read_text()))}
    assert more == {"glm54": "1"}, "GLM-5.4's server adds one message boundary by itself"



# None is the server's own default, which takes the snapshot in front of the first user message.
@pytest.mark.parametrize("config, keys, default", [
    pytest.param(GLMF_FITQ_CONFIG, EXL3_PREFILL_KEYS, None, id="glm5_flash"),
    pytest.param({"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}, EXL3_PREFILL_KEYS,
                 None, id="mimo_v2"),
    pytest.param({"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, EXL3_PREFILL_KEYS,
                 None, id="glm5"),
])
def test_the_shared_start_snapshot_can_be_switched(tmp_path: Path, config: dict, keys: str, default: str | None) -> None:
    """#1304, #1389: `0` turns it off, `auto` on, unset is the family's default."""
    for name, key, passed in (("unset", "", default), ("off", "PREFIX_POINT_BOUNDARIES=0\n", "0"),
                              ("on", "PREFIX_POINT_BOUNDARIES=auto\n", "auto")):
        result = _family_launch_result(tmp_path / name, config, "test/shared-start", keys + key)
        assert result.returncode == 0, result.stderr
        assert _kv_flag(shlex.join(_coordinator_launches(result.stderr)[0]), "--prefix-point-boundaries") == passed


@pytest.mark.parametrize("launch", [
    pytest.param(lambda path, extra: _family_launch_result(
        path, _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
        QWEN_MOE_1RTX_ONE_SPARK + "VISION=off\nSPECULATOR=off\n" + extra, physical_gpus=(0,)), id="qwen4_moe"),
    pytest.param(lambda path, extra: _family_launch_result(
        path, json.loads((ROOT / "rust/crates/cuteafd-loader-muse-glimmer/tests/4bc2b405-config.json").read_text()), "meta-models/Muse-Glimmer-1.5-30B",
        "SPARK_COUNT=0\nSPECULATOR=off\nVISION=off\n" + extra), id="muse_glimmer"),
    pytest.param(lambda path, extra: _nemochonk_launch(path, extra), id="nemochonk"),
    pytest.param(lambda path, extra: _family_launch_result(
        path, json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text()), "test/ernie",
        "RTX_GPUS=1\nSPARK_COUNT=1\nSPECULATOR=off\nADDR=127.0.0.1:8000\n" + extra), id="ernie55_flash"),
    pytest.param(lambda path, extra: _family_launch_result(
        path, {"model_type": "step5_vl", "text_config": {
            "model_type": "step5", "num_hidden_layers": 92, "moe_layer_list": list(range(3, 91))}}, "test/step5",
        "RTX_GPUS=1\nSPECULATOR=off\n" + extra), id="step5"),
    pytest.param(lambda path, extra: _kimi_card_launch(path, "kimi-k3-bf16-max", extra), id="kimi_k3"),
])
def test_the_shared_start_snapshot_is_on_unless_turned_off(tmp_path: Path, launch) -> None:
    """#1389: unset leaves it to the server, whose default is on."""
    for name, key, passed in (("unset", "", None), ("off", "PREFIX_POINT_BOUNDARIES=0\n", "0")):
        result = launch(tmp_path / name, key)
        assert result.returncode == 0, result.stderr
        assert _kv_flag(shlex.join(_coordinator_launches(result.stderr)[0]), "--prefix-point-boundaries") == passed


@pytest.mark.parametrize("launch", [
    pytest.param(lambda path, extra: _family_launch_result(
        path, {"model_type": "muse_spark", "num_hidden_layers": 2, "mlp_layer_types": ["sparse"] * 2}, "test/muse",
        "RTX_GPUS=2\nSPARK_COUNT=4\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + extra), id="muse_spark"),
    pytest.param(lambda path, extra: _family_launch_result(
        path, json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/inkling2/fixtures/config.json").read_text()), "test/inkling2",
        "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + extra), id="inkling2"),
    pytest.param(lambda path, extra: _family_launch_result(
        path, {"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 24}}, "thinkingmachines/Inkling-2-Mini",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + extra), id="inkling2_mini"),
    pytest.param(lambda path, extra: _family_launch_result(
        path, {"model_type": "minimax_m3_vl", "text_config": {"num_hidden_layers": 2, "moe_layer_freq": [0, 1]}}, "MiniMaxAI/MiniMax-M3.1-Flash",
        "SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\n" + extra), id="minimax_m3"),
    pytest.param(lambda path, extra: _family_launch_result(
        path, LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n" + extra), id="lfm3"),
    pytest.param(lambda path, extra: _family_launch_result(path, _KV_LANES["hy4"][0], _KV_LANES["hy4"][1], _KV_LANES["hy4"][2] + extra), id="hy4"),
    pytest.param(lambda path, extra: _family_launch_result(
        path, {"model_type": "deepseek_v4"}, "test/dsv4",
        "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\nAUDIO=off\n" + extra), id="deepseek_v4"),
    pytest.param(lambda path, extra: _family_launch_result(
        path, {"model_type": "deepseek_v41"}, "deepseek-ai/DeepSeek-V4.1-Flash",
        "SPARK_COUNT=4\nVISION=off\n" + extra, extra_args=("--wip", "marks")), id="deepseek_v41"),
    pytest.param(lambda path, extra: _ergo_launch(path, "RTX_GPUS=1\nSPARK_COUNT=2\n" + extra), id="ergo"),
    pytest.param(lambda path, extra: _ling33_launch(path, "RTX_GPUS=1\nSPECULATOR=off\nVISION=off\n" + extra), id="ling33"),
])
def test_the_shared_start_snapshot_waits_for_a_hardware_run(tmp_path: Path, launch) -> None:
    """#1389: off unless PREFIX_POINT_BOUNDARIES=auto asks for it."""
    for name, key, passed in (("unset", "", "0"), ("on", "PREFIX_POINT_BOUNDARIES=auto\n", "auto")):
        result = launch(tmp_path / name, key)
        assert result.returncode == 0, result.stderr
        assert _kv_flag(shlex.join(_coordinator_launches(result.stderr)[0]), "--prefix-point-boundaries") == passed


def test_deepseek_v41_prefix_point_boundaries_modes_and_rejection(tmp_path: Path) -> None:
    """#1506: V4.1 defaults to 0, forwards auto/0/N, and refuses invalid values before stopping anything."""
    for name, key, passed in (
        ("unset", "", "0"),
        ("off", "PREFIX_POINT_BOUNDARIES=0\n", "0"),
        ("auto", "PREFIX_POINT_BOUNDARIES=auto\n", "auto"),
        ("one", "PREFIX_POINT_BOUNDARIES=1\n", "1"),
        ("two", "PREFIX_POINT_BOUNDARIES=2\n", "2"),
    ):
        result = _family_launch_result(
            tmp_path / name,
            {"model_type": "deepseek_v41"},
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "SPARK_COUNT=4\nVISION=off\n" + key,
            extra_args=("--wip", "marks"),
        )
        assert result.returncode == 0, result.stderr
        assert _kv_flag(shlex.join(_coordinator_launches(result.stderr)[0]), "--prefix-point-boundaries") == passed

    for bad in ("on", "-1", "foo"):
        result = _family_launch_result(
            tmp_path / f"bad-{bad}",
            {"model_type": "deepseek_v41"},
            "deepseek-ai/DeepSeek-V4.1-Flash",
            f"SPARK_COUNT=4\nVISION=off\nPREFIX_POINT_BOUNDARIES={bad}\n",
            extra_args=("--wip", "marks"),
        )
        assert result.returncode == 2, (bad, result.returncode, result.stderr)
        assert "PREFIX_POINT_BOUNDARIES must be auto or a non-negative integer" in result.stderr


# One plain launch of every family: those of the two tests above, and the rest.
MARK_LAUNCHES = {param.id: param.values[0] for test in (test_the_shared_start_snapshot_is_on_unless_turned_off,
                                                        test_the_shared_start_snapshot_waits_for_a_hardware_run)
                 for param in test.pytestmark[0].args[1]} | {
    "glm5_flash": lambda path, extra: _family_launch_result(path, GLMF_FITQ_CONFIG, "test/glmf", EXL3_PREFILL_KEYS + extra),
    "mimo_v2": lambda path, extra: _family_launch_result(path, SPLIT_CONFIGS["mimo_flash"], "test/mimo", EXL3_PREFILL_KEYS + extra),
    "glm5": lambda path, extra: _family_launch_result(path, _kv_kind_config("glm5"), "test/glm5", EXL3_PREFILL_KEYS + extra),
    "mistral_large4": lambda path, extra: _family_launch_result(path, ML4_CONFIG, "test/ml4", EXL3_PREFILL_KEYS + extra),
    "glm54": lambda path, extra: _glm54_launch(path, "RTX_GPUS=1\nSPARK_COUNT=2\nVISION=off\n" + extra)[0],
    "qwen4": lambda path, extra: _family_launch_result(path, SPLIT_CONFIGS["qwen4"], "test/qwen4", EXL3_PREFILL_KEYS + extra),
    "qwen3_5": lambda path, extra: _family_launch_result(
        path, DENSE_CONFIG, "Qwen/Qwen3.5-9B", "RTX_GPUS=1\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\n" + extra, extra_args=("--wip", "marks"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0}),
    "hy4_flash": lambda path, extra: _kv_lane_launch(path, "hy4_flash", extra),
}


def test_every_family_with_a_prefix_cache_has_a_mark_budget_launch() -> None:
    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    families = re.search(r"^case \$family in\n  ([a-z0-9_|]+)\)\n    # DeepSeek V4.1 validates", launcher, re.M)[1].split("|")
    assert set(MARK_LAUNCHES) == {*families, "mistral_large4", "deepseek_v41"}, "Mistral Large 4 is a glm5 launch"


@pytest.mark.parametrize("family", sorted(MARK_LAUNCHES))
def test_plan_and_server_get_the_same_mark_budget(tmp_path: Path, family: str) -> None:
    """#1633: a set PREFIX_CACHE_MARK_MIB, 0 included, reaches both as it is. Without one the plan is asked without, and
    the server gets what the plan made of it. A V4.1 plan never raises it, so that launch passes nothing on."""
    for name, key, planned, passed in (
            ("default", "PREFIX_CACHE_MARK_MIB=2048\n", "4629|auto", ["2048"]), ("none", "PREFIX_CACHE_MARK_MIB=0\n", "4629|auto", ["0"]),
            ("raised", "", "4629|auto: 82 prefix marks instead of 36", [] if family == "deepseek_v41" else ["4629"]), ("unset", "", "", [])):
        with pytest.MonkeyPatch.context() as patch:
            launch = _family_launch_result
            patch.setitem(globals(), "_family_launch_result", lambda *args, **more: launch(
                *args, **{**more, "extra_env": {**(more.get("extra_env") or {}), "STUB_PLAN_MARK_MIB": planned}}))
            result = MARK_LAUNCHES[family](tmp_path / name, key)
        assert result.returncode == 0, (name, result.stderr)
        serve, = _coordinator_launches(result.stderr)
        assert [serve[i + 1] for i, word in enumerate(serve) if word == "--prefix-cache-mark-mib"] == passed, name
        plans = _deployment_plans(result)
        assert plans
        for plan in plans:
            asked = [plan[i + 1] for i, word in enumerate(plan) if word == "--prefix-cache-mark-mib"]
            assert asked == (passed if key else []), (name, plan)
        line = "PREFIX_CACHE_MARK_MIB=auto -> 4629 (auto: 82 prefix marks instead of 36)"
        assert (line in result.stderr) == (name == "raised" and family != "deepseek_v41"), (name, result.stderr)


@pytest.mark.parametrize("family", sorted(MARK_LAUNCHES))
def test_the_server_gets_only_a_set_entry_count(tmp_path: Path, family: str) -> None:
    """#1637: the plan sizes marks for the automatic number. The server is told only a set one, 0 included, so that it can
    keep more snapshots in a large pool. DeepSeek V4.1 plans card memory per entry and always gets the number."""
    for name, key, planned, passed in (("unset", "", "40", []), ("auto", "PREFIX_CACHE_ENTRIES=auto\n", "40", []),
                                       ("set", "PREFIX_CACHE_ENTRIES=12\n", "12", ["12"]), ("off", "PREFIX_CACHE_ENTRIES=0\n", "0", ["0"])):
        result = MARK_LAUNCHES[family](tmp_path / name, "CONCURRENCY=32\n" + key)
        assert result.returncode == 0, (name, result.stderr)
        serve, = _coordinator_launches(result.stderr)
        told = [serve[i + 1] for i, word in enumerate(serve) if word == "--prefix-cache-entries"]
        assert told == ([planned] if family == "deepseek_v41" else passed), name
        asked = [plan[i + 1] for plan in _deployment_plans(result) for i, word in enumerate(plan) if word == "--prefix-cache-entries"]
        assert set(asked) <= {planned}, (name, asked)


def test_every_prefix_cache_takes_its_limit_from_the_layout() -> None:
    """#1637: `PrefixArgs::table_entries`, not the number that sizes the marks. DeepSeek V4.1 reserves card memory per entry."""
    direct = re.compile(r"PrefixConfig\s*\{\s*entries(?:,|:\s*\w+(?:\.\w+)*\.prefix_cache_entries\b)")
    found = {path.parts[path.parts.index("families") + 1] for path in (ROOT / "rust/crates").glob("cuteafd-family-*/src/families/**/*.rs")
             if direct.search(path.read_text().split("#[cfg(test)]\nmod ")[0])}
    assert found == {"deepseek_v41"}


@pytest.mark.parametrize("family", ["nemochonk", "deepseek_v41"])
def test_a_mark_budget_that_is_no_number_is_refused_before_anything_stops(tmp_path: Path, family: str) -> None:
    result = MARK_LAUNCHES[family](tmp_path, "PREFIX_CACHE_MARK_MIB=auto\n")
    assert result.returncode != 0 and "PREFIX_CACHE_MARK_MIB must be a number of MiB" in result.stderr, result.stderr
    assert not _deployment_plans(result) and not _coordinator_launches(result.stderr)
    _nothing_stopped(result)


def test_hy4_flash_fitq_with_its_own_fp8_tables_starts_without_a_second_checkpoint(tmp_path: Path) -> None:
    """#1237: nothing else is downloaded, and naming another source is an error."""
    own = {"engram_fp8": {"format": "fp8"}}
    result = _family_launch_result(tmp_path / "own", HY4F_FITQ_CONFIG, "test/hy41f-fitq", HY4F_KEYS, addendum=own)
    assert result.returncode == 0, result.stderr
    assert "--engram-snapshot" not in result.stderr and "Engram tables:" not in result.stdout
    for name, key, error in (("named", "ENGRAM_MODEL_ID=test/engram\n", "has its own Engram tables; unset ENGRAM_MODEL_ID"),
                             ("spark", "ENGRAM_PLACEMENT=spark\n", "with its own FP8 Engram tables: it has not been tested")):
        result = _family_launch_result(tmp_path / name, HY4F_FITQ_CONFIG, "test/hy41f-fitq", HY4F_KEYS + key, addendum=own)
        assert result.returncode != 0 and error in result.stderr, result.stderr


@pytest.mark.parametrize("quant", ["fitq", "exl3"])
def test_hy4_flash_trained_on_bf16_rows_starts_with_its_own_tables(tmp_path: Path, quant: str) -> None:
    """#1237: engram_fp8_embedding decides, with or without FP8 tables beside the model's own."""
    text = {key: HY4F_FITQ_CONFIG[key] for key in ("num_hidden_layers", "mlp_layer_types")} | {"engram_fp8_embedding": False}
    config = {"model_type": "hy_v4_flash", "text_config": text, "quantization_config": {"quant_method": quant}}
    result = _family_launch_result(tmp_path / "own", config, "test/hy41f", HY4F_KEYS)
    assert result.returncode == 0, result.stderr
    assert "--engram-snapshot" not in result.stderr and "Engram tables:" not in result.stdout
    for name, key, error in (("named", "ENGRAM_MODEL_ID=test/engram\n", "has its own Engram tables; unset ENGRAM_MODEL_ID"),
                             ("spark", "ENGRAM_PLACEMENT=spark\n", "ENGRAM_PLACEMENT=spark is unsupported for BF16 Engram tables")):
        result = _family_launch_result(tmp_path / name, config, "test/hy41f", HY4F_KEYS + key)
        assert result.returncode != 0 and error in result.stderr, result.stderr


@pytest.mark.parametrize("addendum", [{"source": {}}, {"source": {}, "engram_fp8": None}])
def test_hy4_flash_fitq_that_lists_no_fp8_tables_takes_them_from_the_second_checkpoint(tmp_path: Path, addendum: dict) -> None:
    """The published Hy4-flash package has such an addendum; null counts as absent, as in the engine."""
    result = _family_launch_result(tmp_path / "default", HY4F_FITQ_CONFIG, "test/hy4f-fitq", HY4F_KEYS, addendum=addendum)
    assert result.returncode != 0 and f"come from {HY4F_ENGRAM[0]}@{HY4F_ENGRAM[1]}, which is missing" in result.stderr, result.stderr
    _snapshot(tmp_path / "named" / "hf", "test/engram", {"model_type": "hy_v4_flash"}, "d" * 40)
    result = _family_launch_result(tmp_path / "named", HY4F_FITQ_CONFIG, "test/hy4f-fitq",
                                   HY4F_KEYS + "ENGRAM_MODEL_ID=test/engram\n", addendum=addendum)
    assert result.returncode == 0 and f"Engram tables: test/engram@{'d' * 40}" in result.stdout, result.stderr


@pytest.mark.parametrize("config, keys, error", [
    (HY4F_FITQ_CONFIG, "", f"come from {HY4F_ENGRAM[0]}@{HY4F_ENGRAM[1]}, which is missing: download it (nest hf download "
                           f"{HY4F_ENGRAM[0]} --revision {HY4F_ENGRAM[1]}) or set ENGRAM_MODEL_ID"),
    (HY4F_FITQ_CONFIG, "ENGRAM_PLACEMENT=spark\n", "ENGRAM_PLACEMENT=spark is unsupported for a Hy4-flash FITQ 2.0 checkpoint"),
    ({**HY4F_FITQ_CONFIG, "quantization_config": {"quant_method": "exl3"}}, "ENGRAM_MODEL_ID=test/engram\n",
     "has its own Engram tables; unset ENGRAM_MODEL_ID"),
])
def test_hy4_flash_refuses_an_unusable_engram_source_before_planning(tmp_path: Path, config: dict, keys: str, error: str) -> None:
    result = _family_launch_result(tmp_path, config, "test/hy4f-fitq", HY4F_KEYS + keys)
    assert result.returncode != 0 and error in result.stderr, result.stderr
    assert not any("cuteafd plan " in line and "--resolve-settings-only" not in line for line in result.stderr.splitlines())


def test_hy4_flash_keeps_the_requested_vision_when_the_plan_finds_no_tower(tmp_path: Path) -> None:
    """Off after an Auto request may mean a source without a tower; the daemon then names ENGRAM_MODEL_ID to image requests."""
    _snapshot(tmp_path / "hf", HY4F_ENGRAM[0], {"model_type": "hy_v4_flash"}, HY4F_ENGRAM[1])
    plan = {"placement_supported": True, "fits": True, "max_image_tokens": 1024, "encoder_plan_hash": "ab" * 32, "encoder": None}
    config = {**HY4F_FITQ_CONFIG, "vision_config": {"model_type": "hy_v4_flash"}}
    result = _family_launch_result(tmp_path, config, "test/hy4f-fitq", HY4F_KEYS.replace("VISION=off", "VISION=auto"), encoder_plan=plan)
    assert result.returncode == 0, result.stderr
    serve = shlex.join(_coordinator_launches(result.stderr)[0])
    assert (_kv_flag(serve, "--vision"), _kv_flag(serve, "--requested-vision")) == ("off", "auto")


@pytest.mark.parametrize("constant", ["SPARK_ENGRAM_UNSUPPORTED", "SPARK_ENGRAM_BF16_UNSUPPORTED"])
def test_hy4_flash_spark_engram_refusal_is_the_loaders(constant: str) -> None:
    loader = (ROOT / "rust/crates/cuteafd-loader-hy4/src/families/hy4_flash/second_source.rs").read_text()
    text = loader.split(f"{constant}: &str = \"", 1)[1].split("\";", 1)[0]
    refusal = "".join(line.lstrip() for line in text.replace("\\\n", "\n").splitlines())
    assert refusal in (ROOT / "scripts/launch/run-family.sh").read_text()


def test_v41_engram_default_is_the_daemons() -> None:
    settings = (ROOT / "rust/crates/cuteafd-core/src/launch_settings.rs").read_text()
    common = (ROOT / "scripts/lib/release-common.sh").read_text()
    for (rust, shell), value in zip((("V41_ENGRAM", "V41_ENGRAM_MODEL"),
                                     ("V41_ENGRAM_REVISION", "V41_ENGRAM_MODEL_REVISION")), V41_ENGRAM):
        assert f'pub const {rust}: &str = "{value}";' in settings
        assert f"\n{shell}={value}\n" in common


@pytest.mark.parametrize("keys, source", [
    ("", V41_ENGRAM),
    (f"ENGRAM_MODEL_ID={V41_ENGRAM[0]}\n", V41_ENGRAM),
    (f"ENGRAM_MODEL_REVISION={'c' * 40}\n", (V41_ENGRAM[0], "c" * 40)),
    ("ENGRAM_MODEL_ID=test/engram\n", ("test/engram", "d" * 40)),
    (f"ENGRAM_MODEL_ID=test/engram\nENGRAM_MODEL_REVISION={'d' * 40}\n", ("test/engram", "d" * 40)),
])
def test_v41_exl3_plans_and_serves_one_engram_source(tmp_path: Path, keys: str, source: tuple[str, str]) -> None:
    """#887: an EXL3 checkpoint takes its Engram tables from another snapshot, resolved once for plan and serve."""
    _snapshot(tmp_path / "hf", source[0], {"model_type": "deepseek_v41"}, source[1])
    result = _family_launch_result(tmp_path, V41_EXL3_CONFIG, "test/v41-exl3", f"SPARK_COUNT=2\nVISION=off\n{keys}",
                                   extra_args=("--wip", "v41-exl3-test"),
                                   extra_env={"STUB_SERVED_MODEL_ID": "test/v41-exl3"})
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(next(line for line in result.stderr.splitlines() if marker in line and extra in line))
                for marker, extra in ((" plan ", "--deployment"), ("serve-native ", ""))]
    paths = {command[command.index("--engram-snapshot") + 1] for command in commands}
    snapshot = tmp_path / "hf" / "hub" / f"models--{source[0].replace('/', '--')}" / "snapshots" / source[1]
    assert paths == {str(snapshot.resolve())}
    assert f"Engram tables: {source[0]}@{source[1]}" in result.stdout


@pytest.mark.parametrize("config, keys, error", [
    (V41_EXL3_CONFIG, "", f"come from {V41_ENGRAM[0]}@{V41_ENGRAM[1]}, which is missing: download it (nest hf download "
                          f"{V41_ENGRAM[0]} --revision {V41_ENGRAM[1]}) or set ENGRAM_MODEL_ID"),
    (V41_EXL3_CONFIG, "ENGRAM_MODEL_ID=../engram\n", "ENGRAM_MODEL_ID must be a Hugging Face repo id"),
    (V41_EXL3_CONFIG, "ENGRAM_MODEL_REVISION=main\n", "ENGRAM_MODEL_REVISION must be 40..64 lowercase hex"),
    ({"model_type": "deepseek_v41"}, "ENGRAM_MODEL_ID=test/engram\n", "has its own Engram tables; unset ENGRAM_MODEL_ID"),
])
def test_v41_refuses_an_unusable_engram_source_before_planning(tmp_path: Path, config: dict, keys: str, error: str) -> None:
    result = _family_launch_result(tmp_path, config, "test/v41-exl3", f"SPARK_COUNT=2\nVISION=off\n{keys}",
                                   extra_args=("--wip", "v41-exl3-test"),
                                   extra_env={"STUB_SERVED_MODEL_ID": "test/v41-exl3"})
    assert result.returncode != 0 and error in result.stderr, result.stderr
    assert not any(" plan " in line and "--deployment" in line for line in result.stderr.splitlines())


@pytest.mark.parametrize("sparks", [0, 2])
def test_v41_names_peers_only_when_sparks_serve(tmp_path: Path, sparks: int) -> None:
    """#887: a V4.1 checkpoint that fits the RTX cards starts without Sparks; an empty --peers stopped the daemon."""
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v41"}, "deepseek-ai/DeepSeek-V4.1-Flash",
                                   f"SPARK_COUNT={sparks}\nRTX_GPUS=1\nVISION=off\n", extra_args=("--wip", "v41-peers-test"))
    assert result.returncode == 0, result.stderr
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-native " in line))
    assert "" not in serve
    peers = serve[serve.index("--peers") + 1].split(",") if "--peers" in serve else []
    assert len(peers) == sparks


def test_v41_exl3_refuses_engram_tables_on_the_sparks_before_a_restart_stops_anything(tmp_path: Path) -> None:
    _snapshot(tmp_path / "hf", V41_ENGRAM[0], {"model_type": "deepseek_v41"}, V41_ENGRAM[1])
    result = _family_launch_result(tmp_path, V41_EXL3_CONFIG, "test/v41-exl3",
                                   "SPARK_COUNT=2\nVISION=off\nENGRAM_PLACEMENT=spark\n", restart=True,
                                   extra_args=("--wip", "v41-exl3-test"),
                                   extra_env={"STUB_SERVED_MODEL_ID": "test/v41-exl3"})
    source = (ROOT / "rust/crates/cuteafd-loader-placement/src/families/deepseek_v41/v41_catalog/exl3.rs").read_text()
    refusal = re.search(r'SPARK_ENGRAM_UNSUPPORTED: &str = "(.*?)";', source, re.S)[1]
    assert result.returncode == 2 and re.sub(r"\\\n\s*", "", refusal) in result.stderr, result.stderr
    _nothing_stopped(result)


def test_v41_exl3_engram_source_on_a_hung_mount_fails_after_one_bound(tmp_path: Path) -> None:
    _snapshot(tmp_path / "hf", V41_ENGRAM[0], {"model_type": "deepseek_v41"}, V41_ENGRAM[1])
    tools = tmp_path / "hang-tools"
    tools.mkdir()
    for tool in ("test", "readlink"):
        (tools / tool).write_text("#!/usr/bin/env bash\n"
                                  f'[[ "$*" != *"/snapshots/{V41_ENGRAM[1]}"* ]] || {{ echo "hung {tool}" >&2; exec sleep 600; }}\n'
                                  f'exec {shutil.which(tool)} "$@"\n')
        (tools / tool).chmod(0o755)
    result = _family_launch_result(tmp_path, V41_EXL3_CONFIG, "test/v41-exl3", "SPARK_COUNT=2\nVISION=off\n",
                                   extra_args=("--wip", "v41-exl3-test"), launch_timeout=60,
                                   extra_env={"PATH": f"{tools}:{tmp_path / 'bin'}:{os.environ['PATH']}",
                                              "CUTEAFD_NEST_CHECK_SECONDS": "1"})
    assert result.returncode == 2 and f"{V41_ENGRAM[1]} did not answer in time (SparkNest mount)" in result.stderr, result.stderr
    assert result.stderr.count("hung ") == 1, result.stderr


@pytest.mark.parametrize("family", ["kimi_k3", "qwen4_moe"])
def test_graph_reserves_follow_device_owners(tmp_path, family):
    gpu = ["GPU_GRAPH_RESERVE=gpu0=512MiB", "GPU_GRAPH_RESERVE_EXTRA=64MiB",
           "GPU_GRAPH_RESERVE_EXTRA_CAP=128MiB"]
    keys = "\n".join(gpu) + f"\nGRAPH_TRACE={tmp_path}/trace.json\n"
    spark = "SPARK_GRAPH_RESERVE=32MiB"
    if family == "kimi_k3":
        result = _kimi_card_launch(tmp_path, "kimi-k3-bf16-max", keys)
    else:
        result = _family_launch_result(
            tmp_path, _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
            QWEN_MOE_1RTX_ONE_SPARK + "VISION=off\nSPECULATOR=off\n" + keys + spark + "\n",
            physical_gpus=(0,), root_launcher=True,
        )
    assert result.returncode == 0, result.stderr
    plan, = _deployment_plans(result)
    serve, = _coordinator_launches(result.stderr)
    workers = [line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line]
    assert workers, result.stderr
    for setting in gpu:
        assert plan.count(f"CUTEAFD_{setting}") == serve.count(f"CUTEAFD_{setting}") == 1
    assert f"{tmp_path}:/run/cuteafd-graph-trace" in serve
    assert "CUTEAFD_GRAPH_TRACE=/run/cuteafd-graph-trace/trace.json" in serve
    assert not any("GRAPH_TRACE" in arg or "/run/cuteafd-graph-trace" in arg for arg in plan)
    assert f"CUTEAFD_{spark}" not in serve
    assert (f"CUTEAFD_{spark}" in plan) == (family == "qwen4_moe")
    for worker in workers:
        assert "CUTEAFD_GPU_GRAPH_RESERVE" not in worker and "CUTEAFD_GRAPH_TRACE" not in worker
        assert (f"CUTEAFD_{spark}" in worker) == (family == "qwen4_moe")


@pytest.mark.parametrize("family,key", [
    ("kimi_k3", "SPARK_GRAPH_RESERVE"),
    ("ernie55_flash", "GPU_GRAPH_RESERVE_EXTRA"),
    ("ernie55_flash", "GPU_GRAPH_RESERVE_EXTRA_CAP"),
])
def test_unsupported_graph_reserve_refused_before_deployment(tmp_path, family, key):
    setting = f"{key}=32MiB\n"
    if family == "kimi_k3":
        result = _kimi_card_launch(tmp_path, "kimi-k3-bf16-max", setting, restart=True)
    else:
        config = json.loads((ROOT / "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json").read_text())
        result = _family_launch_result(
            tmp_path, config, "test/ernie",
            "CORE_VIEW=k8-compact\nRTX_GPUS=2\nSPARK_COUNT=0\nADDR=127.0.0.1:8000\n" + setting,
            extra_args=("--wip", "ernie-reserve"), restart=True,
        )
    assert result.returncode == 2 and f"unused configuration key: {key}" in result.stderr, result.stderr
    assert not _deployment_plans(result)
    _nothing_stopped(result)


@pytest.mark.parametrize("spark_reserve", [None, "32MiB"])
def test_v41_graph_reserve_reaches_both_plan_and_serve(tmp_path: Path, spark_reserve: str | None) -> None:
    """The deployment plan sees both reserves. Each launched process gets its own."""
    gpu = ["GPU_GRAPH_RESERVE=gpu0=1400MiB", "GPU_GRAPH_RESERVE_EXTRA=gpu1=64MiB",
           "GPU_GRAPH_RESERVE_EXTRA_CAP=gpu1=128MiB"]
    spark = [f"SPARK_GRAPH_RESERVE={spark_reserve}"] if spark_reserve else []
    result = _family_launch_result(
        tmp_path, {"model_type": "deepseek_v41"}, "deepseek-ai/DeepSeek-V4.1-Flash",
        "SPARK_COUNT=4\nVISION=off\n" + "\n".join(gpu + spark) + "\n",
        extra_args=("--wip", "v41-graph-reserve-test"), execute_workers=True,
    )
    assert result.returncode == 0, result.stderr
    plan, = _deployment_plans(result)
    serve, = _coordinator_launches(result.stderr)
    workers = [shlex.split(line) for line in result.stderr.splitlines()
               if line.startswith("docker run -d ") and " expertd-native " in line]
    assert sorted(worker[worker.index("--rank") + 1] for worker in workers) == ["0", "1", "2", "3"]

    def reserves(argv: list[str]) -> list[str]:
        prefixes = ("CUTEAFD_GPU_GRAPH_RESERVE", "CUTEAFD_SPARK_GRAPH_RESERVE")
        return sorted(value for flag, value in zip(argv, argv[1:]) if flag == "-e" and value.startswith(prefixes))

    assert reserves(plan) == sorted(f"CUTEAFD_{setting}" for setting in gpu + spark)
    assert reserves(serve) == sorted(f"CUTEAFD_{setting}" for setting in gpu)
    for worker in workers:
        assert reserves(worker) == [f"CUTEAFD_{setting}" for setting in spark]


def test_v41_exl3_expert_layers_are_admitted_by_the_plan(tmp_path: Path) -> None:
    """All 40 EXL3 layers fit two cards that cannot hold 40 native ones: only the plan knows their size."""
    _snapshot(tmp_path / "hf", V41_ENGRAM[0], {"model_type": "deepseek_v41"}, V41_ENGRAM[1])
    result = _family_launch_result(tmp_path, V41_EXL3_CONFIG, "test/v41-exl3",
                                   "SPARK_COUNT=0\nRTX_GPUS=2\nRTX_EXPERT_LAYERS=40\nEMBEDDING=host\nVISION=off\n",
                                   physical_gpus=(0, 1), extra_args=("--wip", "v41-exl3-test"),
                                   extra_env={"STUB_SERVED_MODEL_ID": "test/v41-exl3"})
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("warm", ["off", "on"])
def test_v41_forwards_engram_warm_to_both_plan_and_serve(tmp_path: Path, warm: str) -> None:
    """Item #570 (Review #2708 F1): launch_deepseek_v41 forwards ENGRAM_WARM to both cuteafd plan and serve-native."""
    result = _family_launch_result(
        tmp_path,
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        f"SPARK_COUNT=4\nVISION=off\nENGRAM_WARM={warm}\n",
        extra_args=("--wip", "v41-engram-warm-test"),
    )
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if " plan " in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-native " in line)
    for command in (plan, serve):
        if warm == "on":
            assert "--engram-warm" in command, command
        else:
            assert "--engram-warm" not in command, command


@pytest.mark.parametrize("preload_gib", ["6", "189", "0.5"])
def test_v41_refuses_explicit_spark_engram_with_nonzero_mapped_scale_preload(
    tmp_path: Path, preload_gib: str
) -> None:
    """Item #570 PR 1a (#1712 I5): explicit ENGRAM_PLACEMENT=spark + nonzero MAPPED_SCALE_PRELOAD_GIB fails closed."""
    refused = _family_launch_result(
        tmp_path / f"refuse-{preload_gib}",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        f"SPARK_COUNT=4\nVISION=off\nENGRAM_PLACEMENT=spark\nMAPPED_SCALE_PRELOAD_GIB={preload_gib}\n",
        extra_args=("--wip", "v41-preload-refuse"),
    )
    assert refused.returncode == 2, refused.stderr
    assert "ENGRAM_PLACEMENT=spark cannot be combined with nonzero MAPPED_SCALE_PRELOAD_GIB" in refused.stderr
    assert "docker run" not in refused.stderr


@pytest.mark.parametrize("extra_keys,expected_flag", [
    ("ENGRAM_PLACEMENT=spark\n", "auto"),
    ("ENGRAM_PLACEMENT=spark\nMAPPED_SCALE_PRELOAD_GIB=auto\n", "auto"),
    ("ENGRAM_PLACEMENT=spark\nMAPPED_SCALE_PRELOAD_GIB=0\n", "0"),
    ("ENGRAM_PLACEMENT=spark\nMAPPED_SCALE_PRELOAD_GIB=0.0\n", "0.0"),
    ("ENGRAM_PLACEMENT=local\nMAPPED_SCALE_PRELOAD_GIB=189\n", "189"),
    ("ENGRAM_PLACEMENT=auto\nMAPPED_SCALE_PRELOAD_GIB=189\n", "189"),
    ("ENGRAM_PLACEMENT=auto\n", "auto"),
])
def test_v41_allows_auto_or_zero_preload_with_spark_and_full_preload_with_local_or_auto(
    tmp_path: Path, extra_keys: str, expected_flag: str
) -> None:
    """Item #570 PR 1a & #1684: default/explicit auto and 0/0.0 work with spark; numeric caps forward cleanly."""
    ok = _family_launch_result(
        tmp_path,
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        f"SPARK_COUNT=4\nVISION=off\n{extra_keys}",
        extra_args=("--wip", "v41-preload-ok"),
    )
    assert ok.returncode == 0, ok.stderr
    assert f"--mapped-scale-preload-gib {expected_flag}" in ok.stderr, ok.stderr


@pytest.mark.parametrize("bad_preload", ["-1", "NaN", "bogus"])
def test_v41_refuses_invalid_mapped_scale_preload_gib(tmp_path: Path, bad_preload: str) -> None:
    """Item #1684: invalid MAPPED_SCALE_PRELOAD_GIB values fail closed in run-family.sh."""
    refused = _family_launch_result(
        tmp_path / f"bad-{bad_preload}",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        f"SPARK_COUNT=4\nVISION=off\nMAPPED_SCALE_PRELOAD_GIB={bad_preload}\n",
        extra_args=("--wip", "v41-preload-bad"),
    )
    assert refused.returncode == 2, refused.stderr
    assert "MAPPED_SCALE_PRELOAD_GIB must be auto or a non-negative number" in refused.stderr
    assert "docker run" not in refused.stderr


def test_launcher_surfaces_unqualified_work_warnings_after_readiness(tmp_path: Path) -> None:
    """Review #2957 I1: run-family.sh surfaces coordinator [UNQUALIFIED_WORK] warnings after API readiness."""
    warn_line = (
        "WARN cuteafd::unqualified_work: [UNQUALIFIED_WORK] area=engram_placement "
        "family=deepseek_v41 cell=2xRTX+6xSpark/fp8: ENGRAM_PLACEMENT=auto promoted to Spark "
        "on an unverified topology/cell; hardware verification pending"
    )
    hc_warn_line = (
        "WARN cuteafd::unqualified_work: [UNQUALIFIED_WORK] area=host_cache_placement "
        "family=deepseek_v41 cell=2xRTX+6xSpark/spark-kv: HOST_CACHE_PLACEMENT=auto promoted to Spark "
        "remote-arena/kv on an unverified topology/cell; hardware verification pending"
    )
    normal_line = "INFO cuteafd_daemon: coordinator listening on 0.0.0.0:8000"

    # 1. V4.1: prints [UNQUALIFIED_WORK] lines to stderr after readiness, excluding ordinary INFO lines.
    surfaced = _family_launch_result(
        tmp_path / "v41-warn",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "SPARK_COUNT=4\nVISION=off\n",
        extra_args=("--wip", "v41-unqual-warn"),
        extra_env={"STUB_COORDINATOR_LOGS": f"{normal_line}\n{warn_line}\n{hc_warn_line}"},
    )
    assert surfaced.returncode == 0, surfaced.stderr
    assert "CUTEAFD native API is ready at" in surfaced.stdout
    assert warn_line in surfaced.stderr.splitlines(), surfaced.stderr
    assert hc_warn_line in surfaced.stderr.splitlines(), surfaced.stderr
    assert normal_line not in surfaced.stderr
    assert "[UNQUALIFIED_WORK]" not in surfaced.stdout

    # 2. V4.1: stays silent when coordinator logs contain no [UNQUALIFIED_WORK] lines (e.g. local/declined/verified).
    silent = _family_launch_result(
        tmp_path / "v41-silent",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "SPARK_COUNT=4\nVISION=off\n",
        extra_args=("--wip", "v41-unqual-silent"),
        extra_env={"STUB_COORDINATOR_LOGS": normal_line},
    )
    assert silent.returncode == 0, silent.stderr
    assert "[UNQUALIFIED_WORK]" not in silent.stderr
    assert "[UNQUALIFIED_WORK]" not in silent.stdout
    assert normal_line not in silent.stderr

    # 3. V4.1: docker logs failure must never abort run-family.sh under set -euo pipefail.
    logs_fail = _family_launch_result(
        tmp_path / "v41-logs-fail",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "SPARK_COUNT=4\nVISION=off\n",
        extra_args=("--wip", "v41-unqual-fail"),
        extra_env={"STUB_COORDINATOR_LOGS": warn_line, "STUB_COORDINATOR_LOGS_EXIT": "1"},
    )
    assert logs_fail.returncode == 0, logs_fail.stderr
    assert "[UNQUALIFIED_WORK]" not in logs_fail.stderr

    # 4. Generic non-V4.1 family path also surfaces [UNQUALIFIED_WORK] after readiness and stays silent otherwise.
    generic_warn = _family_launch_result(
        tmp_path / "glmf-warn",
        GLMF_CONFIG,
        "test/glmf",
        _GLMF_SPARKS.format(1),
        extra_env={"STUB_COORDINATOR_LOGS": f"{normal_line}\n{warn_line}"},
    )
    assert generic_warn.returncode == 0, generic_warn.stderr
    assert warn_line in generic_warn.stderr.splitlines(), generic_warn.stderr
    assert normal_line not in generic_warn.stderr


def test_v41_release_identity_includes_resolved_decode_lanes(tmp_path: Path) -> None:
    def identity(name: str, lanes: str) -> str:
        res = _family_launch_result(
            tmp_path / name, {"model_type": "deepseek_v41"}, "deepseek-ai/DeepSeek-V4.1-Flash",
            "RTX_GPUS=2\nSPARK_COUNT=2\nVISION=off\nCONCURRENCY=16\nDECODE_ROWS=64\n" + lanes,
            physical_gpus=(0, 1), extra_args=("--wip", "v41-lanes"),
        )
        assert res.returncode == 0, res.stderr
        serve = next(line for line in res.stderr.splitlines() if "serve-native " in line)
        return next(t for t in shlex.split(serve) if t.startswith("CUTEAFD_RELEASE_CONFIG_SHA256="))

    default = identity("default", "")
    assert default == identity("two", "DECODE_LANES=2\n")
    assert default != identity("one", "DECODE_LANES=1\n")


def test_v41_host_cache_placement_rejects_invalid_and_changes_fingerprint(tmp_path: Path) -> None:
    bad = _family_launch_result(
        tmp_path / "bad",
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "SPARK_COUNT=2\nVISION=off\nHOST_CACHE_PLACEMENT=remote\n",
        extra_args=("--wip", "v41-hc-bad"),
    )
    assert bad.returncode == 2, bad.stderr
    assert "HOST_CACHE_PLACEMENT must be auto, local or spark" in bad.stderr
    assert "docker run -d" not in bad.stderr

    def _fingerprint(subdir: str, mode: str) -> str:
        res = _family_launch_result(
            tmp_path / subdir,
            {"model_type": "deepseek_v41"},
            "deepseek-ai/DeepSeek-V4.1-Flash",
            f"SPARK_COUNT=2\nVISION=off\nHOST_CACHE_PLACEMENT={mode}\n",
            extra_args=("--wip", f"v41-hc-{mode}"),
        )
        assert res.returncode == 0, res.stderr
        serve = next(line for line in res.stderr.splitlines() if "serve-native " in line)
        tok = next(t for t in shlex.split(serve) if t.startswith("CUTEAFD_RELEASE_CONFIG_SHA256="))
        return tok.split("=", 1)[1]

    assert _fingerprint("fp-auto", "auto") != _fingerprint("fp-spark", "spark")


def test_non_v41_rejects_spark_host_cache_placement_and_forwards_local(tmp_path: Path) -> None:
    rejected = _family_launch_result(
        tmp_path / "rej",
        {"model_type": "deepseek_v4"},
        "test/dsv4",
        "HOST_CACHE_PLACEMENT=spark\n",
        extra_args=("--wip", "dsv4-hc-rej"),
    )
    assert rejected.returncode == 2, rejected.stderr
    assert "HOST_CACHE_PLACEMENT=spark is only supported for DeepSeek V4.1" in rejected.stderr
    assert "docker run -d" not in rejected.stderr

    local = _family_launch_result(
        tmp_path / "loc",
        {"model_type": "deepseek_v4"},
        "test/dsv4",
        "HOST_CACHE_PLACEMENT=local\n",
        extra_args=("--wip", "dsv4-hc-loc"),
    )
    assert local.returncode == 0, local.stderr
    serve = next(line for line in local.stderr.splitlines() if "serve-dsv4 " in line)
    assert "--host-cache-placement local" in serve, serve


@pytest.mark.parametrize("family,mode", [
    ("qwen4", "auto"),
    ("qwen4", "on"),
    ("qwen4_moe", "on"),
    ("qwen4_moe", "off"),
])
def test_qwen_bucket_mode_and_packing_reach_plan_and_serve(tmp_path, family, mode):
    config = (_qwen4_moe_config() if family == "qwen4_moe" else
              {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 2,
               "layer_types": ["linear_attention", "full_attention"]}})
    model = "Qwen/Qwen4-35B-A3B-FP8" if family == "qwen4_moe" else "Qwen/Qwen3.8-Flash-Next"
    keys = (f"RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nDECODE_GRAPHS=on\n"
            f"DECODE_GRAPH_BUCKETS={mode}\nPREFILL_PACKING=exact\nVISION=off\n")
    result = _family_launch_result(tmp_path, config, model, keys, root_launcher=True)
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    for command in (plan, serve):
        assert _kv_flag(command, "--decode-graph-buckets") == mode
        assert _kv_flag(command, "--prefill-packing") == "exact"
        if family == "qwen4_moe":
            assert _kv_flag(command, "--embedding-placement") == "gpu"

QWEN_MOE_1RTX_LOCAL = "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n"
QWEN_MOE_2RTX_LOCAL = "RTX_GPUS=2\nCOORDINATOR_GPUS=0,1\nATTENTION_PLACEMENT=layers\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n"
QWEN_MOE_1RTX_SPARKS = "RTX_GPUS=1\nSPARK_COUNT=6\nEXPERT_BACKEND=spark\nRTX_EXPERT_LAYERS=0\n"


QWEN_MOE_1RTX_ONE_SPARK = QWEN_MOE_1RTX_SPARKS.replace("SPARK_COUNT=6", "SPARK_COUNT=1")
QWEN_MOE_DFLASH2 = "models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"


@pytest.mark.parametrize("layout,gpus,configured,mtp_layers,expected", [
    # The qualified layout defaults to the external DFlash2 drafter, whatever MTP the checkpoint ships.
    (QWEN_MOE_1RTX_LOCAL, (0,), "", 1, "dflash2"),
    (QWEN_MOE_1RTX_LOCAL, (0,), "SPECULATOR=auto\n", 1, "dflash2"),
    (QWEN_MOE_1RTX_LOCAL, (0,), "", 0, "dflash2"),
    (QWEN_MOE_1RTX_LOCAL, (0,), "", 2, "dflash2"),
    # Explicit choices override the default.
    (QWEN_MOE_1RTX_LOCAL, (0,), "SPECULATOR=mtp\n", 1, "mtp"),
    (QWEN_MOE_1RTX_LOCAL, (0,), "SPECULATOR=off\n", 1, "off"),
    # Two RTX with no Spark experts default to it too, beside the head on the first card.
    (QWEN_MOE_2RTX_LOCAL, (0, 1), "", 1, "dflash2"),
    (QWEN_MOE_2RTX_LOCAL, (0, 1), "SPECULATOR=auto\n", 0, "dflash2"),
    (QWEN_MOE_2RTX_LOCAL, (0, 1), "SPECULATOR=mtp\n", 1, "mtp"),
    # BMS KV pages (i4m, i8:i4m, i4mr) on qualified 0-Spark layouts (1x RTX, 2x RTX) resolve
    # SPECULATOR=auto/unset to DFlash2 (#788); explicit SPECULATOR=off stays off, and Spark-expert
    # layouts (1..=8 Sparks, BMS) keep the planner's auto (off).
    (QWEN_MOE_1RTX_LOCAL, (0,), "GQA_KV_CACHE=i4m\n", 0, "dflash2"),
    (QWEN_MOE_1RTX_LOCAL, (0,), "GQA_KV_CACHE=i4m\n", 1, "dflash2"),
    (QWEN_MOE_1RTX_LOCAL, (0,), "GQA_KV_CACHE=i8:i4m\n", 1, "dflash2"),
    (QWEN_MOE_1RTX_LOCAL, (0,), "GQA_KV_CACHE=i4mr\n", 1, "dflash2"),
    (QWEN_MOE_1RTX_LOCAL, (0,), "SPECULATOR=auto\nGQA_KV_CACHE=i4mr\n", 1, "dflash2"),
    (QWEN_MOE_1RTX_LOCAL, (0,), "SPECULATOR=off\nGQA_KV_CACHE=i4mr\n", 1, "off"),
    (QWEN_MOE_2RTX_LOCAL, (0, 1), "GQA_KV_CACHE=i4m\n", 1, "dflash2"),
    (QWEN_MOE_2RTX_LOCAL, (0, 1), "GQA_KV_CACHE=i8:i4m\n", 1, "dflash2"),
    (QWEN_MOE_2RTX_LOCAL, (0, 1), "GQA_KV_CACHE=i4mr\n", 1, "dflash2"),
    (QWEN_MOE_2RTX_LOCAL, (0, 1), "SPECULATOR=off\nGQA_KV_CACHE=i4mr\n", 1, "off"),
    (QWEN_MOE_1RTX_ONE_SPARK, (0,), "DECODE_GRAPHS=off\nDRAFT_KV_CACHE=i8\n", 1, "dflash2"),
    (QWEN_MOE_1RTX_ONE_SPARK, (0,), "DECODE_GRAPHS=off\nSPECULATOR=mtp\n", 1, "mtp"),
    (QWEN_MOE_1RTX_ONE_SPARK, (0,), "DECODE_GRAPHS=on\n", 1, "off"),
    (QWEN_MOE_1RTX_SPARKS, (0,), "DECODE_GRAPHS=on\n", 1, "off"),
    (QWEN_MOE_1RTX_SPARKS, (0,), "DECODE_GRAPHS=off\nAUDIO=off\nGQA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\n", 1, "mtp"),
    (QWEN_MOE_1RTX_SPARKS, (0,), "DECODE_GRAPHS=off\nAUDIO=off\nGQA_KV_CACHE=fp8\n", 2, "off"),
    (QWEN_MOE_1RTX_SPARKS, (0,), "DECODE_GRAPHS=off\nAUDIO=off\nGQA_KV_CACHE=fp8\nSPECULATOR=off\n", 1, "off"),
    (QWEN_MOE_1RTX_SPARKS, (0,), "DECODE_GRAPHS=off\nAUDIO=off\nGQA_KV_CACHE=i4mr\n", 1, "off"),
    (QWEN_MOE_2RTX_LOCAL, (0, 1), "DECODE_GRAPHS=off\nAUDIO=off\nGQA_KV_CACHE=fp8\n", 1, "dflash2"),
    (QWEN_MOE_1RTX_SPARKS, (0,), "GQA_KV_CACHE=i4m\n", 1, "off"),
    (QWEN_MOE_1RTX_SPARKS, (0,), "GQA_KV_CACHE=i8:i4m\n", 1, "off"),
    (QWEN_MOE_1RTX_SPARKS, (0,), "GQA_KV_CACHE=i4mr\n", 1, "off"),
    (QWEN_MOE_1RTX_SPARKS, (0,), "SPECULATOR=auto\nGQA_KV_CACHE=i4mr\n", 0, "off"),
    (QWEN_MOE_1RTX_SPARKS, (0,), "SPECULATOR=off\nGQA_KV_CACHE=i4mr\n", 1, "off"),
])
def test_qwen_moe_default_speculator_by_layout(tmp_path, layout, gpus, configured, mtp_layers, expected):
    """Qwen4 MoE on its qualified 1 or 2 RTX / no-Spark layouts defaults to the pinned external
    DFlash2 drafter (#551); SPECULATOR=mtp or off overrides it, and other layouts keep the
    planner's selection of DFlash2 on one Spark (#732) or MTP on two through six (#557)."""
    config = _qwen4_moe_config()
    excerpt = json.loads((ROOT / "rust/crates/cuteafd-loader/tests/fixtures/qwen4_moe_fp8_first_expert.json").read_text())
    for section in ("vision_config", "quantization_config"):
        config[section] = excerpt[section]
    config["text_config"]["mtp_num_hidden_layers"] = mtp_layers
    keys = layout + "VISION=off\n" + configured
    result = _family_launch_result(tmp_path, config, "Qwen/Qwen4-35B-A3B-FP8", keys,
                                   physical_gpus=gpus, root_launcher=True)
    assert result.returncode == 0, result.stderr
    plan = shlex.split(next(line for line in result.stderr.splitlines()
                            if "cuteafd plan" in line and "--deployment" in line))
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line))
    planned_dflash = expected == "dflash2" and "EXPERT_BACKEND=spark" in layout
    requested = next((value for value in ("mtp", "off") if f"SPECULATOR={value}" in configured),
                     "dflash2" if expected == "dflash2" and not planned_dflash else "auto")
    assert plan[plan.index("--speculator") + 1] == requested, plan
    is_bms = "i4m" in configured
    note = ("drafts with DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2); SPECULATOR=off overrides it"
            if is_bms else
            "drafts with DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2); SPECULATOR=mtp or off overrides it")
    assert (note in result.stderr) == (requested == "dflash2"), result.stderr
    if expected == "dflash2":
        if planned_dflash:
            assert "--drafter-snapshot" not in plan
            assert "Qwen planner selected SPECULATOR=dflash2" in result.stderr + result.stdout
            assert plan[plan.index("--draft-kv-cache") + 1] == serve[serve.index("--draft-kv-cache") + 1]
        else:
            assert plan[plan.index("--drafter-snapshot") + 1].endswith(QWEN_MOE_DFLASH2), plan
        assert serve[serve.index("--draft") + 1].endswith(QWEN_MOE_DFLASH2), serve
        assert "--mtp" not in serve, serve
    else:
        assert "--draft" not in serve and "--drafter-snapshot" not in plan
        assert "--draft-kv-cache" not in serve, serve
        if expected == "mtp":
            if requested == "auto" and "DRAFT_KV_CACHE=i8" in configured:
                assert plan[plan.index("--draft-kv-cache") + 1] == "i8", plan
            assert serve[serve.index("--mtp") + 1] == "3", serve
        else:
            assert "--mtp" not in serve, serve


@pytest.mark.parametrize("label,layout,gpus,kv", [
    ("1rtx-i4m", QWEN_MOE_1RTX_LOCAL, (0,), "i4m"),
    ("1rtx-i8-i4m", QWEN_MOE_1RTX_LOCAL, (0,), "i8:i4m"),
    ("1rtx-i4mr", QWEN_MOE_1RTX_LOCAL, (0,), "i4mr"),
    ("2rtx-i4mr", QWEN_MOE_2RTX_LOCAL, (0, 1), "i4mr"),
])
def test_qwen_moe_bms_auto_refuses_missing_dflash2_on_qualified_0_spark_layouts(tmp_path, label, layout, gpus, kv):
    """#788: On qualified 0-Spark BMS layouts (1..=2 RTX, 0 Sparks), a missing pinned DFlash2
    drafter fails closed with download instructions rather than silently degrading to off;
    explicit SPECULATOR=off still launches cleanly without the drafter."""
    config = _qwen4_moe_config()
    config["text_config"]["mtp_num_hidden_layers"] = 1
    keys = layout + f"VISION=off\nGQA_KV_CACHE={kv}\nSPECULATOR=auto\n"
    result = _family_launch_result(tmp_path / label, config, "Qwen/Qwen4-35B-A3B-FP8", keys,
                                   physical_gpus=gpus, root_launcher=True, stage_qwen4_dflash2=False)
    assert result.returncode != 0, (label, result.stderr)
    assert "RadixArk/Qwen4-35B-A3B-Dflash2" in result.stderr, result.stderr
    assert "SPECULATOR=off" in result.stderr, result.stderr
    assert "serve-qwen4 --snapshot" not in result.stderr
    assert "docker run -d" not in result.stderr

    off_res = _family_launch_result(tmp_path / f"{label}-off", config, "Qwen/Qwen4-35B-A3B-FP8",
                                    layout + f"VISION=off\nGQA_KV_CACHE={kv}\nSPECULATOR=off\n",
                                    physical_gpus=gpus, root_launcher=True, stage_qwen4_dflash2=False)
    assert off_res.returncode == 0, (label, off_res.stderr)
    serve = shlex.split(next(line for line in off_res.stderr.splitlines() if "serve-qwen4 --snapshot" in line))
    assert "--draft" not in serve and "--mtp" not in serve


@pytest.mark.parametrize("label,layout,gpus,kv", [
    ("1rtx-sparks-i4mr", QWEN_MOE_1RTX_SPARKS, (0,), "i4mr"),
    ("1rtx-spark1-i4m", "RTX_GPUS=1\nSPARK_COUNT=1\nEXPERT_BACKEND=auto\n", (0,), "i4m"),
    ("1rtx-spark8-i4mr", "RTX_GPUS=1\nSPARK_COUNT=8\nEXPERT_BACKEND=auto\n", (0,), "i4mr"),
    ("2rtx-spark4-i4mr", "RTX_GPUS=2\nSPARK_COUNT=4\nEXPERT_BACKEND=auto\n", (0, 1), "i4mr"),
])
def test_qwen_moe_bms_auto_spark_layouts_stay_off_without_dflash2(tmp_path, label, layout, gpus, kv):
    """#788: Spark-expert BMS layouts (1..=8 Sparks) keep SPECULATOR=auto -> off (never MTP)
    even when no DFlash2 drafter is installed."""
    config = _qwen4_moe_config()
    config["text_config"]["mtp_num_hidden_layers"] = 1
    keys = layout + f"VISION=off\nGQA_KV_CACHE={kv}\nSPECULATOR=auto\n"
    result = _family_launch_result(tmp_path / label, config, "Qwen/Qwen4-35B-A3B-FP8", keys,
                                   physical_gpus=gpus, root_launcher=True, stage_qwen4_dflash2=False)
    assert result.returncode == 0, (label, result.stderr)
    plan = shlex.split(next(line for line in result.stderr.splitlines()
                            if "cuteafd plan" in line and "--deployment" in line))
    serve = shlex.split(next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line))
    assert plan[plan.index("--speculator") + 1] == "auto", plan
    assert "--drafter-snapshot" not in plan and "--draft" not in serve
    assert "--mtp" not in serve


def test_qwen_moe_bms_auto_custom_drafter_and_incomplete_snapshot(tmp_path):
    """#788: On qualified 0-Spark BMS auto, an installed custom SPECULATOR_MODEL_ID resolves to
    dflash2, while a missing SPECULATOR_MODEL_ID or a pinned snapshot directory without config.json
    fails closed before launch rather than silently degrading to off."""
    config = _qwen4_moe_config()
    config["text_config"]["mtp_num_hidden_layers"] = 1
    # Installed custom drafter (`test/draft` staged by _family_launch_result) -> dflash2.
    custom_ok = _family_launch_result(
        tmp_path / "custom-ok", config, "Qwen/Qwen4-35B-A3B-FP8",
        QWEN_MOE_1RTX_LOCAL + "VISION=off\nGQA_KV_CACHE=i4mr\nSPECULATOR=auto\nSPECULATOR_MODEL_ID=test/draft\n",
        physical_gpus=(0,), root_launcher=True, stage_qwen4_dflash2=False,
    )
    assert custom_ok.returncode == 0, custom_ok.stderr
    plan = shlex.split(next(line for line in custom_ok.stderr.splitlines()
                            if "cuteafd plan" in line and "--deployment" in line))
    serve = shlex.split(next(line for line in custom_ok.stderr.splitlines() if "serve-qwen4 --snapshot" in line))
    assert plan[plan.index("--speculator") + 1] == "dflash2", plan
    assert "models--test--draft" in serve[serve.index("--draft") + 1], serve

    # Missing custom drafter -> fails closed before launch (never silently off or MTP).
    custom_missing = _family_launch_result(
        tmp_path / "custom-missing", config, "Qwen/Qwen4-35B-A3B-FP8",
        QWEN_MOE_1RTX_LOCAL + "VISION=off\nGQA_KV_CACHE=i4mr\nSPECULATOR=auto\nSPECULATOR_MODEL_ID=missing/draft\n",
        physical_gpus=(0,), root_launcher=True, stage_qwen4_dflash2=False,
    )
    assert custom_missing.returncode != 0, custom_missing.stderr
    assert "missing/draft" in custom_missing.stderr and "SPECULATOR=off" in custom_missing.stderr
    assert "serve-qwen4 --snapshot" not in custom_missing.stderr

    # Snapshot directory present but missing config.json -> fails closed before launch.
    incomplete_root = tmp_path / "incomplete"
    incomplete_snap = (incomplete_root / "hf/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots"
                       "/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8")
    incomplete_snap.mkdir(parents=True)
    incomplete = _family_launch_result(
        incomplete_root, config, "Qwen/Qwen4-35B-A3B-FP8",
        QWEN_MOE_1RTX_LOCAL + "VISION=off\nGQA_KV_CACHE=i4m\nSPECULATOR=auto\n",
        physical_gpus=(0,), root_launcher=True, stage_qwen4_dflash2=False,
    )
    assert incomplete.returncode != 0, incomplete.stderr
    assert "config.json" in incomplete.stderr and "SPECULATOR=off" in incomplete.stderr
    assert "serve-qwen4 --snapshot" not in incomplete.stderr


def test_qwen_moe_host_embedding_is_still_unqualified(tmp_path):
    keys = ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\n"
            "VISION=off\nEMBEDDING=host\n")
    result = _family_launch_result(tmp_path, _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
                                   keys, root_launcher=True)
    assert result.returncode != 0
    assert "Qwen4 MoE requires device token embedding" in result.stderr

def test_qwen_moe_dflash2_is_an_explicit_pinned_drafter(tmp_path):
    keys = "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=off\n"
    result = _family_launch_result(tmp_path / "dflash2", _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
                                   keys + "SPECULATOR=dflash2\n", root_launcher=True)
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    pinned = "models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
    assert _kv_flag(plan, "--drafter-snapshot").endswith(pinned)
    assert _kv_flag(serve, "--draft").endswith(pinned)
    assert _kv_flag(serve, "--mtp") in (None, "0")
    assert _kv_flag(plan, "--draft-kv-cache") == "fp8" and _kv_flag(serve, "--draft-kv-cache") == "fp8"
    # 2 RTX serves explicit DFlash2 beside the head on the first card (#551), with the same
    # pinned drafter and ring record on plan and serve.
    dual = _family_launch_result(tmp_path / "dual", _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
                                 QWEN_MOE_2RTX_LOCAL + "VISION=off\nSPECULATOR=dflash2\nDRAFT_KV_CACHE=i8\n",
                                 physical_gpus=(0, 1), root_launcher=True)
    assert dual.returncode == 0, dual.stderr
    plan = next(line for line in dual.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in dual.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert _kv_flag(plan, "--drafter-snapshot").endswith(pinned) and _kv_flag(serve, "--draft").endswith(pinned)
    assert _kv_flag(plan, "--draft-kv-cache") == "i8" and _kv_flag(serve, "--draft-kv-cache") == "i8"
    assert _kv_flag(serve, "--mtp") in (None, "0")
    # BMS KV pages (i4m, i8:i4m, i4mr) serve explicit DFlash2 on 1x RTX, 2x RTX, and RTX+Sparks (#788).
    for label, layout_keys, gpus, kv in (
        ("1rtx-i4m", keys, (0,), "i4m"),
        ("1rtx-i8-i4m", keys, (0,), "i8:i4m"),
        ("1rtx-i4mr", keys, (0,), "i4mr"),
        ("2rtx-i4mr", QWEN_MOE_2RTX_LOCAL + "VISION=off\n", (0, 1), "i4mr"),
        ("1rtx-spark-i4mr", QWEN_MOE_1RTX_SPARKS + "VISION=off\n", (0,), "i4mr"),
    ):
        res = _family_launch_result(tmp_path / label, _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
                                    layout_keys + f"SPECULATOR=dflash2\nGQA_KV_CACHE={kv}\nDRAFT_KV_CACHE=i8\n",
                                    physical_gpus=gpus, root_launcher=True)
        assert res.returncode == 0, (label, res.stderr)
        plan = next(line for line in res.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
        serve = next(line for line in res.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
        assert _kv_flag(plan, "--gqa-kv-cache") == kv and _kv_flag(serve, "--gqa-kv-cache") == kv
        assert _kv_flag(plan, "--drafter-snapshot").endswith(pinned) and _kv_flag(serve, "--draft").endswith(pinned)
        assert _kv_flag(plan, "--draft-kv-cache") == "i8" and _kv_flag(serve, "--draft-kv-cache") == "i8"
        assert _kv_flag(serve, "--mtp") in (None, "0")


@pytest.mark.parametrize("kv", ["fp8", "i8", "bf16"])
def test_qwen_moe_cold_dflash2_forwards_draft_kv_cache_and_validates_it_off(tmp_path, kv):
    """DRAFT_KV_CACHE names the external DFlash2 ring record on plan and serve; with
    SPECULATOR=off or mtp it is validated but not forwarded (no ring is sized)."""
    keys = "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=off\n"
    result = _family_launch_result(tmp_path / "draft", _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
                                   keys + f"SPECULATOR=dflash2\nDRAFT_KV_CACHE={kv}\n", root_launcher=True)
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert _kv_flag(plan, "--draft-kv-cache") == kv and _kv_flag(serve, "--draft-kv-cache") == kv
    for speculator in ("off", "mtp"):
        plain = _family_launch_result(tmp_path / speculator, _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
                                      keys + f"SPECULATOR={speculator}\nDRAFT_KV_CACHE={kv}\n", root_launcher=True)
        assert plain.returncode == 0, plain.stderr
        serve = next(line for line in plain.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
        assert _kv_flag(serve, "--draft-kv-cache") is None and _kv_flag(serve, "--draft") is None, serve
    bad = _family_launch_result(tmp_path / "bad", _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
                                keys + "SPECULATOR=off\nDRAFT_KV_CACHE=i4\n", root_launcher=True)
    assert bad.returncode != 0 and "DRAFT_KV_CACHE" in bad.stderr


@pytest.mark.parametrize("family", ["glm5_flash", "mimo_flash", "qwen4_moe"])
def test_plan_and_server_get_the_same_prefix_draft(tmp_path, family):
    config = _qwen4_moe_config() if family == "qwen4_moe" else SPLIT_CONFIGS[family]
    for value in (None, "auto", "on", "off"):
        keys = "SPARK_COUNT=2\nVISION=off\n" + (f"PREFIX_DRAFT={value}\n" if value else "")
        result = _family_launch_result(tmp_path / str(value), config, f"test/{family}", keys)
        assert result.returncode == 0, result.stderr
        commands = [line for line in result.stderr.splitlines()
                    if " serve-" in line or "cuteafd plan" in line and "--deployment" in line]
        assert len(commands) == 2, commands
        for command in commands:
            assert _kv_flag(command, "--prefix-draft") == (value if value in ("on", "off") else None), command
    refused = _family_launch_result(tmp_path / "bad", config, f"test/{family}", "SPARK_COUNT=2\nPREFIX_DRAFT=yes\n")
    assert refused.returncode != 0 and "PREFIX_DRAFT must be auto, on or off" in refused.stderr


def test_lfm3_plan_and_server_get_the_same_prefix_draft(tmp_path):
    """#1583: LFM3 takes PREFIX_DRAFT, with and without a drafter, and hands it to the plan and the server alike."""
    for speculator in ("", "SPECULATOR=off\n"):
        for value in (None, "auto", "on", "off"):
            keys = "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n" + speculator + (f"PREFIX_DRAFT={value}\n" if value else "")
            result = _family_launch_result(tmp_path / f"{len(speculator)}-{value}", LFM3_FIXTURE_CONFIG,
                                           "LiquidAI/LFM3-1.7B-NVFP4", keys, extra_args=("--wip", "lfm3-test"))
            assert result.returncode == 0, result.stderr
            serve = next(line for line in result.stderr.splitlines() if "serve-lfm3 --snapshot" in line)
            plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
            for command in (serve, plan):
                assert _kv_flag(command, "--prefix-draft") == (value if value in ("on", "off") else None), command
    refused = _family_launch_result(tmp_path / "bad", LFM3_FIXTURE_CONFIG, "LiquidAI/LFM3-1.7B-NVFP4",
                                    "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nPREFIX_DRAFT=yes\n", extra_args=("--wip", "lfm3-test"))
    assert refused.returncode != 0 and "PREFIX_DRAFT must be auto, on or off" in refused.stderr


def test_qwen_moe_drafter_rules_follow_the_serving_coordinator_count(tmp_path):
    """Two resolved cards with COORDINATOR_SPLIT=off serve from the first alone: the DFlash2
    default reads that serving count, not the resolved cards."""
    split_off = "COORDINATOR_GPUS=0,1\nCOORDINATOR_SPLIT=off\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=off\n"
    for name, extra in (("default", ""), ("rings", "PREFIX_DRAFT=on\n")):
        result = _family_launch_result(tmp_path / name, _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
                                       split_off + extra, physical_gpus=(0, 1), root_launcher=True)
        assert result.returncode == 0, result.stderr
        assert "note: Qwen4 MoE on 1 RTX with no Spark experts drafts with DFlash2" in result.stderr
        plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
        serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
        assert _kv_flag(serve, "--split-device") is None, serve
        assert _kv_flag(serve, "--draft").endswith(QWEN_MOE_DFLASH2)
        assert _kv_flag(plan, "--drafter-snapshot").endswith(QWEN_MOE_DFLASH2)
        for command in (plan, serve):
            assert _kv_flag(command, "--prefix-draft") == ("on" if extra else None), command
    # Auto selects both visible cards for Qwen4 MoE, even without an explicit pair.
    auto = _family_launch_result(tmp_path / "auto", _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
                                 "SPARK_COUNT=0\nEXPERT_BACKEND=local\nVISION=off\n",
                                 physical_gpus=(0, 1), root_launcher=True)
    assert auto.returncode == 0, auto.stderr
    assert "note: Qwen4 MoE on 2 RTX with no Spark experts drafts with DFlash2" in auto.stderr
    serve = next(line for line in auto.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert _kv_flag(serve, "--split-device") == "1"


@pytest.mark.parametrize("bucket_mode", ["auto", None, "off"])
def test_qwen_moe_auto_encoder_fallback_keeps_exact_graph_owner(tmp_path, bucket_mode):
    config = _qwen4_moe_config()
    config["vision_config"] = {"model_type": "qwen4_vision"}
    plan = {"placement_supported": True, "fits": True, "max_image_tokens": 1024,
            "encoder_plan_hash": "ab" * 32,
            "encoder": {"kind": {"kind": "off"}, "replicas": [], "reason": "no room for the tower"},
            "hints": [{"what": "VISION=auto turned the tower off: no room for the tower", "how": "Free memory."}]}
    keys = ("RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\n"
            "DECODE_GRAPHS=on\nVISION=auto\nPREFILL_PACKING=exact\n")
    result = _family_launch_result(tmp_path / "auto", config, "Qwen/Qwen4-35B-A3B-FP8",
                                   keys + (f"DECODE_GRAPH_BUCKETS={bucket_mode}\n" if bucket_mode else ""),
                                   encoder_plan=plan, root_launcher=True)
    assert result.returncode == 0, result.stderr
    plan_args = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert _kv_flag(plan_args, "--decode-graph-buckets") == bucket_mode
    assert _kv_flag(serve, "--decode-graph-buckets") == bucket_mode
    assert _kv_flag(serve, "--vision") == "off"
    assert _kv_flag(serve, "--requested-vision") == "auto"
    assert "vision auto disabled: no room for the tower. Free memory." in result.stderr.splitlines()
    refused = _family_launch_result(tmp_path / "on", config, "Qwen/Qwen4-35B-A3B-FP8",
                                    keys + "DECODE_GRAPH_BUCKETS=on\n", encoder_plan=plan, root_launcher=True)
    assert refused.returncode != 0 and "requires VISION=off" in refused.stderr


@pytest.mark.parametrize(
    ("extra_keys", "expected_error"),
    [
        (
            "SPARK_COUNT=0\nVISION=spark\nENGRAM_PLACEMENT=spark\nENGRAM_WARM=off\n",
            "ENGRAM_PLACEMENT=spark requires at least one Spark rank",
        ),
        (
            "SPARK_COUNT=0\nVISION=spark\nHOST_CACHE_PLACEMENT=spark\nHOST_CACHE_BYTES=4GiB\n",
            "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer",
        ),
        (
            "SPARK_COUNT=0\nVISION=spark\nENGRAM_PLACEMENT=spark\nENGRAM_WARM=on\n",
            "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on",
        ),
    ],
)
def test_v41_spark_placement_fails_closed_before_vision_and_planner_when_spark_count_zero(
    tmp_path: Path,
    extra_keys: str,
    expected_error: str,
) -> None:
    """Fix #407 G4: SPARK_COUNT=0 + VISION=spark must fail closed with the exact placement refusal ahead of planner/vision."""
    result = _family_launch_result(
        tmp_path,
        {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash",
        extra_keys,
        extra_args=("--wip", "v41-zero-sparks"),
    )
    assert result.returncode == 2, result.stderr
    assert expected_error in result.stderr, result.stderr
    assert "docker run" not in result.stderr, result.stderr


@pytest.mark.parametrize("graphs,buckets,expect_err", [
    ("on", None, None),
    ("on", "on", None),
    ("off", "auto", None),
])
def test_kimi_k3_decode_graph_buckets_qualified_forwards_explicit_values(tmp_path, graphs, buckets, expect_err):
    # Kimi K3 / K3.1 is qualified (#316): unset reaches serve-kimi as its auto default
    # (buckets on when every *_live twin/ABI is present); explicit values are forwarded.
    config = {"model_type": "kimi_k3", "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 93,
        "first_k_dense_replace": 1, "moe_layer_freq": 1}}
    keys = (
        f"SPARK_COUNT=6\nRTX_GPUS=2\nCOORDINATOR_GPUS=0,1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
        f"DECODE_GRAPHS={graphs}\n"
    )
    keys += "".join(f"SPARK_{rank}_HOST=h{rank}\nSPARK_{rank}_LANE_A=10.0.0.{rank + 1}\n" for rank in range(1, 6))
    if buckets is not None:
        keys += f"DECODE_GRAPH_BUCKETS={buckets}\n"
    result = _family_launch_result(
        tmp_path, config, "test/Kimi-K3", keys,
        extra_args=("--wip", "kimi-buckets"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_budget_bytes": 108 << 30},
    )
    if expect_err is not None:
        assert result.returncode == 2, result.stderr
        assert expect_err in result.stderr, result.stderr
        assert "serve-kimi --snapshot" not in result.stderr
        return
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-kimi --snapshot" in line)
    if buckets is None:
        assert "--decode-graph-buckets" not in serve
    else:
        assert _kv_flag(serve, "--decode-graph-buckets") == buckets


@pytest.mark.parametrize("rtx", [1, 2])
@pytest.mark.parametrize("rows,concurrency", [("auto", 16), ("1", 1), ("16", 16), ("32", 32), ("64", 16)])
def test_dense_qwen_decode_rows_are_forwarded_without_changing_default(tmp_path, rtx, rows, concurrency):
    result = _family_launch_result(tmp_path, DENSE_CONFIG, "Qwen/Qwen3.5-9B",
        f"RTX_GPUS={rtx}\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nCONCURRENCY={concurrency}\nDECODE_ROWS={rows}\n",
        extra_args=("--wip", "dense-rows"), encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0})
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    assert f"--decode-rows {rows}" in plan, plan
    launch = next(line for line in lines if "cuteafd serve-qwen35" in line)
    if rows == "auto":
        assert "--decode-rows" not in launch, launch
    else:
        assert f"--decode-rows {rows}" in launch and launch.count("--decode-rows") == 1, launch


@pytest.mark.parametrize("family,setting", [
    ("qwen4", "i4m"),
    ("qwen4", "i8:i4m"),
    ("qwen4_moe", "i4m"),
    ("qwen3_5", "i8:i4m"),
])
def test_qwen4_and_dense_qwen_bms_kv_cache_reaches_plan_and_serve(tmp_path, family, setting):
    """#412: `qwen4`, `qwen4_moe`, and `qwen3_5` accept unrotated BMS `GQA_KV_CACHE=i4m`/`i8:i4m`,
    run the settings-only P3-D preflight, and forward `--gqa-kv-cache` to both plan and serve."""
    if family == "qwen4_moe":
        config = _qwen4_moe_config()
        model = "Qwen/Qwen4-35B-A3B-FP8"
        serve_marker = "serve-qwen4 --snapshot"
        extra_args = ()
        encoder_plan = None
    elif family == "qwen4":
        config = SPLIT_CONFIGS["qwen4"]
        model = "Qwen/Qwen3.8-Flash-Next"
        serve_marker = "serve-qwen4 --snapshot"
        extra_args = ()
        encoder_plan = None
    else:
        config = DENSE_CONFIG
        model = "Qwen/Qwen3.5-9B"
        serve_marker = "serve-qwen35 --snapshot"
        extra_args = ("--wip", "dense-bms-test")
        encoder_plan = {"placement_supported": True, "fits": True, "spark_ranks": 0}
    keys = (
        f"RTX_GPUS=1\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\n"
        f"{'' if family == 'qwen3_5' else 'EXPERT_BACKEND=local\n'}"
        f"GQA_KV_CACHE={setting}\n"
    )
    result = _family_launch_result(
        tmp_path, config, model, keys, extra_args=extra_args, encoder_plan=encoder_plan
    )
    assert result.returncode == 0, result.stderr
    assert "cuteafd-p3d-kv-check.config" in result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if serve_marker in line)
    assert _kv_flag(plan, "--gqa-kv-cache") == setting
    assert _kv_flag(serve, "--gqa-kv-cache") == setting
    assert _kv_flag(serve, "--prefix-point-boundaries") == (None if family == "qwen4_moe" else "1")


def test_qwen_chat_boundary_can_be_disabled(tmp_path):
    result = _family_launch_result(
        tmp_path, SPLIT_CONFIGS["qwen4"], "Qwen/Qwen3.8-Flash-Next",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nPREFIX_POINT_BOUNDARIES=0\n",
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert _kv_flag(serve, "--prefix-point-boundaries") == "0"



@pytest.mark.parametrize("family,setting", [
    ("qwen4", "i4mr"),
    ("qwen4", "i8:i4mr"),
    ("qwen4_moe", "i8:i4mr"),
    ("qwen3_5", "i8:i4mr"),
])
def test_qwen4_moe_and_dense_qwen_refuse_rotated_bms_before_launch(tmp_path, family, setting):
    config = SPLIT_CONFIGS["qwen4"] if family == "qwen4" else (_qwen4_moe_config() if family == "qwen4_moe" else DENSE_CONFIG)
    model = "Qwen/Qwen3.8-Flash-Next" if family == "qwen4" else ("Qwen/Qwen4-35B-A3B-FP8" if family == "qwen4_moe" else "Qwen/Qwen3.5-9B")
    result = _family_launch_result(tmp_path, config, model, f"SPARK_COUNT=0\nSPECULATOR=off\nGQA_KV_CACHE={setting}\n")
    assert result.returncode == 2
    assert f"GQA_KV_CACHE={setting} is not a {family} KV cache format" in result.stderr
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("label,layout_keys,gpus,setting,expected_spec", [
    ("1rtx-i4mr-off", "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\n", (0,), "i4mr", "off"),
    ("1rtx-i4mr-pair-auto", "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", (0,), "i4mr:i4mr", "dflash2"),
    ("1rtx-i4mr-dflash2", "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=dflash2\n", (0,), "i4mr", "dflash2"),
    ("2rtx-i4mr-auto", "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n", (0, 1), "i4mr", "dflash2"),
    ("coord-pair-i4mr-dflash2", "COORDINATOR_GPUS=0,1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=dflash2\n", (0, 1), "i4mr", "dflash2"),
    ("1rtx-spark1-i4mr-off", "RTX_GPUS=1\nSPARK_COUNT=1\nEXPERT_BACKEND=auto\nSPECULATOR=off\n", (0,), "i4mr", "off"),
    ("1rtx-spark1-i4mr-auto", "RTX_GPUS=1\nSPARK_COUNT=1\nEXPERT_BACKEND=auto\n", (0,), "i4mr", "off"),
    ("1rtx-spark1-i4mr-dflash2", "RTX_GPUS=1\nSPARK_COUNT=1\nEXPERT_BACKEND=auto\nSPECULATOR=dflash2\n", (0,), "i4mr", "dflash2"),
    ("1rtx-spark8-i4mr-auto", "RTX_GPUS=1\nSPARK_COUNT=8\nEXPERT_BACKEND=auto\n", (0,), "i4mr", "off"),
    ("2rtx-spark2-i4mr-dflash2", "RTX_GPUS=2\nSPARK_COUNT=2\nEXPERT_BACKEND=auto\nSPECULATOR=dflash2\n", (0, 1), "i4mr", "dflash2"),
])
def test_qwen4_moe_rotated_i4mr_reaches_plan_and_serve(tmp_path, label, layout_keys, gpus, setting, expected_spec):
    """#493, #788: Qwen4 MoE accepts GQA_KV_CACHE=i4mr (and i4mr:i4mr) across 1x/2x RTX and 0..=8 Sparks:
    SPECULATOR=auto resolves to dflash2 on qualified 0-Spark layouts and off on Spark layouts (while
    explicit SPECULATOR=dflash2 or off are accepted across 0..=8 Sparks), validated via P3-D preflight,
    and forwarded with `--gqa-kv-cache i4mr`."""
    keys = f"{layout_keys}VISION=off\nGQA_KV_CACHE={setting}\n"
    result = _family_launch_result(tmp_path / label, _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8", keys,
                                   physical_gpus=gpus, root_launcher=True)
    assert result.returncode == 0, (label, result.stderr)
    assert "cuteafd-p3d-kv-check.config" in result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert _kv_flag(plan, "--gqa-kv-cache") == "i4mr"
    assert _kv_flag(serve, "--gqa-kv-cache") == "i4mr"
    if expected_spec == "dflash2":
        assert _kv_flag(serve, "--draft").endswith(QWEN_MOE_DFLASH2)
        assert _kv_flag(plan, "--drafter-snapshot").endswith(QWEN_MOE_DFLASH2)
    else:
        assert "--draft" not in serve


@pytest.mark.parametrize("label,kv,extra_keys,expected_err", [
    ("i4mr-mtp", "i4mr", "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=mtp\n", "refuses native MTP"),
    ("i4m-mtp", "i4m", "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=mtp\n", "refuses native MTP"),
    ("i8-i4m-mtp", "i8:i4m", "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=mtp\n", "refuses native MTP"),
    ("i4mr-decode-rows-128", "i4mr", "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nDECODE_ROWS=128\n", "supported up to 64"),
    ("i4m-decode-rows-128", "i4m", "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nDECODE_ROWS=128\n", "supported up to 64"),
    ("i4mr-buckets-on", "i4mr", "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nDECODE_GRAPH_BUCKETS=on\n", "live decode is unqualified"),
    ("i4m-buckets-on", "i4m", "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nDECODE_GRAPH_BUCKETS=on\n", "live decode is unqualified"),
])
def test_qwen4_moe_bms_refuses_out_of_scope_tuples_at_p3d_preflight(tmp_path, label, kv, extra_keys, expected_err):
    result = _family_launch_result(
        tmp_path / label,
        _qwen4_moe_config(),
        "Qwen/Qwen4-35B-A3B-FP8",
        f"VISION=off\nGQA_KV_CACHE={kv}\n{extra_keys}",
        physical_gpus=(0, 1),
    )
    assert result.returncode == 2, (label, result.returncode, result.stderr)
    assert expected_err in result.stderr, (label, result.stderr)
    assert "docker run -d" not in result.stderr


@pytest.mark.parametrize("config,model", [
    (DENSE_27B_CONFIG, "Qwen/Qwen3.8-27B-FP8"),
    (DENSE_CONFIG, "Qwen/Qwen3.5-9B"),
])
@pytest.mark.parametrize("setting", ["i4mr", "i4mr:i4mr"])
def test_dense_qwen_1rtx_rotated_i4mr_reaches_plan_and_serve(tmp_path, config, model, setting):
    """#493 Wave 1: 1×RTX dense Qwen3.8-27B and Qwen3.5-9B accept GQA_KV_CACHE=i4mr (and i4mr:i4mr),
    validate via settings-only P3-D preflight, and forward `--gqa-kv-cache i4mr` to plan and serve."""
    keys = f"RTX_GPUS=1\nSPARK_COUNT=0\nSPECULATOR=off\nVISION=off\nGQA_KV_CACHE={setting}\n"
    result = _family_launch_result(
        tmp_path,
        config,
        model,
        keys,
        extra_args=("--wip", "dense-i4mr-test"),
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0},
    )
    assert result.returncode == 0, result.stderr
    assert "cuteafd-p3d-kv-check.config" in result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen35 --snapshot" in line)
    assert _kv_flag(plan, "--gqa-kv-cache") == "i4mr"
    assert _kv_flag(serve, "--gqa-kv-cache") == "i4mr"


DENSE_4B_UNCERTIFIED_CONFIG = {
    **DENSE_CONFIG,
    "text_config": {
        **DENSE_CONFIG["text_config"],
        "hidden_size": 2560,
        "intermediate_size": 9216,
    },
}


@pytest.mark.parametrize("label,config,model,extra_keys,expected_err", [
    ("qwen35_4b_uncertified_1rtx", DENSE_4B_UNCERTIFIED_CONFIG, "Qwen/Qwen3.5-4B", "RTX_GPUS=1\nSPECULATOR=off\n", "BMS page format"),
    ("qwen35_9b_2rtx", DENSE_CONFIG, "Qwen/Qwen3.5-9B", "RTX_GPUS=2\nSPECULATOR=off\n", "BMS page format"),
    ("qwen35_9b_coord_pair", DENSE_CONFIG, "Qwen/Qwen3.5-9B", "COORDINATOR_GPUS=0,1\nSPECULATOR=off\n", "BMS page format"),
    ("qwen35_9b_mtp", DENSE_CONFIG, "Qwen/Qwen3.5-9B", "RTX_GPUS=1\nSPECULATOR=mtp\n", "refuses native MTP"),
    ("qwen35_9b_decode_rows_128", DENSE_CONFIG, "Qwen/Qwen3.5-9B", "RTX_GPUS=1\nSPECULATOR=off\nDECODE_ROWS=128\n", "supported up to 64"),
    ("qwen38_2rtx", DENSE_27B_CONFIG, "Qwen/Qwen3.8-27B-FP8", "RTX_GPUS=2\nSPECULATOR=off\n", "BMS page format"),
    ("qwen38_coord_pair", DENSE_27B_CONFIG, "Qwen/Qwen3.8-27B-FP8", "COORDINATOR_GPUS=0,1\nSPECULATOR=off\n", "BMS page format"),
    ("qwen38_mtp", DENSE_27B_CONFIG, "Qwen/Qwen3.8-27B-FP8", "RTX_GPUS=1\nSPECULATOR=mtp\n", "refuses native MTP"),
    ("qwen38_decode_rows_128", DENSE_27B_CONFIG, "Qwen/Qwen3.8-27B-FP8", "RTX_GPUS=1\nSPECULATOR=off\nDECODE_ROWS=128\n", "supported up to 64"),
])
def test_dense_qwen_i4mr_refuses_out_of_scope_tuples_at_p3d_preflight(
    tmp_path, label, config, model, extra_keys, expected_err
):
    """#493 Wave 1: uncertified dense widths (4B), 2×RTX (RTX_GPUS=2 or COORDINATOR_GPUS=0,1),
    native MTP, and DECODE_ROWS>64 all fail closed during settings-only P3-D preflight before
    starting or stopping any service."""
    result = _family_launch_result(
        tmp_path,
        config,
        model,
        f"SPARK_COUNT=0\nVISION=off\nGQA_KV_CACHE=i4mr\n{extra_keys}",
        encoder_plan={"placement_supported": True, "fits": True, "spark_ranks": 0},
    )
    assert result.returncode == 2, (label, result.stderr)
    assert expected_err in result.stderr, (label, result.stderr)
    assert "P3-D KV cache selection refused by the plan above; nothing was stopped" in result.stderr
    assert "docker run -d" not in result.stderr


MINIMAX_M3_CONFIG = {
    "model_type": "minimax_m3_vl",
    "text_config": {"num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
}


@pytest.mark.parametrize("setting", ["i4mr", "i4mr:i4mr"])
def test_wave2_minimax_rotated_i4mr_reaches_plan_and_serve(tmp_path, setting):
    """#493 Wave 2: MiniMax-M3 accepts GQA_KV_CACHE=i4mr (and i4mr:i4mr), validates via P3-D
    settings-only preflight, and forwards `--gqa-kv-cache i4mr` to plan and serve."""
    keys = f"SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nGQA_KV_CACHE={setting}\n"
    result = _family_launch_result(
        tmp_path, MINIMAX_M3_CONFIG, "MiniMaxAI/MiniMax-M3.1-Flash", keys,
        extra_args=("--wip", "minimax-i4mr-test"),
    )
    assert result.returncode == 0, result.stderr
    assert "cuteafd-p3d-kv-check.config" in result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in result.stderr.splitlines() if "serve-minimax --snapshot" in line)
    assert _kv_flag(plan, "--gqa-kv-cache") == "i4mr"
    assert _kv_flag(serve, "--gqa-kv-cache") == "i4mr"


def test_wave2_minimax_refuses_i8_i4mr_and_wide_decode_before_launch(tmp_path):
    """#493 Wave 2: MiniMax-M3 keeps i8:i4mr refused in family-keys and DECODE_ROWS>64 refused at P3-D preflight."""
    bad_fmt_dir = tmp_path / "bad_fmt"
    bad_fmt_dir.mkdir()
    bad_fmt = _family_launch_result(
        bad_fmt_dir, MINIMAX_M3_CONFIG, "MiniMaxAI/MiniMax-M3.1-Flash",
        "SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nGQA_KV_CACHE=i8:i4mr\n",
    )
    assert bad_fmt.returncode == 2
    assert "GQA_KV_CACHE=i8:i4mr is not a minimax_m3 KV cache format" in bad_fmt.stderr
    assert "docker run -d" not in bad_fmt.stderr

    bad_rows_dir = tmp_path / "bad_rows"
    bad_rows_dir.mkdir()
    bad_rows = _family_launch_result(
        bad_rows_dir, MINIMAX_M3_CONFIG, "MiniMaxAI/MiniMax-M3.1-Flash",
        "SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nGQA_KV_CACHE=i4mr\nDECODE_ROWS=128\n",
    )
    assert bad_rows.returncode == 2
    assert "BMS KV pages need DECODE_ROWS of at most 64 (got 128)" in bad_rows.stderr
    assert "P3-D KV cache selection refused by the plan above; nothing was stopped" in bad_rows.stderr
    assert "docker run -d" not in bad_rows.stderr


@pytest.mark.parametrize("model_type,model_id", [
    ("mimo_v2_flash", "XiaomiMiMo/MiMo-V2.6-Flash-MOPD"),
    ("mimo_v2", "XiaomiMiMo/MiMo-V2.6-Pro-MOPD"),
])
def test_wave2_mimo_rotated_i8_i4mr_reaches_plan_and_serve_and_refuses_i4mr(tmp_path, model_type, model_id):
    """#493 Wave 2: MiMo-V2 Flash and Pro accept V-only GQA_KV_CACHE=i8:i4mr, forward
    `--gqa-kv-cache i8:i4mr` to plan and serve, keep default i8 unchanged when unset, and refuse
    full K+V i4mr before launch."""
    config = {"model_type": model_type, "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    base = "SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    ok = _family_launch_result(ok_dir, config, model_id, base + "GQA_KV_CACHE=i8:i4mr\n")
    assert ok.returncode == 0, ok.stderr
    plan = next(line for line in ok.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in ok.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert _kv_flag(plan, "--gqa-kv-cache") == "i8:i4mr"
    assert _kv_flag(serve, "--gqa-kv-cache") == "i8:i4mr"

    default_dir = tmp_path / "default"
    default_dir.mkdir()
    default_res = _family_launch_result(default_dir, config, model_id, base)
    assert default_res.returncode == 0, default_res.stderr
    default_plan = next(line for line in default_res.stderr.splitlines() if "cuteafd plan" in line and "--deployment" in line)
    default_serve = next(line for line in default_res.stderr.splitlines() if "serve-mimo --snapshot" in line)
    assert _kv_flag(default_plan, "--gqa-kv-cache") == "i8"
    assert _kv_flag(default_serve, "--gqa-kv-cache") is None

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    bad = _family_launch_result(bad_dir, config, model_id, base + "GQA_KV_CACHE=i4mr\n")
    assert bad.returncode == 2
    assert "GQA_KV_CACHE=i4mr is not a mimo_v2 KV cache format" in bad.stderr
    assert "docker run -d" not in bad.stderr


@pytest.mark.parametrize("profile,gpus,sparks,tp_role", [
    ("min", (0,), 3, "tp3"),
    ("max", (0, 1), 6, "tp6"),
])
def test_v41_flash_1214_starting_configs_dispatch_dry_run_and_launch(
    tmp_path: Path, profile: str, gpus: tuple[int, ...], sparks: int, tp_role: str,
) -> None:
    """#808: official DeepSeek-V4.1-Flash-1214 min/max configs dispatch to deepseek_v41,
    pass --dry-run, and launch with bundled dSpark, Spark vision, and auto Engram/host-cache."""
    example = ROOT / f"examples/configs/v41-flash-1214-{profile}.config"
    raw = example.read_text()
    values = dict(line.split("=", 1) for line in raw.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    model = values["MODEL_ID"]
    revision = values["MODEL_REVISION"]
    assert model == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert revision == "8108c1f477ea07125394e8be834696f6f9b13cfe"

    # 1. Thin run.sh dispatcher recognizes 1214 at its exact pinned revision.
    dispatch_dir = tmp_path / "dispatch"
    dispatch_dir.mkdir()
    repo, hf = _repo(dispatch_dir), dispatch_dir / "hf"
    _snapshot(hf, model, {"model_type": "deepseek_v41"}, revision)
    dispatch = _run(repo, hf, "--config", str(example), "--dry-run")
    assert dispatch.returncode == 0, dispatch.stderr
    assert dispatch.stdout == f"run-family --config {example} --family deepseek_v41 --dry-run\n"

    # 2. Full run-family.sh --dry-run and launch paths with real starting-config keys.
    staged_keys = "\n".join(
        line.replace("REPLACE-ME-spark-", "spark-")
        for line in raw.splitlines()
        if line and not line.startswith("#")
        and not line.startswith(("MODEL_ID=", "MODEL_REVISION="))
    ) + "\n"
    common_env = {
        "STUB_SPARK_ROLES": tp_role,
        "STUB_SERVED_MODEL_ID": model,
    }
    spark_vision_plan = {
        "placement_supported": True,
        "fits": True,
        "encoder_plan_hash": "ab" * 32,
        "encoder": {"kind": {"kind": "spark", "rank": 0}, "replicas": []},
    }
    dry_dir = tmp_path / "dry"
    dry_dir.mkdir()
    dry = _family_launch_result(
        dry_dir, {"model_type": "deepseek_v41"}, model, staged_keys,
        physical_gpus=gpus, root_launcher=True,
        extra_args=("--wip", f"v41-1214-{profile}", "--dry-run"),
        extra_env=common_env,
        encoder_plan=spark_vision_plan,
    )
    assert dry.returncode == 0, dry.stderr
    assert "Dry-run checks passed for native V4.1; no services changed." in dry.stdout
    assert f"Spark ranks: {sparks};" in dry.stdout
    assert f"Spark TP: {sparks}" in dry.stdout
    assert f"Spark image must advertise V41 expert role: {tp_role}" in dry.stdout
    assert "host cache placement: auto; engram placement: auto" in dry.stdout
    assert "docker run -d" not in dry.stderr

    live_dir = tmp_path / "live"
    live_dir.mkdir()
    live = _family_launch_result(
        live_dir, {"model_type": "deepseek_v41"}, model, staged_keys,
        physical_gpus=gpus, root_launcher=True,
        extra_args=("--wip", f"v41-1214-{profile}"),
        extra_env=common_env,
        encoder_plan=spark_vision_plan,
    )
    assert live.returncode == 0, live.stderr
    plan = next(line for line in live.stderr.splitlines() if " plan " in line and "--deployment" in line)
    serve = next(line for line in live.stderr.splitlines() if "serve-native" in line and "--snapshot" in line)
    assert _kv_flag(plan, "--vision") == "spark"
    assert _kv_flag(plan, "--audio") == "off"
    assert _kv_flag(plan, "--rtx") == str(len(gpus))
    assert _kv_flag(plan, "--spark-ranks") == str(sparks)
    assert _kv_flag(plan, "--pool-tokens") == "0"
    assert _kv_flag(plan, "--speculator") == "dspark"
    assert _kv_flag(plan, "--host-cache-bytes") == "auto"
    assert "--engram-placement" not in plan and "--host-cache-placement" not in plan
    assert "--dspark" in serve
    assert _kv_flag(serve, "--vision") == "spark"
    assert _kv_flag(serve, "--rtx-gpus") == str(len(gpus))
    assert _kv_flag(serve, "--pool-tokens") == "0"
    assert _kv_flag(serve, "--host-cache-bytes") == "auto"
    assert "--engram-placement" not in serve and "--host-cache-placement" not in serve
    if len(gpus) == 2:
        assert "--tp2-dspark-experts" in serve
    else:
        assert "--tp2-dspark-experts" not in serve


@pytest.mark.parametrize("profile,value,expected", [
    ("transport-timing", "3", True), ("transport-timing", "  ", False), ("", "3", False)])
def test_spark_ring_profile_reaches_plan_and_both_roles(tmp_path, profile, value, expected):
    config = {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}
    result = _family_launch_result(
        tmp_path, config, "test/mimo",
        "SPARK_COUNT=1\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
        + (f"PROFILE={profile}\n" if profile else ""),
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready", "CUTEAFD_VERBS_HOST_RING_DEPTH": value,
                   "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES": "16777216"})
    assert result.returncode == 0, result.stderr
    for marker in ("cuteafd plan", "serve-mimo --snapshot", "cuteafd expertd-native"):
        line = next(line for line in result.stderr.splitlines() if marker in line)
        assert line.count("CUTEAFD_VERBS_HOST_RING_DEPTH=") == int(expected), line
        assert line.count("CUTEAFD_VERBS_HOST_RING_SLOT_BYTES=16777216") == int(bool(profile)), line


def _qwen4_moe_fp8_config():
    fixture = ROOT / "rust/crates/cuteafd-loader/tests/fixtures/qwen4_moe_fp8_first_expert.json"
    return dict(_qwen4_moe_config(), quantization_config=json.loads(fixture.read_text())["quantization_config"])


@pytest.mark.parametrize("family,serve,world", [("glm5", "serve-glm", 4), ("glm5_flash", "serve-glmf", 2),
                                                 ("mimo_v2", "serve-mimo", 2), ("step5", "serve-step5", 3),
                                                 ("qwen4_moe", "serve-qwen4", 2)])
@pytest.mark.parametrize("depth,floor", [(None, None), ("2", "4097"), ("3", "16777216")])
def test_spark_ring_profile_reaches_every_spark_role(tmp_path, family, serve, world, depth, floor):
    keys = ("CUTEAFD_VERBS_HOST_RING_DEPTH", "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES")
    overrides = dict(zip(keys, (depth, floor))) if depth else {}
    result = _family_launch_result(
        tmp_path, {
            "qwen4_moe": _qwen4_moe_fp8_config(),
            "glm5_flash": GLMF_CONFIG,
            "glm5": {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3},
            "mimo_v2": {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]},
            "step5": {"model_type": "step5_vl", "text_config": {"model_type": "step5", "num_hidden_layers": 92,
                                                                 "moe_layer_list": list(range(3, 91))}},
        }[family], "test/" + family,
        f"RTX_GPUS=1\nSPARK_COUNT={world}\nEXPERT_BACKEND=spark\nSPECULATOR=off\n"
        "VISION=off\nAUDIO=off\nPROFILE=transport-timing\n",
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready", **overrides})
    assert result.returncode == 0, result.stderr
    for marker, count in [("cuteafd plan", 1), (f"cuteafd {serve} ", 1), ("cuteafd expertd-native", world)]:
        lines = [line for line in result.stderr.splitlines() if marker in line]
        assert len(lines) == count, result.stderr
        if marker == "cuteafd expertd-native":
            assert {(_kv_flag(line, "--rank"), _kv_flag(line, "--world")) for line in lines} == {
                (str(rank), str(world)) for rank in range(world)
            }
        for line in lines:
            for key in keys:
                assert line.count(key + "=") == int(bool(depth)), line
                if depth:
                    assert f"{key}={overrides[key]}" in line, line


@pytest.mark.parametrize("reserve", ["0", "1MiB"])
@pytest.mark.parametrize("family,config,world,serve", [
    ("mimo", {"model_type": "mimo_v2_flash", "num_hidden_layers": 2, "moe_layer_freq": [0, 1]}, 2, "serve-mimo"),
    ("glm5", {"model_type": "glm_moe_dsa", "num_hidden_layers": 4, "first_k_dense_replace": 3}, 4, "serve-glm"),
    ("glm5_flash", GLMF_CONFIG, 2, "serve-glmf"),
    ("step5", {"model_type": "step5_vl", "text_config": {"model_type": "step5", "num_hidden_layers": 92,
               "moe_layer_list": list(range(3, 91))}}, 3, "serve-step5"),
])
def test_spark_process_override_reaches_every_expert_worker(tmp_path, reserve, family, config, world, serve):
    result = _family_launch_result(
        tmp_path, config, "test/" + family,
        f"RTX_GPUS=1\nSPARK_COUNT={world}\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
        f"SPARK_RESERVE={reserve}\nPROFILE=transport-timing\n",
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready",
                   "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES": "67108864"})
    assert result.returncode == 0, result.stderr
    for marker, count in (("cuteafd plan", 1), (f"{serve} --snapshot", 1), ("expertd-native --snapshot", world)):
        lines = [line for line in result.stderr.splitlines() if marker in line]
        assert len(lines) == count, result.stderr
        for line in lines:
            assert line.count("--spark-reserve") == 1 and f"--spark-reserve {reserve}" in line, line
            assert line.count("CUTEAFD_VERBS_HOST_RING_SLOT_BYTES=67108864") == 1, line


@pytest.mark.parametrize("key", ["CUTEAFD_VERBS_HOST_RING_DEPTH", "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES"])
def test_spark_ring_profile_rejects_v41_before_early_dispatch(tmp_path, key):
    result = _family_launch_result(tmp_path, {"model_type": "deepseek_v41"},
        "deepseek-ai/DeepSeek-V4.1-Flash", "PROFILE=transport-timing\n", extra_env={key: "2"})
    assert result.returncode == 2, result.stderr
    assert f"{key} is unsupported for deepseek_v41 transport profiling" in result.stderr
    assert "cuteafd plan" not in result.stderr and "docker run -d" not in result.stderr


@pytest.mark.parametrize("method", [None, "awq"])
def test_spark_ring_profile_rejects_unsupported_qwen_format(tmp_path, method):
    config = _qwen4_moe_config()
    if method:
        config["quantization_config"] = {"quant_method": method}
    result = _family_launch_result(tmp_path, config, "Qwen/Qwen4-35B-A3B-FP8",
        "PROFILE=transport-timing\n", extra_env={"CUTEAFD_VERBS_HOST_RING_DEPTH": "2"})
    assert result.returncode == 2, result.stderr
    assert "require a Qwen4 MoE FP8, EXL3 or FITQ checkpoint" in result.stderr
    assert "cuteafd plan" not in result.stderr and "docker run -d" not in result.stderr


def test_release_deployment_spark_roles_handles_engram_table_only_and_hybrid(tmp_path):
    """Item #954 PR 1: family-keys.sh recognizes SparkRankRoles.engram cleanly and keeps generic --engram-peers gated."""
    source = (ROOT / "scripts/lib/family-keys.sh").read_text()
    fns = []
    match_arr = re.search(r"^ENGRAM_PEERS_SUPPORTED_FAMILIES=\(.*?\)$", source, re.MULTILINE)
    assert match_arr, "missing ENGRAM_PEERS_SUPPORTED_FAMILIES declaration"
    fns.append(match_arr.group())
    for name in (
        "family_supports_engram_peers",
        "release_deployment_spark_roles",
        "release_spark_role_has_experts",
        "release_spark_role_has_engram",
        "release_spark_role_has_transport_worker",
        "release_spark_role_ready_marker",
        "release_spark_role_budget",
    ):
        match = re.search(rf"^{name}\(\) \{{\n.*?^\}}$", source, re.MULTILINE | re.DOTALL)
        assert match, f"missing function {name}"
        fns.append(match.group())

    # Verify family_supports_engram_peers enables qwen4, qwen4_moe, and hy4_flash while keeping
    # all other generic families gated.
    gate_script = "\n".join(fns[:2]) + r'''
for fam in qwen4 qwen4_moe hy4_flash; do
  if ! family_supports_engram_peers "$fam"; then
    printf 'expected supported: %s\n' "$fam" >&2
    exit 1
  fi
done
for fam in hy4 glm5_flash mimo_v2 ernie55_flash deepseek_v4; do
  if family_supports_engram_peers "$fam"; then
    printf 'unexpectedly supported: %s\n' "$fam" >&2
    exit 1
  fi
done
'''
    gate_res = subprocess.run(["bash", "-euc", gate_script], capture_output=True, text=True)
    assert gate_res.returncode == 0, gate_res.stderr

    def run_check(deployment: dict, inventory: int) -> subprocess.CompletedProcess[str]:
        plan_path = tmp_path / "deployment.json"
        plan_path.write_text(json.dumps(deployment))
        script = "\n".join(fns) + r'''
release_die() { printf '%s\n' "$*" >&2; exit 1; }
get() {
  local idx="${1#SPARK_}"
  idx="${idx%%_*}"
  case "$1" in
    SPARK_*_HOST) printf 'spark%s' "$idx" ;;
    SPARK_*_LANE_A) printf '10.0.0.%s' "$((10 + idx))" ;;
    *) ;;
  esac
}
plan="$(cat "$1")"
release_deployment_spark_roles "$plan" "$2"
printf 'expert_world=%s engram_world=%s transport_world=%s\n' "$spark_expert_world" "$spark_engram_world" "$spark_transport_world"
printf 'workers=%s\n' "${spark_worker_ranks[*]-}"
printf 'experts=%s\n' "${spark_expert_ranks[*]-}"
printf 'engram=%s\n' "${spark_engram_ranks[*]-}"
for r in ${spark_worker_ranks[@]+"${spark_worker_ranks[@]}"}; do
  printf 'rank%s_marker=%s\n' "$r" "$(release_spark_role_ready_marker "$plan" "$r")"
done
'''
        return subprocess.run(
            ["bash", "-euc", script, "engram-roles-test", str(plan_path), str(inventory)],
            capture_output=True, text=True,
        )

    def devices(count: int) -> dict:
        return {"devices": [{"kind": "spark", "index": i, "worker_budget_bytes": 64 << 30} for i in range(count)]}

    # 1. Table-only Spark topology: experts=false, engram=true, spark_expert_world=0.
    table_only = {
        "spark_ranks": 2,
        "spark_expert_world": 0,
        "spark_roles": [
            {"rank": 0, "experts": False, "engram": True, "layers": [], "encoder": None, "audio_encoder": None, "drafter": None},
            {"rank": 1, "experts": False, "engram": True, "layers": [], "encoder": None, "audio_encoder": None, "drafter": None},
        ],
        "memory_layout": devices(2),
    }
    res = run_check(table_only, 2)
    assert res.returncode == 0, res.stderr
    assert "expert_world=0 engram_world=2 transport_world=2" in res.stdout
    assert "workers=0 1" in res.stdout
    assert "experts=\n" in res.stdout
    assert "engram=0 1" in res.stdout
    assert "rank0_marker=worker bootstrap ready" in res.stdout
    assert "rank1_marker=worker bootstrap ready" in res.stdout

    # 2. Hybrid topology: experts=true, engram=true across 2 ranks.
    hybrid = {
        "spark_ranks": 2,
        "spark_expert_world": 2,
        "spark_roles": [
            {"rank": 0, "experts": True, "engram": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
            {"rank": 1, "experts": True, "engram": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
        ],
        "memory_layout": devices(2),
    }
    res = run_check(hybrid, 2)
    assert res.returncode == 0, res.stderr
    assert "expert_world=2 engram_world=2 transport_world=2" in res.stdout
    assert "experts=0 1" in res.stdout
    assert "engram=0 1" in res.stdout

    # 3. Backwards compatibility: legacy JSON omitting `engram` key still passes.
    legacy = {
        "spark_ranks": 2,
        "spark_expert_world": 2,
        "spark_roles": [
            {"rank": 0, "experts": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
            {"rank": 1, "experts": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
        ],
        "memory_layout": devices(2),
    }
    res = run_check(legacy, 2)
    assert res.returncode == 0, res.stderr
    assert "expert_world=2 engram_world=0 transport_world=2" in res.stdout

    # 4. Inconsistent hybrid (experts=2, engram=1) and non-contiguous engram rank fail closed.
    bad_hybrid = {
        "spark_ranks": 2,
        "spark_expert_world": 2,
        "spark_roles": [
            {"rank": 0, "experts": True, "engram": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
            {"rank": 1, "experts": True, "engram": False, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
        ],
        "memory_layout": devices(2),
    }
    assert run_check(bad_hybrid, 2).returncode != 0

    bad_noncontig = {
        "spark_ranks": 1,
        "spark_expert_world": 0,
        "spark_roles": [
            {"rank": 1, "experts": False, "engram": True, "layers": [], "encoder": None, "audio_encoder": None, "drafter": None},
        ],
        "memory_layout": devices(2),
    }
    assert run_check(bad_noncontig, 2).returncode != 0


@pytest.mark.parametrize(
    "label,engram_plan",
    [
        (
            "table-only",
            {
                "spark_ranks": 2,
                "spark_expert_world": 0,
                "peers": [],
                "spark_roles": [
                    {"rank": 0, "experts": False, "engram": True, "layers": [], "encoder": None, "audio_encoder": None, "drafter": None},
                    {"rank": 1, "experts": False, "engram": True, "layers": [], "encoder": None, "audio_encoder": None, "drafter": None},
                ],
            },
        ),
        (
            "hybrid",
            {
                "spark_ranks": 2,
                "spark_expert_world": 2,
                "peers": ["10.0.0.1:19441", "10.0.0.2:19441"],
                "spark_roles": [
                    {"rank": 0, "experts": True, "engram": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
                    {"rank": 1, "experts": True, "engram": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
                ],
            },
        ),
    ],
)
def test_run_family_rejects_engram_roles_before_launching_workers_until_cli_wired(tmp_path, label, engram_plan):
    """Non-Engram families (e.g. hy4) remain fail-closed on .engram roles BEFORE starting any Spark workers."""
    hy4_cfg = {
        "model_type": "hy_v4_vl",
        "architectures": ["HYV4VLForConditionalGeneration"],
        "num_hidden_layers": 42,
        "mlp_layer_types": ["dense"] + ["sparse"] * 41,
    }
    result = _family_launch_result(
        tmp_path / label,
        hy4_cfg,
        "tencent/Hunyuan-4",
        "RTX_GPUS=1\nSPARK_COUNT=2\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        encoder_plan=engram_plan,
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready"},
    )
    assert result.returncode != 0, result.stderr
    assert "does not accept --engram-peers in this build" in result.stderr, result.stderr
    assert "expertd-native --snapshot" not in result.stderr, result.stderr
    assert not _coordinator_launches(result.stderr), result.stderr


@pytest.mark.parametrize(
    "family_label,cfg,model",
    [
        ("qwen4", SPLIT_CONFIGS["qwen4"], "Qwen/Qwen3.8-Flash-Next"),
        ("qwen4_moe", _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8"),
    ],
)
@pytest.mark.parametrize(
    "topology,engram_plan,expect_local_experts,expect_peers",
    [
        (
            "table-only",
            {
                "spark_ranks": 2,
                "spark_expert_world": 0,
                "peers": [],
                "spark_roles": [
                    {"rank": 0, "experts": False, "engram": True, "layers": [], "encoder": None, "audio_encoder": None, "drafter": None},
                    {"rank": 1, "experts": False, "engram": True, "layers": [], "encoder": None, "audio_encoder": None, "drafter": None},
                ],
            },
            True,
            None,
        ),
        (
            "hybrid",
            {
                "spark_ranks": 2,
                "spark_expert_world": 2,
                "peers": ["10.0.0.1:19441", "10.0.0.2:19441"],
                "spark_roles": [
                    {"rank": 0, "experts": True, "engram": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
                    {"rank": 1, "experts": True, "engram": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
                ],
            },
            False,
            "10.0.0.1:19441,10.0.0.2:19441",
        ),
    ],
)
def test_qwen4_run_family_emits_role_separated_engram_peers_and_options(
    tmp_path, family_label, cfg, model, topology, engram_plan, expect_local_experts, expect_peers
):
    """Item #954 PR 2: qwen4 and qwen4_moe emit role-separated --peers / --engram-peers and forward ENGRAM_PLACEMENT."""
    result = _family_launch_result(
        tmp_path / f"{family_label}-{topology}",
        cfg,
        model,
        "RTX_GPUS=1\nSPARK_COUNT=2\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\nENGRAM_PLACEMENT=spark\n",
        encoder_plan=engram_plan,
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready"},
    )
    assert result.returncode == 0, result.stderr
    plan_line = next(line for line in result.stderr.splitlines() if "cuteafd plan " in line and "--resolve-settings-only" not in line)
    assert _kv_flag(plan_line, "--engram-placement") == "spark", plan_line
    assert "--engram-warm" not in shlex.split(plan_line), plan_line

    serve_launches = _coordinator_launches(result.stderr)
    assert len(serve_launches) == 1, result.stderr
    serve_argv = serve_launches[0]
    serve_line = shlex.join(serve_argv)
    assert "serve-qwen4" in serve_argv, serve_line
    assert _kv_flag(serve_line, "--engram-placement") == "spark", serve_line
    assert _kv_flag(serve_line, "--engram-peers") == "10.0.0.1:19441,10.0.0.2:19441", serve_line
    assert ("--local-experts" in serve_argv) is expect_local_experts, serve_line
    assert _kv_flag(serve_line, "--peers") == expect_peers, serve_line

    worker_lines = [line for line in result.stderr.splitlines() if "expertd-native --snapshot" in line]
    assert len(worker_lines) == 2, result.stderr
    assert all("--world 2" in line for line in worker_lines), worker_lines


@pytest.mark.parametrize(
    "family_label,cfg,model",
    [
        ("qwen4", SPLIT_CONFIGS["qwen4"], "Qwen/Qwen3.8-Flash-Next"),
        ("qwen4_moe", _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8"),
    ],
)
def test_qwen4_engram_warm_and_fail_closed_conflicts(tmp_path, family_label, cfg, model):
    """Item #954 PR 2: qwen4 / qwen4_moe forward ENGRAM_WARM=on and fail closed on spark+warm / spark+0-sparks."""
    warm_ok = _family_launch_result(
        tmp_path / f"{family_label}-warm",
        cfg,
        model,
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\nENGRAM_WARM=on\n",
    )
    assert warm_ok.returncode == 0, warm_ok.stderr
    plan_line = next(line for line in warm_ok.stderr.splitlines() if "cuteafd plan " in line and "--resolve-settings-only" not in line)
    assert "--engram-warm" in shlex.split(plan_line), plan_line
    serve_argv = _coordinator_launches(warm_ok.stderr)[0]
    serve_line = shlex.join(serve_argv)
    assert "--engram-warm" in serve_argv, serve_line
    assert _kv_flag(serve_line, "--engram-peers") is None, serve_line

    for case_name, extra_keys, expected_err in [
        ("spark-warm", "SPARK_COUNT=2\nEXPERT_BACKEND=spark\nENGRAM_PLACEMENT=spark\nENGRAM_WARM=on\n", "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"),
        ("spark-no-ranks", "SPARK_COUNT=0\nEXPERT_BACKEND=local\nENGRAM_PLACEMENT=spark\n", "ENGRAM_PLACEMENT=spark requires at least one Spark rank"),
    ]:
        bad = _family_launch_result(
            tmp_path / f"{family_label}-{case_name}",
            cfg,
            model,
            f"RTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n{extra_keys}",
        )
        assert bad.returncode != 0, bad.stderr
        assert expected_err in bad.stderr, bad.stderr
        assert not _coordinator_launches(bad.stderr), bad.stderr

    # MAPPED_SCALE_PRELOAD_GIB is V4.1-only and must NOT block Qwen ENGRAM_PLACEMENT=spark.
    preload_ok = _family_launch_result(
        tmp_path / f"{family_label}-spark-preload-ignored",
        cfg,
        model,
        "RTX_GPUS=1\nSPARK_COUNT=2\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\nAUDIO=off\nENGRAM_PLACEMENT=spark\nMAPPED_SCALE_PRELOAD_GIB=4\n",
    )
    assert preload_ok.returncode == 0, preload_ok.stderr
    preload_serve = shlex.join(_coordinator_launches(preload_ok.stderr)[0])
    assert _kv_flag(preload_serve, "--engram-placement") == "spark", preload_serve


@pytest.mark.parametrize(
    "topology,engram_plan,expect_peers",
    [
        (
            "table-only",
            {
                "spark_ranks": 2,
                "spark_expert_world": 0,
                "peers": [],
                "spark_roles": [
                    {"rank": 0, "experts": False, "engram": True, "layers": [], "encoder": None, "audio_encoder": None, "drafter": None},
                    {"rank": 1, "experts": False, "engram": True, "layers": [], "encoder": None, "audio_encoder": None, "drafter": None},
                ],
            },
            None,
        ),
        (
            "hybrid",
            {
                "spark_ranks": 2,
                "spark_expert_world": 2,
                "peers": ["10.0.0.1:19441", "10.0.0.2:19441"],
                "spark_roles": [
                    {"rank": 0, "experts": True, "engram": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
                    {"rank": 1, "experts": True, "engram": True, "layers": [1], "encoder": None, "audio_encoder": None, "drafter": None},
                ],
            },
            "10.0.0.1:19441,10.0.0.2:19441",
        ),
    ],
)
def test_hy4_flash_run_family_emits_role_separated_engram_peers_dfly2_and_options(
    tmp_path, topology, engram_plan, expect_peers
):
    """Item #954 PR 3: hy4_flash emits role-separated --peers / --engram-peers, preserves dfly2, and forwards ENGRAM_PLACEMENT."""
    hy4_flash_cfg = {
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "num_hidden_layers": 42,
        "mlp_layer_types": ["dense"] + ["sparse"] * 41,
        "dfly_num_hidden_layers": 5,
    }
    result = _family_launch_result(
        tmp_path / f"hy4f-{topology}",
        hy4_flash_cfg,
        "tencent/Hunyuan-4-Flash",
        "RTX_GPUS=1\nSPARK_COUNT=2\nEXPERT_BACKEND=spark\nVISION=off\nAUDIO=off\nENGRAM_PLACEMENT=spark\n",
        encoder_plan=engram_plan,
        extra_env={"STUB_WORKER_READY": "worker bootstrap ready"},
    )
    assert result.returncode == 0, result.stderr
    plan_line = next(line for line in result.stderr.splitlines() if "cuteafd plan " in line and "--resolve-settings-only" not in line)
    assert _kv_flag(plan_line, "--engram-placement") == "spark", plan_line
    assert "--engram-warm" not in shlex.split(plan_line), plan_line

    serve_launches = _coordinator_launches(result.stderr)
    assert len(serve_launches) == 1, result.stderr
    serve_argv = serve_launches[0]
    serve_line = shlex.join(serve_argv)
    assert "serve-hy4f" in serve_argv, serve_line
    assert "--dfly2" in serve_argv, f"table-only/hybrid Hy4-flash must preserve bundled dfly2: {serve_line}"
    assert "--local-experts" not in serve_argv, serve_line
    assert _kv_flag(serve_line, "--engram-placement") == "spark", serve_line
    assert _kv_flag(serve_line, "--engram-peers") == "10.0.0.1:19441,10.0.0.2:19441", serve_line
    assert _kv_flag(serve_line, "--peers") == expect_peers, serve_line

    worker_lines = [line for line in result.stderr.splitlines() if "expertd-native --snapshot" in line]
    assert len(worker_lines) == 2, result.stderr
    assert all("--world 2" in line for line in worker_lines), worker_lines


def test_hy4_flash_engram_warm_restart_and_fail_closed_conflicts(tmp_path):
    """Item #954 PR 3: hy4_flash forwards ENGRAM_WARM=on, preserves --restart cleanup, and fails closed on spark+warm / spark+0-sparks."""
    hy4_flash_cfg = {
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "num_hidden_layers": 42,
        "mlp_layer_types": ["dense"] + ["sparse"] * 41,
    }
    warm_ok = _family_launch_result(
        tmp_path / "hy4f-warm",
        hy4_flash_cfg,
        "tencent/Hunyuan-4-Flash",
        "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\nENGRAM_WARM=on\n",
    )
    assert warm_ok.returncode == 0, warm_ok.stderr
    plan_line = next(line for line in warm_ok.stderr.splitlines() if "cuteafd plan " in line and "--resolve-settings-only" not in line)
    assert "--engram-warm" in shlex.split(plan_line), plan_line
    serve_argv = _coordinator_launches(warm_ok.stderr)[0]
    serve_line = shlex.join(serve_argv)
    assert "serve-hy4f" in serve_argv, serve_line
    assert "--engram-warm" in serve_argv, serve_line
    assert _kv_flag(serve_line, "--engram-peers") is None, serve_line

    # --restart from a table-only Hy4-flash --engram-peers container cleans up its old workers cleanly.
    restart_dir = tmp_path / "hy4f-restart"
    restart_dir.mkdir()
    res_restart = _family_launch_result(
        restart_dir,
        hy4_flash_cfg,
        "tencent/Hunyuan-4-Flash",
        "RTX_GPUS=1\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        restart=True,
        previous_cmd=[
            "cuteafd", "serve-hy4f",
            "--engram-peers", "10.0.0.1:19441,10.0.0.2:19441",
        ],
    )
    assert res_restart.returncode == 0, res_restart.stderr
    assert res_restart.stderr.count("cuteafd-spark-expert-h0-19441") == 1, res_restart.stderr
    assert res_restart.stderr.count("cuteafd-spark-expert-h1-19441") == 1, res_restart.stderr

    for case_name, extra_keys, expected_err in [
        ("spark-warm", "SPARK_COUNT=2\nEXPERT_BACKEND=spark\nENGRAM_PLACEMENT=spark\nENGRAM_WARM=on\n", "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"),
        ("spark-no-ranks", "SPARK_COUNT=0\nEXPERT_BACKEND=local\nENGRAM_PLACEMENT=spark\n", "ENGRAM_PLACEMENT=spark requires at least one Spark rank"),
    ]:
        bad = _family_launch_result(
            tmp_path / f"hy4f-{case_name}",
            hy4_flash_cfg,
            "tencent/Hunyuan-4-Flash",
            f"RTX_GPUS=1\nSPECULATOR=off\nVISION=off\nAUDIO=off\n{extra_keys}",
        )
        assert bad.returncode != 0, bad.stderr
        assert expected_err in bad.stderr, bad.stderr
        assert not _coordinator_launches(bad.stderr), bad.stderr


def test_restart_cleans_up_previous_engram_peers_when_new_plan_selects_zero_ranks(tmp_path):
    """Item #954 PR 1: --restart captures old --peers/--engram-peers BEFORE removing the coordinator container."""
    # Case 1: switching from a table-only --engram-peers deployment to EXPERT_BACKEND=local (ranks=0).
    case1 = tmp_path / "local-switch"
    case1.mkdir()
    res1 = _family_launch_result(
        case1,
        _qwen4_moe_config(),
        "Qwen/Qwen4-35B-A3B-FP8",
        "RTX_GPUS=1\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        restart=True,
        previous_cmd=[
            "cuteafd", "serve-qwen4-moe", "--local-experts",
            "--engram-peers", "10.0.0.1:19441,10.0.0.2:19441",
        ],
    )
    assert res1.returncode == 0, res1.stderr
    events1 = (case1 / "coord-events.log").read_text().splitlines()
    assert "inspect" in events1 and "rm" in events1, events1
    assert events1.index("inspect") < events1.index("rm"), f"docker inspect must run before first docker rm -f: {events1}"
    assert res1.stderr.count("cuteafd-spark-expert-h0-19441") == 1, res1.stderr
    assert res1.stderr.count("cuteafd-spark-expert-h1-19441") == 1, res1.stderr
    assert "cuteafd-spark-expert-h2-" not in res1.stderr, res1.stderr

    # Case 2: restarting with SPARK_COUNT=2 and a different EXPERT_PORT=19555 where the new plan
    # selects 0 Spark ranks — old table-only Engram workers on port 19441 must be cleaned up exactly once.
    case2 = tmp_path / "zero-selected-ranks"
    case2.mkdir()
    res2 = _family_launch_result(
        case2,
        _qwen4_moe_config(),
        "Qwen/Qwen4-35B-A3B-FP8",
        "RTX_GPUS=1\nSPARK_COUNT=2\nEXPERT_PORT=19555\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        restart=True,
        previous_cmd=[
            "cuteafd", "serve-qwen4-moe", "--local-experts",
            "--engram-peers", "10.0.0.1:19441,10.0.0.2:19441",
        ],
        deployment_overrides={
            "spark_ranks": 0,
            "spark_expert_world": 0,
            "spark_roles": [],
            "peers": [],
        },
    )
    assert res2.returncode == 0, res2.stderr
    assert res2.stderr.count("cuteafd-spark-expert-h0-19441") == 1, res2.stderr
    assert res2.stderr.count("cuteafd-spark-expert-h1-19441") == 1, res2.stderr
    assert "cuteafd-spark-expert-h2-" not in res2.stderr, res2.stderr

    # Case 3: hybrid previous coordinator carrying both --peers and --engram-peers deduplicates and cleans once.
    case3 = tmp_path / "hybrid-prev"
    case3.mkdir()
    res3 = _family_launch_result(
        case3,
        _qwen4_moe_config(),
        "Qwen/Qwen4-35B-A3B-FP8",
        "RTX_GPUS=1\nEXPERT_BACKEND=local\nSPECULATOR=off\nVISION=off\nAUDIO=off\n",
        restart=True,
        previous_cmd=[
            "cuteafd", "serve-qwen4-moe",
            "--peers", "10.0.0.1:19441",
            "--engram-peers", "10.0.0.1:19441,10.0.0.2:19441",
        ],
    )
    assert res3.returncode == 0, res3.stderr
    assert res3.stderr.count("cuteafd-spark-expert-h0-19441") == 1, res3.stderr
    assert res3.stderr.count("cuteafd-spark-expert-h1-19441") == 1, res3.stderr
    assert "cuteafd-spark-expert-h2-" not in res3.stderr, res3.stderr


NEMOCHONK_MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
NEMOCHONK_KEYS = "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n"


def _nemochonk_config(*, with_mtp: bool = True) -> dict:
    cfg = {
        "dim": 3072,
        "n_layers": 10,
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "vocab_size": 262144,
        "hybrid_layer_pattern": "M-M*EMEM-M",
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3}},
        "moe": {"expert_latent_dim": 768, "expert_hidden_dim": 4096, "num_experts": 512, "num_experts_per_tok": 10},
    }
    if with_mtp:
        cfg["mtp"] = {"n_layers": 1, "depth": 3, "is_moe": True, "shortcut_moe": True}
    return cfg


def test_nemochonk_hugging_face_config_takes_native_fields_from_params_json(tmp_path):
    """A NemoChonk config.json in Hugging Face form lacks the native fields; the family table reads them from params.json."""
    table = ROOT / "scripts" / "lib" / "checkpoint-family.py"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "nemochonk", "architectures": ["NemoChonkForCausalLM"], "hidden_size": 3072}))
    run = lambda *args: subprocess.run(["python3", str(table), *args, str(config)], capture_output=True, text=True, timeout=30)
    refused = run()
    assert refused.returncode != 0 and refused.stdout == ""
    assert "unsupported model_type 'nemochonk'" in refused.stderr
    (tmp_path / "params.json").write_text(json.dumps(_nemochonk_config()))
    # M-M*EMEM-M: seven blocks, routed experts in blocks 2 and 3.
    assert run().stdout.split() == ["nemochonk", "nemochonk", "2", "3"]
    assert run("--onboard", "2").stdout == "2\n"
    assert "checkpoint has 2 routed layers" in run("--onboard", "3").stderr


def _nemochonk_launch(tmp_path: Path, extra: str = "", *, with_mtp: bool = True, mtp_weights: str = "index"):
    cfg = _nemochonk_config(with_mtp=with_mtp)
    ckpt = tmp_path / "nemochonk_ckpt"
    ckpt.mkdir(parents=True)
    (ckpt / "params.json").write_text(json.dumps(cfg))
    if mtp_weights == "index":
        (ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
        ))
    elif mtp_weights == "none":
        (ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {"layers.0.attention.wq.weight": "consolidated-0001-of-0001.safetensors"}}
        ))
    return _family_launch_result(
        tmp_path, cfg, NEMOCHONK_MODEL, NEMOCHONK_KEYS + extra,
        extra_args=("--wip", "nemochonk-test"), checkpoint_source=ckpt,
    )


@pytest.mark.parametrize("profile,concurrency,rows", [("min", 16, 64), ("max", 64, 128)])
def test_nemochonk_qualification_configs(tmp_path, profile, concurrency, rows):
    config = ROOT / f"examples/configs/nemochonk-nano-mxfp4-{profile}.config"
    values = dict(line.split("=", 1) for line in config.read_text().splitlines() if line and not line.startswith("#"))
    assert values.pop("MODEL_ID") == NEMOCHONK_MODEL
    assert values.pop("MODEL_REVISION") == "734979ee6f2e51b194a223139ce58b00f7a6dde2"
    for line in NEMOCHONK_KEYS.splitlines():
        key, value = line.split("=")
        assert values.pop(key) == value
    result = _nemochonk_launch(tmp_path, "".join(f"{k}={v}\n" for k, v in values.items()))
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-nemochonk --snapshot" in line)
    assert f"--max-sequences {concurrency}" in serve and f"--decode-rows {rows}" in serve
    assert "--mtp 3" in serve


def test_nemochonk_explicit_embedding_gpu_does_not_forward_embedding_placement(tmp_path):
    """Review #3357 #3: EMBEDDING=gpu passes validation and never forwards --embedding-placement to serve-nemochonk."""
    result = _nemochonk_launch(tmp_path, "EMBEDDING=gpu\n")
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(line for line in lines if "serve-nemochonk --snapshot" in line)
    assert "--embedding-placement" not in shlex.split(serve), serve

    bad = _nemochonk_launch(tmp_path / "host", "EMBEDDING=host\n")
    assert bad.returncode == 2 and "nemochonk serves GPU token embeddings only" in bad.stderr, bad.stderr
    assert "serve-nemochonk --snapshot" not in bad.stderr


@pytest.mark.parametrize("with_mtp,mtp_weights,extra,want_plan_spec,want_plan_layers,want_serve_mtp", [
    (True, "index", "", "auto", None, "3"),
    (True, "index", "SPECULATOR=auto\n", "auto", None, "3"),
    (True, "index", "SPECULATOR=auto\nSPECULATOR_DEPTH=2\n", "auto", "2", "2"),
    (True, "none", "SPECULATOR=auto\n", "auto", None, "0"),
    (False, "none", "", "auto", None, "0"),
    (True, "index", "SPECULATOR=off\n", "off", "0", "0"),
    (True, "index", "SPECULATOR=mtp\n", "mtp", "3", "3"),
    (True, "index", "SPECULATOR=mtp\nSPECULATOR_DEPTH=2\n", "mtp", "2", "2"),
])
def test_nemochonk_speculator_auto_off_and_mtp_align_plan_and_serve(
    tmp_path, with_mtp, mtp_weights, extra, want_plan_spec, want_plan_layers, want_serve_mtp
):
    """Review #3357 #8: SPECULATOR=auto lets the planner detect MTP (never forcing --native-mtp-layers 0)
    and forwards the planner's resolved --mtp depth (including 0) to serve-nemochonk."""
    result = _nemochonk_launch(tmp_path, extra, with_mtp=with_mtp, mtp_weights=mtp_weights)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in lines if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(plan, "--speculator") == want_plan_spec, plan
    assert _kv_flag(plan, "--native-mtp-layers") == want_plan_layers, plan
    assert _kv_flag(serve, "--mtp") == want_serve_mtp, serve
    assert shlex.split(serve).count("--mtp") == 1, serve


@pytest.mark.parametrize("extra,message", [
    ("SPECULATOR=none\n", "SPECULATOR=none does not apply to nemochonk"),
    ("SPECULATOR=dspark\n", "SPECULATOR=dspark does not apply to nemochonk"),
    ("SPECULATOR=mtp\nSPECULATOR_DEPTH=4\n", "NemoChonk SPECULATOR_DEPTH must be 1 to 3"),
    ("SPECULATOR=auto\nSPECULATOR_DEPTH=4\n", "NemoChonk SPECULATOR_DEPTH must be 1 to 3"),
])
def test_nemochonk_refuses_invalid_speculator_and_depth(tmp_path, extra, message):
    result = _nemochonk_launch(tmp_path, extra)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert "serve-nemochonk --snapshot" not in result.stderr


@pytest.mark.parametrize("launch,name", [(_nemochonk_launch, "NemoChonk"), (_ergo_launch, "Ergo")])
@pytest.mark.parametrize("setting,message", [
    ("PREFIX_PARTIAL=on", "requires exact prefix frontiers"),
    ("PREFILL_WAVES=4", "PREFILL_WAVES must be 1 to 3"),
])
def test_exact_routed_launch_rejects_before_deployment(tmp_path, launch, name, setting, message):
    result = launch(tmp_path, f"RTX_GPUS=1\nSPARK_COUNT=2\n{setting}\n")
    assert result.returncode == 2 and f"{name} {message}" in result.stderr, result.stderr
    assert "--deployment" not in result.stderr


@pytest.mark.parametrize("planned,reason", [
    ("int8", ""),
    ("core:int8,rtx:exact", "the active MTP drafter uses a slot package"),
])
def test_nemochonk_auto_decode_dispatch(tmp_path, planned, reason):
    cfg = _nemochonk_config(with_mtp=True)
    cfg["quantization_config"] = {"quant_method": "fitq"}
    why = f"auto: 16 bits for the experts, because {reason}" if reason else "auto: int8, which this launch can run"
    result = _family_launch_result(
        tmp_path, cfg, "test/nemochonk", "RTX_GPUS=1\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n",
        physical_gpus=(0,), root_launcher=True, extra_env={"STUB_PLAN_EXL3_DECODE": f"{planned}|{why}"},
    )
    assert result.returncode == 0, result.stderr
    serve = next(line for line in result.stderr.splitlines() if "serve-nemochonk --snapshot" in line).replace("\\", "")
    assert f"CUTEAFD_EXL3_DECODE={planned}" in serve, serve
    assert ("CUTEAFD_EXL3_DECODE_WHY=" in serve) == bool(reason), serve
    if reason:
        assert f"CUTEAFD_EXL3_DECODE_WHY={reason}" in serve, serve


@pytest.mark.parametrize("rtx_layers,waves,decode", [
    ("auto", "3", None),
    ("auto", "3", "int8"),
    ("0", "2", None),
    ("1", "3", None),
])
def test_nemochonk_flash_hybrid_1x_rtx_plus_2_sparks_dispatch(tmp_path, rtx_layers, waves, decode):
    """M4b: 1x RTX + 2 Sparks hybrid NemoChonk-Flash launch forwards --peers, --rtx-expert-layers,
    --prefill-waves, and starts both Spark expert workers."""
    cfg = _nemochonk_config(with_mtp=True)
    cfg["dim"] = 5632
    cfg["hidden_dim"] = 22528
    cfg["n_heads"] = 32
    cfg["gdp"]["n_qk_heads"] = 40
    cfg["gdp"]["n_v_heads"] = 40
    cfg["moe"]["expert_latent_dim"] = 1536
    cfg["moe"]["expert_hidden_dim"] = 7168
    if decode:
        cfg["quantization_config"] = {"quant_method": "fitq"}
    ckpt = tmp_path / "nemochonk_flash_ckpt"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text(json.dumps(cfg))
    (ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    keys = (
        "RTX_GPUS=1\nSPARK_COUNT=2\nEXPERT_BACKEND=spark\n"
        f"RTX_EXPERT_LAYERS={rtx_layers}\nPREFILL_WAVES={waves}\n"
    )
    if decode:
        keys += f"EXL3_DECODE={decode}\n"
    result = _family_launch_result(
        tmp_path, cfg, "mistralai/NemoChonk-Flash-422B-A24B-Preview", keys,
        extra_args=("--wip", "nemochonk-m4b-test"), checkpoint_source=ckpt,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    serve = next(line for line in lines if "serve-nemochonk --snapshot" in line)
    plan = next(line for line in lines if "cuteafd plan " in line)
    if decode:
        assert _kv_flag(plan, "--exl3-decode") == decode, plan
        assert f"CUTEAFD_EXL3_DECODE={decode}" in serve, serve
    assert _kv_flag(serve, "--rtx-expert-layers") == rtx_layers, serve
    assert _kv_flag(serve, "--prefill-waves") == waves, serve
    assert _kv_flag(plan, "--host-cache-bytes") == "0", plan
    assert _kv_flag(serve, "--host-cache-bytes") == "0", serve
    peers = _kv_flag(serve, "--peers")
    assert peers is not None and len(peers.split(",")) == 2, serve
    assert "cuteafd-spark-expert-h0-" in result.stderr, result.stderr
    assert "cuteafd-spark-expert-h1-" in result.stderr, result.stderr


def test_nemochonk_host_cache_bytes_defaults_zero_and_forwards_explicit_override(tmp_path):
    """NemoChonk defaults off and forwards deliberate opt-ins to both plan and serve."""
    default_res = _nemochonk_launch(tmp_path / "default")
    assert default_res.returncode == 0, default_res.stderr
    lines = default_res.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan " in line)
    serve = next(line for line in lines if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(plan, "--host-cache-bytes") == "0", plan
    assert _kv_flag(serve, "--host-cache-bytes") == "0", serve

    for budget in ("auto", "1GiB"):
        explicit_res = _nemochonk_launch(tmp_path / budget, f"HOST_CACHE_BYTES={budget}\n")
        assert explicit_res.returncode == 0, explicit_res.stderr
        elines = explicit_res.stderr.splitlines()
        eplan = next(line for line in elines if "cuteafd plan " in line)
        eserve = next(line for line in elines if "serve-nemochonk --snapshot" in line)
        assert _kv_flag(eplan, "--host-cache-bytes") == budget, eplan
        assert _kv_flag(eserve, "--host-cache-bytes") == budget, eserve


def test_nemochonk_refuses_spark_host_cache_placement(tmp_path):
    rejected = _nemochonk_launch(
        tmp_path, "PREFIX_CACHE_ENTRIES=20\nHOST_CACHE_BYTES=768MiB\nHOST_CACHE_PLACEMENT=spark\n"
    )
    assert rejected.returncode != 0
    assert "HOST_CACHE_PLACEMENT=spark is only supported for DeepSeek V4.1" in rejected.stderr


def test_nemochonk_tp2_2x_rtx_nano_and_flash_plus_sparks_dispatch(tmp_path):
    """M4b PR 2: 2x RTX TP2 NemoChonk launches forward --device 0 --split-device 1, keep native
    MTP enabled, force alternating whole-layer DSA (layers), and refuse unsupported placement modes."""
    # Nano-95B on 2x RTX + 0 Sparks
    nano_cfg = _nemochonk_config(with_mtp=True)
    nano_ckpt = tmp_path / "nano_tp2"
    nano_ckpt.mkdir(parents=True)
    (nano_ckpt / "config.json").write_text(json.dumps(nano_cfg))
    (nano_ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    nano_res = _family_launch_result(
        tmp_path / "run_nano_tp2", nano_cfg, NEMOCHONK_MODEL,
        "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\n",
        extra_args=("--wip", "nemochonk-tp2-test"), checkpoint_source=nano_ckpt,
    )
    assert nano_res.returncode == 0, nano_res.stderr
    lines = nano_res.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in lines if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(plan, "--attention-placement") == "layers", plan
    serve_cmd = serve.split("serve-nemochonk", 1)[1]
    assert _kv_flag(serve_cmd, "--device") == "0", serve
    assert _kv_flag(serve_cmd, "--split-device") == "1", serve
    assert _kv_flag(serve_cmd, "--mtp") == "3", serve

    # Flash-422B on 2x RTX + 2 Sparks
    flash_cfg = _nemochonk_config(with_mtp=True)
    flash_cfg["dim"] = 5632
    flash_cfg["hidden_dim"] = 22528
    flash_cfg["n_heads"] = 32
    flash_cfg["gdp"]["n_qk_heads"] = 40
    flash_cfg["gdp"]["n_v_heads"] = 40
    flash_cfg["moe"]["expert_latent_dim"] = 1536
    flash_cfg["moe"]["expert_hidden_dim"] = 7168
    flash_ckpt = tmp_path / "flash_tp2"
    flash_ckpt.mkdir(parents=True)
    (flash_ckpt / "config.json").write_text(json.dumps(flash_cfg))
    (flash_ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    flash_res = _family_launch_result(
        tmp_path / "run_flash_tp2", flash_cfg, "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        "RTX_GPUS=2\nSPARK_COUNT=2\nEXPERT_BACKEND=spark\nRTX_EXPERT_LAYERS=auto\nPREFILL_WAVES=2\n",
        extra_args=("--wip", "nemochonk-tp2-test"), checkpoint_source=flash_ckpt,
    )
    assert flash_res.returncode == 0, flash_res.stderr
    flines = flash_res.stderr.splitlines()
    fserve = next(line for line in flines if "serve-nemochonk --snapshot" in line)
    fserve_cmd = fserve.split("serve-nemochonk", 1)[1]
    assert _kv_flag(fserve_cmd, "--device") == "0", fserve
    assert _kv_flag(fserve_cmd, "--split-device") == "1", fserve
    assert _kv_flag(fserve_cmd, "--mtp") == "3", fserve
    assert _kv_flag(fserve_cmd, "--rtx-expert-layers") == "auto", fserve
    peers = _kv_flag(fserve_cmd, "--peers")
    assert peers is not None and len(peers.split(",")) == 2, fserve
    assert "cuteafd-spark-expert-h0-" in flash_res.stderr, flash_res.stderr
    assert "cuteafd-spark-expert-h1-" in flash_res.stderr, flash_res.stderr

    # Refusals: ATTENTION_PLACEMENT=heads on 2x RTX, layers on 1x RTX, context anywhere.
    bad_heads = _family_launch_result(
        tmp_path / "bad_heads", nano_cfg, NEMOCHONK_MODEL,
        "RTX_GPUS=2\nSPARK_COUNT=0\nEXPERT_BACKEND=local\nATTENTION_PLACEMENT=heads\n",
        extra_args=("--wip", "nemochonk-tp2-test"), checkpoint_source=nano_ckpt,
    )
    assert bad_heads.returncode == 2 and "ATTENTION_PLACEMENT=heads is unsupported" in bad_heads.stderr, bad_heads.stderr

    bad_layers = _nemochonk_launch(tmp_path / "bad_layers", "ATTENTION_PLACEMENT=layers\n")
    assert bad_layers.returncode == 2 and "ATTENTION_PLACEMENT=layers requires two RTX" in bad_layers.stderr, bad_layers.stderr

    bad_ctx = _nemochonk_launch(tmp_path / "bad_ctx", "ATTENTION_PLACEMENT=context\n")
    assert bad_ctx.returncode == 2 and "context is not implemented" in bad_ctx.stderr, bad_ctx.stderr


@pytest.mark.parametrize("extra,target,draft", [
    ("", "fp8", "bf16"),
    ("GQA_KV_CACHE=bf16:bf16\nDRAFT_KV_CACHE=fp8\n", "bf16", "fp8"),
    ("GQA_KV_CACHE=i8\n", "i8", "bf16"),
    ("DRAFT_KV_CACHE=i8\n", "fp8", "i8"),
    ("GQA_KV_CACHE=i8:i8\nDRAFT_KV_CACHE=i8\n", "i8", "i8"),
    ("GQA_KV_CACHE=i8:i4\nDRAFT_KV_CACHE=i8\n", "i8:i4", "i8"),
    ("GQA_KV_CACHE=i4:i4\nDRAFT_KV_CACHE=i8\n", "i4", "i8"),
])
def test_nemochonk_kv_plan_and_serve_match(tmp_path, extra, target, draft):
    result = _nemochonk_launch(tmp_path, extra)
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan" in line and "--deployment" in line)
    serve = next(line for line in lines if "serve-nemochonk --snapshot" in line)
    for line in (plan, serve):
        assert _kv_flag(line, "--gqa-kv-cache") == target
        assert _kv_flag(line, "--draft-kv-cache") == draft


@pytest.mark.parametrize("setting,speculator", [
    ("GQA_KV_CACHE=i8", "off"), ("GQA_KV_CACHE=i8:i4", "off"),
    ("GQA_KV_CACHE=i4", "off"), ("DRAFT_KV_CACHE=i8", "auto"),
])
def test_nemochonk_restart_checks_k1_before_stopping(tmp_path, setting, speculator):
    result = _family_launch_result(
        tmp_path, _nemochonk_config(), NEMOCHONK_MODEL,
        NEMOCHONK_KEYS + f"{setting}\nSPECULATOR={speculator}\nDECODE_ROWS=128\n",
        restart=True, extra_env={"STUB_NO_RECORD_PROGRAMS": "1"},
    )
    assert result.returncode != 0 and "missing NemoChonk K1 export" in result.stderr, result.stderr
    assert "'DECODE_ROWS': '128'" in result.stderr
    probe = next(line for line in result.stderr.splitlines() if "cuteafd-kv-check.config" in line)
    assert _kv_flag(probe, "--speculator") == speculator
    _nothing_stopped(result)


@pytest.mark.parametrize("key,value", [
    ("GQA_KV_CACHE", "i4m"),
    ("GQA_KV_CACHE", "i8:i4m"),
    ("GQA_KV_CACHE", "i4mr"),
    ("DRAFT_KV_CACHE", "i4"),
    ("DRAFT_KV_CACHE", "i4m"),
])
def test_nemochonk_refuses_unsupported_kv_before_launch(tmp_path, key, value):
    result = _nemochonk_launch(tmp_path, f"{key}={value}\n")
    assert result.returncode == 2, result.stderr
    assert f"{key}={value} is not a nemochonk KV cache format" in result.stderr
    assert "serve-nemochonk --snapshot" not in result.stderr


def test_nemochonk_prefill_packing_dispatch(tmp_path):
    """NemoChonk forwards PREFILL_PACKING=unrestricted|exact to serve-nemochonk and refuses invalid values."""
    default_res = _nemochonk_launch(tmp_path / "default")
    assert default_res.returncode == 0, default_res.stderr
    default_serve = next(line for line in default_res.stderr.splitlines() if "serve-nemochonk --snapshot" in line)
    assert "--prefill-packing" not in default_serve, default_serve

    for mode in ("unrestricted", "exact"):
        res = _nemochonk_launch(tmp_path / f"mode_{mode}", f"PREFILL_PACKING={mode}\n")
        assert res.returncode == 0, res.stderr
        serve = next(line for line in res.stderr.splitlines() if "serve-nemochonk --snapshot" in line)
        assert _kv_flag(serve.split("serve-nemochonk", 1)[1], "--prefill-packing") == mode, serve

    bad = _nemochonk_launch(tmp_path / "bad_mode", "PREFILL_PACKING=auto\n")
    assert bad.returncode == 2 and "PREFILL_PACKING must be unrestricted or exact" in bad.stderr, bad.stderr
    assert "serve-nemochonk --snapshot" not in bad.stderr


def test_nemochonk_decode_graphs_default_on_and_prewarm_flags(tmp_path):
    """#989: NemoChonk defaults DECODE_GRAPHS=on and GRAPH_PREWARM=on, forwarding explicit off overrides."""
    default_res = _nemochonk_launch(tmp_path / "default")
    assert default_res.returncode == 0, default_res.stderr
    lines = default_res.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan " in line)
    serve = next(line for line in lines if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(plan, "--decode-graphs") == "on", plan
    assert _kv_flag(serve, "--decode-graphs") == "true", serve
    assert "--graph-no-prewarm" not in serve, serve

    off_res = _nemochonk_launch(tmp_path / "off", "DECODE_GRAPHS=off\nGRAPH_PREWARM=off\n")
    assert off_res.returncode == 0, off_res.stderr
    olines = off_res.stderr.splitlines()
    oplan = next(line for line in olines if "cuteafd plan " in line)
    oserve = next(line for line in olines if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(oplan, "--decode-graphs") == "off", oplan
    assert _kv_flag(oserve, "--decode-graphs") == "false", oserve
    assert "--graph-no-prewarm" in oserve, oserve


def test_nemochonk_pixtral_vision_auto_rtx_spark_first_and_params_json_dispatch(tmp_path):
    """#991: NemoChonk bundled Pixtral 30L vision supports params.json checkpoints,
    VISION=auto RTX fallback on Nano, Spark-first placement on Flash with --vision-peers
    and --encoder-max-tokens 3080, VISION_REPLICAS / MEDIA_CACHE_BYTES, VISION=off, and
    AUDIO refusal."""
    vision_cfg = {
        "hidden_size": 1024,
        "num_channels": 3,
        "image_size": 1540,
        "patch_size": 14,
        "intermediate_size": 4096,
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "rope_theta": 10000.0,
        "spatial_merge_size": 2,
        "max_image_size": 1540,
    }

    # 1. Nano 1xRTX (0 Sparks) with real params.json layout (no config.json!) -> VISION=auto selects rtx:0.
    nano_cfg = _nemochonk_config(with_mtp=True)
    nano_cfg["vision_encoder"] = vision_cfg
    nano_ckpt = tmp_path / "nano_params_ckpt"
    nano_ckpt.mkdir(parents=True)
    (nano_ckpt / "params.json").write_text(json.dumps(nano_cfg))
    (nano_ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    nano_plan = {
        "placement_supported": True,
        "fits": True,
        "spark_ranks": 0,
        "max_image_tokens": 3080,
        "encoder_plan_hash": "cd" * 32,
        "encoder": {"kind": {"kind": "rtx", "gpu": 0}, "replicas": []},
    }
    nano_res = _family_launch_result(
        tmp_path / "nano", nano_cfg, NEMOCHONK_MODEL,
        NEMOCHONK_KEYS + "VISION=auto\nMEDIA_CACHE_BYTES=512MiB\n",
        extra_args=("--wip", "nemochonk-v991"),
        checkpoint_source=nano_ckpt,
        encoder_plan=nano_plan,
    )
    assert nano_res.returncode == 0, nano_res.stderr
    nano_lines = nano_res.stderr.splitlines()
    nano_serve = next(line for line in nano_lines if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(nano_serve, "--vision") == "rtx:0", nano_serve
    assert _kv_flag(nano_serve, "--vision-replicas") == "1", nano_serve
    assert _kv_flag(nano_serve, "--media-cache-bytes") == "512MiB", nano_serve
    assert "--vision-peers" not in shlex.split(nano_serve), nano_serve

    # 1b. A config.json in Hugging Face form names no tower; params.json beside it does (#1616).
    hf_ckpt = tmp_path / "nano_hf_ckpt"
    shutil.copytree(nano_ckpt, hf_ckpt)
    hf_cfg = {"model_type": "nemochonk", "architectures": ["NemoChonkForCausalLM"], "hidden_size": 3072}
    (hf_ckpt / "config.json").write_text(json.dumps(hf_cfg))
    for vision in ("auto", "rtx"):
        hf_res = _family_launch_result(
            tmp_path / f"nano_hf_{vision}", hf_cfg, NEMOCHONK_MODEL, NEMOCHONK_KEYS + f"VISION={vision}\n",
            extra_args=("--wip", "nemochonk-v991"), checkpoint_source=hf_ckpt, encoder_plan=nano_plan,
        )
        assert hf_res.returncode == 0, hf_res.stderr
        hf_serve = next(line for line in hf_res.stderr.splitlines() if "serve-nemochonk --snapshot" in line)
        assert _kv_flag(hf_serve, "--vision") == "rtx:0", hf_serve

    # 2. Flash 1xRTX + 2 Sparks -> VISION=auto places Pixtral on Spark 0 first with --vision-peers and --encoder-max-tokens 3080!
    flash_cfg = _nemochonk_config(with_mtp=True)
    flash_cfg["dim"] = 5632
    flash_cfg["hidden_dim"] = 22528
    flash_cfg["n_heads"] = 32
    flash_cfg["gdp"]["n_qk_heads"] = 40
    flash_cfg["gdp"]["n_v_heads"] = 40
    flash_cfg["moe"]["expert_latent_dim"] = 1536
    flash_cfg["moe"]["expert_hidden_dim"] = 7168
    flash_cfg["vision_encoder"] = vision_cfg
    flash_ckpt = tmp_path / "flash_params_ckpt"
    flash_ckpt.mkdir(parents=True)
    (flash_ckpt / "params.json").write_text(json.dumps(flash_cfg))
    (flash_ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    flash_plan = {
        "placement_supported": True,
        "fits": True,
        "spark_ranks": 2,
        "max_image_tokens": 3080,
        "encoder_plan_hash": "ef" * 32,
        "encoder": {"kind": {"kind": "spark", "rank": 0}, "replicas": []},
    }
    flash_keys = "RTX_GPUS=1\nSPARK_COUNT=2\nEXPERT_BACKEND=spark\nVISION=auto\nMEDIA_CACHE_BYTES=1GiB\n"
    flash_res = _family_launch_result(
        tmp_path / "flash", flash_cfg, "mistralai/NemoChonk-Flash-422B-A24B-Preview", flash_keys,
        extra_args=("--wip", "nemochonk-v991"),
        checkpoint_source=flash_ckpt,
        encoder_plan=flash_plan,
    )
    assert flash_res.returncode == 0, flash_res.stderr
    flash_lines = flash_res.stderr.splitlines()
    flash_serve = next(line for line in flash_lines if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(flash_serve, "--vision") == "spark:0", flash_serve
    assert _kv_flag(flash_serve, "--vision-replicas") == "1", flash_serve
    assert _kv_flag(flash_serve, "--vision-peers") == "10.0.0.1:19442", flash_serve
    assert _kv_flag(flash_serve, "--vision-peer-ranks") == "0", flash_serve
    assert _kv_flag(flash_serve, "--encoder-plan-hash") == "ef" * 32, flash_serve
    assert _kv_flag(flash_serve, "--encoder-revision") is not None, flash_serve
    assert _kv_flag(flash_serve, "--media-cache-bytes") == "1GiB", flash_serve
    # Spark 0 launches with --encoder and --encoder-max-tokens 3080!
    assert "--encoder --encoder-listen 0.0.0.0:19442" in flash_res.stderr, flash_res.stderr
    assert "--encoder-max-tokens 3080" in flash_res.stderr, flash_res.stderr

    # 2b. Flash 1xRTX + 3 Sparks with VISION=auto + VISION_REPLICAS=2 picking [0, 2]:
    #     forwards exact --vision-peer-ranks 0,2 and --vision-peers for ranks 0 and 2!
    flash3_plan = {
        "placement_supported": True,
        "fits": True,
        "spark_ranks": 3,
        "max_image_tokens": 3080,
        "encoder_plan_hash": "ab" * 32,
        "encoder": {"kind": {"kind": "spark", "rank": 0}, "replicas": [2]},
    }
    flash3_keys = "RTX_GPUS=1\nSPARK_COUNT=3\nEXPERT_BACKEND=spark\nVISION=auto\nVISION_REPLICAS=2\n"
    flash3_res = _family_launch_result(
        tmp_path / "flash3", flash_cfg, "mistralai/NemoChonk-Flash-422B-A24B-Preview", flash3_keys,
        extra_args=("--wip", "nemochonk-v991"),
        checkpoint_source=flash_ckpt,
        encoder_plan=flash3_plan,
    )
    assert flash3_res.returncode == 0, flash3_res.stderr
    flash3_serve = next(line for line in flash3_res.stderr.splitlines() if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(flash3_serve, "--vision") == "spark:0", flash3_serve
    assert _kv_flag(flash3_serve, "--vision-replicas") == "2", flash3_serve
    assert _kv_flag(flash3_serve, "--vision-peers") == "10.0.0.1:19442,10.0.0.3:19442", flash3_serve
    assert _kv_flag(flash3_serve, "--vision-peer-ranks") == "0,2", flash3_serve

    # 2c. Nano 1xRTX / 0 Sparks with VISION=auto + VISION_REPLICAS=2 falls back to rtx:0
    #     and normalizes --vision-replicas 2 -> 1 (avoiding options.rs rejection)!
    nano_rep2_res = _family_launch_result(
        tmp_path / "nano_rep2", nano_cfg, NEMOCHONK_MODEL,
        NEMOCHONK_KEYS + "VISION=auto\nVISION_REPLICAS=2\n",
        extra_args=("--wip", "nemochonk-v991"),
        checkpoint_source=nano_ckpt,
        encoder_plan=nano_plan,
    )
    assert nano_rep2_res.returncode == 0, nano_rep2_res.stderr
    nano_rep2_serve = next(line for line in nano_rep2_res.stderr.splitlines() if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(nano_rep2_serve, "--vision") == "rtx:0", nano_rep2_serve
    assert _kv_flag(nano_rep2_serve, "--vision-replicas") == "1", nano_rep2_serve
    assert "--vision-peers" not in shlex.split(nano_rep2_serve), nano_rep2_serve
    assert "--vision-peer-ranks" not in shlex.split(nano_rep2_serve), nano_rep2_serve

    # 3. VISION=off disables media cleanly; AUDIO=rtx fails closed.
    off_res = _family_launch_result(
        tmp_path / "off", nano_cfg, NEMOCHONK_MODEL, NEMOCHONK_KEYS + "VISION=off\n",
        extra_args=("--wip", "nemochonk-v991"), checkpoint_source=nano_ckpt,
    )
    assert off_res.returncode == 0, off_res.stderr
    off_serve = next(line for line in off_res.stderr.splitlines() if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(off_serve, "--vision") == "off", off_serve
    assert "--vision-peers" not in shlex.split(off_serve), off_serve

    bad_audio = _family_launch_result(
        tmp_path / "audio", nano_cfg, NEMOCHONK_MODEL, NEMOCHONK_KEYS + "AUDIO=rtx\n",
        extra_args=("--wip", "nemochonk-v991"), checkpoint_source=nano_ckpt,
    )
    assert bad_audio.returncode == 2 and "NemoChonk has no bundled audio tower" in bad_audio.stderr, bad_audio.stderr
    assert "serve-nemochonk --snapshot" not in bad_audio.stderr


@pytest.mark.parametrize("core_view,config_file,exl3_prefill", [
    ("original", "config.json", "auto"),
    ("fp8-compact", "config.json", "exact"),
    ("k8-compact", "config.k8.json", "auto"),
    ("k6-compact", "config.k6.json", "exact"),
])
def test_nemochonk_mc_core_view_and_exl3_prefill_dispatch(tmp_path, core_view, config_file, exl3_prefill):
    """#993: NemoChonk MC checkpoints forward all four CORE_VIEW selectors and EXL3_PREFILL
    to plan, serve-nemochonk, and Spark expert workers."""
    cfg = _nemochonk_config(with_mtp=True)
    cfg["dim"] = 5632
    cfg["hidden_dim"] = 22528
    cfg["n_heads"] = 32
    cfg["gdp"]["n_qk_heads"] = 40
    cfg["gdp"]["n_v_heads"] = 40
    cfg["moe"]["expert_latent_dim"] = 1536
    cfg["moe"]["expert_hidden_dim"] = 7168
    ckpt = tmp_path / "nemochonk_mc_ckpt"
    ckpt.mkdir(parents=True)
    for name in ("config.json", "config.k8.json", "config.k6.json"):
        (ckpt / name).write_text(json.dumps(cfg))
    (ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    assert (ckpt / config_file).is_file()
    keys = (
        "RTX_GPUS=1\nSPARK_COUNT=2\nEXPERT_BACKEND=spark\n"
        f"CORE_VIEW={core_view}\nEXL3_PREFILL={exl3_prefill}\n"
    )
    result = _family_launch_result(
        tmp_path, cfg, "wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQp-K2.75-MC", keys,
        extra_args=("--wip", "nemochonk-mc-test"), checkpoint_source=ckpt,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan " in line)
    serve = next(line for line in lines if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(plan, "--core-view") == core_view, plan
    assert _kv_flag(serve, "--core-view") == core_view, serve
    if exl3_prefill == "auto":
        assert "--exl3-prefill" not in shlex.split(plan), plan
    else:
        assert _kv_flag(plan, "--exl3-prefill") == exl3_prefill, plan
    assert f"CUTEAFD_EXL3_PREFILL={exl3_prefill}" in serve, serve
    spark_lines = [line for line in lines if "cuteafd-spark-expert-h" in line and "expertd" in line]
    assert spark_lines, result.stderr
    for sline in spark_lines:
        assert f"--core-view {core_view}" in sline, sline


def test_nemochonk_params_json_only_snapshot_resolves_without_config_json(tmp_path):
    """Real Mistral NemoChonk snapshots ship params.json without config.json."""
    cfg = _nemochonk_config(with_mtp=True)
    ckpt = tmp_path / "nemochonk_params_only"
    ckpt.mkdir(parents=True)
    (ckpt / "params.json").write_text(json.dumps(cfg))
    (ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    result = _family_launch_result(
        tmp_path, cfg, NEMOCHONK_MODEL, NEMOCHONK_KEYS,
        extra_args=("--wip", "nemochonk-params-test"), checkpoint_source=ckpt,
    )
    assert result.returncode == 0, result.stderr
    assert any("serve-nemochonk --snapshot" in line for line in result.stderr.splitlines()), result.stderr


@pytest.mark.parametrize("variant,intermediate,available,expected_auto", [
    ("nano", 4096, 6, 4),
    ("nano", 4096, 7, 4),
    ("flash", 7168, 6, 4),
    ("flash", 7168, 7, 7),
])
def test_nemochonk_fitq2_implicit_inventory_uses_auto_spark_table_and_honors_explicit(
    tmp_path, variant, intermediate, available, expected_auto
):
    """#1505: NemoChonk FITQ 2.0 with unset SPARK_COUNT/SPARK_HOSTS omits --spark-ranks so the
    planner resolves the automatic Spark table matching wip.sh (Nano 6/7->4, Flash 6->4, 7->7),
    while explicit SPARK_COUNT/SPARK_HOSTS overrides it and MXFP4 retains explicit inventory."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("wip_aot_scopes_nemo_auto", ROOT / "scripts/lib/wip_aot_scopes.py")
    wip_scopes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wip_scopes)

    cfg = _nemochonk_config(with_mtp=True)
    if variant == "flash":
        cfg["dim"] = 5632
        cfg["hidden_dim"] = 22528
        cfg["n_heads"] = 32
        cfg["gdp"]["n_qk_heads"] = 40
        cfg["gdp"]["n_v_heads"] = 40
        cfg["moe"]["expert_latent_dim"] = 1536
    cfg["moe"]["expert_hidden_dim"] = intermediate
    cfg["quantization_config"] = {
        "quant_method": "fitq",
        "version": "2.0.1",
        "tile_order": "input_major",
        "manifest": "fitq_manifest.json",
    }

    ckpt = tmp_path / f"nemochonk_{variant}_fitq2"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text(json.dumps(cfg))
    (ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))

    # Matches wip.sh's auto Spark resolution for the same checkpoint and available host count.
    model_id = (
        "wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ-2.0"
        if variant == "flash"
        else "wrldsuksgo2mars/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0"
    )
    assert wip_scopes._fitq2_auto_spark_count("nemochonk", {"MODEL_ID": str(ckpt)}, available) == expected_auto

    # 1) Implicit inventory (no SPARK_COUNT / SPARK_HOSTS): planner gets --available-sparks only.
    auto_res = _family_launch_result(
        tmp_path / "auto", cfg, model_id,
        "RTX_GPUS=1\nEXPERT_BACKEND=spark\nVISION=off\n",
        extra_args=("--wip", "nemochonk-fitq2-auto"),
        checkpoint_source=ckpt,
        spark_inventory=available,
        preferred_ranks=expected_auto,
    )
    assert auto_res.returncode == 0, auto_res.stderr
    lines = auto_res.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan " in line and "--deployment" in line)
    serve = next(line for line in lines if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(plan, "--available-sparks") == str(available), plan
    assert "--spark-ranks" not in shlex.split(plan), plan
    assert sum("cuteafd expertd-native" in line for line in lines) == expected_auto
    peers = _kv_flag(serve, "--peers")
    assert peers is not None and len(peers.split(",")) == expected_auto, serve

    # 2) Explicit SPARK_COUNT=6 overrides automatic table (forwards --spark-ranks 6).
    explicit_res = _family_launch_result(
        tmp_path / "explicit", cfg, model_id,
        "RTX_GPUS=1\nSPARK_COUNT=6\nEXPERT_BACKEND=spark\nVISION=off\n",
        extra_args=("--wip", "nemochonk-fitq2-explicit"),
        checkpoint_source=ckpt,
        spark_inventory=available,
    )
    assert explicit_res.returncode == 0, explicit_res.stderr
    elines = explicit_res.stderr.splitlines()
    eplan = next(line for line in elines if "cuteafd plan " in line and "--deployment" in line)
    eserve = next(line for line in elines if "serve-nemochonk --snapshot" in line)
    assert _kv_flag(eplan, "--spark-ranks") == "6", eplan
    assert sum("cuteafd expertd-native" in line for line in elines) == 6
    epeers = _kv_flag(eserve, "--peers")
    assert epeers is not None and len(epeers.split(",")) == 6, eserve


def test_nemochonk_mxfp4_implicit_inventory_keeps_explicit_spark_ranks(tmp_path):
    """Non-FITQ (MXFP4) NemoChonk keeps its historical explicit-inventory launcher behavior."""
    cfg = _nemochonk_config(with_mtp=True)
    ckpt = tmp_path / "nemochonk_mxfp4"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text(json.dumps(cfg))
    (ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    result = _family_launch_result(
        tmp_path / "mxfp4", cfg, NEMOCHONK_MODEL,
        "RTX_GPUS=1\nEXPERT_BACKEND=spark\nVISION=off\n",
        extra_args=("--wip", "nemochonk-mxfp4-auto"),
        checkpoint_source=ckpt,
        spark_inventory=6,
        preferred_ranks=4,
    )
    assert result.returncode == 0, result.stderr
    plan = next(line for line in result.stderr.splitlines() if "cuteafd plan " in line and "--deployment" in line)
    assert _kv_flag(plan, "--spark-ranks") == "6", plan


def test_spark_hosts_without_numbered_spark_host_keys_updates_available_sparks(tmp_path):
    """SPARK_HOSTS alone (without SPARK_0_HOST..SPARK_N_HOST) must populate available_sparks,
    --deployment-peers, and Spark worker launches."""
    clear_numbered = "".join(
        f"SPARK_{rank}_HOST=\nSPARK_{rank}_LANE_A=\n" for rank in range(8)
    )
    keys = (
        clear_numbered
        + "SPARK_COUNT=2\nSPARK_HOSTS=ostrich,dodo\nSPECULATOR=off\nVISION=off\nAUDIO=off\n"
    )
    result = _family_launch_result(
        tmp_path, SPLIT_CONFIGS["qwen4"], "test/model", keys
    )
    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    plan = next(line for line in lines if "cuteafd plan " in line)
    assert _kv_flag(plan, "--available-sparks") == "2", plan
    assert _kv_flag(plan, "--spark-ranks") == "2", plan
    peers = _kv_flag(plan, "--deployment-peers")
    assert peers is not None and "10.55.0.1:" in peers and "10.55.0.2:" in peers, plan
    worker_lines = [line for line in lines if "cuteafd expertd" in line]
    assert len(worker_lines) == 2, result.stderr
    assert any("ostrich" in line for line in worker_lines), worker_lines
    assert any("dodo" in line for line in worker_lines), worker_lines


def _glm54_config() -> dict:
    fixtures = json.loads((ROOT / "rust/crates/cuteafd-loader/tests/fixtures/launch-families.json").read_text())
    return next(case["config"] for case in fixtures if case["config"].get("model_type") == "glm_loop")


def _glm54_launch(tmp_path, keys, **kwargs):
    result = _family_launch_result(tmp_path, _glm54_config(), "test/glm54-fitq2", keys,
                                   extra_args=("--wip", "glm54-test"), **kwargs)
    lines = result.stderr.splitlines()
    return (result, next((line for line in lines if "serve-glm54 --snapshot" in line), ""),
            next((line for line in lines if "cuteafd plan" in line and "--deployment" in line), ""))


@pytest.mark.parametrize("gpus,sparks", [(1, 2), (2, 4)])
def test_glm54_dispatches_the_same_choices_to_the_plan_and_the_server(tmp_path, gpus, sparks):
    result, serve, plan = _glm54_launch(tmp_path, f"RTX_GPUS={gpus}\nSPARK_COUNT={sparks}\nVISION=off\n",
                                        extra_env={"STUB_PLAN_EXL3_DECODE": "int8|auto: int8, which this launch can run"})
    assert result.returncode == 0, result.stderr
    assert "--speculator dflash2" in plan and f"--spark-ranks {sparks}" in plan and f"--rtx {gpus}" in plan
    assert _kv_flag(plan, "--mla-kv-cache") == "fp8" and "--mla-kv-cache" not in serve, "FP8 is the server's own default"
    assert _kv_flag(serve, "--draft-kv-cache") == _kv_flag(plan, "--draft-kv-cache") == "fp8"
    assert "--l2-prefetch" not in serve and "--l2-prefetch" not in plan
    assert "GLM-5.4-DFlash2" in _kv_flag(serve, "--draft")
    assert "CUTEAFD_EXL3_DECODE=int8" in serve.replace("\\", ""), "the server gets what the plan made of auto"
    assert _kv_flag(serve, "--prefix-point-boundaries") is None, "the server has its own default"
    assert _kv_flag(serve, "--host-cache-bytes") == _kv_flag(plan, "--host-cache-bytes") == "auto"
    assert _kv_flag(serve, "--rtx-expert-layers") == "auto"
    assert "--decode-rows" not in serve, "64 rows are the default of both"
    assert _kv_flag(serve, "--peers").count(",") == sparks - 1
    assert "--decode-graphs true" not in serve
    assert all("--expert-usage" in line.split() for line in (plan, serve)), "both count the routes by default"
    assert sum("cuteafd expertd-native" in line for line in result.stderr.splitlines()) == sparks


def test_glm54_graph_trace_reaches_only_the_coordinator(tmp_path):
    result, serve, plan = _glm54_launch(
        tmp_path, f"RTX_GPUS=1\nSPARK_COUNT=4\nVISION=off\nDECODE_GRAPHS=on\nGRAPH_TRACE={tmp_path}/graph.json\n",
    )
    assert result.returncode == 0, result.stderr
    assert f"{tmp_path}:/run/cuteafd-graph-trace" in serve
    assert "CUTEAFD_GRAPH_TRACE=/run/cuteafd-graph-trace/graph.json" in serve
    assert "CUTEAFD_GRAPH_TRACE" not in plan
    workers = [line for line in result.stderr.splitlines() if "cuteafd expertd-native" in line]
    assert workers and all("CUTEAFD_GRAPH_TRACE" not in line for line in workers)


def test_glm54_settings_reach_the_plan_and_the_server_unchanged(tmp_path):
    result, serve, plan = _glm54_launch(tmp_path, (
        "RTX_GPUS=1\nSPARK_COUNT=4\nMLA_KV_CACHE=i4:i8\nDRAFT_KV_CACHE=i8\nPREFILL_ROWS=1024\nPREFILL_WAVES=2\n"
        "PREFIX_CACHE_MARK_MIB=256\nPREFIX_POINT_BOUNDARIES=2\nRTX_EXPERT_LAYERS=6\nDECODE_ROWS=32\nCONCURRENCY=8\n"
        "EXL3_PREFILL=int8\nMAX_CONTEXT_TOKENS=131072\nVISION=off\nHOST_CACHE_BYTES=32GiB\nEXPERT_USAGE=off\n"))
    assert result.returncode == 0, result.stderr
    for flag, value in {"--host-cache-bytes": "32GiB", "--mla-kv-cache": "i4:i8", "--draft-kv-cache": "i8", "--prefill-rows": "1024",
                        "--prefill-waves": "2", "--prefix-cache-mark-mib": "256"}.items():
        assert _kv_flag(serve, flag) == _kv_flag(plan, flag) == value, flag
    assert all("--expert-usage=false" in line.split() for line in (plan, serve))
    assert _kv_flag(serve, "--prefix-point-boundaries") == "2" and _kv_flag(serve, "--rtx-expert-layers") == "6"
    assert _kv_flag(serve, "--decode-rows") == "32" and _kv_flag(serve, "--max-sequences") == "8"
    assert _kv_flag(plan, "--exl3-prefill") == "int8" and "CUTEAFD_EXL3_PREFILL=int8" in serve.replace("\\", "")


@pytest.mark.parametrize("name", ["k4-max", "k4-1rtx-4spark"])
def test_glm54_example_configs_start_their_layout_with_the_defaults(tmp_path, name):
    example = (ROOT / f"examples/configs/glm54-fitq2-{name}.config").read_text().splitlines()
    pairs = dict(line.split("=", 1) for line in example if line and not line.startswith("#"))
    # The package, the hosts and the images are the test's own.
    keys = {key: value for key, value in pairs.items()
            if key not in ("MODEL_ID", "MODEL_REVISION") and not key.endswith(("_HOST", "_LANE_A", "_INFERENCE"))}
    planned = {"placement_supported": True, "fits": True, "encoder_plan_hash": "ab" * 32,
               "encoder": {"kind": {"kind": "rtx", "gpu": 0}}}
    result, serve, plan = _glm54_launch(tmp_path, "".join(f"{key}={value}\n" for key, value in keys.items()),
                                        encoder_plan=planned)
    assert result.returncode == 0, result.stderr
    assert _kv_flag(plan, "--rtx") == pairs["RTX_GPUS"] and _kv_flag(plan, "--spark-ranks") == pairs["SPARK_COUNT"]
    assert _kv_flag(serve, "--peers").count(",") == int(pairs["SPARK_COUNT"]) - 1
    assert _kv_flag(plan, "--mla-kv-cache") == "fp8" and "GLM-5.4-DFlash2" in _kv_flag(serve, "--draft")
    assert _kv_flag(plan, "--vision") == "auto" and _kv_flag(serve, "--vision") == "rtx:0"


@pytest.mark.parametrize("value", ["", "off", "on", "invalid"])
def test_glm54_video_burst_is_serve_only(tmp_path, value):
    planned = {"placement_supported": True, "fits": True, "encoder_plan_hash": "ab" * 32,
               "encoder": {"kind": {"kind": "rtx", "gpu": 1}}}
    keys = "RTX_GPUS=2\nSPARK_COUNT=4\n" + (f"VIDEO_BURST={value}\n" if value else "")
    result, serve, plan = _glm54_launch(tmp_path, keys, encoder_plan=planned)
    if value == "invalid":
        assert result.returncode != 0 and "VIDEO_BURST must be on or off" in result.stderr
        return
    assert result.returncode == 0 and serve and plan, result.stderr
    assert ("--video-burst" in serve) == (value == "on")
    assert "--video-burst" not in plan


def test_glm54_serves_images_where_the_plan_says(tmp_path):
    planned = {"placement_supported": True, "fits": True, "encoder_plan_hash": "ab" * 32,
               "encoder": {"kind": {"kind": "rtx", "gpu": 1}}}
    result, serve, plan = _glm54_launch(tmp_path, "RTX_GPUS=2\nSPARK_COUNT=4\n", encoder_plan=planned)
    assert result.returncode == 0, result.stderr
    assert _kv_flag(plan, "--vision") == "auto" and _kv_flag(serve, "--vision") == "rtx:1"


def test_glm54_passes_physical_tower_ranks_to_worker_admission(tmp_path):
    planned = {"placement_supported": True, "fits": True, "encoder_plan_hash": "ab" * 32,
               "encoder": {"kind": {"kind": "spark", "rank": 1}, "replicas": [3]}}
    result, serve, _ = _glm54_launch(tmp_path, "RTX_GPUS=2\nSPARK_COUNT=4\nVISION_REPLICAS=2\n", encoder_plan=planned)
    assert result.returncode == 0, result.stderr
    assert _kv_flag(serve, "--vision") == "spark:1"
    assert _kv_flag(serve, "--vision-peer-ranks") == "1,3"
    assert _kv_flag(serve, "--vision-replicas") == "2"


@pytest.mark.parametrize("record", ["i4m", "i4m:i8"])
def test_glm54_block_records_leave_graphs_and_waves_to_their_defaults(tmp_path, record):
    keys = f"RTX_GPUS=1\nSPARK_COUNT=2\nVISION=off\nMLA_KV_CACHE={record}\n"
    result, serve, plan = _glm54_launch(tmp_path / "served", keys, extra_env={"STUB_K2_KERNELS": "1"})
    assert result.returncode == 0, result.stderr
    assert _kv_flag(serve, "--mla-kv-cache") == _kv_flag(plan, "--mla-kv-cache") == record
    assert "--prefill-waves" not in plan, "the plan chooses one unit at a time itself"
    assert (_kv_flag(serve, "--decode-graphs"), _kv_flag(plan, "--decode-graphs")) == ("false", "off")
    # The launcher asks the planner first, and a planner that refuses the record ends the launch.
    result, serve, _ = _glm54_launch(tmp_path / "refused", keys)
    assert result.returncode != 0 and f"MLA_KV_CACHE={record}: refused by the plan above; nothing was stopped" in result.stderr
    assert not serve


@pytest.mark.parametrize("keys,message", [
    ("MLA_KV_CACHE=i4mr\n", "MLA_KV_CACHE=i4mr is not a glm54 KV cache format"),
    ("SPECULATOR=mtp\n", "SPECULATOR=mtp"),
    ("SPECULATOR=dspark\n", "SPECULATOR=dspark"),
])
def test_glm54_refuses_what_it_cannot_serve_by_name(tmp_path, keys, message):
    result, serve, _ = _glm54_launch(tmp_path, "RTX_GPUS=1\nSPARK_COUNT=2\n" + keys)
    assert result.returncode != 0 and message in result.stderr and not serve, result.stderr


@pytest.mark.parametrize("value", ["off", "auto", "64"])
def test_glm54_rejects_explicit_l2_prefetch_before_deployment(tmp_path, value):
    result, serve, plan = _glm54_launch(tmp_path, f"RTX_GPUS=1\nSPARK_COUNT=2\nL2_PREFETCH={value}\n")
    assert result.returncode != 0 and "unused configuration key: L2_PREFETCH" in result.stderr, result.stderr
    assert not plan and not serve and "cuteafd expertd-native" not in result.stderr


@pytest.mark.parametrize("tier", ["spark", "spark-ddr5"])
def test_glm54_kv_tier_spark_dispatches_with_config_or_inferred_sparks_and_refuses_zero(tmp_path, tier):
    """Review #5437 [IMPORTANT #8]: generic family launcher checks resolved `ranks` (not unbound `$SPARK_COUNT`)."""
    # 1. Explicit `SPARK_COUNT=2` in config (NOT exported in env!) succeeds and forwards `--kv-tier`.
    result, serve, plan = _glm54_launch(
        tmp_path / f"cfg-{tier}",
        f"RTX_GPUS=1\nSPARK_COUNT=2\nVISION=off\nKV_TIER={tier}\n",
    )
    assert result.returncode == 0, result.stderr
    assert _kv_flag(plan, "--kv-tier") == tier
    assert _kv_flag(serve, "--kv-tier") == tier

    # 2. Inferred Spark count from `SPARK_<n>_HOST` (no `SPARK_COUNT` anywhere) also succeeds!
    result, serve, plan = _glm54_launch(
        tmp_path / f"inferred-{tier}",
        f"RTX_GPUS=1\nVISION=off\nKV_TIER={tier}\n",
    )
    assert result.returncode == 0, result.stderr
    assert _kv_flag(plan, "--kv-tier") == tier
    assert _kv_flag(serve, "--kv-tier") == tier

    # 3. Zero Sparks (`SPARK_COUNT=0`) fails closed before plan/serve.
    result, serve, plan = _glm54_launch(
        tmp_path / f"zero-{tier}",
        f"RTX_GPUS=1\nSPARK_COUNT=0\nVISION=off\nKV_TIER={tier}\n",
    )
    assert result.returncode != 0, result.stderr
    assert f"KV_TIER={tier} requires at least one Spark peer" in result.stderr, result.stderr
    assert not serve

    # 4. `EXPERT_BACKEND=local` forces `ranks=0` and fails closed even if `SPARK_COUNT` is absent!
    result, serve, plan = _glm54_launch(
        tmp_path / f"local-{tier}",
        f"RTX_GPUS=1\nEXPERT_BACKEND=local\nVISION=off\nKV_TIER={tier}\n",
    )
    assert result.returncode != 0, result.stderr
    assert f"KV_TIER={tier} requires at least one Spark peer" in result.stderr, result.stderr
    assert not serve


def test_dry_run_card_memory_sample_forwarding_host_label_and_planning_default(tmp_path):
    sample = tmp_path / "earlier-start.log"
    sample.write_text("runtime inventory device=0 family=\"glm54\" total_bytes=101973491712 free_bytes=101292703744 phase=PreWeight\n")
    keys = "RTX_GPUS=1\nSPARK_COUNT=2\nVISION=off\n"
    def run_dry(subdir, *extra, cfg_keys=keys, cuda_total_bytes=101_970_345_984):
        res = _family_launch_result(tmp_path / subdir, _glm54_config(), "test/glm54-fitq2", cfg_keys,
                                    cuda_total_bytes=cuda_total_bytes,
                                    extra_args=("--wip", "glm54-test", *extra))
        lines = res.stderr.splitlines()
        return (res, next((l for l in lines if "serve-glm54 --snapshot" in l), ""),
                next((l for l in lines if "cuteafd plan" in l and "--deployment" in l), ""))

    # Without --card-memory-sample: stderr prints single planning-tables line; stdout JSON untouched.
    plain, serve, plan = run_dry("plain", "--dry-run")
    assert plain.returncode == 0 and not serve, plain.stderr
    assert "--card-memory-sample" not in plan
    assert "card memory: planning tables" in plain.stderr
    assert "card_memory_sample" not in json.loads(plain.stdout.splitlines()[-1]).get("report", {})

    # With --card-memory-sample: mounts file ro, forwards host path label and selected card's
    # physical CUDA total bytes (even when GPU_MEMORY_CAP is unset) so cross-card samples fail closed.
    sampled, serve, plan = run_dry("sampled", "--dry-run", "--card-memory-sample", str(sample))
    assert sampled.returncode == 0 and not serve, sampled.stderr
    assert f"{sample.resolve()}:/run/cuteafd-card-memory-sample:ro" in plan
    assert _kv_flag(plan, "--card-memory-sample") == "/run/cuteafd-card-memory-sample"
    assert _kv_flag(plan, "--card-memory-sample-label") == str(sample)
    assert _kv_flag(plan, "--card-memory-sample-total-bytes") == "101970345984"
    assert "--gpu-memory-cap" not in plan

    # Explicit GPU_MEMORY_CAP forwards both the logical cap and the selected physical card total.
    capped, serve, plan = run_dry("capped", "--dry-run", "--card-memory-sample", str(sample),
                                  cfg_keys=keys + "GPU_MEMORY_CAP=80GiB\n")
    assert capped.returncode == 0 and not serve, capped.stderr
    assert _kv_flag(plan, "--card-memory-sample-total-bytes") == "101970345984"
    assert _kv_flag(plan, "--gpu-memory-cap") == str(80 << 30)

    # 2-GPU dry-run forwards one physical CUDA total per selected card.
    dual, serve, plan = run_dry("dual", "--dry-run", "--card-memory-sample", str(sample),
                                cfg_keys="RTX_GPUS=2\nSPARK_COUNT=2\nVISION=off\n",
                                cuda_total_bytes=101_973_491_712)
    assert dual.returncode == 0 and not serve, dual.stderr
    assert _kv_flag(plan, "--card-memory-sample-total-bytes") == "101973491712,101973491712"

    # Fail closed without --dry-run or when file does not exist.
    no_dry, _, _ = run_dry("no-dry", "--card-memory-sample", str(sample))
    assert no_dry.returncode != 0 and "--card-memory-sample requires --dry-run" in no_dry.stderr
    missing, _, _ = run_dry("missing", "--dry-run", "--card-memory-sample", str(tmp_path / "absent.log"))
    assert missing.returncode != 0 and "not found or unreadable" in missing.stderr


def test_fitq2_native_non128_forwards_to_plan_serve_and_spark_workers_for_ling33_and_glm54(tmp_path):
    """#1405: FITQ2_NATIVE_NON128=on forwards --fitq2-native-non128 to plan, serve, and Spark expertd-native; off omits it; invalid/other families fail closed."""
    spark_vision_plan = {
        "placement_supported": True,
        "fits": True,
        "spark_ranks": 2,
        "max_image_tokens": 4096,
        "encoder_plan_hash": "ab" * 32,
        "encoder": {"kind": {"kind": "spark", "rank": 0}, "replicas": []},
    }
    for fam, cfg_dict, model_id, serve_cmd, extra_kwargs in (
        ("glm54", _glm54_config(), "test/glm54-fitq2", "serve-glm54", {}),
        ("ling33", _ling33_config(), "test/ling33-fitq2", "serve-ling33", {"stage_ling33_dspark": True}),
    ):
        base_keys = "RTX_GPUS=1\nSPARK_COUNT=2\nVISION=auto\n"
        on_res = _family_launch_result(
            tmp_path / f"{fam}-on",
            cfg_dict,
            model_id,
            base_keys + "FITQ2_NATIVE_NON128=on\n",
            extra_args=("--wip", f"{fam}-1405"),
            encoder_plan=spark_vision_plan,
            **extra_kwargs,
        )
        assert on_res.returncode == 0, on_res.stderr
        plans = _deployment_plans(on_res)
        assert plans and all("--fitq2-native-non128" in plan for plan in plans), plans
        lines = on_res.stderr.splitlines()
        serve_line = next(l for l in lines if f"{serve_cmd} --snapshot" in l)
        worker_lines = [l for l in lines if "expertd-native --snapshot" in l]
        assert "--fitq2-native-non128" in serve_line, serve_line
        assert len(worker_lines) == 2 and all("--fitq2-native-non128" in w for w in worker_lines), worker_lines
        assert any("--encoder " in w and "--fitq2-native-non128" in w for w in worker_lines), worker_lines

        off_res = _family_launch_result(
            tmp_path / f"{fam}-off",
            cfg_dict,
            model_id,
            base_keys + "FITQ2_NATIVE_NON128=off\n",
            extra_args=("--wip", f"{fam}-1405"),
            encoder_plan=spark_vision_plan,
            **extra_kwargs,
        )
        assert off_res.returncode == 0, off_res.stderr
        assert "--fitq2-native-non128" not in off_res.stderr, off_res.stderr

        bad_res = _family_launch_result(
            tmp_path / f"{fam}-bad",
            cfg_dict,
            model_id,
            base_keys + "FITQ2_NATIVE_NON128=bogus\n",
            extra_args=("--wip", f"{fam}-1405"),
            encoder_plan=spark_vision_plan,
            **extra_kwargs,
        )
        assert bad_res.returncode != 0 and "FITQ2_NATIVE_NON128 must be on or off" in bad_res.stderr, bad_res.stderr

    # Unsupported family rejects FITQ2_NATIVE_NON128 as an unused key / unsupported family.
    other = _family_launch_result(
        tmp_path / "glmf-refuse",
        GLMF_FITQ_CONFIG,
        "test/glmf-fitq2",
        "RTX_GPUS=1\nSPARK_COUNT=2\nVISION=off\nFITQ2_NATIVE_NON128=on\n",
    )
    assert other.returncode != 0, other.stderr
    assert "FITQ2_NATIVE_NON128" in other.stderr, other.stderr


@pytest.mark.parametrize("layout,requested,expected", [
    (QWEN_MOE_2RTX_LOCAL, "auto", "layers"),
    (QWEN_MOE_2RTX_LOCAL, "layers", "layers"),
    (QWEN_MOE_2RTX_LOCAL, "heads", "heads"),
    (QWEN_MOE_1RTX_ONE_SPARK.replace("RTX_GPUS=1", "RTX_GPUS=2"), "heads", "heads"),
])
def test_qwen4_moe_attention_plan_and_serve(tmp_path, layout, requested, expected):
    keys = layout.replace("ATTENTION_PLACEMENT=layers\n", "")
    result = _family_launch_result(
        tmp_path, _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
        keys + f"VISION=off\nSPECULATOR=off\nATTENTION_PLACEMENT={requested}\n",
        physical_gpus=(0, 1), root_launcher=True,
    )
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert plans and all(plan[plan.index("--attention-placement") + 1] == expected for plan in plans)
    serve = next(line for line in result.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert f"CUTEAFD_ATTENTION_PLACEMENT={expected}" in serve and "--split-device 1" in serve


@pytest.mark.parametrize("placement,reason", [("heads", "requires two RTX"), ("context", "context is unsupported")])
def test_qwen4_moe_refuses_unavailable_attention(tmp_path, placement, reason):
    result = _family_launch_result(
        tmp_path, _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
        QWEN_MOE_1RTX_LOCAL + f"VISION=off\nSPECULATOR=off\nATTENTION_PLACEMENT={placement}\n",
        physical_gpus=(0,), root_launcher=True,
    )
    assert result.returncode == 2 and reason in result.stderr, result.stderr
    assert not _deployment_plans(result)


def test_qwen4_moe_heads_refuses_coordinator_split_off(tmp_path):
    keys = QWEN_MOE_2RTX_LOCAL.replace("ATTENTION_PLACEMENT=layers\n", "")
    result = _family_launch_result(
        tmp_path, _qwen4_moe_config(), "Qwen/Qwen4-35B-A3B-FP8",
        keys + "VISION=off\nSPECULATOR=off\nCOORDINATOR_SPLIT=off\nATTENTION_PLACEMENT=heads\n",
        physical_gpus=(0, 1), root_launcher=True,
    )
    assert result.returncode == 2 and "requires two RTX" in result.stderr, result.stderr
    assert not _deployment_plans(result)


def test_qwen4_moe_forwards_kv_decode_reserve_chunk_to_plan_and_serve(tmp_path):
    """#1641: forward KV_DECODE_RESERVE_CHUNK to both the planner and serve-qwen4."""
    base_keys = QWEN_MOE_2RTX_LOCAL + "VISION=off\nSPECULATOR=mtp\n"
    custom = _family_launch_result(
        tmp_path / "custom",
        _qwen4_moe_config(),
        "Qwen/Qwen4-35B-A3B-FP8",
        base_keys + "KV_DECODE_RESERVE_CHUNK=32768\n",
        physical_gpus=(0, 1),
        root_launcher=True,
    )
    assert custom.returncode == 0, custom.stderr
    plans = _deployment_plans(custom)
    assert plans and all(
        "--kv-decode-reserve-chunk" in plan
        and plan[plan.index("--kv-decode-reserve-chunk") + 1] == "32768"
        for plan in plans
    ), plans
    serve = next(line for line in custom.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert _kv_flag(serve, "--kv-decode-reserve-chunk") == "32768", serve

    default = _family_launch_result(
        tmp_path / "default",
        _qwen4_moe_config(),
        "Qwen/Qwen4-35B-A3B-FP8",
        base_keys,
        physical_gpus=(0, 1),
        root_launcher=True,
    )
    assert default.returncode == 0, default.stderr
    default_plans = _deployment_plans(default)
    assert default_plans and all("--kv-decode-reserve-chunk" not in plan for plan in default_plans), default_plans
    default_serve = next(line for line in default.stderr.splitlines() if "serve-qwen4 --snapshot" in line)
    assert "--kv-decode-reserve-chunk" not in default_serve, default_serve


@pytest.mark.parametrize("mode", ["static", "on"])
def test_expert_swap_boundary_forwards_to_plan_and_coordinator_serve_only_across_supported_families(tmp_path, mode):
    """#1670: EXPERT_SWAP_BOUNDARY=static|on forwards --expert-swap-boundary to cuteafd plan and
    coordinator serve-* across all 6 FITQ 2.0 paging families (via config and run.sh --set), omits it
    for off/unset, and NEVER forwards it to Spark expertd-native workers (which construct pull_export
    unconditionally)."""
    nemochonk_ckpt = tmp_path / "nemochonk-ckpt"
    nemochonk_ckpt.mkdir(parents=True)
    (nemochonk_ckpt / "params.json").write_text(json.dumps(_nemochonk_config(with_mtp=True)))
    (nemochonk_ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    cases = (
        ("glm5_flash", GLMF_FITQ_CONFIG, "test/glmf-fitq2", "serve-glmf",
         "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\n", {}),
        ("glm54", _glm54_config(), "test/glm54-fitq2", "serve-glm54",
         "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\n", {"extra_args": ("--wip", "esb-glm54")}),
        ("hy4_flash", HY4F_FITQ_CONFIG, "test/hy4f-fitq2", "serve-hy4f",
         "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\nAUDIO=off\n", {}),
        ("nemochonk", _nemochonk_config(with_mtp=True), NEMOCHONK_MODEL, "serve-nemochonk",
         "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\n",
         {"extra_args": ("--wip", "esb-nemochonk"), "checkpoint_source": nemochonk_ckpt}),
        ("ling33", _ling33_config(), "test/ling33-fitq2", "serve-ling33",
         "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\n", {"extra_args": ("--wip", "esb-ling33")}),
        ("qwen4_moe", _qwen4_moe_config(), "test/qwen4-moe-fitq2", "serve-qwen4",
         "RTX_GPUS=1\nSPARK_COUNT=2\nEXPERT_BACKEND=spark\nSPECULATOR=off\nVISION=off\n", {}),
        ("deepseek_v41", V41_FITQ_CONFIG, "test/v41-fitq2", "serve-native",
         "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\n",
         {"extra_env": {"STUB_SERVED_MODEL_ID": "test/v41-fitq2"}}),
        ("deepseek_v41_2rtx_p0", V41_FITQ_CONFIG, "test/v41-fitq2", "serve-native",
         "RTX_GPUS=2\nRTX_EXPERT_LAYERS=0\nSPARK_COUNT=4\nSPECULATOR=off\nVISION=off\n",
         {"physical_gpus": (0, 1), "extra_env": {"STUB_SERVED_MODEL_ID": "test/v41-fitq2"}}),
    )
    for fam, cfg_dict, model_id, serve_cmd, base_keys, kwargs in cases:
        case_dir = tmp_path / f"{fam}-{mode}"
        if fam == "hy4_flash":
            _snapshot(case_dir / "hf", HY4F_ENGRAM[0], {"model_type": "hy_v4_flash"}, HY4F_ENGRAM[1])
        res = _family_launch_result(
            case_dir,
            cfg_dict,
            model_id,
            base_keys + f"EXPERT_SWAP_BOUNDARY={mode}\n",
            root_launcher=True,
            **kwargs,
        )
        assert res.returncode == 0, f"{fam} ({mode}): {res.stderr}"
        plans = _deployment_plans(res)
        assert plans and all(
            "--expert-swap-boundary" in plan
            and plan[plan.index("--expert-swap-boundary") + 1] == mode
            for plan in plans
        ), (fam, plans)
        lines = res.stderr.splitlines()
        serve_line = next(l for l in lines if f"{serve_cmd} " in l and "--snapshot" in l)
        assert _kv_flag(serve_line, "--expert-swap-boundary") == mode, (fam, serve_line)
        if fam.startswith("deepseek_v41"):
            expected_sparks = 4 if fam == "deepseek_v41_2rtx_p0" else 2
            worker_lines = [l for l in lines if "bash -s --" in l and "cuteafd-spark-expert-" in l]
            assert len(worker_lines) == expected_sparks, (fam, lines)
            for w in worker_lines:
                assert "--expert-swap-boundary" not in w and "EXPERT_SWAP_BOUNDARY" not in w, (fam, w)
        else:
            worker_lines = [l for l in lines if "expertd-native --snapshot" in l]
            assert len(worker_lines) == 2, (fam, worker_lines)
            for w in worker_lines:
                assert "--expert-swap-boundary" not in w and "EXPERT_SWAP_BOUNDARY" not in w, (fam, w)


@pytest.mark.parametrize("family", ["ling33", "deepseek_v41"])
def test_the_plan_reads_the_saved_expert_use_of_the_instance(tmp_path, family):
    """#1744: with static|on and a saved file, cuteafd plan gets the usage folder of the instance, read-only. Without a file,
    for another instance or with off its command is the one of before. CUTEAFD_USAGE_DIR names another folder."""
    config, model, kwargs = {
        "ling33": (_ling33_config(), "test/ling33-fitq2", {"extra_args": ("--wip", "use-ling33")}),
        "deepseek_v41": (V41_FITQ_CONFIG, "test/v41-fitq2", {"extra_env": {"STUB_SERVED_MODEL_ID": "test/v41-fitq2"}}),
    }[family]
    for name, boundary, instance, saved, reads in (
        ("static", "static", "mine", "mine", True),
        ("on", "on", "", "default", True),
        ("no-file", "on", "mine", None, False),
        ("other-instance", "on", "mine", "default", False),
        ("off", "off", "mine", "mine", False),
        ("own-folder", "on", "mine", None, True),
    ):
        home = tmp_path / name / "home"
        folder = home / f".cache/cuteafd/instances/{instance or 'default'}/usage"
        env = dict(kwargs.get("extra_env", {}))
        if name == "own-folder":
            folder = tmp_path / name / "run-usage"
            folder.mkdir(parents=True)
            (folder / "expert-use-test--model.json").write_text("{}")
            env["CUTEAFD_USAGE_DIR"] = str(folder)
        if saved:
            kept = home / f".cache/cuteafd/instances/{saved}/usage"
            kept.mkdir(parents=True)
            (kept / "expert-use-test--model.json").write_text("{}")
        keys = f"RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\nEXPERT_SWAP_BOUNDARY={boundary}\n"
        res = _family_launch_result(tmp_path / name, config, model, keys + (f"INSTANCE={instance}\n" if instance else ""),
                                    root_launcher=True, **{**kwargs, "extra_env": env})
        assert res.returncode == 0, (name, res.stderr)
        plans = _deployment_plans(res)
        assert plans, res.stderr
        for plan in plans:
            assert (f"{folder}:/run/cuteafd/usage:ro" in plan) == reads, (name, plan)
            assert ("CUTEAFD_USAGE_DIR=/run/cuteafd/usage" in plan) == reads, (name, plan)
            # An older image would refuse an option that it doesn't know.
            assert "--usage-dir" not in plan, (name, plan)


@pytest.mark.parametrize("family", ["ling33", "glm5_flash", "deepseek_v41"])
def test_a_restart_stops_the_server_in_order_and_plans_with_what_it_saved(tmp_path, family):
    """#1744: a server restarted within its first minute has no file yet and saves it when it is stopped. The plan for the new
    server has to come after that, also where a first plan runs while the old server is still up."""
    config, model, keys, kwargs = {
        "ling33": (_ling33_config(), "test/ling33-fitq2", "SPARK_COUNT=2\n", {}),
        "glm5_flash": (GLMF_FITQ_CONFIG, "test/glmf", EXL3_PREFILL_KEYS + "EXL3_PREFILL=rtx:int8\n", {}),
        "deepseek_v41": (V41_FITQ_CONFIG, "test/v41-fitq2", "SPARK_COUNT=2\n", {"extra_env": {"STUB_SERVED_MODEL_ID": "test/v41-fitq2"}}),
    }[family]
    folder = tmp_path / "home/.cache/cuteafd/instances/default/usage"
    res = _family_launch_result(tmp_path, config, model, "RTX_GPUS=1\nSPECULATOR=off\nVISION=off\nEXPERT_SWAP_BOUNDARY=on\n" + keys,
                                restart=True, saves_at_stop=folder / "expert-use-test--model.json", **kwargs)
    assert res.returncode == 0, res.stderr
    plans = _deployment_plans(res)
    assert len(plans) == (2 if family == "glm5_flash" else 1), res.stderr
    assert [f"{folder}:/run/cuteafd/usage:ro" in plan for plan in plans] == [False, True][-len(plans):], plans
    lines = [line for line in res.stderr.splitlines() if line.startswith("docker ")]
    at = lambda what: next(i for i, line in enumerate(lines) if what in line)
    assert at("docker stop -t 30 cuteafd-coordinator") < at("docker rm -f cuteafd-coordinator") < at("/run/cuteafd/usage:ro"), lines


def test_v41_heads_restart_refreshes_saved_usage_after_preflight(tmp_path):
    folder = tmp_path / "home/.cache/cuteafd/instances/default/usage"
    keys = ("RTX_GPUS=2\nSPECULATOR=off\nVISION=off\nEXPERT_SWAP_BOUNDARY=on\n"
            "ATTENTION_PLACEMENT=heads\nSPARK_COUNT=2\n")
    result = _family_launch_result(tmp_path, V41_FITQ_CONFIG, "test/v41-fitq2", keys, (0, 1),
        restart=True, saves_at_stop=folder / "expert-use-test--model.json",
        encoder_plan={"attention_placement": "heads"}, extra_env={"STUB_SERVED_MODEL_ID": "test/v41-fitq2"})
    assert result.returncode == 0, result.stderr
    plans = _deployment_plans(result)
    assert len(plans) == 2, plans
    assert [f"{folder}:/run/cuteafd/usage:ro" in plan for plan in plans] == [False, True], plans
    assert all(plan[plan.index("--attention-placement") + 1] == "heads" for plan in plans)
    assert result.stderr.index("--deployment ") < result.stderr.index("docker stop -t 30 cuteafd-coordinator")
    assert result.stderr.index("docker rm -f cuteafd-coordinator") < result.stderr.index("/run/cuteafd/usage:ro")


def test_expert_prefill_on_card_reaches_the_plan_and_the_coordinator_only(tmp_path):
    """#1685: EXPERT_PREFILL_ON_CARD=all goes to cuteafd plan and serve-* of NemoChonk, Ling and GLM-5.4, never to a Spark; `none`
    leaves the commands as they were; without expert paging, for another family or with another value it is refused."""
    nemochonk_ckpt = tmp_path / "nemochonk-ckpt"
    nemochonk_ckpt.mkdir(parents=True)
    (nemochonk_ckpt / "params.json").write_text(json.dumps(_nemochonk_config(with_mtp=True)))
    (nemochonk_ckpt / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp_linear.weight": "consolidated-0001-of-0001.safetensors"}}
    ))
    keys = "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\n"

    def launch(fam, name, extra):
        config, model, kwargs = {
            "nemochonk": (_nemochonk_config(with_mtp=True), NEMOCHONK_MODEL, {"checkpoint_source": nemochonk_ckpt}),
            "ling33": (_ling33_config(), "test/ling33-fitq2", {}),
            "glm54": (_glm54_config(), "test/glm54-fitq2", {}),
            "glm5_flash": (GLMF_FITQ_CONFIG, "test/glmf-fitq2", {}),
        }[fam]
        if fam != "glm5_flash":
            kwargs["extra_args"] = ("--wip", f"epc-{fam}")
        return _family_launch_result(tmp_path / f"{fam}-{name}", config, model, keys + extra, root_launcher=True, **kwargs)

    for fam in ("nemochonk", "ling33", "glm54"):
        plans, serves = {}, {}
        for name, extra in (("unset", ""), ("none", "EXPERT_PREFILL_ON_CARD=none\n"), ("all", "EXPERT_PREFILL_ON_CARD=all\n")):
            res = launch(fam, name, "EXPERT_SWAP_BOUNDARY=on\n" + extra)
            assert res.returncode == 0, (fam, name, res.stderr)
            plans[name] = _deployment_plans(res)
            lines = res.stderr.splitlines()
            serves[name] = next(line for line in lines if f"serve-{fam} --snapshot" in line)
            workers = [line for line in lines if "expertd-native --snapshot" in line]
            assert len(workers) == 2 and not any("prefill-on-card" in line for line in workers), (fam, workers)
        assert plans["all"] and all(plan[plan.index("--expert-prefill-on-card") + 1] == "all" for plan in plans["all"]), (fam, plans["all"])
        assert _kv_flag(serves["all"], "--expert-prefill-on-card") == "all", serves["all"]
        for name in ("unset", "none"):
            assert not any("--expert-prefill-on-card" in plan for plan in plans[name]), (fam, plans[name])
            assert "--expert-prefill-on-card" not in serves[name], serves[name]

    for fam, name, extra, message in (
        ("ling33", "off", "EXPERT_PREFILL_ON_CARD=all\n", "EXPERT_PREFILL_ON_CARD=all needs EXPERT_SWAP_BOUNDARY=static or on"),
        ("ling33", "bad", "EXPERT_SWAP_BOUNDARY=on\nEXPERT_PREFILL_ON_CARD=half\n", "EXPERT_PREFILL_ON_CARD must be none or all"),
        ("glm5_flash", "all", "EXPERT_SWAP_BOUNDARY=on\nEXPERT_PREFILL_ON_CARD=all\n", "EXPERT_PREFILL_ON_CARD=all is unsupported for glm5_flash"),
    ):
        refused = launch(fam, f"refused-{name}", extra)
        assert refused.returncode == 2 and message in refused.stderr, (fam, name, refused.returncode, refused.stderr)
        assert not _deployment_plans(refused), (fam, name)


def test_expert_swap_boundary_default_off_set_override_dry_run_and_refusals(tmp_path):
    """#1670: default/explicit off omits the flag; run.sh --set overrides config (including --dry-run);
    invalid values and unsupported families fail closed with exit 2 before plan or serve."""
    base_keys = "RTX_GPUS=1\nSPARK_COUNT=2\nSPECULATOR=off\nVISION=off\n"
    # Default (unset) and explicit off omit --expert-swap-boundary from plan and serve.
    for label, extra in (("unset", ""), ("off", "EXPERT_SWAP_BOUNDARY=off\n")):
        res = _family_launch_result(
            tmp_path / f"glmf-{label}",
            GLMF_FITQ_CONFIG,
            "test/glmf-fitq2",
            base_keys + extra,
            root_launcher=True,
        )
        assert res.returncode == 0, res.stderr
        assert "--expert-swap-boundary" not in res.stderr, res.stderr

    # run.sh --set EXPERT_SWAP_BOUNDARY=on overrides config EXPERT_SWAP_BOUNDARY=off in --dry-run.
    dry = _family_launch_result(
        tmp_path / "glmf-set-dry-run",
        GLMF_FITQ_CONFIG,
        "test/glmf-fitq2",
        base_keys + "EXPERT_SWAP_BOUNDARY=off\n",
        root_launcher=True,
        extra_args=("--set", "EXPERT_SWAP_BOUNDARY=on", "--dry-run"),
    )
    assert dry.returncode == 0, dry.stderr
    dry_plans = _deployment_plans(dry)
    assert dry_plans and all(
        "--expert-swap-boundary" in plan and plan[plan.index("--expert-swap-boundary") + 1] == "on"
        for plan in dry_plans
    ), dry_plans
    assert "serve-glmf --snapshot" not in dry.stderr, dry.stderr

    # Invalid values fail closed before plan or serve with exit 2.
    for bad in ("bogus", "auto", "ON", "STATIC", "true", "1"):
        bad_res = _family_launch_result(
            tmp_path / f"bad-{bad}",
            GLMF_FITQ_CONFIG,
            "test/glmf-fitq2",
            base_keys + f"EXPERT_SWAP_BOUNDARY={bad}\n",
            root_launcher=True,
        )
        assert bad_res.returncode == 2, (bad, bad_res.returncode, bad_res.stderr)
        assert "EXPERT_SWAP_BOUNDARY must be off, static, or on" in bad_res.stderr, (bad, bad_res.stderr)
        assert not _deployment_plans(bad_res) and "serve-glmf --snapshot" not in bad_res.stderr

    # Unsupported families (Qwen4 FlashNext, MiMo) fail closed for on/static and off.
    unsupported = (
        ("qwen4", _kv_kind_config("qwen4"), "test/qwen4-flashnext", base_keys),
        ("mimo_v2", _kv_kind_config("mimo_flash"), "test/mimo-v2", base_keys),
    )
    for fam, cfg_dict, model_id, keys in unsupported:
        for enabled in ("static", "on"):
            refused = _family_launch_result(
                tmp_path / f"unsupported-{fam}-{enabled}",
                cfg_dict,
                model_id,
                keys + f"EXPERT_SWAP_BOUNDARY={enabled}\n",
                root_launcher=True,
            )
            assert refused.returncode == 2, (fam, enabled, refused.returncode, refused.stderr)
            assert f"EXPERT_SWAP_BOUNDARY={enabled} is unsupported for {fam}" in refused.stderr, (fam, refused.stderr)
            assert not _deployment_plans(refused)

        unused = _family_launch_result(
            tmp_path / f"unused-{fam}-off",
            cfg_dict,
            model_id,
            keys + "EXPERT_SWAP_BOUNDARY=off\n",
            root_launcher=True,
        )
        assert unused.returncode == 2, (fam, unused.returncode, unused.stderr)
        assert "unused configuration key: EXPERT_SWAP_BOUNDARY" in unused.stderr, (fam, unused.stderr)
        assert not _deployment_plans(unused)


@pytest.mark.parametrize("v41", [False, True])
@pytest.mark.parametrize("source", ["home", "xdg", "override"])
def test_kernel_cache_worker_launch(tmp_path, v41, source):
    local = tmp_path / "home/.cache/cuteafd/kernels"
    remote = tmp_path / "spark/.cache/cuteafd/kernels"
    env = {"STUB_REMOTE_HOME": str(tmp_path / "spark")}
    if source == "xdg":
        env.update(XDG_CACHE_HOME=str(tmp_path / "local-xdg"), STUB_REMOTE_XDG=str(tmp_path / "spark-xdg"))
        local, remote = (tmp_path / f"{host}-xdg/cuteafd/kernels" for host in ("local", "spark"))
    if source == "override":
        local = remote = tmp_path / "cache $HOME; (literal) & 'quoted'"
        env["CUTEAFD_KERNEL_CACHE_DIR"] = str(local)
    config = {"model_type": "deepseek_v41"} if v41 else GLMF_CONFIG
    model = "deepseek-ai/DeepSeek-V4.1-Flash" if v41 else "test/glmf"
    keys = "SPARK_COUNT=2\nVISION=off\n" if v41 else "SPARK_COUNT=2\nRTX_GPUS=1\nSPECULATOR=off\n"
    result = _family_launch_result(tmp_path, config, model, keys, extra_env=env, execute_workers=True,
                                   extra_args=("--wip", "cache-test") if v41 else ())
    assert result.returncode == 0, result.stderr
    runs = [line for line in result.stderr.splitlines() if line.startswith("docker run -d ")]
    assert len(runs) == 3, runs
    for line in runs:
        cache = remote if " expertd-native " in line else local
        assert cache.is_dir()
        assert f"--mount type=bind,src={cache},dst=/var/cache/cuteafd/kernels -e CUTEAFD_KERNEL_CACHE_DIR=/var/cache/cuteafd/kernels " in line


@pytest.mark.parametrize("action", ["restart", "dry-run", "config"])
def test_kernel_cache_reject_before_teardown(tmp_path, action):
    path = tmp_path / "plain-file"
    path.touch()
    keys = "CUTEAFD_KERNEL_CACHE_DIR=/invalid\n" if action == "config" else ""
    result = _family_launch_result(tmp_path, GLMF_CONFIG, "test/glmf", keys, restart=action == "restart",
        extra_args=("--dry-run",) if action == "dry-run" else (),
        extra_env={"CUTEAFD_KERNEL_CACHE_DIR": str(path) + ("/." if action == "dry-run" else "")})
    assert result.returncode == 2, result.stderr
    expected = {"config": "unknown configuration key: CUTEAFD_KERNEL_CACHE_DIR", "restart": "cannot create kernel cache",
                "dry-run": "CUTEAFD_KERNEL_CACHE_DIR must be an absolute directory"}
    assert expected[action] in result.stderr
    _nothing_stopped(result)
