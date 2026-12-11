"""Offline tests: no real compiler, cache, Docker, resource lease or GPU."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("placement_admission", ROOT / "scripts/build/export-placement-inputs.py")
publisher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(publisher)
G = publisher.GIB


@pytest.mark.parametrize("available,cap,policy,jobs,expected", [
    (128,128,1,16,(36,1)), (128,128,2,16,(68,2)), (95,95,2,16,(36,1)),
    (128,50,2,16,(36,1)), (128,128,2,1,(36,1)), (100,68,2,16,(68,2)),
])
def test_host_admission(available, cap, policy, jobs, expected):
    plan = publisher.placement_host_plan(available*G, cap*G, policy, jobs)
    assert (plan["cap_bytes"]//G, plan["workers"]) == expected


@pytest.mark.parametrize("h,cap,p,jobs", [(67,67,1,1),(128,35,2,16),(128,128,3,16),(128,128,2,0)])
def test_host_admission_fails_closed(h, cap, p, jobs):
    with pytest.raises(ValueError):
        publisher.placement_host_plan(h*G, cap*G, p, jobs)


def test_actual_container_only_shrinks(monkeypatch):
    receipt = publisher.placement_host_plan(128*G, 128*G, 2, 16)
    assert publisher.placement_container_plan(receipt,68*G,64*G,9,16) == 2
    assert publisher.placement_container_plan(receipt,68*G,63*G,9,16) == 1
    assert publisher.placement_container_plan(receipt,68*G,64*G,1,16) == 1
    assert publisher.placement_container_plan(receipt,68*G,64*G,None,1) == 1
    for limit, headroom in ((69,68),(35,32),(68,31)):
        with pytest.raises(ValueError):
            publisher.placement_container_plan(receipt,limit*G,headroom*G,None,16)
    with pytest.raises(ValueError):
        publisher.placement_container_plan({**receipt,"policy_workers":1},68*G,64*G,None,16)
    monkeypatch.setenv(publisher.ADMISSION_ENV, json.dumps(receipt))
    assert publisher.ADMISSION_ENV not in publisher.pinned_worker_env()
    monkeypatch.delenv(publisher.ADMISSION_ENV)
    with pytest.raises(ValueError, match="admitted CPU"):
        publisher.admitted_placement_workers(None)


def test_finite_cgroup_and_no_extra_swap(tmp_path):
    membership = tmp_path/"membership"
    root = tmp_path/"cgroup"
    member = root/"a"
    member.mkdir(parents=True)
    membership.write_text("0::/a\n")
    (member/"memory.max").write_text(str(68*G))
    (member/"memory.swap.max").write_text("0")
    (root/"memory.max").write_text(str(36*G))
    assert publisher.placement_container_limits(membership, root) == 36*G
    (member/"memory.swap.max").write_text("max")
    with pytest.raises(ValueError, match="no extra swap"):
        publisher.placement_container_limits(membership, root)
    (member/"memory.swap.max").write_text("0")
    membership.write_text("0::/../foreign\n")
    with pytest.raises(ValueError):
        publisher.placement_container_limits(membership, root)


def test_cancel_drains_mock_subprocess_descendant(tmp_path):
    """Use only isolated Python processes, including an escaped child session."""
    pidfile = tmp_path/"pid"
    child = ("import subprocess,sys,time,pathlib; "
             "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True); "
             "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)")
    with publisher.WorkerRuns() as runs, (tmp_path/"log").open("w") as log:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(runs.run,[sys.executable,"-c",child,str(pidfile)],
                                 env=dict(os.environ),log=log,timeout=30)
            deadline = time.monotonic()+5
            while time.monotonic()<deadline and not pidfile.exists():
                time.sleep(.02)
            assert pidfile.exists()
            pid = int(pidfile.read_text())
            runs.cancel()
            with pytest.raises((CancelledError, publisher.subprocess.CalledProcessError)):
                future.result(timeout=10)
            assert not Path(f"/proc/{pid}").exists()
            assert not runs.active
            with pytest.raises(CancelledError):
                runs.run([sys.executable,"-c","raise AssertionError"],env={},log=log,timeout=1)


@pytest.mark.parametrize("workers", [1,2])
def test_publish_scheduler_orders_catalog_and_bounds_workers(tmp_path, monkeypatch, workers):
    jobs = [("programs","main.py",["--geometry","x"]),("other","package.py",[])]
    monkeypatch.setattr(publisher,"admitted_placement_workers",lambda requested: workers)
    monkeypatch.setattr(publisher,"source_hashes",lambda *args:{})
    monkeypatch.setattr(publisher,"require_job_specs",lambda: None)
    monkeypatch.setattr(publisher,"export_jobs",lambda: jobs)
    monkeypatch.setattr(publisher,"pmul_inputs",lambda:{})
    original_load = publisher.compare.load_file
    def load(name, path):
        if name == "placement_filesystem":
            from types import SimpleNamespace
            return SimpleNamespace(check_path=lambda _: None)
        return original_load(name,path)
    monkeypatch.setattr(publisher.compare,"load_file",load)
    order = []
    active = 0
    max_active = 0
    lock = threading.Lock()
    def work(name):
        nonlocal active,max_active
        with lock:
            order.append(name)
            active += 1
            max_active = max(active,max_active)
        time.sleep(.03)
        with lock:
            active -= 1
    def fake_worker(payload, staging, timeout, env, log, runs):
        output = Path(payload["output"])
        if payload.get("catalog_only"):
            work("catalog")
            (output/"program-catalog.json").write_text(json.dumps({"programs":[{"name": x,"labels":[x]} for x in "ab"]}))
        else:
            work("shard")
    monkeypatch.setattr(publisher,"run_worker",fake_worker)
    monkeypatch.setattr(publisher,"merge_program_shards",lambda *args: {})
    monkeypatch.setattr(publisher,"check_job_sm170",lambda *args,**kwargs: work("sm170") or {})
    actual_compile = publisher.compile_job
    def compile_job(job, staging, previous, lock, timeout, backend_cache, verify_skips, **kwargs):
        if job[0]=="programs" and workers>1:
            return actual_compile(job,staging,previous,lock,timeout,backend_cache,verify_skips,**kwargs)
        work(job[0])
        return {}
    monkeypatch.setattr(publisher,"compile_job",compile_job)
    monkeypatch.setattr(publisher,"publish_compiled", lambda *args, **kwargs: order.append("seal"))
    if workers==1:
        monkeypatch.setattr(publisher,"ThreadPoolExecutor",lambda **kw: pytest.fail("W1 must run inline"))
    publisher.publish(tmp_path/"out",tmp_path/"stage",1,workers)
    assert order[0] == ("catalog" if workers==2 else "programs")
    assert order[-1]=="seal" and max_active<=workers
    if workers==2:
        assert order.count("shard")==2 and order.count("sm170")==1


@pytest.mark.parametrize("missing", ["role", "generation", "ticket", "build", "export-mem", "name"])
def test_wrapper_admission_refuses_before_image_calls(tmp_path, missing):
    """Copy only launcher/label helper and fixture stub; no Docker executable."""
    import shutil
    import subprocess
    for relative in ("scripts/build/cuteafd-dev.sh", "scripts/lib/peerswarm-ephemeral.sh"):
        target = tmp_path/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/relative,target)
    (tmp_path/"scripts/lib/release-common.sh").write_text(
        'release_ensure_dev_image() { echo "FORBIDDEN image call"; exit 99; }\n')
    gen = "a"*32
    env = {"PATH":"/usr/bin:/bin","HOME":str(tmp_path),"CUTEAFD_PLACEMENT_EXPORT":"1",
           "PEERSWARM_JOB_GEN":gen,"PEERSWARM_JOB_ID":"99","PEERSWARM_JOB_WORKSPACE":"b"*64,
           "PEERSWARM_JOB_UNIT":f"peerswarm-cuteafd-test-r1-{gen}.service",
           "PEERSWARM_RESOURCE_TICKET":"77","PEERSWARM_LOCKS_HELD":"build,export-mem"}
    role = "cpu"
    if missing=="role": role="dev"
    elif missing=="generation": env.pop("PEERSWARM_JOB_GEN")
    elif missing=="ticket": env.pop("PEERSWARM_RESOURCE_TICKET")
    elif missing=="name": env["CUTEAFD_DEV_CONTAINER_NAME"]="foreign"
    else: env["PEERSWARM_LOCKS_HELD"] = "export-mem" if missing=="build" else "build"
    result = subprocess.run(["bash",str(tmp_path/"scripts/build/cuteafd-dev.sh"),role],
                            env=env,text=True,capture_output=True)
    assert result.returncode==2 and "FORBIDDEN" not in result.stdout


@pytest.mark.parametrize("flag,policy,requested,workers", [
    ("1", None, "", 1), ("1", "2", "", 2), ("1", "2", "50g", 1),
    ("1", "3", "", None), ("2", None, "", None), ("1", "2", "20g", None),
])
def test_wrapper_happy_path_argv_and_refusal(tmp_path, flag, policy, requested, workers):
    """Execute the full launcher against fixture-only fake Python and Docker commands."""
    import shutil
    import subprocess
    repo = tmp_path / "repo"
    for relative in ("scripts/build/cuteafd-dev.sh", "scripts/lib/peerswarm-ephemeral.sh"):
        dst = repo / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dst)
    (repo / "scripts/lib/release-common.sh").write_text(
        'release_ensure_dev_image() { printf "image\\n" >> "$EVENTS"; }\n')
    (repo / "scripts/lib/peerswarm.sh").write_text(
        'cuteafd_cache_root() { printf "%s/cache\\n" "$HOME"; }\n'
        'peerswarm_repo_root() { printf "%s\\n" "$HOME"; }\n')
    (repo / "scripts/build/compiler-cache.sh").write_text('')
    (repo / "scripts/build/build-caches.sh").write_text(
        'cuteafd_build_cache_defaults() { :; }\n'
        'cuteafd_build_cache_docker_args() { printf "%s\\n" "-e" "CUTEAFD_EXPORT_JOBS=12"; }\n')
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    py = fakebin / "python3"
    py.write_text(f"#!{sys.executable}\n" + '''
import importlib.util, json, os, sys
from pathlib import Path
name = Path(sys.argv[1]).name
args = sys.argv[2:]
with open(os.environ["CALLS"], "a") as out:
    out.write(json.dumps([name, args]) + "\\n")
def load(path):
    spec = importlib.util.spec_from_file_location("fixture", Path(os.environ["ORIGINAL"]) / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
try:
    if name == "peerswarm-ephemeral-memory.py":
        m = load("scripts/lib/peerswarm-ephemeral-memory.py")
        print(m.resolve_cap(args[0], "MemAvailable: 134217728 kB\\n"))
    elif name == "export-placement-inputs.py":
        m = load("scripts/build/export-placement-inputs.py")
        assert args[0] == "--placement-admission-plan"
        receipt = m.placement_host_plan(128*m.GIB, int(args[2]), int(args[4]), 12)
        print(f"{receipt['cap_bytes']}|{receipt['workers']}|{json.dumps(receipt)}")
    elif name in ("verify-sparkinfer-source.py", "assert-build-filesystem.py"):
        pass
    elif name == "dev-toolchain.py":
        print("fixture-toolchain")
    else:
        raise AssertionError(name)
except ValueError as e:
    print(e, file=sys.stderr)
    sys.exit(2)
''')
    docker = fakebin / "docker"
    docker.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
args = sys.argv[1:]
with open(os.environ["DOCKER_CALLS"], "a") as out:
    out.write(json.dumps(args)+"\\n")
if args[:2] == ["image", "inspect"]:
    print("sha256:fixture")
elif args[0] != "run":
    raise AssertionError(args)
''')
    for command in (py, docker):
        command.chmod(0o755)
    gen = "c"*32
    env = {"PATH":f"{fakebin}:/usr/bin:/bin","HOME":str(tmp_path),"CUTEAFD_PLACEMENT_EXPORT":flag,
           "CUTEAFD_DEV_MEMORY":requested,"PEERSWARM_JOB_GEN":gen,"PEERSWARM_JOB_ID":"88",
           "PEERSWARM_JOB_WORKSPACE":"b"*64,"PEERSWARM_JOB_UNIT":f"peerswarm-test-r1-{gen}.service",
           "PEERSWARM_RESOURCE_TICKET":"77","PEERSWARM_LOCKS_HELD":"build,export-mem",
           "EVENTS":str(tmp_path/"events"),"CALLS":str(tmp_path/"calls"),
           "DOCKER_CALLS":str(tmp_path/"docker"),"ORIGINAL":str(ROOT)}
    if policy is not None:
        env["CUTEAFD_PLACEMENT_POLICY_WORKERS"] = policy
    result = subprocess.run(["bash", str(repo/"scripts/build/cuteafd-dev.sh"), "cpu", "--", "fixture", "separate arg"],
                            env=env, text=True, capture_output=True)
    if workers is None:
        assert result.returncode == 2
        assert not (tmp_path/"events").exists()
        assert not (tmp_path/"docker").exists()
    else:
        assert result.returncode == 0, result.stderr
        calls = [json.loads(line) for line in (tmp_path/"docker").read_text().splitlines()]
        assert len(calls) == 2 and calls[0][:2] == ["image", "inspect"]
        argv = calls[1]
        cap = str((4+workers*32)*G)
        assert argv[argv.index("--memory")+1] == argv[argv.index("--memory-swap")+1] == cap
        assert argv.count("--memory") == argv.count("--memory-swap") == 1
        assert argv[argv.index("--name")+1] == f"cuteafd-placement-88-{gen}"
        for label in ("io.peerswarm.managed=ephemeral-job", "io.peerswarm.job_id=88",
                      f"io.peerswarm.generation={gen}", "io.peerswarm.ticket_seq=77"):
            assert label in argv
        receipt = json.loads(next(item.split("=",1)[1] for item in argv if item.startswith("PEERSWARM_PLACEMENT_ADMISSION=")))
        assert receipt["cap_bytes"] == int(cap) and receipt["workers"] == workers
        assert "CUDA_VISIBLE_DEVICES=" in argv and "NVIDIA_VISIBLE_DEVICES=void" in argv
        assert not any(arg.startswith(("--device", "--gpus")) for arg in argv)
        values = [arg for arg in argv if arg.startswith("CUTEAFD_EXPORT_JOBS=")]
        assert values == ["CUTEAFD_EXPORT_JOBS=12", f"CUTEAFD_EXPORT_JOBS={workers}"]
        assert argv[-2:] == ["fixture", "separate arg"]
        calls = [json.loads(line) for line in (tmp_path/"calls").read_text().splitlines()]
        assert calls[0][0] == "peerswarm-ephemeral-memory.py" and calls[0][1][0] == requested
        assert calls[1][0] == "export-placement-inputs.py"
        assert calls[1][1][2] == str((50 if requested else 128)*G)


@pytest.mark.parametrize("membership,limit,swap,valid", [
    ("0::/\n", str(36*G), "0", True),
    ("0::/\n", "max", "0", False),
    ("0::/\n", str(36*G), "4096", False),
    ("7:memory:/a\n", str(36*G), "0", False),
])
def test_cgroup_private_root_and_refusals(tmp_path, membership, limit, swap, valid):
    root = tmp_path/"cgroup"
    root.mkdir()
    member = tmp_path/"membership"
    member.write_text(membership)
    (root/"memory.max").write_text(limit)
    (root/"memory.swap.max").write_text(swap)
    if valid:
        assert publisher.placement_container_limits(member, root) == 36*G
    else:
        with pytest.raises(ValueError):
            publisher.placement_container_limits(member, root)


@pytest.mark.parametrize("catalog,workers", [
    ({}, 2), (None, 2), ({"programs":{}}, 2), ({"programs":[]}, 2),
    ({"programs":[None]}, 2), ({"programs":[{"name":"../x","labels":["x"]}]}, 2),
    ({"programs":[{"name":"x","labels":[]}]}, 2),
    ({"programs":[{"name":"x","labels":["../x"]}]}, 2),
    ({"programs":[{"name":"x","labels":["x"]}]}, 0),
])
def test_malformed_shard_catalog_fails(catalog, workers):
    with pytest.raises(ValueError):
        publisher.program_shards(catalog,workers)


def test_one_group_no_empty_shards():
    assert publisher.program_shards({"programs":[{"name":"a","labels":["a170","a188"]}]},2) == [["a170","a188"]]


def test_admission_cli_reports_oserror(monkeypatch, capsys):
    def missing(*args):
        raise OSError("fixture unavailable")
    monkeypatch.setattr(publisher, "placement_host_admission", missing)
    monkeypatch.setattr(sys, "argv", ["export-placement-inputs.py","--placement-admission-plan",
                        "--placement-cap","123","--placement-policy-workers","1"])
    with pytest.raises(SystemExit) as error:
        publisher.main()
    assert error.value.code == 2 and "fixture unavailable" in capsys.readouterr().err


@pytest.mark.parametrize("fault", ["shard", "package", "SIGTERM", "SIGINT", "timeout"])
def test_publish_failure_drains_sibling_and_never_seals(tmp_path, monkeypatch, fault):
    """Real harmless child supervision, mocked compiler/catalog/checkout admission."""
    import signal
    from types import SimpleNamespace
    class PrimaryError(RuntimeError):
        pass
    jobs = [("programs","main.py",["--geometry","x"])]
    if fault in ("shard", "package"):
        jobs += [("package","package.py",[]), ("queued","package.py",[])]
    groups = "ab" if fault == "shard" else "a"
    if fault == "shard":
        # Deliver the cancelled sibling result first, not the failing shard.
        # Preserve the first cause even when future observation order differs.
        monkeypatch.setattr(publisher, "as_completed", lambda pending: iter(pending))
    monkeypatch.setattr(publisher,"admitted_placement_workers",lambda _: 2)
    monkeypatch.setattr(publisher,"source_hashes",lambda *_:{})
    monkeypatch.setattr(publisher,"require_job_specs",lambda: None)
    monkeypatch.setattr(publisher,"export_jobs",lambda: jobs)
    monkeypatch.setattr(publisher,"pmul_inputs",lambda:{})
    monkeypatch.setattr(publisher.compare,"load_file",lambda *args: SimpleNamespace(check_path=lambda _:None))
    monkeypatch.setattr(publisher,"publish_compiled",lambda *args, **kwargs: pytest.fail("failed publication sealed"))
    pidfile = tmp_path/"pid"
    child = ("import subprocess,sys,time,pathlib; "
             "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True); "
             "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)")
    def started():
        deadline = time.monotonic()+5
        while not pidfile.exists() and time.monotonic()<deadline:
            time.sleep(.02)
        assert pidfile.exists()
    def fail():
        started()
        raise PrimaryError("root-cause fixture")
    def fake_worker(payload, staging, timeout, env, log, runs):
        if payload.get("catalog_only"):
            (Path(payload["output"])/"program-catalog.json").write_text(json.dumps(
                {"programs":[{"name": x,"labels":[x]} for x in groups]}))
        elif payload["selected_objects"]==["a"]:
            runs.run([sys.executable,"-c",child,str(pidfile)],env=env,log=log,
                     timeout=1 if fault=="timeout" else 15)
        else:
            fail()
    monkeypatch.setattr(publisher,"run_worker",fake_worker)
    actual_compile = publisher.compile_job
    package_calls = []
    def compile_job(job, *args, **kwargs):
        if job[0]=="programs":
            return actual_compile(job,*args,**kwargs)
        package_calls.append(job[0])
        if job[0]=="package" and fault=="package":
            fail()
        pytest.fail("queued package body ran after cancellation")
    monkeypatch.setattr(publisher,"compile_job",compile_job)
    # Count each supervisor's terminate call, including repeated cancellation
    # checks/grace and outer context exit.
    terminations = []
    terminate = publisher.subprocess.Popen.terminate
    def tracked_terminate(process):
        terminations.append(process.pid)
        return terminate(process)
    monkeypatch.setattr(publisher.subprocess.Popen,"terminate",tracked_terminate)
    sender = None
    old_signal = None
    if fault.startswith("SIG"):
        sig = getattr(signal, fault)
        old_signal = signal.getsignal(sig)
        def send():
            started()
            os.kill(os.getpid(),sig)  # this pytest process only, handler is installed
        sender = threading.Thread(target=send)
        sender.start()
    try:
        expected = PrimaryError if fault in ("shard", "package") else (
            publisher.subprocess.CalledProcessError if fault=="timeout"
            else (CancelledError, publisher.subprocess.CalledProcessError))
        with pytest.raises(expected) as error:
            publisher.publish(tmp_path/"output",tmp_path/"staging",20,2)
        if fault in ("shard","package"):
            assert str(error.value)=="root-cause fixture"
        elif fault=="timeout":
            assert error.value.returncode==124
    finally:
        if sender:
            sender.join(timeout=6)
            assert not sender.is_alive()
            assert signal.getsignal(sig) is old_signal
    assert pidfile.exists()
    assert not Path(f"/proc/{int(pidfile.read_text())}").exists()
    assert "queued" not in package_calls
    assert package_calls == (["package"] if fault=="package" else [])
    assert len(terminations)==len(set(terminations))
    assert len(terminations)==(0 if fault=="timeout" else 1)
    assert not (tmp_path/"output/INPUTS.json").exists()
