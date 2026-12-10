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
