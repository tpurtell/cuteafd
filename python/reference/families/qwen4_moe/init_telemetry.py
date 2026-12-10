"""Explicit init/rotary-only diagnostic, not a model forward or qualification.

No CUDA or subprocess invocation on import. A separate approved offline
launcher must enforce hardware lease, pressure, process cleanup and wall cap.
This probe intentionally establishes a CUDA context; it cannot certify the
unmodified E32/localization startup or reproduce its numerical failure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

from . import sources

SCHEMA = "cuteafd.qwen559.init-only-diagnostic/1"
RUNTIME_SHA = "ebc020b6919e7df2ceb32bd099f37bbf707a9a06b5badad4be1a239797f5af24"
IMAGE_SHA = "f1ea6930cc4fb29c63399d804f0a63ed3cc1db536b7870066189102a6acdd9d3"
CONFIG_SHA = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
VENDOR_SHA = "c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164"
MAX_RECEIPT_BYTES = 1 << 20
MAX_TOOL_OUTPUT = 8192
MEM_KEYS = ("MemFree", "MemAvailable", "Cached", "Dirty", "AnonPages", "Shmem")
PROC_KEYS = ("VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem", "VmSize")
ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG",
            "CUDA_MODULE_LOADING", "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
            "CUDA_LAUNCH_BLOCKING", "USE_HUB_KERNELS")
STAT_KEYS = ("allocated_bytes.all.current", "active_bytes.all.current",
             "reserved_bytes.all.current", "inactive_split_bytes.all.current",
             "num_ooms", "num_alloc_retries")


def bounded(value, limit=512):
    return str(value)[:limit]


def error_fields(error):
    # Exception identity retained; optional code is vendor/runtime-dependent.
    code = getattr(error, "code", None)
    return {"type":type(error).__name__, "message":bounded(error, 2048),
            "code":bounded(code) if type(code) is str else code if type(code) is int else None}


def observed(fn):
    try:
        return {"value":fn(), "error":None}
    except Exception as error:
        return {"value":None, "error":error_fields(error)}


def parse_kib_fields(raw, keys):
    fields = {}
    for line in raw.splitlines():
        k, sep, rest = line.partition(":")
        if not sep or k not in keys:
            continue
        v = rest.split()
        if k in fields or len(v) != 2 or v[1] != "kB" or not v[0].isdigit():
            raise ValueError("malformed or duplicate proc KiB field")
        fields[k] = int(v[0])*1024
    return {k:fields.get(k) for k in keys}


def parse_counts(raw, keys):
    found = {}
    for line in raw.splitlines():
        cols = line.split()
        if cols and cols[0] in keys:
            if len(cols) != 2 or not cols[1].isdigit() or cols[0] in found:
                raise ValueError("malformed or duplicate cgroup counter")
            found[cols[0]]=int(cols[1])
    return {k:found.get(k) for k in keys}


def cgroup_v2(read):
    memberships = [line.split(":",2)[2] for line in read("/proc/self/cgroup").splitlines() if line.startswith("0::")]
    if len(memberships) != 1:
        raise ValueError("unavailable unambiguous v2 cgroup membership")
    path = PurePosixPath(memberships[0])
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe cgroup path")
    root = PurePosixPath("/sys/fs/cgroup")
    member = root.joinpath(*path.parts[1:])

    def memory_value(base, name):
        raw=read(str(base/name)).strip()
        if raw == "max" and name=="memory.max":
            return "max"
        if not raw.isdigit():
            raise ValueError("malformed cgroup memory value")
        return int(raw)

    # Container mounts can be namespaced; preserve unavailable fields/ancestors.
    # Cap ancestry rather than silently turn a missing limit into unlimited.
    ancestors = [member, *[a for a in member.parents if a == root or root in a.parents]]
    if len(ancestors)>16:
        raise ValueError("cgroup ancestry exceeds bounded probe")
    return {"membership":str(path),"ancestors":[{
        "path":str(base),
        "memory_current_bytes":observed(lambda base=base:memory_value(base,"memory.current")),
        "memory_max_bytes_or_max":observed(lambda base=base:memory_value(base,"memory.max")),
        "memory_events":observed(lambda base=base:parse_counts(read(str(base/"memory.events")),
            ("low","high","max","oom","oom_kill","oom_group_kill"))),
        "memory_stat_bytes":observed(lambda base=base:parse_counts(read(str(base/"memory.stat")),
            ("anon","file","inactive_file","file_dirty","shmem"))),
    } for base in ancestors]}


def host_snapshot(read=lambda path:Path(path).read_text(), env=os.environ):
    return {"pid":os.getpid(),
            "meminfo_bytes":observed(lambda:parse_kib_fields(read("/proc/meminfo"),MEM_KEYS)),
            "process_bytes":observed(lambda:parse_kib_fields(read("/proc/self/status"),PROC_KEYS)),
            "cgroup_v2":observed(lambda:cgroup_v2(read)),
            "env":{k:(bounded(env[k],256) if k in env else None) for k in ENV_KEYS}}


def cuda_snapshot(cuda):
    """Never invoke device/allocator getters unless context is established."""
    if cuda is None:
        return {"context_initialized":None,"note":"torch not loaded; no CUDA getter called","fields":{}}
    state = observed(cuda.is_initialized)
    if state["value"] is not True:
        return {"context_initialized":state["value"],"context_error":state["error"],
                "note":"no CUDA getters without established context","fields":{}}

    def memory_info():
        free,total=cuda.mem_get_info(0)
        return {"free_bytes":int(free),"total_bytes":int(total)}

    def props():
        p=cuda.get_device_properties(0)
        return {"name":bounded(p.name,128),"total_memory_bytes":int(p.total_memory),
                "capability":[int(p.major),int(p.minor)],"uuid":bounded(p.uuid,128) if getattr(p,"uuid",None) is not None else None,
                "is_integrated":p.is_integrated if type(getattr(p,"is_integrated",None)) is bool else None}

    def stats():
        d=cuda.memory_stats(0)
        return {k:int(d[k]) if k in d else None for k in STAT_KEYS}

    return {"context_initialized":True,"context_error":None,"fields":{
        "logical_device":observed(lambda:cuda.current_device()),
        "device":observed(props),
        "allocator_backend":observed(lambda:cuda.get_allocator_backend()),
        "raw_cuda_mem_get_info":observed(memory_info),
        "allocated_bytes":observed(lambda:int(cuda.memory_allocated(0))),
        "reserved_bytes":observed(lambda:int(cuda.memory_reserved(0))),
        "peak_allocated_bytes":observed(lambda:int(cuda.max_memory_allocated(0))),
        "peak_reserved_bytes":observed(lambda:int(cuda.max_memory_reserved(0))),
        "allocator_stats":observed(stats)}}


def compute_apps(run=subprocess.run):
    """Explicit opt-in external observation, not a Python-context getter.

    The later approved launcher may request one snapshot; CPU tests inject a
    runner. No shell, 5s timeout, bounded receipt, no process command line.
    NVIDIA owner query may be unavailable on integrated devices.
    """
    args=["nvidia-smi","--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
          "--format=csv,noheader,nounits"]
    p=run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5,check=False,text=True)
    if p.returncode != 0:
        raise RuntimeError(f"compute-apps exit={p.returncode}: {bounded(p.stderr)}")
    if len(p.stdout.encode())>MAX_TOOL_OUTPUT:
        raise ValueError("compute-apps output exceeds bounded inventory")
    rows=[]
    for row in csv.reader(p.stdout.splitlines()):
        if not row:
            continue
        if len(row)!=3:
            raise ValueError("unexpected compute-apps response shape")
        pid,uuid,used=(s.strip() for s in row)
        if not pid.isdigit() or not uuid or len(uuid)>128:
            raise ValueError("unexpected compute-apps owner identity")
        if not used.isdigit() and used not in ("[N/A]","N/A","[Not Supported]","Not Supported"):
            raise ValueError("unexpected compute-apps memory extent")
        rows.append({"pid":int(pid),"gpu_uuid":uuid,"used_memory_reported_MiB":int(used) if used.isdigit() else None})
    return {"rows":rows,"kind":"external nvidia-smi compute-apps; not allocator measurement"}


class Receipt:
    def __init__(self,path):
        self.path=Path(path)
        self.path.open("xb").close()
        self.size=0

    def emit(self,phase,**fields):
        row={"schema":SCHEMA,"diagnostic_only":True,"prior_qualification":"RED",
             "phase":phase,"unix_ns":time.time_ns(),"monotonic_ns":time.monotonic_ns(),**fields}
        data=json.dumps(row,sort_keys=True,allow_nan=False,separators=(",",":")).encode()+b"\n"
        if self.size+len(data)>MAX_RECEIPT_BYTES:
            raise ValueError("init diagnostic receipt cap exceeded")
        with self.path.open("ab") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        self.size+=len(data)


def emit_failure(emit,phase,error,host,cuda):
    # Primary error is written before any subsequent optional measurement;
    # telemetry exceptions must not replace the operation exception.
    try:
        emit(phase+"_error",error=error_fields(error))
    except BaseException:
        pass
    try:
        emit(phase+"_error_observation",host=host(),cuda=cuda_snapshot(cuda))
    except BaseException:
        pass


def terminal_failure(emit,error):
    try:
        emit("terminal",status="incomplete",passed=False,error=error_fields(error),
             scope="init-only; not E32/localization/qualification")
    except BaseException:
        # Original traceback remains primary even if receipt could not append.
        pass


def init_rotary_probe(cuda,rotary,emit,host,*,deadline,owner_probe=None,clock=time.monotonic):
    """One explicit init + one unchanged rotary operation, then return.

    No model/Family/weights are created. If already initialized, report that
    fact and deliberately avoid a redundant init. No warmup/allocation retry.
    """
    def check():
        if clock()>=deadline:
            raise TimeoutError("init-only wall deadline")

    check()
    before=cuda_snapshot(cuda)
    emit("before_context",host=host(),cuda=before)
    if type(before["context_initialized"]) is not bool:
        raise ValueError("CUDA context state unknown before intentional init")
    # Explicitly authorized external tool at most once, distinguish its own
    # observational side effects from passive Python-side context-state check.
    if owner_probe is not None:
        emit("external_compute_apps",observation=observed(owner_probe))
    check()
    if before["context_initialized"] is False:
        emit("context_init_begin",intentional=True)
        try:
            cuda.init()
            if cuda.is_initialized() is not True:
                raise RuntimeError("CUDA init returned without established context")
        except BaseException as error:
            emit_failure(emit,"context_init",error,host,cuda)
            raise
        emit("context_init_end",intentional=True)
    else:
        emit("context_already_initialized",intentional=False)
    emit("after_context",host=host(),cuda=cuda_snapshot(cuda))
    check()
    emit("rotary_begin",requested_device="cuda:0")
    try:
        result=rotary()
        # The actual result is supplied by the pinned vendor constructor.
        if result["inv_freq_shape"] != [32] or result["inv_freq_dtype"] != "torch.float32" or result["inv_freq_device"]!="cuda:0":
            raise ValueError("rotary result differs from pinned config/device")
    except BaseException as error:
        emit_failure(emit,"rotary",error,host,cuda)
        raise
    emit("rotary_end",result=result,host=host(),cuda=cuda_snapshot(cuda))
    emit("terminal",status="init_rotary_complete",passed=False,
         scope="init-only; not E32/localization/qualification")
    return result


def config_geometry(config_path):
    data=Path(config_path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=CONFIG_SHA:
        raise ValueError("exact original rotary config required")
    cfg=json.loads(data)["text_config"]
    rope=cfg["rope_parameters"]
    dim=int(cfg["head_dim"]*rope["partial_rotary_factor"])
    if (cfg["head_dim"],rope["partial_rotary_factor"],rope["rope_type"],dim)!=(256,.25,"default",64):
        raise ValueError("rotary geometry differs")
    return {"head_dim":256,"partial_rotary_factor":.25,"rotary_dim":dim,
            "logical_arange_elements":len(range(0,dim,2)),"logical_arange_F32_bytes":4*len(range(0,dim,2))}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot","runtime-lock","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--wall-seconds",type=int,required=True)
    p.add_argument("--compute-apps",action="store_true",help="explicit opt-in single bounded external owner observation")
    a=p.parse_args(argv)
    if (not 0<a.wall_seconds<=600 or os.environ.get("HF_HUB_OFFLINE")!="1"
            or os.environ.get("TRANSFORMERS_OFFLINE")!="1"
            or os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
            or os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256")!=IMAGE_SHA):
        p.error("reviewed exactly pinned offline init-only venue and wall cap required")
    deadline=time.monotonic()+a.wall_seconds
    rec=Receipt(a.out)
    cuda=None
    prephase="metadata"
    try:
        rec.emit("metadata_begin",host=host_snapshot(),cuda=cuda_snapshot(None),runtime_sha256=RUNTIME_SHA,
                 source_sha256=sources.sha256(__file__),image_sha256=IMAGE_SHA)
        sources.verify_metadata(a.snapshot)
        geometry=config_geometry(a.snapshot/"config.json")
        rec.emit("metadata_end",geometry=geometry,host=host_snapshot())
        prephase="runtime"
        # Verify vendor source/installed records; no model or payload load.
        rec.emit("runtime_begin",host=host_snapshot())
        proof=sources.verify_vendor(a.runtime_lock,RUNTIME_SHA)
        if proof["modeling_qwen4_moe_sha256"]!=VENDOR_SHA:
            raise ValueError("pinned vendor rotary source differs")
        import torch
        cuda=torch.cuda
        rec.emit("runtime_end",runtime=proof,torch=str(torch.__version__),compiled_cuda=str(torch.version.cuda),
                 host=host_snapshot(),cuda=cuda_snapshot(cuda))
        prephase="configure"
        from . import model
        settings=model.configure_f32()
        from transformers.models.qwen4_moe import modeling_qwen4_moe as vendor
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
        config=Qwen4MoeTextConfig(**json.loads((a.snapshot/"config.json").read_bytes())["text_config"])
        config._attn_implementation="eager"
        config._experts_implementation="eager"
        config.use_cache=False
        rec.emit("configure_end",settings=settings,requested_device="cuda",default_dtype=str(torch.get_default_dtype()),
                 host=host_snapshot(),cuda=cuda_snapshot(cuda))
    except BaseException as error:
        emit_failure(rec.emit,prephase,error,host_snapshot,cuda)
        terminal_failure(rec.emit,error)
        raise

    def rotary():
        # Same actual vendor constructor and device context as Family, but
        # deliberately no Family/Checkpoint, tokenizer, meta plan or weights.
        with torch.device("cuda"):
            obj=vendor.Qwen4MoeTextRotaryEmbedding(config)
        return {"inv_freq_shape":list(obj.inv_freq.shape),"inv_freq_dtype":str(obj.inv_freq.dtype),
                "inv_freq_device":str(obj.inv_freq.device)}

    try:
        init_rotary_probe(cuda,rotary,rec.emit,host_snapshot,deadline=deadline,
                          owner_probe=compute_apps if a.compute_apps else None)
    except BaseException as error:
        terminal_failure(rec.emit,error)
        raise


if __name__=="__main__":
    main()
