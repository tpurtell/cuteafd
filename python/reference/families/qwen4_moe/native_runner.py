"""Kakapo native fit and full-panel execution; each invocation requires an independent resource grant."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

import layer_major as lm
from fidelity_windows import canonical, finish_golden, write_scored_logits
from . import model, native_contract as contract, native_metrics as nm, native_sparse as sparse, sources
from .qualification import IDENTITY, digest
from .stage2_probes import CastTrace


class NativeExpertSlabs:
    def __init__(self, reader):
        self.reader = reader

    def __getitem__(self, index):
        if isinstance(index,torch.Tensor):
            if index.ndim or index.dtype != torch.int64:
                raise IndexError("expected native scalar long expert index")
            index=index.item()
        return self.reader[index]


def use_native_storage(block):
    experts=block.mlp.experts
    for name in ("gate_up_proj","down_proj"):
        reader=getattr(experts,name)
        if not isinstance(reader,model.LazyExperts):
            raise ValueError("expected original lazy expert slab")
        object.__setattr__(experts,name,NativeExpertSlabs(reader))


def native_head(family,hidden,start):
    if (hidden.ndim!=3 or hidden.shape[0]!=1 or hidden.shape[-1]!=family.config.hc_count*family.config.hidden_size
            or not 1<=start<hidden.shape[1] or hidden.dtype!=torch.float32):
        raise ValueError("invalid rank-three native head input")
    length=hidden.shape[1]
    logits=family.official_final(hidden)
    if logits.shape!=(1,length,family.config.vocab_size) or logits.dtype!=torch.float32:
        raise ValueError("invalid full native head output")
    for chunk in logits[0].split(32):
        if not torch.isfinite(chunk).all().item():
            raise ValueError("nonfinite native head output")
    # Slicing occurs after the one native full-length projection. Copy even on CPU
    # so the returned array cannot retain the unscored contiguous parent allocation.
    selected=logits[0,start-1:length-1].detach().to(device="cpu",copy=True).contiguous().numpy()
    return selected


def model_pressure(owner):
    from .phase_trace import PhaseTrace
    reading = PhaseTrace._psi(f"/proc/pressure/{owner}")
    if not reading or "some" not in reading or "avg10" not in reading["some"]:
        raise ValueError(f"missing {owner} PSI avg10")
    return reading["some"]["avg10"]


def available_kib():
    fields=Path("/proc/meminfo").read_text().splitlines()
    return int(next(row for row in fields if row.startswith("MemAvailable:")).split()[1])


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    lm.atomic_json(path,value)


def stage_seal(root,panel):
    evidence=Path(root)/"golden/evidence"
    out=evidence/"evidence-manifest.json"
    if out.exists():
        raise ValueError("native input seal already exists")
    files=[]
    for path in sorted(evidence.rglob("*")):
        if path.is_file():
            rel=str(path.relative_to(evidence))
            nm.checked_file(evidence,rel)
            files.append({"path":rel,"bytes":path.stat().st_size,"sha256":sources.sha256(path)})
    seal={"schema":"cuteafd.qwen4_moe.native-inputs/1","set_sha256":panel["set_sha256"],"files":files}
    write_json(out,seal)
    try:
        contract.inputs(root,panel,approved=sources.sha256(out))
    except BaseException:
        out.unlink()
        raise
    return sources.sha256(out)


def save_canary(golden,archive,hidden,hashes,logits,panel,source):
    folder=golden/"native-canary"
    folder.mkdir(exist_ok=True)
    for name,value in (("hidden.bin",hidden.detach().cpu().contiguous().numpy()),("logits.bin",logits)):
        p=folder/(name+".pending")
        with p.open("wb") as stream:
            value.tofile(stream)
            stream.flush()
            os.fsync(stream.fileno())
        p.replace(folder/name)
    hidden_sha=sources.sha256(folder/"hidden.bin")
    try:
        proof=nm.verify_canary(archive,hidden_sha,hashes,logits)
    except ValueError as exc:
        write_json(folder/"failure.json", {"passed":False, "hidden_sha256":hidden_sha,
                   "layer_hidden_sha256":hashes, "logits_sha256":sources.sha256(folder/"logits.bin"),
                   "error":str(exc)})
        raise
    proof.update(contract.canary_binding(panel,source))
    proof["router_l22_sha256"] = sources.sha256(nm.checked_file(folder, "natural-routes-l22.json"))
    write_json(folder/"replay.json",proof)
    return proof


def observe_canary_router(golden):
    def capture(_module, _args, result):
        logits, weights, ids = result
        if logits.shape != (512,256) or weights.shape != (512,8) or ids.shape != weights.shape:
            raise ValueError("unexpected native S512 router dimensions")
        write_json(golden/"native-canary"/"natural-routes-l22.json",
                   {"ids":ids.detach().cpu().tolist(), "weights_position_105":weights[105].detach().cpu().tolist(),
                    "logits_position_105":logits[105].detach().cpu().tolist()})
    return capture


def batch(family,panel,windows,golden,source,mode,trace=None):
    length=max(len(w["tokens"]) for w in windows)
    state=lm.LayerState(golden.parent/(golden.name+"-native-"+mode+"-state"),{
        "geometry":nm.GEOMETRY,"source_pin":source,"snapshot_identity":IDENTITY,"arithmetic":family.configure(),
        "set_sha256":panel["set_sha256"],"mode":mode,"compute_capability":list(torch.cuda.get_device_capability()),
        "image_sha256":os.environ["CUTEAFD_REFERENCE_IMAGE_SHA256"],"torch":str(torch.__version__),
        "state_bytes_per_layer":sum(family.state_bytes(len(w["tokens"])) for w in windows),
        "windows":{w["id"]:digest(w["tokens"]) for w in windows}})
    if state.latest is None:
        lm.wait_for_tensors(family,family.outer_tensors("embed"),0)
        try:
            pending=state.begin(-1)
            for w in windows:
                state.save(pending,w["id"],{"hidden":family.embed(w["tokens"]),**family.initial_carry(w)})
            state.commit(pending)
        finally:
            family.release_outer()
    min_available=available_kib()
    pressure_peaks = {}
    def sample_pressure():
        for owner, limit in (("cpu", 10), ("memory", 5)):
            fields = model_pressure(owner)
            pressure_peaks[owner] = max(pressure_peaks.get(owner, 0.), fields)
            if fields > limit:
                raise ValueError(f"native scorer {owner} PSI avg10 {fields} exceeded {limit}")
    sample_pressure()
    finish_sparse=[]
    for index in range(state.latest["layer"]+1,family.layers):
        tick=time.monotonic()
        lm.wait_for_shards(family,index,0)
        family.check_layer(index)
        dense=4*length**2*(3*family.config.num_attention_heads+2*family.config.indexer_n_heads)
        routing=8*length*family.config.num_experts_per_tok*(family.config.num_experts+1)
        lm.admit_reference_memory(torch.cuda,family.layer_bytes(index)+family.work_bytes(length)+dense+routing)
        block=family.load_layer(index)
        try:
            use_native_storage(block)
            pending=state.begin(index)
            for w in windows:
                wid=w["id"]
                values=state.load(wid)
                hidden=values.pop("hidden")
                with ExitStack() as hooks:
                    hooks.enter_context(family.observe(block,index))
                    if mode == "canary" and index == 22:
                        hooks.enter_context(block.mlp.gate.register_forward_hook(observe_canary_router(golden)))
                    if trace is not None:
                        hooks.enter_context(trace.observe(block,index))
                        if index in sparse.LAYERS:
                            hooks.enter_context(sparse.observe(family.reference,golden,index,length))
                    hidden,carry,reuse=family.forward(block,index,hidden,values)
                state.save(pending,wid,{"hidden":hidden,**carry},reuse=reuse)
                if mode=="canary":
                    pending["checks"].append(pending["windows"][wid]["hidden"]["sha256"])
                del hidden,carry,values
                torch.cuda.empty_cache()
            if trace is not None and index in sparse.LAYERS:
                finish_sparse.append(sparse.validate_layer(golden,index,length,record=True))
            pending["seconds_per_layer"].append({"layer":index,"seconds":time.monotonic()-tick})
            state.commit(pending)
        finally:
            family.release_layer(block)
        del block
        torch.cuda.empty_cache()
        min_available=min(min_available,available_kib())
        sample_pressure()
        print(f"native {mode} block {index+1}/40 completed",flush=True)
    lm.wait_for_tensors(family,family.outer_tensors("final"),0)
    vocab,width=family.config.vocab_size,family.config.hidden_size
    scored = max(len(w["tokens"]) - w["score_from"] for w in windows)
    # The F32 abs + two bool tiles can overlap the projection. The separate
    # host copy overlaps the projection but starts after all finite scans.
    head_owners = {"weight_load_bytes":6*vocab*width, "device_logits_bytes":4*length*vocab,
                   "decoder_state_bytes":family.state_bytes(length), "finite_tile_bytes":6*min(32,length)*vocab,
                   "scored_host_bytes":4*scored*vocab}
    live_head = (head_owners["weight_load_bytes"] + head_owners["device_logits_bytes"]
                 + head_owners["decoder_state_bytes"] + max(head_owners["finite_tile_bytes"], head_owners["scored_host_bytes"]))
    lm.admit_reference_memory(torch.cuda,live_head)
    head_tick=time.monotonic()
    written_seconds = 0.0
    family.load_final()
    entries=[]
    canary=None
    try:
        for w in windows:
            hidden=state.load(w["id"])["hidden"]
            logits=native_head(family,hidden,w["score_from"])
            write_tick = time.monotonic()
            if mode=="canary":
                canary=save_canary(golden,golden/"evidence/native-archive",hidden,state.latest["checks"],logits,panel,source)
            else:
                entry=write_scored_logits(golden,w,logits)
                write_json(golden/entry["path"]/"meta.json",entry)
                entries.append(entry)
            written_seconds += time.monotonic() - write_tick
            del hidden,logits
    finally:
        family.release_final()
    return entries,canary,finish_sparse,{"head_seconds":time.monotonic()-head_tick, "write_seconds":written_seconds,
              "forward_layer_seconds":sum(row["seconds"] for row in state.latest["seconds_per_layer"]),
              "peak_sampled_psi_avg10":pressure_peaks,"head_admission":head_owners,
              "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
              "peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              "min_mem_available_kib":min(min_available,available_kib())},state.latest["seconds_per_layer"]


def run(args,family,panel,source,gates,started):
    golden=args.out
    golden.mkdir(parents=True,exist_ok=True)
    with (golden.parent/".qwen4-native-scorer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with torch.inference_mode():
            return run_locked(args,family,panel,source,gates,started)


def run_locked(args,family,panel,source,gates,started):
    golden=args.out
    if (list(torch.cuda.get_device_capability())!=[12,1] or not torch.are_deterministic_algorithms_enabled()
            or family.config._experts_implementation!="eager" or family.config._attn_implementation!="eager"):
        raise ValueError("unsupported native scorer runtime or arithmetic")
    torch.manual_seed(0)
    first,ties,length=contract.longest(panel)
    fit_window=next(w for w in panel["windows"] if w["id"]==first)
    fit_dir=golden/"native-fit"
    if args.native_fit:
        fit_dir.mkdir(exist_ok=False)
        # The raw score/indices/attention/cutoff buffers get written a layer at a time and retained.
        needed=10*sum(np.dtype(d).itemsize*np.prod(s,dtype=np.int64) for d,s in sparse.layouts(length).values())
        import shutil
        if shutil.disk_usage(golden).free < needed+lm.HEADROOM+4*length*8192*2+512*nm.VOCAB*4:
            raise ValueError("insufficient disk for native longest-window fit")
        torch.cuda.reset_peak_memory_stats()
        trace=CastTrace()
        entries,_,layers,resources,_=batch(family,panel,[fit_window],golden,source,"fit",trace)
        base={"window_id":first,"input_length":length,"tokens_sha256":digest(fit_window["tokens"]),"passed":True}
        if [x["layer"] for x in layers]!=list(sparse.LAYERS):
            raise ValueError("incomplete native sparse fit")
        write_json(fit_dir/"sparse.json",{"schema":sparse.SCHEMA,**base,"deterministic_algorithms":True,
                                        "selector":"vendor-topk","layers":layers})
        observations = trace.receipt_layers()
        cast = contract.cast_summary(observations, family.config.ple_layer_ids)
        write_json(fit_dir/"cast-observations.json", observations)
        write_json(fit_dir/"cast.json",{"schema":"cuteafd.qwen4_moe.native-cast/1",**base,
                                       "ledger_sha256":source["cast_ledger_sha256"],"layers":cast})
        path=golden/entries[0]["path"]/"logits.bin"
        seconds=time.monotonic()-started
        fit={"schema":"cuteafd.qwen4_moe.native-fit/1",**base,"tie_ids":ties,"set_sha256":panel["set_sha256"],
             "arithmetic_path_sha256":source["arithmetic_path_sha256"],"logits_sha256":sources.sha256(path),
             "source_pin_sha256":digest(source),"artifacts":contract.fit_artifacts(golden,fit_window),
             "completed_layers":40,"seconds":seconds,"seconds_per_input_token":seconds/length,
             "input_tokens_per_second":length/seconds,"resources":{**resources,"logits_bytes":path.stat().st_size}}
        contract.validate_fit(fit,panel,source,fit["logits_sha256"])
        write_json(fit_dir/"fit.json",fit)
        return fit
    def load(name):
        return json.loads(nm.checked_file(golden,name).read_bytes())
    if (golden/"meta.json").exists():
        raise ValueError("native full-panel destination is already complete")
    fit=load("native-fit/fit.json")
    if sources.sha256(golden/"native-fit/fit.json")!=args.native_fit_sha256:
        raise ValueError("reviewed fit receipt differs")
    prefix=nm.staged_agreement(golden/"evidence/native-archive")
    fit_entry=load(f"windows/{first}/meta.json")
    fit_sha=sources.sha256(nm.checked_file(golden,f"windows/{first}/logits.bin"))
    contract.validate_fit(fit,panel,source,fit_sha)
    if contract.fit_artifacts(golden, fit_window) != fit["artifacts"]:
        raise ValueError("retained fit artifact bytes differ")
    if fit_entry["path"]!=f"windows/{first}" or fit_entry["positions"]!=list(range(fit_window["score_from"],length)):
        raise ValueError("committed fit window extent differs")
    anchor={**panel["windows"][0],"id":"native_S512","tokens":panel["windows"][0]["tokens"][:512],
            "score_from":1,"roles":["ctx"]*512}
    if digest(anchor["tokens"])!=nm.SHORT_TOKENS:
        raise ValueError("production anchor token bytes differ from original")
    # A partial/failed canary is terminal. A completed one is verified on disk
    # before a separately approved full-panel resume can use it.
    canary_dir = golden / "native-canary"
    if canary_dir.exists():
        replay = contract.reopen_canary(golden,panel,source)
    else:
        canary_dir.mkdir()
        _,replay,_,_,_=batch(family,panel,[anchor],golden,source,"canary")
    entries,_,_,_,times=batch(family,panel,[w for w in panel["windows"] if w["id"]!=first],golden,source,"panel")
    keyed={e["id"]:e for e in [*entries,fit_entry]}
    ordered=[keyed[w["id"]] for w in panel["windows"]]
    windows={}
    for i,w in enumerate(panel["windows"]):
        wid=w["id"]
        windows[wid]=contract.window_proof(w,i,sources.sha256(golden/"windows"/wid/"logits.bin"))
    proof={"schema":nm.SCHEMA,"family":"qwen4_moe","checkpoint":sources.CHECKPOINT,"set_sha256":panel["set_sha256"],
           "snapshot_identity":IDENTITY,"arithmetic_path_sha256":source["arithmetic_path_sha256"],
           "cast_ledger_sha256":source["cast_ledger_sha256"],"completed_layers":40,"metric_spec":nm.METRIC,
           "limits":nm.LIMITS,"same_length_replay":replay,"cross_length_agreement":prefix,"windows":windows,
           "native_sparse_qsa":load("native-fit/sparse.json"),"cast_trace":load("native-fit/cast.json"),
           "longest_window_fit":fit,"passed":True}
    route={"geometry":nm.GEOMETRY,"native_f32_qualification":proof,"source_pin":source}
    contract.validate_proof(route,panel,IDENTITY)
    total=sum(e["scored_tokens"] for e in ordered)
    import tokenizers
    import transformers
    finish_golden(golden,panel,ordered,**route,snapshot_identity=IDENTITY,nll=sum(e["nll"]*e["scored_tokens"] for e in ordered)/total,
                  scored_tokens=total,seconds=time.monotonic()-started,seconds_per_layer=times,torch=str(torch.__version__),
                  transformers=transformers.__version__,tokenizers=tokenizers.__version__,attention="eager",mtp=False,
                  use_cache=False,arithmetic=family.configure(),root_arithmetic=contract.ROOT_ARITHMETIC,
                  reference="Qwen4 true-length vendor native F32",diagnostic_only=False,
                  source_identity_provider="families.qwen4_moe.qualification",gates=gates,
                  harness_commit=os.environ.get("CUTEAFD_REFERENCE_HARNESS_COMMIT",""),
                  platform={"capability":[12,1],"gpu":torch.cuda.get_device_name(),"cuda":torch.version.cuda})
    return proof
