"""Actual checkpoint sparse-QSA and F32 trace producer (future GPU grant).

No model execution on import. A run needs genuine immutable panel tokens,
reviewed LFS/runtime locks, approved compute venue, and durable resource grant.
Raw files are actual intercepted vendor operations, never generated references.
A diagnostic pilot set's evidence binds that set only; final panel must re-run
on its own sealed actual token prefixes.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path

from fidelity_windows import canonical, load_set
from . import sources, qualification

ACTIVE_START = 2051
QSA_LAYERS = tuple(range(3,40,4))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(canonical(value)+b"\n")
        f.flush()
        os.fsync(f.fileno())


class SparseCapture:
    """Intercept actual QSA score/indices and eager output on one live layer.

    Adapted score callbacks arrive in fixed M128 tiles. Noncausal columns
    absent from the native call use NaN sentinels (not model scores);
    validator selects only row's complete legal groups, never sentinels.
    """
    def __init__(self, directory, *, tokens, layer, arm):
        import numpy as np
        if tokens not in (2560,4096) or layer not in QSA_LAYERS or arm not in ("official","adapted"):
            raise ValueError("unsupported sparse probe geometry")
        self.directory, self.tokens, self.layer, self.arm = Path(directory),tokens,layer,arm
        self.extent = tokens - ACTIVE_START
        self.offset, self.attention_calls = 0,0
        self.files, self.arrays = {},{}
        folder = self.directory/"sparse"/f"T{tokens}"/f"layer{layer:02d}"
        folder.mkdir(parents=True,exist_ok=True)
        for name,dtype,shape in (("indices","<i4",(self.extent,2051)),
                ("scores","<f4",(self.extent,tokens//4)),
                ("attention","<f4",(self.extent,16,256))):
            path=folder/f"{arm}-{name}.bin"
            with path.open("xb") as f:
                f.truncate(math.prod(shape)*4)
            arr=np.memmap(path,dtype=dtype,mode="r+",shape=shape)
            if name=="scores":
                arr[:]=np.nan  # explicit unavailable-column sentinel only
            self.arrays[name]=arr
            self.files[name]=(path,shape)

    def scores(self, values, indices):
        import torch
        if (values.dtype != torch.float32 or values.ndim != 3 or values.shape[0] != 1
                or indices.ndim != 3 or indices.shape[:2] != values.shape[:2]
                or indices.shape[-1] != 2051 or indices.dtype not in (torch.int32,torch.int64)):
            raise ValueError("unexpected actual QSA score/physical index extent")
        rows, cols = values.shape[-2:]
        start, end = self.offset,self.offset+rows
        if end > self.tokens or cols > self.tokens//4 or rows <= 0:
            raise ValueError("QSA score tiles overrun real window")
        if self.arm=="official" and (start != 0 or rows != self.tokens or cols != self.tokens//4):
            raise ValueError("untiled official QSA expected one full score call")
        if self.arm=="adapted" and (rows != 128 or cols != end//4):
            raise ValueError("adapted QSA expected fixed M128, causal group extent")
        first=max(start,ACTIVE_START)
        if first < end:
            actual=values[0,first-start:end-start].detach().cpu().contiguous().numpy()
            selected=indices[0,first-start:end-start]
            if (selected.min().item() < -1 or selected.max().item() >= self.tokens):
                raise ValueError("invalid actual sparse indices")
            self.arrays["scores"][first-ACTIVE_START:end-ACTIVE_START,:cols]=actual
            self.arrays["indices"][first-ACTIVE_START:end-ACTIVE_START]=selected.to(torch.int32).detach().cpu().contiguous().numpy()
        self.offset=end

    def attention(self, output):
        import torch
        if (self.attention_calls or output.dtype != torch.float32
                or tuple(output.shape)!=(1,self.tokens,16,256)):
            raise ValueError("actual eager attention output extent/dtype differs")
        self.arrays["attention"][:]=output[0,ACTIVE_START:].detach().cpu().contiguous().numpy()
        self.attention_calls+=1

    @contextmanager
    def installed(self, reference):
        """Wrap the active geometry's functions; outer geometry restores native."""
        select = reference.select_compression_indices
        attend = reference.eager_attention_forward
        def select_call(scores,*args,**kwargs):
            result=select(scores,*args,**kwargs)
            self.scores(scores,result)
            return result
        def attention_call(*args,**kwargs):
            result=attend(*args,**kwargs)
            self.attention(result[0])
            return result
        reference.select_compression_indices=select_call
        reference.eager_attention_forward=attention_call
        try:
            yield
        finally:
            reference.select_compression_indices=select
            reference.eager_attention_forward=attend

    def finalize(self):
        if self.offset != self.tokens or self.attention_calls != 1:
            raise ValueError("missing complete live QSA/attention observations")
        entries={}
        for name,arr in self.arrays.items():
            arr.flush()
            path,shape=self.files[name]
            with path.open("rb") as f:
                os.fsync(f.fileno())
            entries[f"{self.arm}_{name}"]={"path":str(path.relative_to(self.directory)),
                               "shape":list(shape),"sha256":sources.sha256(path)}
        self.arrays.clear()
        return entries


class CastTrace:
    """Record every actual floating module output; fail on non-F32."""
    def __init__(self):
        self.layers=defaultdict(Counter)

    @contextmanager
    def observe(self,module,index):
        import torch
        def visit(name,value):
            if isinstance(value,torch.Tensor) and value.is_floating_point():
                if value.dtype!=torch.float32:
                    raise ValueError(f"non-F32 module output layer{index}/{name}")
                self.layers[index][name]+=1
            elif isinstance(value,(tuple,list)):
                for child in value:
                    visit(name,child)
            elif isinstance(value,dict):
                for child in value.values():
                    visit(name,child)
        handles=[]
        try:
            for name,target in module.named_modules():
                logical=name or "decoder"
                handles.append(target.register_forward_hook(
                    lambda _m,_a,out,name=logical:visit(name,out)))
            yield
        finally:
            for h in handles:
                h.remove()

    def receipt_layers(self):
        return [{"layer":i,"observations":[{"name":name,"dtype":"float32","count":count}
                for name,count in sorted(self.layers[i].items())]}
                for i in sorted(self.layers)]


def probe_cases(family, panel, directory, *, windows):
    """Two real token prefixes; both attention geometries see identical inputs.

    Advance the adapted actual stream layer by layer. At QSA layers, evaluate
    independent untiled official geometry on an identical cloned input and
    capture both real operations. Neither raw arm is synthesized from the other.
    """
    import torch
    if family.device!="cuda":
        raise ValueError("real Stage2 probes need separately approved GPU venue")
    base=family.provenance()
    vendor_select=family.reference.select_topk_indices
    by_id={w["id"]:w for w in panel["windows"]}
    cases=[]
    trace=CastTrace()
    with torch.inference_mode():
        for length,wid in zip((2560,4096),windows):
            source=by_id[wid]
            tokens=source["tokens"][:length]
            if len(tokens)!=length:
                raise ValueError("actual panel window is shorter than sparse probe")
            cases.append({"tokens":length,"window":wid,"tokens_sha256":qualification.digest(tokens),
                           "layers":[],"hidden":family.embed(tokens),
                           "carry":family.initial_carry({"tokens":tokens})})
        family.release_outer()
        for index in range(family.layers):
            layer=family.load_layer(index)
            try:
                for case in cases:
                    h,carry=case["hidden"],case["carry"]
                    if index in QSA_LAYERS:
                        captured={"layer":index}
                        untiled=SparseCapture(directory,tokens=case["tokens"],layer=index,arm="official")
                        with family.official_geometry():
                            # Use the actual pinned vendor stable selector in
                            # independent untiled arm; adapted fixed-index
                            # selector is not the source of official IDs.
                            prior=family.reference.select_topk_indices
                            family.reference.select_topk_indices=lambda scores,budget,**kw: vendor_select(scores,budget,deterministic=True)
                            try:
                                with untiled.installed(family.reference),trace.observe(layer,index):
                                    official,_,_=family.forward(layer,index,h.clone(),carry)
                            finally:
                                family.reference.select_topk_indices=prior
                        del official
                        captured.update(untiled.finalize())
                        tiled=SparseCapture(directory,tokens=case["tokens"],layer=index,arm="adapted")
                        with family.geometry(),tiled.installed(family.reference),trace.observe(layer,index):
                            h,carry,_=family.forward(layer,index,h,carry)
                        captured.update(tiled.finalize())
                        case["layers"].append(captured)
                    else:
                        with family.geometry(),trace.observe(layer,index):
                            h,carry,_=family.forward(layer,index,h,carry)
                    if h.dtype!=torch.float32 or not torch.isfinite(h).all():
                        raise ValueError("actual model state nonfinite or non-F32")
                    case["hidden"],case["carry"]=h,carry
            finally:
                family.release_layer(layer)
                del layer
                torch.cuda.empty_cache()
        for case in cases:
            del case["hidden"],case["carry"]
    common={"binding":base,"set_sha256":panel["set_sha256"],"device":"cuda",
            "compute_capability":list(torch.cuda.get_device_capability()),
            "probe_source_sha256":sources.sha256(__file__)}
    sparse={"schema":"cuteafd.qwen4_moe.sparse-qsa/1",**common,"cases":cases}
    cast={"schema":"cuteafd.qwen4_moe.cast-trace/1",**common,"layers":trace.receipt_layers(),
          "cast_ledger_sha256":base["cast_ledger_sha256"],
          "helper_source_sha256":base["masking_utils_sha256"]}
    # Validate exact actual raw evidence before completing any receipt.
    qualification.validate_sparse(sparse,panel,base,directory=Path(directory))
    qualification.validate_cast(cast,base,panel)
    write_json(Path(directory)/"sparse-qsa.json",sparse)
    write_json(Path(directory)/"cast-trace.json",cast)


def seal_bundle(root,panel):
    """Seal actual evidence inventory; no approval or passing result invented."""
    directory=root/"golden/evidence"
    path=directory/"evidence-manifest.json"
    missing=[name for name in qualification.stage2_files(panel).values() if not (directory/name).is_file()]
    if missing:
        raise ValueError(f"actual Stage2 evidence files missing: {missing}")
    files=[]
    for item in sorted(directory.rglob("*")):
        if item.is_file() and item!=path:
            if item.is_symlink() or not item.resolve().is_relative_to(directory.resolve()):
                raise ValueError("unsafe evidence path")
            files.append({"path":str(item.relative_to(directory)),"bytes":item.stat().st_size,"sha256":sources.sha256(item)})
    write_json(path,{"schema":qualification.stage2_schema(panel),"set_sha256":panel["set_sha256"],"files":files})
    qualification.stage2_evidence(root,panel)
    print("Locally validated evidence manifest; independently review before full scorer:",sources.sha256(path))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    probe=sub.add_parser("probe",help="real GPU probes; separate master grant required")
    for name in ("snapshot","windows","evidence","lfs-lock","runtime-lock"):
        probe.add_argument("--"+name,type=Path,required=True)
    for name in ("lfs-sha","runtime-sha","window-2560","window-4096"):
        probe.add_argument("--"+name,required=True)
    seal=sub.add_parser("seal",help="CPU seal actual complete evidence only")
    seal.add_argument("--root",type=Path,required=True)
    seal.add_argument("--windows",type=Path,required=True)
    args=p.parse_args(argv)
    panel=load_set(args.windows,"qwen4_moe")
    if panel["checkpoint"]!=sources.CHECKPOINT or panel.get("reference_snapshot")!=qualification.IDENTITY:
        raise ValueError("requires original root actual input IDs")
    if args.mode=="seal":
        seal_bundle(args.root,panel)
        return
    from .f32_golden import Family
    # Validate actual source and full payload before any live model compute.
    family=Family(args.snapshot,device="cuda",lfs_lock=args.lfs_lock,lfs_sha=args.lfs_sha,
                  runtime_lock=args.runtime_lock,runtime_sha=args.runtime_sha)
    args.evidence.mkdir(parents=True,exist_ok=True)
    # Copy only small already-reviewed metadata lock files, never checkpoint.
    for path,name,expected in ((args.lfs_lock,"lfs-lock.json",args.lfs_sha),
                               (args.runtime_lock,"runtime-lock.json",args.runtime_sha)):
        raw=path.read_bytes()
        if sources.sha256(path)!=expected or hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError("reviewed lock changed before evidence copy")
        with (args.evidence/name).open("xb") as f:
            f.write(raw)
    write_json(args.evidence/"payload-verification.json",family.payload_verification_receipt())
    probe_cases(family,panel,args.evidence,windows=(args.window_2560,args.window_4096))
    print("Real raw sparse/cast probes complete; not a full-panel or publication proof")


if __name__=="__main__":
    main()
