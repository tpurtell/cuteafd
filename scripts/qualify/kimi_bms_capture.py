#!/usr/bin/env python3
"""CPU-only Kimi fresh MLA capture packet/fixture preflight. No tensor synthesis,
CUDA import or model load. Read actual checkpoint headers and sealed fidelity
window identities; never reinterpret a logit panel as a layer capture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[2]
LAYER = 3
STEM = f"language_model.model.layers.{LAYER}.self_attn."
BOUNDARIES = [1, 63, 64, 65, 128, 129, 4096]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_file(path):
    raw = path.read_bytes()
    return json.loads(raw), digest(raw)


def safe_header(path):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        need(0 < size <= 64*1024*1024 and size+8 <= path.stat().st_size,
             f"invalid safetensors header: {path}")
        raw = f.read(size)
    need(len(raw) == size, f"short header: {path}")
    return json.loads(raw), size+8, digest(raw)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_info(snapshot, view):
    # Mirrors CoreView::files for the supported stored views (no FP8 conversion).
    suffix = {"original": "", "k6-compact": ".k6"}[view]
    cfg_name = f"config{suffix}.json"
    index_name = f"model{suffix}.safetensors.index.json"
    cfg, cfg_hash = json_file(snapshot/cfg_name)
    text = cfg.get("text_config", cfg)
    for k, expected in {"hidden_size":7168,"num_attention_heads":96,"q_lora_rank":1536,
                        "kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,
                        "v_head_dim":128,"num_hidden_layers":93}.items():
        need(text.get(k)==expected, f"unexpected Kimi {k}")
    need(LAYER+1 in text["linear_attn_config"]["full_attn_layers"], "layer3 not MLA")
    index, index_hash = json_file(snapshot/index_name)
    weights=index["weight_map"]
    sparse = STEM+"indexer.wq_b.weight" in weights
    headers = {}
    entries = {}

    def operand(leaf, dtype, shape, payload=False):
        full = STEM+leaf
        shard = weights[full]
        need(Path(shard).name == shard, f"unexpected shard path {shard}")
        path = snapshot/shard
        if shard not in headers:
            headers[shard] = safe_header(path)
        hd, base, h = headers[shard]
        info=hd[full]
        start,end=info["data_offsets"]
        width={"BF16":2,"F16":2,"I16":2,"I32":4}[dtype]
        need(info["dtype"]==dtype and info["shape"]==shape
             and 0<=start<=end and end-start==math.prod(shape)*width
             and base+end<=path.stat().st_size, f"invalid tensor header: {full}")
        record={"tensor":full,"shard":shard,"header_sha256":h,"dtype":dtype,
                "shape":shape,"data_offsets":[start,end],"file_offset":base+start}
        if payload:
            with path.open("rb") as f:
                f.seek(base+start);raw=f.read(end-start)
            need(len(raw)==end-start, f"short norm tensor: {full}")
            record["sha256"]=digest(raw)
        entries[leaf]=record

    operand("q_a_layernorm.weight","BF16",[1536],True)
    operand("kv_a_layernorm.weight","BF16",[512],True)
    projections=(("q_a_proj",1536,7168),("kv_a_proj_with_mqa",576,7168),("q_b_proj",18432,1536))
    compact = STEM+"q_a_proj.trellis" in weights
    for name,out_dim,in_dim in projections:
        if compact:
            stored=640 if out_dim==576 else out_dim
            for leaf,dtype,shape in [("mcg","I32",[]),("suh","F16",[in_dim]),("svh","F16",[stored]),
                         ("trellis","I16",[in_dim//16,stored//16,96])]:
                operand(f"{name}.{leaf}",dtype,shape)
        else:
            operand(name+".weight","BF16",[out_dim,in_dim])
    operand("kv_b_proj.weight","BF16",[96*(128+128),512])
    if sparse:
        for name,shape in [("wq_b.weight",[4096,1536]),("wk.weight",[128,7168]),
                           ("k_norm.weight",[128]),("k_norm.bias",[128]),("weights_proj.weight",[32,7168])]:
            operand("indexer."+name,"BF16",shape)
    # Actual per-shard physical spans must not alias; no per-tensor copy
    # is authorized. The capture later reads runtime views, not raw kernels.
    for shard in headers:
        spans=sorted((e["data_offsets"][0],e["data_offsets"][1],name)
                     for name,e in entries.items() if e["shard"]==shard)
        need(all(a[1]<=b[0] for a,b in zip(spans,spans[1:])), "overlapping selected tensor records")
    return {"snapshot":str(snapshot),"checkpoint_revision":snapshot.name,
            "family":"kimik31" if sparse else "kimik3","layer":LAYER,"core_view":view,
            "config":cfg_name,"config_sha256":cfg_hash,"index":index_name,"index_sha256":index_hash,
            "projection":"split-k6" if compact else "stock-bf16","kv_stride":640 if compact else 576,
            "tensor_headers":entries,
            "norm_hashes":{"q_norm.bf16":entries["q_a_layernorm.weight"]["sha256"],
                           "kv_norm.bf16":entries["kv_a_layernorm.weight"]["sha256"]}}


def fidelity_info(path,family,window_id):
    constants=(ROOT/"rust/crates/cuteafd-bench/src/fidelity_dataset.rs").read_text()
    label="KIMI_K31" if family=="kimik31" else "KIMI_K3"
    sha=re.search(rf'pub const {label}_MANIFEST_SHA256: &str = "([a-f0-9]{{64}})";',constants).group(1)
    manifest,mhash=json_file(path/"manifest.json")
    need(mhash==sha and manifest["schema"]=="cuteafd.fidelity.dataset/1",
         "fidelity manifest does not match engine's immutable reference")
    windows,whash=json_file(path/"windows.json")
    need(whash==manifest["windows_sha256"] and windows["set_sha256"]==manifest["set_sha256"],
         "fidelity windows identity")
    need(window_id in windows["quick_windows"], "window is not in sealed quick set")
    w=next(w for w in windows["windows"] if w["id"]==window_id)
    tokens=w["tokens"][:max(BOUNDARIES)]
    need(len(tokens)==max(BOUNDARIES) and all(type(i) is int and 0<=i<manifest["vocab"] for i in tokens)
         and not w.get("media"), "window has no bounded real text prefix")
    census={}
    for f in sorted(path.glob("*.safetensors")):
        headers,_,_=safe_header(f)
        for name,h in headers.items():
            if name=="__metadata__":continue
            census.setdefault(name,set()).add((h["dtype"],tuple(h["shape"])))
    need(census, "local fidelity tensor headers absent")
    return {"path":str(path),"manifest_sha256":mhash,"windows_sha256":whash,
            "window":window_id,"window_tokens":len(w["tokens"]),"reference_checkpoint":manifest["root_checkpoint"],
            "tensor_header_census":{k:sorted(v) for k,v in census.items()},
            "safetensors_files":len(list(path.glob("*.safetensors"))),
            "layer_capture_present":False,
            "prefix_sha256_u32le":{str(n):digest(struct.pack(f"<{n}I",*tokens[:n])) for n in BOUNDARIES},
            "tokens":tokens}


def validate_capture(root):
    meta,_=json_file(root/"capture.json")
    n=meta["rows"];family=meta["family"]
    need(meta["schema"]==1 and family in ("kimik3","kimik31") and meta["start"]==0
         and n in BOUNDARIES, "capture identity/rows")
    sizes={"packed_qkv.bf16":n*2112*2,"q_norm.bf16":3072,"kv_norm.bf16":1024,
           "query.bf16":n*96*576*2,"q_resid.bf16":n*1536*2,"slots.i64le":n*8}
    if family=="kimik31":sizes.update({"indices.i32le":n*2048*4,"lengths.i32le":n*4})
    for f,size in sizes.items():
        need((root/f).stat().st_size==size and file_hash(root/f)==meta["sha256"][f],f"capture size/hash {f}")
        for rank in ("rank0","rank1"):
            need((root/rank/f).stat().st_size==size and file_hash(root/rank/f)==meta["sha256"][f],
                 f"capture rank agreement {rank}/{f}")
    need(struct.unpack(f"<{n}q",(root/"slots.i64le").read_bytes())==tuple(range(n)), "capture slots are not fresh logical positions")
    if family=="kimik31":
        lengths=struct.unpack(f"<{n}i",(root/"lengths.i32le").read_bytes())
        with (root/"indices.i32le").open("rb") as f:
            for row,length in enumerate(lengths):
                ids=struct.unpack("<2048i",f.read(2048*4))
                need(1<=length<=min(row+1,2048) and len(set(ids[:length]))==length
                     and all(0<=i<=row for i in ids[:length]) and all(i==-1 for i in ids[length:]),
                     f"capture index causality/padding row {row}")
    return {"capture":str(root),"rows":n,"family":family,"verified_bytes_per_rank":sum(sizes.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path)
    p.add_argument("--checkpoint")
    p.add_argument("--view",choices=("original","k6-compact"),default="original")
    p.add_argument("--fidelity-dir",type=Path)
    p.add_argument("--window",default="a08")
    p.add_argument("--output",type=Path)
    p.add_argument("--validate-capture",type=Path)
    a=p.parse_args()
    if a.validate_capture:
        print(json.dumps(validate_capture(a.validate_capture),indent=2));return
    need(a.snapshot and a.checkpoint and a.fidelity_dir and a.output,"provide snapshot, checkpoint, fidelity-dir, output")
    snapshot=a.snapshot.absolute()
    c=checkpoint_info(snapshot,a.view)
    f=fidelity_info(a.fidelity_dir.absolute(),c["family"],a.window)
    packet={"schema":"cuteafd.kimi.bms-capture-packet/1","checkpoint":a.checkpoint,**c,
            "fidelity":f,"boundaries":BOUNDARIES,"capture_only":True,"mla_kv_cache":"fp8"}
    with a.output.open("x") as o:json.dump(packet,o,indent=2);o.write("\n")
    print(f"{c['family']} {c['projection']} layer {LAYER}, {len(c['tensor_headers'])} actual tensors, "
          f"{f['safetensors_files']} fidelity shards (no layer tensors), window {a.window} length {f['window_tokens']}")


if __name__=="__main__":
    main()
