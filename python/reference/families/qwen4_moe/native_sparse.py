"""Observe genuine vendor QSA and independently check selection at active sparse rows."""
from contextlib import contextmanager
import math
import os
from pathlib import Path

import numpy as np

from . import sources
from .native_metrics import checked_file

FIRST = 2051
LAYERS = tuple(range(3, 40, 4))
SCHEMA = "cuteafd.qwen4_moe.native-sparse-qsa/1"


def layouts(length):
    rows = length - FIRST
    if rows <= 0:
        raise ValueError("fit lacks real sparse queries")
    return {"scores": ("<f4", (rows, (length+3)//4)), "indices": ("<i4", (rows, 2051)),
            "attention": ("<f4", (rows, 16, 256)), "cutoffs": ("<f8", (rows, 3))}


def cutoff(scores, indices, position):
    complete, tail = divmod(position + 1, 4)
    legal = scores[:complete]
    if complete <= 512 or len(legal) != complete or not np.isfinite(legal).all() or indices.shape != (2051,):
        raise ValueError("invalid sparse row or nonfinite legal score")
    offsets = indices[:2048].reshape(512, 4)
    starts = offsets[:, 0]
    groups = starts // 4
    if (np.any(starts < 0) or np.any(starts % 4) or np.any(groups >= complete) or len(np.unique(groups)) != 512
            or not np.array_equal(offsets, starts[:, None] + np.arange(4))
            or not np.array_equal(indices[2048:2048+tail], np.arange(complete*4,complete*4+tail))
            or np.any(indices[2048+tail:] != -1)):
        raise ValueError("native QSA selected illegal, duplicate or noncausal groups/tail")
    kth = np.partition(legal, complete-512)[complete-512]
    selected = legal[groups]
    if np.any(selected < kth) or (selected > kth).sum() != (legal > kth).sum():
        raise ValueError("native QSA group selection is not score-optimal")
    return float(kth), int((legal == kth).sum()), int((selected == kth).sum())


def layer_files(root, index, length):
    if index not in LAYERS:
        raise ValueError("unexpected QSA layer")
    return {key: (Path(root)/f"native-fit/sparse/layer{index:02d}/{key}.bin", dtype, shape)
            for key,(dtype,shape) in layouts(length).items()}


def validate_layer(root, index, length, *, record=False):
    arrays, files = {}, {}
    for key,(path,dtype,shape) in layer_files(root,index,length).items():
        name = str(path.relative_to(root))
        if record and key == "cutoffs":
            with path.open("xb") as stream:
                stream.truncate(math.prod(shape)*8)
        checked_file(root,name)
        if path.stat().st_size != math.prod(shape)*np.dtype(dtype).itemsize:
            raise ValueError("native sparse artifact size differs")
        arrays[key] = np.memmap(path,dtype=dtype,mode="r+" if record and key=="cutoffs" else "r",shape=shape)
        files[key] = {"path":name,"dtype":dtype,"shape":list(shape),"bytes":path.stat().st_size}
    ties = 0
    for i in range(length - FIRST):
        if not np.isfinite(arrays["attention"][i]).all():
            raise ValueError("nonfinite native attention output")
        try:
            measured = cutoff(arrays["scores"][i], arrays["indices"][i], FIRST+i)
        except ValueError as exc:
            raise ValueError(f"native sparse layer {index}, position {FIRST+i}: {exc}") from exc
        if record:
            arrays["cutoffs"][i] = measured
        elif not np.array_equal(arrays["cutoffs"][i], measured):
            raise ValueError("recorded sparse cutoff differs")
        ties += int(measured[1] > measured[2])
    if record:
        arrays["cutoffs"].flush()
    for d in files.values():
        d["sha256"] = sources.sha256(Path(root)/d["path"])
    return {"layer":index,"first_position":FIRST,"active_rows":length-FIRST,"boundary_tie_rows":ties,
            "optimal":True,"causal":True,"finite":True,"files":files}


@contextmanager
def observe(reference, root, index, length):
    import torch
    if not torch.are_deterministic_algorithms_enabled():
        raise ValueError("native QSA requires deterministic algorithms")
    paths = layer_files(root,index,length)
    folder = paths["scores"][0].parent
    folder.mkdir(parents=True, exist_ok=False)
    seen = set()
    def write(key, tensor):
        path,dtype,shape=paths[key]
        if key in seen or tuple(tensor.shape) != shape:
            raise ValueError(f"native QSA observation {key} has incorrect extent or multiplicity")
        seen.add(key)
        with path.open("xb") as stream:
            for block in tensor.detach().split(32):
                arr=block.cpu().contiguous().numpy()
                if arr.dtype != np.dtype(dtype):
                    raise ValueError("native QSA captured dtype differs")
                arr.tofile(stream)
            stream.flush()
            os.fsync(stream.fileno())
    select = reference.select_compression_indices
    eager = reference.eager_attention_forward
    def capture_select(scores, attention_mask, budget, group_size, **kwargs):
        ids = select(scores, attention_mask, budget, group_size, **kwargs)
        if (budget != 2048 or group_size != 4 or scores.shape != (1,length,(length+3)//4)
                or not torch.equal(attention_mask.reshape(-1),torch.arange(length+1,device=scores.device))):
            raise ValueError("unexpected native QSA selection geometry")
        write("scores",scores[0,FIRST:])
        write("indices",ids[0,FIRST:])
        return ids
    def capture_eager(*args,**kwargs):
        result = eager(*args,**kwargs)
        for block in result[0][0].split(32):
            if not torch.isfinite(block).all():
                raise ValueError("nonfinite native attention output")
        write("attention",result[0][0,FIRST:])
        return result
    reference.select_compression_indices = capture_select
    reference.eager_attention_forward = capture_eager
    try:
        yield
        if seen != {"indices","scores","attention"}:
            raise ValueError("incomplete native sparse observation")
    finally:
        reference.select_compression_indices = select
        reference.eager_attention_forward = eager
