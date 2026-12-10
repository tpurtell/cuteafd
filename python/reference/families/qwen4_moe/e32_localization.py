"""Fixed E/e00 step-6 diagnosis; never a greedy pilot or reference receipt.

No invocation is authorized by this module. The separately reviewed offline
launcher must enforce the external resource/pressure/cleanup bounds.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from fidelity_windows import canonical
from . import sources, text, init_telemetry

FIXTURE_SHA = "f277fa3aed3fbef28a0aa626105f4c2854065428ea0a1ff1aa61002bb9fa05d5"
PROMPT_SHA = "154a5180860eaa54ebc3ac792a1e090ad6ea3fcb8e60a03b8669b92ea66f0bd7"
SCHEMA = "cuteafd.qwen559.fixed-prefix-localization-diagnostic/1"
RAW_CAP = 32 << 20
TOTAL_CAP = 64 << 20
CAPTURE_STEPS = (5, 6)
ARMS = ("cached", "replay")
SUFFIX = (760, 1156, 16561, 264, 4437, 3296)
SENTINEL_ID = 883
QSA_LAYERS = frozenset(range(3, 40, 4))


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def fixture():
    return sources.sealed_json(Path(__file__).with_name("e32-localization-fixture.json"), FIXTURE_SHA)


def prompt_case(path):
    doc = sources.sealed_json(path, PROMPT_SHA)
    if doc["schema"] != "cuteafd.qwen4_moe.pilot-prompts/1" or len(doc["cases"]) != 1:
        raise ValueError("expected sole pinned E case")
    case = doc["cases"][0]
    if (case["id"], case["block"], case["limit"], case["native_prompt_tokens"]) != ("e00", "E", 32, 789):
        raise ValueError("unexpected E extent")
    return case


def bind_prompt(prompt, plan):
    if type(prompt) is not list or len(prompt) != 789 or any(type(x) is not int or not 0 <= x < 248320 for x in prompt):
        raise ValueError("expected native E789 IDs")
    if (tuple(plan["fixed_supplied_suffix"]) != SUFFIX or plan["capture_steps"] != list(CAPTURE_STEPS)
            or plan["stop_after_step"] != 6 or plan["prior_qualification"] != "RED"
            or plan["rejected_candidate_not_input"] != SENTINEL_ID or len(plan["prior_observations"]) != 7
            or digest(prompt) != plan["prompt"]["native_prompt_sha256"]):
        raise ValueError("fixed-prefix plan differs")
    for i, row in enumerate(plan["prior_observations"]):
        expected = prompt + list(SUFFIX[:i])
        if (row["step"] != i or row["supplied_suffix"] != list(SUFFIX[:i])
                or row["prefix_tokens"] != len(expected) or row["expected_prefix_sha256"] != digest(expected)
                or row["prior_passed"] is not (i < 6)
                or row["prior_observed_equal_argmax"] != (SUFFIX[i] if i < 6 else SENTINEL_ID)):
            raise ValueError("sealed prefix/acceptance history differs")
    return prompt


@dataclass(frozen=True)
class Point:
    width: int
    layout: str = "sequence"
    dtype: str = "float32"

    @property
    def nbytes(self):
        return self.width * (8 if self.dtype in ("int64", "index") else 4)


def inventory(ngram_heads):
    """Exactly specified terminal-only shapes; no dynamic arbitrary fields."""
    if type(ngram_heads) is not int or not 0 < ngram_heads <= 64:
        raise ValueError("invalid PLE head extent")
    out = {"embedding": Point(2048), "mixer": Point(2048), "logits": Point(248320, "row"),
           "position": Point(3, "position", "int64")}
    for i in range(40):
        base = f"L{i:02d}."
        for name in ("input", "output"):
            out[base + name] = Point(8192)
        for name in ("attn_hc", "mlp_hc", "attention", "mlp"):
            out[base + name] = Point(2048)
        for name in ("experts", "shared_expert"):
            out[base + name] = Point(2048, "flat")
        out[base + "router_logits"] = Point(256, "flat")
        out[base + "router_scores"] = Point(8, "flat")
        out[base + "router_ids"] = Point(8, "flat", "int64")
        out[base + "shared_gate"] = Point(1, "flat")
        if i in QSA_LAYERS:
            # Vendor emits 2048 budget + 3 tail and -1 sentinel; pinned mask
            # may promote searchsorted int32 to int64 via addition.
            out[base + "qsa_ids"] = Point(2051, "sequence", "index")
    out["L01.ple"] = Point(8192)
    out["L01.ple_ids"] = Point(ngram_heads, "sequence", "int64")
    if sum(p.nbytes for p in out.values()) * 4 > RAW_CAP:
        raise ValueError("declared terminal inventory exceeds hard cap")
    return out


def terminal(value, point, seq):
    """Only a checked terminal slice is copied; no tensor aliases retained."""
    import torch
    if not isinstance(value, torch.Tensor):
        raise ValueError("missing tensor")
    shapes = {"sequence": (1, seq, point.width), "flat": (seq, point.width),
              "row": (point.width,), "position": (3, 1, seq)}
    if tuple(value.shape) != shapes[point.layout]:
        raise ValueError(f"unexpected {point.layout} tensor shape {tuple(value.shape)}")
    expected = (torch.int32, torch.int64) if point.dtype == "index" else (getattr(torch, point.dtype),)
    # QSA's physical indices may be int32 or int64 in the pinned vendor
    # searchsorted+mask expression. Preserve actual dtype, never cast in model.
    if value.dtype not in expected:
        raise ValueError(f"unexpected terminal dtype {value.dtype}")
    row = {"sequence": lambda: value[0, -1, :], "flat": lambda: value[-1, :],
           "row": lambda: value, "position": lambda: value[:, 0, -1]}[point.layout]()
    return row.detach().to(device="cpu", copy=True).contiguous()


class Artifact:
    """New directory only; individually durable bounded appends/files."""
    def __init__(self, directory):
        if sys.byteorder != "little":
            raise ValueError("raw capture requires little-endian host")
        self.directory = Path(directory)
        self.directory.mkdir()
        self.total = self.raw = 0
        self.next_id = 0
        self.rows = {}
        self.checkpoint = None

    def write(self, name, data, *, raw=False, append=False):
        if self.total + len(data) > TOTAL_CAP or (raw and self.raw + len(data) > RAW_CAP):
            raise ValueError("capture artifact hard byte cap exceeded")
        with (self.directory / name).open("ab" if append else "xb") as fp:
            fp.write(data)
            fp.flush()
            os.fsync(fp.fileno())
        self.total += len(data)
        if raw:
            self.raw += len(data)

    def emit(self, event, phase, span_id, **fields):
        # A bounded diagnostic trace implementing the existing trace interface;
        # external launcher retains the independently measured pressure log.
        if phase == "parity_step":
            # Original decision function reports hypothetical accepted IDs.
            # Here nothing is generated: preserve only actual supplied history.
            fields.pop("generated_ids")
            fields["supplied_suffix"] = list(SUFFIX[:fields["step"]])
        self.write("events.jsonl", canonical({"schema": SCHEMA, "event": event, "phase": phase,
                   "span_id": span_id, "monotonic_ns": time.monotonic_ns(), **fields}) + b"\n", append=True)

    @contextmanager
    def span(self, phase, **fields):
        sid, start = self.next_id, time.monotonic_ns()
        self.next_id += 1
        self.emit("begin", phase, sid, **fields)
        try:
            yield
        except BaseException as e:
            try:
                self.emit("error", phase, sid, error_type=type(e).__name__, elapsed_ns=time.monotonic_ns()-start, **fields)
            except BaseException:
                # Never replace the actual model/initialization failure with a
                # secondary diagnostic receipt error.
                pass
            raise
        else:
            self.emit("end", phase, sid, elapsed_ns=time.monotonic_ns()-start, **fields)

    def capture(self, step, arm, name, value, point, seq, prefix_hash):
        key = (step, arm, name)
        if key in self.rows or step not in CAPTURE_STEPS or arm not in ARMS:
            raise ValueError("duplicate or out-of-scope capture")
        row = terminal(value, point, seq)
        data = row.numpy().tobytes()
        if len(data) != row.numel()*row.element_size() or len(data) > point.nbytes:
            raise ValueError("terminal byte inventory differs")
        filename = f"s{step}-{arm}-{name}.bin"
        self.write(filename, data, raw=True)
        info = {"step": step, "arm": arm, "point": name, "prefix_sha256": prefix_hash,
                "logical_position": 788+step, "source_shape": list(value.shape),
                "dtype": str(row.dtype).removeprefix("torch."), "byte_order": "little", "width": point.width, "bytes": len(data),
                "path": filename, "sha256": hashlib.sha256(data).hexdigest()}
        self.rows[key] = info
        self.write("rows.jsonl", canonical(info)+b"\n", append=True)
        return row


def loaded_cuda():
    """Return only an already imported torch module's CUDA interface."""
    torch = sys.modules.get("torch")
    return getattr(torch, "cuda", None) if torch is not None else None


class InitObservation:
    """Passive, mandatory init telemetry for this diagnostic only.

    Use the reviewed init probe's state-gated getters, never its explicit
    context/rotary runner. All frames go through the existing artifact cap.
    """
    def __init__(self, artifact, *, host=init_telemetry.host_snapshot, cuda=loaded_cuda,
                 owner=None):
        self.artifact = artifact
        self.host, self.cuda, self.owner = host, cuda, owner
        self.last = None
        self.complete = False
        self.owner_attempted = False

    def emit(self, point, **fields):
        self.artifact.emit("record", "init_telemetry", self.artifact.next_id,
                           init_point=point, **fields)
        self.artifact.next_id += 1

    def __call__(self, point):
        # Read host and only an established-context CUDA snapshot. No import,
        # init, discovery getters before context, sync, or allocation here.
        h = self.host()
        c = init_telemetry.cuda_snapshot(self.cuda())
        self.emit(point, host=h, cuda=c, requested_device="cuda")
        self.last = point
        if point == "before_rotary" and self.owner is not None:
            if self.owner_attempted:
                raise ValueError("duplicate init owner observation")
            self.owner_attempted = True
            # The external query has its own possible driver side effects;
            # skip it if context is not already established. Never force init.
            if c["context_initialized"] is True:
                self.emit("external_compute_apps", observation=init_telemetry.observed(self.owner))
            else:
                self.emit("external_compute_apps", observation={"value":None,
                          "error":None,"reason":"context not established; skipped"})
        if point == "greedy_init_end":
            self.complete = True

    def failure(self, error):
        if self.complete:
            return  # This is init telemetry, not a new per-forward observer.
        # First record the actual failure before attempting optional getters.
        try:
            self.emit("init_error", after_point=self.last, error=init_telemetry.error_fields(error))
        except BaseException:
            pass
        try:
            self.emit("init_error_observation", host=self.host(),
                      cuda=init_telemetry.cuda_snapshot(self.cuda()))
        except BaseException:
            pass


@contextmanager
def observe(driver, artifact, spec, step, arm, prefix_hash):
    """Explicit nonmutating hooks at actual vendor component boundaries."""
    seq = 1 if arm == "cached" else 789+step
    seen = set()
    with ExitStack() as stack:
        def record(name, value):
            if name in seen:
                raise ValueError(f"duplicate invocation {name}")
            artifact.capture(step, arm, name, value, spec[name], seq, prefix_hash)
            seen.add(name)

        def out(module, name, index=None):
            def hook(_module, _args, value):
                if index is not None:
                    if not isinstance(value, tuple):
                        raise ValueError(f"unexpected tuple contract {name}")
                    value = value[index]
                record(name, value)
            h = module.register_forward_hook(hook)
            stack.callback(h.remove)

        def pre(module, name, index):
            def hook(_module, args):
                record(name, args[index])
            h = module.register_forward_pre_hook(hook)
            stack.callback(h.remove)

        net = driver.text
        if len(net.layers) != 40:
            raise ValueError("decoder count differs")
        out(net.embed_tokens, "embedding")
        pre(net.rotary_emb, "position", 1)
        out(net.hyper_connection_mixer, "mixer")
        for i, layer in enumerate(net.layers):
            base = f"L{i:02d}."
            pre(layer, base+"input", 0)
            out(layer, base+"output")
            out(layer.attn_hyper_connection, base+"attn_hc", 0)
            out(layer.mlp_hyper_connection, base+"mlp_hc", 0)
            if i in QSA_LAYERS:
                if layer.layer_type != "indexed_attention":
                    raise ValueError("indexed layer topology differs")
                out(layer.self_attn, base+"attention", 0)
                out(layer.self_attn.indexer, base+"qsa_ids")
            else:
                if layer.layer_type != "linear_attention":
                    raise ValueError("GDN layer topology differs")
                # Record the exact branch predicate from the vendor call's
                # incoming cache, not merely the arm's assumed route.
                def route(_m, args, kwargs, idx=i):
                    cache = kwargs.get("cache")
                    state = cache.get_recurrent_state(idx, state_idx=0) if cache is not None else None
                    artifact.emit("record", "gdn_route", artifact.next_id, step=step, arm=arm, layer=idx,
                                  recurrent_state_present=state is not None,
                                  recurrent_branch=state is not None and args[0].shape[1] == 1)
                    artifact.next_id += 1
                h = layer.linear_attn.register_forward_pre_hook(route, with_kwargs=True)
                stack.callback(h.remove)
                out(layer.linear_attn, base+"attention")
            out(layer.mlp, base+"mlp")
            out(layer.mlp.experts, base+"experts")
            out(layer.mlp.shared_expert, base+"shared_expert")
            out(layer.mlp.shared_expert_gate, base+"shared_gate")
            for j, name in enumerate(("router_logits", "router_scores", "router_ids")):
                out(layer.mlp.gate, base+name, j)
            if i == 1:
                out(layer.ple, base+"ple")
                pre(layer.ple.ple_embedding.ngram_embedding, base+"ple_ids", 0)
        yield record
        if seen != set(spec):
            raise ValueError(f"missing terminal observations: {sorted(set(spec)-seen)}")


def capture_row(driver, artifact, spec, step, arm, prefix, ids, cache):
    if step not in CAPTURE_STEPS:
        return driver.row(ids, cache=cache, cached=arm=="cached", require_finite=False)
    with observe(driver, artifact, spec, step, arm, digest(prefix)) as record:
        row, cache = driver.row(ids, cache=cache, cached=arm=="cached", require_finite=False)
        record("logits", row)
    return row, cache


def run_fixed(driver, prompt, artifact, spec, deadline):
    """Never append a model prediction to the input; original strict gates."""
    import torch
    cache = None
    for step in range(7):
        if time.monotonic() >= deadline:
            raise TimeoutError("fixed diagnostic deadline")
        supplied = list(SUFFIX[:step])
        prefix = prompt+supplied
        with artifact.span("cached_prefill" if not step else "cached_decode", step=step):
            row, cache = capture_row(driver, artifact, spec, step, "cached", prefix,
                                     prompt if not step else [SUFFIX[step-1]], cache)
            if not torch.isfinite(row).all():
                text.parity_step(artifact, prompt, supplied, row)
        with artifact.span("replay", step=step):
            replay, _ = capture_row(driver, artifact, spec, step, "replay", prefix, prefix, None)
            candidate, _, _ = text.parity_step(artifact, prompt, supplied, row, replay)
        if step < 6 and candidate != SUFFIX[step]:
            raise ValueError("earlier accepted-ID mismatch in fixed prefix")
    return "nonreproduction"  # Never an E32 pass.



def expected_shape(point, seq):
    return {"sequence": [1, seq, point.width], "flat": [seq, point.width],
            "row": [point.width], "position": [3, 1, seq]}[point.layout]


def read_rows(directory, spec, plan):
    """Validate independently from live hooks; incomplete pairs are explicit."""
    directory = Path(directory)
    import struct
    files = {p.name for p in directory.iterdir()}
    if any(p.is_symlink() or not p.is_file() for p in directory.iterdir()):
        raise ValueError("capture directory contains nonregular entries")
    if sum(p.stat().st_size for p in directory.iterdir()) > TOTAL_CAP:
        raise ValueError("capture artifact cap exceeded")
    rows = {}
    referenced = set()
    raw = 0
    if "rows.jsonl" not in files:
        if any(name.endswith(".bin") for name in files):
            raise ValueError("unmanifested raw capture")
        return rows
    for line in (directory/"rows.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        step, arm, name = row["step"], row["arm"], row["point"]
        if type(step) is not int or step not in CAPTURE_STEPS or arm not in ARMS or name not in spec:
            raise ValueError("unknown terminal capture identity")
        key = (step, arm, name)
        point = spec[name]
        seq = 1 if arm == "cached" else 789+step
        expected_name = f"s{step}-{arm}-{name}.bin"
        allowed = ("int32", "int64") if point.dtype == "index" else (point.dtype,)
        if (key in rows or row["path"] != expected_name or expected_name in referenced
                or row["prefix_sha256"] != plan["prior_observations"][step]["expected_prefix_sha256"]
                or row["logical_position"] != 788+step or row["source_shape"] != expected_shape(point, seq)
                or row["width"] != point.width or row["dtype"] not in allowed or row["byte_order"] != "little"):
            raise ValueError("duplicate, stale or malformed terminal capture")
        fmt = {"float32": "f", "int32": "i", "int64": "q"}[row["dtype"]]
        size = point.width*struct.calcsize("<"+fmt)
        # Check size before reading, and budget before accumulating.
        if (row["bytes"] != size or raw+size > RAW_CAP
                or (directory/expected_name).stat().st_size != size):
            raise ValueError("raw byte inventory mismatch")
        data = (directory/expected_name).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("raw digest mismatch")
        values = struct.unpack("<"+str(point.width)+fmt, data)
        if name == "position" and values != (788+step,)*3:
            raise ValueError("actual rotary terminal position differs")
        rows[key] = (row, data)
        referenced.add(expected_name)
        raw += size
    if {name for name in files if name.endswith(".bin")} != referenced:
        raise ValueError("unmanifested or stale raw files")
    return rows


def paired_metrics(directory, spec, plan):
    """CPU-only recomputation from genuine saved rows; no model invocation."""
    import struct
    rows = read_rows(directory, spec, plan)
    metrics, missing = [], []

    def unpack(item):
        meta, data = item
        fmt = {"float32": "f", "int32": "i", "int64": "q"}[meta["dtype"]]
        return struct.unpack("<"+str(meta["width"])+fmt, data)

    for step in CAPTURE_STEPS:
        for name, point in spec.items():
            keys = [(step, arm, name) for arm in ARMS]
            absent = [k[1] for k in keys if k not in rows]
            if absent:
                missing.append({"step": step, "point": name, "missing_arms": absent})
                continue
            c, r = [rows[k] for k in keys]
            a, b = unpack(c), unpack(r)
            item = {"step": step, "point": name, "bitwise_equal": c[0]["dtype"] == r[0]["dtype"] and c[1] == r[1]}
            if point.dtype == "float32":
                af, bf = all(map(math.isfinite, a)), all(map(math.isfinite, b))
                item.update(cached_finite=af, replay_finite=bf)
                if af and bf:
                    an, bn = math.hypot(*a), math.hypot(*b)
                    delta = tuple(x-y for x,y in zip(a,b,strict=True))
                    dn = math.hypot(*delta)
                    item.update(cached_norm=an, replay_norm=bn, delta_norm=dn,
                                max_abs=max(map(abs,delta)), relative_l2=dn/max(bn,1e-30))
                    if name == "logits":
                        # Stable float64 logsumexp, KL(replay||cached).
                        ca, rb = max(a), max(b)
                        logca = ca + math.log(math.fsum(math.exp(v-ca) for v in a))
                        logrb = rb + math.log(math.fsum(math.exp(v-rb) for v in b))
                        kl = math.fsum(math.exp(y-logrb)*((y-logrb)-(x-logca)) for x,y in zip(a,b,strict=True))
                        cid, rid = a.index(ca), b.index(rb)
                        l2 = item["relative_l2"]
                        item.update(cached_argmax=cid, replay_argmax=rid, kl=kl,
                                    l2_finite=math.isfinite(l2), kl_finite=math.isfinite(kl),
                                    sum_finite=math.isfinite(l2+kl),
                                    strict_pass=math.isfinite(l2+kl) and cid==rid and l2<=1e-4 and kl<=1e-6)
                elif name == "logits":
                    item["strict_pass"] = False
            else:
                item.update(order_equal=a==b, set_equal=set(a)==set(b))
                if name.endswith("qsa_ids"):
                    for label, values in zip(ARMS,(a,b),strict=True):
                        valid = [v for v in values if 0 <= v < 789+step]
                        item[label+"_indices"] = {
                            "valid_count":len(valid), "unique_valid_count":len(set(valid)),
                            "min":min(valid, default=None), "max":max(valid, default=None),
                            "sentinel_count":values.count(-1),
                            "out_of_range_count":sum(v < -1 or v >= 789+step for v in values)}
                if name.endswith("router_ids"):
                    for label, values in zip(ARMS,(a,b),strict=True):
                        if len(set(values)) != 8 or any(v < 0 or v >= 256 for v in values):
                            raise ValueError("router ID extent differs")
                        logits_key = (step,label,name.removesuffix("ids")+"logits")
                        if logits_key not in rows:
                            continue
                        _, raw = rows[logits_key]
                        logits = struct.unpack("<256f",raw)
                        if all(map(math.isfinite,logits)):
                            item[label+"_selected_excluded_margin"] = min(logits[v] for v in values)-max(
                                logits[v] for v in range(256) if v not in values)
            metrics.append(item)
    return metrics, missing


def main(argv=None):
    from checkpoint_tokenizer import load_tokenizer
    from fidelity_generation import ChatRenderer
    from .f32_golden import Family
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "lfs-lock", "runtime-lock", "prompts", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--wall-seconds", type=int, required=True)
    p.add_argument("--compute-apps",action="store_true",
                   help="explicit opt-in one external owner snapshot after existing context establishment")
    a = p.parse_args(argv)
    if not 0 < a.wall_seconds <= 1740 or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        p.error("requires reviewed offline bounded diagnostic")
    deadline = time.monotonic()+a.wall_seconds
    plan = fixture()
    hashes = plan["sealed_inputs"]
    case = prompt_case(a.prompts)
    # Verify exact lock bytes before tokenizer/model execution.
    for file,key in ((a.runtime_lock,"runtime-lock.json"),(a.lfs_lock,"lfs-lock.json")):
        if sources.sha256(file) != hashes[key]:
            raise ValueError("prior exact lock differs")
    if os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256") != plan["image_sha256"]:
        raise ValueError("prior image binding differs")
    artifact = Artifact(a.out)
    telemetry = InitObservation(artifact, owner=init_telemetry.compute_apps if a.compute_apps else None)
    status = "incomplete"
    spec = inventory(16)
    try:
        telemetry("native_tokenizer_begin")
        with artifact.span("native_tokenizer"):
            sources.verify_metadata(a.snapshot)
            render = ChatRenderer(load_tokenizer(a.snapshot, chat=True))
            prompt = bind_prompt(render.prompt(case["body"]), plan)
        telemetry("native_tokenizer_end")
        telemetry("family_init_begin")
        with artifact.span("family_init"):
            family = Family(a.snapshot, device="cuda", lfs_lock=a.lfs_lock, lfs_sha=hashes["lfs-lock.json"],
                            runtime_lock=a.runtime_lock, runtime_sha=hashes["runtime-lock.json"], trace=artifact,
                            init_observer=telemetry)
            if (family.config.ngram_size-1)*family.config.heads_per_ngram != 16:
                raise ValueError("pinned PLE head inventory differs")
        telemetry("family_init_end")
        telemetry("greedy_init_begin")
        with artifact.span("greedy_init"):
            driver = text.CachedGreedy(family)
        telemetry("greedy_init_end")
        artifact.write("binding.json", canonical({"schema":SCHEMA, "diagnostic_only":True, "fixture_sha256":FIXTURE_SHA,
                       "localization_source_sha256":sources.sha256(__file__),
                       "init_telemetry_sha256":sources.sha256(init_telemetry.__file__),
                       "init_telemetry_required":True,
                       "runtime":text.runtime_binding(family,"cuda"), "prefix_sha256":digest(prompt),
                       "point_inventory":{k:vars(v) for k,v in spec.items()}})+b"\n")
        status = run_fixed(driver,prompt,artifact,spec,deadline)
    except BaseException as error:
        status = "strict_parity_failure" if str(error) == "cached/replay F32 generated-token parity failed" else "incomplete"
        telemetry.failure(error)
        try:
            artifact.emit("error","terminal",artifact.next_id,error_type=type(error).__name__)
        except BaseException:
            pass
        raise
    finally:
        # Missing observations are explicit and can never qualify the pilot;
        # don't mask a model exception with a second metric/parser exception.
        active_error = sys.exc_info()[0] is not None
        try:
            metrics,missing=paired_metrics(a.out,spec,plan)
            artifact.write("diagnostic.json",canonical({"schema":SCHEMA,"diagnostic_only":True,"passed":False,
                           "prior_qualification":"RED","status":status,"metrics":metrics,"missing":missing})+b"\n")
        except BaseException:
            if not active_error:
                raise
            # Raw rows and event records are durable; no successful receipt
            # when independent parser cannot complete.
    print("Fixed-prefix diagnostic nonreproduction; prior RED unchanged")


if __name__ == "__main__":
    main()
