"""Writes programs.json: GLM Flash's programs that read or write MLA records, for FP8, BF16, i8 and i4.

They are CONSTRUCTED, not published. The exporter's own work list, options and constructors describe every program, and only
the compile is replaced: `compile_program` records what it was given and compiles nothing. `entry` and `object_sha256` need
a real build, so they are left out. A test checks that the FP8 programs equal the published ones in every other field. It
can't tell when only another record's rules change: for that, run this again and compare. Review every change to programs.json.

Run it from the checkout's real path, after a SparkInfer pin or exporter change that the test reports:
  checkout="$(pwd -P)"; fixture=rust/crates/cuteafd-loader/tests/fixtures/glmf_record_programs
  scripts/build/cuteafd-dev.sh cpu -- python3 -B "$checkout/$fixture/generate.py" "$checkout" | sed -n '/^{/,$p' > "$fixture/programs.json"
"""
import json, os, re, sys
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
root = sys.argv[1]
sys.path[:0] = [root + "/python/tools/aot", root + "/python/tools/lib"]
import export_b12x_dsv4_aot as exporter  # first: its check verifies the pinned tree and selects the b12x to import
import _pinned_sparkinfer
from b12x._lib.aot_target import describe_target
describe_target(120)
import torch
from b12x.integration.cuteafd import _common

def record(launch, *, name, operands, scalars, key, geometry=None, scratch=None, doc="", version=1, validate_scalars=None):
    return _common.AotProgram(name=name, compiled=None, operands=tuple(operands), scalars=tuple(scalars),
                              geometry=dict(geometry or {}), scratch=dict(scratch or {}), doc=doc,
                              validate_scalars=validate_scalars)

import b12x.integration.cuteafd.glm_sparse_mla, b12x.integration.cuteafd.glmf, b12x.integration.cuteafd.glmf_split, b12x.integration.cuteafd.context_split
real = _common.compile_program
for name, module in list(sys.modules.items()):
    if name.startswith("b12x.integration.cuteafd") and getattr(module, "compile_program", None) is real:
        module.compile_program = record

args = exporter.parse_args(["--geometry", "glmf,glmf2,glmf_stage,glmf2_stage", "--max-context", "1048576", "--decode-rows", "64",
    "--prefill-rows", "4096", "--context-split", "on", "--mla-kv-caches", "fp8,bf16,i8,i4", "--output-dir", "/nonexistent"])
props = torch.cuda.get_device_properties(0)
manifest, work = exporter.build_worklist(args, props)
out = []
for family, suffix, op, params, thunk in work:
    stem = exporter.program_stem(family, suffix, op)
    if op not in ("mla_producer", "sparse_mla", "sparse_mla_partial", "paged_staging_gather") and params.get("stage") != "rank_norm": continue
    # From here as main() does (export_b12x_dsv4_aot.py:3318-3449), without the objects.
    plan_sms = (170, 188) if props.minor == 0 and op == "sparse_mla" and params.get("route") == "decode" else (None,)
    capacity = int(params.get("max_rows", args.prefill_rows))
    plans, scratch, abi, public = [], {}, None, None
    for sms in plan_sms:
        program = thunk() if sms is None else thunk(sm_count=sms)
        assert program.compiled is None, f"{stem} was compiled"
        geometry = json.loads(json.dumps(dict(program.geometry)))
        plan_scratch = program.scratch_bytes(capacity)
        program_abi = json.loads(json.dumps(program.abi))
        program_abi = {**program_abi, "scalars": [tuple(item) for item in program_abi["scalars"]]}
        assert abi is None or program_abi == abi, stem
        abi = program_abi
        _, public = exporter.native_scalar_abi(stem, geometry, abi["scalars"])
        for key, size in plan_scratch.items(): scratch[key] = max(scratch.get(key, 0), size)
        plans.append({"sm_count": sms, "label": stem if sms is None else f"{stem}_sm{sms}", "geometry": geometry,
                      "scratch_bytes_at_capacity": plan_scratch})
    out.append({"name": stem, "family": family, "op": op, "params": json.loads(json.dumps(params)), "geometry": plans[-1]["geometry"],
        "pointers": [dict(zip(("name", "dtype", "shape", "role"), p)) for p in abi["pointers"]],
        "scalars": [dict(zip(("name", "type"), s)) for s in public],
        "scratch_bytes_at_capacity": scratch, "capacity_rows": capacity, **({"card_plans": plans} if len(plans) > 1 else {})})
# Each record program, after the FP8 program it is a version of.
record_name = re.compile(r"_kv(?:bf16|i8|i4)(?=_m\d+$|$)")
bases = {record_name.sub("", program["name"]) for program in out if record_name.search(program["name"])}
out = [program for program in out if program["name"] in bases or record_name.search(program["name"])]
print('{"sparkinfer_revision": ' + json.dumps(_pinned_sparkinfer.REVISION) + ', "programs": [')
print(",\n".join(json.dumps(program) for program in out))
print("]}")
