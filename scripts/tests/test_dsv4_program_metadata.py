"""CPU-only union gate. Set V10_PROGRAMS_JSON to the shipped coordinator manifest."""
import contextlib
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace as NS

import pytest

from test_glmf_wide_decode_export import EXPORTER, exporter  # noqa: F401


def test_metadata_options(exporter):  # noqa: F811
    args = ["--output-dir", "."]
    assert not exporter.parse_args(args).metadata_only
    compile_one = ["--compile-dense-program", "metadata.json", "name"]
    for incompatible in (["--metadata-only"], ["--only", "suffix"], ["--ergo-bms-only"]):
        with pytest.raises(SystemExit):
            exporter.parse_args([*args, *compile_one, *incompatible])
    with pytest.raises(SystemExit):
        exporter.parse_args([*args, "--compare-programs", "PROGRAMS.json"])
    with pytest.raises(SystemExit):
        exporter.parse_args([*args, "--metadata-only", "--ergo-bms-only"])


def test_v10_program_metadata(exporter, tmp_path):  # noqa: F811
    path = os.environ.get("V10_PROGRAMS_JSON")
    if not path:
        pytest.skip("requires shipped v10.0.0-rc1 PROGRAMS.json and the exporter environment")

    # Original coordinator invocation, independent of the current CMake defaults.
    args = """
    --capability 120
    --geometry flash,pro,flash2,pro2,nemochonk_nano,nemochonk_nano2,nemochonk_flash,nemochonk_flash2,glm,glm2,mimo,mimo2,mimof,mimof2,mimop,mimop2,glmf,glmf2,qwen4,qwen42,qwen35,qwen38,step5,step52,hy4f,hy4f2,hy4,hy42,kimik3,kimik31,dense_trellis_k6,kimi_split,muse,muse2,expert_partial,ml4,glm_stage,glm2_stage,glm54,glm54_tp2,glmf_stage,glmf2_stage,minimax,inkling2,inkling2_mini,lfm3,ling33,ernie55f,native_experts,ergo_attention,ergo_mxfp4,ergo_exl3,ergo_tp,qwen4moe,qwen4moe_fp8,fitq2_fq6_vision,nvfp4_w4a16,glimmer,glimmer2,expert_reply
    --decode-rows 64
    --prefill-rows 4096
    --glmf-wide-decode-rows 128
    --max-context 1048576
    --context-split on
    --p3c-k3-kv
    --live-rows glmf,minimax,dsv4,glm,glm54,ml4,step5,mimo,qwen4,qwen4moe,kimik3,ernie55f,lfm3,hy4,hy4f,muse,ergo,inkling2,glimmer,ling33
    --dense-trellis-families muse,kimik3,glm,glm54,ml4,glmf,step5,inkling2,hy4f,hy4,ling33,ernie55f,ergo,qwen4moe,v41,v41_fitq,nemochonk,glimmer
    --fitq-a8-decode
    --fitq-a8-decode-families qwen4moe,glimmer,glmf,hy4f,glm54,ling33,v41_fitq,nemochonk
    --fitq-dense-codes fq0p5,fq0p75,fq1,fq1p25,fq1p5,fq1p75,fq2,fq2p5,fq3,fq3p5,fq4,fq4p5,fq5,fq5p5
    """.split()
    output = tmp_path / "prediction"
    subprocess.run(
        [sys.executable, str(EXPORTER), "--metadata-only", "--output-dir", str(output),
         "--compare-programs", path, *args],
        check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_BUILD_KIND="release"),
    )
    metadata = output / "dsv4_programs.metadata.json"
    assert list(output.iterdir()) == [metadata]
    prediction = json.loads(metadata.read_bytes())
    programs = prediction["programs"]
    assert len(programs) == 18770
    cards = [p for p in programs if "card_plans" in p]
    assert len(cards) == 380
    assert all([c["sm_count"] for c in p["card_plans"]] == [170, 188] for p in cards)
    assert len([p for p in programs if p["op"] == "routed_w8a8"]) == 52

    # Drift inside one card must fail even when the aggregate maximum is untouched.
    compiled = json.loads(Path(path).read_bytes())
    card = cards[0]
    index = programs.index(card)
    card["card_plans"][0]["scratch_bytes_at_capacity"]["scratch"] += 1
    with pytest.raises(ValueError, match=card["name"]):
        exporter.verify_program_metadata(
            {"programs": [card]}, {"programs": [compiled["programs"][index]]},
        )


def test_metadata_isolation(exporter, monkeypatch):  # noqa: F811
    original = object()
    cache = {"existing": original}
    memo = NS(_values=cache)
    rows = NS(b12x_compile=original, _get_compiled_mxfp8_rows_quant=memo)
    compiler = NS(compile=original, _call_cute_compile=original)
    common = NS(compile_cute=original, cute=NS(compile=original), AotProgram=NS(export_to_c=original))
    monkeypatch.setitem(sys.modules, "b12x._lib", NS(compiler=compiler))
    monkeypatch.setitem(sys.modules, "b12x._lib.quant", NS(mxfp8_rows=rows))
    monkeypatch.setattr(sys.modules["b12x.integration.cuteafd"], "_common", common, raising=False)
    with pytest.raises(RuntimeError, match="code generation"), exporter.metadata_compilation():
        assert common.compile_cute() is rows.b12x_compile() is None
        assert memo._values == {}
        memo._values["existing"] = None
        for call in (compiler.compile, compiler._call_cute_compile, common.AotProgram.export_to_c, common.cute.compile):
            with pytest.raises(RuntimeError, match="code generation"):
                call(dsl_compile_options=2)
        common.cute.compile[2]
    assert memo._values is cache and cache["existing"] is original
    assert common.compile_cute is rows.b12x_compile is common.cute.compile is original
    assert compiler.compile is compiler._call_cute_compile is common.AotProgram.export_to_c is original


def test_metadata_standalone(exporter, monkeypatch):  # noqa: F811
    monkeypatch.setattr(exporter, "_placement_mode", True, raising=False)
    monkeypatch.setattr(sys, "argv", ["export", "--metadata-only", "--output-dir", "."])
    with pytest.raises(SystemExit, match="standalone"):
        exporter.main()
    monkeypatch.setattr(exporter, "_qwen4moe_rank_bindings", lambda: {})
    with pytest.raises(ValueError, match="no rank topology"):
        exporter._require_rank_bindings("qwen4moe_fp8_r1_u4_n1024", dict(units_per_expert=4, owned_units=1024))


def test_metadata_dispatch(exporter, monkeypatch, tmp_path):  # noqa: F811
    def unexpected(*args, **kwargs):
        pytest.fail("entered artifact path during metadata export")

    package = sys.modules["b12x.integration.cuteafd"]
    monkeypatch.setattr(package, "exportable_compilation", contextlib.nullcontext, raising=False)
    monkeypatch.setattr(package, "validate_exported_header", unexpected, raising=False)
    props = NS(major=12, minor=0, multi_processor_count=188)
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=NS(get_device_properties=lambda _: props,
                                                         is_initialized=lambda: False)))
    program = NS(compiled=object(), scratch_bytes=lambda rows: {"scratch": rows * 6400},
                 geometry={}, abi={"pointers": [], "scalars": []}, export_to_c=unexpected)
    work = [("dsv4f", name, name, {}, lambda: program) for name in ("mhc_pre", "mhc_post")]
    monkeypatch.setattr(exporter, "build_worklist", lambda *_: ({"programs": []}, work))
    monkeypatch.setattr(exporter, "_export_cache", NS(ProgramCache=unexpected))
    monkeypatch.setattr(exporter, "__name__", "__main__")
    monkeypatch.setattr(exporter, "ProcessPoolExecutor", unexpected)
    monkeypatch.setitem(sys.modules, "_export_jobs", NS(export_jobs=unexpected))

    def run(*flags):
        args = exporter.parse_args(["--output-dir", str(tmp_path), *flags])
        exporter.export_programs(args, 0, 120, ["flash"])

    with pytest.raises(RuntimeError, match="returned compiled code"):
        run("--metadata-only")
    program.compiled = None
    run("--metadata-only")
    assert [f.name for f in tmp_path.iterdir()] == ["dsv4_programs.metadata.json"]

    # A regular single-program miss must still reach export_to_c.
    work.pop()
    monkeypatch.setattr(exporter, "_export_cache", None)
    program.compiled = object()
    def stop_at_export(*args):
        raise RuntimeError("default export reached")

    program.export_to_c = stop_at_export
    with pytest.raises(RuntimeError, match="default export reached"):
        run()


@pytest.mark.parametrize("arch", [120, 121])
def test_metadata_parity_and_drift(exporter, arch):  # noqa: F811
    # Projections of v10 worklist records. Only the fields under test are needed.
    label = "qwen4moe_fp8_r1_u4_n1024"
    rank = dict(name=label, family="qwen4moe", op="routed_w8a8",
                geometry=dict(arch=arch, rank_geometry=dict(units_per_expert=4, owned_units=1024)))
    single = dict(name="dsv4f_mhc_pre", family="dsv4f", op="mhc_pre")
    stem = "dsv4f_sparse_mla_decode_win_m64"
    cards = [dict(label=f"{stem}_sm{sm}", sm_count=sm, scratch_bytes_at_capacity={"scratch": size})
             for sm, size in [(170, 4210688), (188, 8421376)]]
    dual = dict(name=stem, family="dsv4f", op="sparse_mla", card_plans=cards)
    predicted = {"programs": [single, dual, rank] if arch == 120 else [rank]}
    shipped = deepcopy(predicted)
    for record in shipped["programs"]:
        for card in record.get("card_plans", [record]):
            card.update(entry="_mlir_cuteafd_" + card.get("label", record["name"]), object_sha256="f" * 64)
    routed = shipped["programs"][-1]
    routed.update(object_file=label + ".o", rank_receipt_file=label + ".rank-receipt.json",
                  name=exporter._qwen4moe_receipt_name("a" * 64))
    routed["geometry"].update(receipt_sha256="a" * 64, object_sha256=routed["object_sha256"])
    exporter.verify_program_metadata(predicted, shipped)

    def reject(item, key, value, pattern):
        original = item[key]
        item[key] = value
        with pytest.raises(ValueError, match=pattern):
            exporter.verify_program_metadata(predicted, shipped)
        item[key] = original

    reject(routed["geometry"], "receipt_sha256", "", label + r".*geometry.receipt_sha256")
    reject(routed, "rank_receipt_file", "", label + r".*rank_receipt_file")
    reject(routed["geometry"], "object_sha256", "x" * 64, "geometry.object_sha256")
    reject(routed, "object_sha256", "f" * 63, "object_sha256")
    if arch == 120:
        reject(shipped["programs"][0], "entry", " ", "entry")
        reject(shipped["programs"][1]["card_plans"][0], "label", "", "label")
        reject(cards[0]["scratch_bytes_at_capacity"], "scratch", 4210689,
               r"card_plans\[0\].scratch_bytes_at_capacity.scratch: predicted 4210689, expected 4210688")


def test_dense_variant_binding(tmp_path, monkeypatch):
    from test_dense_aot_contract import _dense_worklist

    dsv4, build = _dense_worklist(tmp_path, monkeypatch)
    _, (header, work) = build("glimmer")
    # Use the production worklist's identity fields without invoking its compilers.
    records = [dict(name=dsv4.program_stem(f, s, op), family=f, op=op, params=params)
               for f, s, op, params, _ in work]
    predicted = json.loads(json.dumps({**header, "programs": records}))
    index = next(i for i, p in enumerate(records) if "fitq_abi" in p["params"])
    record = predicted["programs"][index]
    name = record["name"]
    plan, selected = dsv4._dense_variant(predicted, name, header, work)
    assert selected == [work[index]] and plan["programs"] == [record]
    assert len(predicted["programs"]) == len(work) > 1
    companion = next(p["name"] for p in records if p["family"] == "draft_bf16")
    for invalid in (companion, work[index][1], name + "_missing"):
        with pytest.raises(ValueError, match="one dense"):
            dsv4._dense_variant(predicted, invalid, header, work)
    with pytest.raises(ValueError, match="one dense"):
        dsv4._dense_variant(predicted, name, header, [*work, work[index]])
    with pytest.raises(ValueError, match="one dense"):
        dsv4._dense_variant({**predicted, "programs": [record, record]}, name, header, work)
    changed = deepcopy(predicted)
    changed["families"]["dense_trellis_k6"]["row_policies"].pop()
    with pytest.raises(ValueError, match="row_policies"):
        dsv4._dense_variant(changed, name, header, work)
    record["params"]["fitq_abi"] = True  # must not compare equal to integer ABI 1
    with pytest.raises(ValueError, match="params.fitq_abi"):
        dsv4._dense_variant(predicted, name, header, work)


def test_dense_frozen_prediction(tmp_path, monkeypatch):
    from test_dense_aot_contract import _dense_worklist

    dsv4, build = _dense_worklist(tmp_path, monkeypatch)
    args, (header, work) = build("glimmer")
    family, suffix, op, params, _ = next(item for item in work if "fitq_abi" in item[3])
    name = dsv4.program_stem(family, suffix, op)
    record = dict(name=name, family=family, op=op, params=params)
    source = tmp_path / "stage-a.json"
    source.write_text(json.dumps({**header, "programs": [record]}))
    prediction = json.loads(source.read_bytes())
    source.unlink()
    argv = ["--output-dir", str(args.output_dir), "--geometry", args.geometry,
            "--dense-trellis-families", "glimmer"]
    with pytest.raises(ValueError, match="requires --compile-dense-program"):
        dsv4.main(argv=argv, predicted=prediction)

    # Exercise real parsing, worklist construction and binding up to codegen.
    def stop_before_codegen():
        raise RuntimeError("reached codegen")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", NS(describe_target=lambda _: None))
    props = NS(major=12, minor=0, multi_processor_count=188)
    monkeypatch.setattr(sys.modules["torch"], "cuda", NS(get_device_properties=lambda _: props), raising=False)
    package = sys.modules["b12x.integration.cuteafd"]
    monkeypatch.setattr(package, "exportable_compilation", stop_before_codegen, raising=False)
    monkeypatch.setattr(package, "validate_exported_header", pytest.fail, raising=False)
    argv.extend(["--compile-dense-program", str(source), name])
    with pytest.raises(RuntimeError, match="reached codegen"):
        dsv4.main(argv=argv, predicted=prediction)
    assert not args.output_dir.exists()
    prediction["programs"][0]["params"]["fitq_abi"] = True
    with pytest.raises(ValueError, match="params.fitq_abi"):
        dsv4.main(argv=argv, predicted=prediction)
    assert not args.output_dir.exists()


@pytest.mark.parametrize("lazy", [False, True], ids=["exporter", "lazy"])
def test_dense_stage_b(tmp_path, lazy):
    """Opt-in CPU codegen with the pinned SparkInfer and CUDA toolchain."""
    if os.environ.get("CUTEAFD_TEST_DENSE_STAGE_B") != "1":
        pytest.skip("requires the offline coordinator compiler")
    command = [
        sys.executable, str(EXPORTER), "--geometry", "dense_trellis_k6",
        "--dense-trellis-families", "glimmer", "--live-rows", "glimmer",
        "--fitq-a8-decode", "--fitq-a8-decode-families", "glimmer",
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("CUTEAFD_AOT_OFFLINE", None)
    stage_a = tmp_path / "stage-a"
    subprocess.run([*command, "--metadata-only", "--output-dir", stage_a], env=env, check=True)
    source = stage_a / "dsv4_programs.metadata.json"
    assert list(stage_a.iterdir()) == [source]
    predicted = json.loads(source.read_bytes())
    chosen = next(p for p in predicted["programs"] if p["op"] == "trellis_linear_fitq_a8_decode_prequant"
                  and p["params"].get("live_rows") and p["params"]["counter_owner"])
    name = chosen["name"]
    stage_b = tmp_path / "stage-b"
    compile_one = [*command, "--compile-dense-program", source, name, "--output-dir", stage_b]
    if lazy:
        slots = tmp_path / "slots"
        slots.mkdir()
        env.update(CUTEAFD_EXPORT_HOST_SLOT_DIR=str(slots), CUTEAFD_EXPORT_JOBS="1")
        compile_one = [
            sys.executable, EXPORTER.with_name("cuteafd_aot_compile.py"), "dense",
            "--role", "coordinator", "--program", name, "--verify-metadata", source,
            *command[2:], "--record-dense-inputs", "--stage-dir", stage_b,
        ]
        # Hold the sole worker slot until admission is frozen. Replacing the
        # source must neither change the selected owner nor trigger a reread.
        with (slots / "0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with subprocess.Popen(compile_one, env=env) as process:
                try:
                    deadline = time.monotonic() + 30
                    while not stage_b.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.05)
                    assert stage_b.is_dir()
                    with pytest.raises(subprocess.TimeoutExpired):
                        process.wait(timeout=0.5)
                    assert not list(stage_b.iterdir())
                    source.unlink()
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                assert process.wait() == 0
        stage_b = stage_b / "package"
        receipt = stage_b.parent / "inputs.json"
        assert set(stage_b.parent.iterdir()) == {stage_b, receipt}
        inputs = json.loads(receipt.read_bytes())
        assert inputs["schema"] == 1 and inputs["identity"]["label"] == name
        assert inputs["identity"]["recipe"] and inputs["identity"]["params"] == chosen["params"]
        checks = inputs["checks"]
        assert any(key.startswith("file|src:third_party/sparkinfer/b12x/") for key in checks)
        assert any(key.startswith("pydef|src:python/tools/aot/") for key in checks)
        driver = "src:python/tools/aot/export_b12x_dsv4_aot.py"
        assert f"file|{driver}" in checks or all(f"pydef|{driver}|{name}" in checks for name in (
            "program_minimum_sms", "native_scalar_abi", "native_module", "native_table_entry", "native_table_header",
        ))
        assert "file|src:third_party/sparkinfer.lock.json" not in checks
    else:
        subprocess.run(compile_one, env=env, check=True)
    assert {p.name for p in stage_b.iterdir()} == {
        f"{name}.o", f"{name}.h", "dsv4_programs.h", "dsv4_programs.json",
    }
    compiled = json.loads((stage_b / "dsv4_programs.json").read_bytes())
    assert [p["name"] for p in compiled["programs"]] == [name]
    assert compiled["programs"][0]["params"] == chosen["params"]
    if lazy:
        assert inputs["object_sha256"] == compiled["programs"][0]["object_sha256"]

    # A post-codegen difference must leave neither the object nor the table published.
    chosen["capacity_rows"] += 1
    source.write_text(json.dumps(predicted))
    rejected = tmp_path / "rejected"
    result = subprocess.run([*compile_one[:-1], rejected], env=env, capture_output=True, text=True)
    assert result.returncode and "capacity_rows" in result.stderr
    assert not rejected.exists()


def test_dense_recording_requires_recorder_and_successful_rename(exporter, monkeypatch, tmp_path):  # noqa: F811
    destination = tmp_path / "package"
    args = ["--output-dir", str(destination)]
    with pytest.raises(ValueError, match="requires --compile-dense-program"):
        exporter.main(argv=args, recording=object())
    args.extend(["--compile-dense-program", "prediction.json", "program"])
    monkeypatch.setattr(exporter, "_export_cache", None)
    with pytest.raises(RuntimeError, match="requires the export recorder"):
        exporter.main(argv=args, recording=object())
    monkeypatch.setattr(exporter, "_export_cache", object())
    monkeypatch.setitem(sys.modules, "b12x._lib.aot_target", NS(describe_target=lambda _: None))
    monkeypatch.setattr(exporter, "export_programs", lambda *args, **kwargs: {"schema": 1})
    # A publication error after all compiler work must not leave a receipt.

    def fail_rename(*args):
        raise OSError("rename failed")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_rename)
        with pytest.raises(OSError, match="rename failed"):
            exporter.main(argv=args, recording=object())
    assert not list(tmp_path.iterdir())
    exporter.main(argv=args, recording=object())
    assert destination.is_dir() and json.loads((tmp_path / "inputs.json").read_text()) == {"schema": 1}
