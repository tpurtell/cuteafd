"""Companion custody and refusal paths. The installed sweep exercises the two native roles."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.tests.test_placement_activation import activation, hosts, production
from scripts.tests.test_placement_groups import pair
from scripts.tests.test_kernel_records import generic_job, _seal_generic
from scripts.tests.test_live_programs_shared import trellis
from scripts.tests.test_glmf_wide_decode_export import _Compilers
from scripts.tests.test_release_qwen4_moe import _built_kit, packager
from scripts.tests.test_qwen4_moe_fitq2_spark_contract import _build_minimal_qwen4moe_manifest
from scripts.tests.test_wip_commit_lifecycle import _seal_real_slot

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("qwen_inputs", ROOT / "scripts/build/qwen4moe-placement-inputs.py")
kit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kit)


def test_grouped_companion_must_match_sealed_pair(hosts, production):
    args, fingerprints, head = production
    source, doc = activation.candidate(args, fingerprints, head)
    token = activation.stage(hosts, source, doc)
    for host in hosts:
        programs = host.builds / "placement-sets/sets" / doc["set"] / "all/share/PROGRAMS.json"
        kit.publication(programs, token, fingerprints)
        with pytest.raises(ValueError, match="requires --placement-release"):
            kit.publication(programs, None, fingerprints)
        with pytest.raises(ValueError, match="differs"):
            kit.publication(programs, token, {**fingerprints, "all": fingerprints["v4"]})
        programs.write_bytes(b"")
        with pytest.raises(ValueError, match="corrupt"):
            kit.publication(programs, token, fingerprints)


def test_legacy_companion_checks_each_selected_file(tmp_path, generic_job):
    seed = _seal_generic(tmp_path, generic_job)
    programs = seed / "share/PROGRAMS.json"
    inputs = seed / "INPUTS.json"
    receipt = kit.document(inputs)
    # Exercise the adjacent inventory with the generator's own job metadata.
    extra = seed / "share/exl3/comparison-context.json"
    extra.parent.mkdir()
    extra.write_bytes((tmp_path / "stage/programs/comparison-context.json").read_bytes())
    receipt["files"][str(extra.relative_to(seed))] = kit.sha(extra.read_bytes())
    inputs.write_text(json.dumps(receipt))
    fingerprints = kit.placement_publications.checkout_fingerprints(ROOT)
    kit.publication(programs, None, fingerprints)
    for path in (extra, programs):
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="checksum mismatch"):
            kit.publication(programs, None, fingerprints)
        path.write_bytes(original)
    receipt["source_tree_sha256"] = None
    inputs.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="stale"):
        kit.publication(programs, None, fingerprints)


@pytest.mark.parametrize("fault", ["duplicate", "boolean", "nan", "tamper", "file-link", "directory-link", "missing"])
def test_resolve_cannot_expose_unverified_output(tmp_path, fault):
    expected = kit.binding(ROOT)
    bundle = tmp_path / "bundle"
    payload = (ROOT / kit.LOCK).read_bytes()
    kit.store._install(bundle, kit.MARKER, expected, {kit.PROGRAMS: payload}, [])
    marker = bundle / kit.MARKER
    if fault in ("duplicate", "boolean", "nan"):
        value = {"duplicate": b'2,"schema":2', "boolean": b"true", "nan": b"NaN"}[fault]
        marker.write_bytes(marker.read_bytes().replace(b'"schema":2', b'"schema":' + value))
    elif fault == "tamper":
        (bundle / kit.PROGRAMS).write_bytes(b"")
    elif fault == "file-link":
        (bundle / kit.PROGRAMS).unlink()
        (bundle / kit.PROGRAMS).symlink_to(ROOT / kit.LOCK)
    elif fault == "directory-link":
        bundle.rename(tmp_path / "real")
        bundle.symlink_to(tmp_path / "real")
    else:
        marker.unlink()
    output = tmp_path / "private"
    with pytest.raises(ValueError):
        kit.resolve(bundle, expected, tmp_path / "absent", output)
    assert not output.exists()


@pytest.mark.parametrize("kind", ["empty", "symlink", "current"])
def test_stage_refuses_existing_paths_before_opening_producer(tmp_path, kind):
    destination = tmp_path / ("current" if kind == "current" else "immutable")
    if kind == "symlink":
        destination.symlink_to(tmp_path / "absent")
    elif kind == "empty":
        destination.mkdir()
    with pytest.raises((ValueError, FileExistsError)):
        kit.stage(SimpleNamespace(), destination, kit.binding(ROOT), tmp_path / "absent")


def test_stage_rejects_unsealed_producer_and_missing_companion_is_optional(tmp_path, capsys):
    absent = tmp_path / "absent"
    kit.resolve(absent, kit.binding(ROOT), absent, tmp_path / "output")
    assert "companion absent" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()
    with pytest.raises(FileNotFoundError, match="META.json"):
        kit.producer(tmp_path, "coordinator")
    with pytest.raises(FileNotFoundError, match="NATIVE_KEY_INPUTS"):
        kit.producer(tmp_path, "spark", ROOT)


@pytest.fixture
def compact_pair(tmp_path, trellis, monkeypatch):
    """Use the production dense worklists without executing the compiler callbacks."""
    for module in ("v41_mul1_decode", "qwen4moe_split"):
        name = "b12x.integration.cuteafd." + module
        monkeypatch.setitem(sys.modules, name, _Compilers(name))

    def generate(path, families, decode):
        meta = dict(abi_version=1, architectures=families, row_policies=trellis.row_policies(families),
                    mul1_programs=trellis.mul1_program_names(families, 120),
                    v41_programs=trellis.v41_program_names(families, 120))
        work = [("dense_trellis_k6", *item) for item in trellis.programs(
            families=families, input_dtype="bf16", arch=120)]
        for name in meta["v41_programs"]:
            _, _, params = trellis._mul1_prefill_program(name)
            work.append(("dense_trellis_k6", name, "v41_core", params, None))
        if decode:
            trellis.add_fitq_a8_decode(work, meta, families)
        trellis.bind_fitq_abi(work, meta)
        rows = [dict(family=f, name=f + "_" + name, op=op, params=params) for f, name, op, params, _ in work]
        path.write_text(json.dumps(dict(programs=rows, families=dict(dense_trellis_k6=meta))))
        return path

    return (generate(tmp_path / "mixed", ("glm", "muse", "qwen4moe"), False),
            generate(tmp_path / "only", ("qwen4moe",), True))


def test_compact_default_decode_and_shared_symbols(compact_pair):
    mixed, only = compact_pair
    rows = kit.document(mixed)["programs"]
    assert any(row["op"] == "trellis_input" and row["params"]["features"] == 8192 for row in rows)
    assert any((r["params"].get("input_features"), r["params"].get("output_features"),
                r["params"].get("sharded_side")) == (2048, 8192, 2) for r in rows)
    assert {"trellis_linear_fitq_a8_decode_stacked", "trellis_output_stacked", "qwen4moe_shared_act_joined",
            "trellis_input_fitq_a8_decode", "trellis_linear_fitq_a8_decode_prequant"} <= {
                r["op"] for r in kit.document(only)["programs"]}
    kit.check_dense(mixed, only)


def test_compact_policy_and_abi_tamper(compact_pair):
    mixed, only = compact_pair
    for field in ("abi_version", "fitq_abi", "row_policies", "v41_programs", "mul1_programs"):
        doc = kit.document(only)
        meta = doc["families"]["dense_trellis_k6"]
        if field == "row_policies":
            meta[field][0]["native_program"] = meta[field][1]["native_program"]
        elif field.endswith("_programs"):
            meta[field].pop()
        else:
            meta[field] = True
        damaged = only.with_name(field)
        damaged.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=field):
            kit.check_dense(mixed, damaged)
    for op, field in (("trellis_linear", "max_rows"), ("trellis_input", "features"),
                      ("trellis_linear_fitq_a8_decode_stacked", "output_widths"),
                      ("trellis_output_stacked", "widths"), ("v41_core", "side")):
        doc = kit.document(only)
        row = next(x for x in doc["programs"] if x["op"] == op and field in x["params"])
        del row["params"][field]
        damaged = only.with_name(op)
        damaged.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match="dense_trellis_k6|trellis_input"):
            kit.check_dense(mixed, damaged)


def test_sealed_producers_and_companion_round_trip(tmp_path, generic_job, compact_pair, packager):
    mixed, only = compact_pair
    lock = kit.document(ROOT / kit.LOCK)
    publication = _seal_generic(tmp_path, generic_job)
    programs = publication / "share/PROGRAMS.json"
    programs.write_text(json.dumps(dict(kit.document(mixed), sparkinfer_revision=lock["revision"])))
    extra = programs.parent / "exl3/comparison-context.json"
    extra.parent.mkdir()
    shutil.copyfile(tmp_path / "stage/programs/comparison-context.json", extra)
    receipt = kit.document(publication / "INPUTS.json")
    for path in (programs, extra):
        receipt["files"][str(path.relative_to(publication))] = kit.sha(path.read_bytes())
    (publication / "INPUTS.json").write_text(json.dumps(receipt))

    def slot(role):
        # Extend the repo's WIP seal fixture with its native inputs and production role kits.
        folder = _seal_real_slot(tmp_path / role, instance=role, slot="pair", role=role, revision=lock["revision"],
                                 binary_marker=role, build_key=kit.sha(programs.read_bytes()))
        workspace = folder / "workspace"
        source = set(kit.SOURCES) | {"scripts/build/kernel-input-rules.json"}
        source.update(line.split(maxsplit=1)[1] for line in kit.native_inputs(ROOT).decode().splitlines())
        for name in source:
            target = workspace / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / name, target)
        (workspace / "third_party/sparkinfer").symlink_to(ROOT / "third_party/sparkinfer")
        native = workspace / ".cuteafd-wip"
        worker = role == "spark-expert"
        _built_kit(packager, native, "spark" if worker else role, ROOT / kit.LOCK)
        manifest = native / kit.PROGRAMS
        doc = kit.document(manifest) if worker else _build_minimal_qwen4moe_manifest(packager, include_compact_core=True)
        if not worker:
            doc["programs"].extend(kit.document(only)["programs"])
            doc["families"] = kit.document(only)["families"]
        manifest.write_text(json.dumps(dict(doc, sparkinfer_revision=lock["revision"])))
        packager.package_kit(role="spark" if worker else role, manifest_path=manifest,
                             native_lib_path=native / "libcuteafd_native.so", output_dir=native / "qwen4moe",
                             sparkinfer_lock_path=ROOT / kit.LOCK)

        def seal(path, base, names):
            path.write_text("".join(f"{kit.sha((base / name).read_bytes())}  ./{name}\n" for name in sorted(names)))
            return kit.sha(path.read_bytes())

        meta = kit.document(folder / "META.json")
        meta["source_manifest_sha256"] = seal(folder / "SOURCE_SHA256SUMS", workspace, source)
        artifacts = [str(path.relative_to(native)) for path in native.rglob("*") if path.is_file()
                     and path.name != "ARTIFACT_SHA256SUMS"]
        meta["artifact_manifest_sha256"] = seal(native / "ARTIFACT_SHA256SUMS", native, artifacts)
        (folder / "META.json").write_text(json.dumps(meta))
        (folder / "FINGERPRINT").write_text(kit.sha((folder / "META.json").read_bytes()))
        return folder

    args = SimpleNamespace(coordinator=slot("coordinator"), spark=slot("spark-expert"), placement_release=None)
    bundle = tmp_path / "store/pair"
    expected = kit.binding(ROOT)
    kit.stage(args, bundle, expected, programs)
    output = tmp_path / "resolved"
    kit.resolve(bundle, expected, programs, output)
    kit.verify(output, "coordinator", paired=True)
    assert (output / "exl3" / extra.name).read_bytes() == extra.read_bytes()
    workspace = args.spark / "workspace"
    workspace.rename(args.spark / "original")
    workspace.symlink_to(args.spark / "original")
    with pytest.raises(ValueError, match="real directory"):
        kit.producer(args.spark, "spark")
    native = args.coordinator / "workspace/.cuteafd-wip"
    (native / kit.PROGRAMS).write_bytes(programs.read_bytes())
    with pytest.raises(ValueError, match="artifact mismatch"):
        kit.copy_role(tmp_path / "damaged", args.coordinator, "coordinator")
