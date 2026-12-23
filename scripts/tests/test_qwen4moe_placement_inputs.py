"""Companion custody and refusal paths. The installed sweep exercises the two native roles."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.tests.test_placement_activation import activation, hosts, production
from scripts.tests.test_placement_groups import pair
from scripts.tests.test_kernel_records import generic_job, _seal_generic
from scripts.tests.test_live_programs_shared import trellis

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


def test_compact_transform_geometry_and_family_aliases(tmp_path, trellis):
    # Use production generator records, including one-width transforms.
    rows = [dict(family="dense_trellis_k6", name=name, op=op, params=params)
            for name, op, params, _ in trellis.programs_for_shapes(
                trellis.QWEN4MOE_SHAPES, input_dtype="bf16", families=("qwen4moe",))]
    original, other = tmp_path / "selected", tmp_path / "paired"
    original.write_text(json.dumps(dict(programs=rows)))
    linear = next(x for x in rows if x["op"] == "trellis_linear")
    transform = next(x for x in rows if x["op"] == "trellis_input")
    linear["name"] = "alternate_symbol"
    other.write_text(json.dumps(dict(programs=rows)))
    kit.check_dense(original, other)
    linear["params"]["max_rows"] += 1
    other.write_text(json.dumps(dict(programs=rows)))
    with pytest.raises(ValueError, match="dense_trellis_k6 differs"):
        kit.check_dense(original, other)
    del transform["params"]["features"]
    other.write_text(json.dumps(dict(programs=rows)))
    with pytest.raises(ValueError, match="trellis_input.*params.features"):
        kit.check_dense(original, other)
