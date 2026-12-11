"""Metadata-only root lineage protocol tests, never numerical reference fixtures."""
import copy
import hashlib
import importlib.util
import inspect
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "qwen4_root_equivalence_packager", ROOT / "scripts/bench/package-reference-only-fidelity.py")
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)
from families.qwen4_moe import qualification as q, sources


def canonical_sha(value):
    return hashlib.sha256(pack.canonical(value)).hexdigest()


def protocol_documents():
    # Protocol-only metadata slice. Known root identities are real pins;
    # abstract source-pin and evidence hashes are not reference proof/rows.
    pin = {
        "checkpoint": sources.CHECKPOINT, "revision": sources.REVISION,
        "arithmetic_path_sha256": "81f0c8459819a3bd2a14817a7afdbd85697c197826725197235b17569f00e066",
        "lfs_lock_sha256": "50244a27bbac855e7a335b5c2d088cfdd3de0f67359df74c83127b93cc02cc02",
        "payload_inventory_sha256": "f4b5e3f40bdce92f030e8e897de18e309dac7514b97699bace201530d402433c",
        "headers_sha256": sources.HEADERS_SHA256, "config_sha256": q.IDENTITY["config_sha256"],
        "evidence_manifest_sha256": "a"*64,
    }
    panel = {"family":"qwen4_moe","checkpoint":sources.CHECKPOINT,
             "reference_snapshot":copy.deepcopy(q.IDENTITY),"set_sha256":"b"*64}
    source_sha = canonical_sha(pin)
    meta = {"family":"qwen4_moe","checkpoint":sources.CHECKPOINT,"geometry":pack.NATIVE_QWEN4_GEOMETRY,
            "snapshot_identity":copy.deepcopy(q.IDENTITY),"source_pin":copy.deepcopy(pin),
            "harness_commit":pack.QWEN_SCORER_COMMIT,"set_sha256":panel["set_sha256"],
            pack.NATIVE_QWEN4_PROOF:{
                "set_sha256":panel["set_sha256"],"snapshot_identity":copy.deepcopy(q.IDENTITY),
                "arithmetic_path_sha256":pin["arithmetic_path_sha256"],
                "same_length_replay":{"source_pin_sha256":source_sha},
                "longest_window_fit":{"source_pin_sha256":source_sha},
            }}
    cert = {
        "schema":pack.QWEN_ROOT_EQUIVALENCE_SCHEMA,"checkpoint":sources.CHECKPOINT,
        "scoring_source_revision":sources.REVISION,"target_root_revision":pack.QWEN_TARGET_ROOT_REVISION,
        "scorer_source_commit":pack.QWEN_SCORER_COMMIT,"arithmetic_path_sha256":pin["arithmetic_path_sha256"],
        "scoring_source_pin_sha256":source_sha,"scoring_lfs_lock_sha256":pin["lfs_lock_sha256"],
        "config_sha256":q.IDENTITY["config_sha256"],"tokenizer_sha256":q.IDENTITY["tokenizer_sha256"],
        "tokenizer_files":copy.deepcopy(q.IDENTITY["tokenizer_files"]),
        "tensor_index_sha256":sources.METADATA["model.safetensors.index.json"],
        "scoring_headers_sha256":sources.HEADERS_SHA256,"target_headers_sha256":sources.HEADERS_SHA256,
        "scoring_lfs_inventory_sha256":pin["payload_inventory_sha256"],
        "target_lfs_inventory_sha256":"075acef89cee79f630e43fbce88f036a809d3a46eb81627c244e7dbc2cdb62ec",
        "read_set_sha256":"39f5fcf522ee9134948fd94e6d7ef7a967b0028adc7db248fd33342aea44ef0b",
        "evidence_manifest_sha256":"c"*64,
        "changed_mtp_names_sha256":"20c1434311dfe591366e00420920a9ff59a5f99be2d2e897796f5a583b902b34",
        "counts":copy.deepcopy(pack.QWEN_ROOT_EQUIVALENCE_COUNTS),"passed":True,
    }
    return cert,meta,panel,pin


def check(tmp_path, cert, meta, panel, pin, *, approved=None, raw=None):
    path = tmp_path/"protocol-cert.json"
    path.write_bytes(pack.canonical(cert)+b"\n" if raw is None else raw)
    # Test only: explicit expected-digest injection isolates individual
    # semantic binding guards. Production package has no digest override.
    return pack.validate_qwen_root_equivalence(path,meta,panel,pin,
        approved_sha256=canonical_sha(cert) if approved is None else approved)


def test_valid_lineage_fields_and_old_proof_immutable(tmp_path):
    cert,meta,panel,pin=protocol_documents()
    frozen=copy.deepcopy((meta,panel,pin))
    lineage,emitted=check(tmp_path,cert,meta,panel,pin)
    assert lineage=={"scoring_source_revision":sources.REVISION,
                     "target_root_revision":pack.QWEN_TARGET_ROOT_REVISION,
                     "root_equivalence_sha256":canonical_sha(cert)}
    assert emitted==cert
    assert (meta,panel,pin)==frozen
    # File LF is not part of canonical digest; no alternate canonical value.
    assert check(tmp_path,cert,meta,panel,pin,raw=pack.canonical(cert))==(lineage,cert)
    public_note=pack.qwen_root_equivalence_note(lineage)
    assert sources.REVISION in public_note and pack.QWEN_TARGET_ROOT_REVISION in public_note
    assert "31 MTP tensors are excluded" in public_note
    assert "No new target-root physical execution" in public_note
    assert "engine parity" in public_note
    assert pack.qwen_root_equivalence_note(None)==""


def test_reviewed_digest_is_required_not_self_attested(tmp_path):
    cert,meta,panel,pin=protocol_documents()
    path=tmp_path/"cert.json"
    path.write_bytes(pack.canonical(cert)+b"\n")
    with pytest.raises(ValueError,match="certificate SHA is not bound"):
        pack.validate_qwen_root_equivalence(path,meta,panel,pin,approved_sha256=None)
    with pytest.raises(ValueError,match="canonical SHA differs"):
        check(tmp_path,cert,meta,panel,pin,approved="f"*64)
    cert["evidence_manifest_sha256"]="d"*64
    with pytest.raises(ValueError,match="canonical SHA differs"):
        check(tmp_path,cert,meta,panel,pin,approved=canonical_sha(protocol_documents()[0]))
    with pytest.raises(ValueError,match="requires the reviewed root-equivalence certificate"):
        pack.validate_qwen_root_equivalence(None,meta,panel,pin,approved_sha256=canonical_sha(cert))
    link=tmp_path/"link.json"
    link.symlink_to(path)
    with pytest.raises(ValueError,match="requires the reviewed root-equivalence certificate"):
        pack.validate_qwen_root_equivalence(link,meta,panel,pin,approved_sha256=canonical_sha(cert))


@pytest.mark.parametrize("field,bad",[
    ("schema","cuteafd.other/1"),("checkpoint","Qwen/other"),
    ("scoring_source_revision",pack.QWEN_TARGET_ROOT_REVISION),
    ("target_root_revision",sources.REVISION),("scorer_source_commit","d"*40),
    ("arithmetic_path_sha256","d"*64),("scoring_source_pin_sha256","d"*64),
    ("scoring_lfs_lock_sha256","d"*64),("config_sha256","d"*64),
    ("tokenizer_sha256","d"*64),("tokenizer_files",{}),
    ("tensor_index_sha256","d"*64),("scoring_headers_sha256","d"*64),
    ("target_headers_sha256","d"*64),("scoring_lfs_inventory_sha256","d"*64),
    ("target_lfs_inventory_sha256","d"*64),("read_set_sha256","d"*64),
    ("changed_mtp_names_sha256","d"*64),
])
def test_semantic_cert_binding_even_if_fixture_digest_is_rebound(tmp_path,field,bad):
    cert,meta,panel,pin=protocol_documents()
    cert[field]=bad
    with pytest.raises(ValueError,match="source or target binding differs"):
        check(tmp_path,cert,meta,panel,pin)


@pytest.mark.parametrize("change",[
    lambda c:c.update(passed=1),
    lambda c:c.update(evidence_manifest_sha256="not-a-digest"),
    lambda c:c["counts"].update(total_tensors=1465),
    lambda c:c["counts"].update(checked_changed_shard_non_mtp=1206),
    lambda c:c["counts"].update(identical_blob_non_mtp=229),
    lambda c:c["counts"].update(scorer_read_tensors=1101),
    lambda c:c["counts"].update(excluded_mtp_tensors=30),
    lambda c:c["counts"].update(changed_mtp_tensors=32),
    lambda c:c["counts"].update(non_mtp_tensors=1435.0),
])
def test_exact_coverage_and_types(tmp_path,change):
    cert,meta,panel,pin=protocol_documents()
    change(cert)
    with pytest.raises(ValueError,match="certificate coverage differs"):
        check(tmp_path,cert,meta,panel,pin)


def test_closed_canonical_schema_and_duplicate_keys(tmp_path):
    cert,meta,panel,pin=protocol_documents()
    bad=copy.deepcopy(cert)
    bad.pop("scoring_lfs_lock_sha256")
    with pytest.raises(ValueError,match="schema fields differ"):
        check(tmp_path,bad,meta,panel,pin)
    bad={**cert,"target_payload_verified":True}
    with pytest.raises(ValueError,match="schema fields differ"):
        check(tmp_path,bad,meta,panel,pin)
    raw=pack.canonical(cert)
    with pytest.raises(ValueError,match="canonical SHA differs"):
        check(tmp_path,cert,meta,panel,pin,raw=raw+b"\n\n")
    duplicate=raw[:-1]+b',"passed":true}'
    with pytest.raises(ValueError,match="ambiguous hosted JSON key"):
        check(tmp_path,cert,meta,panel,pin,raw=duplicate)


@pytest.mark.parametrize("change",[
    lambda m,p,s:m["snapshot_identity"].update(snapshot_revision=pack.QWEN_TARGET_ROOT_REVISION),
    lambda m,p,s:p["reference_snapshot"].update(snapshot_revision=pack.QWEN_TARGET_ROOT_REVISION),
    lambda m,p,s:s.update(revision=pack.QWEN_TARGET_ROOT_REVISION),
    lambda m,p,s:m.update(harness_commit="d"*40),
    lambda m,p,s:m.update(set_sha256="d"*64),
    lambda m,p,s:m[pack.NATIVE_QWEN4_PROOF].update(arithmetic_path_sha256="d"*64),
    lambda m,p,s:m[pack.NATIVE_QWEN4_PROOF]["same_length_replay"].update(source_pin_sha256="d"*64),
    lambda m,p,s:m[pack.NATIVE_QWEN4_PROOF]["longest_window_fit"].update(source_pin_sha256="d"*64),
    lambda m,p,s:m[pack.NATIVE_QWEN4_PROOF]["snapshot_identity"].update(snapshot_revision=pack.QWEN_TARGET_ROOT_REVISION),
])
def test_c06_actual_provenance_cannot_be_relabelled(tmp_path,change):
    cert,meta,panel,pin=protocol_documents()
    change(meta,panel,pin)
    with pytest.raises(ValueError,match="actual sealed c06 proof"):
        check(tmp_path,cert,meta,panel,pin)


def test_other_family_certificate_rejected_before_reference_work(tmp_path):
    # Only protocol metadata, deliberately no golden rows or validation proof.
    root=tmp_path/"source"
    (root/"golden").mkdir(parents=True)
    (root/"golden/meta.json").write_text("{}")
    (root/"golden/windows.json").write_text('{"family":"another"}')
    with pytest.raises(ValueError,match="exclusive to native Qwen4"):
        pack.package(root,tmp_path/"out","protocol",tmp_path/"tok",tmp_path/"license",
                     root_equivalence=tmp_path/"cert")
    assert not (tmp_path/"out").exists()


def test_packager_uses_unmodified_raw_validator_before_cert_and_output():
    # Structural call order check, no invented passing numerical proof.
    body=inspect.getsource(pack.package)
    raw=body.index("validator.validated_reference_and_source(source)")
    old_pins=body.index('canonical(meta["source_pin"]) != canonical(expected_source_pins)')
    cert=body.index("validate_qwen_root_equivalence(")
    output=body.index("destination.mkdir(")
    assert raw < old_pins < cert < output
    assert "approved_sha256=QWEN_ROOT_EQUIVALENCE_SHA256" in body
    assert "qualification.update(root_lineage, root_equivalence=root_certificate)" in body
    assert "manifest.update(root_lineage)" in body
    assert "manifest['root_checkpoint']['revision'] = root_lineage['target_root_revision']" in body
