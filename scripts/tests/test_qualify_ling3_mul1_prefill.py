"""Metadata and isolation tests using the Ling package test generator."""
import json
import pytest

from test_ling3_decode_package import ling, manifest
import qualify_ling3_mul1_prefill as candidate


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("cls", ling.CLASSES)
def test_ling_private_prefill_pair(tmp_path, world, cls):
    width = 1280 // world
    wide = ling.LingDecodeIdentity(ling.FORMATS[0], "spark", world, width, cls, True)
    assert candidate.profile(world, cls) == wide.exl3_options()
    assert not any(i.role == "rtx" and i.prefill for i in ling.worklist())
    meta = manifest(wide)
    del meta["ling_class"]
    meta.update(schema="cuteafd.v41-exl3-aot.v1", compute=[12, 0], requires_route_preparation=True,
                native_execution_verified=False, buffers={"fc2": {"dtype": "torch.float16"}})
    meta["objects"][0].update(pointer_slots=["fc2"], scalar_slots=["active_m"])
    meta["objects"][1].update(pointer_slots=["fc2_ptr", "output_ptr"])
    a8 = dict(meta, activations="a8", a8_form="fc2_rows")

    def check(base, variant):
        for name, data in (("a16", base), ("a8", variant)):
            root = tmp_path / name
            root.mkdir(exist_ok=True)
            (root / "v41_exl3.json").write_text(json.dumps(data))
        candidate.validate_pair(tmp_path, world, cls, meta["sparkinfer_revision"])

    check(meta, a8)
    with pytest.raises(ValueError):
        check(a8, a8)
    for change in (dict(compute=[12, 1]), dict(ling_class=wide.identity()), dict(bits=[3, 4]),
                   dict(activation="relu2"), dict(swiglu_limit=1.0), dict(intermediate=384),
                   dict(activations="a16"), dict(a8_form="fused"), dict(capacity=80),
                   dict(output_dtype="fp32"), dict(route_block=8), dict(input_format="e4m3_k32"),
                   dict(objects=meta["objects"][:1]), dict(fc2_dtype="fp32"),
                   dict(objects=[dict(meta["objects"][0], scalar_slots=["accum_shift"]), meta["objects"][1]])):
        with pytest.raises(ValueError):
            check(meta, {**a8, **change})


def test_ling_private_entrypoint_guards(monkeypatch, tmp_path):
    for bad in (True, 0, 3):
        with pytest.raises(ValueError):
            candidate.profile(bad, ling.CLASSES[0])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="hide CUDA"):
        candidate.export_pairs(tmp_path, 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(FileExistsError):
        candidate.export_pairs(tmp_path, 1)
    with pytest.raises(ValueError, match="placement"):
        candidate.export_pairs(tmp_path / "placement-inputs" / "new", 1)
