"""Private #524 export inventory; source geometry is the actual SM120 compiler receipt."""
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_private_inkling_fp8_swa_inventory_matches_real_readers(monkeypatch):
    @dataclasses.dataclass(frozen=True)
    class Geometry:
        heads: int
        kv_heads: int

    package = types.ModuleType("b12x.integration.cuteafd")
    package.INKLING2_SMALL = Geometry(48,8)
    package.INKLING2_MINI = Geometry(24,8)
    attention = types.ModuleType("b12x.integration.cuteafd.inkling2_attention")
    attention.compile_inkling2_attention_aot = lambda g, **params: (g, params)
    for name in ("b12x", "b12x.integration"):
        monkeypatch.setitem(sys.modules,name,types.ModuleType(name))
    monkeypatch.setitem(sys.modules,package.__name__,package)
    monkeypatch.setitem(sys.modules,attention.__name__,attention)
    path = ROOT / "python/tools/aot/export_b12x_inkling_swa_fp8.py"
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fixture=ROOT/"rust/crates/cuteafd-loader/tests/fixtures/inkling2_fp8_swa_records.json"
    records={r["name"]:r for r in json.loads(fixture.read_text())["programs"]
             if "_local_attention_" in r["name"]}
    work = [e for f in ("inkling2","inkling2_mini") for e in module.programs(f)]
    assert len(work)==len(records)==9
    assert set(records)=={f"{fam}_{stem}" for fam,stem,*_ in work}
    for family,stem,op,params,thunk in work:
        rec=records[f"{family}_{stem}"]
        geometry,actual=thunk()
        assert actual==params==rec["params"]
        assert op==rec["op"]=="attention"
        assert (geometry.heads,geometry.kv_heads)==(rec["geometry"]["heads"],rec["geometry"]["kv_heads"])
        assert rec["geometry"]["record_bytes"]==geometry.kv_heads*(2*128+8)
        assert rec["geometry"]["scale_offset"]==geometry.kv_heads*2*128
        assert rec["geometry"]["window"]==1024
        assert rec["scratch_bytes_at_capacity"]=={"scratch":1024}
    with pytest.raises(ValueError):
        module.programs("inkling2",16,4096)
    with pytest.raises(ValueError):
        module.programs("qwen4")
