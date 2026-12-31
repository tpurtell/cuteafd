"""Release kit contract tests. No compiler, GPU, or wheel installation required."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("aot_link_kit", ROOT / "scripts/build/aot_link_kit.py")
kit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(kit)


@pytest.mark.parametrize("machine,role,cap,arch", [
    ("x86_64", "coordinator", "120", "sm_120f"),
    ("aarch64", "expert", "121", "sm_121"),
])
def test_kit(tmp_path, monkeypatch, machine, role, cap, arch):
    for directory in ("lib", "aot"):
        monkeypatch.syspath_prepend(str(ROOT / "python/tools" / directory))
    monkeypatch.setattr(kit.platform, "machine", lambda: machine)
    monkeypatch.setenv("CUTEAFD_ROLE", role)
    monkeypatch.setenv("CUTEAFD_CUDA_ARCH", cap)
    monkeypatch.setattr(kit, "KIT", tmp_path / "aot-link-kit")
    monkeypatch.setattr(kit, "IDENTITY", tmp_path / "AOT_TOOLCHAIN_IDENTITY.json")
    monkeypatch.setattr(kit, "CUDA", tmp_path)
    monkeypatch.setattr(kit, "output", lambda *args: str(tmp_path))
    monkeypatch.setattr(kit.metadata, "version", lambda name: name)
    monkeypatch.setattr(kit, "cutlass_records", lambda: "records")
    for name in ("include/cuda_runtime.h", "lib64/stubs/libcuda.so",
                 "lib64/libcudart.so", "libcute_dsl_runtime.so"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name)

    source = ROOT / "native/shared"
    kit.materialize(source)
    identity = json.loads(kit.IDENTITY.read_bytes())
    assert identity["arch_sm"] == arch
    key = identity.pop("toolchain_key")
    assert key == hashlib.sha256(kit.canonical(identity)).hexdigest()
    manifest = (kit.KIT / "manifest.json").read_bytes()
    assert identity["link_kit_sha256"] == hashlib.sha256(manifest).hexdigest()
    files = json.loads(manifest)["files"]
    assert set(files) == {*kit.SOURCES, "link_recipe.json"}
    for name, digest in files.items():
        assert digest == kit.digest(kit.KIT / name)
        if name.endswith((".cc", ".h")):
            for header in re.findall(r'#include "([^"]+)"', (kit.KIT / name).read_text()):
                assert header == "dsv4_programs.h" or "include/" + header in files

    recipe = json.loads((kit.KIT / "link_recipe.json").read_bytes())
    generic = recipe["generic"]
    assert ("-march=x86-64" in generic) == (machine == "x86_64")
    assert "-Wl,-z,defs" in generic and "-Wl,--whole-archive" in generic
    assert "-Wl,--version-script={kit}/src/cuteafd_kernels.version" in generic
    assert not any("memory_failure.cc" in x or "libcuteafd_native" in x for x in generic)
    assert "{raw}/v41_exl3_bridge.cc" in recipe["exl3"]
    assert "{raw}/routes/v41_exl3_routes.cc" in recipe["exl3_routes"]
    assert "{raw}/fp8moe_bridge.cc" in recipe["fp8"]
    assert str(tmp_path / "lib64/stubs/libcuda.so") in recipe["exl3_routes"]

    monkeypatch.setenv("CUTEAFD_RELEASE_VERSION", "new-release")
    monkeypatch.setenv("CUTEAFD_ENGINE_COMMIT", "new-commit")
    monkeypatch.setenv("CUTE_DSL_CACHE_DIR", "/another-cache")
    kit.materialize()
    shadow = kit.KIT / "src/dsv4_programs.h"
    shadow.touch()
    with pytest.raises(ValueError, match="unexpected AOT link kit input"):
        kit.materialize()
    shadow.unlink()
    (kit.KIT / "src/dsv4_programs.cc").write_text("stale")
    with pytest.raises(ValueError, match="manifest.json"):
        kit.materialize()
    (tmp_path / "lib64/stubs/libcuda.so").write_text("updated")
    kit.materialize(source)
    updated = json.loads(kit.IDENTITY.read_bytes())
    assert updated["toolchain_key"] != key
    assert updated["link_kit_sha256"] != identity["link_kit_sha256"]
    monkeypatch.setenv("NVCC_APPEND_FLAGS", "--generate-line-info")
    with pytest.raises(ValueError, match="AOT_TOOLCHAIN_IDENTITY"):
        kit.materialize()
    with pytest.raises(KeyError):
        kit.target(machine, role, "121" if cap == "120" else "120")
