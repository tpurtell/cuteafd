"""Release kit contract tests. No compiler, GPU, or wheel installation required."""
from contextlib import nullcontext
import getpass
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
    output = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(kit, "output", output)
    monkeypatch.setattr(kit.metadata, "version", lambda name: name)
    monkeypatch.setattr(kit.metadata, "distributions", lambda: [])
    monkeypatch.setattr(kit.metadata, "distribution", lambda name: SimpleNamespace(read_text=lambda _: name))
    monkeypatch.setenv("TRITON_DEBUG", "1")
    for name in ("include/cuda_runtime.h", "lib64/stubs/libcuda.so",
                 "lib64/libcudart.so", "libcute_dsl_runtime.so"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name)

    source = ROOT / "native/shared"
    kit.materialize(source)
    identity = json.loads(kit.IDENTITY.read_bytes())
    output.assert_any_call(tmp_path / "bin/ptxas", "--version")
    assert identity["triton_version"] == "triton"
    assert identity["static_env"]["TRITON_DEBUG"] == "1"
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
    assert "-O3" in generic and "-DNDEBUG" in generic
    assert "stubs" not in next(arg for arg in generic if arg.startswith("-Wl,-rpath,"))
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
    check_smoke_commands(tmp_path, monkeypatch, cap)
    kit.materialize()
    with monkeypatch.context() as patch:
        alias = tmp_path / "alias"
        alias.symlink_to(kit.KIT)
        patch.setattr(kit, "KIT", alias)
        with pytest.raises(ValueError, match="kit symlink"):
            kit.materialize(source)
    link = kit.KIT / "src/dsv4_programs.cc"
    link.unlink()
    victim = tmp_path / "victim"
    victim.write_text("unchanged")
    link.symlink_to(victim)
    with pytest.raises(ValueError, match="unexpected AOT link kit input"):
        kit.materialize(source)
    assert victim.read_text() == "unchanged"
    link.unlink()
    kit.materialize(source)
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


def check_smoke_commands(tmp_path, monkeypatch, cap):
    build = tmp_path / "cold"
    build.mkdir()
    (build / "expert_reply_reduce.o").touch()
    cleared = ("CUTEAFD_EXPORT_CACHE", "B12X_COMPILE_CACHE_DIR", "CUTEAFD_BUILD_KIND")
    redirected = ("CUTEAFD_EXPORT_SLOT_DIR", "CUTEAFD_EXPORT_HOST_SLOT_DIR",
                  "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TMPDIR", "CUTE_DSL_CACHE_DIR")
    run = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(kit.subprocess, "run", run)
        for key in (*cleared, *redirected):
            patch.setenv(key, "/outside")
        kit.cold_link(build)
    commands = [list(map(str, call.args[0])) for call in run.call_args_list]
    for call in run.call_args_list:
        env = call.kwargs["env"]
        assert call.kwargs["check"]
        assert not set(cleared).intersection(env)
        assert all(Path(env[key]).is_relative_to(build) for key in redirected)
        assert env["NVIDIA_VISIBLE_DEVICES"] == "void" and not env["CUDA_VISIBLE_DEVICES"]
    assert commands[0][-2:] == ["--capability", cap]
    assert commands[1][-1] == str(build / "expert_reply_reduce.o")
    assert "-Wl,--whole-archive" in commands[2]
    verify = commands[3]
    assert verify[1].endswith("/verify-kernels-dso.sh")
    assert verify[-4:] == ["--cuteafd", str(ROOT / "bin/cuteafd"),
                           "--manifest", str(build / "dsv4_programs.json")]
    assert len(commands) == 10
    for link, load, lib in zip(commands[4::2], commands[5::2],
                               ("libcuteafd_exl3.so", "routes/libv41_exl3_routes.so", "libcuteafd_fp8moe.so")):
        assert "{" not in " ".join(link)
        assert "-Wl,-z,defs" in link
        assert load[-1] == link[-1] == str(build / lib)
        assert "RTLD_NOW" in load[-2]


def test_smoke_without_passwd_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(kit, "IDENTITY", tmp_path / "identity.json")
    kit.IDENTITY.write_text('{"static_env":{}}')
    monkeypatch.setenv("USER", "host-user")
    monkeypatch.setenv("LOGNAME", "host-login")
    env = kit.smoke_environment(tmp_path)
    with patch.dict("os.environ", env, clear=True), patch("pwd.getpwuid", side_effect=KeyError(1001)):
        assert getpass.getuser() == env["USER"] == env["LOGNAME"] == "cuteafd"


def test_dense_owner_binds_exact_order_and_entry_keys():
    fixture = ROOT / "rust/crates/cuteafd-loader/src/plan/fixtures/ergo-sm120-static-trellis.json"
    programs = sorted(json.loads(fixture.read_bytes())["programs"][:2], key=lambda p: p["name"])
    entries = [[p["name"], hashlib.sha256(kit.canonical(p)).hexdigest()] for p in programs]
    identity = {"arch_sm": "sm_120f", "link_kit_sha256": kit.digest(ROOT / "native/shared/src/dsv4_programs.cc"),
                "toolchain_key": kit.digest(ROOT / "rust/rust-toolchain.toml")}
    fields = [entries, identity["link_kit_sha256"], identity["toolchain_key"], "sm_120f"]
    old_key = hashlib.sha256(kit.canonical(fields)).hexdigest()
    key = hashlib.sha256(kit.canonical(["cuteafd dense group sm120 v1", *fields])).hexdigest()
    group = dict(identity, entries=entries, group_key=key, library=f"libcuteafd_launch_{key}.so")
    doc = dict(schema=1, capability=[12, 0], group=group, programs=programs)
    assert kit.dense_owner(doc, identity) == [p["name"] for p in programs]
    old_group = dict(group, group_key=old_key, library=f"libcuteafd_launch_{old_key}.so")
    for changed in (dict(doc, group=old_group),
                    dict(doc, programs=programs[::-1]),
                    dict(doc, programs=programs * 2, group=dict(group, entries=entries * 2)),
                    dict(doc, group=dict(group, library="../wrong.so")),
                    dict(doc, group=dict(group, entries=[[n, key] for n, _ in entries]))):
        with pytest.raises(ValueError, match="dense group"):
            kit.dense_owner(changed, identity)
    for field in ("toolchain_key", "link_kit_sha256", "arch_sm"):
        with pytest.raises(ValueError, match="dense group"):
            kit.dense_owner(doc, {**identity, field: key})


def test_reject_stub_runpath(monkeypatch):
    monkeypatch.setattr(kit, "output", lambda *args: "(RUNPATH) [/usr/local/cuda/lib64/stubs]")
    with pytest.raises(ValueError, match="DT_RUNPATH"):
        kit.verify_dso(Path("bad.so"), {})


def test_cutlass_wheel_records(monkeypatch):
    extras = [SimpleNamespace(name="NVIDIA_CUTLASS_DSL_LIBS_cu12")]
    monkeypatch.setattr(kit.metadata, "distributions", lambda: extras)
    records = {}
    monkeypatch.setattr(kit.metadata, "distribution",
                        lambda name: SimpleNamespace(read_text=lambda key: records.get(name, name + key)))
    original = kit.cutlass_records()
    extras[0].name = "nvidia-cutlass-dsl-libs-cu12"
    assert kit.cutlass_records() == original
    records[extras[0].name] = "updated"
    assert kit.cutlass_records() != original
    records["nvidia-cutlass-dsl-libs-core"] = None
    with pytest.raises(ValueError, match="lacks a wheel RECORD"):
        kit.cutlass_records()


def test_release_staging():
    dockerfile = (ROOT / "docker/Dockerfile.release").read_text()
    assert "source=native/shared,target=/native-shared" in dockerfile
    install = dockerfile.index("aot_link_kit.py install --source /native-shared")
    assert dockerfile.index("COPY python /opt/cuteafd/python") < install
    assert install < dockerfile.index("aot_link_kit.py verify &&") < dockerfile.index("for exl3_family")
    assert "aot_link_kit.py smoke" not in dockerfile
    assert "scripts/build/verify-kernels-dso.sh scripts/build/check-host-isa.py" in dockerfile


def test_link_generic_checks_stage_and_preserves_order(tmp_path, monkeypatch):
    target = tmp_path / "target.so"
    recipe = {"archive": ["ar", "rcsD", "{build}/objects.a", "{build}/{label}.o"],
              "generic": ["g++", "{build}/objects.a", "-o", "{target}"]}
    names = [f"dense_trellis_k6_{i}" for i in range(130)]
    with pytest.raises(ValueError, match="empty"):
        kit.link_generic(tmp_path, recipe, [], target, {})
    for path in (target, tmp_path / "objects.a"):
        path.symlink_to("missing")
        with pytest.raises(ValueError, match="fresh"):
            kit.link_generic(tmp_path, recipe, names, target, {})
        path.unlink()
    run, verify = Mock(), Mock()
    monkeypatch.setattr(kit.subprocess, "run", run)
    monkeypatch.setattr(kit, "verify_dso", verify)
    kit.link_generic(tmp_path, recipe, names, target, {})
    first, second, link = [call.args[0] for call in run.call_args_list]
    assert first[3:] + second[3:] == [str(tmp_path / f"{name}.o") for name in names]
    assert link == ["g++", str(tmp_path / "objects.a"), "-o", str(target)]
    verify.assert_called_once_with(target, {})


def test_link_dense_refuses_offline_or_wrong_owner_before_import(tmp_path, monkeypatch):
    for directory in ("lib", "aot"):
        monkeypatch.syspath_prepend(str(ROOT / "python/tools" / directory))
    import cuteafd_aot_compile as compiler

    monkeypatch.setenv("CUTEAFD_AOT_OFFLINE", "1")
    with pytest.raises(ValueError, match="offline"):
        kit.link_dense(tmp_path)
    monkeypatch.setenv("CUTEAFD_AOT_OFFLINE", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "all")
    monkeypatch.setattr(compiler, "configure_workers", Mock())
    monkeypatch.setattr(compiler.jobs, "export_slot", nullcontext)
    monkeypatch.setattr(kit, "materialize", Mock())
    monkeypatch.setattr(kit, "IDENTITY", tmp_path / "identity.json")
    kit.IDENTITY.write_text('{"arch_sm":"sm_121"}')
    name = "dense_trellis_k6_v41_h128_ingress_bf16"
    doc = {"schema": 1, "capability": [12, 0], "programs": [{"name": name}],
           "group": {"entries": [[name, kit.digest(kit.IDENTITY)]]}}
    (tmp_path / "dsv4_programs.json").write_bytes(kit.canonical(doc))
    with pytest.raises(ValueError, match="ownership"):
        kit.link_dense(tmp_path)
    kit.materialize.assert_called_once_with()
    compiler.configure_workers.assert_called_once_with("coordinator")
    assert not kit.os.environ["CUDA_VISIBLE_DEVICES"] and kit.os.environ["NVIDIA_VISIBLE_DEVICES"] == "void"
