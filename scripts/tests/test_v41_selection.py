"""CPU-only ABI and publication tests for the private V4.1 prefill selector."""
import hashlib
import json
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPORTER = ROOT / "python/tools/aot/export_b12x_v41_selection_aot.py"
MANIFEST = "v41_selection.json"
MODES = ("tile", "carry", "source", "follower")

# Minimal CuTe export. Keep the signature and argument vector independent of
# check_header() and compile the very same wrappers in the host test.
HEADER = """\
struct SYMBOL_Kernel_Module_t { void *module; };
void _mlir_SYMBOL_cuda_init(void **) {}
void _mlir_SYMBOL_cuda_load_to_device(void **) {}
static inline int32_t cute_dsl_SYMBOL_wrapper(
    SYMBOL_Kernel_Module_t *module,
    void *q, void *qs, void *weights, void *keys, void *ks, void *pages,
    void *lengths, void *metadata, void *positions, void *output, void *proposals, void *ps,
    int32_t rows, int32_t width, int32_t slots, int32_t stride,
    int64_t capacity, int64_t proposal_capacity, cudaStream_t stream) {
  int32_t ret = 0;
  void *args[20] = {
      &q, &qs, &weights, &keys, &ks, &pages, &lengths, &metadata, &positions, &output,
      &proposals, &ps, &rows, &width, &slots, &stride, &capacity, &proposal_capacity, &stream, &ret
  };
  launched = stream;
  return ret;
}
"""


@pytest.fixture
def export(monkeypatch, tmp_path):
    """Run the real CLI with no GPU, SparkInfer checkout or compiler dependency."""
    monkeypatch.setattr(sys, "argv", [str(EXPORTER), "--output-dir", str(tmp_path)])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("B12X_COMPILE_DISK_CACHE", "1")

    def module(name, **attrs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))

    module("_pinned_sparkinfer", REVISION="test-revision")
    module("torch", cuda=SimpleNamespace(is_initialized=lambda: False))
    cute = SimpleNamespace(AddressSpace=SimpleNamespace(gmem=1))
    module("cutlass", cute=cute, BFloat16=float, Int32=int, Int64=int, Uint8=int, Uint32=int)
    monkeypatch.setitem(sys.modules, "cutlass.cute", cute)
    module("b12x._lib.aot_target", describe_target=lambda target: None)
    module("b12x._lib.utils", make_ptr=lambda *a, **kw: None, current_cuda_stream=lambda: None)
    module("b12x.attention.dsa_indexer", _v41_top512=SimpleNamespace(
        V41OverlayTop512Pilot=lambda: "tile", V41OverlayCarryPilot=lambda: "carry",
        V41OverlayL20Pilot=lambda: "source", V41OverlayFollowerPilot=lambda: "follower",
    ))

    def run(header=HEADER):
        def compile_kernel(mode, *args, compile_spec):
            def export_to_c(directory, stem, symbol):
                assert stem == f"v41_select_{mode}" and symbol == f"cuteafd_{stem}"
                assert not (tmp_path / MANIFEST).exists()
                text = header if mode == "follower" else HEADER
                (Path(directory) / f"{stem}.h").write_text(text.replace("SYMBOL", symbol))
                (Path(directory) / f"{stem}.o").write_bytes(mode.encode())

            return SimpleNamespace(export_to_c=export_to_c)

        module("b12x._lib.compiler", compile=compile_kernel,
               KernelCompileSpec=SimpleNamespace(from_key=lambda *args: None))
        runpy.run_path(str(EXPORTER))

    return run


def test_selection_manifest_published_last(export, tmp_path, monkeypatch):
    manifest = tmp_path / MANIFEST
    manifest.write_text("stale")
    (tmp_path / "selection.version").write_text("keep")
    replace = Path.replace
    published = []

    def publish(path, target):
        assert not manifest.exists()
        published.append(target.name)
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", publish)
    export()
    names = {f"v41_select_{mode}.{ext}" for mode in MODES for ext in ("h", "o")}
    assert published[-1] == MANIFEST and set(published[:-1]) == names
    assert json.loads(manifest.read_text()) == {
        "sparkinfer": "test-revision",
        "packed_alignment": 4,
        "artifacts": {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() for name in names},
    }
    assert (tmp_path / "selection.version").read_text() == "keep"


@pytest.mark.parametrize("bad_header", [
    HEADER.replace("int64_t capacity", "int32_t capacity"),
    HEADER.replace("&q, &qs", "&qs, &q"),
])
def test_selection_invalid_abi_clears_stale_manifest(export, tmp_path, bad_header):
    manifest = tmp_path / MANIFEST
    manifest.write_text("stale")
    with pytest.raises(ValueError, match="unexpected fused selection ABI"):
        export(bad_header)
    # Even a failure in the last header must leave no published or staged files.
    assert not list(tmp_path.iterdir())


def test_selection_host_abi(export, tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    export()
    # Use the same compiled concurrency ceiling as native/CMakeLists.txt.
    concurrency = (ROOT / "rust/crates/cuteafd-core/src/concurrency.rs").read_text()
    slots = re.search(r"pub const MAX_CONCURRENCY: u64 = (\d+);", concurrency)[1]
    (tmp_path / "v41_capacity.h").write_text(f"#define CUTEAFD_V41_MAX_REQUESTS {slots}\n")
    family = ROOT / "native/families/deepseek_v41"
    binary = tmp_path / "host"
    subprocess.run([
        compiler, "-std=c++17", "-I", tmp_path, "-I", ROOT / "native/shared/include",
        "-I", family / "include", "-I", family / "src",
        Path(__file__).parent / "fixtures/v41_selection_host.cc", "-o", binary,
    ], check=True)
    subprocess.run([binary], check=True, cwd=tmp_path)
