"""Execute the real native bridges against stubbed CUDA/AOT launch entries."""
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType
import shutil
import subprocess
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
@pytest.fixture(autouse=True)
def build_root(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "BUILD_ROOT", tmp_path / "native-host-tests", raising=False)

CUDA = r"""
#pragma once
using cudaLibrary_t = void*;
using cudaStream_t = void*;
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaErrorInvalidValue=1, cudaErrorMemoryAllocation=2, cudaErrorInvalidDevice=101;
constexpr int cudaErrorInvalidResourceHandle=400, cudaErrorNoKernelImageForDevice=209;
constexpr int cudaDevAttrComputeCapabilityMajor=1, cudaDevAttrComputeCapabilityMinor=2,
              cudaDevAttrMultiProcessorCount=3;
inline int device=2, major=12, minor=0, recorded_grid=0, recorded_cap=0, attribute_error=0, override_sms=0;
inline int cudaGetDevice(int* out) { *out=device; return 0; }
inline int cudaDeviceGetAttribute(int* out, int attr, int dev) {
  if (attribute_error) return attribute_error;
  *out=attr==1 ? major : attr==2 ? minor : override_sms ? override_sms : dev==2 ? 170 : 188; return 0;
}
inline int cudaLibraryUnload(void*) { return 0; }
inline void init(void** args) { **static_cast<void***>(args[0])=reinterpret_cast<void*>(1); }
inline void load(void**) {}
inline int recorded_plan=0;
inline void noop(void**, int) {}
inline void plan170(void**, int) { recorded_plan=170; }
inline void plan188(void**, int) { recorded_plan=188; }
inline void quant(void** args, int) { recorded_grid=*static_cast<int*>(args[5]); }
inline void grouped_quant(void** args, int) { recorded_grid=*static_cast<int*>(args[8]); }
inline void expert_launch(void** args, int) { recorded_cap=*static_cast<int*>(args[50]); }
"""

FP8_HEADER = r"""
#pragma once
static const uint32_t grids[] = {1000};
#define CUTEAFD_V41_FP8_VARIANTS \
 {{1,1,32,32,64,0,16,32,16},{init,load,quant},{init,load,plan170},{init,load,noop},grids,0,1,1,0,170,1,1}, \
 {{1,1,32,32,128,0,16,32,16},{init,load,quant},{init,load,plan188},{init,load,noop},grids,64,4,1,0,188,1,1}, \
 {{1,1,256,32,64,0,16,32,16},{init,load,grouped_quant},{init,load,noop},{init,load,grouped_quant},grids,0,1,8,0,0,1,1}, \
 {{1,64,64,32,64,0,16,32,16},{init,load,quant},{init,load,plan170},{init,load,noop},grids,0,1,1,0,0,64,0,0}, \
 {{1,64,64,32,192,0,16,32,16},{init,load,quant},{init,load,plan188},{init,load,noop},grids,64,4,1,0,0,16,1,1}
#define CUTEAFD_V41_HC_PROJECT_MODULE {init,load,noop}
"""

FP8_MAIN = r"""
#include <cassert>
#include "SOURCE"
extern "C" int32_t cuteafd_v41_fp8_grouped_output(const uint16_t*,uint16_t*,int32_t,void*) { return 0; }
extern "C" int32_t cuteafd_v41_fp8_reduce_splits(const float*,uint16_t*,int32_t,int32_t,int32_t,void*) { return 0; }
extern "C" int32_t cuteafd_v41_fp8_initialize_storage(void*,uint64_t,float*,void*) { return 0; }
int main() {
 static_assert(sizeof(cuteafd_v41_fp8_info_t)==56);
 static_assert(sizeof(cuteafd_v41_fp8_reduction_info_t)==20);
 cuteafd_v41_fp8_reduction_info_t recipe{};
 assert(cuteafd_v41_fp8_matrix_reduction_info(1,32,32,nullptr)==cudaErrorInvalidValue);
 assert(cuteafd_v41_fp8_matrix_reduction_info(80,32,32,&recipe)==cudaErrorInvalidValue);
 attribute_error=cudaErrorInvalidDevice;
 assert(cuteafd_v41_fp8_matrix_reduction_info(1,32,32,&recipe)==cudaErrorInvalidDevice);
 attribute_error=0;
 override_sms=-1;
 assert(cuteafd_v41_fp8_matrix_reduction_info(1,32,32,&recipe)==cudaErrorInvalidDevice);
 override_sms=0;
 void* h=nullptr;
 minor=1;
 assert(cuteafd_v41_fp8_matrix_initialize(1,32,32,&h)==cudaErrorInvalidDevice && h==nullptr);
 minor=0;
 for (int dev : {2,5}) {
  device=dev;
  override_sms=dev==5 ? 220 : 0;
  for (int k : {32,256}) {
   assert(cuteafd_v41_fp8_matrix_initialize(1,k,32,&h)==0);
   assert(handle(h)->device_sms==(dev==2 ? 170 : 220));
   cuteafd_v41_fp8_info_t info;
   assert(cuteafd_v41_fp8_matrix_info(1,k,32,&info)==0);
   assert(info.scratch_bytes==(k==32 && dev==5 ? 128 : 64));
   assert(cuteafd_v41_fp8_matrix_reduction_info(1,k,32,&recipe)==0);
   assert(recipe.abi_version==1 && recipe.capacity_rows==1 && recipe.expected_rows==1);
   assert(recipe.split_slices==(k==32 && dev==5 ? 4u : 1u) && recipe.all_rows==1);
   assert(cuteafd_v41_fp8_launch(h,reinterpret_cast<uint16_t*>(0x10000),
     reinterpret_cast<uint8_t*>(0x20000),reinterpret_cast<uint8_t*>(0x30000),
     reinterpret_cast<void*>(0x40000),info.scratch_bytes,reinterpret_cast<float*>(0x50000),
     reinterpret_cast<uint16_t*>(0x60000),1,nullptr)==0);
   assert(recorded_grid==(dev==2 ? 680 : 880));
   if (k==32) assert(recorded_plan==(dev==2 ? 170 : 188));
  }
  cuteafd_v41_fp8_info_t prefill_info{}, decode_info{};
  assert(cuteafd_v41_fp8_matrix_info(64,64,32,&prefill_info)==0 && prefill_info.scratch_bytes==64);
  assert(cuteafd_v41_fp8_decode_matrix_info(64,64,32,&decode_info)==0 && decode_info.scratch_bytes==192);
  assert(cuteafd_v41_fp8_matrix_reduction_info(64,64,32,&recipe)==0 && recipe.split_slices==1 && recipe.expected_rows==64 && recipe.all_rows==0);
  assert(cuteafd_v41_fp8_decode_matrix_reduction_info(64,64,32,&recipe)==0 && recipe.split_slices==4 && recipe.expected_rows==16 && recipe.all_rows==1);
  void* dh=nullptr;
  assert(cuteafd_v41_fp8_decode_matrix_initialize(64,64,32,&dh)==0 && handle(dh)->decode_only==1);
  assert(cuteafd_v41_fp8_decode_matrix_reduction_info(1,256,32,&recipe)==0 && recipe.split_slices==1);
 }
 device=2;
 assert(cuteafd_v41_fp8_launch(h,reinterpret_cast<uint16_t*>(0x10000),
   reinterpret_cast<uint8_t*>(0x20000),reinterpret_cast<uint8_t*>(0x30000),
   reinterpret_cast<void*>(0x40000),64,reinterpret_cast<float*>(0x50000),
   reinterpret_cast<uint16_t*>(0x60000),1,nullptr)==cudaErrorInvalidDevice);
}
"""

EXPERT_HEADER = r"""
#pragma once
#define CUTEAFD_V41_SMS 188
#define CUTEAFD_V41_CC_MINOR 0
#define CUTEAFD_V41_GROUP_ROWS(capacity, rows) ((capacity)==80 ? ((rows)>0 && (rows)<=8 ? 1u : 16u) : ((capacity)==1 ? 16u : 0u))
#define CUTEAFD_V41_VARIANTS \
 {{2,0,1,5120,2304,2304,3,1,64,1,1,1,1,188,1},init,load,expert_launch,{}}, \
 {{2,0,1,5120,2304,2304,3,80,64,80,80,80,80,188,1},init,load,expert_launch,{}}
"""

INPUT_QUANT_HEADER = r"""
#pragma once
static const uint32_t cuteafd_v41_input_quant_grids[] = {1000};
#define _mlir_cuteafd_v41_expert_input_quant_cuda_init ::init
#define _mlir_cuteafd_v41_expert_input_quant_cuda_load_to_device ::load
#define CUTEAFD_V41_INPUT_QUANT_ENTRY quant
"""

EXPERT_MAIN = r"""
#include <cassert>
#include "SOURCE"
extern "C" int32_t cuteafd_initialize_scratch_storage_async(void*,uint64_t,uint64_t,uint64_t,uint32_t,void*) { return 0; }
int main() {
 uint32_t group=999;
 attribute_error=101;
 assert(cuteafd_v41_expert_group_rows(1,0,&group)==0 && group==16);
 assert(cuteafd_v41_expert_group_rows(1,1,&group)==0 && group==16);
 assert(cuteafd_v41_expert_group_rows(80,0,&group)==0 && group==16);
 for (int rows : {1,8}) assert(cuteafd_v41_expert_group_rows(80,rows,&group)==0 && group==1);
 for (int rows : {9,80}) assert(cuteafd_v41_expert_group_rows(80,rows,&group)==0 && group==16);
 for (int rows : {-1,81}) assert(cuteafd_v41_expert_group_rows(80,rows,&group)==cudaErrorInvalidValue);
 assert(cuteafd_v41_expert_group_rows(16,0,&group)==cudaErrorInvalidValue);
 assert(cuteafd_v41_expert_group_rows(80,0,nullptr)==cudaErrorInvalidValue);
 attribute_error=0;
 void* h=nullptr;
 minor=1;
 assert(cuteafd_v41_expert_initialize(1,&h)==cudaErrorInvalidDevice && h==nullptr);
 assert(cuteafd_v41_expert_input_quant_initialize(&h)==cudaErrorInvalidDevice && h==nullptr);
 minor=0;
 assert(cuteafd_v41_expert_initialize(1,&h)==0);
 const int live_sms=device==2 ? 170 : 188;
 assert(by_handle(h)->device_sms==live_sms && by_handle(h)->info.scratch_bytes==64);
 cuteafd_expert_launch_t args{};
 for (auto& p : args.tensors) p=reinterpret_cast<void*>(0x10000);
 args.num_tokens=1; args.scatter_rows=3; args.max_rows=1;
 args.rows_padded=1; args.max_tasks=1; args.max_phys_tiles=1;
 for (int cap : {188,170,94,1}) {
  args.max_active_clusters=cap;
  assert(cuteafd_v41_expert_launch(h,&args)==0);
  assert(recorded_cap==std::min(cap,live_sms));
 }
 device=device==2 ? 5 : 2;
 assert(cuteafd_v41_expert_launch(h,&args)==cudaErrorInvalidDevice);
 for (int dev : {2,5}) {
  device=dev;
  override_sms=dev==5 ? 220 : 0;
  assert(cuteafd_v41_expert_input_quant_initialize(&h)==0);
  assert(cuteafd_v41_expert_input_quantize_async(h,reinterpret_cast<uint16_t*>(0x10000),
    reinterpret_cast<uint8_t*>(0x20000),1,nullptr)==0);
  assert(recorded_grid==(dev==2 ? 680 : 880));
 }
 device=2;
 assert(cuteafd_v41_expert_input_quantize_async(h,reinterpret_cast<uint16_t*>(0x10000),
   reinterpret_cast<uint8_t*>(0x20000),1,nullptr)==cudaErrorInvalidDevice);
}
"""


def test_fused_diagnostic_load_fails_before_cuda_initialization_on_sm170():
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("native bridge qualification needs a C++ compiler")
    subprocess.run(["python3", str(ROOT / "scripts/build/assert-build-filesystem.py"), str(BUILD_ROOT)], check=True)
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD_ROOT) as temp:
        directory = Path(temp)
        (directory / "cuda_runtime.h").write_text(CUDA)
        (directory / "dsv4_programs.h").write_text(r'''
#pragma once
#include "cuda_runtime.h"
inline int initializes=0;
inline void counted_init(void** args) { ++initializes; init(args); }
inline int recorded_sms=0;
inline void runtime_launch(void** args, int count) {
 assert(count==5); recorded_sms=*static_cast<int32_t*>(args[2]);
 *static_cast<int32_t*>(args[4])=0;
}
#define CUTEAFD_DSV4_CC_MINOR 0
#define CUTEAFD_DSV4_PROGRAMS \
 {"flash",counted_init,load,noop,1,"i",188}, \
 {"pro",counted_init,load,noop,1,"i",188}, \
 {"glm",counted_init,load,noop,1,"i",188}, \
 {"glmf",counted_init,load,noop,1,"i",188}, \
 {"m16",counted_init,load,noop,1,"i",11}, \
 {"ordinary",counted_init,load,noop,1,"i",0}, \
 {"dual",counted_init,load,plan170,1,"i",0,counted_init,load,plan188}, \
 {"runtime",counted_init,load,runtime_launch,1,"is",0}, \
 {"dense_trellis_k6_trellis_glmf_shared_gate_up_tp2_mul1_k8_fused_live",counted_init,load,noop,1,"i",0}, \
 {"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",counted_init,load,noop,1,"i",0}, \
 {"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",counted_init,load,noop,1,"i",0}
''')
        (directory / "main.cc").write_text(r'''
#include <cassert>
#include <initializer_list>
#include "SOURCE"
int main() {
 static_assert(CUTEAFD_DSV4_PROGRAM_NAME_MAX == 128);
 static_assert(sizeof(cuteafd_dsv4_program_info_t::name) == 128);
 for (uint32_t i=0; i<4; ++i) {
  assert(cuteafd_dsv4_program_load(i)==CUTEAFD_DSV4_ERROR_INSUFFICIENT_RESIDENT_SMS);
  assert(initializes==0 && !programs[i].library && !programs[i].loaded[2]);
  void* pointers[]={reinterpret_cast<void*>(0x10000)}; uint64_t scalars[]={1};
  assert(cuteafd_dsv4_program_launch(i,pointers,scalars,nullptr)==cudaErrorInvalidResourceHandle);
 }
 attribute_error=999;
 assert(cuteafd_dsv4_program_load(0)==999 && initializes==0);
 attribute_error=0; override_sms=188;
 for (uint32_t i=0; i<4; ++i) {
  assert(cuteafd_dsv4_program_load(i)==0);
  assert(cuteafd_dsv4_program_load(i)==0);
 }
 assert(initializes==4);
 override_sms=170;
 assert(cuteafd_dsv4_program_load(0)==CUTEAFD_DSV4_ERROR_INSUFFICIENT_RESIDENT_SMS);
 assert(cuteafd_dsv4_program_load(4)==0 && cuteafd_dsv4_program_load(5)==0);
 void* pointers[]={reinterpret_cast<void*>(0x10000)}; uint64_t scalars[]={1};
 for (int dev : {2,5}) {
  device=dev; override_sms=dev==2 ? 170 : 188;
  assert(cuteafd_dsv4_program_load(6)==0);
  assert(cuteafd_dsv4_program_load(6)==0);
  assert(programs[6].loaded[dev]==(dev==2 ? 1 : 2));
  assert(cuteafd_dsv4_program_launch(6,pointers,scalars,nullptr)==0);
  assert(recorded_plan==(dev==2 ? 170 : 188));
 }
 cuteafd_dsv4_program_info_t info{};
 assert(cuteafd_dsv4_program_info(7,&info)==0);
 assert(info.scalars==1 && std::strcmp(info.scalar_kinds,"i")==0);
 assert(cuteafd_dsv4_program_info(8,&info)==0);
 assert(std::strcmp(info.name,"dense_trellis_k6_trellis_glmf_shared_gate_up_tp2_mul1_k8_fused_live")==0);
 assert(cuteafd_dsv4_program_info(9,&info)==0);
 assert(std::strlen(info.name)==127 && info.name[0]=='a' && info.name[126]=='a');
 assert(cuteafd_dsv4_program_info(10,&info)==cudaErrorInvalidValue);
 for (int dev : {2,5}) {
  device=dev; override_sms=dev==2 ? 170 : 188;
  assert(cuteafd_dsv4_program_load(7)==0);
  attribute_error=999;
  assert(cuteafd_dsv4_program_launch(7,pointers,scalars,nullptr)==0);
  assert(recorded_sms==(dev==2 ? 170 : 188));
  attribute_error=0;
 }
 attribute_error=999;
 assert(cuteafd_dsv4_program_load(6)==999);
 attribute_error=0;
 override_sms=0; minor=1;
 assert(cuteafd_dsv4_program_load(5)==cudaErrorNoKernelImageForDevice);
}
'''.replace("SOURCE", str(ROOT / "native/shared/src/dsv4_programs.cc")))
        subprocess.run([compiler, "-std=c++17", "-pthread", "-I", str(directory),
                        "-I", str(ROOT / "native/shared/include"),
                        str(directory / "main.cc"), "-o", str(directory / "test")],
                       check=True, timeout=750)
        subprocess.run([str(directory / "test")], check=True, timeout=30)


def test_runtime_sms_absent_and_false_generate_identical_native_abi(monkeypatch):
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    spec = importlib.util.spec_from_file_location(
        "runtime_sms_test_export", ROOT / "python/tools/aot/export_b12x_dsv4_aot.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    scalars = [("rows", "int32"), ("width", "int64")]
    old = exporter.native_scalar_abi("old", {}, scalars)
    assert old == exporter.native_scalar_abi("new", {"runtime_sm_count": False}, scalars)
    assert old == ("il", scalars)
    hidden = scalars + [("device_sm_count", "int32")]
    assert exporter.native_scalar_abi("runtime", {"runtime_sm_count": True}, hidden) == ("ils", scalars)
    for invalid in ([], scalars, hidden + [("extra", "int32")], hidden + hidden[-1:]):
        with pytest.raises(ValueError, match="last int32 scalar"):
            exporter.native_scalar_abi("bad", {"runtime_sm_count": True}, invalid)
    for invalid in (None, 0, 1, "false"):
        with pytest.raises(ValueError, match="must be a boolean"):
            exporter.native_scalar_abi("bad", {"runtime_sm_count": invalid}, scalars)


@pytest.mark.parametrize("options,message", [
    (dict(bits=(3, 4, 5)), "export requires two distinct K2..K6 decoder tiers"),
    # Compact warp specialization is a measured Spark prefill cell, so the
    # remaining rejection is a contract the kernel cannot run (8-row blocks).
    (dict(warp_specialized=True, route_block=8),
     "warp-specialized prefill requires a disjoint two-tier export"),
])
def test_compact_exl3_export_rejects_unsupported_contract_before_cuda(
        monkeypatch, tmp_path, options, message):
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    spec = importlib.util.spec_from_file_location(
        "compact_test_exl3_export", ROOT / "python/tools/aot/export_b12x_exl3_aot.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    kwargs = dict(bits=(3, 4), routing="packed", compact_weights=True)
    kwargs.update(options)
    with pytest.raises(ValueError, match=message):
        exporter.export(tmp_path, 384, 256, 16, **kwargs)


@pytest.mark.parametrize("bits", [(2, 3, 4), (2, 3, 4, 5), (4, 5, 6)])
def test_exl3_export_refuses_multitier_before_cuda(monkeypatch, tmp_path, bits):
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    spec = importlib.util.spec_from_file_location(
        "multitier_test_exl3_export", ROOT / "python/tools/aot/export_b12x_exl3_aot.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    with pytest.raises(ValueError, match="requires two distinct K2..K6 decoder tiers"):
        exporter.export(tmp_path, 384, 256, 16, bits=bits, routing="packed")


@pytest.mark.parametrize("bits,options", [
    ((3, 4), {}), ((4, 5), {}), ((4, 6), {"compact_weights": True}),
    ((4, 6), {"warp_specialized": True, "wire_input": True}),
    ((4, 6), {"warp_specialized": True, "row_addresses": True, "output_dtype": "bf16"}),
])
def test_exl3_fitq_export_requires_k4_k6_resident_bf16_input_before_cuda(monkeypatch, tmp_path, bits, options):
    from types import SimpleNamespace

    checked = []
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace(
        REVISION="qual", require_routed_fitq=lambda: checked.append(True)))
    spec = importlib.util.spec_from_file_location(
        "fitq_test_exl3_export", ROOT / "python/tools/aot/export_b12x_exl3_aot.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    with pytest.raises(ValueError, match="FITQ routed experts export K4/K6 tiers"):
        exporter.export(tmp_path, 2048, 288, 8192 if options.get("row_addresses") else 16, bits=bits,
                        routing="packed", codebook="fitq", **options)
    assert checked == [True]


def test_exl3_export_validates_and_threads_codebook_while_keeping_mcg_manifest_identical(
        monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace(
        REVISION="qual", export_target=lambda props: "SM120"))
    spec = importlib.util.spec_from_file_location(
        "codebook_test_exl3_export", ROOT / "python/tools/aot/export_b12x_exl3_aot.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    with pytest.raises(ValueError, match="EXL3 codebook must be mcg, mul1 or fitq"):
        exporter.export(tmp_path / "bad", 384, 256, 16, bits=(3, 4), routing="direct", codebook="3inst")

    observed = []

    class Compiled:
        def export_to_c(self, directory, label, symbol):
            path = Path(directory)
            (path / f"{label}.o").write_bytes(b"object")
            (path / f"{label}.h").write_text(f"static inline int32_t cute_dsl_{label}_wrapper(void *input) {{")

    class Lut:
        def __init__(self, payload: bytes):
            self.payload = payload
        def contiguous(self): return self
        def view(self, dtype): return self
        def cpu(self): return self
        def numpy(self): return self
        def tobytes(self): return self.payload

    def compile_kernel(**kwargs):
        observed.append(kwargs)
        lut = b"mcg-lut" if kwargs["trellis_codebook"] == "mcg" else b"mul1-lut"
        return SimpleNamespace(compiled=Compiled(), topk_sum=SimpleNamespace(compiled=Compiled()),
                               trellis_lut=Lut(lut), blocks_per_sm=1, shared_memory_bytes=0)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        int32="int32", uint8="uint8", device=lambda *a: "meta",
        cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(
            major=12, minor=0, multi_processor_count=170, shared_memory_per_block_optin=101376))))
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.kernels.w4a16.host", SimpleNamespace(
        route_pack_capacity=lambda *a, **k: (0, 128)))
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.kernels.w4a16.mixed_trellis", SimpleNamespace(
        EXL3_AOT_MAX_SMS={(12, 0): 188}, compile_mixed_trellis=compile_kernel,
        make_mixed_trellis_buffers=lambda *a, **k: SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe._impl", SimpleNamespace(
        _projection_mixed_direct_topk_routes=lambda *a, **k: True,
        _projection_mixed_tile_config=lambda *a, **k: (64, 128, 64, 128)))
    monkeypatch.setattr(exporter, "fields", lambda _: ())
    monkeypatch.setattr(exporter, "write_bridge", lambda output, manifest: None)

    mcg_meta = exporter.export(tmp_path / "mcg", 384, 256, 1, bits=(3, 4), routing="direct",
                               compile_only=True)
    mul1_meta = exporter.export(tmp_path / "mul1", 384, 256, 1, bits=(3, 4), routing="direct",
                                compile_only=True, codebook="mul1")
    assert observed[0]["trellis_codebook"] == "mcg"
    assert observed[1]["trellis_codebook"] == "mul1"
    assert "codebook" not in mcg_meta
    assert mul1_meta["codebook"] == "mul1"
    assert (tmp_path / "mcg" / "trellis_lut.bin").read_bytes() == b"mcg-lut"
    assert (tmp_path / "mul1" / "trellis_lut.bin").read_bytes() == b"mul1-lut"


@pytest.mark.parametrize("bits,compact", [((3, 4), True), ((3, 4), False)])
def test_exl3_export_forwards_pure_l2_schedule_before_cuda(monkeypatch, tmp_path, bits, compact):
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    spec = importlib.util.spec_from_file_location(
        "schedule_test_exl3_export", ROOT / "python/tools/aot/export_b12x_exl3_aot.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    observed = []

    class Compiled(Exception):
        pass

    def compile_kernel(**kwargs):
        observed.append(kwargs)
        raise Compiled

    modules = {
        "torch": dict(int32="int32", cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(
            major=12, minor=0, multi_processor_count=170, shared_memory_per_block_optin=101376))),
        "b12x.moe._shared.kernels.w4a16.host": dict(route_pack_capacity=lambda *a, **k: (0, 128)),
        "b12x.moe._shared.kernels.w4a16.mixed_trellis": dict(
            EXL3_AOT_MAX_SMS={(12, 0): 188}, compile_mixed_trellis=compile_kernel,
            make_mixed_trellis_buffers=None),
        "b12x.moe.fused_moe._impl": dict(_projection_mixed_direct_topk_routes=lambda *a, **k: False,
            _projection_mixed_tile_config=lambda *a, **k: (64, 128, 64, 128)),
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    schedule = "l2=2,pf1=0,pf2=0,pdl=1"
    with pytest.raises(Compiled):
        exporter.export(tmp_path, 384, 256, 16, bits=bits, routing="packed",
                        compact_weights=compact, decode_schedule=schedule)
    assert observed[0]["decode_schedule"] == schedule
    if compact:
        assert observed[0]["compact_weights"] is True


@pytest.mark.parametrize('options', [dict(warp_specialized=False), dict(capacity=4096),
                                  dict(output_dtype='fp32'), dict(compact_weights=True),
                                  dict(routing='direct')])
def test_exl3_segments_refuse_invalid_contract_before_cuda(monkeypatch, tmp_path, options):
    monkeypatch.setitem(sys.modules, '_pinned_sparkinfer', ModuleType('_pinned_sparkinfer'))
    spec = importlib.util.spec_from_file_location(
        'segment_test_exl3_export', ROOT / 'python/tools/aot/export_b12x_exl3_aot.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    kwargs = dict(intermediate=512, experts=256, capacity=8192, bits=(4, 5),
                  routing='packed', warp_specialized=True, row_addresses=True, route_block=64)
    kwargs.update(options)
    with pytest.raises(ValueError, match='row addresses require'):
        exporter.export(tmp_path, **kwargs)


@pytest.mark.parametrize('wire', [False, True])
def test_exl3_segments_manifest_uses_fork_formula_without_allocating(monkeypatch, tmp_path, wire):
    import ast
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, '_pinned_sparkinfer', SimpleNamespace(
        REVISION='qual', export_target=lambda props: 'SM121'))
    spec = importlib.util.spec_from_file_location(
        'segment_manifest_export', ROOT / 'python/tools/aot/export_b12x_exl3_aot.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    # Execute the pure helpers from the pinned fork, not a duplicate sizing rule.
    tree = ast.parse((ROOT / 'third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16/host.py').read_text())
    names = {'max_packed_route_slots', 'route_pack_capacity', 'route_pack_numel_capacity',
             'route_pack_token_capacity', 'exl3_ws_segment_scratch_regions', 'exl3_ws_segment_scratch_bytes'}
    helpers = ModuleType('b12x.moe._shared.kernels.w4a16.host')
    exec(compile(ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                                 and node.name in names], type_ignores=[]), '<fork-host>', 'exec'), helpers.__dict__)
    monkeypatch.setitem(sys.modules, helpers.__name__, helpers)
    observed = []

    class Compiled:
        def export_to_c(self, directory, label, symbol):
            path = Path(directory)
            (path / f'{label}.o').write_bytes(b'object')
            (path / f'{label}.h').write_text(f'static inline int32_t cute_dsl_{label}_wrapper(void *input) {{')

    class Lut:
        def contiguous(self): return self
        def view(self, dtype): return self
        def cpu(self): return self
        def numpy(self): return self
        def tobytes(self): return b'lut'

    def compile_kernel(**kwargs):
        observed.append(kwargs)
        return SimpleNamespace(compiled=Compiled(), topk_sum=SimpleNamespace(compiled=Compiled()),
                               trellis_lut=Lut(), blocks_per_sm=1, shared_memory_bytes=0)

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(int32='int32', uint8='uint8',
        cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(
            major=12, minor=1, multi_processor_count=48, shared_memory_per_block_optin=101376))))
    monkeypatch.setitem(sys.modules, 'b12x.moe._shared.kernels.w4a16.mixed_trellis', SimpleNamespace(
        EXL3_AOT_MAX_SMS={(12, 1): 48}, compile_mixed_trellis=compile_kernel,
        make_mixed_trellis_buffers=lambda *a, **k: pytest.fail('segment export allocated CUDA buffers')))
    monkeypatch.setitem(sys.modules, 'b12x.moe.fused_moe._impl', SimpleNamespace(
        _projection_mixed_direct_topk_routes=lambda *a, **k: False,
        _projection_mixed_tile_config=lambda *a, **k: (64, 256, 64, 256)))

    def routes(output, *args):
        output.mkdir()
        (output / 'v41_exl3_routes.json').write_text('{}')
        return dict(buffers={name: dict(bytes=0) for name in (
            'packed_route_indices', 'block_expert_ids', 'packed_route_count', 'expert_offsets', 'expert_counts')})

    monkeypatch.setitem(sys.modules, 'export_b12x_exl3_routes_aot', SimpleNamespace(export=routes))
    def bridge(output, manifest):
        manifest['objects'][0]['pointer_slots'] = ['rotation_input_ptr', 'rotation_gate', 'rotation_up', 'fc2']
        manifest['objects'][1]['pointer_slots'] = ['fc2_ptr', 'output_ptr']
    monkeypatch.setattr(exporter, 'write_bridge', bridge)
    meta = exporter.export(tmp_path, 512, 256, 8192, (4, 5), 'packed', 8,
                           hidden=6144, warp_specialized=True, wire_input=wire,
                           row_addresses=True, route_block=64)
    assert observed[0]['row_addresses'] is True
    assert observed[0].get('input_format', 'bf16') == meta['input_format'] == ('e4m3_k32' if wire else 'bf16')
    assert meta['row_addresses'] and meta['output_dtype'] == 'bf16'
    geometry = dict(meta['segment_geometry'])
    assert geometry.pop('workspace_sms') == geometry['sms'] == 48
    expected = helpers.exl3_ws_segment_scratch_regions(**geometry)
    assert {r['name']: r['bytes'] for r in meta['segment_scratch_regions']} == expected
    total = helpers.exl3_ws_segment_scratch_bytes(**geometry)
    assert total == meta['segment_scratch_bytes'] == meta['unique_execution_buffer_bytes']
    offset = 0
    for region in meta['segment_scratch_regions']:
        assert region['offset'] == offset == meta['buffers'][region['name']]['arena_offset']
        assert region['aligned_bytes'] % 256 == 0
        offset += region['aligned_bytes']
    for name in ('input', 'output'):
        assert meta['buffers'][name]['dtype'] == 'torch.int64'
        assert meta['buffers'][name]['shape'] == [8192]
    assert meta['buffers']['input']['external'] and not meta['buffers']['input']['arena']
    assert meta['buffers']['output']['arena']
    for alias in ('rotation_up', 'fc2'):
        assert meta['buffers'][alias]['allocation'] == 'rotation_gate'
        assert meta['buffers'][alias]['arena_offset'] == meta['buffers']['rotation_gate']['arena_offset']
    assert meta['requires_route_preparation'] and meta['route_preparation']
    assert meta['objects'][0]['pointer_bindings'] == ['input', 'rotation_gate', 'rotation_up', 'fc2']
    assert meta['objects'][1]['pointer_bindings'] == ['fc2', 'output']


@pytest.mark.parametrize("blocks", [1, 2])
@pytest.mark.parametrize("compact", [False, True])
def test_exl3_generated_bridge_uses_runtime_sms_and_propagates_errors(monkeypatch, blocks, compact):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("native bridge qualification needs a C++ compiler")
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    spec = importlib.util.spec_from_file_location(
        "sm_test_exl3_export", ROOT / "python/tools/aot/export_b12x_exl3_aot.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    subprocess.run(["python3", str(ROOT / "scripts/build/assert-build-filesystem.py"), str(BUILD_ROOT)], check=True)
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD_ROOT) as temp:
        directory = Path(temp)
        (directory / "cuda_runtime.h").write_text(CUDA)
        objects = []
        for role in ("core", "sum"):
            label = f"v41_exl3_{role}"
            (directory / f"{label}.h").write_text(f'''
#pragma once
#include "cuda_runtime.h"
struct cuteafd_{label}_Kernel_Module_t {{ cudaLibrary_t module; }};
inline void _mlir_cuteafd_{label}_cuda_init(void** args) {{
  struct Init {{ cudaLibrary_t** library; cudaError_t* status; }};
  auto* init = reinterpret_cast<Init*>(args);
  **init->library = reinterpret_cast<void*>(1); *init->status = 0;
}}
inline void _mlir_cuteafd_{label}_cuda_load_to_device(void**) {{}}
inline int wrapper_{role}(cuteafd_{label}_Kernel_Module_t*, void*, int32_t, int32_t grid, cudaStream_t) {{ recorded_grid=grid; return 0; }}
''')
            objects.append(dict(label=label, wrapper=f"wrapper_{role}", parameters=[
                f"cuteafd_{label}_Kernel_Module_t *module", "void *input",
                "int32_t active_m", "int32_t grid_x", "cudaStream_t stream"]))
        exporter.write_bridge(directory, dict(blocks_per_sm=blocks, sms=188, compute=[12, 0],
            capacity=16, hidden=128, intermediate=128, experts=4, top_k=2,
            bits=[3, 4], output_dtype="bf16", objects=objects,
            **(dict(descriptor_rows=7, native_info_version=3) if compact else {})))
        (directory / "main.cc").write_text(r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include "v41_exl3_bridge.cc"
int main() {
 uint32_t info[16]{};
 assert(cuteafd_exl3_info(info,16)==0 && info[0]==VERSION && info[6]==2);
 for (int dev : {2,5}) {
  device=dev; void* handle=nullptr;
  assert(cuteafd_exl3_create(&handle)==0);
  void* pointers[]={reinterpret_cast<void*>(0x10000)};
  for (int requested : {1,94,170,188,376}) {
   int32_t scalars[]={16,requested};
   const int expected=std::min(requested,(dev==2 ? 170 : 188)*BLOCKS);
   assert(cuteafd_exl3_core(handle,pointers,scalars,nullptr)==0);
   assert(recorded_grid==expected && scalars[1]==requested);
   assert(cuteafd_exl3_sum(handle,pointers,scalars,nullptr)==0);
   assert(recorded_grid==expected);
  }
  device=dev==2 ? 5 : 2;
  int32_t scalars[]={1,1};
  assert(cuteafd_exl3_core(handle,pointers,scalars,nullptr)==cudaErrorInvalidDevice);
  cuteafd_exl3_destroy(handle);
 }
 void* handle=reinterpret_cast<void*>(1);
 attribute_error=999;
 assert(cuteafd_exl3_create(&handle)==999 && handle==nullptr);
 attribute_error=0; override_sms=189;
 assert(cuteafd_exl3_create(&handle)==cudaErrorInvalidDevice && handle==nullptr);
 override_sms=0; minor=1;
 assert(cuteafd_exl3_create(&handle)==cudaErrorInvalidDevice && handle==nullptr);
}
'''.replace("BLOCKS", str(blocks)).replace("VERSION", str(3 if compact else 2)))
        subprocess.run([compiler, "-std=c++17", "-pthread", "-I", str(directory),
                        str(directory / "main.cc"), "-o", str(directory / "test")],
                       check=True, timeout=750)
        subprocess.run([str(directory / "test")], check=True, timeout=30)


@pytest.mark.parametrize("family", ["fp8", "expert"])
@pytest.mark.parametrize("device", [2, 5])
def test_capability_only_admission_and_live_launch_caps(family, device):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("native bridge qualification needs a C++ compiler")
    subprocess.run(["python3", str(ROOT / "scripts/build/assert-build-filesystem.py"), str(BUILD_ROOT)], check=True)
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD_ROOT) as temp:
        directory = Path(temp)
        (directory / "cuda_runtime.h").write_text(CUDA)
        if family == "fp8":
            (directory / "v41_fp8_variants.h").write_text(FP8_HEADER)
            source = ROOT / "native/families/deepseek_v41/src/v41_fp8.cc"
            main = FP8_MAIN
        else:
            (directory / "v41_expert_variants.h").write_text(EXPERT_HEADER)
            (directory / "v41_input_quant_dispatch.h").write_text(INPUT_QUANT_HEADER)
            source = ROOT / "native/shared/src/v41_experts.cc"
            main = EXPERT_MAIN
        main = main.replace("int main() {", f"int main() {{ device={device};")
        (directory / "main.cc").write_text(main.replace("SOURCE", str(source)))
        # A single small translation unit in a private temp dir: no build.lock, so a
        # long compile elsewhere can't time this test out.
        subprocess.run([compiler, "-std=c++17", "-pthread", "-I", str(directory),
                        "-I", str(ROOT / "native/shared/include"),
                        "-I", str(ROOT / "native/families/deepseek_v41/include"),
                        str(directory / "main.cc"), "-o", str(directory / "test")],
                       check=True, timeout=750)
        subprocess.run([str(directory / "test")], check=True, timeout=30)
