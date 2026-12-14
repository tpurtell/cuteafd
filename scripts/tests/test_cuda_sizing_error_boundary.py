"""CPU mock of optional CUDA sizing boundaries; no CUDA runtime/hardware."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _function(source, signature):
    start = source.index(signature)
    return source[start:source.index("\n}", start) + 2]


def test_cuda_optional_sizing_return_and_fallback(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    native = ROOT / "native/shared/cuda"
    peer = (native / "peer_exchange.cu").read_text()
    l2 = (native / "l2_prefetch.cu").read_text()
    source = tmp_path / "sizing_status.cc"
    source.write_text(r'''
#include <algorithm>
#include <cassert>
#include <stdint.h>
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaDevAttrMultiProcessorCount = 1, cudaDevAttrL2CacheSize = 2;
static int failed_at, pending, clears, attribute_calls, sms, l2_bytes;
int cudaGetLastError() {
    ++clears;
    int saved = pending;
    pending = cudaSuccess;
    return saved;
}
int cudaGetDevice(int* out) {
    *out = 3;
    if (failed_at == 1) { pending = 17; return 17; }
    return cudaSuccess;
}
int cudaDeviceGetAttribute(int* out, int attr, int device) {
    assert(device == 3);
    ++attribute_calls;
    *out = attr == cudaDevAttrMultiProcessorCount ? sms : l2_bytes;
    if (failed_at == 2) { pending = 18; return 18; }
    return cudaSuccess;
}
namespace peer_sizing {
''' + _function(peer, "cudaError_t sizing_status(") + "\n" +
        _function(peer, "unsigned staging_blocks(") + r'''
}
namespace l2_sizing {
''' + _function(l2, "cudaError_t sizing_status(") + r'''
}
using l2_sizing::sizing_status;
''' + _function(l2, 'extern "C" int64_t cuteafd_l2_cache_bytes(') + "\n" +
        _function(l2, 'extern "C" int32_t cuteafd_sm_count(') + r'''
void setup(int at) {
    failed_at = at; pending = 99; clears = 0; attribute_calls = 0;
}
void expect_probe_failure(int at) {
    assert(attribute_calls == (at == 2 ? 1 : 0));
    assert(pending == cudaSuccess && clears == 1);
}
int main() {
    sms = 170; l2_bytes = 96 << 20;
    for (auto status : {peer_sizing::sizing_status, l2_sizing::sizing_status}) {
        setup(0);
        assert(status(cudaSuccess) == cudaSuccess && clears == 0 && pending == 99);
        // The explicit returned error remains primary, regardless of the saved slot.
        assert(status(17) == 17 && clears == 1 && pending == cudaSuccess);
    }
    for (int at : {1, 2}) {
        setup(at);
        assert(peer_sizing::staging_blocks(1ull << 20) == 8); // 64 SM fallback
        expect_probe_failure(at);
        setup(at);
        assert(peer_sizing::staging_blocks(1025) == 2);
        expect_probe_failure(at);
        setup(at);
        assert(cuteafd_sm_count() == 0);
        expect_probe_failure(at);
        setup(at);
        assert(cuteafd_l2_cache_bytes() == 0);
        expect_probe_failure(at);
    }
    for (int count : {0, -1, 48, 64, 170, 188}) {
        sms = count;
        setup(0);
        const unsigned cap = count <= 0 ? 8 : std::max(8, count / 8);
        assert(peer_sizing::staging_blocks(1ull << 20) == cap);
        assert(peer_sizing::staging_blocks(0) == 1);
        assert(peer_sizing::staging_blocks(1025) == 2);
        assert(cuteafd_sm_count() == count);
        assert(cuteafd_l2_cache_bytes() == l2_bytes);
        // Successful queries even with unusable values must not clear old state.
        assert(clears == 0 && pending == 99);
    }
}
''')
    binary = tmp_path / "sizing_status"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

    # Existing launch checks and host fallback/required sizing contracts.
    peer_copy = _function(peer, 'extern "C" int32_t cuteafd_sm_copy_regions(')
    prefetch = _function(l2, 'extern "C" int32_t cuteafd_l2_prefetch(')
    assert "copy_regions<<<staging_blocks(std::max<uint64_t>(total_units, 1)), 256" in peer_copy
    assert "return cudaGetLastError();" in peer_copy
    assert "l2_prefetch_kernel<<<blocks, 256" in prefetch
    assert "return cudaGetLastError();" in prefetch
    rust_path = "src/shared/l2_prefetch.rs"
    crates = ROOT / "rust/crates"
    ffi = (crates / "cuteafd-ffi" / rust_path).read_text()
    daemon = (crates / "cuteafd-daemon-shared" / rust_path).read_text()
    assert 'ensure!(n > 0, "multiprocessor count query failed")' in ffi
    assert "library.sm_count().unwrap_or(128)" in daemon
    assert 'ensure!(l2 > 0, "--l2-prefetch auto: the device reports no L2 size")' in daemon
