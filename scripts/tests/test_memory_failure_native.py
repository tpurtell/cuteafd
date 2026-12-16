"""Focused CPU regression for CUDA graph capture failure cleanup and error clearing before TP2 eager retry."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_graph_capture_failure_clears_last_error_before_peer_eager_retry(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    native = (ROOT / "native/shared/src/cuteafd_native.cc").read_text()
    # Compile the production entry points against a CPU runtime which retains
    # recoverable errors exactly until cudaGetLastError consumes them.
    entry_points = native.split('extern "C" cuteafd_status_t cuteafd_cuda_graph_begin_capture(', 1)[1]
    entry_points = 'extern "C" cuteafd_status_t cuteafd_cuda_graph_begin_capture(' + entry_points.split(
        'extern "C" cuteafd_status_t cuteafd_cuda_graph_launch(', 1)[0]
    begin = entry_points.index("#if CUTEAFD_NATIVE_ENABLE_CUDA\nnamespace {\nstruct GraphHandle")
    end = entry_points.index('extern "C" cuteafd_status_t cuteafd_cuda_graph_end_capture_retained(', begin)
    entry_points = entry_points[:begin] + entry_points[end:]
    signature = "cuteafd_status_t fail_cuda(cuteafd_status_t status, const char* action, cudaError_t err) {"
    fail_cuda = signature + native.split(signature, 1)[1].split("\n}\n", 1)[0] + "\n}\n"
    diagnostics = (ROOT / "native/shared/include/cuteafd_graph_diagnostics.h").read_text()
    clear_error = diagnostics.split("inline cudaError_t diagnostic_cuda", 1)[1].split("using GraphEdgesQuery", 1)[0]
    source = tmp_path / "graph_capture_failure.cc"
    source.write_text(r'''
#include "cuteafd_native.h"
#include <cassert>
#include <string>
#define CUTEAFD_NATIVE_ENABLE_CUDA 1
#define CUTEAFD_CHECK_MEMORY(api, domain, call, bytes, known, handle) (call)
using cudaError_t = int;
using cudaStream_t = void*;
using cudaGraph_t = void*;
using cudaGraphExec_t = void*;
constexpr int cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaErrorStreamCaptureInvalidated = 901;
constexpr int cudaErrorIllegalAddress = 700, cudaStreamCaptureModeThreadLocal = 1;
static int last_error = 0, sticky_error = 0, injected = 0, point = 0, live_graphs = 0, live_execs = 0;
static size_t graph_nodes = 3;
static int instantiate_calls = 0;
static bool active = false, partial_exec = false, census = false;
static std::string message;
int cudaGetLastError() { int status = sticky_error ? sticky_error : last_error; last_error = 0; return status; }
int outcome(int at) {
  const int status = sticky_error ? sticky_error : (point == at ? injected : 0);
  if (status) last_error = status; // Successful CUDA calls do not consume a previous error.
  return status;
}
int cudaStreamBeginCapture(void*, int) { int status = outcome(1); if (!status) active = true; return status; }
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone, cudaStreamCaptureStatusActive };
int cudaStreamIsCapturing(void*, cudaStreamCaptureStatus* status) {
  *status = active ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
  return outcome(7);
}
const char* cudaGetErrorString(int error) { static std::string text; text = std::to_string(error); return text.c_str(); }
int cudaStreamEndCapture(void*, void** graph) {
  assert(active); active = false;
  const int status = outcome(2);
  if (!status) { *graph = reinterpret_cast<void*>(0x1000); ++live_graphs; }
  return status;
}
int cudaGraphInstantiate(void** exec, void*, int) {
  ++instantiate_calls;
  const int status = outcome(3);
  if (!status || partial_exec) { *exec = reinterpret_cast<void*>(0x2000); ++live_execs; }
  return status;
}
int cudaGraphUpload(void*, void*) { return outcome(6); }
int cudaGraphDestroy(void*) { assert(live_graphs > 0); --live_graphs; return outcome(4); }
int cudaGraphExecDestroy(void*) { assert(live_execs > 0); --live_execs; return outcome(5); }
int cudaGraphGetNodes(void*, void**, size_t* nodes) { *nodes = graph_nodes; return 0; }
static cuteafd_status_t end_capture_retained(void*, cuteafd_cuda_graph_capture_info_t*, bool);
int cudaMemGetInfo(size_t* free, size_t* total) { *free = 1 << 20; *total = 2 << 20; return 0; }
bool graph_census_enabled() { return census; }
void record_graph_census(void*, void*, int, size_t, int, size_t) {}
cuteafd_status_t ok() { message.clear(); return CUTEAFD_STATUS_OK; }
cuteafd_status_t fail(cuteafd_status_t status, const std::string& text) { message = text; return status; }
''' + fail_cuda + r'''
cuteafd_status_t fill_cuda_graph_capture_info(void* graph, void* exec, cuteafd_cuda_graph_capture_info_t* out) {
  out->graph = graph; out->graph_exec = exec; out->node_count = 3; return ok();
}
namespace cuteafd {
''' + "inline cudaError_t diagnostic_cuda" + clear_error + r'''
int inspect_graph_topology(void*, size_t* count, size_t* width, int* spans) {
  *count = 3; *width = 1; *spans = 1; return 0;
}
}
''' + entry_points + r'''
int peer_wait_abortable() { return cudaGetLastError(); }
int main() {
  void* stream = reinterpret_cast<void*>(0x3000);
  // A rejected recording must never reach instantiate, even under the census.
  for (bool with_census : {false, true}) for (size_t count : {0u, 1u, 2u}) {
    census = with_census;
    graph_nodes = count;
    for (int wrapper : {0, 1, 2}) {
      assert(cuteafd_cuda_graph_begin_capture(stream) == CUTEAFD_STATUS_OK);
      void* exec = nullptr; size_t nodes = 99, width = 99; int spans = 99;
      cuteafd_cuda_graph_capture_info_t info{};
      const int before = instantiate_calls;
      const auto status = wrapper == 0 ? cuteafd_cuda_graph_end_capture(stream, &exec)
        : wrapper == 1 ? cuteafd_cuda_graph_end_capture_topology(stream, &exec, &nodes, &width, &spans)
        : cuteafd_cuda_graph_end_capture_retained(stream, &info);
      assert(status == CUTEAFD_STATUS_GRAPH_TOO_SMALL && instantiate_calls == before);
      assert(!active && live_graphs == 0 && live_execs == 0 && exec == nullptr);
      if (wrapper == 1) assert(nodes == count && width == 0 && spans == 0);
      if (wrapper == 2) assert(info.node_count == count && !info.graph && !info.graph_exec);
      assert(peer_wait_abortable() == 0);
    }
    assert(cuteafd_cuda_graph_begin_capture(stream) == CUTEAFD_STATUS_OK);
    void* exec = nullptr;
    const int before = instantiate_calls;
    assert(cuteafd_cuda_graph_end_capture_for_test(stream, &exec) == CUTEAFD_STATUS_OK);
    assert(instantiate_calls == before + 1 && live_graphs == 0 && live_execs == 1);
    assert(cudaGraphExecDestroy(exec) == 0 && peer_wait_abortable() == 0);
  }
  graph_nodes = 3;
  for (bool with_census : {false, true}) {
    census = with_census;
    // Both ranks share this host thread's last-error slot. A valid eager wait
    // after either rank's failed instantiate must not poison the TP2 submission.
    for (int failing_rank : {0, 1}) {
      int captures[2] = {}, eager[2] = {}, cancelled[2] = {};
      for (int rank : {0, 1}) {
        point = rank == failing_rank ? 3 : 0; injected = cudaErrorMemoryAllocation;
        assert(cuteafd_cuda_graph_begin_capture(stream) == CUTEAFD_STATUS_OK);
        void* exec = nullptr; size_t nodes = 0, width = 0; int spans = 0;
        const auto status = cuteafd_cuda_graph_end_capture_topology(stream, &exec, &nodes, &width, &spans);
        assert(!active && live_graphs == 0);
        if (status != CUTEAFD_STATUS_OK) {
          assert(message == "cudaGraphInstantiate failed; lower GPU_MEMORY_CAP or increase GPU_RESERVE to leave graph headroom: 2" && exec == nullptr);
          ++cancelled[rank]; ++eager[rank];
        } else {
          assert(nodes == 3 && width == 1 && spans == 1);
          ++captures[rank]; assert(cudaGraphExecDestroy(exec) == 0);
        }
        assert(peer_wait_abortable() == 0 && live_execs == 0);
      }
      assert(cancelled[failing_rank] == 1 && eager[failing_rank] == 1);
      assert(captures[1 - failing_rank] == 1); // Never rerun the peer's queued work.
      assert(peer_wait_abortable() == 0); // A subsequent submission remains usable.
    }
  }
  census = false;
  // All three end-capture APIs share recovery, including partially returned execs.
  for (int wrapper : {0, 1, 2}) for (int failure : {2, 3, 4, 6}) {
    point = failure; injected = failure == 2 ? cudaErrorStreamCaptureInvalidated : cudaErrorMemoryAllocation;
    partial_exec = true;
    assert(cuteafd_cuda_graph_begin_capture(stream) == CUTEAFD_STATUS_OK);
    void* exec = nullptr; size_t nodes = 0, width = 0; int spans = 0;
    cuteafd_cuda_graph_capture_info_t info{};
    const auto status = wrapper == 0 ? cuteafd_cuda_graph_end_capture(stream, &exec)
      : wrapper == 1 ? cuteafd_cuda_graph_end_capture_topology(stream, &exec, &nodes, &width, &spans)
      : cuteafd_cuda_graph_end_capture_retained(stream, &info);
    // The retained API transfers its source graph, so it has no destroy boundary.
    if (wrapper == 2 && failure == 4) {
      assert(status == CUTEAFD_STATUS_OK);
      cudaGraphDestroy(info.graph); cudaGraphExecDestroy(info.graph_exec); cudaGetLastError();
    } else {
      const auto expected = failure == 2 ? CUTEAFD_STATUS_INTERNAL_ERROR : CUTEAFD_STATUS_ALLOCATION_FAILED;
      assert(status == expected && exec == nullptr && info.graph == nullptr);
    }
    assert(!active && live_graphs == 0 && live_execs == 0 && peer_wait_abortable() == 0);
  }
  point = 1; injected = cudaErrorMemoryAllocation;
  assert(cuteafd_cuda_graph_begin_capture(stream) == CUTEAFD_STATUS_ALLOCATION_FAILED);
  assert(!active && message == "cudaStreamBeginCapture failed: 2" && peer_wait_abortable() == 0);
  // Running eagerly after a failed capture needs a stream that records no more and no old error.
  point = 0; last_error = cudaErrorMemoryAllocation;
  int stopped = 0;
  assert(cuteafd_cuda_graph_capture_stopped(stream, &stopped) == CUTEAFD_STATUS_OK);
  assert(stopped == 1 && peer_wait_abortable() == 0);
  active = true;
  assert(cuteafd_cuda_graph_capture_stopped(stream, &stopped) == CUTEAFD_STATUS_OK && stopped == 0);
  active = false; point = 7; injected = cudaErrorIllegalAddress; stopped = 1;
  assert(cuteafd_cuda_graph_capture_stopped(stream, &stopped) == CUTEAFD_STATUS_INTERNAL_ERROR);
  assert(stopped == 0 && peer_wait_abortable() == 0);
  // Clearing a recoverable error slot cannot erase a genuine sticky GPU fault.
  point = 0;
  assert(cuteafd_cuda_graph_begin_capture(stream) == CUTEAFD_STATUS_OK);
  sticky_error = cudaErrorIllegalAddress;
  cuteafd_cuda_graph_capture_info_t info{};
  assert(cuteafd_cuda_graph_end_capture_retained(stream, &info) == CUTEAFD_STATUS_INTERNAL_ERROR);
  assert(!active && peer_wait_abortable() == cudaErrorIllegalAddress);
}
''')
    executable = tmp_path / "graph_capture_failure"
    built = subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-I", str(ROOT / "native/shared/include"), str(source), "-o", str(executable)],
                           capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    ran = subprocess.run([str(executable)], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
