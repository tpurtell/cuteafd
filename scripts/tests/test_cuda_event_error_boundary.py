"""CPU mock checks of event wrapper boundaries, not CUDA runtime behavior."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "native/shared/src/cuteafd_native.cc"


def _function(source, signature):
    start = source.index(signature)
    return source[start:source.index("\n}", start) + 2]


def test_event_api_error_boundary(tmp_path, capfd):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    native = NATIVE.read_text()
    diagnostics = (ROOT / "native/shared/include/cuteafd_graph_diagnostics.h").read_text()
    helpers = "\n".join(_function(native, name) for name in (
        "cudaError_t consume_event_error(", "cuteafd_status_t fail_cuda_event(",
    ))
    wrappers = "\n".join(_function(native, f'extern "C" cuteafd_status_t cuteafd_cuda_event_{name}(')
                         for name in ("create", "create_blocking", "create_ordering", "destroy",
                                      "record", "record_external", "query", "synchronize", "elapsed_ms"))
    source = tmp_path / "event_boundary.cc"
    source.write_text(r'''
#include "cuteafd_native.h"
#include <cassert>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <cstdio>
#define CUTEAFD_NATIVE_ENABLE_CUDA 1
using cudaError_t = int;
using cudaEvent_t = void*;
using cudaStream_t = void*;
using cudaStreamCaptureStatus = int;
constexpr int cudaSuccess = 0, cudaErrorNotReady = 34;
constexpr int cudaEventDefault = 0, cudaEventDisableTiming = 2, cudaEventBlockingSync = 1;
constexpr int cudaEventRecordDefault = 0, cudaEventRecordExternal = 1;
constexpr int cudaStreamCaptureStatusNone = 0;
static int call_error, failed_at, pending_error, clears, notes, capture_mode, flags;
static std::string message;
static void* event = reinterpret_cast<void*>(1);
static void* stream = reinterpret_cast<void*>(2);

int outcome(int at) {
  int result = failed_at == at ? call_error : cudaSuccess;
  if (result != cudaSuccess && result != cudaErrorNotReady) pending_error = result;
  return result;
}
int cudaGetLastError() {
  ++clears;
  int previous = pending_error;
  pending_error = 0;
  return previous;
}
int cudaEventCreateWithFlags(void** out, unsigned) {
  int result = outcome(1); if (!result) *out = event; return result;
}
int cudaEventDestroy(void*) { return outcome(2); }
int cudaEventRecord(void*, void*) { return outcome(3); }
int cudaStreamIsCapturing(void*, int* out) { *out = capture_mode; return outcome(4); }
int cudaEventRecordWithFlags(void*, void*, unsigned f) { flags = f; return outcome(5); }
int cudaEventQuery(void*) { return outcome(6); }
int cudaEventSynchronize(void*) { return outcome(7); }
int cudaEventElapsedTime(float* out, void*, void*) {
  *out = 9.0f; // Even if the mock writes before failing, output must stay zero.
  return outcome(8);
}
void register_owned_event(void*) {}
void unregister_owned_event(void*) {}
void note_event_stream_record(void*, void*) { ++notes; }
cuteafd_status_t ok() { message.clear(); return CUTEAFD_STATUS_OK; }
cuteafd_status_t fail(cuteafd_status_t status, const char* action) { message = action; return status; }
cuteafd_status_t fail_cuda(cuteafd_status_t status, const char* action, int error) {
  message = std::string(action) + ": " + std::to_string(error); return status;
}
namespace cuteafd {
''' + _function(diagnostics, "inline cudaError_t diagnostic_cuda(") + r'''
}
''' + helpers + wrappers + r'''
struct CensusSpan {
  void* start = event, *end = event;
  int device = 0, replay = 0, arm = 0;
  uint64_t rows = 0, submitted_unix_ns = 0;
  std::string bank = "mock";
};
std::vector<std::unique_ptr<CensusSpan>> census_pending, census_free;
''' + _function(native, "void drain_census_spans(") + r'''
void setup(int point, int error) {
  failed_at = point; call_error = error; pending_error = 99; clears = 0; notes = 0;
}
void failed(cuteafd_status_t got, cuteafd_status_t expected, const char* action, int error) {
  assert(got == expected);
  assert(message == std::string(action) + ": " + std::to_string(error));
  assert(clears == 1 && pending_error == 0);
}
int main() {
  for (auto create : {cuteafd_cuda_event_create, cuteafd_cuda_event_create_blocking,
                      cuteafd_cuda_event_create_ordering}) {
    void* out = stream;
    setup(1, 17);
    assert(create(&out) == CUTEAFD_STATUS_CUDA_UNAVAILABLE);
    assert(out == nullptr && clears == 1 && pending_error == 0);
    setup(0, 0);
    assert(create(&out) == CUTEAFD_STATUS_OK && out == event);
    assert(create(nullptr) == CUTEAFD_STATUS_INVALID_ARGUMENT);
    assert(clears == 0 && pending_error == 99);
  }
  setup(2, 17);
  failed(cuteafd_cuda_event_destroy(event), CUTEAFD_STATUS_INTERNAL_ERROR, "cudaEventDestroy failed", 17);
  setup(3, 17);
  failed(cuteafd_cuda_event_record(event, stream), CUTEAFD_STATUS_INTERNAL_ERROR, "cudaEventRecord failed", 17);
  assert(notes == 0);
  for (int capturing : {0, 1}) {
    capture_mode = capturing;
    setup(4, 17); flags = -1;
    failed(cuteafd_cuda_event_record_external(event, stream), CUTEAFD_STATUS_INTERNAL_ERROR, "cudaStreamIsCapturing failed", 17);
    assert(notes == 0 && flags == -1);
    setup(5, 17);
    failed(cuteafd_cuda_event_record_external(event, stream), CUTEAFD_STATUS_INTERNAL_ERROR, "cudaEventRecordWithFlags failed", 17);
    assert(notes == 0 && flags == capturing);
    setup(0, 0);
    assert(cuteafd_cuda_event_record_external(event, stream) == CUTEAFD_STATUS_OK);
    assert(notes == 1 && flags == capturing && clears == 0 && pending_error == 99);
  }
  setup(0, 0);
  assert(cuteafd_cuda_event_record(event, stream) == CUTEAFD_STATUS_OK && notes == 1);
  assert(cuteafd_cuda_event_record(nullptr, stream) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_cuda_event_record_external(nullptr, stream) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_cuda_event_destroy(nullptr) == CUTEAFD_STATUS_OK);
  assert(clears == 0 && pending_error == 99);
  int32_t ready = 1;
  setup(6, cudaErrorNotReady);
  assert(cuteafd_cuda_event_query(event, &ready) == CUTEAFD_STATUS_OK && ready == 0);
  assert(clears == 0 && pending_error == 99);
  setup(6, 17);
  failed(cuteafd_cuda_event_query(event, &ready), CUTEAFD_STATUS_INTERNAL_ERROR, "cudaEventQuery failed", 17);
  assert(ready == 0);
  setup(7, 17);
  failed(cuteafd_cuda_event_synchronize(event), CUTEAFD_STATUS_CUDA_UNAVAILABLE, "cudaEventSynchronize failed", 17);
  float elapsed = -1;
  setup(8, 17);
  failed(cuteafd_cuda_event_elapsed_ms(event, event, &elapsed), CUTEAFD_STATUS_INTERNAL_ERROR, "cudaEventElapsedTime failed", 17);
  assert(elapsed == 0);
  setup(8, cudaErrorNotReady);
  assert(cuteafd_cuda_event_elapsed_ms(event, event, &elapsed) == CUTEAFD_STATUS_INTERNAL_ERROR);
  assert(elapsed == 0 && clears == 0 && pending_error == 99);
  setup(0, 0);
  assert(cuteafd_cuda_event_elapsed_ms(event, event, &elapsed) == CUTEAFD_STATUS_OK && elapsed == 9);
  assert(cuteafd_cuda_event_elapsed_ms(nullptr, event, &elapsed) == CUTEAFD_STATUS_INVALID_ARGUMENT && elapsed == 0);
  assert(cuteafd_cuda_event_elapsed_ms(event, event, nullptr) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_cuda_event_synchronize(nullptr) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_cuda_event_query(event, nullptr) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(cuteafd_cuda_event_query(event, &ready) == CUTEAFD_STATUS_OK && ready == 1);
  assert(cuteafd_cuda_event_synchronize(event) == CUTEAFD_STATUS_OK);
  assert(cuteafd_cuda_event_destroy(event) == CUTEAFD_STATUS_OK);
  assert(clears == 0 && pending_error == 99);
  // Census's pending result does not consume unrelated errors or retire a span.
  census_pending.push_back(std::make_unique<CensusSpan>());
  setup(6, cudaErrorNotReady);
  drain_census_spans(0);
  assert(census_pending.size() == 1 && clears == 0 && pending_error == 99);
  setup(6, 17);
  drain_census_spans(0);
  assert(census_pending.empty() && clears == 1 && pending_error == 0);
  census_pending.push_back(std::make_unique<CensusSpan>());
  setup(8, 17);
  drain_census_spans(0);
  assert(census_pending.empty() && clears == 1 && pending_error == 0);
  census_pending.push_back(std::make_unique<CensusSpan>());
  setup(8, cudaErrorNotReady);
  drain_census_spans(0);
  assert(census_pending.empty() && clears == 0 && pending_error == 99);
  census_pending.push_back(std::make_unique<CensusSpan>());
  setup(0, 0);
  drain_census_spans(0);
  assert(census_pending.empty() && clears == 0 && pending_error == 99);
}
''')
    binary = tmp_path / "event_boundary"
    subprocess.run([compiler, "-std=c++17", "-I", str(ROOT / "native/shared/include"),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
    census = [json.loads(line.split(" ", 1)[1]) for line in capfd.readouterr().err.splitlines()
              if line.startswith("CUTEAFD_GRAPH_CENSUS")]
    assert [(row["status"], row["device_us"]) for row in census] == [(17, 0), (17, 0), (34, 0), (0, 9000)]


def test_layer_clock_failed_timing_is_invalid(tmp_path):
    rustc = shutil.which("rustc")
    if not rustc:
        pytest.skip("Rust compiler unavailable")
    clock = ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/draft/clock.rs"
    source = tmp_path / "clock_mock.rs"
    source.write_text(r'''
extern crate self as anyhow;
extern crate self as cuteafd_ffi;
extern crate self as tracing;
use std::{cell::Cell, ffi::c_void};
pub type Result<T> = std::result::Result<T, &'static str>;
#[macro_export]
macro_rules! warn { (%$error:ident, $message:literal) => { let _ = $error; }; }
#[macro_export]
macro_rules! error { (%$error:ident, $message:literal) => { let _ = $error; }; }
#[derive(Default)]
pub struct NativeLibrary {
    record_fails: Cell<bool>, wait_fails: Cell<bool>, elapsed_fails: Cell<bool>,
    wait_calls: Cell<usize>,
}
impl NativeLibrary {
    pub fn cuda_event_create(&self) -> Result<*mut c_void> {
        Ok(Box::into_raw(Box::new(0u8)).cast())
    }
    pub unsafe fn cuda_event_destroy(&self, event: *mut c_void) -> Result<()> {
        drop(unsafe { Box::from_raw(event.cast::<u8>()) }); Ok(())
    }
    pub unsafe fn cuda_event_record(&self, _: *mut c_void, _: *mut c_void) -> Result<()> {
        if self.record_fails.get() { Err("record") } else { Ok(()) }
    }
    pub unsafe fn cuda_event_synchronize(&self, _: *mut c_void) -> Result<()> {
        self.wait_calls.set(self.wait_calls.get() + 1);
        if self.wait_fails.get() { Err("wait") } else { Ok(()) }
    }
    pub unsafe fn cuda_event_elapsed_ms(&self, _: *mut c_void, _: *mut c_void) -> Result<f32> {
        if self.elapsed_fails.get() { Err("elapsed") } else { Ok(1.0) }
    }
}
''' + f'#[path = {json.dumps(str(clock))}]\n' + r'''
mod clock;
#[test]
fn failure_invalidates_prior_marks_and_does_not_fall_back_across_owner_cut() {
    let library = NativeLibrary::default();
    let mut clock = clock::LayerClock::new(&library, 3).unwrap();
    let stream = std::ptr::null_mut(); // Mock only; no CUDA.
    unsafe {
        assert!(clock.mark(0, stream, false));
        assert!(clock.mark(1, stream, true));
        assert_eq!(clock.layer_us(1), Some(1000.0));
        library.wait_fails.set(true);
        assert!(!clock.mark(1, stream, true));
        assert_eq!(clock.layer_us(1), None);
        assert!(clock.mark(1, stream, false)); // No optional wait was requested.
        library.record_fails.set(true);
        let calls = library.wait_calls.get();
        assert!(!clock.mark(1, stream, true));
        assert_eq!(library.wait_calls.get(), calls);
        assert_eq!(clock.layer_us(1), None);
        library.record_fails.set(false);
        assert!(clock.mark(1, stream, false));
        assert!(clock.mark_entry(1, stream, false));
        assert!(clock.since_entry(1).is_some());
        assert!(!clock.mark_entry(1, stream, true));
        assert_eq!(clock.since_entry(1), None);
        assert_eq!(clock.layer_us(1), None);
        library.record_fails.set(true);
        assert!(!clock.mark_entry(1, stream, false));
        assert_eq!(clock.layer_us(1), None);
        library.record_fails.set(false);
        assert!(clock.mark_entry(1, stream, false));
        library.elapsed_fails.set(true);
        assert_eq!(clock.layer_us(1), None);
        assert_eq!(clock.between(0, 1), None);
        clock.reset();
        assert_eq!(clock.read(), vec![None; 3]);
    }
}
''')
    binary = tmp_path / "clock_mock"
    subprocess.run([rustc, "--edition=2021", "--test", str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
