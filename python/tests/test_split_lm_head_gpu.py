"""Opt-in GPU check: two halves of a FITQ 2.0 K6 vocabulary head write the whole head's logits bit for bit and join to
its greedy tokens and statuses (#1127)."""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
VOCAB, HALF, ROWS = 262144, 131072, 64
CTA_LIMIT = 188 * 4


@pytest.fixture(scope="module")
def torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("needs an SM120 or SM121 card")
    sys.path.insert(0, str(ROOT / "python/tools/lib"))
    import _pinned_sparkinfer  # noqa: F401
    return torch


def build_native(directory, arch):
    """The selection kernels on their own, for one card architecture such as `sm_120`."""
    # The rest of the library that the two files name. The headers declare both, so nvcc checks the signatures.
    stubs = directory / "stubs.cu"
    stubs.write_text("""
#include "common.h"
#include "cuteafd_native.h"
void cuteafd_set_last_error_message(const char*) {}
cuteafd_status_t cuteafd_cuda_linear_bf16_f32_cublas_async(const uint16_t*, const uint16_t*, float*, size_t, size_t,
                                                           size_t, void*) {
  return CUTEAFD_STATUS_INTERNAL_ERROR;
}
""")
    library = directory / "libselection.so"
    subprocess.run(["nvcc", "-shared", "-Xcompiler", "-fPIC", "-std=c++17", "-O2", f"-arch={arch}",
                    f"-I{ROOT / 'native/shared/include'}", f"-I{ROOT / 'native/shared/cuda'}", str(stubs),
                    *(str(ROOT / "native/shared/cuda" / name) for name in ("token_io.cu", "sampling.cu")),
                    "-o", str(library)], check=True)
    library = C.CDLL(str(library))
    pointer, size = C.c_void_p, C.c_size_t
    for name, arguments in {
        "cuteafd_cuda_logits_argmax_checked_f32_async": [pointer, pointer, pointer, size, size, pointer],
        "cuteafd_cuda_logits_greedy_f32_async": [pointer, size, size, size, pointer, pointer, pointer, pointer],
        "cuteafd_cuda_greedy_join_f32_async": [pointer] * 4 + [size, size] + [pointer] * 3,
    }.items():
        function = getattr(library, name)
        function.argtypes, function.restype = arguments, C.c_int32
    return library


@pytest.fixture(scope="module")
def native(torch, tmp_path_factory):
    if shutil.which("nvcc") is None:
        pytest.skip("needs nvcc")
    return build_native(tmp_path_factory.mktemp("native"), "sm_%d%d" % torch.cuda.get_device_capability())


def programs(torch, name):
    """The whole and the half head's shipped K6 programs with their transforms, by (kind, outputs)."""
    sys.path.insert(0, str(ROOT / "python/tools/aot"))
    import export_b12x_dense_trellis_k6_aot as export
    shapes = [shape for shape in export.NEMOCHONK_SHAPES if shape[0] in (name, f"{name}_tp2")]
    assert [shape[2] for shape in shapes] == [VOCAB, HALF]
    built = {}
    for label, kind, params, build in export.programs_for_shapes(shapes, input_dtype="bf16", families=("nemochonk",)):
        if kind == "trellis_linear" and params["codebook"] == "fitq_q4k6":
            built[kind, params["output_features"]] = build()
        elif kind == "trellis_input" and params.get("fitq2_order"):
            built[kind, None] = build()
        elif kind == "trellis_output":
            assert params["output_dtype"] == "f32", label
            built[kind, params["features"]] = build()
    assert len(built) == 5, sorted(map(str, built))
    return shapes[0][1], built


@pytest.mark.parametrize("name", ["nemochonk_nano_lm_head", "nemochonk_flash_lm_head"])
def test_half_heads_write_the_whole_heads_bits_and_join_to_its_tokens(torch, native, name):
    width, built = programs(torch, name)
    torch.manual_seed(1127)
    cuda = dict(device="cuda")
    tiles = torch.randint(0, 256, (width * VOCAB * 6 // 8,), dtype=torch.uint8, **cuda)
    row_scale = torch.empty(VOCAB, dtype=torch.float32, **cuda).uniform_(0.25, 4.0)
    signs = lambda n: (torch.randint(0, 2, (n,), **cuda) * 2 - 1).to(torch.float16)
    suh, svh = signs(width), signs(VOCAB)
    hidden = torch.randn((ROWS, width), **cuda).bfloat16()
    rotated = torch.empty((ROWS, width), dtype=torch.bfloat16, **cuda)
    table = torch.tensor([rotated.data_ptr()], dtype=torch.int64, **cuda)
    scales = torch.ones(width // 128, dtype=torch.float16, **cuda)

    def project(rows, start, outputs):
        """One head pass over tokens `start..start + outputs`, whose tiles, row scales and signs are contiguous."""
        first, count = start * width * 6 // 8, outputs * width * 6 // 8
        payload = torch.cat([tiles[first:first + count], row_scale[start:start + outputs].view(torch.uint8)])
        partial = torch.empty(rows * -(-width // 1024) * outputs, dtype=torch.float32, **cuda)
        summed = torch.empty(rows * outputs, dtype=torch.float32, **cuda)
        logits = torch.empty((rows, outputs), dtype=torch.float32, **cuda)
        built["trellis_input", None].launch(hidden, suh, rotated, scales, scalars=(rows, CTA_LIMIT))
        built["trellis_linear", outputs].launch(table, payload, scales, partial, summed, scalars=(rows, 0, CTA_LIMIT))
        built["trellis_output", outputs].launch(summed, svh[start:start + outputs], logits, scalars=(rows, CTA_LIMIT))
        return logits

    for rows in [*range(1, 18), 24, 31, 32, 33, 48, 63, 64]:
        whole = project(rows, 0, VOCAB)
        assert whole.isfinite().all() and whole.std() > 0
        halves = [project(rows, start, HALF) for start in (0, HALF)]
        joined = torch.cat(halves, dim=1)
        assert torch.equal(joined.view(torch.int32), whole.view(torch.int32)), f"{rows} rows differ"
        assert torch.equal(join(torch, native, halves), greedy(torch, native, whole)), rows


def launch(torch, function, *arguments):
    values = [a.data_ptr() if torch.is_tensor(a) else a for a in arguments]
    assert function(*values, torch.cuda.current_stream().cuda_stream) == 0


def greedy(torch, native, logits):
    rows, vocab = logits.shape
    ids, logprob, status = (torch.empty(rows, dtype=t, device="cuda") for t in (torch.int32, torch.float32, torch.int32))
    launch(torch, native.cuteafd_cuda_logits_greedy_f32_async, logits, rows, vocab, vocab, ids, logprob, status)
    return torch.stack([ids, status])


def join(torch, native, halves):
    rows, split = halves[0].shape
    parts = []
    for half in halves:
        ids, scores = (torch.empty(rows, dtype=t, device="cuda") for t in (torch.int32, torch.float32))
        launch(torch, native.cuteafd_cuda_logits_argmax_checked_f32_async, half, ids, scores, rows, split)
        parts += [ids, scores]
    ids, status = (torch.empty(rows, dtype=torch.int32, device="cuda") for _ in range(2))
    launch(torch, native.cuteafd_cuda_greedy_join_f32_async, *parts, rows, split, ids, status)
    return torch.stack([ids, status])


def test_join_keeps_the_whole_rows_tie_and_status_rules(torch, native):
    inf, nan = float("inf"), float("nan")
    cases = [  # (token, logit) over a background of -8
        [], [(5, 1.0)], [(HALF + 5, 1.0)], [(HALF - 1, 2.0), (HALF, 2.0)], [(9, 2.0), (HALF, 2.0), (VOCAB - 1, 2.0)],
        [(HALF + 3, 2.0), (VOCAB - 1, 2.0)], [(7, 1.0), (HALF + 7, 1.5)], [(7, -0.0), (HALF + 7, 0.0)],
        [(7, 0.0), (HALF + 7, -0.0)], [(3, nan)], [(HALF + 3, nan)], [(3, inf)], [(HALF + 3, inf), (4, 1.0)],
        [(3, -inf), (HALF + 1, 1.0)], [(HALF + 3, -inf), (1, 1.0)],
    ]
    whole = torch.full((len(cases), VOCAB), -8.0, device="cuda")
    for row, case in enumerate(cases):
        for token, logit in case:
            whole[row, token] = logit
    halves = [whole[:, :HALF].contiguous(), whole[:, HALF:].contiguous()]
    expected, joined = greedy(torch, native, whole).cpu(), join(torch, native, halves).cpu()
    assert torch.equal(joined[1], expected[1]) and set(expected[1].tolist()) == {0, 1}
    finite = expected[1] == 0  # The others are never selections; a drafter may still embed them.
    assert torch.equal(joined[0][finite], expected[0][finite]) and (0 <= joined[0]).all() and (joined[0] < VOCAB).all()
