#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
using B = __nv_bfloat16;
constexpr int MaxMembers = 16, Width = 7, Hidden = 4096, K = 256, Vocab = 201216;
constexpr int Threads = 256, Warps = Threads / 32, Tile = 128;
struct Choice { int32_t id; float score; };
static_assert(sizeof(Choice) == 8);

__host__ __device__ constexpr Choice none() { return {-1, 0.f}; }
__host__ __device__ constexpr Choice invalid() { return {-2, 0.f}; }
__host__ __device__ constexpr Choice best(Choice a, Choice b) {
    if (a.id == -2 || b.id == -2) return invalid();
    if (a.id < 0) return b;
    if (b.id < 0) return a;
    return (a.score > b.score || (a.score == b.score && a.id < b.id)) ? a : b;
}
static_assert(best({100607, 1.f}, {100608, 1.f}).id == 100607);
static_assert(best({100608, -0.f}, {100607, 0.f}).id == 100607);
static_assert(best({100607, -2.f}, {100608, -1.f}).id == 100608);
static_assert(best(none(), {0, -1.f}).id == 0 && best({0, 1.f}, invalid()).id == -2);

__device__ Choice reduce_warp(Choice a) {
    for (int offset = 16; offset; offset /= 2) {
        const int id = __shfl_down_sync(0xffffffff, a.id, offset);
        const float score = __shfl_down_sync(0xffffffff, a.score, offset);
        a = best(a, {id, score});
    }
    return a;
}
__device__ float sum_warp(float x) {
    for (int offset = 16; offset; offset /= 2)
        x = __fadd_rn(x, __shfl_down_sync(0xffffffff, x, offset));
    return x;
}
// Match the E2 multimax pointwise FP32 rounding after adding the Markov score.
__device__ float multimax(float x, const B* ranges, const B* ts) {
    float out = x;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float d = __fsub_rn(__bfloat162float(ranges[i]), x);
        d = fmaxf(0.f, (i & 1) ? -d : d);
        if (i >= 2) d = __fmul_rn(d, d);
        out = __fadd_rn(out, __fmul_rn(__bfloat162float(ts[i]), d));
    }
    return out;
}
__global__ void select_tiles(const float* logits, const B* lookup, const B* w2, const B* ranges,
                             const B* ts, const int32_t* ids, Choice* tiles, int pos, int shard, int first) {
    const int m = blockIdx.y, tile = blockIdx.x, prev = ids[m * (Width + 1) + pos];
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    Choice* dst = tiles + m * gridDim.x + tile;
    if (prev < 0 || prev >= Vocab) {
        if (t == 0) *dst = prev == -1 ? none() : invalid();
        return;
    }
    const B* me = lookup + uint64_t(prev) * K;
    const float* base = logits + uint64_t(m * Width + pos) * shard;
    __shared__ Choice partial[Warps];
    Choice choice = none();
    for (int j = tile * Tile + warp; j < (tile + 1) * Tile && j < shard; j += Warps) {
        float dot = 0.f;
        for (int k = lane; k < K; k += 32)
            dot = __fmaf_rn(__bfloat162float(w2[uint64_t(j) * K + k]), __bfloat162float(me[k]), dot);
        dot = sum_warp(dot);
        if (lane == 0) {
            const float score = multimax(__fadd_rn(base[j], dot), ranges, ts);
            choice = best(choice, isfinite(score) ? Choice{first + j, score} : invalid());
        }
    }
    if (lane == 0) partial[warp] = choice;
    __syncthreads();
    if (warp == 0) {
        choice = reduce_warp(lane < Warps ? partial[lane] : none());
        if (lane == 0) *dst = choice;
    }
}
__global__ void select_shard(const Choice* tiles, Choice* out, int count) {
    const int m = blockIdx.x, t = threadIdx.x;
    __shared__ Choice shared[Warps];
    Choice c = none();
    for (int i = t; i < count; i += Threads) c = best(c, tiles[m * count + i]);
    c = reduce_warp(c);
    if (t % 32 == 0) shared[t / 32] = c;
    __syncthreads();
    if (t < 32) {
        c = reduce_warp(t < Warps ? shared[t] : none());
        if (t == 0) out[m] = c;
    }
}
__device__ Choice checked(Choice c, int first, int last) {
    if (c.id == -1) return none();
    return c.id >= first && c.id < last && isfinite(c.score) ? c : invalid();
}
__global__ void seed(const int32_t* anchors, int32_t* ids) {
    const int index = threadIdx.x, pos = index % (Width + 1);
    const int token = anchors[index / (Width + 1)];
    ids[index] = pos ? -1 : (token >= -1 && token < Vocab ? token : -2);
}
__global__ void advance(const Choice* local, const Choice* peer, int32_t* ids, int pos) {
    const int m = threadIdx.x, prev = ids[m * (Width + 1) + pos];
    Choice c = checked(local[m], 0, peer ? Vocab / 2 : Vocab);
    if (peer) {
        Choice b = checked(peer[m], Vocab / 2, Vocab);
        c = (c.id == -1) != (b.id == -1) ? invalid() : best(c, b);
    }
    ids[m * (Width + 1) + pos + 1] = prev == -1 && c.id == -1 ? -1
        : (prev >= 0 && prev < Vocab && c.id >= 0 ? c.id : -2);
}
__global__ void confidence(const B* hidden, const B* lookup, const B* weight, const int32_t* ids,
                           float* output, int pos) {
    const int m = blockIdx.x, t = threadIdx.x, prev = ids[m * (Width + 1) + pos];
    const int row = m * Width + pos;
    if (prev < 0 || prev >= Vocab) {
        if (t == 0) output[row] = prev == -1 ? 0.f : CUDART_NAN_F;
        return;
    }
    __shared__ float partial[Warps];
    float acc = 0.f;
    for (int k = t; k < Hidden + K; k += Threads) {
        const B x = k < Hidden ? hidden[uint64_t(row) * Hidden + k] : lookup[uint64_t(prev) * K + k - Hidden];
        acc = __fmaf_rn(__bfloat162float(x), __bfloat162float(weight[k]), acc);
    }
    acc = sum_warp(acc);
    if (t % 32 == 0) partial[t / 32] = acc;
    __syncthreads();
    if (t < 32) {
        acc = sum_warp(t < Warps ? partial[t] : 0.f);
        if (t == 0) output[row] = 1.f / (1.f + expf(-acc));
    }
}
}

// The public ABI uses opaque choice-buffer pointers, matching the Rust
// bindings. Choice is private to this translation unit: exposing it in an
// extern-C signature makes nvcc emit a local symbol instead of a dynamic ABI.
extern "C" int32_t cuteafd_ernie55_draft_select(const float* base, const B* lookup, const B* w2,
        const B* ranges, const B* ts, const int32_t* ids, void* tiles_raw, void* out_raw,
        int members, int pos, int shard, int first, void* stream) {
    auto* tiles = static_cast<Choice*>(tiles_raw);
    auto* out = static_cast<Choice*>(out_raw);
    if (!base || !lookup || !w2 || !ranges || !ts || !ids || !tiles || !out ||
        members < 1 || members > MaxMembers || pos < 0 || pos >= Width ||
        !((shard == Vocab && first == 0) || (shard == Vocab / 2 && (first == 0 || first == shard))))
        return cudaErrorInvalidValue;
    const int count = (shard + Tile - 1) / Tile;
    auto s = static_cast<cudaStream_t>(stream);
    select_tiles<<<dim3(count, members), Threads, 0, s>>>(base, lookup, w2, ranges, ts, ids, tiles, pos, shard, first);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    select_shard<<<members, Threads, 0, s>>>(tiles, out, count);
    return cudaGetLastError();
}
extern "C" int32_t cuteafd_ernie55_draft_seed(const int32_t* anchors, int32_t* ids, int members, void* stream) {
    if (!anchors || !ids || members < 1 || members > MaxMembers) return cudaErrorInvalidValue;
    seed<<<1, members * (Width + 1), 0, static_cast<cudaStream_t>(stream)>>>(anchors, ids);
    return cudaGetLastError();
}
extern "C" int32_t cuteafd_ernie55_draft_advance(const void* local_raw, const void* peer_raw,
        int32_t* ids, int members, int pos, void* stream) {
    const auto* local = static_cast<const Choice*>(local_raw);
    const auto* peer = static_cast<const Choice*>(peer_raw);
    if (!local || !ids || members < 1 || members > MaxMembers || pos < 0 || pos >= Width) return cudaErrorInvalidValue;
    advance<<<1, members, 0, static_cast<cudaStream_t>(stream)>>>(local, peer, ids, pos);
    return cudaGetLastError();
}
extern "C" int32_t cuteafd_ernie55_draft_confidence(const B* hidden, const B* lookup, const B* weight,
        const int32_t* ids, float* output, int members, int pos, void* stream) {
    if (!hidden || !lookup || !weight || !ids || !output ||
        members < 1 || members > MaxMembers || pos < 0 || pos >= Width) return cudaErrorInvalidValue;
    confidence<<<members, Threads, 0, static_cast<cudaStream_t>(stream)>>>(hidden, lookup, weight, ids, output, pos);
    return cudaGetLastError();
}
