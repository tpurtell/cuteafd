#include "launch.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cute/tensor.hpp>
#include <float.h>
#include <math_constants.h>

using u32 = uint32_t;
using u8 = uint8_t;
using bf = __nv_bfloat16;
constexpr float d2 = 1.f / 32.f;

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ const Span &span(const Wave &w, int &r) {
    if (r < w.spans[0].rows)
        return w.spans[0];
    r -= w.spans[0].rows;
    return w.spans[1];
}

// E2M1 RNE. Adjacent codes alternate even and odd at each midpoint.
__device__ u32 nibble(float x) {
    float a = fabsf(x);
    u32 code = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) +
               (a > 5.f);
    return code | ((__float_as_uint(x) >> 28) & 8);
}

__device__ void quant(const float (&x)[16], float d, u8 *q, u8 *s, Status *status) {
    float m = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        m = fmaxf(m, fabsf(x[i]));
    __nv_fp8_e4m3 scale(fminf(448.f, (m / d) / 6.f));
    *s = scale.__x;
    float f = float(scale);
    if (m > 0 && !f)
        atomicAdd(&status->tiny, 1u);
    uint64_t v = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        v |= uint64_t(f ? nibble((x[i] / d) / f) : 0) << (i * 4);
    *reinterpret_cast<uint64_t *>(q) = v;
}

__device__ bool better(float a, int i, float b, int j) { return a > b || (a == b && i < j); }

extern "C" __global__ void route(const Args a) {
    const int h = blockIdx.y, r = blockIdx.x, t = threadIdx.x, l = t % 32;
    auto &w = a.wave;
    auto &s = a.tmp;
    const Head &weight = w.weights[h];
    int local = r;
    auto &src = span(w, local);
    auto x = reinterpret_cast<const bf *>(src.input) + (local * w.heads + h) * 512;
    const int i = h * w.rows + r;
    __shared__ float row[512], score[256], rank[256];
    __shared__ int winner[256], selected[8];
    row[t] = float(x[t]);
    row[t + 256] = float(x[t + 256]);
    if (!isfinite(row[t]) || !isfinite(row[t + 256]))
        atomicOr(&s.status->error, 1u);
    __syncthreads();
    if (t < 32) {
        float v[16], m = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            v[j] = row[l * 16 + j];
            m = fmaxf(m, fabsf(v[j]));
        }
        for (int d = 16; d; d >>= 1)
            m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
        float outer = fmaxf(m / 2688.f, FLT_MIN);
        if (!l)
            s.outer[i] = outer;
        quant(v, outer, s.aq + 256 * i + l * 8, s.as + 32 * i + l, s.status);
    }
    for (int e = t / 32; e < 256; e += 8) {
        float dot = 0.f;
#pragma unroll
        for (int k = l; k < 512; k += 32)
            dot = fmaf(row[k], weight.router[e * 512 + k], dot);
        for (int d = 16; d; d >>= 1)
            dot += __shfl_down_sync(~0u, dot, d);
        if (!l) {
            score[e] = sigmoid(dot);
            rank[e] = score[e] + weight.bias[e];
            if (!isfinite(dot) || !isfinite(rank[e]))
                atomicOr(&s.status->error, 2u);
        }
    }
    __syncthreads();
    for (int k = 0; k < 8; ++k) {
        winner[t] = t;
        __syncthreads();
        for (int d = 128; d; d >>= 1) {
            if (t < d) {
                int p = winner[t], q = winner[t + d];
                if (better(rank[q], q, rank[p], p))
                    winner[t] = q;
            }
            __syncthreads();
        }
        if (!t) {
            selected[k] = winner[0];
            rank[winner[0]] = -CUDART_INF_F;
        }
        __syncthreads();
    }
    if (!t) {
        float sum = 0;
        for (int k = 0; k < 8; ++k)
            sum += score[selected[k]];
        for (int k = 0; k < 8; ++k) {
            for (int j = k; j && selected[j] < selected[j - 1]; --j) {
                int v = selected[j];
                selected[j] = selected[j - 1];
                selected[j - 1] = v;
            }
        }
        for (int k = 0; k < 8; ++k) {
            int e = selected[k];
            s.indices[8 * i + k] = e;
            s.prob[8 * i + k] = 5.16f * (score[e] / fmaxf(sum, 1.e-12f));
            atomicOr(s.bits + (h * 256 + e) * s.groups + r / 32, 1u << (r % 32));
        }
    }
}

// Bitsets give a stable, bounded rank within each 32-row stripe even if all
// tokens hit exactly the same eight experts. Scan only populated tasks.
extern "C" __global__ void scan(const Args a) {
    auto &s = a.tmp;
    const int h = blockIdx.x, e = threadIdx.x, i = h * 256 + e;
    __shared__ u32 rows[256], tiles[256];
    u32 count = 0;
    for (u32 g = 0; g < s.groups; ++g) {
        u32 j = i * s.groups + g;
        s.offset[j] = count;
        count += __popc(s.bits[j]);
    }
    rows[e] = count;
    tiles[e] = (count + 63) / 64;
    __syncthreads();
    for (int d = 1; d < 256; d *= 2) {
        u32 x = e < d ? 0 : rows[e - d], y = e < d ? 0 : tiles[e - d];
        __syncthreads();
        rows[e] += x;
        tiles[e] += y;
        __syncthreads();
    }
    if (rows[255] != a.wave.rows * 8 || tiles[255] > s.limit) {
        if (!e)
            atomicOr(&s.status->error, 4u);
        return;
    }
    if (!e)
        s.status->tasks[h] = tiles[255];
    u32 base = h * a.wave.rows * 8 + rows[e] - count;
    s.base[i] = base;
    u32 next = h * s.limit + (e ? tiles[e - 1] : 0);
    for (u32 p = 0; p < count; p += 64)
        s.tasks[next++] = {u32(e), base + p, min(64u, count - p)};
}

extern "C" __global__ void scatter(const Args a) {
    auto &s = a.tmp;
    const int h = blockIdx.y, p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= a.wave.rows * 8 || !s.status->tasks[h])
        return;
    int r = p / 8, i = h * a.wave.rows * 8 + p;
    int e = h * 256 + s.indices[i], stripe = e * s.groups + r / 32;
    u32 slot = s.base[e] + s.offset[stripe] + __popc(s.bits[stripe] & ((1u << (r % 32)) - 1u));
    s.inverse[i] = slot;
    s.source[slot] = h * a.wave.rows + r;
}

struct Acc {
    float d[4];
};

// Lane mapping follows b12x/_lib/intrinsics.py nvfp4_mma_m16n8k64_f32_e2m1.
__device__ __forceinline__ void mma(Acc &d, const u32 *a, const u32 *b, u32 sa, u32 sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
                 "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "%10, {%12,%12}, %11, {%12,%12};"
                 : "+f"(d.d[0]), "+f"(d.d[1]), "+f"(d.d[2]), "+f"(d.d[3])
                 : "r"(a[0]), "r"(a[64]), "r"(a[4]), "r"(a[68]), "r"(b[0]), "r"(b[4]), "r"(sa),
                   "r"(sb), "h"(uint16_t(0)));
}

struct alignas(16) Stage {
    u32 a[64 * 8], b[256 * 8], sa[64], sb[256];
};
union Tile {
    Stage stages[2];
    uint16_t gu[2][64][128];
};

__device__ __forceinline__ void copy16(u32 *dst, const u8 *src, bool active) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(u32(__cvta_generic_to_shared(dst))),
        "l"(src), "r"(active ? 16 : 0)
        : "memory");
}

template <bool First>
__device__ __forceinline__ void load(Stage &tile, const Args &a, Task task, int k) {
    constexpr int K = First ? 512 : 2048, N = First ? 4096 : 512;
    auto &s = a.tmp;
    auto &w = a.wave.weights[blockIdx.z];
    int t = threadIdx.x, m = t / 2, vec = (t % 2) * 16;
    bool valid = m < task.count;
    int p = valid ? task.start + m : 0;
    int r = First && valid ? s.source[p] : p;
    auto aq = First ? s.aq : s.zq;
    auto as = First ? s.as : s.zs;
    copy16(tile.a + m * 8 + vec / 4, aq + r * (K / 2) + k * 32 + vec, valid);
    if (!(t % 2))
        tile.sa[m] = valid ? reinterpret_cast<u32 *>(as)[r * (K / 64) + k] : 0;
    using namespace cute;
    // Group four consecutive scale bytes into the exact MMA scale word.
    auto q =
        make_tensor(make_gmem_ptr(First ? w.gate_q : w.down_q),
                    make_layout(make_shape(256, N, K / 2), make_stride(N * (K / 2), K / 2, 1)));
    auto sc = make_tensor(make_gmem_ptr(reinterpret_cast<const u32 *>(First ? w.gate_s : w.down_s)),
                          make_layout(make_shape(256, N / 128, K / 64, 32, 4),
                                      make_stride(N * (K / 64), 128 * (K / 64), 128, 4, 1)));
#pragma unroll
    for (int half = 0; half < (First ? 2 : 1); ++half) {
        // RBA is [gate, up]. Both the scale and payload planes follow it.
        int tile_n = blockIdx.x + half * 16;
        tile.sb[half * 128 + t] = sc(task.expert, tile_n, k, t % 32, t / 32);
#pragma unroll
        for (int i = m; i < 128; i += 64) {
            copy16(tile.b + (half * 128 + i) * 8 + vec / 4,
                   &q(task.expert, tile_n * 128 + i, k * 32 + vec), true);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <bool First> __device__ __forceinline__ void project(const Args &a, Tile &tile) {
    constexpr int halves = First ? 2 : 1, slices = First ? 8 : 32;
    const int t = threadIdx.x, h = blockIdx.z, warp = t / 32;
    const int q = (t % 32) / 4, c = t % 4;
    auto &s = a.tmp;
    if (blockIdx.y >= s.status->tasks[h])
        return;
    Task task = s.tasks[h * s.limit + blockIdx.y];
    Acc acc[halves][4][4] = {};
    load<First>(tile.stages[0], a, task, 0);
#pragma unroll 1
    for (int k = 0; k < slices; ++k) {
        if (k + 1 < slices) {
            load<First>(tile.stages[(k + 1) % 2], a, task, k + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        auto &f = tile.stages[k % 2];
#pragma unroll
        for (int b = 0; b < halves; ++b) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int n = b * 128 + warp * 32 + j * 8 + q;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int m = i * 16 + q;
                    mma(acc[b][i][j], f.a + 8 * m + c, f.b + 8 * n + c, f.sa[m + 8 * (c & 1)],
                        f.sb[n]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int b = 0; b < halves; ++b) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    int m = i * 16 + q + (l / 2) * 8;
                    int n = warp * 32 + j * 8 + c * 2 + l % 2;
                    if (m < task.count) {
                        int p = task.start + m;
                        float d = First ? s.outer[s.source[p]] : d2;
                        bf v = __float2bfloat16_rn(acc[b][i][j].d[l] * (d / 1024.f));
                        if (!isfinite(float(v)))
                            atomicOr(&s.status->error, 8u);
                        if constexpr (First) {
                            tile.gu[b][m][n] = __bfloat16_as_ushort(v);
                        } else {
                            s.pair[p * 512 + blockIdx.x * 128 + n] = __bfloat16_as_ushort(v);
                        }
                    }
                }
            }
        }
    }
    if constexpr (First) {
        __syncthreads();
        for (int m = t / 8; m < task.count; m += 16) {
            float x[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                int n = (t % 8) * 16 + j;
                float g = fminf(7.f, float(__ushort_as_bfloat16(tile.gu[0][m][n])));
                float u = float(__ushort_as_bfloat16(tile.gu[1][m][n]));
                u = fmaxf(-7.f, fminf(7.f, u));
                x[j] = float(__float2bfloat16_rn((g * sigmoid(1.702f * g)) * (u + 1.f)));
            }
            int block = (task.start + m) * 128 + blockIdx.x * 8 + t % 8;
            quant(x, d2, s.zq + block * 8, s.zs + block, s.status);
        }
    }
}

extern "C" __global__ void fc1(const Args a) {
    __shared__ Tile tile;
    project<true>(a, tile);
}
extern "C" __global__ void fc2(const Args a) {
    __shared__ Tile tile;
    project<false>(a, tile);
}
extern "C" __global__ void combine(const Args a) {
    auto &s = a.tmp;
    if (!s.status->tasks[blockIdx.y])
        return;
    int r = blockIdx.x, h = blockIdx.y;
    int i = (h * a.wave.rows + r) * 8;
    auto &dst = span(a.wave, r);
    auto y = reinterpret_cast<bf *>(dst.output) + (r * a.wave.heads + h) * 512;
    for (int j = threadIdx.x; j < 512; j += blockDim.x) {
        float v = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int p = s.inverse[i + k];
            v += s.prob[i + k] * float(__ushort_as_bfloat16(s.pair[p * 512 + j]));
        }
        y[j] = __float2bfloat16_rn(v);
        if (!isfinite(float(y[j])))
            atomicOr(&s.status->error, 16u);
    }
}

// A receive is cleared before posting. A short frame leaves the last
// sentinel byte invalid. The caller checks status before publishing any rows.
extern "C" __global__ void trailer(uint64_t *p, uint64_t seq, u32 mode, u32 *bad) {
    constexpr uint64_t sentinel = 0xa500000000000000ull;
    if (mode == 0)
        p[1] = 0;
    if (mode == 1) {
        p[0] = seq;
        p[1] = sentinel;
    }
    if (mode == 2)
        *bad = (p[0] != seq || p[1] != sentinel);
}

// Mirrors magi2-core's 32-byte MagiMoeV1DeviceStatus. For an aggregate
// numerical fault, mark coordinates unknown instead of inventing a culprit.
extern "C" __global__ void finish(const Status *src, uint64_t *dst, uint64_t seq) {
    u32 bits = src->error;
    u32 code = (bits & 1) ? 1 : (bits & 2) ? 2 : (bits & 4) ? 5 : bits ? 3 : 0;
    dst[0] = uint64_t(code) | (bits ? 0xffffffff00000000ull : 0);
    dst[1] = (uint64_t(src->tiny) << 32) | (bits ? 0xffffffffull : 0);
    dst[2] = seq;
    dst[3] = 0;
}
