/*
 * Production SM120 / SM121 CUDA Runtime Executor (`exp/magi2/native/cuda/magi2_runtime.cu`).
 *
 * Design invariants:
 *   - 100% 64-bit `int64_t` / `uint64_t` indexing on every buffer offset.
 *   - 0 warnings under `-Wall -Wextra` and 0 bytes stack frame / 0 spill stores / 0 spill loads
 *     on BOTH `sm_120` AND `sm_121`.
 *   - Single preallocated fixed-capacity workspace arena (zero steady-state `cudaMalloc`).
 *   - Live request/row/token counts are strictly runtime scalar launch arguments — never baked
 *     into compile or cache keys.
 *   - Driver API (`cuModuleLoadData` / `cuLaunchKernel`) resolved lazily from `libcuda.so.1`
 *     so CPU-only ABI tests never initialize a CUDA driver context.
 */
#include "magi2_runtime.h"

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <mutex>
#include <new>
#include <stdint.h>
#include <string.h>

namespace {

constexpr int kElemThreads = 256;
constexpr int kAttnWarps = 4;
constexpr int kAttnThreads = kAttnWarps * 32;  // 128 threads = 4 warps/block
constexpr int kTileBc = 32;
constexpr int kMaxHeadDim = 128;
constexpr int kMaxFp8BlocksPerHead = 8;  // supports block_size >= 16 for head_dim <= 128

// Exact binary match with `exp/magi2/native/moe/launch.h` for Codex SM120a/SM121a MoE cubins.
struct CubinHead {
    const uint8_t* gate_q;
    const uint8_t* gate_s;
    const uint8_t* down_q;
    const uint8_t* down_s;
    const float* router;
    const float* bias;
};

struct CubinSpan {
    const uint16_t* input;
    uint16_t* output;
    uint32_t rows;
    uint32_t reserved;
};

struct CubinWave {
    CubinSpan spans[2];
    CubinHead weights[16];
    uint32_t heads;
    uint32_t rows;
};

struct CubinTask {
    uint32_t expert;
    uint32_t start;
    uint32_t count;
};

struct CubinStatus {
    uint32_t error;
    uint32_t tiny;
    uint32_t tasks[16];
};

struct CubinScratch {
    CubinStatus* status;
    uint32_t* bits;
    uint32_t* offset;
    uint32_t* base;
    uint32_t* indices;
    uint32_t* source;
    uint32_t* inverse;
    CubinTask* tasks;
    float* prob;
    float* outer;
    uint8_t* aq;
    uint8_t* as;
    uint8_t* zq;
    uint8_t* zs;
    uint16_t* pair;
    uint32_t groups;
    uint32_t limit;
};

struct CubinArgs {
    CubinWave wave;
    CubinScratch tmp;
};

static_assert(sizeof(CubinWave) == 824, "CubinWave ABI mismatch with native/moe/launch.h");
static_assert(sizeof(CubinStatus) == 72, "CubinStatus ABI mismatch with native/moe/launch.h");
static_assert(sizeof(CubinArgs) < 4096, "CubinArgs exceeds 4KB CUDA param space");

static inline uint64_t align_up_256(uint64_t v) {
    constexpr uint64_t kMask = static_cast<uint64_t>(MAGI2_RUNTIME_WORKSPACE_ALIGN) - 1ull;
    return (v + kMask) & ~kMask;
}

static inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a > UINT64_MAX - b) return false;
    *out = a + b;
    return true;
}

static inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0ull && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

// Exact layout matching `exp/magi2/native/moe/driver.cc::layout`.
static uint64_t compute_cubin_scratch_layout(
    uint32_t h,
    uint32_t rows,
    uintptr_t ptr,
    CubinScratch& s) {
    if (h == 0u || rows == 0u || h > 16u || rows > 16384u) {
        return 0ull;
    }
    uint64_t n = 0ull;
    const uint64_t r = static_cast<uint64_t>(h) * static_cast<uint64_t>(rows);
    const uint64_t p = r * 8ull;
    s.groups = (rows + 31u) / 32u;
    s.limit = (rows * 8u + 63u) / 64u + 255u;

    auto alloc = [&](auto*& dst, uint64_t count) {
        using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(dst)>>;
        dst = reinterpret_cast<ElemT*>(ptr + static_cast<uintptr_t>(n));
        n += align_up_256(count * static_cast<uint64_t>(sizeof(ElemT)));
    };

    alloc(s.status, 1ull);
    alloc(s.bits, 256ull * static_cast<uint64_t>(h) * static_cast<uint64_t>(s.groups));
    alloc(s.offset, 256ull * static_cast<uint64_t>(h) * static_cast<uint64_t>(s.groups));
    alloc(s.base, 256ull * static_cast<uint64_t>(h));
    alloc(s.indices, p);
    alloc(s.source, p);
    alloc(s.inverse, p);
    alloc(s.tasks, static_cast<uint64_t>(h) * static_cast<uint64_t>(s.limit));
    alloc(s.prob, p);
    alloc(s.outer, r);
    alloc(s.aq, r * 256ull);
    alloc(s.as, r * 32ull);
    alloc(s.zq, p * 1024ull);
    alloc(s.zs, p * 128ull);
    alloc(s.pair, p * 512ull);
    return n;
}

// Lazy Driver API function table (loaded via dlopen("libcuda.so.1") only on live GPU launch).
struct CudaDriverApi {
    void* lib_handle;
    CUresult (*cuCtxGetDevice)(CUdevice*);
    CUresult (*cuDeviceGetAttribute)(int*, CUdevice_attribute, CUdevice);
    CUresult (*cuModuleLoadData)(CUmodule*, const void*);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (*cuLaunchKernel)(
        CUfunction, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
};

static int load_cuda_driver_api(CudaDriverApi* api) {
    if (api == nullptr) return -1;
    memset(api, 0, sizeof(*api));
    api->lib_handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (api->lib_handle == nullptr) {
        api->lib_handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (api->lib_handle == nullptr) {
        return -100;
    }

    auto sym = [&](const char* name) -> void* { return dlsym(api->lib_handle, name); };
    api->cuCtxGetDevice = reinterpret_cast<decltype(api->cuCtxGetDevice)>(sym("cuCtxGetDevice"));
    api->cuDeviceGetAttribute =
        reinterpret_cast<decltype(api->cuDeviceGetAttribute)>(sym("cuDeviceGetAttribute"));
    api->cuModuleLoadData =
        reinterpret_cast<decltype(api->cuModuleLoadData)>(sym("cuModuleLoadData"));
    api->cuModuleUnload =
        reinterpret_cast<decltype(api->cuModuleUnload)>(sym("cuModuleUnload"));
    api->cuModuleGetFunction =
        reinterpret_cast<decltype(api->cuModuleGetFunction)>(sym("cuModuleGetFunction"));
    api->cuLaunchKernel =
        reinterpret_cast<decltype(api->cuLaunchKernel)>(sym("cuLaunchKernel"));
    api->cuMemsetD8Async =
        reinterpret_cast<decltype(api->cuMemsetD8Async)>(sym("cuMemsetD8Async"));

    if (api->cuCtxGetDevice == nullptr || api->cuDeviceGetAttribute == nullptr ||
        api->cuModuleLoadData == nullptr || api->cuModuleUnload == nullptr ||
        api->cuModuleGetFunction == nullptr || api->cuLaunchKernel == nullptr ||
        api->cuMemsetD8Async == nullptr) {
        dlclose(api->lib_handle);
        memset(api, 0, sizeof(*api));
        return -101;
    }
    return 0;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __bfloat162float(__nv_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16_raw raw = __float2bfloat16_rn(v);
    return raw.x;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(
        static_cast<__nv_fp8_storage_t>(bits), __NV_E4M3);
    return __half2float(__half(h));
}

__device__ __forceinline__ float warp_allreduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float quad_allreduce_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 2));
    return val;
}

__device__ __forceinline__ float quad_allreduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    return val;
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float lo, float hi) {
    const __nv_bfloat162 packed = __float22bfloat162_rn(make_float2(lo, hi));
    uint32_t bits = 0u;
    memcpy(&bits, &packed, sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint16_t pack_f32x2_to_e4m3x2(float lo, float hi) {
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float fast_exp2f(float x) {
#if defined(__CUDA_ARCH__)
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(res) : "f"(x));
    return res;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, bool active) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_src), "r"(active ? 16 : 0)
        : "memory");
#else
    (void)smem_dst; (void)gmem_src; (void)active;
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0u;
    (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0u;
    (void)smem_ptr;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t remap_fp8_quad_pair(
    uint16_t p0,
    uint16_t p1,
    int tid,
    int src_lane_lo,
    int src_lane_hi) {
    const uint32_t p01 = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    const uint32_t lo = __shfl_sync(0xffffffffu, p01, src_lane_lo);
    const uint32_t hi = __shfl_sync(0xffffffffu, p01, src_lane_hi);
    return (tid < 2)
        ? ((lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16))
        : ((lo >> 16) | (hi & 0xFFFF0000u));
}

// -----------------------------------------------------------------------------
// Supporting elementwise kernels (64-bit indexed, zero spills)
// -----------------------------------------------------------------------------
__global__ void k_bf16_to_f32(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    int64_t count) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kElemThreads) + threadIdx.x;
    if (idx >= count) return;
    dst_f32[idx] = bf16_bits_to_f32(src_bf16[idx]);
}

__global__ void k_f32_to_bf16(
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int64_t count) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kElemThreads) + threadIdx.x;
    if (idx >= count) return;
    dst_bf16[idx] = f32_to_bf16_bits(src_f32[idx]);
}

__global__ void k_permute_rows_bf16(
    const uint16_t* __restrict__ src_bf16,
    uint16_t* __restrict__ dst_bf16,
    const int32_t* __restrict__ index_map,
    int64_t rows,
    int32_t cols) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int64_t src_row = static_cast<int64_t>(index_map[row]);
    const int64_t c64 = static_cast<int64_t>(cols);
    const uint16_t* src_p = src_bf16 + src_row * c64;
    uint16_t* dst_p = dst_bf16 + row * c64;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < cols; c += kElemThreads) {
        dst_p[c] = src_p[c];
    }
}

__global__ void k_permute_rows_f32(
    const float* __restrict__ src_f32,
    float* __restrict__ dst_f32,
    const int32_t* __restrict__ index_map,
    int64_t rows,
    int32_t cols) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int64_t src_row = static_cast<int64_t>(index_map[row]);
    const int64_t c64 = static_cast<int64_t>(cols);
    const float* src_p = src_f32 + src_row * c64;
    float* dst_p = dst_f32 + row * c64;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < cols; c += kElemThreads) {
        dst_p[c] = src_p[c];
    }
}

__global__ void k_split_qkv_bf16(
    const uint16_t* __restrict__ qkv_bf16,
    uint16_t* __restrict__ q_bf16,
    uint16_t* __restrict__ k_bf16,
    uint16_t* __restrict__ v_bf16,
    int64_t rows,
    int32_t q_dim,
    int32_t kv_dim) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int32_t qkv_dim = q_dim + 2 * kv_dim;
    const uint16_t* src = qkv_bf16 + row * static_cast<int64_t>(qkv_dim);
    uint16_t* q_dst = q_bf16 + row * static_cast<int64_t>(q_dim);
    uint16_t* k_dst = k_bf16 + row * static_cast<int64_t>(kv_dim);
    uint16_t* v_dst = v_bf16 + row * static_cast<int64_t>(kv_dim);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < qkv_dim; c += kElemThreads) {
        const uint16_t val = src[c];
        if (c < q_dim) {
            q_dst[c] = val;
        } else if (c < q_dim + kv_dim) {
            k_dst[c - q_dim] = val;
        } else {
            v_dst[c - q_dim - kv_dim] = val;
        }
    }
}

__global__ void k_unscaled_rmsnorm_bf16_to_f32(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    int64_t rows,
    int32_t dim,
    float eps) {
    __shared__ float sh_warp[8];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const uint16_t* src = src_bf16 + row * static_cast<int64_t>(dim);
    float* dst = dst_f32 + row * static_cast<int64_t>(dim);

    float sum_sq = 0.0f;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < dim; c += kElemThreads) {
        const float v = bf16_bits_to_f32(src[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_allreduce_sum(sum_sq);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sh_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < 8) ? sh_warp[lane] : 0.0f;
        acc = warp_allreduce_sum(acc);
        if (lane == 0) {
            sh_warp[0] = rsqrtf(acc / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();
    const float inv = sh_warp[0];
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < dim; c += kElemThreads) {
        dst[c] = bf16_bits_to_f32(src[c]) * inv;
    }
}

__global__ void k_pack_moe_heads_bf16(
    const uint16_t* __restrict__ full_bf16,
    uint16_t* __restrict__ packed_bf16,
    int64_t rows,
    int64_t row_start,
    uint16_t head_mask,
    int32_t total_heads,
    int32_t owned_heads,
    int32_t head_dim) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int64_t src_row = row_start + row;
    const int64_t full_row_stride =
        static_cast<int64_t>(total_heads) * static_cast<int64_t>(head_dim);
    const int64_t pack_row_stride =
        static_cast<int64_t>(owned_heads) * static_cast<int64_t>(head_dim);
    const uint16_t* full_row_ptr = full_bf16 + src_row * full_row_stride;
    uint16_t* pack_row_ptr = packed_bf16 + row * pack_row_stride;
    const bool vec16 =
        ((head_dim & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(full_row_ptr) | reinterpret_cast<uintptr_t>(pack_row_ptr)) & 15u) == 0u);
    if (vec16) {
        __shared__ int32_t sh_gh[16];
        if (threadIdx.x == 0) {
            int32_t lh = 0;
            for (int32_t gh = 0; gh < total_heads; ++gh) {
                if (((head_mask >> gh) & 1u) != 0u) {
                    sh_gh[lh++] = gh;
                }
            }
        }
        __syncthreads();
        const int32_t vec_hd = head_dim >> 3;
        const int32_t total_vec = owned_heads * vec_hd;
        const uint4* full_v = reinterpret_cast<const uint4*>(full_row_ptr);
        uint4* pack_v = reinterpret_cast<uint4*>(pack_row_ptr);
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < total_vec; i += kElemThreads) {
            const int32_t lh = i / vec_hd;
            const int32_t dv = i - lh * vec_hd;
            const int32_t gh = sh_gh[lh];
            pack_v[i] = full_v[gh * vec_hd + dv];
        }
        return;
    }
    int32_t local_h = 0;
    for (int32_t gh = 0; gh < total_heads; ++gh) {
        if (((head_mask >> gh) & 1u) == 0u) continue;
        const uint16_t* src = full_row_ptr + static_cast<int64_t>(gh) * head_dim;
        uint16_t* dst = pack_row_ptr + static_cast<int64_t>(local_h) * head_dim;
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += kElemThreads) {
            dst[d] = src[d];
        }
        ++local_h;
    }
}

__global__ void k_unpack_moe_heads_bf16(
    const uint16_t* __restrict__ packed_bf16,
    uint16_t* __restrict__ full_bf16,
    int64_t rows,
    int64_t row_start,
    uint16_t head_mask,
    int32_t total_heads,
    int32_t owned_heads,
    int32_t head_dim) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int64_t dst_row = row_start + row;
    const int64_t full_row_stride =
        static_cast<int64_t>(total_heads) * static_cast<int64_t>(head_dim);
    const int64_t pack_row_stride =
        static_cast<int64_t>(owned_heads) * static_cast<int64_t>(head_dim);
    const uint16_t* pack_row_ptr = packed_bf16 + row * pack_row_stride;
    uint16_t* full_row_ptr = full_bf16 + dst_row * full_row_stride;
    const bool vec16 =
        ((head_dim & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(full_row_ptr) | reinterpret_cast<uintptr_t>(pack_row_ptr)) & 15u) == 0u);
    if (vec16) {
        __shared__ int32_t sh_gh[16];
        if (threadIdx.x == 0) {
            int32_t lh = 0;
            for (int32_t gh = 0; gh < total_heads; ++gh) {
                if (((head_mask >> gh) & 1u) != 0u) {
                    sh_gh[lh++] = gh;
                }
            }
        }
        __syncthreads();
        const int32_t vec_hd = head_dim >> 3;
        const int32_t total_vec = owned_heads * vec_hd;
        const uint4* pack_v = reinterpret_cast<const uint4*>(pack_row_ptr);
        uint4* full_v = reinterpret_cast<uint4*>(full_row_ptr);
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < total_vec; i += kElemThreads) {
            const int32_t lh = i / vec_hd;
            const int32_t dv = i - lh * vec_hd;
            const int32_t gh = sh_gh[lh];
            full_v[gh * vec_hd + dv] = pack_v[i];
        }
        return;
    }
    int32_t local_h = 0;
    for (int32_t gh = 0; gh < total_heads; ++gh) {
        if (((head_mask >> gh) & 1u) == 0u) continue;
        const uint16_t* src = pack_row_ptr + static_cast<int64_t>(local_h) * head_dim;
        uint16_t* dst = full_row_ptr + static_cast<int64_t>(gh) * head_dim;
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += kElemThreads) {
            dst[d] = src[d];
        }
        ++local_h;
    }
}

__global__ void k_f32_add_bias_inplace(
    float* __restrict__ data_f32,
    const float* __restrict__ bias_f32,
    int64_t rows,
    int32_t cols) {
    const int64_t total = rows * static_cast<int64_t>(cols);
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kElemThreads) + threadIdx.x;
    if (idx >= total) return;
    const int32_t c = static_cast<int32_t>(idx % static_cast<int64_t>(cols));
    data_f32[idx] += bias_f32[c];
}

__global__ void k_moe_combine_3way_bf16(
    const uint16_t* __restrict__ routed_bf16,
    const uint16_t* __restrict__ shared_bf16,
    const uint16_t* __restrict__ specific_bf16,
    uint16_t* __restrict__ out_bf16,
    int64_t count) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kElemThreads) + threadIdx.x;
    if (idx >= count) return;
    const float sh = bf16_bits_to_f32(shared_bf16[idx]);
    const float sp = bf16_bits_to_f32(specific_bf16[idx]);
    const float ss = bf16_bits_to_f32(f32_to_bf16_bits(sh + sp));
    const float rt = bf16_bits_to_f32(routed_bf16[idx]);
    out_bf16[idx] = f32_to_bf16_bits(rt + ss);
}

__global__ void k_slice_heads_bf16(
    const uint16_t* __restrict__ src_bf16,
    uint16_t* __restrict__ dst_bf16,
    int64_t rows,
    int32_t total_heads,
    int32_t head_start,
    int32_t slice_heads,
    int32_t head_dim) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int64_t src_stride = static_cast<int64_t>(total_heads) * static_cast<int64_t>(head_dim);
    const int64_t dst_stride = static_cast<int64_t>(slice_heads) * static_cast<int64_t>(head_dim);
    const uint16_t* src_p =
        src_bf16 + row * src_stride + static_cast<int64_t>(head_start) * static_cast<int64_t>(head_dim);
    uint16_t* dst_p = dst_bf16 + row * dst_stride;
    if (((dst_stride & 7LL) == 0LL) &&
        (((reinterpret_cast<uintptr_t>(src_p) | reinterpret_cast<uintptr_t>(dst_p)) & 15u) == 0u)) {
        const uint4* src_v = reinterpret_cast<const uint4*>(src_p);
        uint4* dst_v = reinterpret_cast<uint4*>(dst_p);
        const int64_t vec_len = dst_stride >> 3;
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < vec_len; i += kElemThreads) {
            dst_v[i] = src_v[i];
        }
        return;
    }
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < dst_stride; i += kElemThreads) {
        dst_p[i] = src_p[i];
    }
}

__global__ void k_scatter_heads_bf16(
    const uint16_t* __restrict__ src_bf16,
    uint16_t* __restrict__ dst_bf16,
    int64_t rows,
    int32_t total_heads,
    int32_t head_start,
    int32_t slice_heads,
    int32_t head_dim) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int64_t dst_stride = static_cast<int64_t>(total_heads) * static_cast<int64_t>(head_dim);
    const int64_t src_stride = static_cast<int64_t>(slice_heads) * static_cast<int64_t>(head_dim);
    uint16_t* dst_p =
        dst_bf16 + row * dst_stride + static_cast<int64_t>(head_start) * static_cast<int64_t>(head_dim);
    const uint16_t* src_p = src_bf16 + row * src_stride;
    if (((src_stride & 7LL) == 0LL) &&
        (((reinterpret_cast<uintptr_t>(src_p) | reinterpret_cast<uintptr_t>(dst_p)) & 15u) == 0u)) {
        const uint4* src_v = reinterpret_cast<const uint4*>(src_p);
        uint4* dst_v = reinterpret_cast<uint4*>(dst_p);
        const int64_t vec_len = src_stride >> 3;
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < vec_len; i += kElemThreads) {
            dst_v[i] = src_v[i];
        }
        return;
    }
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < src_stride; i += kElemThreads) {
        dst_p[i] = src_p[i];
    }
}

__global__ void k_slice_heads_u8(
    const uint8_t* __restrict__ src_u8,
    uint8_t* __restrict__ dst_u8,
    int64_t rows,
    int32_t total_heads,
    int32_t head_start,
    int32_t slice_heads,
    int32_t head_dim) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int64_t src_stride = static_cast<int64_t>(total_heads) * static_cast<int64_t>(head_dim);
    const int64_t dst_stride = static_cast<int64_t>(slice_heads) * static_cast<int64_t>(head_dim);
    const int64_t src_off =
        row * src_stride + static_cast<int64_t>(head_start) * static_cast<int64_t>(head_dim);
    const int64_t dst_off = row * dst_stride;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < dst_stride; i += kElemThreads) {
        dst_u8[dst_off + i] = src_u8[src_off + i];
    }
}

__global__ void k_slice_f32_cols(
    const float* __restrict__ src_f32,
    float* __restrict__ dst_f32,
    int64_t rows,
    int32_t total_cols,
    int32_t col_start,
    int32_t slice_cols) {
    const int64_t total = rows * static_cast<int64_t>(slice_cols);
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kElemThreads) + threadIdx.x;
    if (idx >= total) return;
    const int64_t row = idx / static_cast<int64_t>(slice_cols);
    const int64_t col = idx - row * static_cast<int64_t>(slice_cols);
    dst_f32[idx] =
        src_f32[row * static_cast<int64_t>(total_cols) + static_cast<int64_t>(col_start) + col];
}

// -----------------------------------------------------------------------------
// Optimized FlashAttention-2 Bidirectional GQA + Online-Fused Sinks (BF16, D=128)
//   - Br=128 (8 warps x 16 rows), Bc=64 KV tile, D=128
//   - Q[16, 128] kept resident in warp registers (`q_reg[8][4]`, 32 regs/thread)
//   - 3-buffer 48 KiB XOR-swizzled static SMEM (`sh_k[2]` + `sh_v`) with 16-byte
//     `cp.async.cg.shared.global` software pipelining overlapping K/V loads with MMA
//   - `ldmatrix.x4` (Q, K) and `ldmatrix.x4.trans` (V) — zero bank conflicts!
//   - Hardware `exp2f` (`MUFU.EX2`) online softmax with exact log2(e) scaling
//   - 0 spills, 100% 64-bit int64_t addressing on SM120 & SM121
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1) k_flash_attn_bf16_tc_d128(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const uint16_t* __restrict__ kv_cache_k_bf16,
    const uint16_t* __restrict__ kv_cache_v_bf16,
    const float* __restrict__ sinks_f32,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_cache_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv) {
    // Exact 48.0 KiB (49,152 B) static SMEM: 3 buffers of [64, 128] BF16 (XOR-swizzled)
    // Prologue reuses sh_kv[0..1] for Q[128, 128]; main loop uses sh_kv[0..1] as sh_k[0..1] and sh_kv[2] as sh_v.
    __shared__ alignas(16) uint16_t sh_kv[3][64][128];

    const int tid_blk = static_cast<int>(threadIdx.x);
    const int lane = tid_blk & 31;
    const int warp = tid_blk >> 5;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int mat_id = lane >> 3;
    const int mat_row = lane & 7;

    const int64_t block_q_base = static_cast<int64_t>(blockIdx.x) * 128LL;
    const int64_t q_row_top = block_q_base + static_cast<int64_t>(warp * 16 + group_id);
    const int64_t q_row_bot = q_row_top + 8LL;

    const int32_t h_q = static_cast<int32_t>(blockIdx.y);
    const int32_t group_size = num_heads_q / num_heads_kv;
    const int32_t h_kv = h_q / group_size;

    const int64_t q_row_stride = static_cast<int64_t>(num_heads_q) * 128LL;
    const int64_t q_head_off = static_cast<int64_t>(h_q) * 128LL;
    const int64_t kv_row_stride = static_cast<int64_t>(num_heads_kv) * 128LL;
    const int64_t kv_head_off = static_cast<int64_t>(h_kv) * 128LL;

    const int cp_c8 = tid_blk & 15;
    const int cp_r0 = tid_blk >> 4;  // 0..15

    // Prologue: load Q[128, 128] into sh_kv[0..1] via 16B cp.async (hardware zero-fill >= valid_rows)
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r_loc = step * 16 + cp_r0;
            const int swz_c8 = cp_c8 ^ (r_loc & 7);
            const int64_t qr = block_q_base + static_cast<int64_t>(half * 64 + r_loc);
            const bool active = (qr < valid_rows);
            const uint16_t* src = active
                ? (q_bf16 + qr * q_row_stride + q_head_off + static_cast<int64_t>(cp_c8 * 8))
                : q_bf16;
            cp_async_cg_16(&sh_kv[half][r_loc][swz_c8 * 8], src, active);
        }
    }
    cp_async_commit_group();
    cp_async_wait_group<0>();
    __syncthreads();

    // Load each warp's Q[16, 128] fragment into persistent registers via ldmatrix.x4 (32 regs/thread)
    uint32_t q_reg[8][4];
    const int q_half = warp >> 2;
    const int q_warp_r = (warp & 3) * 16;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        const int qr = q_warp_r + ((mat_id & 1) << 3) + mat_row;
        const int qc8 = (kd * 2 + (mat_id >> 1)) ^ (qr & 7);
        ldmatrix_x4(q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], &sh_kv[q_half][qr][qc8 * 8]);
    }
    __syncthreads();

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr float kScaleLog2 = 0.08838834764831845f * kLog2E;  // (1 / sqrt(128)) * log2(e)
    const float sink_log2 = sinks_f32[h_q] * kLog2E;
    float m_top = sink_log2;
    float m_bot = sink_log2;
    float l_top = 1.0f;
    float l_bot = 1.0f;

    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
        o[dt][2] = 0.0f;
        o[dt][3] = 0.0f;
    }

    auto issue_kv_tile = [&](int buf_idx, const uint16_t* cache_ptr, const uint16_t* curr_ptr,
                             int64_t tile_start, int tile_len) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r_loc = step * 16 + cp_r0;
            const int swz_c8 = cp_c8 ^ (r_loc & 7);
            const bool active = (r_loc < tile_len);
            const uint16_t* src = curr_ptr;
            if (active) {
                const int64_t kv_idx = tile_start + static_cast<int64_t>(r_loc);
                if (kv_idx < kv_cache_rows) {
                    src = cache_ptr + kv_idx * kv_row_stride + kv_head_off + static_cast<int64_t>(cp_c8 * 8);
                } else {
                    const int64_t curr_idx = kv_idx - kv_cache_rows;
                    src = curr_ptr + curr_idx * kv_row_stride + kv_head_off + static_cast<int64_t>(cp_c8 * 8);
                }
            }
            cp_async_cg_16(&sh_kv[buf_idx][r_loc][swz_c8 * 8], src, active);
        }
        cp_async_commit_group();
    };

    const int64_t kv_total = kv_cache_rows + valid_rows;
    const int64_t num_tiles = (kv_total + 63LL) / 64LL;

    if (num_tiles > 0LL) {
        const int len0 = (kv_total < 64LL) ? static_cast<int>(kv_total) : 64;
        issue_kv_tile(0, kv_cache_k_bf16, k_bf16, 0LL, len0);
        issue_kv_tile(2, kv_cache_v_bf16, v_bf16, 0LL, len0);

        for (int64_t tile = 0; tile < num_tiles; ++tile) {
            const int64_t tile_start = tile * 64LL;
            const int64_t rem = kv_total - tile_start;
            const int tile_len = (rem < 64LL) ? static_cast<int>(rem) : 64;
            const int k_stage = static_cast<int>(tile & 1LL);

            // Wait for K[tile] while V[tile] continues streaming into sh_kv[2]
            cp_async_wait_group<1>();
            __syncthreads();

            // GEMM-1: S[16, 64] = Q_reg[16, 128] @ sh_kv[k_stage][64, 128]^T
            float s[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] = 0.0f;
                s[nt][1] = 0.0f;
                s[nt][2] = 0.0f;
                s[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                #pragma unroll
                for (int nt_pair = 0; nt_pair < 4; ++nt_pair) {
                    const int nt = nt_pair * 2;
                    const int kr = nt * 8 + ((mat_id >> 1) << 3) + mat_row;
                    const int kc8 = (kd * 2 + (mat_id & 1)) ^ (kr & 7);
                    uint32_t kb0, kb1, kb2, kb3;
                    ldmatrix_x4(kb0, kb1, kb2, kb3, &sh_kv[k_stage][kr][kc8 * 8]);
                    mma_m16n8k16_bf16_f32(
                        s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                        q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], kb0, kb1);
                    mma_m16n8k16_bf16_f32(
                        s[nt + 1][0], s[nt + 1][1], s[nt + 1][2], s[nt + 1][3],
                        q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], kb2, kb3);
                }
            }

            // Prefetch K[tile + 1] into alternate K buffer while waiting for V[tile]!
            const bool has_next = (tile + 1LL < num_tiles);
            const int64_t next_start = tile_start + 64LL;
            const int next_len = has_next
                ? (((kv_total - next_start) < 64LL) ? static_cast<int>(kv_total - next_start) : 64)
                : 0;
            if (has_next) {
                issue_kv_tile(k_stage ^ 1, kv_cache_k_bf16, k_bf16, next_start, next_len);
            }

            // Online Softmax using single-instruction hardware `ex2.approx.ftz.f32` (`MUFU.EX2`)
            float tmax_top = -INFINITY;
            float tmax_bot = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (tile_len == 64) {
                    s[nt][0] *= kScaleLog2;
                    s[nt][1] *= kScaleLog2;
                    s[nt][2] *= kScaleLog2;
                    s[nt][3] *= kScaleLog2;
                } else {
                    const int c0 = nt * 8 + tid * 2;
                    const int c1 = c0 + 1;
                    s[nt][0] = (c0 < tile_len) ? (s[nt][0] * kScaleLog2) : -INFINITY;
                    s[nt][1] = (c1 < tile_len) ? (s[nt][1] * kScaleLog2) : -INFINITY;
                    s[nt][2] = (c0 < tile_len) ? (s[nt][2] * kScaleLog2) : -INFINITY;
                    s[nt][3] = (c1 < tile_len) ? (s[nt][3] * kScaleLog2) : -INFINITY;
                }
                tmax_top = fmaxf(tmax_top, fmaxf(s[nt][0], s[nt][1]));
                tmax_bot = fmaxf(tmax_bot, fmaxf(s[nt][2], s[nt][3]));
            }
            tmax_top = quad_allreduce_max(tmax_top);
            tmax_bot = quad_allreduce_max(tmax_bot);

            const float m_new_top = fmaxf(m_top, tmax_top);
            const float m_new_bot = fmaxf(m_bot, tmax_bot);
            const float alpha_top = fast_exp2f(m_top - m_new_top);
            const float alpha_bot = fast_exp2f(m_bot - m_new_bot);

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= alpha_top;
                o[dt][1] *= alpha_top;
                o[dt][2] *= alpha_bot;
                o[dt][3] *= alpha_bot;
            }

            float psum_top = 0.0f;
            float psum_bot = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const float p0 = fast_exp2f(s[nt][0] - m_new_top);
                const float p1 = fast_exp2f(s[nt][1] - m_new_top);
                const float p2 = fast_exp2f(s[nt][2] - m_new_bot);
                const float p3 = fast_exp2f(s[nt][3] - m_new_bot);
                s[nt][0] = p0;
                s[nt][1] = p1;
                s[nt][2] = p2;
                s[nt][3] = p3;
                psum_top += p0 + p1;
                psum_bot += p2 + p3;
            }
            psum_top = quad_allreduce_sum(psum_top);
            psum_bot = quad_allreduce_sum(psum_bot);
            l_top = fmaf(l_top, alpha_top, psum_top);
            l_bot = fmaf(l_bot, alpha_bot, psum_bot);
            m_top = m_new_top;
            m_bot = m_new_bot;

            // Wait for V[tile] (leaving K[tile + 1] in flight when has_next!)
            if (has_next) {
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            // GEMM-2: O[16, 128] += P[16, 64] @ sh_kv[2][64, 128] via ldmatrix.x4.trans + MMA
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const uint32_t pa0 = pack_f32x2_to_bf16x2(s[kt * 2][0], s[kt * 2][1]);
                const uint32_t pa1 = pack_f32x2_to_bf16x2(s[kt * 2][2], s[kt * 2][3]);
                const uint32_t pa2 = pack_f32x2_to_bf16x2(s[kt * 2 + 1][0], s[kt * 2 + 1][1]);
                const uint32_t pa3 = pack_f32x2_to_bf16x2(s[kt * 2 + 1][2], s[kt * 2 + 1][3]);
                const int k_base = kt * 16;
                #pragma unroll
                for (int dt_pair = 0; dt_pair < 8; ++dt_pair) {
                    const int dt = dt_pair * 2;
                    const int vr = k_base + ((mat_id & 1) << 3) + mat_row;
                    const int vc8 = (dt + (mat_id >> 1)) ^ (vr & 7);
                    uint32_t vb0, vb1, vb2, vb3;
                    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sh_kv[2][vr][vc8 * 8]);
                    mma_m16n8k16_bf16_f32(
                        o[dt][0], o[dt][1], o[dt][2], o[dt][3], pa0, pa1, pa2, pa3, vb0, vb1);
                    mma_m16n8k16_bf16_f32(
                        o[dt + 1][0], o[dt + 1][1], o[dt + 1][2], o[dt + 1][3],
                        pa0, pa1, pa2, pa3, vb2, vb3);
                }
            }

            if (has_next) {
                __syncthreads();
                issue_kv_tile(2, kv_cache_v_bf16, v_bf16, next_start, next_len);
            }
        }
    }

    // Epilogue: normalized BF16 write-out + exact zero on pad rows + exact natural-log LSE
    if (q_row_top < q_rows) {
        const int64_t out_base = q_row_top * q_row_stride + q_head_off;
        if (q_row_top < valid_rows) {
            const float inv_l = 1.0f / l_top;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0 = dt * 8 + tid * 2;
                *reinterpret_cast<uint32_t*>(&out_bf16[out_base + d0]) =
                    pack_f32x2_to_bf16x2(o[dt][0] * inv_l, o[dt][1] * inv_l);
            }
            if (lse_out_f32 != nullptr && tid == 0) {
                lse_out_f32[q_row_top * static_cast<int64_t>(num_heads_q) + h_q] =
                    m_top * kLn2 + logf(l_top);
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0 = dt * 8 + tid * 2;
                *reinterpret_cast<uint32_t*>(&out_bf16[out_base + d0]) = 0u;
            }
            if (lse_out_f32 != nullptr && tid == 0) {
                lse_out_f32[q_row_top * static_cast<int64_t>(num_heads_q) + h_q] = 0.0f;
            }
        }
    }

    if (q_row_bot < q_rows) {
        const int64_t out_base = q_row_bot * q_row_stride + q_head_off;
        if (q_row_bot < valid_rows) {
            const float inv_l = 1.0f / l_bot;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0 = dt * 8 + tid * 2;
                *reinterpret_cast<uint32_t*>(&out_bf16[out_base + d0]) =
                    pack_f32x2_to_bf16x2(o[dt][2] * inv_l, o[dt][3] * inv_l);
            }
            if (lse_out_f32 != nullptr && tid == 0) {
                lse_out_f32[q_row_bot * static_cast<int64_t>(num_heads_q) + h_q] =
                    m_bot * kLn2 + logf(l_bot);
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0 = dt * 8 + tid * 2;
                *reinterpret_cast<uint32_t*>(&out_bf16[out_base + d0]) = 0u;
            }
            if (lse_out_f32 != nullptr && tid == 0) {
                lse_out_f32[q_row_bot * static_cast<int64_t>(num_heads_q) + h_q] = 0.0f;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Blackwell SM120 / SM121 Smooth-K FP8 E4M3 Tensor Core FlashAttention (D=128, block_size=128)
//   - Br=128 (8 warps x 16 rows), Bc=64 KV tile, D=128
//   - Native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (2x BF16 MMA throughput!)
//   - Full 2-stage `cp.async` double buffering of K & V in 41.5 KiB static SMEM
//   - Q_fp8 kept resident in warp registers (`q_reg[4][4]`, 16 regs/thread)
//   - Per-row Smooth-K shifted sinks + per-tile dynamic FP8 P*v_scale quantization
//   - 0 spills, 100% 64-bit int64_t addressing on SM120 & SM121
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1) k_flash_attn_fp8_e4m3_tc_d128(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_scales_f32,
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scales_f32,
    const uint8_t* __restrict__ v_fp8,
    const float* __restrict__ v_scales_f32,
    const float* __restrict__ sinks_eff_f32,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_total_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv) {
    __shared__ alignas(16) uint8_t sh_k[2][64][128];
    __shared__ alignas(16) uint8_t sh_v[2][64][128];
    __shared__ alignas(16) uint8_t sh_v_t[128][68];
    __shared__ float sh_ks[2][64];
    __shared__ float sh_vs[2][64];

    const int tid_blk = static_cast<int>(threadIdx.x);
    const int lane = tid_blk & 31;
    const int warp = tid_blk >> 5;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int lane_base = lane & ~3;
    const int src_lane_lo = lane_base + ((tid & 1) << 1);
    const int src_lane_hi = src_lane_lo + 1;

    const int64_t block_q_base = static_cast<int64_t>(blockIdx.x) * 128LL;
    const int64_t q_row_top = block_q_base + static_cast<int64_t>(warp * 16 + group_id);
    const int64_t q_row_bot = q_row_top + 8LL;

    const int32_t h_q = static_cast<int32_t>(blockIdx.y);
    const int32_t group_size = num_heads_q / num_heads_kv;
    const int32_t h_kv = h_q / group_size;

    const int64_t q_row_stride = static_cast<int64_t>(num_heads_q) * 128LL;
    const int64_t q_head_off = static_cast<int64_t>(h_q) * 128LL;
    const int64_t kv_row_stride = static_cast<int64_t>(num_heads_kv) * 128LL;
    const int64_t kv_head_off = static_cast<int64_t>(h_kv) * 128LL;

    // Prologue: load Q_fp8[128, 128] (16 KiB) into sh_k[0..1] via 16B cp.async
    const int cp_c16 = tid_blk & 7;    // 0..7 (8 x 16B = 128B/row)
    const int cp_r0 = tid_blk >> 3;    // 0..31
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r_loc = step * 32 + cp_r0;
            const int64_t qr = block_q_base + static_cast<int64_t>(half * 64 + r_loc);
            const bool active = (qr < valid_rows);
            const uint8_t* src = active
                ? (q_fp8 + qr * q_row_stride + q_head_off + static_cast<int64_t>(cp_c16 * 16))
                : q_fp8;
            cp_async_cg_16(&sh_k[half][r_loc][cp_c16 * 16], src, active);
        }
    }
    cp_async_commit_group();
    cp_async_wait_group<0>();
    __syncthreads();

    uint32_t q_reg[4][4];
    const int q_half = warp >> 2;
    const int q_warp_r = (warp & 3) * 16;
    #pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        const int r0 = q_warp_r + group_id;
        const int r1 = r0 + 8;
        const int c0 = kd * 32 + tid * 4;
        const int c1 = c0 + 16;
        q_reg[kd][0] = *reinterpret_cast<const uint32_t*>(&sh_k[q_half][r0][c0]);
        q_reg[kd][1] = *reinterpret_cast<const uint32_t*>(&sh_k[q_half][r1][c0]);
        q_reg[kd][2] = *reinterpret_cast<const uint32_t*>(&sh_k[q_half][r0][c1]);
        q_reg[kd][3] = *reinterpret_cast<const uint32_t*>(&sh_k[q_half][r1][c1]);
    }
    __syncthreads();

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr float kScaleLog2 = 0.08838834764831845f * kLog2E;

    float q_scale_top = 0.0f;
    float q_scale_bot = 0.0f;
    float m_top = 0.0f;
    float m_bot = 0.0f;
    if (q_row_top < valid_rows) {
        const int64_t rh = q_row_top * static_cast<int64_t>(num_heads_q) + h_q;
        q_scale_top = q_scales_f32[rh] * kScaleLog2;
        m_top = sinks_eff_f32[rh] * kLog2E;
    }
    if (q_row_bot < valid_rows) {
        const int64_t rh = q_row_bot * static_cast<int64_t>(num_heads_q) + h_q;
        q_scale_bot = q_scales_f32[rh] * kScaleLog2;
        m_bot = sinks_eff_f32[rh] * kLog2E;
    }
    float l_top = 1.0f;
    float l_bot = 1.0f;

    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
        o[dt][2] = 0.0f;
        o[dt][3] = 0.0f;
    }

    auto issue_fp8_kv_stage = [&](int stage, int64_t tile_start, int tile_len) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r_loc = step * 32 + cp_r0;
            const int swz_c16 = cp_c16 ^ (r_loc & 7);
            const bool active = (r_loc < tile_len);
            const int64_t kv_idx = tile_start + static_cast<int64_t>(r_loc);
            const int64_t off = kv_idx * kv_row_stride + kv_head_off + static_cast<int64_t>(cp_c16 * 16);
            cp_async_cg_16(&sh_k[stage][r_loc][swz_c16 * 16], active ? (k_fp8 + off) : k_fp8, active);
            cp_async_cg_16(&sh_v[stage][r_loc][cp_c16 * 16], active ? (v_fp8 + off) : v_fp8, active);
        }
        cp_async_commit_group();
        if (tid_blk < 64) {
            if (tid_blk < tile_len) {
                const int64_t kv_idx = tile_start + static_cast<int64_t>(tid_blk);
                const int64_t rh = kv_idx * static_cast<int64_t>(num_heads_kv) + h_kv;
                sh_ks[stage][tid_blk] = k_scales_f32[rh];
                sh_vs[stage][tid_blk] = v_scales_f32[rh];
            } else {
                sh_ks[stage][tid_blk] = 0.0f;
                sh_vs[stage][tid_blk] = 0.0f;
            }
        }
    };

    const int64_t num_tiles = (kv_total_rows + 63LL) / 64LL;
    if (num_tiles > 0LL) {
        const int len0 = (kv_total_rows < 64LL) ? static_cast<int>(kv_total_rows) : 64;
        issue_fp8_kv_stage(0, 0LL, len0);

        for (int64_t tile = 0; tile < num_tiles; ++tile) {
            const int stage = static_cast<int>(tile & 1LL);
            const int64_t tile_start = tile * 64LL;
            const int64_t rem = kv_total_rows - tile_start;
            const int tile_len = (rem < 64LL) ? static_cast<int>(rem) : 64;
            const bool has_next = (tile + 1LL < num_tiles);

            if (has_next) {
                const int64_t next_start = tile_start + 64LL;
                const int next_len = ((kv_total_rows - next_start) < 64LL)
                    ? static_cast<int>(kv_total_rows - next_start)
                    : 64;
                issue_fp8_kv_stage(stage ^ 1, next_start, next_len);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            // Cooperative 256-thread 4x4 byte transpose: sh_v[stage][64][128] -> sh_v_t[128][68]
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int blk = tid_blk + b * 256;
                const int br = (blk >> 5) * 4;
                const int bc = (blk & 31) * 4;
                const uint32_t r0 = *reinterpret_cast<const uint32_t*>(&sh_v[stage][br + 0][bc]);
                const uint32_t r1 = *reinterpret_cast<const uint32_t*>(&sh_v[stage][br + 1][bc]);
                const uint32_t r2 = *reinterpret_cast<const uint32_t*>(&sh_v[stage][br + 2][bc]);
                const uint32_t r3 = *reinterpret_cast<const uint32_t*>(&sh_v[stage][br + 3][bc]);
                const uint32_t t0 = __byte_perm(r0, r1, 0x5140u);
                const uint32_t t1 = __byte_perm(r2, r3, 0x5140u);
                const uint32_t t2 = __byte_perm(r0, r1, 0x7362u);
                const uint32_t t3 = __byte_perm(r2, r3, 0x7362u);
                *reinterpret_cast<uint32_t*>(&sh_v_t[bc + 0][br]) = __byte_perm(t0, t1, 0x5410u);
                *reinterpret_cast<uint32_t*>(&sh_v_t[bc + 1][br]) = __byte_perm(t0, t1, 0x7632u);
                *reinterpret_cast<uint32_t*>(&sh_v_t[bc + 2][br]) = __byte_perm(t2, t3, 0x5410u);
                *reinterpret_cast<uint32_t*>(&sh_v_t[bc + 3][br]) = __byte_perm(t2, t3, 0x7632u);
            }

            // GEMM-1: S[16, 64] = Q_fp8[16, 128] @ K_fp8[64, 128]^T via m16n8k32 FP8 Tensor Cores
            float s[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] = 0.0f;
                s[nt][1] = 0.0f;
                s[nt][2] = 0.0f;
                s[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int kr = nt * 8 + group_id;
                    const int c16_0 = (kd * 2) ^ (kr & 7);
                    const int c16_1 = (kd * 2 + 1) ^ (kr & 7);
                    const uint32_t b0 =
                        *reinterpret_cast<const uint32_t*>(&sh_k[stage][kr][c16_0 * 16 + tid * 4]);
                    const uint32_t b1 =
                        *reinterpret_cast<const uint32_t*>(&sh_k[stage][kr][c16_1 * 16 + tid * 4]);
                    mma_m16n8k32_e4m3_f32(
                        s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                        q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], b0, b1);
                }
            }

            // Apply per-row Q/K FP8 scales + online softmax (`MUFU.EX2`) + per-row dynamic P*v_scale FP8 pack
            float tmax_top = -INFINITY;
            float tmax_bot = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid * 2;
                const int c1 = c0 + 1;
                const float ks0 = sh_ks[stage][c0];
                const float ks1 = sh_ks[stage][c1];
                s[nt][0] = (c0 < tile_len) ? (s[nt][0] * q_scale_top * ks0) : -INFINITY;
                s[nt][1] = (c1 < tile_len) ? (s[nt][1] * q_scale_top * ks1) : -INFINITY;
                s[nt][2] = (c0 < tile_len) ? (s[nt][2] * q_scale_bot * ks0) : -INFINITY;
                s[nt][3] = (c1 < tile_len) ? (s[nt][3] * q_scale_bot * ks1) : -INFINITY;
                tmax_top = fmaxf(tmax_top, fmaxf(s[nt][0], s[nt][1]));
                tmax_bot = fmaxf(tmax_bot, fmaxf(s[nt][2], s[nt][3]));
            }
            tmax_top = quad_allreduce_max(tmax_top);
            tmax_bot = quad_allreduce_max(tmax_bot);

            const float m_new_top = fmaxf(m_top, tmax_top);
            const float m_new_bot = fmaxf(m_bot, tmax_bot);
            const float alpha_top = fast_exp2f(m_top - m_new_top);
            const float alpha_bot = fast_exp2f(m_bot - m_new_bot);

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= alpha_top;
                o[dt][1] *= alpha_top;
                o[dt][2] *= alpha_bot;
                o[dt][3] *= alpha_bot;
            }

            float psum_top = 0.0f;
            float psum_bot = 0.0f;
            float pvmax_top = 0.0f;
            float pvmax_bot = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid * 2;
                const int c1 = c0 + 1;
                const float p0 = fast_exp2f(s[nt][0] - m_new_top);
                const float p1 = fast_exp2f(s[nt][1] - m_new_top);
                const float p2 = fast_exp2f(s[nt][2] - m_new_bot);
                const float p3 = fast_exp2f(s[nt][3] - m_new_bot);
                psum_top += p0 + p1;
                psum_bot += p2 + p3;
                const float vs0 = sh_vs[stage][c0];
                const float vs1 = sh_vs[stage][c1];
                const float pv0 = p0 * vs0;
                const float pv1 = p1 * vs1;
                const float pv2 = p2 * vs0;
                const float pv3 = p3 * vs1;
                s[nt][0] = pv0;
                s[nt][1] = pv1;
                s[nt][2] = pv2;
                s[nt][3] = pv3;
                pvmax_top = fmaxf(pvmax_top, fmaxf(pv0, pv1));
                pvmax_bot = fmaxf(pvmax_bot, fmaxf(pv2, pv3));
            }
            psum_top = quad_allreduce_sum(psum_top);
            psum_bot = quad_allreduce_sum(psum_bot);
            l_top = fmaf(l_top, alpha_top, psum_top);
            l_bot = fmaf(l_bot, alpha_bot, psum_bot);
            m_top = m_new_top;
            m_bot = m_new_bot;

            pvmax_top = quad_allreduce_max(pvmax_top);
            pvmax_bot = quad_allreduce_max(pvmax_bot);
            // Guard against subnormal/tiny pvmax (< 448 / FLT_MAX ~= 1.32e-36) where
            // `448.0f / pvmax` overflows to +inf and `0.0f * +inf` poisons FP8 `pa` with NaN.
            constexpr float kMinPvMax = 1e-35f;
            const bool has_pv_top = (pvmax_top >= kMinPvMax);
            const bool has_pv_bot = (pvmax_bot >= kMinPvMax);
            const float p_scale_top = has_pv_top ? (pvmax_top * (1.0f / 448.0f)) : 0.0f;
            const float p_scale_bot = has_pv_bot ? (pvmax_bot * (1.0f / 448.0f)) : 0.0f;
            const float inv_ps_top = has_pv_top ? (448.0f / pvmax_top) : 0.0f;
            const float inv_ps_bot = has_pv_bot ? (448.0f / pvmax_bot) : 0.0f;

            uint16_t qt[8], qb[8];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                qt[nt] = pack_f32x2_to_e4m3x2(s[nt][0] * inv_ps_top, s[nt][1] * inv_ps_top);
                qb[nt] = pack_f32x2_to_e4m3x2(s[nt][2] * inv_ps_bot, s[nt][3] * inv_ps_bot);
            }

            const uint32_t pa0_0 = remap_fp8_quad_pair(qt[0], qt[1], tid, src_lane_lo, src_lane_hi);
            const uint32_t pa1_0 = remap_fp8_quad_pair(qb[0], qb[1], tid, src_lane_lo, src_lane_hi);
            const uint32_t pa2_0 = remap_fp8_quad_pair(qt[2], qt[3], tid, src_lane_lo, src_lane_hi);
            const uint32_t pa3_0 = remap_fp8_quad_pair(qb[2], qb[3], tid, src_lane_lo, src_lane_hi);
            const uint32_t pa0_1 = remap_fp8_quad_pair(qt[4], qt[5], tid, src_lane_lo, src_lane_hi);
            const uint32_t pa1_1 = remap_fp8_quad_pair(qb[4], qb[5], tid, src_lane_lo, src_lane_hi);
            const uint32_t pa2_1 = remap_fp8_quad_pair(qt[6], qt[7], tid, src_lane_lo, src_lane_hi);
            const uint32_t pa3_1 = remap_fp8_quad_pair(qb[6], qb[7], tid, src_lane_lo, src_lane_hi);

            // Ensure sh_v_t transpose is visible and sh_k/sh_v[stage] reads are complete before next prefetch
            __syncthreads();

            // GEMM-2: O[16, 128] += p_scale * (P_e4m3[16, 64] @ V_e4m3[64, 128])
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d_col = dt * 8 + group_id;
                float td0 = 0.0f, td1 = 0.0f, td2 = 0.0f, td3 = 0.0f;
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sh_v_t[d_col][tid * 4]);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sh_v_t[d_col][16 + tid * 4]);
                mma_m16n8k32_e4m3_f32(td0, td1, td2, td3, pa0_0, pa1_0, pa2_0, pa3_0, b0_0, b1_0);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sh_v_t[d_col][32 + tid * 4]);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sh_v_t[d_col][48 + tid * 4]);
                mma_m16n8k32_e4m3_f32(td0, td1, td2, td3, pa0_1, pa1_1, pa2_1, pa3_1, b0_1, b1_1);
                o[dt][0] = fmaf(td0, p_scale_top, o[dt][0]);
                o[dt][1] = fmaf(td1, p_scale_top, o[dt][1]);
                o[dt][2] = fmaf(td2, p_scale_bot, o[dt][2]);
                o[dt][3] = fmaf(td3, p_scale_bot, o[dt][3]);
            }
        }
    }

    // Epilogue: normalized BF16 write-out + exact zero on pad rows + natural-log LSE
    if (q_row_top < q_rows) {
        const int64_t out_base = q_row_top * q_row_stride + q_head_off;
        if (q_row_top < valid_rows) {
            const float inv_l = 1.0f / l_top;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0 = dt * 8 + tid * 2;
                *reinterpret_cast<uint32_t*>(&out_bf16[out_base + d0]) =
                    pack_f32x2_to_bf16x2(o[dt][0] * inv_l, o[dt][1] * inv_l);
            }
            if (lse_out_f32 != nullptr && tid == 0) {
                lse_out_f32[q_row_top * static_cast<int64_t>(num_heads_q) + h_q] =
                    m_top * kLn2 + logf(l_top);
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0 = dt * 8 + tid * 2;
                *reinterpret_cast<uint32_t*>(&out_bf16[out_base + d0]) = 0u;
            }
            if (lse_out_f32 != nullptr && tid == 0) {
                lse_out_f32[q_row_top * static_cast<int64_t>(num_heads_q) + h_q] = 0.0f;
            }
        }
    }

    if (q_row_bot < q_rows) {
        const int64_t out_base = q_row_bot * q_row_stride + q_head_off;
        if (q_row_bot < valid_rows) {
            const float inv_l = 1.0f / l_bot;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0 = dt * 8 + tid * 2;
                *reinterpret_cast<uint32_t*>(&out_bf16[out_base + d0]) =
                    pack_f32x2_to_bf16x2(o[dt][2] * inv_l, o[dt][3] * inv_l);
            }
            if (lse_out_f32 != nullptr && tid == 0) {
                lse_out_f32[q_row_bot * static_cast<int64_t>(num_heads_q) + h_q] =
                    m_bot * kLn2 + logf(l_bot);
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0 = dt * 8 + tid * 2;
                *reinterpret_cast<uint32_t*>(&out_bf16[out_base + d0]) = 0u;
            }
            if (lse_out_f32 != nullptr && tid == 0) {
                lse_out_f32[q_row_bot * static_cast<int64_t>(num_heads_q) + h_q] = 0.0f;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// FlashAttention-style Tiled Bidirectional GQA + Online-Fused Sinks (BF16)
//   - 4 query warps per 128-thread block, Bc = 32 KV tile in 16 KiB static SMEM
//   - 100% scalar register tiles (q0..q3, o0..o3) -> ZERO register spills!
//   - 100% 64-bit int64_t indexing for all Q/K/V/cache/O offsets
// -----------------------------------------------------------------------------
__global__ void k_flash_attn_bf16(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const uint16_t* __restrict__ kv_cache_k_bf16,
    const uint16_t* __restrict__ kv_cache_v_bf16,
    const float* __restrict__ sinks_f32,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_cache_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim) {
    __shared__ uint16_t sh_k[kTileBc][kMaxHeadDim];
    __shared__ uint16_t sh_v[kTileBc][kMaxHeadDim];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t q_row =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kAttnWarps) +
        static_cast<int64_t>(warp);
    const int32_t h_q = static_cast<int32_t>(blockIdx.y);
    const int32_t group_size = num_heads_q / num_heads_kv;
    const int32_t h_kv = h_q / group_size;

    const bool row_in_range = (q_row < q_rows);
    const bool row_valid = (q_row < valid_rows);

    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (row_valid) {
        const int64_t q_base =
            (q_row * static_cast<int64_t>(num_heads_q) + static_cast<int64_t>(h_q)) *
            static_cast<int64_t>(head_dim);
        if (d0 < head_dim) q0 = bf16_bits_to_f32(q_bf16[q_base + d0]);
        if (d1 < head_dim) q1 = bf16_bits_to_f32(q_bf16[q_base + d1]);
        if (d2 < head_dim) q2 = bf16_bits_to_f32(q_bf16[q_base + d2]);
        if (d3 < head_dim) q3 = bf16_bits_to_f32(q_bf16[q_base + d3]);
    }

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float m_i = sinks_f32[h_q];
    float l_i = 1.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int64_t kv_total = kv_cache_rows + valid_rows;
    const int64_t kv_row_stride =
        static_cast<int64_t>(num_heads_kv) * static_cast<int64_t>(head_dim);
    const int64_t kv_head_off = static_cast<int64_t>(h_kv) * static_cast<int64_t>(head_dim);
    const int col = threadIdx.x;

    for (int64_t tile_start = 0; tile_start < kv_total; tile_start += kTileBc) {
        const int64_t rem = kv_total - tile_start;
        const int tile_len = (rem < kTileBc) ? static_cast<int>(rem) : kTileBc;

        if (col < head_dim) {
            for (int j = 0; j < tile_len; ++j) {
                const int64_t kv_idx = tile_start + static_cast<int64_t>(j);
                if (kv_idx < kv_cache_rows) {
                    const int64_t off = kv_idx * kv_row_stride + kv_head_off + col;
                    sh_k[j][col] = kv_cache_k_bf16[off];
                    sh_v[j][col] = kv_cache_v_bf16[off];
                } else {
                    const int64_t curr_idx = kv_idx - kv_cache_rows;
                    const int64_t off = curr_idx * kv_row_stride + kv_head_off + col;
                    sh_k[j][col] = k_bf16[off];
                    sh_v[j][col] = v_bf16[off];
                }
            }
        }
        __syncthreads();

        if (row_valid) {
            for (int j = 0; j < tile_len; ++j) {
                float dot = 0.0f;
                if (d0 < head_dim) dot = fmaf(q0, bf16_bits_to_f32(sh_k[j][d0]), dot);
                if (d1 < head_dim) dot = fmaf(q1, bf16_bits_to_f32(sh_k[j][d1]), dot);
                if (d2 < head_dim) dot = fmaf(q2, bf16_bits_to_f32(sh_k[j][d2]), dot);
                if (d3 < head_dim) dot = fmaf(q3, bf16_bits_to_f32(sh_k[j][d3]), dot);
                dot = warp_allreduce_sum(dot);

                const float score = dot * scale;
                const float m_new = fmaxf(m_i, score);
                const float alpha = expf(m_i - m_new);
                const float p = expf(score - m_new);
                l_i = fmaf(l_i, alpha, p);

                if (d0 < head_dim) o0 = fmaf(o0, alpha, p * bf16_bits_to_f32(sh_v[j][d0]));
                if (d1 < head_dim) o1 = fmaf(o1, alpha, p * bf16_bits_to_f32(sh_v[j][d1]));
                if (d2 < head_dim) o2 = fmaf(o2, alpha, p * bf16_bits_to_f32(sh_v[j][d2]));
                if (d3 < head_dim) o3 = fmaf(o3, alpha, p * bf16_bits_to_f32(sh_v[j][d3]));
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (row_in_range) {
        const int64_t out_base =
            (q_row * static_cast<int64_t>(num_heads_q) + static_cast<int64_t>(h_q)) *
            static_cast<int64_t>(head_dim);
        if (row_valid) {
            const float inv_l = 1.0f / l_i;
            if (d0 < head_dim) out_bf16[out_base + d0] = f32_to_bf16_bits(o0 * inv_l);
            if (d1 < head_dim) out_bf16[out_base + d1] = f32_to_bf16_bits(o1 * inv_l);
            if (d2 < head_dim) out_bf16[out_base + d2] = f32_to_bf16_bits(o2 * inv_l);
            if (d3 < head_dim) out_bf16[out_base + d3] = f32_to_bf16_bits(o3 * inv_l);
            if (lse_out_f32 != nullptr && lane == 0) {
                lse_out_f32[q_row * static_cast<int64_t>(num_heads_q) + h_q] = m_i + logf(l_i);
            }
        } else {
            if (d0 < head_dim) out_bf16[out_base + d0] = 0u;
            if (d1 < head_dim) out_bf16[out_base + d1] = 0u;
            if (d2 < head_dim) out_bf16[out_base + d2] = 0u;
            if (d3 < head_dim) out_bf16[out_base + d3] = 0u;
            if (lse_out_f32 != nullptr && lane == 0) {
                lse_out_f32[q_row * static_cast<int64_t>(num_heads_q) + h_q] = 0.0f;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// FlashAttention-style Tiled Smooth-K FP8 E4M3 Bidirectional GQA + Shifted Sinks
//   - 4 query warps per 128-thread block, Bc = 32 FP8 KV tile in 10 KiB static SMEM
//   - Zero register spills, 100% 64-bit int64_t indexing
// -----------------------------------------------------------------------------
__global__ void k_flash_attn_fp8_e4m3(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_scales_f32,
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scales_f32,
    const uint8_t* __restrict__ v_fp8,
    const float* __restrict__ v_scales_f32,
    const float* __restrict__ sinks_eff_f32,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_total_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    int32_t block_size) {
    __shared__ uint8_t sh_k[kTileBc][kMaxHeadDim];
    __shared__ uint8_t sh_v[kTileBc][kMaxHeadDim];
    __shared__ float sh_ks[kTileBc][kMaxFp8BlocksPerHead];
    __shared__ float sh_vs[kTileBc][kMaxFp8BlocksPerHead];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t q_row =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kAttnWarps) +
        static_cast<int64_t>(warp);
    const int32_t h_q = static_cast<int32_t>(blockIdx.y);
    const int32_t group_size = num_heads_q / num_heads_kv;
    const int32_t h_kv = h_q / group_size;
    const int32_t blocks_per_head = head_dim / block_size;

    const bool row_in_range = (q_row < q_rows);
    const bool row_valid = (q_row < valid_rows);

    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;
    const int b0 = d0 / block_size;
    const int b1 = d1 / block_size;
    const int b2 = d2 / block_size;
    const int b3 = d3 / block_size;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    float m_i = 0.0f;
    if (row_valid) {
        const int64_t q_row_head =
            q_row * static_cast<int64_t>(num_heads_q) + static_cast<int64_t>(h_q);
        const int64_t q_base = q_row_head * static_cast<int64_t>(head_dim);
        const int64_t qs_base = q_row_head * static_cast<int64_t>(blocks_per_head);
        if (d0 < head_dim) q0 = fp8_e4m3_to_f32(q_fp8[q_base + d0]) * q_scales_f32[qs_base + b0];
        if (d1 < head_dim) q1 = fp8_e4m3_to_f32(q_fp8[q_base + d1]) * q_scales_f32[qs_base + b1];
        if (d2 < head_dim) q2 = fp8_e4m3_to_f32(q_fp8[q_base + d2]) * q_scales_f32[qs_base + b2];
        if (d3 < head_dim) q3 = fp8_e4m3_to_f32(q_fp8[q_base + d3]) * q_scales_f32[qs_base + b3];
        m_i = sinks_eff_f32[q_row_head];
    }

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float l_i = 1.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int64_t kv_row_stride =
        static_cast<int64_t>(num_heads_kv) * static_cast<int64_t>(head_dim);
    const int64_t kv_head_off = static_cast<int64_t>(h_kv) * static_cast<int64_t>(head_dim);
    const int col = threadIdx.x;

    for (int64_t tile_start = 0; tile_start < kv_total_rows; tile_start += kTileBc) {
        const int64_t rem = kv_total_rows - tile_start;
        const int tile_len = (rem < kTileBc) ? static_cast<int>(rem) : kTileBc;

        if (col < head_dim) {
            for (int j = 0; j < tile_len; ++j) {
                const int64_t kv_idx = tile_start + static_cast<int64_t>(j);
                const int64_t off = kv_idx * kv_row_stride + kv_head_off + col;
                sh_k[j][col] = k_fp8[off];
                sh_v[j][col] = v_fp8[off];
            }
        }
        if (col < blocks_per_head) {
            for (int j = 0; j < tile_len; ++j) {
                const int64_t kv_idx = tile_start + static_cast<int64_t>(j);
                const int64_t rh = kv_idx * static_cast<int64_t>(num_heads_kv) + h_kv;
                const int64_t s_off = rh * static_cast<int64_t>(blocks_per_head) + col;
                sh_ks[j][col] = k_scales_f32[s_off];
                sh_vs[j][col] = v_scales_f32[s_off];
            }
        }
        __syncthreads();

        if (row_valid) {
            for (int j = 0; j < tile_len; ++j) {
                float dot = 0.0f;
                if (d0 < head_dim) dot = fmaf(q0, fp8_e4m3_to_f32(sh_k[j][d0]) * sh_ks[j][b0], dot);
                if (d1 < head_dim) dot = fmaf(q1, fp8_e4m3_to_f32(sh_k[j][d1]) * sh_ks[j][b1], dot);
                if (d2 < head_dim) dot = fmaf(q2, fp8_e4m3_to_f32(sh_k[j][d2]) * sh_ks[j][b2], dot);
                if (d3 < head_dim) dot = fmaf(q3, fp8_e4m3_to_f32(sh_k[j][d3]) * sh_ks[j][b3], dot);
                dot = warp_allreduce_sum(dot);

                const float score = dot * scale;
                const float m_new = fmaxf(m_i, score);
                const float alpha = expf(m_i - m_new);
                const float p = expf(score - m_new);
                l_i = fmaf(l_i, alpha, p);

                if (d0 < head_dim) {
                    o0 = fmaf(o0, alpha, p * fp8_e4m3_to_f32(sh_v[j][d0]) * sh_vs[j][b0]);
                }
                if (d1 < head_dim) {
                    o1 = fmaf(o1, alpha, p * fp8_e4m3_to_f32(sh_v[j][d1]) * sh_vs[j][b1]);
                }
                if (d2 < head_dim) {
                    o2 = fmaf(o2, alpha, p * fp8_e4m3_to_f32(sh_v[j][d2]) * sh_vs[j][b2]);
                }
                if (d3 < head_dim) {
                    o3 = fmaf(o3, alpha, p * fp8_e4m3_to_f32(sh_v[j][d3]) * sh_vs[j][b3]);
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (row_in_range) {
        const int64_t out_base =
            (q_row * static_cast<int64_t>(num_heads_q) + static_cast<int64_t>(h_q)) *
            static_cast<int64_t>(head_dim);
        if (row_valid) {
            const float inv_l = 1.0f / l_i;
            if (d0 < head_dim) out_bf16[out_base + d0] = f32_to_bf16_bits(o0 * inv_l);
            if (d1 < head_dim) out_bf16[out_base + d1] = f32_to_bf16_bits(o1 * inv_l);
            if (d2 < head_dim) out_bf16[out_base + d2] = f32_to_bf16_bits(o2 * inv_l);
            if (d3 < head_dim) out_bf16[out_base + d3] = f32_to_bf16_bits(o3 * inv_l);
            if (lse_out_f32 != nullptr && lane == 0) {
                lse_out_f32[q_row * static_cast<int64_t>(num_heads_q) + h_q] = m_i + logf(l_i);
            }
        } else {
            if (d0 < head_dim) out_bf16[out_base + d0] = 0u;
            if (d1 < head_dim) out_bf16[out_base + d1] = 0u;
            if (d2 < head_dim) out_bf16[out_base + d2] = 0u;
            if (d3 < head_dim) out_bf16[out_base + d3] = 0u;
            if (lse_out_f32 != nullptr && lane == 0) {
                lse_out_f32[q_row * static_cast<int64_t>(num_heads_q) + h_q] = 0.0f;
            }
        }
    }
}

static inline int check_cuda(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

static inline int check_cublas(cublasStatus_t st) {
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (10000 + static_cast<int>(st));
}

// -----------------------------------------------------------------------------
// Bounded Fixed-Capacity LRU Cache for cuBLASLt Matmul Descriptors & Heuristics
//   - Embedded directly in Magi2RuntimeContext (ZERO heap allocs in steady state)
//   - Keyed by static (m, n, k, dtype, transa, transb, epilogue, ws_bytes)
//   - Cleanly destroys evicted descriptors (ZERO leaks on eviction or context destroy)
// -----------------------------------------------------------------------------
constexpr int kCublasLtCacheCapacity = 128;

struct CublasLtPlanKey {
    int64_t m;
    int64_t n;
    int64_t k;
    uint32_t dtype;
    uint32_t transa;
    uint32_t transb;
    uint32_t epilogue;
    uint64_t ws_bytes;

    bool operator==(const CublasLtPlanKey& o) const {
        return m == o.m && n == o.n && k == o.k && dtype == o.dtype &&
               transa == o.transa && transb == o.transb && epilogue == o.epilogue &&
               ws_bytes == o.ws_bytes;
    }
};

struct CublasLtPlanValue {
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t b_desc;
    cublasLtMatrixLayout_t a_desc;
    cublasLtMatrixLayout_t c_desc;
    cublasLtMatmulAlgo_t algo;
};

template <typename KeyT, typename ValT, int Capacity>
struct FixedLruCache {
    bool valid[Capacity];
    uint64_t ticks[Capacity];
    KeyT keys[Capacity];
    ValT vals[Capacity];
    uint64_t clock;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint32_t entries;

    void init() {
        for (int i = 0; i < Capacity; ++i) {
            valid[i] = false;
            ticks[i] = 0ull;
        }
        clock = 0ull;
        hits = 0ull;
        misses = 0ull;
        evictions = 0ull;
        entries = 0u;
    }

    int find_and_touch(const KeyT& key) {
        for (int i = 0; i < Capacity; ++i) {
            if (valid[i] && keys[i] == key) {
                ticks[i] = ++clock;
                ++hits;
                return i;
            }
        }
        return -1;
    }

    template <typename DestroyFn>
    int insert_slot(const KeyT& key, const ValT& val, DestroyFn&& on_evict) {
        int slot = -1;
        for (int i = 0; i < Capacity; ++i) {
            if (!valid[i]) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            slot = 0;
            uint64_t oldest = ticks[0];
            for (int i = 1; i < Capacity; ++i) {
                if (ticks[i] < oldest) {
                    oldest = ticks[i];
                    slot = i;
                }
            }
            on_evict(vals[slot]);
            ++evictions;
        } else {
            ++entries;
        }
        valid[slot] = true;
        keys[slot] = key;
        vals[slot] = val;
        ticks[slot] = ++clock;
        ++misses;
        return slot;
    }

    template <typename DestroyFn>
    void clear(DestroyFn&& on_destroy) {
        for (int i = 0; i < Capacity; ++i) {
            if (valid[i]) {
                on_destroy(vals[i]);
                valid[i] = false;
                ticks[i] = 0ull;
            }
        }
        entries = 0u;
    }
};

static void destroy_cublaslt_plan_value(CublasLtPlanValue& v) {
    if (v.c_desc != nullptr) {
        cublasLtMatrixLayoutDestroy(v.c_desc);
        v.c_desc = nullptr;
    }
    if (v.a_desc != nullptr) {
        cublasLtMatrixLayoutDestroy(v.a_desc);
        v.a_desc = nullptr;
    }
    if (v.b_desc != nullptr) {
        cublasLtMatrixLayoutDestroy(v.b_desc);
        v.b_desc = nullptr;
    }
    if (v.op_desc != nullptr) {
        cublasLtMatmulDescDestroy(v.op_desc);
        v.op_desc = nullptr;
    }
}

}  // namespace

struct Magi2RuntimeContext {
    int32_t device_id;
    cudaStream_t stream;
    cudaStream_t aux_stream;
    cublasLtHandle_t cublas_lt;
    cublasLtMatmulPreference_t cublas_pref;
    void* workspace_ptr;
    Magi2WorkspacePlan plan;
    std::mutex cublas_cache_mu;
    FixedLruCache<CublasLtPlanKey, CublasLtPlanValue, kCublasLtCacheCapacity> cublas_cache;
};

namespace {

static int get_or_create_cublaslt_plan(
    Magi2RuntimeContext* ctx,
    const CublasLtPlanKey& key,
    CublasLtPlanValue* out_val) {
    std::lock_guard<std::mutex> lock(ctx->cublas_cache_mu);
    const int hit_idx = ctx->cublas_cache.find_and_touch(key);
    if (hit_idx >= 0) {
        *out_val = ctx->cublas_cache.vals[hit_idx];
        return 0;
    }

    CublasLtPlanValue val{};
    int rc = check_cublas(cublasLtMatmulDescCreate(&val.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    if (rc != 0) return rc;

    const cublasOperation_t trans_a = static_cast<cublasOperation_t>(key.transa);
    const cublasOperation_t trans_b = static_cast<cublasOperation_t>(key.transb);
    const cublasLtEpilogue_t epilogue = static_cast<cublasLtEpilogue_t>(key.epilogue);
    const cudaDataType_t dtype = static_cast<cudaDataType_t>(key.dtype);

    rc = check_cublas(cublasLtMatmulDescSetAttribute(
        val.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    if (rc == 0) {
        rc = check_cublas(cublasLtMatmulDescSetAttribute(
            val.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    }
    if (rc == 0 && epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
        rc = check_cublas(cublasLtMatmulDescSetAttribute(
            val.op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    }

    // Col-major view of row-major C[m,n] = A[m,k] @ B[n,k]^T:
    //   C_cm[n,m] = B_cm[k,n]^T @ A_cm[k,m]
    if (rc == 0) rc = check_cublas(cublasLtMatrixLayoutCreate(&val.b_desc, dtype, key.k, key.n, key.k));
    if (rc == 0) rc = check_cublas(cublasLtMatrixLayoutCreate(&val.a_desc, dtype, key.k, key.m, key.k));
    if (rc == 0) rc = check_cublas(cublasLtMatrixLayoutCreate(&val.c_desc, dtype, key.n, key.m, key.n));

    if (rc == 0) {
        cublasLtMatmulHeuristicResult_t results[4]{};
        int returned_results = 0;
        rc = check_cublas(cublasLtMatmulAlgoGetHeuristic(
            ctx->cublas_lt, val.op_desc, val.b_desc, val.a_desc, val.c_desc, val.c_desc,
            ctx->cublas_pref, 4, results, &returned_results));
        if (rc == 0) {
            bool found = false;
            for (int i = 0; i < returned_results; ++i) {
                if (results[i].state == CUBLAS_STATUS_SUCCESS &&
                    results[i].workspaceSize <= static_cast<size_t>(key.ws_bytes)) {
                    val.algo = results[i].algo;
                    found = true;
                    break;
                }
            }
            if (!found) {
                rc = -20;
            }
        }
    }

    if (rc != 0) {
        destroy_cublaslt_plan_value(val);
        return rc;
    }

    const int slot = ctx->cublas_cache.insert_slot(key, val, destroy_cublaslt_plan_value);
    *out_val = ctx->cublas_cache.vals[slot];
    return 0;
}

}  // namespace

struct Magi2MoeCubinHandle {
    CudaDriverApi api;
    CUmodule module;
    CUfunction fn_route;
    CUfunction fn_scan;
    CUfunction fn_scatter;
    CUfunction fn_fc1;
    CUfunction fn_fc2;
    CUfunction fn_combine;
    CUfunction fn_trailer;
    CUfunction fn_finish;
    int32_t device_id;
    int32_t sm;
};

extern "C" {

void magi2_runtime_abi_info(
    uint32_t* out_abi_version,
    uint32_t* out_spec_size,
    uint32_t* out_plan_size,
    uint32_t* out_moe_args_size) {
    if (out_abi_version) *out_abi_version = MAGI2_RUNTIME_ABI_VERSION;
    if (out_spec_size) *out_spec_size = static_cast<uint32_t>(sizeof(Magi2WorkspaceSpec));
    if (out_plan_size) *out_plan_size = static_cast<uint32_t>(sizeof(Magi2WorkspacePlan));
    if (out_moe_args_size) *out_moe_args_size = static_cast<uint32_t>(sizeof(CubinArgs));
}

uint64_t magi2_moe_cubin_scratch_bytes(uint32_t heads, uint32_t admitted_rows) {
    CubinScratch s{};
    return compute_cubin_scratch_layout(heads, admitted_rows, 0u, s);
}

uint64_t magi2_moe_required_scratch_bytes(uint32_t admitted_rows, uint32_t active_heads) {
    if (admitted_rows == 0u || active_heads == 0u || active_heads > MAGI_MOE_MAX_HEADS) {
        return 0ull;
    }
    const uint64_t b = static_cast<uint64_t>(admitted_rows);
    const uint64_t h = static_cast<uint64_t>(active_heads);
    uint64_t u = 0ull, p_route = 0ull, tail_pad = 0ull, d_raw = 0ull, d_plus = 0ull;
    if (!checked_mul_u64(b, h, &u)) return 0ull;
    if (!checked_mul_u64(u, 8ull, &p_route)) return 0ull;
    if (!checked_mul_u64(63ull * 256ull, h, &tail_pad)) return 0ull;
    if (!checked_add_u64(p_route, tail_pad, &d_raw)) return 0ull;
    if (!checked_add_u64(d_raw, 127ull, &d_plus)) return 0ull;
    const uint64_t d = d_plus & ~127ull;

    uint64_t packed_a_hidden = 0ull, routed_out = 0ull, outer_d = 0ull;
    uint64_t route_recs = 0ull, hist_scan = 0ull, task_table = 0ull;
    if (!checked_mul_u64(1440ull, d, &packed_a_hidden)) return 0ull;
    if (!checked_mul_u64(1024ull, p_route, &routed_out)) return 0ull;
    if (!checked_mul_u64(4ull, u, &outer_d)) return 0ull;
    if (!checked_mul_u64(18ull, p_route, &route_recs)) return 0ull;
    if (!checked_mul_u64(256ull * 16ull, h, &hist_scan)) return 0ull;
    if (!checked_mul_u64(d / 64ull, 32ull, &task_table)) return 0ull;

    uint64_t sum = 0ull;
    if (!checked_add_u64(packed_a_hidden, routed_out, &sum)) return 0ull;
    if (!checked_add_u64(sum, outer_d, &sum)) return 0ull;
    if (!checked_add_u64(sum, route_recs, &sum)) return 0ull;
    if (!checked_add_u64(sum, hist_scan, &sum)) return 0ull;
    if (!checked_add_u64(sum, task_table, &sum)) return 0ull;

    uint64_t align_plus = 0ull;
    if (!checked_add_u64(sum, static_cast<uint64_t>(MAGI_MOE_WEIGHT_ALIGN) - 1ull, &align_plus)) {
        return 0ull;
    }
    return align_plus & ~(static_cast<uint64_t>(MAGI_MOE_WEIGHT_ALIGN) - 1ull);
}

int magi2_runtime_stream_create(int32_t device_id, void** out_stream) {
    if (out_stream == nullptr) return -1;
    *out_stream = nullptr;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    cudaStream_t s = nullptr;
    rc = check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    if (rc != 0) return rc;
    *out_stream = static_cast<void*>(s);
    return 0;
}

int magi2_runtime_stream_destroy(int32_t device_id, void* stream) {
    if (stream == nullptr) return 0;
    int first_err = check_cuda(cudaSetDevice(device_id));
    int rc = check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    if (rc != 0 && first_err == 0) first_err = rc;
    rc = check_cuda(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
    if (rc != 0 && first_err == 0) first_err = rc;
    return first_err;
}

int magi2_runtime_stream_synchronize(int32_t device_id, void* stream) {
    if (stream == nullptr) return -1;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    return check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

int magi2_runtime_set_device(int32_t device_id) {
    return check_cuda(cudaSetDevice(device_id));
}

int magi2_runtime_memset_zero(
    int32_t device_id,
    uint64_t device_ptr,
    uint64_t byte_len,
    void* stream) {
    if (stream == nullptr) return -1;
    if (byte_len == 0ull) return 0;
    if (device_ptr == 0ull) return -1;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    return check_cuda(cudaMemsetAsync(
        reinterpret_cast<void*>(static_cast<uintptr_t>(device_ptr)),
        0,
        static_cast<size_t>(byte_len),
        static_cast<cudaStream_t>(stream)));
}

int magi2_runtime_event_create(int32_t device_id, int32_t enable_timing, void** out_event) {
    if (out_event == nullptr) return -1;
    *out_event = nullptr;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    cudaEvent_t ev = nullptr;
    const unsigned int flags = (enable_timing != 0) ? cudaEventDefault : cudaEventDisableTiming;
    rc = check_cuda(cudaEventCreateWithFlags(&ev, flags));
    if (rc != 0) return rc;
    *out_event = static_cast<void*>(ev);
    return 0;
}

int magi2_runtime_event_destroy(int32_t device_id, void* event) {
    if (event == nullptr) return 0;
    int first_err = check_cuda(cudaSetDevice(device_id));
    int rc = check_cuda(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
    if (rc != 0 && first_err == 0) first_err = rc;
    return first_err;
}

int magi2_runtime_event_record(int32_t device_id, void* event, void* stream) {
    if (event == nullptr || stream == nullptr) return -1;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    return check_cuda(cudaEventRecord(
        static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream)));
}

int magi2_runtime_stream_wait_event(int32_t device_id, void* stream, void* event) {
    if (stream == nullptr || event == nullptr) return -1;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    return check_cuda(cudaStreamWaitEvent(
        static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event), 0u));
}

int magi2_runtime_event_synchronize(int32_t device_id, void* event) {
    if (event == nullptr) return -1;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    return check_cuda(cudaEventSynchronize(static_cast<cudaEvent_t>(event)));
}

int magi2_runtime_event_elapsed_ms(void* start_event, void* stop_event, float* out_ms) {
    if (start_event == nullptr || stop_event == nullptr || out_ms == nullptr) return -1;
    *out_ms = 0.0f;
    return check_cuda(cudaEventElapsedTime(
        out_ms, static_cast<cudaEvent_t>(start_event), static_cast<cudaEvent_t>(stop_event)));
}

int magi2_runtime_host_alloc_pinned(uint64_t byte_len, void** out_host_ptr) {
    if (out_host_ptr == nullptr || byte_len == 0ull) return -1;
    *out_host_ptr = nullptr;
    return check_cuda(cudaHostAlloc(
        out_host_ptr, static_cast<size_t>(byte_len), cudaHostAllocDefault));
}

int magi2_runtime_host_free_pinned(void* host_ptr) {
    if (host_ptr == nullptr) return 0;
    return check_cuda(cudaFreeHost(host_ptr));
}

int magi2_runtime_plan_workspace(
    const Magi2WorkspaceSpec* spec,
    Magi2WorkspacePlan* out_plan) {
    if (spec == nullptr || out_plan == nullptr) return -1;
    if (spec->max_local_rows == 0ull || spec->max_total_rows == 0ull ||
        spec->hidden_dim == 0u || spec->num_heads_q == 0u || spec->num_heads_kv == 0u ||
        spec->head_dim == 0u || spec->head_dim > static_cast<uint32_t>(kMaxHeadDim) ||
        (spec->num_heads_q % spec->num_heads_kv) != 0u || spec->rtx_count == 0u) {
        return -2;
    }

    Magi2WorkspacePlan p{};
    uint64_t cursor = 0ull;
    auto push = [&](uint64_t bytes, uint64_t* dst_off) -> bool {
        const uint64_t aligned = align_up_256(cursor);
        if (aligned < cursor) return false;
        uint64_t next = 0ull;
        if (!checked_add_u64(aligned, bytes, &next)) return false;
        *dst_off = aligned;
        cursor = next;
        return true;
    };

    const uint64_t cublas_ws = (spec->cublas_workspace_bytes > 0ull)
        ? align_up_256(spec->cublas_workspace_bytes)
        : MAGI2_DEFAULT_CUBLASLT_WORKSPACE_BYTES;
    p.cublas_ws_bytes = cublas_ws;
    if (!push(cublas_ws, &p.cublas_ws_offset)) return -3;

    const uint64_t s_loc = spec->max_local_rows;
    const uint64_t s_tot = spec->max_total_rows;
    const uint64_t s_kv = (spec->max_kv_rows > s_tot) ? spec->max_kv_rows : s_tot;
    const uint64_t hdim = static_cast<uint64_t>(spec->hidden_dim);
    const uint64_t wide = 4ull * hdim;
    const uint64_t q_dim = static_cast<uint64_t>(spec->num_heads_q) * static_cast<uint64_t>(spec->head_dim);
    const uint64_t kv_dim = static_cast<uint64_t>(spec->num_heads_kv) * static_cast<uint64_t>(spec->head_dim);
    const uint64_t qkv_dim = q_dim + 2ull * kv_dim;

    uint64_t tmp = 0ull;
    // 4-stream residual ping-pong (2 copies)
    if (!checked_mul_u64(s_loc, wide * 2ull, &tmp)) return -3;
    if (!push(tmp, &p.residual_a_offset)) return -3;
    if (!push(tmp, &p.residual_b_offset)) return -3;

    // Branch inp, out, norm ([s_loc, hidden_dim] BF16)
    if (!checked_mul_u64(s_loc, hdim * 2ull, &tmp)) return -3;
    if (!push(tmp, &p.branch_inp_offset)) return -3;
    if (!push(tmp, &p.branch_out_offset)) return -3;
    if (!push(tmp, &p.branch_norm_offset)) return -3;

    // Attention QKV, QK-norm F32, RoPE BF16, V BF16, Attn out BF16, LSE F32, Gate F32
    if (!checked_mul_u64(s_loc, qkv_dim * 2ull, &tmp)) return -3;
    if (!push(tmp, &p.qkv_bf16_offset)) return -3;
    if (!checked_mul_u64(s_loc, q_dim * 4ull, &tmp)) return -3;
    if (!push(tmp, &p.q_norm_f32_offset)) return -3;
    if (!checked_mul_u64(s_loc, kv_dim * 4ull, &tmp)) return -3;
    if (!push(tmp, &p.k_norm_f32_offset)) return -3;
    if (!checked_mul_u64(s_tot, q_dim * 2ull, &tmp)) return -3;
    if (!push(tmp, &p.q_rope_bf16_offset)) return -3;
    if (!checked_mul_u64(s_kv, kv_dim * 2ull, &tmp)) return -3;
    if (!push(tmp, &p.k_rope_bf16_offset)) return -3;
    if (!push(tmp, &p.v_seq_bf16_offset)) return -3;
    if (!checked_mul_u64(s_tot, q_dim * 2ull, &tmp)) return -3;
    if (!push(tmp, &p.attn_out_bf16_offset)) return -3;
    if (!checked_mul_u64(s_tot, static_cast<uint64_t>(spec->num_heads_q) * 4ull, &tmp)) return -3;
    if (!push(tmp, &p.lse_f32_offset)) return -3;
    if (!checked_mul_u64(s_loc, static_cast<uint64_t>(spec->num_heads_q) * 4ull, &tmp)) return -3;
    if (!push(tmp, &p.gate_f32_offset)) return -3;

    // Smooth-K FP8 E4M3 buffers (Q/K/V FP8 + per-block scales + Smooth-K mean + shifted sinks)
    const uint64_t fp8_blocks_per_head = (spec->head_dim >= 128u) ? (spec->head_dim / 128u) : 1ull;
    if (!push(kv_dim * 4ull, &p.smooth_k_mean_f32_offset)) return -3;
    if (!checked_mul_u64(s_tot, static_cast<uint64_t>(spec->num_heads_q) * 4ull, &tmp)) return -3;
    if (!push(tmp, &p.sinks_eff_f32_offset)) return -3;
    if (!checked_mul_u64(s_tot, q_dim, &tmp)) return -3;
    if (!push(tmp, &p.fp8_q_offset)) return -3;
    if (!checked_mul_u64(s_kv, kv_dim, &tmp)) return -3;
    if (!push(tmp, &p.fp8_k_offset)) return -3;
    if (!push(tmp, &p.fp8_v_offset)) return -3;
    if (!checked_mul_u64(s_tot, static_cast<uint64_t>(spec->num_heads_q) * fp8_blocks_per_head * 4ull, &tmp)) return -3;
    if (!push(tmp, &p.fp8_q_scales_offset)) return -3;
    if (!checked_mul_u64(s_kv, static_cast<uint64_t>(spec->num_heads_kv) * fp8_blocks_per_head * 4ull, &tmp)) return -3;
    if (!push(tmp, &p.fp8_k_scales_offset)) return -3;
    if (!push(tmp, &p.fp8_v_scales_offset)) return -3;

    // mHC buffers
    if (!checked_mul_u64(s_loc, 4ull, &tmp) || !push(tmp, &p.mhc_rms_inv_f32_offset)) return -3;
    if (!checked_mul_u64(s_loc, 24ull * 4ull, &tmp) || !push(tmp, &p.mhc_logits_f32_offset)) return -3;
    if (!checked_mul_u64(s_loc, 4ull * 2ull, &tmp) || !push(tmp, &p.mhc_h_post_bf16_offset)) return -3;
    if (!checked_mul_u64(s_loc, 16ull * 2ull, &tmp) || !push(tmp, &p.mhc_h_res_bf16_offset)) return -3;

    // Row-chunked mm_layer MLP buffers + BF16->F32 GEMM cast staging (bounded by mm_chunk_rows!)
    const uint64_t mm_chunk = (spec->mm_chunk_rows > 0u) ? static_cast<uint64_t>(spec->mm_chunk_rows) : 8192ull;
    const uint64_t inter = static_cast<uint64_t>(spec->inter_dim);
    if (!checked_mul_u64(mm_chunk, 2ull * inter * 2ull, &tmp)) return -3;
    if (!push(tmp, &p.mm_gate_up_bf16_offset)) return -3;
    if (!checked_mul_u64(mm_chunk, inter * 2ull, &tmp)) return -3;
    if (!push(tmp, &p.mm_act_bf16_offset)) return -3;
    // Cast tile for BF16xF32 GEMM (e.g., mHC proj [mm_chunk, wide] or linear_g [mm_chunk, hdim])
    if (!checked_mul_u64(mm_chunk, wide * 4ull, &tmp)) return -3;
    if (!push(tmp, &p.f32_gemm_cast_offset)) return -3;

    // MoE split/merged wave buffers, authoritative ABI scratch, and dedicated local-head packed IO
    const uint64_t wave_cap = (spec->moe_wave_cap > 0u) ? static_cast<uint64_t>(spec->moe_wave_cap) : 8192ull;
    uint64_t split_bytes = 0ull;
    if (!checked_mul_u64(wave_cap, 16ull * 512ull * 2ull, &split_bytes)) return -3;
    if (!push(split_bytes, &p.moe_split_bf16_offset)) return -3;
    if (!push(split_bytes, &p.moe_merged_bf16_offset)) return -3;

    if (spec->local_moe_heads > 0u) {
        if (wave_cap > 16384ull || spec->local_moe_heads > MAGI_MOE_MAX_HEADS) return -4;
        const uint64_t req_s = magi2_moe_required_scratch_bytes(
            static_cast<uint32_t>(wave_cap), spec->local_moe_heads);
        const uint64_t cubin_s = magi2_moe_cubin_scratch_bytes(
            spec->local_moe_heads, static_cast<uint32_t>(wave_cap));
        if (req_s == 0ull || cubin_s == 0ull || cubin_s > req_s) return -4;
        p.moe_scratch_bytes = req_s;
        if (!push(req_s, &p.moe_scratch_offset)) return -3;

        uint64_t local_io_raw = 0ull;
        if (!checked_mul_u64(wave_cap, static_cast<uint64_t>(spec->local_moe_heads) * 512ull * 2ull, &local_io_raw)) {
            return -3;
        }
        const uint64_t local_io = align_up_256(local_io_raw);
        if (local_io < local_io_raw) return -3;
        p.moe_local_io_bytes = local_io;
        if (!push(local_io, &p.moe_local_in_offset)) return -3;
        if (!push(local_io, &p.moe_local_out_offset)) return -3;
    } else {
        p.moe_scratch_bytes = 0ull;
        p.moe_scratch_offset = align_up_256(cursor);
        p.moe_local_io_bytes = 0ull;
        p.moe_local_in_offset = align_up_256(cursor);
        p.moe_local_out_offset = align_up_256(cursor);
    }
    if (!push(static_cast<uint64_t>(sizeof(MagiMoeV1DeviceStatus)), &p.moe_status_offset)) return -3;

    // 2x RTX Ulysses SP2 P2P staging buffers (0 on single-RTX)
    if (spec->rtx_count >= 2u) {
        if (!checked_mul_u64(s_loc, (qkv_dim + q_dim) * 2ull, &tmp)) return -3;
        p.p2p_staging_bytes = tmp;
        if (!push(tmp, &p.p2p_staging_tx_offset)) return -3;
        if (!push(tmp, &p.p2p_staging_rx_offset)) return -3;
    } else {
        p.p2p_staging_bytes = 0ull;
        p.p2p_staging_tx_offset = align_up_256(cursor);
        p.p2p_staging_rx_offset = align_up_256(cursor);
    }

    uint64_t perm_bytes = 0ull, rope_bytes = 0ull, moe_aux_bytes = 0ull;
    if (!checked_mul_u64(s_tot, 4ull, &perm_bytes) ||
        !checked_mul_u64(s_tot, 96ull * 4ull, &rope_bytes) ||
        !checked_mul_u64(s_loc, hdim * 2ull, &moe_aux_bytes)) {
        return -3;
    }
    if (!push(perm_bytes, &p.perm_i32_offset) ||
        !push(perm_bytes, &p.inv_perm_i32_offset) ||
        !push(rope_bytes, &p.rope_96_f32_offset) ||
        !push(perm_bytes, &p.raw_t_f32_offset) ||
        !push(moe_aux_bytes, &p.moe_shared_out_offset) ||
        !push(moe_aux_bytes, &p.moe_specific_out_offset)) {
        return -3;
    }

    p.total_bytes = align_up_256(cursor);
    *out_plan = p;
    return 0;
}

int magi2_runtime_create(
    int32_t device_id,
    const Magi2WorkspaceSpec* spec,
    Magi2RuntimeContext** out_ctx) {
    if (spec == nullptr || out_ctx == nullptr) return -1;
    *out_ctx = nullptr;

    Magi2WorkspacePlan plan{};
    const int plan_rc = magi2_runtime_plan_workspace(spec, &plan);
    if (plan_rc != 0) return plan_rc;

    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;

    Magi2RuntimeContext* ctx = new (std::nothrow) Magi2RuntimeContext{};
    if (ctx == nullptr) return -12;
    ctx->device_id = device_id;
    ctx->plan = plan;
    ctx->cublas_cache.init();

    rc = check_cuda(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking));
    if (rc != 0) {
        delete ctx;
        return rc;
    }

    rc = check_cuda(cudaStreamCreateWithFlags(&ctx->aux_stream, cudaStreamNonBlocking));
    if (rc != 0) {
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return rc;
    }

    rc = check_cublas(cublasLtCreate(&ctx->cublas_lt));
    if (rc != 0) {
        cudaStreamDestroy(ctx->aux_stream);
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return rc;
    }

    rc = check_cublas(cublasLtMatmulPreferenceCreate(&ctx->cublas_pref));
    if (rc == 0) {
        const size_t ws_bytes = static_cast<size_t>(plan.cublas_ws_bytes);
        rc = check_cublas(cublasLtMatmulPreferenceSetAttribute(
            ctx->cublas_pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
    }
    if (rc != 0) {
        if (ctx->cublas_pref != nullptr) cublasLtMatmulPreferenceDestroy(ctx->cublas_pref);
        cublasLtDestroy(ctx->cublas_lt);
        cudaStreamDestroy(ctx->aux_stream);
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return rc;
    }

    rc = check_cuda(cudaMalloc(&ctx->workspace_ptr, static_cast<size_t>(plan.total_bytes)));
    if (rc != 0) {
        cublasLtMatmulPreferenceDestroy(ctx->cublas_pref);
        cublasLtDestroy(ctx->cublas_lt);
        cudaStreamDestroy(ctx->aux_stream);
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return rc;
    }

    *out_ctx = ctx;
    return 0;
}

int magi2_runtime_destroy(Magi2RuntimeContext* ctx) {
    if (ctx == nullptr) return 0;
    int first_err = 0;
    int rc = check_cuda(cudaSetDevice(ctx->device_id));
    if (rc != 0 && first_err == 0) first_err = rc;

    if (ctx->aux_stream != nullptr) {
        rc = check_cuda(cudaStreamSynchronize(ctx->aux_stream));
        if (rc != 0 && first_err == 0) first_err = rc;
    }
    if (ctx->stream != nullptr) {
        rc = check_cuda(cudaStreamSynchronize(ctx->stream));
        if (rc != 0 && first_err == 0) first_err = rc;
    }
    {
        std::lock_guard<std::mutex> lock(ctx->cublas_cache_mu);
        ctx->cublas_cache.clear(destroy_cublaslt_plan_value);
    }
    if (ctx->cublas_pref != nullptr) {
        rc = check_cublas(cublasLtMatmulPreferenceDestroy(ctx->cublas_pref));
        if (rc != 0 && first_err == 0) first_err = rc;
        ctx->cublas_pref = nullptr;
    }
    if (ctx->workspace_ptr != nullptr) {
        rc = check_cuda(cudaFree(ctx->workspace_ptr));
        if (rc != 0 && first_err == 0) first_err = rc;
        ctx->workspace_ptr = nullptr;
    }
    if (ctx->cublas_lt != nullptr) {
        rc = check_cublas(cublasLtDestroy(ctx->cublas_lt));
        if (rc != 0 && first_err == 0) first_err = rc;
        ctx->cublas_lt = nullptr;
    }
    if (ctx->aux_stream != nullptr) {
        rc = check_cuda(cudaStreamDestroy(ctx->aux_stream));
        if (rc != 0 && first_err == 0) first_err = rc;
        ctx->aux_stream = nullptr;
    }
    if (ctx->stream != nullptr) {
        rc = check_cuda(cudaStreamDestroy(ctx->stream));
        if (rc != 0 && first_err == 0) first_err = rc;
        ctx->stream = nullptr;
    }
    delete ctx;
    return first_err;
}

void* magi2_runtime_stream(Magi2RuntimeContext* ctx) {
    return (ctx != nullptr) ? static_cast<void*>(ctx->stream) : nullptr;
}

void* magi2_runtime_aux_stream(Magi2RuntimeContext* ctx) {
    return (ctx != nullptr) ? static_cast<void*>(ctx->aux_stream) : nullptr;
}

int magi2_runtime_cublas_cache_stats(
    const Magi2RuntimeContext* ctx,
    uint64_t* out_hits,
    uint64_t* out_misses,
    uint64_t* out_evictions,
    uint32_t* out_entries) {
    if (ctx == nullptr) return -1;
    std::lock_guard<std::mutex> lock(const_cast<Magi2RuntimeContext*>(ctx)->cublas_cache_mu);
    if (out_hits) *out_hits = ctx->cublas_cache.hits;
    if (out_misses) *out_misses = ctx->cublas_cache.misses;
    if (out_evictions) *out_evictions = ctx->cublas_cache.evictions;
    if (out_entries) *out_entries = ctx->cublas_cache.entries;
    return 0;
}

int magi2_runtime_test_cublas_lru_cpu(void) {
    FixedLruCache<CublasLtPlanKey, int, 4> cache;
    cache.init();
    int live_handles = 0;
    auto make_key = [](int64_t m, int64_t n, int64_t k, uint32_t dt) {
        return CublasLtPlanKey{m, n, k, dt, CUBLAS_OP_T, CUBLAS_OP_N, CUBLASLT_EPILOGUE_DEFAULT, 32ull << 20};
    };
    auto on_destroy = [&](int& handle_id) {
        if (handle_id > 0) {
            --live_handles;
            handle_id = 0;
        }
    };

    for (int i = 1; i <= 4; ++i) {
        const auto k = make_key(1024 * i, 6144, 6144, CUDA_R_16BF);
        if (cache.find_and_touch(k) >= 0) return -1;
        ++live_handles;
        cache.insert_slot(k, i, on_destroy);
    }
    if (cache.entries != 4u || cache.misses != 4ull || cache.hits != 0ull || live_handles != 4) {
        return -2;
    }

    // Touch key 1 so key 2 becomes LRU!
    const int h1 = cache.find_and_touch(make_key(1024, 6144, 6144, CUDA_R_16BF));
    if (h1 < 0 || cache.vals[h1] != 1 || cache.hits != 1ull) return -3;

    // Insert key 5 -> must evict key 2 and run its destructor (zero leaks!)
    ++live_handles;
    cache.insert_slot(make_key(8192, 8192, 6144, CUDA_R_32F), 5, on_destroy);
    if (cache.evictions != 1ull || cache.entries != 4u || live_handles != 4) return -4;
    if (cache.find_and_touch(make_key(2048, 6144, 6144, CUDA_R_16BF)) >= 0) return -5;
    if (cache.find_and_touch(make_key(1024, 6144, 6144, CUDA_R_16BF)) < 0) return -6;

    cache.clear(on_destroy);
    if (cache.entries != 0u || live_handles != 0) return -7;
    return 0;
}

uint64_t magi2_runtime_workspace_ptr(Magi2RuntimeContext* ctx) {
    return (ctx != nullptr) ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->workspace_ptr))
                            : 0ull;
}

int magi2_runtime_get_workspace_plan(
    const Magi2RuntimeContext* ctx,
    Magi2WorkspacePlan* out_plan) {
    if (ctx == nullptr || out_plan == nullptr) return -1;
    *out_plan = ctx->plan;
    return 0;
}

int magi2_runtime_stream_sync(Magi2RuntimeContext* ctx) {
    if (ctx == nullptr) return -1;
    return check_cuda(cudaStreamSynchronize(ctx->stream));
}

int magi2_runtime_alloc_arena(
    int32_t device_id,
    uint64_t byte_len,
    uint64_t* out_device_ptr) {
    if (out_device_ptr == nullptr || byte_len == 0ull) return -1;
    *out_device_ptr = 0ull;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    void* ptr = nullptr;
    rc = check_cuda(cudaMalloc(&ptr, static_cast<size_t>(byte_len)));
    if (rc != 0) return rc;
    *out_device_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    return 0;
}

int magi2_runtime_free_arena(int32_t device_id, uint64_t device_ptr) {
    if (device_ptr == 0ull) return 0;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    return check_cuda(cudaFree(reinterpret_cast<void*>(static_cast<uintptr_t>(device_ptr))));
}

int magi2_runtime_upload_arena_slice(
    int32_t device_id,
    uint64_t dst_device_ptr,
    uint64_t arena_offset,
    const void* host_src,
    uint64_t byte_len,
    void* stream) {
    if (stream == nullptr) return -1;
    if (byte_len == 0ull) return 0;
    if (dst_device_ptr == 0ull || host_src == nullptr) return -1;
    uint64_t dst_addr = 0ull;
    if (!checked_add_u64(dst_device_ptr, arena_offset, &dst_addr)) return -2;
    uint64_t dst_end = 0ull;
    if (!checked_add_u64(dst_addr, byte_len, &dst_end)) return -2;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    void* dst = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_addr));
    return check_cuda(cudaMemcpyAsync(
        dst, host_src, static_cast<size_t>(byte_len), cudaMemcpyHostToDevice,
        static_cast<cudaStream_t>(stream)));
}

int magi2_runtime_download_slice(
    int32_t device_id,
    void* host_dst,
    uint64_t src_device_ptr,
    uint64_t byte_len,
    void* stream) {
    if (stream == nullptr) return -1;
    if (byte_len == 0ull) return 0;
    if (host_dst == nullptr || src_device_ptr == 0ull) return -1;
    uint64_t src_end = 0ull;
    if (!checked_add_u64(src_device_ptr, byte_len, &src_end)) return -2;
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    const void* src = reinterpret_cast<const void*>(static_cast<uintptr_t>(src_device_ptr));
    return check_cuda(cudaMemcpyAsync(
        host_dst, src, static_cast<size_t>(byte_len), cudaMemcpyDeviceToHost,
        static_cast<cudaStream_t>(stream)));
}

// -----------------------------------------------------------------------------
// cuBLASLt Dense & Grouped GEMM Wrappers (Cached Heuristic + Descriptor LRU!)
// -----------------------------------------------------------------------------
int magi2_gemm_bf16_tn(
    Magi2RuntimeContext* ctx,
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    uint16_t* c_bf16,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    float beta,
    void* stream) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    if (ctx == nullptr || a_bf16 == nullptr || b_bf16 == nullptr || c_bf16 == nullptr) return -1;

    const CublasLtPlanKey key{
        m,
        n,
        k,
        static_cast<uint32_t>(CUDA_R_16BF),
        static_cast<uint32_t>(CUBLAS_OP_T),
        static_cast<uint32_t>(CUBLAS_OP_N),
        static_cast<uint32_t>(CUBLASLT_EPILOGUE_DEFAULT),
        ctx->plan.cublas_ws_bytes,
    };
    CublasLtPlanValue plan{};
    int rc = get_or_create_cublaslt_plan(ctx, key, &plan);
    if (rc != 0) return rc;

    void* ws_ptr = reinterpret_cast<uint8_t*>(ctx->workspace_ptr) + ctx->plan.cublas_ws_offset;
    const size_t ws_bytes = static_cast<size_t>(ctx->plan.cublas_ws_bytes);
    cudaStream_t cu_stream =
        (stream != nullptr) ? static_cast<cudaStream_t>(stream) : ctx->stream;
    return check_cublas(cublasLtMatmul(
        ctx->cublas_lt,
        plan.op_desc,
        &alpha,
        b_bf16,
        plan.b_desc,
        a_bf16,
        plan.a_desc,
        &beta,
        c_bf16,
        plan.c_desc,
        c_bf16,
        plan.c_desc,
        &plan.algo,
        ws_ptr,
        ws_bytes,
        cu_stream));
}

int magi2_gemm_f32_tn(
    Magi2RuntimeContext* ctx,
    const float* a_f32,
    const float* b_f32,
    const float* bias_f32,
    float* c_f32,
    int64_t m,
    int64_t n,
    int64_t k,
    void* stream) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    if (ctx == nullptr || a_f32 == nullptr || b_f32 == nullptr || c_f32 == nullptr) return -1;

    const CublasLtPlanKey key{
        m,
        n,
        k,
        static_cast<uint32_t>(CUDA_R_32F),
        static_cast<uint32_t>(CUBLAS_OP_T),
        static_cast<uint32_t>(CUBLAS_OP_N),
        static_cast<uint32_t>(CUBLASLT_EPILOGUE_DEFAULT),
        ctx->plan.cublas_ws_bytes,
    };
    CublasLtPlanValue plan{};
    int rc = get_or_create_cublaslt_plan(ctx, key, &plan);
    if (rc != 0) return rc;

    cudaStream_t cu_stream =
        (stream != nullptr) ? static_cast<cudaStream_t>(stream) : ctx->stream;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    void* ws_ptr = reinterpret_cast<uint8_t*>(ctx->workspace_ptr) + ctx->plan.cublas_ws_offset;
    const size_t ws_bytes = static_cast<size_t>(ctx->plan.cublas_ws_bytes);
    rc = check_cublas(cublasLtMatmul(
        ctx->cublas_lt,
        plan.op_desc,
        &alpha,
        b_f32,
        plan.b_desc,
        a_f32,
        plan.a_desc,
        &beta,
        c_f32,
        plan.c_desc,
        c_f32,
        plan.c_desc,
        &plan.algo,
        ws_ptr,
        ws_bytes,
        cu_stream));

    if (rc == 0 && bias_f32 != nullptr) {
        rc = magi2_f32_add_bias_inplace(c_f32, bias_f32, m, static_cast<int32_t>(n), cu_stream);
    }
    return rc;
}

int magi2_gemm_bf16_x_f32_tn(
    Magi2RuntimeContext* ctx,
    const uint16_t* a_bf16,
    const float* b_f32,
    float* c_f32,
    int64_t m,
    int64_t n,
    int64_t k,
    void* stream) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    if (ctx == nullptr || a_bf16 == nullptr || b_f32 == nullptr || c_f32 == nullptr) return -1;

    void* cu_stream = (stream != nullptr) ? stream : static_cast<void*>(ctx->stream);
    // Direct BF16-read x FP32-weight fast paths for MAGI-2 skinny projections (N=24 mHC, N=64 linear_g)
    // avoiding the 5x HBM overhead of materializing an intermediate FP32 cast buffer!
    if (n == 24LL && k <= static_cast<int64_t>(INT32_MAX)) {
        return magi2_mhc_rms_inv_and_proj_bf16_x_f32(
            a_bf16, b_f32, nullptr, c_f32, m, static_cast<int32_t>(k), 1, m, m, 0.0f, cu_stream);
    }
    if (n == 64LL && k <= static_cast<int64_t>(INT32_MAX)) {
        return magi2_grouped_bf16_x_f32_n64(
            a_bf16, b_f32, c_f32, m, static_cast<int32_t>(k), 1, m, m, cu_stream);
    }

    // General fallback: tile across rows inside preallocated `f32_gemm_cast_offset` buffer (zero dynamic allocs!)
    const uint64_t cast_bytes = ctx->plan.moe_split_bf16_offset - ctx->plan.f32_gemm_cast_offset;
    const int64_t max_rows_per_tile = static_cast<int64_t>(cast_bytes / (static_cast<uint64_t>(k) * 4ull));
    if (max_rows_per_tile <= 0) return -30;

    float* cast_buf = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(ctx->workspace_ptr) + ctx->plan.f32_gemm_cast_offset);

    for (int64_t row_start = 0; row_start < m; row_start += max_rows_per_tile) {
        const int64_t tile_m = ((m - row_start) < max_rows_per_tile) ? (m - row_start) : max_rows_per_tile;
        const uint16_t* a_tile = a_bf16 + row_start * k;
        float* c_tile = c_f32 + row_start * n;
        int rc = magi2_bf16_to_f32(a_tile, cast_buf, tile_m * k, cu_stream);
        if (rc != 0) return rc;
        rc = magi2_gemm_f32_tn(ctx, cast_buf, b_f32, nullptr, c_tile, tile_m, n, k, cu_stream);
        if (rc != 0) return rc;
    }
    return 0;
}

int magi2_grouped_gemm_bf16(
    Magi2RuntimeContext* ctx,
    const uint16_t* x_bf16,
    const uint16_t* weight_bf16,
    uint16_t* out_bf16,
    int64_t rows,
    int32_t out_dim,
    int32_t in_dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    void* stream) {
    if (rows <= 0) return 0;
    if (ctx == nullptr || x_bf16 == nullptr || weight_bf16 == nullptr || out_bf16 == nullptr ||
        out_dim <= 0 || in_dim <= 0 || (num_modalities != 1 && num_modalities != 3)) {
        return -1;
    }
    const int64_t n = static_cast<int64_t>(out_dim);
    const int64_t k = static_cast<int64_t>(in_dim);
    if (num_modalities == 1) {
        return magi2_gemm_bf16_tn(ctx, x_bf16, weight_bf16, out_bf16, rows, n, k, 1.0f, 0.0f, stream);
    }

    const int64_t starts[3] = {0, mod0_end, mod1_end};
    const int64_t ends[3] = {mod0_end, mod1_end, rows};
    const int64_t w_stride = n * k;
    for (int m = 0; m < 3; ++m) {
        const int64_t seg_rows = ends[m] - starts[m];
        if (seg_rows <= 0) continue;
        const int rc = magi2_gemm_bf16_tn(
            ctx,
            x_bf16 + starts[m] * k,
            weight_bf16 + static_cast<int64_t>(m) * w_stride,
            out_bf16 + starts[m] * n,
            seg_rows,
            n,
            k,
            1.0f,
            0.0f,
            stream);
        if (rc != 0) return rc;
    }
    return 0;
}

int magi2_bf16_to_f32(
    const uint16_t* src_bf16,
    float* dst_f32,
    int64_t count,
    void* stream) {
    if (count <= 0) return 0;
    if (src_bf16 == nullptr || dst_f32 == nullptr) return -1;
    const int64_t blocks = (count + kElemThreads - 1) / kElemThreads;
    k_bf16_to_f32<<<static_cast<unsigned int>(blocks), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_bf16, dst_f32, count);
    return check_cuda(cudaGetLastError());
}

int magi2_f32_to_bf16(
    const float* src_f32,
    uint16_t* dst_bf16,
    int64_t count,
    void* stream) {
    if (count <= 0) return 0;
    if (src_f32 == nullptr || dst_bf16 == nullptr) return -1;
    const int64_t blocks = (count + kElemThreads - 1) / kElemThreads;
    k_f32_to_bf16<<<static_cast<unsigned int>(blocks), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_f32, dst_bf16, count);
    return check_cuda(cudaGetLastError());
}

int magi2_permute_rows_bf16(
    const uint16_t* src_bf16,
    uint16_t* dst_bf16,
    const int32_t* index_map,
    int64_t rows,
    int32_t cols,
    void* stream) {
    if (rows <= 0 || cols <= 0) return 0;
    if (src_bf16 == nullptr || dst_bf16 == nullptr || index_map == nullptr) return -1;
    k_permute_rows_bf16<<<static_cast<unsigned int>(rows), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_bf16, dst_bf16, index_map, rows, cols);
    return check_cuda(cudaGetLastError());
}

int magi2_permute_rows_f32(
    const float* src_f32,
    float* dst_f32,
    const int32_t* index_map,
    int64_t rows,
    int32_t cols,
    void* stream) {
    if (rows <= 0 || cols <= 0) return 0;
    if (src_f32 == nullptr || dst_f32 == nullptr || index_map == nullptr) return -1;
    k_permute_rows_f32<<<static_cast<unsigned int>(rows), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_f32, dst_f32, index_map, rows, cols);
    return check_cuda(cudaGetLastError());
}

int magi2_split_qkv_bf16(
    const uint16_t* qkv_bf16,
    uint16_t* q_bf16,
    uint16_t* k_bf16,
    uint16_t* v_bf16,
    int64_t rows,
    int32_t q_dim,
    int32_t kv_dim,
    void* stream) {
    if (rows <= 0) return 0;
    if (qkv_bf16 == nullptr || q_bf16 == nullptr || k_bf16 == nullptr || v_bf16 == nullptr ||
        q_dim <= 0 || kv_dim <= 0) {
        return -1;
    }
    k_split_qkv_bf16<<<static_cast<unsigned int>(rows), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_bf16, q_bf16, k_bf16, v_bf16, rows, q_dim, kv_dim);
    return check_cuda(cudaGetLastError());
}

int magi2_unscaled_rmsnorm_bf16_to_f32(
    const uint16_t* src_bf16,
    float* dst_f32,
    int64_t rows,
    int32_t dim,
    float eps,
    void* stream) {
    if (rows <= 0 || dim <= 0) return 0;
    if (src_bf16 == nullptr || dst_f32 == nullptr) return -1;
    k_unscaled_rmsnorm_bf16_to_f32<<<static_cast<unsigned int>(rows), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_bf16, dst_f32, rows, dim, eps);
    return check_cuda(cudaGetLastError());
}

int magi2_pack_moe_heads_bf16(
    const uint16_t* full_bf16,
    uint16_t* packed_bf16,
    int64_t rows,
    int64_t row_start,
    uint16_t head_mask,
    int32_t total_heads,
    int32_t head_dim,
    void* stream) {
    if (rows <= 0) return 0;
    if (full_bf16 == nullptr || packed_bf16 == nullptr || total_heads <= 0 || total_heads > 16 ||
        head_dim <= 0 || head_mask == 0u) {
        return -1;
    }
    const int32_t owned_heads = __builtin_popcount(static_cast<unsigned int>(head_mask));
    k_pack_moe_heads_bf16<<<static_cast<unsigned int>(rows), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        full_bf16, packed_bf16, rows, row_start, head_mask, total_heads, owned_heads, head_dim);
    return check_cuda(cudaGetLastError());
}

int magi2_unpack_moe_heads_bf16(
    const uint16_t* packed_bf16,
    uint16_t* full_bf16,
    int64_t rows,
    int64_t row_start,
    uint16_t head_mask,
    int32_t total_heads,
    int32_t head_dim,
    void* stream) {
    if (rows <= 0) return 0;
    if (packed_bf16 == nullptr || full_bf16 == nullptr || total_heads <= 0 || total_heads > 16 ||
        head_dim <= 0 || head_mask == 0u) {
        return -1;
    }
    const int32_t owned_heads = __builtin_popcount(static_cast<unsigned int>(head_mask));
    k_unpack_moe_heads_bf16<<<static_cast<unsigned int>(rows), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        packed_bf16, full_bf16, rows, row_start, head_mask, total_heads, owned_heads, head_dim);
    return check_cuda(cudaGetLastError());
}

int magi2_slice_heads_bf16(
    const uint16_t* src_bf16,
    uint16_t* dst_bf16,
    int64_t rows,
    int32_t total_heads,
    int32_t head_start,
    int32_t slice_heads,
    int32_t head_dim,
    void* stream) {
    if (rows <= 0 || slice_heads <= 0) return 0;
    if (src_bf16 == nullptr || dst_bf16 == nullptr || total_heads <= 0 ||
        head_start < 0 || head_start + slice_heads > total_heads || head_dim <= 0) {
        return -1;
    }
    k_slice_heads_bf16<<<static_cast<unsigned int>(rows), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_bf16, dst_bf16, rows, total_heads, head_start, slice_heads, head_dim);
    return check_cuda(cudaGetLastError());
}

int magi2_scatter_heads_bf16(
    const uint16_t* src_bf16,
    uint16_t* dst_bf16,
    int64_t rows,
    int32_t total_heads,
    int32_t head_start,
    int32_t slice_heads,
    int32_t head_dim,
    void* stream) {
    if (rows <= 0 || slice_heads <= 0) return 0;
    if (src_bf16 == nullptr || dst_bf16 == nullptr || total_heads <= 0 ||
        head_start < 0 || head_start + slice_heads > total_heads || head_dim <= 0) {
        return -1;
    }
    k_scatter_heads_bf16<<<static_cast<unsigned int>(rows), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_bf16, dst_bf16, rows, total_heads, head_start, slice_heads, head_dim);
    return check_cuda(cudaGetLastError());
}

int magi2_slice_heads_u8(
    const uint8_t* src_u8,
    uint8_t* dst_u8,
    int64_t rows,
    int32_t total_heads,
    int32_t head_start,
    int32_t slice_heads,
    int32_t head_dim,
    void* stream) {
    if (rows <= 0 || slice_heads <= 0) return 0;
    if (src_u8 == nullptr || dst_u8 == nullptr || total_heads <= 0 ||
        head_start < 0 || head_start + slice_heads > total_heads || head_dim <= 0) {
        return -1;
    }
    k_slice_heads_u8<<<static_cast<unsigned int>(rows), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_u8, dst_u8, rows, total_heads, head_start, slice_heads, head_dim);
    return check_cuda(cudaGetLastError());
}

int magi2_slice_f32_cols(
    const float* src_f32,
    float* dst_f32,
    int64_t rows,
    int32_t total_cols,
    int32_t col_start,
    int32_t slice_cols,
    void* stream) {
    if (rows <= 0 || slice_cols <= 0) return 0;
    if (src_f32 == nullptr || dst_f32 == nullptr || total_cols <= 0 ||
        col_start < 0 || col_start + slice_cols > total_cols) {
        return -1;
    }
    const int64_t total = rows * static_cast<int64_t>(slice_cols);
    const int64_t blocks = (total + kElemThreads - 1) / kElemThreads;
    k_slice_f32_cols<<<static_cast<unsigned int>(blocks), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_f32, dst_f32, rows, total_cols, col_start, slice_cols);
    return check_cuda(cudaGetLastError());
}

int magi2_f32_add_bias_inplace(
    float* data_f32,
    const float* bias_f32,
    int64_t rows,
    int32_t cols,
    void* stream) {
    if (rows <= 0 || cols <= 0) return 0;
    if (data_f32 == nullptr || bias_f32 == nullptr) return -1;
    const int64_t total = rows * static_cast<int64_t>(cols);
    const int64_t blocks = (total + kElemThreads - 1) / kElemThreads;
    k_f32_add_bias_inplace<<<static_cast<unsigned int>(blocks), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        data_f32, bias_f32, rows, cols);
    return check_cuda(cudaGetLastError());
}

int magi2_moe_combine_3way_bf16(
    const uint16_t* routed_bf16,
    const uint16_t* shared_bf16,
    const uint16_t* specific_bf16,
    uint16_t* out_bf16,
    int64_t count,
    void* stream) {
    if (count <= 0) return 0;
    if (routed_bf16 == nullptr || shared_bf16 == nullptr || specific_bf16 == nullptr ||
        out_bf16 == nullptr) {
        return -1;
    }
    const int64_t blocks = (count + kElemThreads - 1) / kElemThreads;
    k_moe_combine_3way_bf16<<<static_cast<unsigned int>(blocks), kElemThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        routed_bf16, shared_bf16, specific_bf16, out_bf16, count);
    return check_cuda(cudaGetLastError());
}

// -----------------------------------------------------------------------------
// FlashAttention-style Tiled Bidirectional GQA + Online-Fused Sinks
// -----------------------------------------------------------------------------
int magi2_flash_attn_bf16(
    const uint16_t* q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const uint16_t* kv_cache_k_bf16,
    const uint16_t* kv_cache_v_bf16,
    const float* sinks_f32,
    uint16_t* out_bf16,
    float* lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_cache_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    void* stream) {
    if (q_rows == 0) return 0;
    if (q_rows < 0 || valid_rows < 0 || valid_rows > q_rows || kv_cache_rows < 0 ||
        num_heads_q <= 0 || num_heads_kv <= 0 || (num_heads_q % num_heads_kv) != 0 ||
        head_dim <= 0 || head_dim > kMaxHeadDim) {
        return -1;
    }
    if (q_bf16 == nullptr || k_bf16 == nullptr || v_bf16 == nullptr ||
        sinks_f32 == nullptr || out_bf16 == nullptr) {
        return -1;
    }
    if (kv_cache_rows > 0 && (kv_cache_k_bf16 == nullptr || kv_cache_v_bf16 == nullptr)) {
        return -1;
    }
    const bool aligned_16 =
        (((reinterpret_cast<uintptr_t>(q_bf16) | reinterpret_cast<uintptr_t>(k_bf16) |
           reinterpret_cast<uintptr_t>(v_bf16) | reinterpret_cast<uintptr_t>(out_bf16) |
           (kv_cache_rows > 0
                ? (reinterpret_cast<uintptr_t>(kv_cache_k_bf16) |
                   reinterpret_cast<uintptr_t>(kv_cache_v_bf16))
                : 0u)) &
          15u) == 0u);
    if (head_dim == 128 && aligned_16) {
        const dim3 grid_tc(
            static_cast<unsigned int>((q_rows + 127LL) / 128LL),
            static_cast<unsigned int>(num_heads_q),
            1u);
        k_flash_attn_bf16_tc_d128<<<grid_tc, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            q_bf16, k_bf16, v_bf16, kv_cache_k_bf16, kv_cache_v_bf16, sinks_f32,
            out_bf16, lse_out_f32, q_rows, valid_rows, kv_cache_rows,
            num_heads_q, num_heads_kv);
        return check_cuda(cudaGetLastError());
    }
    const dim3 grid(
        static_cast<unsigned int>((q_rows + kAttnWarps - 1) / kAttnWarps),
        static_cast<unsigned int>(num_heads_q),
        1u);
    k_flash_attn_bf16<<<grid, kAttnThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        q_bf16, k_bf16, v_bf16, kv_cache_k_bf16, kv_cache_v_bf16, sinks_f32,
        out_bf16, lse_out_f32, q_rows, valid_rows, kv_cache_rows,
        num_heads_q, num_heads_kv, head_dim);
    return check_cuda(cudaGetLastError());
}

int magi2_flash_attn_bf16_on_device(
    int32_t device_id,
    const uint16_t* q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const uint16_t* kv_cache_k_bf16,
    const uint16_t* kv_cache_v_bf16,
    const float* sinks_f32,
    uint16_t* out_bf16,
    float* lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_cache_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    void* stream) {
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    return magi2_flash_attn_bf16(
        q_bf16, k_bf16, v_bf16, kv_cache_k_bf16, kv_cache_v_bf16, sinks_f32,
        out_bf16, lse_out_f32, q_rows, valid_rows, kv_cache_rows,
        num_heads_q, num_heads_kv, head_dim, stream);
}

int magi2_flash_attn_fp8_e4m3(
    const uint8_t* q_fp8,
    const float* q_scales_f32,
    const uint8_t* k_fp8,
    const float* k_scales_f32,
    const uint8_t* v_fp8,
    const float* v_scales_f32,
    const float* sinks_eff_f32,
    uint16_t* out_bf16,
    float* lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_total_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    int32_t block_size,
    void* stream) {
    if (q_rows == 0) return 0;
    if (q_rows < 0 || valid_rows < 0 || valid_rows > q_rows || kv_total_rows < 0 ||
        num_heads_q <= 0 || num_heads_kv <= 0 || (num_heads_q % num_heads_kv) != 0 ||
        head_dim <= 0 || head_dim > kMaxHeadDim || block_size <= 0 ||
        (head_dim % block_size) != 0 || (head_dim / block_size) > kMaxFp8BlocksPerHead) {
        return -1;
    }
    if (q_fp8 == nullptr || q_scales_f32 == nullptr || k_fp8 == nullptr ||
        k_scales_f32 == nullptr || v_fp8 == nullptr || v_scales_f32 == nullptr ||
        sinks_eff_f32 == nullptr || out_bf16 == nullptr) {
        return -1;
    }
    const bool aligned_16 =
        (((reinterpret_cast<uintptr_t>(q_fp8) | reinterpret_cast<uintptr_t>(k_fp8) |
           reinterpret_cast<uintptr_t>(v_fp8) | reinterpret_cast<uintptr_t>(out_bf16)) &
          15u) == 0u);
    if (head_dim == 128 && block_size == 128 && aligned_16) {
        const dim3 grid_tc(
            static_cast<unsigned int>((q_rows + 127LL) / 128LL),
            static_cast<unsigned int>(num_heads_q),
            1u);
        k_flash_attn_fp8_e4m3_tc_d128<<<grid_tc, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            q_fp8, q_scales_f32, k_fp8, k_scales_f32, v_fp8, v_scales_f32, sinks_eff_f32,
            out_bf16, lse_out_f32, q_rows, valid_rows, kv_total_rows,
            num_heads_q, num_heads_kv);
        return check_cuda(cudaGetLastError());
    }
    const dim3 grid(
        static_cast<unsigned int>((q_rows + kAttnWarps - 1) / kAttnWarps),
        static_cast<unsigned int>(num_heads_q),
        1u);
    k_flash_attn_fp8_e4m3<<<grid, kAttnThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        q_fp8, q_scales_f32, k_fp8, k_scales_f32, v_fp8, v_scales_f32, sinks_eff_f32,
        out_bf16, lse_out_f32, q_rows, valid_rows, kv_total_rows,
        num_heads_q, num_heads_kv, head_dim, block_size);
    return check_cuda(cudaGetLastError());
}

int magi2_flash_attn_fp8_e4m3_on_device(
    int32_t device_id,
    const uint8_t* q_fp8,
    const float* q_scales_f32,
    const uint8_t* k_fp8,
    const float* k_scales_f32,
    const uint8_t* v_fp8,
    const float* v_scales_f32,
    const float* sinks_eff_f32,
    uint16_t* out_bf16,
    float* lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_total_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    int32_t block_size,
    void* stream) {
    int rc = check_cuda(cudaSetDevice(device_id));
    if (rc != 0) return rc;
    return magi2_flash_attn_fp8_e4m3(
        q_fp8, q_scales_f32, k_fp8, k_scales_f32, v_fp8, v_scales_f32, sinks_eff_f32,
        out_bf16, lse_out_f32, q_rows, valid_rows, kv_total_rows,
        num_heads_q, num_heads_kv, head_dim, block_size, stream);
}

int magi2_runtime_prepare_fp8_qkv(
    Magi2RuntimeContext* ctx,
    const uint16_t* q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const float* sinks_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    void* stream) {
    if (ctx == nullptr) return -1;
    void* cu_stream = (stream != nullptr) ? stream : static_cast<void*>(ctx->stream);
    uint8_t* base = reinterpret_cast<uint8_t*>(ctx->workspace_ptr);
    float* k_mean = reinterpret_cast<float*>(base + ctx->plan.smooth_k_mean_f32_offset);
    float* sinks_eff = reinterpret_cast<float*>(base + ctx->plan.sinks_eff_f32_offset);
    uint8_t* q_fp8 = base + ctx->plan.fp8_q_offset;
    uint8_t* k_fp8 = base + ctx->plan.fp8_k_offset;
    uint8_t* v_fp8 = base + ctx->plan.fp8_v_offset;
    float* q_sc = reinterpret_cast<float*>(base + ctx->plan.fp8_q_scales_offset);
    float* k_sc = reinterpret_cast<float*>(base + ctx->plan.fp8_k_scales_offset);
    float* v_sc = reinterpret_cast<float*>(base + ctx->plan.fp8_v_scales_offset);
    const int32_t blk = ((head_dim % 128) == 0) ? 128 : head_dim;

    int rc = magi2_smooth_k_mean_bf16(
        k_bf16, k_mean, q_rows, valid_rows, num_heads_kv, head_dim, cu_stream);
    if (rc != 0) return rc;
    rc = magi2_quant_qkv_fp8_e4m3_bf16(
        q_bf16, nullptr, q_fp8, q_sc, q_rows, valid_rows, num_heads_q, head_dim, blk, cu_stream);
    if (rc != 0) return rc;
    rc = magi2_quant_qkv_fp8_e4m3_bf16(
        k_bf16, k_mean, k_fp8, k_sc, q_rows, valid_rows, num_heads_kv, head_dim, blk, cu_stream);
    if (rc != 0) return rc;
    rc = magi2_quant_qkv_fp8_e4m3_bf16(
        v_bf16, nullptr, v_fp8, v_sc, q_rows, valid_rows, num_heads_kv, head_dim, blk, cu_stream);
    if (rc != 0) return rc;
    return magi2_quant_attn_sink_shift_f32(
        q_bf16, k_mean, sinks_f32, sinks_eff, q_rows, valid_rows,
        num_heads_q, num_heads_kv, head_dim, cu_stream);
}

int magi2_runtime_dispatch_attention(
    Magi2RuntimeContext* ctx,
    const uint16_t* q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const uint16_t* kv_cache_k_bf16,
    const uint16_t* kv_cache_v_bf16,
    const float* sinks_f32,
    uint16_t* out_bf16,
    float* lse_out_f32,
    int64_t q_rows,
    int64_t valid_rows,
    int64_t kv_cache_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    uint32_t precision,
    void* stream) {
    if (ctx == nullptr) return -1;
    void* cu_stream = (stream != nullptr) ? stream : static_cast<void*>(ctx->stream);

    if (precision == MAGI2_QUANT_ATTN_PREC_BF16) {
        return magi2_flash_attn_bf16(
            q_bf16, k_bf16, v_bf16, kv_cache_k_bf16, kv_cache_v_bf16, sinks_f32,
            out_bf16, lse_out_f32, q_rows, valid_rows, kv_cache_rows,
            num_heads_q, num_heads_kv, head_dim, cu_stream);
    }

    if (precision == MAGI2_QUANT_ATTN_PREC_FP8_E4M3) {
        if (kv_cache_rows > 0) {
            return magi2_flash_attn_bf16(
                q_bf16, k_bf16, v_bf16, kv_cache_k_bf16, kv_cache_v_bf16, sinks_f32,
                out_bf16, lse_out_f32, q_rows, valid_rows, kv_cache_rows,
                num_heads_q, num_heads_kv, head_dim, cu_stream);
        }
        int rc = magi2_runtime_prepare_fp8_qkv(
            ctx, q_bf16, k_bf16, v_bf16, sinks_f32,
            q_rows, valid_rows, num_heads_q, num_heads_kv, head_dim, cu_stream);
        if (rc != 0) return rc;
        uint8_t* base = reinterpret_cast<uint8_t*>(ctx->workspace_ptr);
        const float* sinks_eff = reinterpret_cast<const float*>(base + ctx->plan.sinks_eff_f32_offset);
        const uint8_t* q_fp8 = base + ctx->plan.fp8_q_offset;
        const uint8_t* k_fp8 = base + ctx->plan.fp8_k_offset;
        const uint8_t* v_fp8 = base + ctx->plan.fp8_v_offset;
        const float* q_sc = reinterpret_cast<const float*>(base + ctx->plan.fp8_q_scales_offset);
        const float* k_sc = reinterpret_cast<const float*>(base + ctx->plan.fp8_k_scales_offset);
        const float* v_sc = reinterpret_cast<const float*>(base + ctx->plan.fp8_v_scales_offset);
        const int32_t blk = ((head_dim % 128) == 0) ? 128 : head_dim;
        return magi2_flash_attn_fp8_e4m3(
            q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc, sinks_eff, out_bf16, lse_out_f32,
            q_rows, valid_rows, valid_rows, num_heads_q, num_heads_kv, head_dim, blk, cu_stream);
    }

    return -40;
}

// -----------------------------------------------------------------------------
// CUDA Driver API Loader (`cuModuleLoadData` / `cuLaunchKernel`) for MoE Cubins
// -----------------------------------------------------------------------------
int magi2_moe_cubin_load_data(
    const void* cubin_bytes,
    size_t cubin_len,
    int32_t expected_sm,
    Magi2MoeCubinHandle** out_handle) {
    if (cubin_bytes == nullptr || cubin_len == 0 || out_handle == nullptr) return -1;
    if (expected_sm != 120 && expected_sm != 121) return -2;
    *out_handle = nullptr;

    CudaDriverApi api{};
    int rc = load_cuda_driver_api(&api);
    if (rc != 0) return rc;

    CUdevice dev = 0;
    int major = 0, minor = 0;
    CUresult cu_rc = api.cuCtxGetDevice(&dev);
    if (cu_rc != CUDA_SUCCESS) {
        dlclose(api.lib_handle);
        return static_cast<int>(cu_rc);
    }
    cu_rc = api.cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    if (cu_rc == CUDA_SUCCESS) {
        cu_rc = api.cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    }
    if (cu_rc != CUDA_SUCCESS || (major * 10 + minor) != expected_sm) {
        dlclose(api.lib_handle);
        return (cu_rc != CUDA_SUCCESS) ? static_cast<int>(cu_rc) : -3;
    }

    int dev_id = 0;
    rc = check_cuda(cudaGetDevice(&dev_id));
    if (rc != 0) {
        dlclose(api.lib_handle);
        return rc;
    }

    Magi2MoeCubinHandle* h = new (std::nothrow) Magi2MoeCubinHandle{};
    if (h == nullptr) {
        dlclose(api.lib_handle);
        return -12;
    }
    h->api = api;
    h->device_id = dev_id;
    h->sm = expected_sm;

    cu_rc = h->api.cuModuleLoadData(&h->module, cubin_bytes);
    if (cu_rc != CUDA_SUCCESS) {
        dlclose(h->api.lib_handle);
        delete h;
        return static_cast<int>(cu_rc);
    }

    auto resolve = [&](CUfunction* dst, const char* name) -> CUresult {
        return h->api.cuModuleGetFunction(dst, h->module, name);
    };
    if ((cu_rc = resolve(&h->fn_route, "route")) != CUDA_SUCCESS ||
        (cu_rc = resolve(&h->fn_scan, "scan")) != CUDA_SUCCESS ||
        (cu_rc = resolve(&h->fn_scatter, "scatter")) != CUDA_SUCCESS ||
        (cu_rc = resolve(&h->fn_fc1, "fc1")) != CUDA_SUCCESS ||
        (cu_rc = resolve(&h->fn_fc2, "fc2")) != CUDA_SUCCESS ||
        (cu_rc = resolve(&h->fn_combine, "combine")) != CUDA_SUCCESS ||
        (cu_rc = resolve(&h->fn_trailer, "trailer")) != CUDA_SUCCESS ||
        (cu_rc = resolve(&h->fn_finish, "finish")) != CUDA_SUCCESS) {
        h->api.cuModuleUnload(h->module);
        dlclose(h->api.lib_handle);
        delete h;
        return static_cast<int>(cu_rc);
    }

    *out_handle = h;
    return 0;
}

int magi2_moe_cubin_unload(Magi2MoeCubinHandle* handle) {
    if (handle == nullptr) return 0;
    (void)cudaSetDevice(handle->device_id);
    CUresult cu_rc = handle->api.cuModuleUnload(handle->module);
    if (handle->api.lib_handle != nullptr) {
        dlclose(handle->api.lib_handle);
    }
    delete handle;
    return (cu_rc == CUDA_SUCCESS) ? 0 : static_cast<int>(cu_rc);
}

int magi2_moe_cubin_launch(
    Magi2MoeCubinHandle* handle,
    void* stream,
    const MagiMoeV1Descriptor* desc,
    uint64_t seq) {
    if (handle == nullptr || stream == nullptr || desc == nullptr) return -1;
    if (desc->abi_version != MAGI_MOE_V1_ABI_VERSION ||
        desc->dtype_code != MAGI_MOE_V1_DTYPE_BF16 ||
        desc->active_head_count == 0u || desc->active_head_count > MAGI_MOE_MAX_HEADS ||
        desc->span_count == 0u || desc->span_count > MAGI_MOE_MAX_SPANS ||
        desc->scratch_ptr == 0ull || (desc->scratch_ptr % MAGI_MOE_WEIGHT_ALIGN) != 0ull ||
        desc->status_ptr == 0ull || (desc->status_ptr % MAGI_MOE_VEC_ALIGN) != 0ull) {
        return -2;
    }

    CubinArgs args{};
    args.wave.heads = static_cast<uint32_t>(desc->active_head_count);
    uint64_t total_rows = 0ull;
    for (uint8_t s = 0u; s < desc->span_count; ++s) {
        const MagiMoeV1RowSpan& sp = desc->spans[s];
        if (sp.live_rows == 0u || sp.input_ptr == 0ull || sp.output_ptr == 0ull) return -3;
        args.wave.spans[s].input =
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(sp.input_ptr));
        args.wave.spans[s].output =
            reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(sp.output_ptr));
        args.wave.spans[s].rows = sp.live_rows;
        args.wave.spans[s].reserved = 0u;
        total_rows += static_cast<uint64_t>(sp.live_rows);
    }
    if (total_rows == 0ull || total_rows > static_cast<uint64_t>(desc->admitted_row_capacity) ||
        total_rows > 16384ull) {
        return -4;
    }
    args.wave.rows = static_cast<uint32_t>(total_rows);

    for (uint8_t i = 0u; i < desc->active_head_count; ++i) {
        const MagiMoeV1HeadRecord& hr = desc->heads[i];
        args.wave.weights[i].gate_q =
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(hr.w_gate_up_qweight_ptr));
        args.wave.weights[i].gate_s =
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(hr.w_gate_up_scales_ptr));
        args.wave.weights[i].down_q =
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(hr.w_down_qweight_ptr));
        args.wave.weights[i].down_s =
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(hr.w_down_scales_ptr));
        args.wave.weights[i].router =
            reinterpret_cast<const float*>(static_cast<uintptr_t>(hr.router_weight_ptr));
        args.wave.weights[i].bias =
            reinterpret_cast<const float*>(static_cast<uintptr_t>(hr.router_bias_ptr));
    }

    uint64_t scratch_end = 0ull;
    if (!checked_add_u64(desc->scratch_ptr, desc->scratch_bytes, &scratch_end)) {
        return -5;
    }
    const uint64_t abi_min = magi2_moe_required_scratch_bytes(
        desc->admitted_row_capacity, static_cast<uint32_t>(desc->active_head_count));
    if (abi_min == 0ull || desc->scratch_bytes < abi_min) {
        return -5;
    }
    const uint64_t needed = compute_cubin_scratch_layout(
        args.wave.heads, args.wave.rows, static_cast<uintptr_t>(desc->scratch_ptr), args.tmp);
    if (needed == 0ull || desc->scratch_bytes < needed) {
        return -5;
    }

    const int dev_rc = check_cuda(cudaSetDevice(handle->device_id));
    if (dev_rc != 0) return dev_rc;

    CUstream cu_stream = static_cast<CUstream>(stream);
    const size_t zero_bytes =
        static_cast<size_t>(reinterpret_cast<uintptr_t>(args.tmp.offset) -
                            static_cast<uintptr_t>(desc->scratch_ptr));
    CUresult cu_rc = handle->api.cuMemsetD8Async(
        static_cast<CUdeviceptr>(desc->scratch_ptr), 0u, zero_bytes, cu_stream);
    if (cu_rc != CUDA_SUCCESS) return static_cast<int>(cu_rc);

    void* params[] = {&args};
    auto launch = [&](CUfunction fn, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int tx) -> CUresult {
        return handle->api.cuLaunchKernel(fn, gx, gy, gz, tx, 1u, 1u, 0u, cu_stream, params, nullptr);
    };

    const unsigned int r = args.wave.rows;
    const unsigned int h = args.wave.heads;
    if ((cu_rc = launch(handle->fn_route, r, h, 1u, 256u)) != CUDA_SUCCESS ||
        (cu_rc = launch(handle->fn_scan, h, 1u, 1u, 256u)) != CUDA_SUCCESS ||
        (cu_rc = launch(handle->fn_scatter, (r * 8u + 255u) / 256u, h, 1u, 256u)) != CUDA_SUCCESS ||
        (cu_rc = launch(handle->fn_fc1, 16u, args.tmp.limit, h, 128u)) != CUDA_SUCCESS ||
        (cu_rc = launch(handle->fn_fc2, 4u, args.tmp.limit, h, 128u)) != CUDA_SUCCESS ||
        (cu_rc = launch(handle->fn_combine, r, h, 1u, 256u)) != CUDA_SUCCESS) {
        return static_cast<int>(cu_rc);
    }

    uintptr_t status_addr = static_cast<uintptr_t>(desc->status_ptr);
    void* finish_params[] = {&args.tmp.status, &status_addr, &seq};
    cu_rc = handle->api.cuLaunchKernel(
        handle->fn_finish, 1u, 1u, 1u, 1u, 1u, 1u, 0u, cu_stream, finish_params, nullptr);
    return (cu_rc == CUDA_SUCCESS) ? 0 : static_cast<int>(cu_rc);
}

int magi2_moe_cubin_mark_trailer(
    Magi2MoeCubinHandle* handle,
    void* stream,
    uint64_t trailer_ptr,
    uint64_t seq,
    uint32_t mode,
    uint64_t status_ptr) {
    if (handle == nullptr || stream == nullptr || trailer_ptr == 0ull || (trailer_ptr % 8ull) != 0ull ||
        mode > 2u || status_ptr == 0ull || (status_ptr % 4ull) != 0ull) {
        return -1;
    }
    const int dev_rc = check_cuda(cudaSetDevice(handle->device_id));
    if (dev_rc != 0) return dev_rc;
    uintptr_t p = static_cast<uintptr_t>(trailer_ptr);
    uintptr_t bad = static_cast<uintptr_t>(status_ptr);
    void* params[] = {&p, &seq, &mode, &bad};
    CUresult cu_rc = handle->api.cuLaunchKernel(
        handle->fn_trailer, 1u, 1u, 1u, 1u, 1u, 1u, 0u,
        static_cast<CUstream>(stream), params, nullptr);
    return (cu_rc == CUDA_SUCCESS) ? 0 : static_cast<int>(cu_rc);
}

// -----------------------------------------------------------------------------
// Real `cudaMemcpyPeerAsync` P2P Helpers
// -----------------------------------------------------------------------------
int magi2_p2p_enable_access(int32_t src_device, int32_t dst_device) {
    if (src_device == dst_device) return 0;
    int can_access = 0;
    int rc = check_cuda(cudaDeviceCanAccessPeer(&can_access, src_device, dst_device));
    if (rc != 0) return rc;
    if (can_access == 0) return -50;
    rc = check_cuda(cudaSetDevice(src_device));
    if (rc != 0) return rc;
    cudaError_t err = cudaDeviceEnablePeerAccess(dst_device, 0u);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        return 0;
    }
    return check_cuda(err);
}

int magi2_p2p_copy_async(
    void* dst_ptr,
    int32_t dst_device,
    const void* src_ptr,
    int32_t src_device,
    uint64_t byte_len,
    void* stream) {
    if (stream == nullptr) return -1;
    if (byte_len == 0ull) return 0;
    if (dst_ptr == nullptr || src_ptr == nullptr) return -1;
    return check_cuda(cudaMemcpyPeerAsync(
        dst_ptr,
        dst_device,
        src_ptr,
        src_device,
        static_cast<size_t>(byte_len),
        static_cast<cudaStream_t>(stream)));
}

}  // extern "C"
