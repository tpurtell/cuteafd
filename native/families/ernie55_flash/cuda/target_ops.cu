// Ordinary target rowwise producers. All reductions use one fixed tree per
// vector independently of the number of rows in the launch.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
using B = __nv_bfloat16;
constexpr int Threads = 256;

__device__ float norm_inv(float sum, float* s, int width) {
    const int t = threadIdx.x;
    s[t] = sum;
    __syncthreads();
    for (int stride = Threads / 2; stride; stride /= 2) {
        if (t < stride) s[t] += s[t + stride];
        __syncthreads();
    }
    return rsqrtf(s[0] / width + 1e-6f);
}

// SiTU, not clipped SiLU: both tanh terms and sigmoid are evaluated in F32.
template<bool Live>
__global__ void situ(const B* gate, const B* up, B* out, size_t count,
    int width, const uint32_t* live_rows) {
    const size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count) return;
    if constexpr (Live) {
        if (i >= size_t(__ldcg(live_rows)) * width) return;
    }
    const float g = __bfloat162float(gate[i]), u = __bfloat162float(up[i]);
    const float sigmoid = 1.f/(1.f+expf(-g));
    const float a = (4.f*tanhf(g/4.f))*sigmoid;
    const float b = 25.f*tanhf(u/25.f);
    out[i] = __float2bfloat16_rn(a*b);
}

// Keep the original join's explicit BF16 round before the post mix. The
// standalone ernie55f_mhc_post AOT uses one FMUL and four FFMA in this
// source-lane order, then BF16 RNE. It is independent of the launch's rows.
template<bool Live>
__global__ void moe_post(const B* routed, const B* shared, const B* residual,
    const float* post, const float* comb, B* out, const uint32_t* live_rows) {
    constexpr int H = 4096, C = 4;
    const int row = blockIdx.y;
    if constexpr (Live) {
        if (uint32_t(row) >= __ldcg(live_rows)) return;
    }
    const int h = blockIdx.x * Threads + threadIdx.x;
    const size_t input_at = size_t(row) * H + h;
    const size_t residual_at = size_t(row) * C * H + h;
    const float x = __bfloat162float(__float2bfloat16_rn(
        __fadd_rn(__bfloat162float(routed[input_at]), __bfloat162float(shared[input_at]))));
    const float r0 = __bfloat162float(residual[residual_at]);
    const float r1 = __bfloat162float(residual[residual_at + H]);
    const float r2 = __bfloat162float(residual[residual_at + 2 * H]);
    const float r3 = __bfloat162float(residual[residual_at + 3 * H]);
    post += row * C;
    comb += row * C * C;
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        // The stock AOT contracts post*x into the rounded residual0
        // product, not residual0 into the rounded post*x product.
        float y = __fmul_rn(comb[j], r0);
        y = __fmaf_rn(post[j], x, y);
        y = __fmaf_rn(comb[C + j], r1, y);
        y = __fmaf_rn(comb[2 * C + j], r2, y);
        y = __fmaf_rn(comb[3 * C + j], r3, y);
        out[residual_at + j * H] = __float2bfloat16_rn(y);
    }
}

// The routed weighted sum is F32 through the full rank meet. Normalize it
// before narrowing; never apply this to an individual rank or expert result.
template<bool Live>
__global__ void latent_norm(const float* x, const B* weight, B* y,
    const uint32_t* live_rows) {
    // Uniform across the CTA, before any read or reduction/barrier.
    if constexpr (Live) {
        if (blockIdx.x >= __ldcg(live_rows)) return;
    }
    __shared__ float s[Threads];
    const int t = threadIdx.x;
    x += size_t(blockIdx.x) * 2048; y += size_t(blockIdx.x) * 2048;
    float sum = 0.f;
    for (int i=t; i<2048; i+=Threads) sum += x[i]*x[i];
    const float inv = norm_inv(sum,s,2048);
    for (int i=t; i<2048; i+=Threads)
        y[i] = __float2bfloat16_rn((x[i]*inv)*__bfloat162float(weight[i]));
}
}

extern "C" int32_t cuteafd_ernie55_target_situ(const B* gate, const B* up, B* out,
    int rows, int width, void* stream) {
    if (!gate || !up || !out || rows<1 || rows>4096 ||
        (width!=1024 && width!=2048 && width!=7168 && width!=14336)) return cudaErrorInvalidValue;
    const size_t count = size_t(rows)*width;
    situ<false><<<(count+Threads-1)/Threads,Threads,0,static_cast<cudaStream_t>(stream)>>>(gate,up,out,count,0,nullptr);
    return cudaGetLastError();
}
extern "C" int32_t cuteafd_ernie55_target_latent_norm(const float* x, const B* weight,
    B* out, int rows, void* stream) {
    if (!x || !weight || !out || rows<1 || rows>4096) return cudaErrorInvalidValue;
    latent_norm<false><<<rows,Threads,0,static_cast<cudaStream_t>(stream)>>>(x,weight,out,nullptr);
    return cudaGetLastError();
}
extern "C" int32_t cuteafd_ernie55_target_moe_post(const B* routed, const B* shared,
    const B* residual, const float* post, const float* comb, B* out, int rows, void* stream) {
    if (!routed || !shared || !residual || !post || !comb || !out || rows < 1 || rows > 4096)
        return cudaErrorInvalidValue;
    moe_post<false><<<dim3(4096 / Threads, rows), Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        routed, shared, residual, post, comb, out, nullptr);
    return cudaGetLastError();
}

// Separate graph-only ABIs preserve original exact-row entry point signatures.
// The immutable host bucket controls launch extent; its device live bound can
// only skip work, never select a reduction implementation.
extern "C" int32_t cuteafd_ernie55_target_situ_live(const B* gate, const B* up,
    B* out, int rows, int width, const uint32_t* live_rows, void* stream) {
    if (!gate || !up || !out || !live_rows || rows<1 || rows>4096 ||
        (width!=1024 && width!=2048 && width!=7168 && width!=14336)) return cudaErrorInvalidValue;
    size_t count = size_t(rows)*width;
    situ<true><<<(count+Threads-1)/Threads,Threads,0,static_cast<cudaStream_t>(stream)>>>
        (gate,up,out,count,width,live_rows);
    return cudaGetLastError();
}
extern "C" int32_t cuteafd_ernie55_target_latent_norm_live(const float* x,
    const B* weight, B* out, int rows, const uint32_t* live_rows, void* stream) {
    if (!x || !weight || !out || !live_rows || rows<1 || rows>4096) return cudaErrorInvalidValue;
    latent_norm<true><<<rows,Threads,0,static_cast<cudaStream_t>(stream)>>>(x,weight,out,live_rows);
    return cudaGetLastError();
}
extern "C" int32_t cuteafd_ernie55_target_moe_post_live(const B* routed,
    const B* shared, const B* residual, const float* post, const float* comb,
    B* out, int rows, const uint32_t* live_rows, void* stream) {
    if (!routed || !shared || !residual || !post || !comb || !out || !live_rows ||
        rows<1 || rows>4096) return cudaErrorInvalidValue;
    moe_post<true><<<dim3(4096 / Threads, rows),Threads,0,static_cast<cudaStream_t>(stream)>>>
        (routed,shared,residual,post,comb,out,live_rows);
    return cudaGetLastError();
}

// #492 WIP NaN tripwire: scan `count` BF16 values for Inf/NaN (all-ones
// exponent) and record the first tripping `code` and element index into a
// sticky 16-byte word {u32 code, u32 pad, u64 index}. Read-only on `x`, no
// host sync; the host reads the word after the submission drains.
namespace {
__global__ void nan_trip_bf16(const uint16_t* x, size_t count, uint32_t code,
    unsigned int* word, unsigned long long* index) {
    if (*reinterpret_cast<volatile unsigned int*>(word) != 0) return;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        if ((x[i] & 0x7f80u) == 0x7f80u) {
            if (atomicCAS(word, 0u, code) == 0u) *index = i;
            return;
        }
    }
}
}  // namespace
extern "C" int32_t cuteafd_ernie55_nan_trip_bf16(const uint16_t* x, size_t count, uint32_t code,
    void* word, void* stream) {
    if (!x || !word || code == 0 || count == 0) return cudaErrorInvalidValue;
    const size_t wanted = (count + Threads - 1) / Threads;
    const unsigned blocks = unsigned(wanted < 1184 ? wanted : 1184);
    auto* w = static_cast<unsigned int*>(word);
    nan_trip_bf16<<<blocks, Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        x, count, code, w, reinterpret_cast<unsigned long long*>(w + 2));
    return cudaGetLastError();
}
