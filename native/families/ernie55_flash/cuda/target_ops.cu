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
__global__ void situ(const B* gate, const B* up, B* out, size_t count) {
    const size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const float g = __bfloat162float(gate[i]), u = __bfloat162float(up[i]);
    const float sigmoid = 1.f/(1.f+expf(-g));
    const float a = (4.f*tanhf(g/4.f))*sigmoid;
    const float b = 25.f*tanhf(u/25.f);
    out[i] = __float2bfloat16_rn(a*b);
}

// The routed weighted sum is F32 through the full rank meet. Normalize it
// before narrowing; never apply this to an individual rank or expert result.
__global__ void latent_norm(const float* x, const B* weight, B* y) {
    __shared__ float s[Threads];
    const int t = threadIdx.x;
    x += blockIdx.x*2048; y += blockIdx.x*2048;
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
    situ<<<(count+Threads-1)/Threads,Threads,0,static_cast<cudaStream_t>(stream)>>>(gate,up,out,count);
    return cudaGetLastError();
}
extern "C" int32_t cuteafd_ernie55_target_latent_norm(const float* x, const B* weight,
    B* out, int rows, void* stream) {
    if (!x || !weight || !out || rows<1 || rows>4096) return cudaErrorInvalidValue;
    latent_norm<<<rows,Threads,0,static_cast<cudaStream_t>(stream)>>>(x,weight,out);
    return cudaGetLastError();
}
