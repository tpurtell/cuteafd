#include "memory_failure.h"
// Native BF16 Qwen3-ASR AuT audio encoder runtime.
// Zero Python/Torch/Triton; fixed-workspace owner with cufftSetAutoAllocation(0),
// exact 256 B-aligned admission arithmetic (including measured cufftEstimateMany),
// and disjoint Stage A/B/C scratch slab lifetimes.
#include "cuteafd_qwen3_asr.h"
#include "blas_owner.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cufft.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>
#include <vector>

namespace {

constexpr uint64_t kBlasBytes = 8ULL << 20;
constexpr int kNfft = 400;
constexpr int kHop = 160;
constexpr int kHalfFft = 201;
constexpr int kMelBins = 128;
constexpr int kChunkFrames = 100;
constexpr int kStftTileFrames = 3000;
constexpr int kConvBatch = 2;
constexpr int kConvCh = 480;
constexpr int kDModel = 896;
constexpr int kAutHeads = 14;
constexpr int kAutHeadDim = 64;
constexpr int kAutFfn = 3584;
constexpr int kOutputDim = 1024;
constexpr int kMaxChunkTokens = 13;
constexpr int kAttnWindow = 104;
constexpr int kAttnTileWindows = 4;
constexpr int kAttnTileTokens = kAttnWindow * kAttnTileWindows;  // 416
constexpr int kFfnTileTokens = 512;
constexpr float kLayerNormEps = 1e-5f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kAttnScale = 0.125f;  // 1 / sqrt(64)

inline uint64_t align256(uint64_t n) { return (n + 255ULL) & ~255ULL; }

inline int qwen3_asr_cnn_tail_out(int r) {
  if (r <= 0) return 0;
  int a = (r + 1) / 2;
  int b = (a + 1) / 2;
  return (b + 1) / 2;
}

inline int qwen3_asr_output_tokens(int mel_frames) {
  if (mel_frames <= 0) return 0;
  return (mel_frames / kChunkFrames) * kMaxChunkTokens +
         qwen3_asr_cnn_tail_out(mel_frames % kChunkFrames);
}

__host__ __device__ __forceinline__ float bf16_to_f32(uint16_t value) {
  uint32_t bits = static_cast<uint32_t>(value) << 16;
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

__host__ __device__ __forceinline__ uint16_t f32_to_bf16(float value) {
  uint32_t bits = 0;
#ifdef __CUDA_ARCH__
  bits = __float_as_uint(value);
#else
  std::memcpy(&bits, &value, sizeof(bits));
#endif
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

__device__ __forceinline__ float exact_gelu(float x) {
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__device__ __forceinline__ int float_to_ordered_int(float v) {
  int bits = __float_as_int(v);
  return bits >= 0 ? bits : (bits ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_int_to_float(int bits) {
  return __int_as_float(bits >= 0 ? bits : (bits ^ 0x7fffffff));
}

// --- Stage A Kernels: WhisperFeatureExtractor STFT + Slaney Mel --------------

__global__ void whisper_frame_tile_kernel(
    const float* __restrict__ pcm,
    const float* __restrict__ hann,
    float* __restrict__ frames,
    int samples,
    int frame_start,
    int tile_len,
    int tile_capacity) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(tile_capacity) * kNfft;
  if (idx >= total) return;
  const int local_frame = static_cast<int>(idx / kNfft);
  const int k = static_cast<int>(idx % kNfft);
  if (local_frame >= tile_len) {
    frames[idx] = 0.0f;
    return;
  }
  const int64_t global_frame = static_cast<int64_t>(frame_start) + local_frame;
  int64_t pos = global_frame * kHop + k - (kNfft / 2);
  if (samples <= 1) {
    pos = 0;
  } else {
    while (pos < 0 || pos >= samples) {
      if (pos < 0) {
        pos = -pos;
      } else {
        pos = 2 * static_cast<int64_t>(samples - 1) - pos;
      }
    }
  }
  frames[idx] = pcm[pos] * hann[k];
}

__global__ void power_spectrum_kernel(
    const cufftComplex* __restrict__ complex_in,
    float* __restrict__ power_out,
    int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const cufftComplex c = complex_in[idx];
  power_out[idx] = c.x * c.x + c.y * c.y;
}

__global__ void init_global_max_kernel(int* global_max_int) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *global_max_int = float_to_ordered_int(-CUDART_INF_F);
  }
}

__global__ void log10_and_max_kernel(
    float* __restrict__ mel,
    int* __restrict__ global_max_int,
    int64_t count) {
  __shared__ float shared[256];
  const int tid = threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  float local_max = -CUDART_INF_F;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; i < count; i += stride) {
    const float clamped = fmaxf(mel[i], 1e-10f);
    const float logged = log10f(clamped);
    mel[i] = logged;
    local_max = fmaxf(local_max, logged);
  }
  shared[tid] = local_max;
  __syncthreads();
  for (int step = 128; step > 0; step >>= 1) {
    if (tid < step) {
      shared[tid] = fmaxf(shared[tid], shared[tid + step]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomicMax(global_max_int, float_to_ordered_int(shared[0]));
  }
}

__global__ void finalize_whisper_mel_kernel(
    float* __restrict__ mel,
    const int* __restrict__ global_max_int,
    int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float max_val = ordered_int_to_float(*global_max_int);
  const float floored = fmaxf(mel[idx], max_val - 8.0f);
  mel[idx] = (floored + 4.0f) * 0.25f;
}

// --- Stage B Kernels: B_conv=2 Independent 100-Frame Conv2D Stem -------------

__global__ void im2col_conv1_kernel(
    const float* __restrict__ mel_f32,
    uint16_t* __restrict__ im1_bf16,
    int mel_frames,
    int chunk_base,
    int b_cur,
    int w1) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(b_cur) * 64 * w1 * 9;
  if (idx >= total) return;
  const int k_idx = static_cast<int>(idx % 9);
  const int64_t pos = idx / 9;
  const int w_out = static_cast<int>(pos % w1);
  const int64_t bh = pos / w1;
  const int h_out = static_cast<int>(bh % 64);
  const int b = static_cast<int>(bh / 64);
  const int kh = k_idx / 3;
  const int kw = k_idx % 3;
  const int h_in = h_out * 2 + kh - 1;
  const int w_in = w_out * 2 + kw - 1;
  const int chunk_start = (chunk_base + b) * kChunkFrames;
  const int valid_len = min(kChunkFrames, mel_frames - chunk_start);
  uint16_t val = 0;
  if (h_in >= 0 && h_in < kMelBins && w_in >= 0 && w_in < valid_len) {
    val = f32_to_bf16(mel_f32[static_cast<int64_t>(chunk_start + w_in) * kMelBins + h_in]);
  }
  im1_bf16[idx] = val;
}

__global__ void im2col_nhwc_bf16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int b_cur,
    int h_in_size,
    int w_in_size,
    int h_out_size,
    int w_out_size,
    int channels) {
  const int64_t k_dim = static_cast<int64_t>(channels) * 9;
  const int64_t total = static_cast<int64_t>(b_cur) * h_out_size * w_out_size * k_dim;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int k = static_cast<int>(idx % k_dim);
    const int64_t row = idx / k_dim;
    const int w_out = static_cast<int>(row % w_out_size);
    const int64_t bh = row / w_out_size;
    const int h_out = static_cast<int>(bh % h_out_size);
    const int b = static_cast<int>(bh / h_out_size);
    const int c_in = k / 9;
    const int rem = k % 9;
    const int kh = rem / 3;
    const int kw = rem % 3;
    const int h_in = h_out * 2 + kh - 1;
    const int w_in = w_out * 2 + kw - 1;
    uint16_t val = 0;
    if (h_in >= 0 && h_in < h_in_size && w_in >= 0 && w_in < w_in_size) {
      const int64_t src_idx =
          ((static_cast<int64_t>(b) * h_in_size + h_in) * w_in_size + w_in) * channels + c_in;
      val = src[src_idx];
    }
    dst[idx] = val;
  }
}

__global__ void bias_gelu_f32_to_bf16_kernel(
    const float* __restrict__ in_f32,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    int64_t rows,
    int width) {
  const int64_t total = rows * width;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % width);
  const float x = in_f32[idx] + bf16_to_f32(bias_bf16[col]);
  out_bf16[idx] = f32_to_bf16(exact_gelu(x));
}

__global__ void bias_f32_to_bf16_kernel(
    const float* __restrict__ in_f32,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    int64_t rows,
    int width) {
  const int64_t total = rows * width;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % width);
  out_bf16[idx] = f32_to_bf16(in_f32[idx] + bf16_to_f32(bias_bf16[col]));
}

__global__ void bias_residual_add_f32_to_bf16_kernel(
    const float* __restrict__ in_f32,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ residual_inout,
    int64_t rows,
    int width) {
  const int64_t total = rows * width;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % width);
  const float delta = in_f32[idx] + bf16_to_f32(bias_bf16[col]);
  residual_inout[idx] = f32_to_bf16(bf16_to_f32(residual_inout[idx]) + delta);
}

// Permute [b_cur, 16(f), w3(t), 480(c)] -> [b_cur * w3, 480 * 16] matching
// PyTorch padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f).
__global__ void permute_conv3_to_conv_out_kernel(
    const uint16_t* __restrict__ out3_bf16,
    uint16_t* __restrict__ conv_out_in,
    int b_cur,
    int w3) {
  const int64_t total = static_cast<int64_t>(b_cur) * w3 * (kConvCh * 16);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int cf = static_cast<int>(idx % (kConvCh * 16));
  const int64_t bt = idx / (kConvCh * 16);
  const int t = static_cast<int>(bt % w3);
  const int b = static_cast<int>(bt / w3);
  const int c = cf / 16;
  const int f = cf % 16;
  const int64_t src_idx =
      ((static_cast<int64_t>(b) * 16 + f) * w3 + t) * kConvCh + c;
  conv_out_in[idx] = out3_bf16[src_idx];
}

__global__ void add_sin_pos_and_unmask_kernel(
    const float* __restrict__ conv_out_f32,
    const uint16_t* __restrict__ sin_pos_bf16,
    uint16_t* __restrict__ aut_hidden,
    int b_cur,
    int w3,
    int valid_t0,
    int valid_t1,
    int dst_base0,
    int dst_base1) {
  const int64_t total = static_cast<int64_t>(b_cur) * w3 * kDModel;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % kDModel);
  const int64_t bt = idx / kDModel;
  const int t = static_cast<int>(bt % w3);
  const int b = static_cast<int>(bt / w3);
  const int valid_t = (b == 0) ? valid_t0 : valid_t1;
  if (t >= valid_t) return;
  const int dst_row = ((b == 0) ? dst_base0 : dst_base1) + t;
  const float sum = conv_out_f32[idx] + bf16_to_f32(sin_pos_bf16[t * kDModel + d]);
  aut_hidden[static_cast<int64_t>(dst_row) * kDModel + d] = f32_to_bf16(sum);
}

// --- Stage C Kernels: 18-Layer Window-104 Bidirectional AuT Transformer ------

__global__ void layernorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    int rows,
    int hidden,
    float eps) {
  __shared__ float s_sum[256];
  __shared__ float s_sq[256];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const uint16_t* row_x = x + static_cast<int64_t>(row) * hidden;
  uint16_t* row_out = out + static_cast<int64_t>(row) * hidden;

  float sum = 0.0f;
  for (int i = tid; i < hidden; i += 256) {
    sum += bf16_to_f32(row_x[i]);
  }
  s_sum[tid] = sum;
  __syncthreads();
  for (int step = 128; step > 0; step >>= 1) {
    if (tid < step) s_sum[tid] += s_sum[tid + step];
    __syncthreads();
  }
  const float mean = s_sum[0] / static_cast<float>(hidden);

  float sq = 0.0f;
  for (int i = tid; i < hidden; i += 256) {
    const float diff = bf16_to_f32(row_x[i]) - mean;
    sq += diff * diff;
  }
  s_sq[tid] = sq;
  __syncthreads();
  for (int step = 128; step > 0; step >>= 1) {
    if (tid < step) s_sq[tid] += s_sq[tid + step];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_sq[0] / static_cast<float>(hidden) + eps);
  for (int i = tid; i < hidden; i += 256) {
    const float norm = (bf16_to_f32(row_x[i]) - mean) * inv_std;
    row_out[i] = f32_to_bf16(norm * bf16_to_f32(w[i]) + bf16_to_f32(b[i]));
  }
}

// Pack [n_win, W, 14, 64] -> [n_win, 14, W, 64]
__global__ void pack_heads_bf16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n_win,
    int win_len) {
  const int64_t total = static_cast<int64_t>(n_win) * win_len * kDModel;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % kAutHeadDim);
  const int64_t rem1 = idx / kAutHeadDim;
  const int h = static_cast<int>(rem1 % kAutHeads);
  const int64_t rem2 = rem1 / kAutHeads;
  const int t = static_cast<int>(rem2 % win_len);
  const int w = static_cast<int>(rem2 / win_len);
  const int64_t dst_idx =
      ((static_cast<int64_t>(w) * kAutHeads + h) * win_len + t) * kAutHeadDim + d;
  dst[dst_idx] = src[idx];
}

// Unpack [n_win, 14, W, 64] -> [n_win, W, 14, 64]
__global__ void unpack_heads_bf16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n_win,
    int win_len) {
  const int64_t total = static_cast<int64_t>(n_win) * win_len * kDModel;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % kAutHeadDim);
  const int64_t rem1 = idx / kAutHeadDim;
  const int h = static_cast<int>(rem1 % kAutHeads);
  const int64_t rem2 = rem1 / kAutHeads;
  const int t = static_cast<int>(rem2 % win_len);
  const int w = static_cast<int>(rem2 / win_len);
  const int64_t src_idx =
      ((static_cast<int64_t>(w) * kAutHeads + h) * win_len + t) * kAutHeadDim + d;
  dst[idx] = src[src_idx];
}

// Row-wise FP32 softmax on scores [batches * win_len, win_len] -> probs_bf16.
// Uses distinct shared arrays for max and sum reductions so warp 0 can never
// clobber max_v before warps 2..3 (keys 64..103) read it.
__global__ void softmax_window_f32_to_bf16_kernel(
    const float* __restrict__ scores,
    uint16_t* __restrict__ probs_bf16,
    int num_rows,
    int win_len) {
  __shared__ float s_max[128];
  __shared__ float s_sum[128];
  const int row = blockIdx.x;
  if (row >= num_rows) return;
  const int tid = threadIdx.x;
  const float* row_in = scores + static_cast<int64_t>(row) * win_len;
  uint16_t* row_out = probs_bf16 + static_cast<int64_t>(row) * win_len;

  float v = (tid < win_len) ? row_in[tid] : -CUDART_INF_F;
  s_max[tid] = v;
  __syncthreads();
  for (int step = 64; step > 0; step >>= 1) {
    if (tid < step) s_max[tid] = fmaxf(s_max[tid], s_max[tid + step]);
    __syncthreads();
  }
  const float max_v = s_max[0];

  float e = (tid < win_len) ? expf(v - max_v) : 0.0f;
  s_sum[tid] = e;
  __syncthreads();
  for (int step = 64; step > 0; step >>= 1) {
    if (tid < step) s_sum[tid] += s_sum[tid + step];
    __syncthreads();
  }
  const float inv_sum = 1.0f / fmaxf(s_sum[0], 1e-20f);
  if (tid < win_len) {
    row_out[tid] = f32_to_bf16(e * inv_sum);
  }
}

__global__ void residual_add_inplace_bf16_kernel(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ delta,
    int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  residual[idx] = f32_to_bf16(bf16_to_f32(residual[idx]) + bf16_to_f32(delta[idx]));
}

// --- Host Static Table Builders (Exact Whisper + Qwen3-ASR Math) -------------

void build_periodic_hann_400(std::vector<float>& hann) {
  hann.resize(kNfft);
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  for (int k = 0; k < kNfft; ++k) {
    hann[k] = static_cast<float>(0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(k) / kNfft)));
  }
}

double hz_to_mel_slaney(double freq) {
  constexpr double kMinLogHz = 1000.0;
  constexpr double kMinLogMel = 15.0;
  const double logstep = 27.0 / std::log(6.4);
  if (freq >= kMinLogHz) {
    return kMinLogMel + std::log(freq / kMinLogHz) * logstep;
  }
  return 3.0 * freq / 200.0;
}

double mel_to_hz_slaney(double mel) {
  constexpr double kMinLogHz = 1000.0;
  constexpr double kMinLogMel = 15.0;
  const double logstep = std::log(6.4) / 27.0;
  if (mel >= kMinLogMel) {
    return kMinLogHz * std::exp(logstep * (mel - kMinLogMel));
  }
  return 200.0 * mel / 3.0;
}

// Matches HuggingFace transformers.audio_utils.mel_filter_bank(
//   num_frequency_bins=201, num_mel_filters=128, min_frequency=0.0,
//   max_frequency=8000.0, sampling_rate=16000, norm="slaney", mel_scale="slaney")
// Stored row-major [201, 128] (freq * 128 + mel_bin).
void build_slaney_mel_filterbank(std::vector<float>& fb) {
  fb.assign(kHalfFft * kMelBins, 0.0f);
  const double mel_min = hz_to_mel_slaney(0.0);
  const double mel_max = hz_to_mel_slaney(8000.0);
  std::vector<double> filter_freqs(kMelBins + 2);
  for (int i = 0; i < kMelBins + 2; ++i) {
    const double mel = mel_min + (mel_max - mel_min) * static_cast<double>(i) / (kMelBins + 1);
    filter_freqs[i] = mel_to_hz_slaney(mel);
  }
  for (int f = 0; f < kHalfFft; ++f) {
    const double fft_freq = 8000.0 * static_cast<double>(f) / (kHalfFft - 1);
    for (int m = 0; m < kMelBins; ++m) {
      const double f_left = filter_freqs[m];
      const double f_center = filter_freqs[m + 1];
      const double f_right = filter_freqs[m + 2];
      const double down = (fft_freq - f_left) / (f_center - f_left);
      const double up = (f_right - fft_freq) / (f_right - f_center);
      const double tri = std::max(0.0, std::min(down, up));
      const double enorm = 2.0 / (f_right - f_left);
      fb[f * kMelBins + m] = static_cast<float>(tri * enorm);
    }
  }
}

// Matches SinusoidsPositionEmbedding(1500, 896, max_timescale=10000)[:13] cast to BF16.
void build_sinusoids_pos_bf16(std::vector<uint16_t>& pos_table) {
  pos_table.resize(kMaxChunkTokens * kDModel);
  constexpr int kHalf = kDModel / 2;  // 448
  const double log_inc = std::log(10000.0) / static_cast<double>(kHalf - 1);
  for (int p = 0; p < kMaxChunkTokens; ++p) {
    for (int i = 0; i < kHalf; ++i) {
      const double inv_ts = std::exp(-log_inc * static_cast<double>(i));
      const double scaled = static_cast<double>(p) * inv_ts;
      pos_table[p * kDModel + i] = f32_to_bf16(static_cast<float>(std::sin(scaled)));
      pos_table[p * kDModel + kHalf + i] = f32_to_bf16(static_cast<float>(std::cos(scaled)));
    }
  }
}

// --- Owner & Exact Layout Arithmetic (codex #4674) ---------------------------

struct AudioOwner {
  cuteafd_qwen3_asr_audio_spec spec{};
  cuteafd_qwen3_asr_audio_ledger ledger{};
  int device = 0;
  int max_mel_frames = 0;
  int max_tokens = 0;
  int stft_tile_frames = 0;
  cudaStream_t stream = nullptr;
  std::shared_ptr<cuteafd::BlasOwner> blas_owner;
  cublasHandle_t blas = nullptr;
  cufftHandle fft = 0;
  unsigned char* weights = nullptr;
  unsigned char* workspace = nullptr;

  // Persistent AuT buffers inside workspace:
  float* hann = nullptr;
  float* mel_filter = nullptr;
  uint16_t* sin_pos = nullptr;
  uint16_t* aut_hidden = nullptr;
  uint16_t* aut_out = nullptr;
  int* global_max_int = nullptr;
  void* blas_workspace = nullptr;
  void* fft_workspace = nullptr;

  // Aliased Stage A/B/C slab base:
  unsigned char* slab = nullptr;
  // Stage A pointers (mel_f32 at slab offset 0):
  float* mel_f32 = nullptr;
  float* pcm_f32 = nullptr;
  float* frames_f32 = nullptr;
  cufftComplex* complex_f32 = nullptr;
  float* power_f32 = nullptr;
  // Stage B pointers (mel_f32 live at offset 0):
  uint16_t* out1_bf16 = nullptr;
  uint16_t* im1_bf16 = nullptr;
  float* out1_f32 = nullptr;
  uint16_t* out2_bf16 = nullptr;
  uint16_t* im2_bf16 = nullptr;
  float* out2_f32 = nullptr;
  uint16_t* im3_bf16 = nullptr;
  float* out3_f32 = nullptr;
  uint16_t* out3_bf16 = nullptr;
  uint16_t* conv_out_in_bf16 = nullptr;
  float* conv_out_f32 = nullptr;
  // Stage C pointers (mel_f32 & pcm_f32 dead; starts at slab offset 0):
  uint16_t* norm_bf16 = nullptr;
  uint16_t* attn_out_bf16 = nullptr;
  uint16_t* q_bf16 = nullptr;
  uint16_t* k_bf16 = nullptr;
  uint16_t* v_bf16 = nullptr;
  uint16_t* q_packed_bf16 = nullptr;
  uint16_t* k_packed_bf16 = nullptr;
  uint16_t* v_packed_bf16 = nullptr;
  float* scores_f32 = nullptr;
  uint16_t* probs_bf16 = nullptr;
  uint16_t* ctx_packed_bf16 = nullptr;
  float* proj_f32 = nullptr;
  float* fc1_f32 = nullptr;
  uint16_t* fc1_bf16 = nullptr;

  bool uploaded = false;
  bool external_backing = false;
  std::vector<float> host_hann;
  std::vector<float> host_mel_fb;
  std::vector<uint16_t> host_sin_pos;
};

int bs(cublasStatus_t s) { return cuteafd::raw_cuda_status(s); }
int fs(cufftResult s) { return s == CUFFT_SUCCESS ? 0 : -1000 - static_cast<int>(s); }

int drain(AudioOwner* o, int first) {
  cudaError_t e = cudaStreamSynchronize(o->stream);
  return first ? first : static_cast<int>(e);
}

bool extent_ok(const cuteafd_qwen3_asr_audio_spec& s, uint64_t offset, uint64_t bytes) {
  return (offset % 256ULL) == 0 && offset <= s.weight_bytes && bytes <= (s.weight_bytes - offset);
}

bool validate_spec(const cuteafd_qwen3_asr_audio_spec& s) {
  if (s.abi_version != CUTEAFD_QWEN3_ASR_AUDIO_ABI) return false;
  if (s.max_samples < CUTEAFD_QWEN3_ASR_MIN_SAMPLES || s.max_samples > CUTEAFD_QWEN3_ASR_MAX_SAMPLES)
    return false;
  if (s.weight_bytes == 0 || (s.weight_bytes % 256ULL) != 0 || s.weight_bytes > (2ULL << 30))
    return false;
  if (!extent_ok(s, s.conv2d1_w, uint64_t(kConvCh) * 1 * 9 * 2) ||
      !extent_ok(s, s.conv2d1_b, uint64_t(kConvCh) * 2) ||
      !extent_ok(s, s.conv2d2_w, uint64_t(kConvCh) * kConvCh * 9 * 2) ||
      !extent_ok(s, s.conv2d2_b, uint64_t(kConvCh) * 2) ||
      !extent_ok(s, s.conv2d3_w, uint64_t(kConvCh) * kConvCh * 9 * 2) ||
      !extent_ok(s, s.conv2d3_b, uint64_t(kConvCh) * 2) ||
      !extent_ok(s, s.conv_out_w, uint64_t(kDModel) * (kConvCh * 16) * 2)) {
    return false;
  }
  const uint64_t vec_d = uint64_t(kDModel) * 2;
  const uint64_t mat_dd = uint64_t(kDModel) * kDModel * 2;
  const uint64_t vec_ffn = uint64_t(kAutFfn) * 2;
  const uint64_t mat_ffn = uint64_t(kAutFfn) * kDModel * 2;
  for (int i = 0; i < CUTEAFD_QWEN3_ASR_AUT_LAYERS; ++i) {
    const auto& l = s.layers[i];
    if (!extent_ok(s, l.self_attn_ln_w, vec_d) || !extent_ok(s, l.self_attn_ln_b, vec_d) ||
        !extent_ok(s, l.q_w, mat_dd) || !extent_ok(s, l.q_b, vec_d) ||
        !extent_ok(s, l.k_w, mat_dd) || !extent_ok(s, l.k_b, vec_d) ||
        !extent_ok(s, l.v_w, mat_dd) || !extent_ok(s, l.v_b, vec_d) ||
        !extent_ok(s, l.o_w, mat_dd) || !extent_ok(s, l.o_b, vec_d) ||
        !extent_ok(s, l.final_ln_w, vec_d) || !extent_ok(s, l.final_ln_b, vec_d) ||
        !extent_ok(s, l.fc1_w, mat_ffn) || !extent_ok(s, l.fc1_b, vec_ffn) ||
        !extent_ok(s, l.fc2_w, mat_ffn) || !extent_ok(s, l.fc2_b, vec_d)) {
      return false;
    }
  }
  return extent_ok(s, s.ln_post_w, vec_d) && extent_ok(s, s.ln_post_b, vec_d) &&
         extent_ok(s, s.proj1_w, mat_dd) && extent_ok(s, s.proj1_b, vec_d) &&
         extent_ok(s, s.proj2_w, uint64_t(kOutputDim) * kDModel * 2) &&
         extent_ok(s, s.proj2_b, uint64_t(kOutputDim) * 2);
}

int estimate_cufft_work(int stft_tile_frames, uint64_t* out_bytes) {
  int n = kNfft;
  size_t est = 0;
  cufftResult rc = cufftEstimateMany(
      1, &n, nullptr, 1, kNfft, nullptr, 1, kHalfFft, CUFFT_R2C, stft_tile_frames, &est);
  if (rc != CUFFT_SUCCESS) return fs(rc);
  *out_bytes = align256(std::max<uint64_t>(static_cast<uint64_t>(est), 256ULL));
  return 0;
}

// Single source of truth for both required() and create(): exact 256 B-aligned
// buffer placement across persistent buffers, Stage A/B/C aliased slab, cuBLAS, and cuFFT.
int layout_workspace(AudioOwner* o, uint64_t fft_work_bytes) {
  o->max_mel_frames = static_cast<int>(o->spec.max_samples / kHop);
  o->max_tokens = qwen3_asr_output_tokens(o->max_mel_frames);
  o->stft_tile_frames = std::min(o->max_mel_frames, kStftTileFrames);

  uint64_t cursor = 0;
  auto take_base = [&](unsigned char* base, uint64_t& cur, auto& ptr, uint64_t bytes) {
    using P = typename std::remove_reference<decltype(ptr)>::type;
    ptr = base ? reinterpret_cast<P>(base + cur) : nullptr;
    cur += align256(bytes);
  };

  // 1. Persistent AuT buffers
  take_base(o->workspace, cursor, o->hann, uint64_t(kNfft) * sizeof(float));
  take_base(o->workspace, cursor, o->mel_filter, uint64_t(kHalfFft) * kMelBins * sizeof(float));
  take_base(o->workspace, cursor, o->sin_pos, uint64_t(kMaxChunkTokens) * kDModel * sizeof(uint16_t));
  take_base(o->workspace, cursor, o->aut_hidden, uint64_t(o->max_tokens) * kDModel * sizeof(uint16_t));
  take_base(o->workspace, cursor, o->aut_out, uint64_t(o->max_tokens) * kOutputDim * sizeof(uint16_t));
  take_base(o->workspace, cursor, o->global_max_int, sizeof(int));
  const uint64_t persistent_bytes = cursor;

  // 2. Aliased Stage A / B / C slab (non-overlapping live lifetimes)
  o->slab = o->workspace ? (o->workspace + cursor) : nullptr;

  // Stage A: STFT in <=3000-frame tiles -> full mel_f32
  uint64_t cur_a = 0;
  take_base(o->slab, cur_a, o->mel_f32, uint64_t(o->max_mel_frames) * kMelBins * sizeof(float));
  const uint64_t after_mel = cur_a;
  take_base(o->slab, cur_a, o->pcm_f32, uint64_t(o->spec.max_samples) * sizeof(float));
  take_base(o->slab, cur_a, o->frames_f32, uint64_t(o->stft_tile_frames) * kNfft * sizeof(float));
  take_base(o->slab, cur_a, o->complex_f32, uint64_t(o->stft_tile_frames) * kHalfFft * sizeof(cufftComplex));
  take_base(o->slab, cur_a, o->power_f32, uint64_t(o->stft_tile_frames) * kHalfFft * sizeof(float));
  const uint64_t stage_a_bytes = cur_a;

  // Stage B: B_conv=2 Conv2D stem (mel_f32 stays LIVE at slab offset 0)
  const int max_cw = std::min(o->max_mel_frames, kChunkFrames);
  const int max_w1 = (max_cw + 1) / 2;
  const int max_w2 = (max_w1 + 1) / 2;
  const int max_w3 = (max_w2 + 1) / 2;

  uint64_t cur_b = after_mel;
  take_base(o->slab, cur_b, o->out1_bf16, uint64_t(kConvBatch) * 64 * max_w1 * kConvCh * sizeof(uint16_t));
  const uint64_t after_out1 = cur_b;

  // B1: conv2d1 live = {mel_f32, out1_bf16, im1_bf16, out1_f32}
  uint64_t cur_b1 = after_out1;
  take_base(o->slab, cur_b1, o->im1_bf16, uint64_t(kConvBatch) * 64 * max_w1 * 9 * sizeof(uint16_t));
  take_base(o->slab, cur_b1, o->out1_f32, uint64_t(kConvBatch) * 64 * max_w1 * kConvCh * sizeof(float));

  // B2: conv2d2 live = {mel_f32, out1_bf16, out2_bf16, im2_bf16, out2_f32}
  uint64_t cur_b2 = after_out1;
  take_base(o->slab, cur_b2, o->out2_bf16, uint64_t(kConvBatch) * 32 * max_w2 * kConvCh * sizeof(uint16_t));
  const uint64_t after_out2 = cur_b2;
  take_base(o->slab, cur_b2, o->im2_bf16, uint64_t(kConvBatch) * 32 * max_w2 * (kConvCh * 9) * sizeof(uint16_t));
  take_base(o->slab, cur_b2, o->out2_f32, uint64_t(kConvBatch) * 32 * max_w2 * kConvCh * sizeof(float));

  // B3: conv2d3 + conv_out live = {mel_f32, out2_bf16, im3_bf16, out3_f32, out3_bf16, conv_out_in, conv_out_f32}
  uint64_t cur_b3 = after_out2;
  take_base(o->slab, cur_b3, o->im3_bf16, uint64_t(kConvBatch) * 16 * max_w3 * (kConvCh * 9) * sizeof(uint16_t));
  take_base(o->slab, cur_b3, o->out3_f32, uint64_t(kConvBatch) * 16 * max_w3 * kConvCh * sizeof(float));
  take_base(o->slab, cur_b3, o->out3_bf16, uint64_t(kConvBatch) * 16 * max_w3 * kConvCh * sizeof(uint16_t));
  take_base(o->slab, cur_b3, o->conv_out_in_bf16, uint64_t(kConvBatch) * max_w3 * (kConvCh * 16) * sizeof(uint16_t));
  take_base(o->slab, cur_b3, o->conv_out_f32, uint64_t(kConvBatch) * max_w3 * kDModel * sizeof(float));
  const uint64_t stage_b_bytes = std::max({cur_b1, cur_b2, cur_b3});

  // Stage C: 18-layer AuT transformer + projector (mel_f32 & pcm_f32 dead; offset 0)
  const int attn_tile = std::min(o->max_tokens, kAttnTileTokens);
  const int ffn_tile = std::min(o->max_tokens, kFfnTileTokens);
  const int max_win = std::min(o->max_tokens, kAttnWindow);
  const int max_win_in_tile = std::min(kAttnTileWindows, (attn_tile + kAttnWindow - 1) / kAttnWindow);

  uint64_t cur_c = 0;
  take_base(o->slab, cur_c, o->norm_bf16, uint64_t(o->max_tokens) * kDModel * sizeof(uint16_t));
  take_base(o->slab, cur_c, o->attn_out_bf16, uint64_t(o->max_tokens) * kDModel * sizeof(uint16_t));
  take_base(o->slab, cur_c, o->q_bf16, uint64_t(attn_tile) * kDModel * sizeof(uint16_t));
  take_base(o->slab, cur_c, o->k_bf16, uint64_t(attn_tile) * kDModel * sizeof(uint16_t));
  take_base(o->slab, cur_c, o->v_bf16, uint64_t(attn_tile) * kDModel * sizeof(uint16_t));
  take_base(o->slab, cur_c, o->q_packed_bf16, uint64_t(attn_tile) * kDModel * sizeof(uint16_t));
  take_base(o->slab, cur_c, o->k_packed_bf16, uint64_t(attn_tile) * kDModel * sizeof(uint16_t));
  take_base(o->slab, cur_c, o->v_packed_bf16, uint64_t(attn_tile) * kDModel * sizeof(uint16_t));
  take_base(o->slab, cur_c, o->scores_f32,
            uint64_t(max_win_in_tile) * kAutHeads * max_win * max_win * sizeof(float));
  take_base(o->slab, cur_c, o->probs_bf16,
            uint64_t(max_win_in_tile) * kAutHeads * max_win * max_win * sizeof(uint16_t));
  take_base(o->slab, cur_c, o->ctx_packed_bf16, uint64_t(attn_tile) * kDModel * sizeof(uint16_t));
  take_base(o->slab, cur_c, o->proj_f32,
            uint64_t(std::max(attn_tile, ffn_tile)) * kOutputDim * sizeof(float));
  take_base(o->slab, cur_c, o->fc1_f32, uint64_t(ffn_tile) * kAutFfn * sizeof(float));
  take_base(o->slab, cur_c, o->fc1_bf16, uint64_t(ffn_tile) * kAutFfn * sizeof(uint16_t));
  const uint64_t stage_c_bytes = cur_c;

  const uint64_t slab_bytes = std::max({stage_a_bytes, stage_b_bytes, stage_c_bytes});
  cursor += slab_bytes;

  // 3. Dedicated cuBLAS & cuFFT workspaces
  take_base(o->workspace, cursor, o->blas_workspace, kBlasBytes);
  take_base(o->workspace, cursor, o->fft_workspace, fft_work_bytes);

  o->ledger.weights = o->spec.weight_bytes;
  o->ledger.persistent_scratch = persistent_bytes;
  o->ledger.stage_a_bytes = stage_a_bytes;
  o->ledger.stage_b_bytes = stage_b_bytes;
  o->ledger.stage_c_bytes = stage_c_bytes;
  o->ledger.aliased_slab_bytes = slab_bytes;
  o->ledger.blas_workspace = kBlasBytes;
  o->ledger.fft_workspace = fft_work_bytes;
  o->ledger.workspace_total = cursor;
  return 0;
}

const uint16_t* w_bf16(const AudioOwner* o, uint64_t offset) {
  return reinterpret_cast<const uint16_t*>(o->weights + offset);
}

int bind_blas(AudioOwner* o) {
  return bs(cuteafd::bind_blas(
      o->blas_owner, o->stream, o->blas_workspace, kBlasBytes,
      CUBLAS_DEFAULT_MATH, CUBLAS_ATOMICS_NOT_ALLOWED));
}

// Compute Y_f32[m, n] = X_bf16[m, k] @ W_bf16[n, k]^T using FP32 accumulation.
int gemm_bf16_to_f32(
    AudioOwner* o, const uint16_t* x, uint64_t w_off, int m, int n, int k, float* y_f32) {
  int e = bind_blas(o);
  if (e) return e;
  const float one = 1.0f;
  const float zero = 0.0f;
  return bs(cublasGemmEx(
      o->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
      &one, w_bf16(o, w_off), CUDA_R_16BF, k,
      x, CUDA_R_16BF, k,
      &zero, y_f32, CUDA_R_32F, n,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

int observe_stage(
    AudioOwner* o, cuteafd_qwen3_asr_audio_observer cb, void* ctx,
    int32_t stage, const void* ptr, int32_t rows, int32_t width, int32_t is_bf16) {
  if (!cb) return 0;
  int e = drain(o, 0);
  return e ? e : cb(ctx, stage, ptr, rows, width, is_bf16);
}

int release_owner(AudioOwner* o, uint32_t* released) {
  *released = 0;
  int previous = -1;
  cudaGetDevice(&previous);
  int first = cudaSetDevice(o->device);
  if (o->stream) first = drain(o, first);
  if (o->fft) {
    int e = fs(cufftDestroy(o->fft));
    if (!first) first = e;
    o->fft = 0;
  }
  o->blas_owner.reset();
  o->blas = nullptr;
  if (o->weights) {
    if (o->external_backing) {
      o->weights = nullptr;
    } else {
      int e = static_cast<int>(cudaFree(o->weights));
      if (!e) {
        *released |= CUTEAFD_MEDIA_RELEASED_WEIGHTS;
        o->weights = nullptr;
      }
      if (!first) first = e;
    }
  }
  if (o->workspace) {
    if (o->external_backing) {
      o->workspace = nullptr;
    } else {
      int e = static_cast<int>(cudaFree(o->workspace));
      if (!e) {
        *released |= CUTEAFD_MEDIA_RELEASED_WORKSPACE;
        o->workspace = nullptr;
      }
      if (!first) first = e;
    }
  }
  if (o->stream) {
    int e = static_cast<int>(cudaStreamDestroy(o->stream));
    if (!first) first = e;
    o->stream = nullptr;
  }
  if (previous >= 0 && previous != o->device) cudaSetDevice(previous);
  return first;
}

}  // namespace

extern "C" int32_t cuteafd_qwen3_asr_audio_required(
    const cuteafd_qwen3_asr_audio_spec* spec,
    cuteafd_qwen3_asr_audio_ledger* out) {
  if (!spec || !out || !validate_spec(*spec)) return cudaErrorInvalidValue;
  AudioOwner o;
  o.spec = *spec;
  const int max_frames = static_cast<int>(spec->max_samples / kHop);
  const int tile_frames = std::min(max_frames, kStftTileFrames);
  uint64_t fft_work = 0;
  int e = estimate_cufft_work(tile_frames, &fft_work);
  if (e) return e;
  e = layout_workspace(&o, fft_work);
  if (e) return e;
  *out = o.ledger;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_create(
    const cuteafd_qwen3_asr_audio_spec* spec,
    int32_t device,
    uint64_t admitted_bytes,
    const cuteafd_media_tags* tags,
    void** out_owner) {
  if (!out_owner || !tags) return cudaErrorInvalidValue;
  *out_owner = nullptr;
  cuteafd_qwen3_asr_audio_ledger ledger{};
  int e = cuteafd_qwen3_asr_audio_required(spec, &ledger);
  if (e) return e;
  if (admitted_bytes < ledger.weights + ledger.workspace_total) {
    return cudaErrorMemoryAllocation;
  }
  e = static_cast<int>(cudaSetDevice(device));
  if (e) return e;

  auto* o = new (std::nothrow) AudioOwner;
  if (!o) return cudaErrorMemoryAllocation;
  o->spec = *spec;
  o->device = device;
  o->ledger = ledger;

  auto fail = [&](int rc) -> int32_t {
    uint32_t released = 0;
    release_owner(o, &released);
    if (o->weights || o->workspace) {
      *out_owner = o;
    } else {
      delete o;
    }
    return rc;
  };

  int low = 0, high = 0;
  e = static_cast<int>(cudaDeviceGetStreamPriorityRange(&low, &high));
  if (e) return fail(e);
  e = static_cast<int>(cudaStreamCreateWithPriority(&o->stream, cudaStreamNonBlocking, low));
  if (e) return fail(e);

  e = cuteafd_media_allocate(
      reinterpret_cast<void**>(&o->weights), ledger.weights, tags->weight_kind, tags->weight_owner);
  if (e) return fail(e);
  ++o->ledger.device_allocations;

  e = cuteafd_media_allocate(
      reinterpret_cast<void**>(&o->workspace), ledger.workspace_total,
      tags->workspace_kind, tags->workspace_owner);
  if (e) return fail(e);
  ++o->ledger.device_allocations;

  layout_workspace(o, ledger.fft_workspace);

  e = bs(cuteafd::borrow_blas(false, o->blas_owner, "sidecar/qwen3-asr/workspace"));
  if (e) return fail(e);
  o->blas = o->blas_owner->gemm;
  e = bind_blas(o);
  if (e) return fail(e);

  e = fs(cufftCreate(&o->fft));
  if (e) return fail(e);
  e = fs(cufftSetAutoAllocation(o->fft, 0));
  if (e) return fail(e);
  int n = kNfft;
  size_t real_work = 0;
  e = fs(cufftMakePlanMany(
      o->fft, 1, &n, nullptr, 1, kNfft, nullptr, 1, kHalfFft, CUFFT_R2C,
      o->stft_tile_frames, &real_work));
  if (e) return fail(e);
  if (real_work > o->ledger.fft_workspace) {
    return fail(cudaErrorMemoryAllocation);
  }
  e = fs(cufftSetWorkArea(o->fft, o->fft_workspace));
  if (e) return fail(e);
  e = fs(cufftSetStream(o->fft, o->stream));
  if (e) return fail(e);

  *out_owner = o;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_create_external_cold(
    const cuteafd_qwen3_asr_audio_spec* spec,
    int32_t device,
    void** out_owner) {
  if (!out_owner) return cudaErrorInvalidValue;
  *out_owner = nullptr;
  cuteafd_qwen3_asr_audio_ledger ledger{};
  int e = cuteafd_qwen3_asr_audio_required(spec, &ledger);
  if (e) return e;
  e = static_cast<int>(cudaSetDevice(device));
  if (e) return e;

  auto* o = new (std::nothrow) AudioOwner;
  if (!o) return cudaErrorMemoryAllocation;
  o->spec = *spec;
  o->device = device;
  o->ledger = ledger;
  o->ledger.device_allocations = 0;
  o->external_backing = true;
  o->max_mel_frames = static_cast<int>(spec->max_samples / kHop);
  o->max_tokens = qwen3_asr_output_tokens(o->max_mel_frames);
  o->stft_tile_frames = std::min(o->max_mel_frames, kStftTileFrames);

  auto fail = [&](int rc) -> int32_t {
    uint32_t released = 0;
    release_owner(o, &released);
    delete o;
    return rc;
  };

  // Precompute small CPU constant tables once so every elastic wake copies asynchronously
  // without CPU recomputation and without touching any GPU memory while Cold.
  build_periodic_hann_400(o->host_hann);
  build_slaney_mel_filterbank(o->host_mel_fb);
  build_sinusoids_pos_bf16(o->host_sin_pos);

  int low = 0, high = 0;
  e = static_cast<int>(cudaDeviceGetStreamPriorityRange(&low, &high));
  if (e) return fail(e);
  e = static_cast<int>(cudaStreamCreateWithPriority(&o->stream, cudaStreamNonBlocking, low));
  if (e) return fail(e);

  // Pre-warm thread-local cuBLAS handle & `cufftSetAutoAllocation(0)` cuFFT plan at boot
  // (before primary baseline sampling) while allocating ZERO sidecar weight/workspace arenas.
  e = bs(cuteafd::borrow_blas(false, o->blas_owner, "sidecar/qwen3-asr/workspace"));
  if (e) return fail(e);
  o->blas = o->blas_owner->gemm;

  cufftHandle fft = 0;
  e = fs(cufftCreate(&fft));
  if (e) return fail(e);
  e = fs(cufftSetAutoAllocation(fft, 0));
  if (e) {
    (void)cufftDestroy(fft);
    return fail(e);
  }
  int n = kNfft;
  size_t real_work = 0;
  e = fs(cufftMakePlanMany(
      fft, 1, &n, nullptr, 1, kNfft, nullptr, 1, kHalfFft, CUFFT_R2C,
      o->stft_tile_frames, &real_work));
  if (e) {
    (void)cufftDestroy(fft);
    return fail(e);
  }
  if (real_work > o->ledger.fft_workspace) {
    (void)cufftDestroy(fft);
    return fail(cudaErrorMemoryAllocation);
  }
  o->fft = fft;

  *out_owner = o;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_bind_external_va(
    void* opaque,
    void* weights_va,
    uint64_t weights_bytes,
    void* workspace_va,
    uint64_t workspace_bytes) {
  if (!opaque || !weights_va || !workspace_va) return cudaErrorInvalidValue;
  if ((reinterpret_cast<uintptr_t>(weights_va) % 256ULL) != 0 ||
      (reinterpret_cast<uintptr_t>(workspace_va) % 256ULL) != 0) {
    return cudaErrorInvalidValue;
  }
  auto* o = static_cast<AudioOwner*>(opaque);
  if (!o->external_backing || o->uploaded || o->weights != nullptr) {
    return cudaErrorInvalidValue;
  }
  if (weights_bytes < o->ledger.weights || workspace_bytes < o->ledger.workspace_total) {
    return cudaErrorMemoryAllocation;
  }
  o->weights = static_cast<unsigned char*>(weights_va);
  o->workspace = static_cast<unsigned char*>(workspace_va);
  // Pure pointer arithmetic across invariant external VAs (zero GPU dereferences while Cold).
  layout_workspace(o, o->ledger.fft_workspace);
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_create_external(
    const cuteafd_qwen3_asr_audio_spec* spec,
    int32_t device,
    void* weights_va,
    uint64_t weights_bytes,
    void* workspace_va,
    uint64_t workspace_bytes,
    void** out_owner) {
  if (!out_owner || !weights_va || !workspace_va) return cudaErrorInvalidValue;
  *out_owner = nullptr;
  void* owner = nullptr;
  int e = cuteafd_qwen3_asr_audio_create_external_cold(spec, device, &owner);
  if (e) return e;
  e = cuteafd_qwen3_asr_audio_bind_external_va(
      owner, weights_va, weights_bytes, workspace_va, workspace_bytes);
  if (e) {
    (void)cuteafd_qwen3_asr_audio_destroy(owner);
    return e;
  }
  *out_owner = owner;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_stream(void* opaque, void** out_stream) {
  if (!opaque || !out_stream) return cudaErrorInvalidValue;
  *out_stream = static_cast<void*>(static_cast<AudioOwner*>(opaque)->stream);
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_invalidate_external(void* opaque) {
  if (!opaque) return cudaErrorInvalidValue;
  auto* o = static_cast<AudioOwner*>(opaque);
  if (!o->external_backing) return cudaErrorInvalidValue;
  o->uploaded = false;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_reinit_external(void* opaque) {
  if (!opaque) return cudaErrorInvalidValue;
  auto* o = static_cast<AudioOwner*>(opaque);
  if (!o->external_backing || !o->weights || !o->workspace) return cudaErrorInvalidValue;
  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) {
    e = static_cast<int>(cudaSetDevice(o->device));
    if (e) return e;
  }

  if (!o->blas_owner) {
    e = bs(cuteafd::borrow_blas(false, o->blas_owner, "sidecar/qwen3-asr/workspace"));
    if (e) return e;
    o->blas = o->blas_owner->gemm;
  }
  e = bind_blas(o);
  if (e) return e;

  if (!o->fft) {
    cufftHandle fft = 0;
    e = fs(cufftCreate(&fft));
    if (e) return e;
    e = fs(cufftSetAutoAllocation(fft, 0));
    if (e) {
      (void)cufftDestroy(fft);
      return e;
    }
    int n = kNfft;
    size_t real_work = 0;
    e = fs(cufftMakePlanMany(
        fft, 1, &n, nullptr, 1, kNfft, nullptr, 1, kHalfFft, CUFFT_R2C,
        o->stft_tile_frames, &real_work));
    if (e) {
      (void)cufftDestroy(fft);
      return e;
    }
    if (real_work > o->ledger.fft_workspace) {
      (void)cufftDestroy(fft);
      return cudaErrorMemoryAllocation;
    }
    o->fft = fft;
  }
  e = fs(cufftSetWorkArea(o->fft, o->fft_workspace));
  if (e) return e;
  e = fs(cufftSetStream(o->fft, o->stream));
  if (e) return e;

  // Re-upload persistent constant tables and zero output buffers asynchronously on o->stream;
  // caller fences o->stream with bounded wait before promoting LaunchGate to Resident.
  e = static_cast<int>(cudaMemcpyAsync(
      o->hann, o->host_hann.data(), o->host_hann.size() * sizeof(float),
      cudaMemcpyHostToDevice, o->stream));
  if (e) return e;
  e = static_cast<int>(cudaMemcpyAsync(
      o->mel_filter, o->host_mel_fb.data(), o->host_mel_fb.size() * sizeof(float),
      cudaMemcpyHostToDevice, o->stream));
  if (e) return e;
  e = static_cast<int>(cudaMemcpyAsync(
      o->sin_pos, o->host_sin_pos.data(), o->host_sin_pos.size() * sizeof(uint16_t),
      cudaMemcpyHostToDevice, o->stream));
  if (e) return e;
  e = static_cast<int>(cudaMemsetAsync(
      o->aut_hidden, 0, uint64_t(o->max_tokens) * kDModel * sizeof(uint16_t), o->stream));
  if (e) return e;
  e = static_cast<int>(cudaMemsetAsync(
      o->aut_out, 0, uint64_t(o->max_tokens) * kOutputDim * sizeof(uint16_t), o->stream));
  if (e) return e;
  o->uploaded = true;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_weight_arena(void* opaque, void** out_arena) {
  if (!opaque || !out_arena) return cudaErrorInvalidValue;
  auto* o = static_cast<AudioOwner*>(opaque);
  if (o->external_backing || !o->weights || o->uploaded) return cudaErrorInvalidValue;
  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) return cudaErrorInvalidDevice;
  e = drain(o, static_cast<int>(cudaMemsetAsync(o->weights, 0, o->spec.weight_bytes, o->stream)));
  if (!e) *out_arena = o->weights;
  return e;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_upload_weights(
    void* opaque, const void* host_weights, uint64_t bytes) {
  if (!opaque || !host_weights) return cudaErrorInvalidValue;
  auto* o = static_cast<AudioOwner*>(opaque);
  if (o->external_backing || !o->weights || o->uploaded || bytes != o->spec.weight_bytes) {
    return cudaErrorInvalidValue;
  }
  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) return cudaErrorInvalidDevice;
  e = static_cast<int>(cudaMemcpyAsync(o->weights, host_weights, bytes, cudaMemcpyHostToDevice, o->stream));
  if (e) return drain(o, e);
  return cuteafd_qwen3_asr_audio_commit_weights(opaque);
}

extern "C" int32_t cuteafd_qwen3_asr_audio_commit_weights(void* opaque) {
  if (!opaque) return cudaErrorInvalidValue;
  auto* o = static_cast<AudioOwner*>(opaque);
  if (o->external_backing || !o->weights || !o->workspace || o->uploaded) {
    return cudaErrorInvalidValue;
  }
  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) return cudaErrorInvalidDevice;

  std::vector<float> hann;
  std::vector<float> mel_fb;
  std::vector<uint16_t> sin_pos;
  build_periodic_hann_400(hann);
  build_slaney_mel_filterbank(mel_fb);
  build_sinusoids_pos_bf16(sin_pos);

  int rc = static_cast<int>(cudaMemcpyAsync(
      o->hann, hann.data(), hann.size() * sizeof(float), cudaMemcpyHostToDevice, o->stream));
  if (!rc) {
    rc = static_cast<int>(cudaMemcpyAsync(
        o->mel_filter, mel_fb.data(), mel_fb.size() * sizeof(float),
        cudaMemcpyHostToDevice, o->stream));
  }
  if (!rc) {
    rc = static_cast<int>(cudaMemcpyAsync(
        o->sin_pos, sin_pos.data(), sin_pos.size() * sizeof(uint16_t),
        cudaMemcpyHostToDevice, o->stream));
  }
  rc = drain(o, rc);
  o->uploaded = (rc == 0);
  return rc;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_encode(
    void* opaque,
    const float* host_pcm,
    uint32_t samples,
    uint16_t* host_out_bf16,
    uint64_t output_bytes,
    cuteafd_qwen3_asr_audio_observer observer,
    void* observer_ctx) {
  if (!opaque || !host_pcm) return cudaErrorInvalidValue;
  auto* o = static_cast<AudioOwner*>(opaque);
  if (!o->uploaded || samples < CUTEAFD_QWEN3_ASR_MIN_SAMPLES || samples > o->spec.max_samples) {
    return cudaErrorInvalidValue;
  }
  const int mel_frames = static_cast<int>(samples / kHop);
  const int t_out = qwen3_asr_output_tokens(mel_frames);
  const uint64_t expected_out_bytes = uint64_t(t_out) * kOutputDim * sizeof(uint16_t);
  if (host_out_bf16 != nullptr && output_bytes != expected_out_bytes) {
    return cudaErrorInvalidValue;
  }
  if (host_out_bf16 == nullptr && output_bytes != 0 && output_bytes != expected_out_bytes) {
    return cudaErrorInvalidValue;
  }
  for (uint32_t i = 0; i < samples; ++i) {
    if (!std::isfinite(host_pcm[i])) return cudaErrorInvalidValue;
  }
  int device = -1;
  int e = static_cast<int>(cudaGetDevice(&device));
  if (e) return e;
  if (device != o->device) return cudaErrorInvalidDevice;

  // --- Stage A: H2D PCM -> Tiled STFT -> Slaney Mel -> Global Max Clamp ------
  e = static_cast<int>(cudaMemcpyAsync(
      o->pcm_f32, host_pcm, size_t(samples) * sizeof(float), cudaMemcpyHostToDevice, o->stream));
  if (e) return drain(o, e);

  constexpr int kThreads = 256;
  const float one = 1.0f;
  const float zero = 0.0f;
  for (int frame_start = 0; frame_start < mel_frames; frame_start += o->stft_tile_frames) {
    const int tile_len = std::min(o->stft_tile_frames, mel_frames - frame_start);
    const int64_t total_frame_elems = static_cast<int64_t>(o->stft_tile_frames) * kNfft;
    const int frame_blocks = static_cast<int>((total_frame_elems + kThreads - 1) / kThreads);
    whisper_frame_tile_kernel<<<frame_blocks, kThreads, 0, o->stream>>>(
        o->pcm_f32, o->hann, o->frames_f32,
        static_cast<int>(samples), frame_start, tile_len, o->stft_tile_frames);
    e = static_cast<int>(cudaGetLastError());
    if (e) return drain(o, e);

    e = fs(cufftExecR2C(o->fft, o->frames_f32, o->complex_f32));
    if (e) return drain(o, e);

    const int64_t power_elems = static_cast<int64_t>(tile_len) * kHalfFft;
    const int power_blocks = static_cast<int>((power_elems + kThreads - 1) / kThreads);
    power_spectrum_kernel<<<power_blocks, kThreads, 0, o->stream>>>(
        o->complex_f32, o->power_f32, power_elems);
    e = static_cast<int>(cudaGetLastError());
    if (e) return drain(o, e);

    e = bind_blas(o);
    if (e) return drain(o, e);
    e = bs(cublasSgemm(
        o->blas, CUBLAS_OP_N, CUBLAS_OP_N, kMelBins, tile_len, kHalfFft,
        &one, o->mel_filter, kMelBins,
        o->power_f32, kHalfFft,
        &zero, o->mel_f32 + static_cast<int64_t>(frame_start) * kMelBins, kMelBins));
    if (e) return drain(o, e);
  }

  const int64_t total_mel = static_cast<int64_t>(mel_frames) * kMelBins;
  init_global_max_kernel<<<1, 1, 0, o->stream>>>(o->global_max_int);
  const int red_blocks = static_cast<int>(std::min<int64_t>((total_mel + kThreads - 1) / kThreads, 1024));
  log10_and_max_kernel<<<red_blocks, kThreads, 0, o->stream>>>(o->mel_f32, o->global_max_int, total_mel);
  const int fin_blocks = static_cast<int>((total_mel + kThreads - 1) / kThreads);
  finalize_whisper_mel_kernel<<<fin_blocks, kThreads, 0, o->stream>>>(o->mel_f32, o->global_max_int, total_mel);
  e = static_cast<int>(cudaGetLastError());
  if (e) return drain(o, e);
  e = observe_stage(o, observer, observer_ctx, 0, o->mel_f32, mel_frames, kMelBins, 0);
  if (e) return drain(o, e);

  // --- Stage B: B_conv=2 Independent 100-Frame Chunk Conv2D Stem -------------
  // pcm_f32 is dead; mel_f32 stays live at slab offset 0.
  const int num_chunks = (mel_frames + kChunkFrames - 1) / kChunkFrames;
  const int chunk_w = std::min(mel_frames, kChunkFrames);
  const int w1 = (chunk_w + 1) / 2;
  const int w2 = (w1 + 1) / 2;
  const int w3 = (w2 + 1) / 2;
  int dst_token_cursor = 0;

  for (int chunk_base = 0; chunk_base < num_chunks; chunk_base += kConvBatch) {
    const int b_cur = std::min(kConvBatch, num_chunks - chunk_base);

    // conv2d1: [b_cur, 1, 128, chunk_w] -> [b_cur, 64, w1, 480]
    {
      const int64_t im1_elems = static_cast<int64_t>(b_cur) * 64 * w1 * 9;
      im2col_conv1_kernel<<<static_cast<int>((im1_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
          o->mel_f32, o->im1_bf16, mel_frames, chunk_base, b_cur, w1);
      e = static_cast<int>(cudaGetLastError());
      if (e) return drain(o, e);

      const int m1 = b_cur * 64 * w1;
      e = gemm_bf16_to_f32(o, o->im1_bf16, o->spec.conv2d1_w, m1, kConvCh, 9, o->out1_f32);
      if (e) return drain(o, e);

      const int64_t out1_elems = static_cast<int64_t>(m1) * kConvCh;
      bias_gelu_f32_to_bf16_kernel<<<static_cast<int>((out1_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
          o->out1_f32, w_bf16(o, o->spec.conv2d1_b), o->out1_bf16, m1, kConvCh);
      e = static_cast<int>(cudaGetLastError());
      if (e) return drain(o, e);
    }

    // conv2d2: [b_cur, 64, w1, 480] -> [b_cur, 32, w2, 480]
    {
      const int64_t im2_elems = static_cast<int64_t>(b_cur) * 32 * w2 * (kConvCh * 9);
      const int blocks = static_cast<int>(std::min<int64_t>((im2_elems + kThreads - 1) / kThreads, 4096));
      im2col_nhwc_bf16_kernel<<<blocks, kThreads, 0, o->stream>>>(
          o->out1_bf16, o->im2_bf16, b_cur, 64, w1, 32, w2, kConvCh);
      e = static_cast<int>(cudaGetLastError());
      if (e) return drain(o, e);

      const int m2 = b_cur * 32 * w2;
      e = gemm_bf16_to_f32(o, o->im2_bf16, o->spec.conv2d2_w, m2, kConvCh, kConvCh * 9, o->out2_f32);
      if (e) return drain(o, e);

      const int64_t out2_elems = static_cast<int64_t>(m2) * kConvCh;
      bias_gelu_f32_to_bf16_kernel<<<static_cast<int>((out2_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
          o->out2_f32, w_bf16(o, o->spec.conv2d2_b), o->out2_bf16, m2, kConvCh);
      e = static_cast<int>(cudaGetLastError());
      if (e) return drain(o, e);
    }

    // conv2d3: [b_cur, 32, w2, 480] -> [b_cur, 16, w3, 480]
    {
      const int64_t im3_elems = static_cast<int64_t>(b_cur) * 16 * w3 * (kConvCh * 9);
      const int blocks = static_cast<int>(std::min<int64_t>((im3_elems + kThreads - 1) / kThreads, 4096));
      im2col_nhwc_bf16_kernel<<<blocks, kThreads, 0, o->stream>>>(
          o->out2_bf16, o->im3_bf16, b_cur, 32, w2, 16, w3, kConvCh);
      e = static_cast<int>(cudaGetLastError());
      if (e) return drain(o, e);

      const int m3 = b_cur * 16 * w3;
      e = gemm_bf16_to_f32(o, o->im3_bf16, o->spec.conv2d3_w, m3, kConvCh, kConvCh * 9, o->out3_f32);
      if (e) return drain(o, e);

      const int64_t out3_elems = static_cast<int64_t>(m3) * kConvCh;
      bias_gelu_f32_to_bf16_kernel<<<static_cast<int>((out3_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
          o->out3_f32, w_bf16(o, o->spec.conv2d3_b), o->out3_bf16, m3, kConvCh);
      e = static_cast<int>(cudaGetLastError());
      if (e) return drain(o, e);
    }

    // permute + conv_out (no bias) + per-chunk SinusoidsPositionEmbedding[:t_chunk] + unmask
    {
      const int64_t perm_elems = static_cast<int64_t>(b_cur) * w3 * (kConvCh * 16);
      permute_conv3_to_conv_out_kernel<<<static_cast<int>((perm_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
          o->out3_bf16, o->conv_out_in_bf16, b_cur, w3);
      e = static_cast<int>(cudaGetLastError());
      if (e) return drain(o, e);

      e = gemm_bf16_to_f32(
          o, o->conv_out_in_bf16, o->spec.conv_out_w, b_cur * w3, kDModel, kConvCh * 16, o->conv_out_f32);
      if (e) return drain(o, e);

      const int len0 = std::min(kChunkFrames, mel_frames - chunk_base * kChunkFrames);
      const int vt0 = qwen3_asr_cnn_tail_out(len0);
      const int dst0 = dst_token_cursor;
      dst_token_cursor += vt0;
      int vt1 = 0;
      int dst1 = dst_token_cursor;
      if (b_cur > 1) {
        const int len1 = std::min(kChunkFrames, mel_frames - (chunk_base + 1) * kChunkFrames);
        vt1 = qwen3_asr_cnn_tail_out(len1);
        dst_token_cursor += vt1;
      }

      const int64_t pos_elems = static_cast<int64_t>(b_cur) * w3 * kDModel;
      add_sin_pos_and_unmask_kernel<<<static_cast<int>((pos_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
          o->conv_out_f32, o->sin_pos, o->aut_hidden, b_cur, w3, vt0, vt1, dst0, dst1);
      e = static_cast<int>(cudaGetLastError());
      if (e) return drain(o, e);
    }
  }
  e = observe_stage(o, observer, observer_ctx, 1, o->aut_hidden, t_out, kDModel, 1);
  if (e) return drain(o, e);

  // --- Stage C: 18-Layer Window-104 Bidirectional AuT Transformer ------------
  // mel_f32 & pcm_f32 are dead; slab offset 0 is now Stage C.
  const int full_windows = t_out / kAttnWindow;
  const int tail_window = t_out % kAttnWindow;
  const int64_t hidden_elems = static_cast<int64_t>(t_out) * kDModel;

  for (int layer = 0; layer < CUTEAFD_QWEN3_ASR_AUT_LAYERS; ++layer) {
    const auto& l = o->spec.layers[layer];

    // 1. Pre-attention LayerNorm(1e-5)
    layernorm_bf16_kernel<<<t_out, kThreads, 0, o->stream>>>(
        o->aut_hidden, w_bf16(o, l.self_attn_ln_w), w_bf16(o, l.self_attn_ln_b),
        o->norm_bf16, t_out, kDModel, kLayerNormEps);
    e = static_cast<int>(cudaGetLastError());
    if (e) return drain(o, e);

    // 2. Window-104 non-overlapping bidirectional MHA (uniform tiles of <=4 full windows + tail)
    auto run_attn_tile = [&](int tok_start, int n_win, int win_len) -> int {
      const int m = n_win * win_len;
      const int64_t m_d = static_cast<int64_t>(m) * kDModel;
      const int m_d_blocks = static_cast<int>((m_d + kThreads - 1) / kThreads);
      const uint16_t* norm_tile = o->norm_bf16 + static_cast<int64_t>(tok_start) * kDModel;

      // Q, K, V projections (FP32 accum + bias -> BF16)
      int rc = gemm_bf16_to_f32(o, norm_tile, l.q_w, m, kDModel, kDModel, o->proj_f32);
      if (rc) return rc;
      bias_f32_to_bf16_kernel<<<m_d_blocks, kThreads, 0, o->stream>>>(
          o->proj_f32, w_bf16(o, l.q_b), o->q_bf16, m, kDModel);
      rc = gemm_bf16_to_f32(o, norm_tile, l.k_w, m, kDModel, kDModel, o->proj_f32);
      if (rc) return rc;
      bias_f32_to_bf16_kernel<<<m_d_blocks, kThreads, 0, o->stream>>>(
          o->proj_f32, w_bf16(o, l.k_b), o->k_bf16, m, kDModel);
      rc = gemm_bf16_to_f32(o, norm_tile, l.v_w, m, kDModel, kDModel, o->proj_f32);
      if (rc) return rc;
      bias_f32_to_bf16_kernel<<<m_d_blocks, kThreads, 0, o->stream>>>(
          o->proj_f32, w_bf16(o, l.v_b), o->v_bf16, m, kDModel);

      // Pack [n_win, W, 14, 64] -> [n_win * 14, W, 64]
      pack_heads_bf16_kernel<<<m_d_blocks, kThreads, 0, o->stream>>>(o->q_bf16, o->q_packed_bf16, n_win, win_len);
      pack_heads_bf16_kernel<<<m_d_blocks, kThreads, 0, o->stream>>>(o->k_bf16, o->k_packed_bf16, n_win, win_len);
      pack_heads_bf16_kernel<<<m_d_blocks, kThreads, 0, o->stream>>>(o->v_bf16, o->v_packed_bf16, n_win, win_len);
      rc = static_cast<int>(cudaGetLastError());
      if (rc) return rc;

      const int batches = n_win * kAutHeads;
      rc = bind_blas(o);
      if (rc) return rc;
      const float scale = kAttnScale;
      const float beta0 = 0.0f;
      // S[b, q, k] = scale * Q[b, q, :] @ K[b, k, :]^T
      rc = bs(cublasGemmStridedBatchedEx(
          o->blas, CUBLAS_OP_T, CUBLAS_OP_N, win_len, win_len, kAutHeadDim,
          &scale, o->k_packed_bf16, CUDA_R_16BF, kAutHeadDim, int64_t(win_len) * kAutHeadDim,
          o->q_packed_bf16, CUDA_R_16BF, kAutHeadDim, int64_t(win_len) * kAutHeadDim,
          &beta0, o->scores_f32, CUDA_R_32F, win_len, int64_t(win_len) * win_len,
          batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      if (rc) return rc;

      softmax_window_f32_to_bf16_kernel<<<batches * win_len, 128, 0, o->stream>>>(
          o->scores_f32, o->probs_bf16, batches * win_len, win_len);
      rc = static_cast<int>(cudaGetLastError());
      if (rc) return rc;

      // Ctx[b, q, d] = P[b, q, :] @ V[b, :, d]
      rc = bind_blas(o);
      if (rc) return rc;
      const float alpha1 = 1.0f;
      rc = bs(cublasGemmStridedBatchedEx(
          o->blas, CUBLAS_OP_N, CUBLAS_OP_N, kAutHeadDim, win_len, win_len,
          &alpha1, o->v_packed_bf16, CUDA_R_16BF, kAutHeadDim, int64_t(win_len) * kAutHeadDim,
          o->probs_bf16, CUDA_R_16BF, win_len, int64_t(win_len) * win_len,
          &beta0, o->ctx_packed_bf16, CUDA_R_16BF, kAutHeadDim, int64_t(win_len) * kAutHeadDim,
          batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      if (rc) return rc;

      unpack_heads_bf16_kernel<<<m_d_blocks, kThreads, 0, o->stream>>>(
          o->ctx_packed_bf16, o->q_bf16, n_win, win_len);
      rc = static_cast<int>(cudaGetLastError());
      if (rc) return rc;

      // out_proj + bias -> attn_out_bf16[tok_start..]
      rc = gemm_bf16_to_f32(o, o->q_bf16, l.o_w, m, kDModel, kDModel, o->proj_f32);
      if (rc) return rc;
      bias_f32_to_bf16_kernel<<<m_d_blocks, kThreads, 0, o->stream>>>(
          o->proj_f32, w_bf16(o, l.o_b),
          o->attn_out_bf16 + static_cast<int64_t>(tok_start) * kDModel, m, kDModel);
      return static_cast<int>(cudaGetLastError());
    };

    for (int w = 0; w < full_windows; w += kAttnTileWindows) {
      const int n_win = std::min(kAttnTileWindows, full_windows - w);
      e = run_attn_tile(w * kAttnWindow, n_win, kAttnWindow);
      if (e) return drain(o, e);
    }
    if (tail_window > 0) {
      e = run_attn_tile(full_windows * kAttnWindow, 1, tail_window);
      if (e) return drain(o, e);
    }

    // Residual add after attention
    residual_add_inplace_bf16_kernel<<<static_cast<int>((hidden_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
        o->aut_hidden, o->attn_out_bf16, hidden_elems);
    e = static_cast<int>(cudaGetLastError());
    if (e) return drain(o, e);

    // 3. Pre-FFN LayerNorm(1e-5) + Tiled FFN (fc1 -> exact GELU -> fc2 + residual)
    layernorm_bf16_kernel<<<t_out, kThreads, 0, o->stream>>>(
        o->aut_hidden, w_bf16(o, l.final_ln_w), w_bf16(o, l.final_ln_b),
        o->norm_bf16, t_out, kDModel, kLayerNormEps);
    e = static_cast<int>(cudaGetLastError());
    if (e) return drain(o, e);

    for (int tok = 0; tok < t_out; tok += kFfnTileTokens) {
      const int m = std::min(kFfnTileTokens, t_out - tok);
      const uint16_t* norm_tile = o->norm_bf16 + static_cast<int64_t>(tok) * kDModel;
      e = gemm_bf16_to_f32(o, norm_tile, l.fc1_w, m, kAutFfn, kDModel, o->fc1_f32);
      if (e) return drain(o, e);

      const int64_t fc1_elems = static_cast<int64_t>(m) * kAutFfn;
      bias_gelu_f32_to_bf16_kernel<<<static_cast<int>((fc1_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
          o->fc1_f32, w_bf16(o, l.fc1_b), o->fc1_bf16, m, kAutFfn);
      e = static_cast<int>(cudaGetLastError());
      if (e) return drain(o, e);

      e = gemm_bf16_to_f32(o, o->fc1_bf16, l.fc2_w, m, kDModel, kAutFfn, o->proj_f32);
      if (e) return drain(o, e);

      const int64_t fc2_elems = static_cast<int64_t>(m) * kDModel;
      bias_residual_add_f32_to_bf16_kernel<<<static_cast<int>((fc2_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
          o->proj_f32, w_bf16(o, l.fc2_b),
          o->aut_hidden + static_cast<int64_t>(tok) * kDModel, m, kDModel);
      e = static_cast<int>(cudaGetLastError());
      if (e) return drain(o, e);
    }

    e = observe_stage(o, observer, observer_ctx, 2 + layer, o->aut_hidden, t_out, kDModel, 1);
    if (e) return drain(o, e);
  }

  // 4. Post head: ln_post -> proj1(896->896) -> exact GELU -> proj2(896->1024) -> aut_out
  layernorm_bf16_kernel<<<t_out, kThreads, 0, o->stream>>>(
      o->aut_hidden, w_bf16(o, o->spec.ln_post_w), w_bf16(o, o->spec.ln_post_b),
      o->norm_bf16, t_out, kDModel, kLayerNormEps);
  e = static_cast<int>(cudaGetLastError());
  if (e) return drain(o, e);

  for (int tok = 0; tok < t_out; tok += kFfnTileTokens) {
    const int m = std::min(kFfnTileTokens, t_out - tok);
    const uint16_t* norm_tile = o->norm_bf16 + static_cast<int64_t>(tok) * kDModel;
    e = gemm_bf16_to_f32(o, norm_tile, o->spec.proj1_w, m, kDModel, kDModel, o->proj_f32);
    if (e) return drain(o, e);

    const int64_t p1_elems = static_cast<int64_t>(m) * kDModel;
    bias_gelu_f32_to_bf16_kernel<<<static_cast<int>((p1_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
        o->proj_f32, w_bf16(o, o->spec.proj1_b), o->attn_out_bf16, m, kDModel);
    e = static_cast<int>(cudaGetLastError());
    if (e) return drain(o, e);

    e = gemm_bf16_to_f32(o, o->attn_out_bf16, o->spec.proj2_w, m, kOutputDim, kDModel, o->proj_f32);
    if (e) return drain(o, e);

    const int64_t p2_elems = static_cast<int64_t>(m) * kOutputDim;
    bias_f32_to_bf16_kernel<<<static_cast<int>((p2_elems + kThreads - 1) / kThreads), kThreads, 0, o->stream>>>(
        o->proj_f32, w_bf16(o, o->spec.proj2_b),
        o->aut_out + static_cast<int64_t>(tok) * kOutputDim, m, kOutputDim);
    e = static_cast<int>(cudaGetLastError());
    if (e) return drain(o, e);
  }

  e = observe_stage(o, observer, observer_ctx, 20, o->aut_out, t_out, kOutputDim, 1);
  if (e) return drain(o, e);

  if (host_out_bf16 != nullptr) {
    e = static_cast<int>(cudaMemcpyAsync(
        host_out_bf16, o->aut_out, expected_out_bytes, cudaMemcpyDeviceToHost, o->stream));
    e = drain(o, e);
    if (e) return e;
  } else if (!o->external_backing) {
    // Keep zero-copy path stream-ordered (caller waits on o->stream or drains).
    // Elastic external-backing callers drop LaunchGuard immediately after async
    // enqueue and perform a bounded stream event wait outside LaunchGate so long
    // 300 s clips never block LaunchGate::close_and_drain(15 ms).
    e = drain(o, 0);
    if (e) return e;
  }
  ++o->ledger.encodes;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_output_ptr(
    void* opaque, const uint16_t** out_ptr, void** out_stream) {
  if (!opaque || !out_ptr) return cudaErrorInvalidValue;
  auto* o = static_cast<AudioOwner*>(opaque);
  if (!o->aut_out) return cudaErrorInvalidValue;
  *out_ptr = o->aut_out;
  if (out_stream) *out_stream = static_cast<void*>(o->stream);
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_get_ledger(
    void* opaque, cuteafd_qwen3_asr_audio_ledger* out) {
  if (!opaque || !out) return cudaErrorInvalidValue;
  *out = static_cast<AudioOwner*>(opaque)->ledger;
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_get_backings(
    void* opaque, cuteafd_media_backings* out) {
  if (!opaque || !out) return cudaErrorInvalidValue;
  auto* o = static_cast<AudioOwner*>(opaque);
  if (o->external_backing) {
    *out = {nullptr, 0, nullptr, 0};
    return 0;
  }
  *out = {
      o->weights, o->weights ? o->ledger.weights : 0,
      o->workspace, o->workspace ? o->ledger.workspace_total : 0,
  };
  return 0;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_destroy_backings(
    void* opaque, uint32_t* released) {
  if (released) *released = 0;
  if (!opaque) return 0;
  if (!released) return cudaErrorInvalidValue;
  auto* o = static_cast<AudioOwner*>(opaque);
  int first = release_owner(o, released);
  if (!o->weights && !o->workspace) delete o;
  return first;
}

extern "C" int32_t cuteafd_qwen3_asr_audio_destroy(void* opaque) {
  uint32_t released = 0;
  return cuteafd_qwen3_asr_audio_destroy_backings(opaque, &released);
}
