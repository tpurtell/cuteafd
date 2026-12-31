#include "memory_failure.h"
#include "blas_owner.h"
// Resident owner and preallocated MiMo driver. Pointwise/attention arithmetic
// is donated from Hugh Madden's mimo26f-afd v1.3.0 (see vision.cu).
#include "vision.cu"
#include "media_feature_norm.cuh"
#include "vision_tower_storage.cuh"
#include <cstddef>
#include <cstring>
#include <type_traits>
#include <vector>
#include <new>
#include <initializer_list>
#include <algorithm>
#include <string>
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
#include "cuteafd_vision_attention_internal.h"
#endif

static_assert(sizeof(cuteafd_vision_block) == 96, "vision block ABI");
static_assert(offsetof(cuteafd_vision_spec, blocks) == 72, "vision blocks ABI");
static_assert(offsetof(cuteafd_vision_spec, hidden) == 80, "vision geometry ABI");
static_assert(offsetof(cuteafd_vision_spec, patch_bias) == 120, "vision bias ABI");
static_assert(offsetof(cuteafd_vision_spec, norm1_bias) == 224, "vision norm ABI");
static_assert(offsetof(cuteafd_vision_spec, perception) == 256, "vision extension ABI");
static_assert(sizeof(cuteafd_vision_perception) == 96, "PE extension ABI");
static_assert(offsetof(cuteafd_vision_spec, tower) == 264, "generic tower pointer ABI");
static_assert(sizeof(cuteafd_vision_tower_norm) == 24, "generic tower norm ABI");
static_assert(sizeof(cuteafd_vision_tower_projector) == 56, "generic tower projector ABI");
static_assert(sizeof(cuteafd_vision_tower) == 304, "generic tower extension ABI");
static_assert(sizeof(cuteafd_vision_spec) == 272, "vision pointer/count ABI");

// Private teacher callback returns host BF16 input, never a mutable device view.
using TowerTeacherInput = const uint16_t* (*)(void*, int32_t, int32_t, int32_t);
namespace {
constexpr size_t BLAS_BYTES = 4 * 1024 * 1024;
constexpr int HIDDEN = 1280, INTER = 4608, MERGED = 5120, PATCH = 1536, CHUNK = 4096;
size_t aligned(size_t n) { return (n + 255) & ~size_t(255); }
struct Owner {
  cuteafd_vision_spec spec{};
  std::vector<cuteafd_vision_block> blocks;
  std::vector<uint64_t> norm1_bias, norm2_bias, q_norm, k_norm;
  cuteafd_vision_perception perception{};
  cuteafd_vision_tower generic_tower{};
  GenericTowerStorage generic_storage{};
  TowerTeacherInput teacher_input = nullptr;
  void* teacher_context = nullptr;
  std::vector<uint64_t> scale1, scale2;
  cuteafd_vision_ledger ledger{};
  int device = 0;
  cudaStream_t stream = nullptr;
  std::shared_ptr<cuteafd::BlasOwner> blas_owner;
  cublasHandle_t blas = nullptr;
  unsigned char *weights = nullptr, *arena = nullptr;
  size_t xt_bytes = 0;  // Qwen scratch region reused for Ling frame pairs.
  float *x = nullptr, *xt = nullptr, *qkv = nullptr, *proj = nullptr, *gu = nullptr, *fc1 = nullptr, *fc2 = nullptr;
  uint16_t *patches = nullptr, *norm = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *attn = nullptr;
  uint16_t *mlp = nullptr, *gelu = nullptr, *output = nullptr;
  uint8_t* rgb = nullptr;
  float* lut = nullptr;
  int32_t *hw_row = nullptr, *hw_col = nullptr, *col = nullptr, *inverse = nullptr;
  int32_t *pos_indices = nullptr, *cu_seqlens = nullptr;
  float *pos_weights = nullptr, *lse = nullptr;
  void *attention = nullptr, *workspace = nullptr, *window_attention = nullptr, *fitq2_attention = nullptr, *fitq2_scratch = nullptr;
  uint16_t *muse_x = nullptr, *muse_xt = nullptr, *muse_qkv = nullptr;
  uint16_t *muse_proj = nullptr, *muse_cos = nullptr, *muse_sin = nullptr;
  uint16_t *muse_adapter = nullptr;
  uint16_t *pe_merged=nullptr,*pe_conv_lower=nullptr,*pe_conv1=nullptr,*pe_conv2=nullptr;
  float *pe_pixels=nullptr,*pe_horizontal=nullptr,*pe_resized=nullptr,*pe_wx=nullptr,*pe_wy=nullptr;
  int32_t *pe_ix=nullptr,*pe_iy=nullptr,*pe_nx=nullptr,*pe_ny=nullptr;
  std::vector<int32_t> muse_permutation, muse_inverse, muse_windows;
  bool uploaded = false;
};
bool copy_spec(Owner& o, const cuteafd_vision_spec& s) {
  try {
    o.blocks.assign(s.blocks,s.blocks+s.depth);
    o.norm1_bias.assign(s.norm1_bias,s.norm1_bias+s.depth);
    o.norm2_bias.assign(s.norm2_bias,s.norm2_bias+s.depth);
    o.q_norm.assign(s.q_norm,s.q_norm+s.depth);
    o.k_norm.assign(s.k_norm,s.k_norm+s.depth);
    if(s.perception) {
      o.perception=*s.perception;
      o.scale1.assign(s.perception->scale1,s.perception->scale1+s.depth);
      o.scale2.assign(s.perception->scale2,s.perception->scale2+s.depth);
      o.perception.scale1=o.scale1.data();o.perception.scale2=o.scale2.data();
    }
  } catch (const std::bad_alloc&) { return false; }
  if(s.tower)o.generic_tower=*s.tower;
  o.spec=s;
  o.spec.blocks=o.blocks.data(); o.spec.norm1_bias=o.norm1_bias.data();
  o.spec.norm2_bias=o.norm2_bias.data(); o.spec.q_norm=o.q_norm.data();
  o.spec.k_norm=o.k_norm.data();
  o.spec.perception=s.perception ? &o.perception : nullptr;
  o.spec.tower=s.tower ? &o.generic_tower : nullptr;
  return true;
}
int device_ok(Owner* o) {
  int d; auto e = cudaGetDevice(&d); return e ? int(e) : d == o->device ? 0 : int(cudaErrorInvalidDevice);
}
int drain(Owner* o, int first) {
  auto e = cudaStreamSynchronize(o->stream); return first ? first : int(e);
}
int blas_status(cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS ? 0 : -int(s); }
size_t scratch(Owner* o, size_t max_tokens, int output_width) {
  size_t cursor = 0, n = max_tokens * 4;
  auto take = [&](auto& ptr, size_t bytes) {
    using P = typename std::remove_reference<decltype(ptr)>::type;
    ptr = o->arena ? reinterpret_cast<P>(o->arena + cursor) : nullptr;
    cursor += aligned(bytes);
  };
  take(o->x,n*HIDDEN*4); take(o->xt,n*HIDDEN*4); take(o->norm,n*HIDDEN*2);
  take(o->patches,n*PATCH*2); take(o->q,n*VQD*2); take(o->k,n*VKV*VD*2);
  take(o->v,n*VKV*VD*2); take(o->attn,n*VQD*2); take(o->output,max_tokens*output_width*2);
  take(o->qkv,CHUNK*VQKV*4); take(o->proj,CHUNK*HIDDEN*4); take(o->gu,CHUNK*2*INTER*4);
  take(o->mlp,CHUNK*INTER*2); take(o->fc1,CHUNK*MERGED*4); take(o->gelu,CHUNK*MERGED*2);
  take(o->fc2,CHUNK*output_width*4);
  take(o->rgb,n*16*16*3); take(o->lut,3*256*4);
  take(o->hw_row,n*2*4); take(o->hw_col,n*2*4); take(o->col,max_tokens*4); take(o->inverse,max_tokens*4);
  take(o->workspace,BLAS_BYTES);
  return cursor;
}
bool extent(const cuteafd_vision_spec& s, uint64_t offset, size_t bytes) {
  return offset % 256 == 0 && offset <= s.weight_bytes && bytes <= s.weight_bytes - offset;
}
bool valid_spec(const cuteafd_vision_spec& s) {
  if (s.abi_version != 1 || s.depth != 28 || s.reserved || s.max_tokens == 0 || s.max_tokens > 4096 ||
      (s.output_width != 4096 && s.output_width != 6144) || !s.weight_bytes || s.weight_bytes > (2ULL << 30)) return false;
  if (!extent(s,s.patch,HIDDEN*PATCH*2) || !extent(s,s.merger_norm,HIDDEN*4) ||
      !extent(s,s.merger_fc1,MERGED*MERGED*2) || !extent(s,s.merger_fc2,s.output_width*MERGED*2) ||
      !extent(s,s.inv_freq,16*4)) return false;
  for (uint32_t layer=0;layer<s.depth;++layer) {
    const auto& b=s.blocks[layer];
    const uint64_t offsets[] = {b.qkv,b.qkv_bias,b.proj,b.proj_bias,b.gate_up,b.gate_up_bias,b.down,b.down_bias,b.norm1,b.norm2};
    const size_t bytes[] = {VQKV*HIDDEN*2,VQKV*4,HIDDEN*VQD*2,HIDDEN*4,2*INTER*HIDDEN*2,2*INTER*4,HIDDEN*INTER*2,HIDDEN*4,HIDDEN*4,HIDDEN*4};
    for(int i=0;i<10;++i) if(!extent(s,offsets[i],bytes[i])) return false;
    if (b.window < 0 || b.window > 64 || (b.column_order != 0 && b.column_order != 1) ||
        (b.key0_bias != UINT64_MAX && !extent(s,b.key0_bias,VH*4))) return false;
  }
  return s.blocks[27].column_order == 0;
}
__global__ void prepare_grid(int32_t* row, int32_t* column, int32_t* col, int32_t* inverse, int gh, int gw) {
  int u = blockIdx.x * blockDim.x + threadIdx.x, uh = gh / 2, uw = gw / 2;
  if(u >= uh*uw) return;
  int src = (u % uh)*uw + u/uh;
  col[u] = src; inverse[src] = u;
  for(int r=0;r<4;++r) {
    row[2*(u*4+r)] = (u/uw)*2 + r/2;
    row[2*(u*4+r)+1] = (u%uw)*2 + r%2;
    column[2*(u*4+r)] = (src/uw)*2 + r/2;
    column[2*(u*4+r)+1] = (src%uw)*2 + r%2;
  }
}
// BailingMM2 flattens merge blocks as (patch_y,patch_x,C,T,Y,X).
// Stills repeat the same HWC canvas for both temporal slots.
template<bool paired>
__host__ __device__ inline size_t rgb_patch_offset(size_t i,int gh,int gw) {
  int patch=i/PATCH,d=i%PATCH,pixel=d%256;
  int unit=patch/4,r=patch%4;
  int y=(unit/(gw/2))*32+(r/2)*16+pixel/16;
  int x=(unit%(gw/2))*32+(r%2)*16+pixel%16;
  if constexpr(paired)y+=((d/256)%2)*gh*16;
  return (size_t(y)*gw*16+x)*3+d/(2*256);
}
template<bool paired=false>
__global__ void rgb_patches(const uint8_t* rgb, const float* lut, uint16_t* patches, int gh, int gw) {
  size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x, total = size_t(gh)*gw*PATCH;
  if(i >= total) return;
  int c=(i%PATCH)/(2*256);
  patches[i]=bf16_bits(lut[c*256+rgb[rgb_patch_offset<paired>(i,gh,gw)]]);
}
__global__ void cast_bf16(const float* x, uint16_t* y, size_t n) {
  size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n)y[i]=bf16_bits(x[i]);
}
__global__ void cast_float(const uint16_t* x, float* y, size_t n) {
  size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n)y[i]=__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x+i));
}
int gemm(Owner* o, const uint16_t* x, uint64_t offset, int m, int n, int k, float* y) {
  int bound=blas_status(cuteafd::bind_blas(o->blas_owner,o->stream,o->workspace,BLAS_BYTES,
      CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,CUBLAS_ATOMICS_NOT_ALLOWED));
  if(bound)return bound;
  const float one=1,zero=0;
  // Exclusive handle/workspace and stream, atomics/reduced reduction disabled. The
  // cuBLAS version participates in the encoder identity at integration time.
  return blas_status(cublasGemmEx(o->blas,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&one,
    o->weights+offset,CUDA_R_16BF,k,x,CUDA_R_16BF,k,&zero,y,CUDA_R_32F,n,
    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
int observe(Owner* o, cuteafd_vision_observer cb, void* ctx, int stage, const void* data, int rows, int width, bool col) {
  if(!cb)return 0;
  int e=drain(o,0); return e ? e : cb(ctx,stage,data,rows,width,int(col));
}
__global__ void vision_lengths(int32_t* lengths,int n) { lengths[0]=0;lengths[1]=n; }
int mha_attention(Owner* o,int n) {
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  vision_lengths<<<1,1,0,o->stream>>>(o->cu_seqlens,n);
  int e=cudaGetLastError();if(e)return e;
  return cuteafd_vision_attention_launch(o->attention,o->q,o->k,o->v,o->attn,
    o->lse,o->cu_seqlens,1.f/sqrtf(float(o->spec.head_dim)),o->stream);
#else
  return cudaErrorNotSupported;
#endif
}
// The same attention with the row count as launch data; no 16K patch limit.
int mha_dynamic_attention(Owner* o,int n) {
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  vision_lengths<<<1,1,0,o->stream>>>(o->cu_seqlens,n);
  int e=cudaGetLastError();if(e)return e;
  return cuteafd_vision_dynamic_attention_launch(o->attention,o->q,o->k,o->v,o->attn,
    o->lse,o->cu_seqlens,n,1.f/sqrtf(float(o->spec.head_dim)),o->stream);
#else
  return cudaErrorNotSupported;
#endif
}
// Native #1405 packed fq6 vision helpers matching cuteafd-loader-io::formats::fitq2::vision_fq6.
size_t fq6_vision_payload_bytes(size_t k, size_t n) {
  return (k / 16) * (n / 16) * 192 + n * 4;
}
size_t fq6_vision_suh_offset(size_t k, size_t n) {
  return aligned(fq6_vision_payload_bytes(k, n));
}
size_t fq6_vision_region_bytes(size_t k, size_t n) {
  return fq6_vision_suh_offset(k, n) + aligned(k * 2);
}
size_t fq6_vision_scratch_bytes_a8(size_t rows, size_t k, size_t n) {
  const size_t k_pad128 = ((k + 127) / 128) * 128;
  const size_t num_kb128 = k_pad128 / 128;
  const size_t sk_rows = rows < 256 ? rows : 256;
  const size_t max_sk = num_kb128 >= 4 ? 4 : (num_kb128 >= 2 ? 2 : 1);
  const size_t part_bytes = max_sk > 1 ? aligned(sk_rows * max_sk * n * 4) : 0;
  const size_t xq_bytes = aligned(rows * k_pad128);
  const size_t xs_bytes = aligned(num_kb128 * rows * 4);
  return part_bytes + xq_bytes + xs_bytes;
}
#include "vision_qwen.cuh"
#if __has_include("vision_glm.cuh")
#include "vision_glm.cuh"
#define CUTEAFD_HAVE_GLM_VISION 1
#endif
#include "vision_muse.cuh"
#include "vision_perception.cuh"
#include "vision_tower.cuh"
#include "vision_tower_encode.cuh"
#include "vision_hy4.cuh"
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
#include "vision_mistral.cuh"
#endif
bool valid_tower(const cuteafd_vision_spec& s) {
  if(s.storage_abi!=5 || !s.depth || !s.blocks || !s.norm1_bias ||
     !s.norm2_bias || !s.q_norm || !s.k_norm)return false;
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  if(s.perception)return valid_perception(s);
#else
  if(s.perception)return false;
#endif
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  if(s.tower)return valid_generic_tower(s);
#else
  if(s.tower)return false;
#endif
  if(s.abi_version==1)return valid_spec(s);
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  if(qwen_style(s))return valid_qwen(s);
  if(s.reserved==5)return valid_muse(s);
#ifdef CUTEAFD_HAVE_GLM_VISION
  if(s.reserved==3)return valid_glm(s);
#endif
  if(s.reserved==4)return valid_mistral(s);
#endif
  return false;
}
size_t scratch_tower(Owner* o) {
  const auto& s=o->spec;
  if(s.perception)return scratch_perception(o);
  if(s.tower && s.tower->absolute_kind==2)return scratch_hy4_tower(s,o->arena,o->generic_storage);
  if(s.tower)return scratch_generic_tower(s,o->arena,o->generic_storage);
  if(qwen_style(s))return scratch_qwen(o);
  if(s.abi_version==2 && s.reserved==5)return scratch_muse(o,s.max_tokens,s.output_width);
#ifdef CUTEAFD_HAVE_GLM_VISION
  if(s.abi_version==2 && s.reserved==3)return scratch_glm(o,s.max_tokens,s.output_width);
#endif
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  if(s.abi_version==2 && s.reserved==4)return scratch_mistral(o,s.max_tokens,s.output_width);
#endif
  return scratch(o,s.max_tokens,s.output_width);
}
}

static int32_t vision_required_impl(const cuteafd_vision_spec* s, cuteafd_vision_ledger* out,
    bool (*validate)(const cuteafd_vision_spec&)) {
  if(!s || !out || !validate(*s))return cudaErrorInvalidValue;
  Owner o;
  if(!copy_spec(o,*s))return cudaErrorMemoryAllocation;
  size_t bytes=scratch_tower(&o);
  size_t blas_bytes=(s->perception || s->tower || (s->abi_version==2 && s->reserved==5)) ? 0 : BLAS_BYTES;
  *out={s->weight_bytes,bytes-blas_bytes,blas_bytes,0,0}; return 0;
}
extern "C" int32_t cuteafd_vision_required(const cuteafd_vision_spec* s, cuteafd_vision_ledger* out) {
  return vision_required_impl(s,out,valid_tower);
}
extern "C" int32_t cuteafd_vision_get_backings(void* owner, cuteafd_media_backings* out) {
  if(!owner || !out)return cudaErrorInvalidValue;
  auto* o=static_cast<Owner*>(owner);
  *out={o->weights, o->weights ? o->ledger.weights : 0, o->arena,
    o->arena ? o->ledger.scratch+o->ledger.blas_workspace : 0};
  return 0;
}
extern "C" int32_t cuteafd_vision_destroy(void* owner) {
  uint32_t released=0; return cuteafd_vision_destroy_backings(owner, &released);
}
// Release everything releasable, nulling exactly what was freed; the owner and
// any backing whose free failed are kept for a later attempt.
static int32_t release_owner(Owner* o, uint32_t* released) {
  *released=0;
  // Restore the owning device before draining/releasing all storage.
  int previous=-1; cudaGetDevice(&previous); cudaSetDevice(o->device);
  int first=o->stream ? drain(o,0) : 0;
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  if(o->fitq2_attention) { int rc=cuteafd_vision_attention_destroy(o->fitq2_attention);if(!first)first=rc; }
  if(o->window_attention) { int rc=cuteafd_vision_attention_destroy(o->window_attention);if(!first)first=rc; }
  if(o->attention) { int rc=cuteafd_vision_attention_destroy(o->attention);if(!first)first=rc; }
#endif
  o->fitq2_attention=nullptr; o->window_attention=nullptr; o->attention=nullptr;
  o->blas_owner.reset(); o->blas=nullptr;
  if(o->weights) { int rc=cudaFree(o->weights); if(rc==0){*released|=CUTEAFD_MEDIA_RELEASED_WEIGHTS;o->weights=nullptr;} else if(!first)first=rc; }
  if(o->arena) { int rc=cudaFree(o->arena); if(rc==0){*released|=CUTEAFD_MEDIA_RELEASED_WORKSPACE;o->arena=nullptr;} else if(!first)first=rc; }
  if(o->stream) { int rc=cudaStreamDestroy(o->stream); if(!first)first=rc; o->stream=nullptr; }
  if(previous>=0 && previous!=o->device)cudaSetDevice(previous);
  return first;
}
extern "C" int32_t cuteafd_vision_destroy_backings(void* owner, uint32_t* released) {
  if(!owner || !released)return cudaErrorInvalidValue;
  auto* o=static_cast<Owner*>(owner);
  int first=release_owner(o,released);
  // A backing still held after a failed free keeps its owner alive so the
  // caller's ledger entry stays true; retrying destroy frees it later.
  if(!o->weights && !o->arena) delete o;
  return first;
}
static int32_t vision_create_impl(const cuteafd_vision_spec* s, int32_t device, uint64_t admitted,
    const cuteafd_media_tags* tags, void** out, bool (*validate)(const cuteafd_vision_spec&)) {
  if(!out || !tags)return cudaErrorInvalidValue; *out=nullptr;
  cuteafd_vision_ledger ledger{}; int e=vision_required_impl(s,&ledger,validate);
  if(e)return e;
  if(admitted < ledger.weights+ledger.scratch+ledger.blas_workspace)return cudaErrorMemoryAllocation;
  e=cudaSetDevice(device);if(e)return e;
  auto* o=new(std::nothrow)Owner; if(!o)return cudaErrorMemoryAllocation;
  // Registration owns all per-layer metadata before the Rust borrow ends.
  if(!copy_spec(*o,*s)){delete o;return cudaErrorMemoryAllocation;}
  o->ledger=ledger; o->device=device;
  // Failure returns the owner only when a backing could not be freed, holding
  // exactly the still-live backings the caller must record and destroy later.
  auto fail=[&](int rc){uint32_t released=0; release_owner(o,&released);
    if(o->weights || o->arena) *out=o; else delete o; return rc;};
  int low,high; e=cudaDeviceGetStreamPriorityRange(&low,&high);if(e)return fail(e);
  e=cudaStreamCreateWithPriority(&o->stream,cudaStreamNonBlocking,low);if(e)return fail(e);
  e=cuteafd_media_allocate(reinterpret_cast<void**>(&o->weights),s->weight_bytes,tags->weight_kind,tags->weight_owner);if(e)return fail(e);++o->ledger.device_allocations;
  e=cuteafd_media_allocate(reinterpret_cast<void**>(&o->arena),ledger.scratch+ledger.blas_workspace,tags->workspace_kind,tags->workspace_owner);if(e)return fail(e);++o->ledger.device_allocations;
  scratch_tower(o);
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  if(s->tower) {
    const char* group=s->tower->absolute_kind==2 ? (s->head_dim==96 ? "tower_hy4" : "tower_hy4f") : s->tower->temporal_patch==1 ? "tower_kimi" : "tower_minimax";
    e=cuteafd_vision_attention_create_entry(s->head_dim,0,group,&o->attention);if(e)return fail(e);
    if(hy4_has_fq6(*s)) {
      e=cuteafd_vision_attention_create_entry(72,0,"fitq2_hy4f",&o->fitq2_attention);if(e)return fail(e);
    }
  } else if(s->abi_version==2 || s->perception) {
    const char* group=s->perception ? (s->reserved==6 ? (s->output_width==2304 ? "pe_inkling2_mini" : "pe_inkling2") : "pe_step5") :
      (s->reserved==5 ? "muse" : (s->reserved==4 ? "pixtral" :
        ling33_has_fq6(*s) ? "fitq2_ling33" :
#ifdef CUTEAFD_HAVE_GLM_VISION
        glm54_has_fq6(*s) ? "fitq2_glm54" :
#endif
        s->reserved==3 && s->merger_width==6144 ? "tower_glm54" : ""));
    e=cuteafd_vision_attention_create_entry(s->head_dim,0,group,&o->attention);if(e)return fail(e);
    if(s->reserved==4 && (s->geometry_reserved & MI_FQ6)) {
      e=cuteafd_vision_attention_create_entry(128,0,"fitq2_nemochonk",&o->fitq2_attention);if(e)return fail(e);
    }
    if(s->reserved==5) {
      e=cuteafd_vision_attention_create_entry(s->head_dim,1,group,&o->window_attention);if(e)return fail(e);
      try {
        o->muse_permutation.resize(size_t(s->max_tokens)*4);
        o->muse_inverse.resize(size_t(s->max_tokens)*4);
        o->muse_windows.resize(513);
      } catch(const std::bad_alloc&) { return fail(cudaErrorMemoryAllocation); }
    }
  }
#endif
  if(ledger.blas_workspace) {
    e=blas_status(cuteafd::borrow_blas(false,o->blas_owner,"shared/blas/media"));if(e)return fail(e);
    o->blas=o->blas_owner->gemm;
    e=blas_status(cublasSetMathMode(o->blas,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));if(e)return fail(e);
    e=blas_status(cublasSetAtomicsMode(o->blas,CUBLAS_ATOMICS_NOT_ALLOWED));if(e)return fail(e);
    e=blas_status(cublasSetStream(o->blas,o->stream));if(e)return fail(e);
    e=blas_status(cublasSetWorkspace(o->blas,o->workspace,BLAS_BYTES));if(e)return fail(e);
  }
  if(s->abi_version==1) { e=cudaFuncSetAttribute(vit_attn_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(AttnSmem));if(e)return fail(e); }
  *out=o;return 0;
}
extern "C" int32_t cuteafd_vision_create(const cuteafd_vision_spec* s, int32_t device, uint64_t admitted,
    const cuteafd_media_tags* tags, void** out) {
  return vision_create_impl(s,device,admitted,tags,out,valid_tower);
}
// Internal oracle seam: exercises the actual production library, swapping only
// the descriptor gate. Not a public header ABI or a serving registration route.
extern "C" int32_t cuteafd_internal_vision_tower_oracle(const cuteafd_vision_spec* spec,
    int32_t device,uint64_t admitted,const cuteafd_media_tags* tags,void** owner,
    cuteafd_vision_ledger* ledger) {
  int rc=vision_required_impl(spec,ledger,valid_generic_tower);
  if(rc || !owner)return rc;
  return vision_create_impl(spec,device,admitted,tags,owner,valid_generic_tower);
}
// Separate test-only callback type supplies host inputs. Public observers retain
// their const device view; no serving API can install teacher forcing.
extern "C" int32_t cuteafd_internal_vision_tower_teacher(void* owner,
    TowerTeacherInput callback,void* context) {
  if(!owner)return cudaErrorInvalidValue;
  auto* o=static_cast<Owner*>(owner);
  if(!o->spec.tower)return cudaErrorInvalidValue;
  int rc=device_ok(o);if(rc)return rc;
  rc=drain(o,0);if(rc)return rc;
  o->teacher_input=callback;o->teacher_context=context;
  return 0;
}
extern "C" int32_t cuteafd_vision_upload(void* owner, uint64_t offset, const void* data, uint64_t bytes) {
  if(!owner || !data)return cudaErrorInvalidValue;auto* o=static_cast<Owner*>(owner);
  if(offset>o->spec.weight_bytes || bytes>o->spec.weight_bytes-offset)return cudaErrorInvalidValue;
  int e=device_ok(o);if(e)return e;
  e=cudaMemcpyAsync(o->weights+offset,data,bytes,cudaMemcpyHostToDevice,o->stream);
  e=drain(o,e);
  // The safe FFI uploads a complete initialized arena, never a partial model.
  if(!e && offset==0 && bytes==o->spec.weight_bytes)o->uploaded=true;
  return e;
}
extern "C" int32_t cuteafd_vision_weight_arena(void* owner, void** arena) {
  if(!owner || !arena)return cudaErrorInvalidValue;auto* o=static_cast<Owner*>(owner);
  if(o->uploaded)return cudaErrorInvalidValue;
  int e=device_ok(o);if(e)return e;
  e=drain(o,cudaMemsetAsync(o->weights,0,o->spec.weight_bytes,o->stream));
  if(!e)*arena=o->weights;return e;
}
extern "C" int32_t cuteafd_vision_commit_weights(void* owner) {
  if(!owner)return cudaErrorInvalidValue;auto* o=static_cast<Owner*>(owner);
  int e=device_ok(o);if(e)return e;e=drain(o,0);
  if(!e)o->uploaded=true;return e;
}
extern "C" int32_t cuteafd_vision_get_ledger(void* owner, cuteafd_vision_ledger* out) {
  if(!owner || !out)return cudaErrorInvalidValue; *out=static_cast<Owner*>(owner)->ledger;return 0;
}
extern "C" int32_t cuteafd_vision_time_glimmer_pair(void* owner,const uint8_t* rgb,uint64_t rgb_bytes,
  const float* lut,int32_t gh,int32_t gw,uint16_t* output,uint64_t output_bytes,
  cuteafd_vision_observer cb,void* ctx,float* timing) {
  if(!owner || !timing)return cudaErrorInvalidValue;
  auto* o=static_cast<Owner*>(owner);
  const auto& s=o->spec;
  if(s.tower || s.perception || s.abi_version!=2 || s.reserved!=5)return cudaErrorInvalidValue;
  return encode_muse(o,rgb,rgb_bytes,lut,gh,gw,output,output_bytes,cb,ctx,timing);
}
extern "C" int32_t cuteafd_vision_encode_ling_pair(void* owner,const uint8_t* rgb,uint64_t rgb_bytes,
  const float* lut,int32_t gh,int32_t gw,uint16_t* output,uint64_t output_bytes,cuteafd_vision_observer cb,void* ctx) {
  if(!owner || !rgb || !lut || !output)return cudaErrorInvalidValue;
  auto* o=static_cast<Owner*>(owner);
  if(!qwen_style(o->spec) || o->spec.reserved!=LING_STILL || o->spec.tower || o->spec.perception)
    return cudaErrorInvalidValue;
  return encode_qwen(o,rgb,rgb_bytes,lut,gh,gw,output,output_bytes,cb,ctx,true);
}
extern "C" int32_t cuteafd_vision_encode(void* owner, const uint8_t* rgb, uint64_t rgb_bytes, const float* lut,
  int32_t gh, int32_t gw, uint16_t* output, uint64_t output_bytes, cuteafd_vision_observer cb, void* ctx) {
  if(!owner || !rgb || !lut || !output)return cudaErrorInvalidValue;
  auto* o=static_cast<Owner*>(owner); const auto& s=o->spec;
  if(s.tower && s.tower->absolute_kind==2) { const int32_t grid[2]={gh,gw};
    return encode_hy4_batch(o,rgb,rgb_bytes,lut,grid,1,output,output_bytes,cb,ctx); }
  if(s.tower)return encode_generic_tower(o,rgb,rgb_bytes,lut,gh,gw,gh*s.patch_size,gw*s.patch_size,
      0,0,gw*s.patch_size,gh*s.patch_size,output,output_bytes,cb,ctx);
  if(s.perception)return encode_perception(o,rgb,rgb_bytes,lut,gh,gw,gh*s.patch_size,gw*s.patch_size,
      0,0,gw*s.patch_size,gh*s.patch_size,output,output_bytes,cb,ctx);
  if(qwen_style(s))return encode_qwen(o,rgb,rgb_bytes,lut,gh,gw,output,output_bytes,cb,ctx);
  if(s.abi_version==2 && s.reserved==5)return encode_muse(o,rgb,rgb_bytes,lut,gh,gw,output,output_bytes,cb,ctx);
#ifdef CUTEAFD_HAVE_GLM_VISION
  if(s.abi_version==2 && s.reserved==3)return encode_glm(o,rgb,rgb_bytes,lut,gh,gw,output,output_bytes,cb,ctx);
#endif
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  if(s.abi_version==2 && s.reserved==4)return encode_mistral(o,rgb,rgb_bytes,lut,gh,gw,output,output_bytes,cb,ctx);
#endif
  int64_t count=int64_t(gh)*gw;
  if(!o->uploaded || gh<2 || gw<2 || gh%2 || gw%2 || count>int64_t(s.max_tokens)*4 ||
     rgb_bytes!=uint64_t(count)*16*16*3 || output_bytes!=uint64_t(count/4)*s.output_width*2)return cudaErrorInvalidValue;
  int e=device_ok(o);if(e)return e;
  int n=int(count),units=n/4;auto stream=o->stream;
  // Every failing launch/observer/BLAS call drains before storage can be reused.
#define RUN(expr) do { int rc=int(expr); if(rc)return drain(o,rc); } while(0)
#define LAUNCH(expr) do { expr; RUN(cudaGetLastError()); } while(0)
  RUN(cudaMemcpyAsync(o->rgb,rgb,rgb_bytes,cudaMemcpyHostToDevice,stream));
  RUN(cudaMemcpyAsync(o->lut,lut,3*256*4,cudaMemcpyHostToDevice,stream));
  LAUNCH((prepare_grid<<<(units+255)/256,256,0,stream>>>(o->hw_row,o->hw_col,o->col,o->inverse,gh,gw)));
  LAUNCH((rgb_patches<<<(size_t(n)*PATCH+255)/256,256,0,stream>>>(o->rgb,o->lut,o->patches,gh,gw)));
  float* x=o->x;float* xt=o->xt;bool col=false;
  for(int r0=0;r0<n;r0+=CHUNK)RUN(gemm(o,o->patches+size_t(r0)*PATCH,s.patch,std::min(CHUNK,n-r0),HIDDEN,PATCH,x+size_t(r0)*HIDDEN));
  RUN(observe(o,cb,ctx,0,x,n,HIDDEN,false));
  auto w=[&](uint64_t off){return reinterpret_cast<const float*>(o->weights+off);};
  for(uint32_t i=0;i<s.depth;++i) {
    const auto& b=s.blocks[i];
    if(bool(b.column_order)!=col) {
      LAUNCH((gather_units_kernel<<<grid_for(long(n)*HIDDEN),256,0,stream>>>(x,xt,b.column_order?o->col:o->inverse,long(n)*HIDDEN,HIDDEN)));
      std::swap(x,xt);col=b.column_order;
    }
    LAUNCH((rmsnorm_bf16_kernel<<<n,256,0,stream>>>(x,w(b.norm1),o->norm,HIDDEN,1e-6f)));
    for(int r0=0;r0<n;r0+=CHUNK) {
      int rows=std::min(CHUNK,n-r0);
      RUN(gemm(o,o->norm+size_t(r0)*HIDDEN,b.qkv,rows,VQKV,HIDDEN,o->qkv));
      LAUNCH((rope_qkv_kernel<<<rows,256,0,stream>>>(o->qkv,w(b.qkv_bias),col?o->hw_col:o->hw_row,w(s.inv_freq),r0,
        reinterpret_cast<__half*>(o->q),reinterpret_cast<__half*>(o->k),reinterpret_cast<__half*>(o->v))));
    }
    LAUNCH((vit_attn_kernel<<<dim3((n+AT-1)/AT,VKV),ATHREADS,sizeof(AttnSmem),stream>>>(reinterpret_cast<const __half*>(o->q),
      reinterpret_cast<const __half*>(o->k),reinterpret_cast<const __half*>(o->v),n,b.window,b.key0_bias==UINT64_MAX?nullptr:w(b.key0_bias),o->attn)));
    for(int r0=0;r0<n;r0+=CHUNK) {
      int rows=std::min(CHUNK,n-r0);
      RUN(gemm(o,o->attn+size_t(r0)*VQD,b.proj,rows,HIDDEN,VQD,o->proj));
      LAUNCH((add_bias_residual_kernel<<<grid_for(long(rows)*HIDDEN),256,0,stream>>>(x+size_t(r0)*HIDDEN,o->proj,w(b.proj_bias),long(rows)*HIDDEN,HIDDEN)));
    }
    LAUNCH((rmsnorm_bf16_kernel<<<n,256,0,stream>>>(x,w(b.norm2),o->norm,HIDDEN,1e-6f)));
    for(int r0=0;r0<n;r0+=CHUNK) {
      int rows=std::min(CHUNK,n-r0);
      RUN(gemm(o,o->norm+size_t(r0)*HIDDEN,b.gate_up,rows,2*INTER,HIDDEN,o->gu));
      LAUNCH((swiglu_bias_bf16_kernel<<<grid_for(long(rows)*INTER),256,0,stream>>>(o->gu,w(b.gate_up_bias),o->mlp,rows,INTER,0.f)));
      RUN(gemm(o,o->mlp,b.down,rows,HIDDEN,INTER,o->proj));
      LAUNCH((add_bias_residual_kernel<<<grid_for(long(rows)*HIDDEN),256,0,stream>>>(x+size_t(r0)*HIDDEN,o->proj,w(b.down_bias),long(rows)*HIDDEN,HIDDEN)));
    }
    if((i+1)%4==0 || i==27)RUN(observe(o,cb,ctx,i+1,x,n,HIDDEN,col));
  }
  LAUNCH((layernorm_bf16_kernel<<<n,256,0,stream>>>(x,w(s.merger_norm),nullptr,o->norm,HIDDEN,1e-6f)));
  if(cb) {
    LAUNCH((cast_float<<<(size_t(n)*HIDDEN+255)/256,256,0,stream>>>(o->norm,xt,size_t(n)*HIDDEN)));
    RUN(observe(o,cb,ctx,29,xt,n,HIDDEN,false));
  }
  for(int u0=0;u0<units;u0+=CHUNK) {
    int rows=std::min(CHUNK,units-u0);
    RUN(gemm(o,o->norm+size_t(u0)*MERGED,s.merger_fc1,rows,MERGED,MERGED,o->fc1));
    LAUNCH((gelu_bf16_kernel<<<grid_for(long(rows)*MERGED),256,0,stream>>>(o->fc1,o->gelu,long(rows)*MERGED,0)));
    RUN(gemm(o,o->gelu,s.merger_fc2,rows,s.output_width,MERGED,o->fc2));
    LAUNCH((cast_bf16<<<(size_t(rows)*s.output_width+255)/256,256,0,stream>>>(o->fc2,o->output+size_t(u0)*s.output_width,size_t(rows)*s.output_width)));
  }
  RUN(observe(o,cb,ctx,30,o->output,units,s.output_width,false));
  RUN(cudaMemcpyAsync(output,o->output,output_bytes,cudaMemcpyDeviceToHost,stream));
  RUN(cudaStreamSynchronize(stream));++o->ledger.encodes;
#undef LAUNCH
#undef RUN
  return 0;
}

extern "C" int32_t cuteafd_vision_encode_pixels(void* owner,const uint8_t* rgb,uint64_t rgb_bytes,
    const float* parameters,int32_t gh,int32_t gw,int32_t sh,int32_t sw,int32_t cx,int32_t cy,int32_t cw,int32_t ch,
    uint16_t* output,uint64_t output_bytes,cuteafd_vision_observer cb,void* ctx) {
  if(!owner)return cudaErrorInvalidValue;
  auto* o=static_cast<Owner*>(owner);
  if(o->spec.tower && o->spec.tower->absolute_kind==2)return cudaErrorNotSupported;
  if(o->spec.tower)return encode_generic_tower(o,rgb,rgb_bytes,parameters,gh,gw,sh,sw,cx,cy,cw,ch,
      output,output_bytes,cb,ctx);
  if(!o->spec.perception)return cudaErrorNotSupported;
  return encode_perception(o,rgb,rgb_bytes,parameters,gh,gw,sh,sw,cx,cy,cw,ch,output,output_bytes,cb,ctx);
}

// Several still images in one owner turn: one upload, one varlen attention per
// block, one download and one stream sync. grids holds images x {h,w} patches;
// rgb packs each image's row-major RGB8 canvas back to back; output packs each
// image's LM span rows in order. Only towers declaring batch support accept it.
extern "C" int32_t cuteafd_vision_encode_batch(void* owner,const uint8_t* rgb,uint64_t rgb_bytes,
    const float* lut,const int32_t* grids,int32_t images,uint16_t* output,uint64_t output_bytes,
    cuteafd_vision_observer cb,void* ctx) {
  if(!owner)return cudaErrorInvalidValue;
  auto* o=static_cast<Owner*>(owner);
  if(!o->spec.tower || o->spec.tower->absolute_kind!=2)return cudaErrorNotSupported;
  return encode_hy4_batch(o,rgb,rgb_bytes,lut,grids,images,output,output_bytes,cb,ctx);
}

extern "C" int32_t cuteafd_vision_rmsnorm_bf16(const float* x,const float* w,uint16_t* y,int32_t rows,int32_t dim,float eps,void* stream) {
  if(!x||!w||!y||rows<=0||dim<=0||dim>16384||eps<=0)return cudaErrorInvalidValue;
  rmsnorm_bf16_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(x,w,y,dim,eps);return cudaGetLastError();
}
extern "C" int32_t cuteafd_vision_layernorm_bf16(const float* x,const float* w,const float* bias,uint16_t* y,int32_t rows,int32_t dim,float eps,void* stream) {
  if(!x||!w||!y||rows<=0||dim<=0||dim>16384||eps<=0)return cudaErrorInvalidValue;
  layernorm_bf16_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(x,w,bias,y,dim,eps);return cudaGetLastError();
}
extern "C" int32_t cuteafd_vision_swiglu_bf16(const float* x,const float* b,uint16_t* y,int64_t rows,int32_t dim,float clamp,void* stream) {
  if(!x||!y||rows<=0||rows>16384||dim<=0||dim>16384||clamp<0)return cudaErrorInvalidValue;
  swiglu_bias_bf16_kernel<<<grid_for(rows*dim),256,0,static_cast<cudaStream_t>(stream)>>>(x,b,y,rows,dim,clamp);return cudaGetLastError();
}
extern "C" int32_t cuteafd_vision_gelu_bf16(const float* x,uint16_t* y,int64_t n,int32_t tanh_mode,void* stream) {
  if(!x||!y||n<=0||n>int64_t(16384)*16384||(tanh_mode!=0&&tanh_mode!=1))return cudaErrorInvalidValue;
  gelu_bf16_kernel<<<grid_for(n),256,0,static_cast<cudaStream_t>(stream)>>>(x,y,n,tanh_mode);return cudaGetLastError();
}
