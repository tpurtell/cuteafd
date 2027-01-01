#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdint.h>
#include "cuteafd_router.h"
#ifdef CUTEAFD_HAVE_V41_ROUTER_AOT
extern "C" int32_t cuteafd_v41_router_scores_aot(const uint16_t*,const uint16_t*,float*,int32_t,int32_t,void*);
#else
extern "C" int32_t cuteafd_v41_router_initialize() { return 0; }
#endif
namespace {
// Top-k with warp-shuffle argmax rounds. The winner of each round is the
// largest corrected score with the lowest expert index on ties, exactly as in
// the shared-memory tree of `select_kernel`, so selections are identical.
template<bool TransformLogits = false,bool Sigmoid = false>
__global__ void __launch_bounds__(512) select_fast_kernel(float* scores,const float* bias,const float* bias_vl,
    const uint8_t* image_mask,uint32_t* ids,float* routing,int experts,int topk,float scale=1.5f) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  if constexpr (TransformLogits) {
    if(tid<experts) {
      const float logit=scores[row*experts+tid];
      // DeepSeek sqrtsoftplus, or GLM's sigmoid (noaux_tc).
      scores[row*experts+tid]=Sigmoid?1.0f/(1.0f+expf(-logit)):sqrtf(logit>20.0f?logit:log1pf(expf(logit)));
    }
    __syncthreads();
  }
  const float* correction=image_mask && image_mask[row]?bias_vl:bias;
  float candidate=tid<experts?scores[row*experts+tid]+correction[tid]:-CUDART_INF_F;
  __shared__ float warp_value[16],selected[8];__shared__ uint32_t warp_index[16],winner_index;
  for(int rank=0;rank<topk;++rank) {
    float v=candidate;uint32_t i=tid<experts?uint32_t(tid):UINT32_MAX;
    for(int offset=16;offset;offset>>=1) {
      const float ov=__shfl_down_sync(0xffffffffu,v,offset);
      const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
      if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
    }
    if(lane==0) {warp_value[warp]=v;warp_index[warp]=i;}
    __syncthreads();
    if(warp==0) {
      v=lane<16?warp_value[lane]:-CUDART_INF_F;i=lane<16?warp_index[lane]:UINT32_MAX;
      for(int offset=16;offset;offset>>=1) {
        const float ov=__shfl_down_sync(0xffffffffu,v,offset);
        const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
        if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
      }
      if(lane==0) {winner_index=i;ids[row*topk+rank]=i;selected[rank]=scores[row*experts+i];}
    }
    __syncthreads();
    if(uint32_t(tid)==winner_index) candidate=-CUDART_INF_F;
  }
  __syncthreads();
  if(tid<topk) {
    float total=0;for(int j=0;j<topk;++j) total+=selected[j];
    routing[row*topk+tid]=(selected[tid]/(total+1e-20f))*scale;
  }
}
// DeepSeek V4 hash layers: experts come from tid2eid[token]; weights are the
// sqrtsoftplus scores at those experts, normalized, times the route scale.
__global__ void select_hash_kernel(const float* logits,const int32_t* tid2eid,const uint32_t* tokens,
    uint32_t* ids,float* routing,int experts,int topk,float scale) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;
  __shared__ float selected[8];
  if(tid<topk) {
    const uint32_t id=uint32_t(tid2eid[uint64_t(tokens[row])*topk+tid]);
    const float logit=logits[row*experts+id];
    selected[tid]=sqrtf(logit>20.0f?logit:log1pf(expf(logit)));
    ids[row*topk+tid]=id;
  }
  __syncthreads();
  if(tid<topk) {
    float total=0;for(int j=0;j<topk;++j) total+=selected[j];
    routing[row*topk+tid]=(selected[tid]/(total+1e-20f))*scale;
  }
}
template<bool TransformLogits = false>
__global__ void select_kernel(float* scores,const float* bias,const float* bias_vl,
    const uint8_t* image_mask,uint32_t* ids,float* routing,int experts,int topk) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;
  if constexpr (TransformLogits) {
    if(tid<experts) {
      const float logit=scores[row*experts+tid];
      scores[row*experts+tid]=sqrtf(logit>20.0f?logit:log1pf(expf(logit)));
    }
    __syncthreads();
  }
  const float* correction=image_mask && image_mask[row]?bias_vl:bias;
  float candidate=tid<experts?scores[row*experts+tid]+correction[tid]:-CUDART_INF_F;
  __shared__ float values[512],selected[6];__shared__ uint32_t indices[512];
  for(int rank=0;rank<topk;++rank) {
    values[tid]=candidate;indices[tid]=tid<experts?tid:UINT32_MAX;__syncthreads();
    for(int stride=256;stride;stride>>=1) {
      if(tid<stride && (values[tid+stride]>values[tid] ||
          (values[tid+stride]==values[tid] && indices[tid+stride]<indices[tid]))) {
        values[tid]=values[tid+stride];indices[tid]=indices[tid+stride];
      }
      __syncthreads();
    }
    const uint32_t winner=indices[0];
    if(tid==0) {ids[row*topk+rank]=winner;selected[rank]=scores[row*experts+winner];}
    if(tid==winner) candidate=-CUDART_INF_F;
    __syncthreads();
  }
  if(tid<topk) {
    float total=0;for(int j=0;j<topk;++j) total+=selected[j];
    routing[row*topk+tid]=(selected[tid]/(total+1e-20f))*1.5f;
  }
}
// Qwen-style softmax routing: logits (optionally rounded to BF16 first, as a
// BF16 router linear produces them), the top-k by logit (lowest expert on
// ties), weights softmax(logits)[top-k] renormalized over the top-k (the full
// softmax denominator is kept, as the reference computes it), optionally
// rounded to BF16, times `scale`. One CTA of 512 threads per row.
constexpr int kSoftmaxTopkMax=16;
__global__ void __launch_bounds__(512) softmax_select_kernel(const float* logits,uint32_t* ids,float* routing,
    int experts,int topk,float scale,int round_bf16) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  float logit=-CUDART_INF_F;
  if(tid<experts) {
    logit=logits[row*experts+tid];
    if(round_bf16) logit=__bfloat162float(__float2bfloat16_rn(logit));
  }
  __shared__ float warp_value[16],selected[kSoftmaxTopkMax],warp_sum[16];
  __shared__ uint32_t warp_index[16],winner_index;
  float candidate=logit;
  for(int rank=0;rank<topk;++rank) {
    float v=candidate;uint32_t i=tid<experts?uint32_t(tid):UINT32_MAX;
    for(int offset=16;offset;offset>>=1) {
      const float ov=__shfl_down_sync(0xffffffffu,v,offset);
      const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
      if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
    }
    if(lane==0) {warp_value[warp]=v;warp_index[warp]=i;}
    __syncthreads();
    if(warp==0) {
      v=lane<16?warp_value[lane]:-CUDART_INF_F;i=lane<16?warp_index[lane]:UINT32_MAX;
      for(int offset=16;offset;offset>>=1) {
        const float ov=__shfl_down_sync(0xffffffffu,v,offset);
        const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
        if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
      }
      if(lane==0) {winner_index=i;ids[row*topk+rank]=i;selected[rank]=v;}
    }
    __syncthreads();
    if(uint32_t(tid)==winner_index) candidate=-CUDART_INF_F;
  }
  // The softmax denominator over every expert (max = the first selection).
  const float top=selected[0];
  float e=tid<experts?expf(logit-top):0.0f;
  for(int offset=16;offset;offset>>=1) e+=__shfl_down_sync(0xffffffffu,e,offset);
  if(lane==0) warp_sum[warp]=e;
  __syncthreads();
  if(tid<topk) {
    float z=0;for(int w=0;w<16;++w) z+=warp_sum[w];
    float total=0;for(int j=0;j<topk;++j) total+=expf(selected[j]-top)/z;
    float weight=(expf(selected[tid]-top)/z)/total;
    if(round_bf16) weight=__bfloat162float(__float2bfloat16_rn(weight));
    routing[row*topk+tid]=weight*scale;
  }
}
// Wide sigmoid/sqrtsoftplus routing is separate to preserve all existing kernel
// specializations byte-for-byte. One thread owns each expert (up to 1024).
template<bool Sigmoid>
__global__ void __launch_bounds__(1024) select_wide_kernel(float* scores,const float* bias,const float* bias_vl,
    const uint8_t* image_mask,uint32_t* ids,float* routing,int experts,int topk,float scale) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  {
    if(tid<experts) {
      const float logit=scores[row*experts+tid];
      // DeepSeek sqrtsoftplus, or GLM's sigmoid (noaux_tc).
      scores[row*experts+tid]=Sigmoid?1.0f/(1.0f+expf(-logit)):sqrtf(logit>20.0f?logit:log1pf(expf(logit)));
    }
    __syncthreads();
  }
  const float* correction=image_mask && image_mask[row]?bias_vl:bias;
  float candidate=tid<experts?scores[row*experts+tid]+correction[tid]:-CUDART_INF_F;
  __shared__ float warp_value[32],selected[16];__shared__ uint32_t warp_index[32],winner_index;
  uint32_t index=tid<experts?uint32_t(tid):UINT32_MAX;
  for(int rank=0;rank<topk;++rank) {
    float v=candidate;uint32_t i=index;
    for(int offset=16;offset;offset>>=1) {
      const float ov=__shfl_down_sync(0xffffffffu,v,offset);
      const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
      if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
    }
    if(lane==0) {warp_value[warp]=v;warp_index[warp]=i;}
    __syncthreads();
    if(warp==0) {
      v=lane<32?warp_value[lane]:-CUDART_INF_F;i=lane<32?warp_index[lane]:UINT32_MAX;
      for(int offset=16;offset;offset>>=1) {
        const float ov=__shfl_down_sync(0xffffffffu,v,offset);
        const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
        if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
      }
      if(lane==0) {winner_index=i;ids[row*topk+rank]=i;selected[rank]=scores[row*experts+i];}
    }
    __syncthreads();
    if(uint32_t(tid)==winner_index) {candidate=-CUDART_INF_F;index=UINT32_MAX;}
  }
  __syncthreads();
  if(tid<topk) {
    float total=0;for(int j=0;j<topk;++j) total+=selected[j];
    routing[row*topk+tid]=(selected[tid]/(total+1e-20f))*scale;
  }
}
// Ergo's ordered, BF16-rounded route slots are a separate native selector;
// keep the existing generic specializations and their arithmetic unchanged.
// This is the previous fused Ergo specialization, with its fixed geometry.
__global__ void __launch_bounds__(512) select_ergo_kernel(float* scores,const float* bias,
    uint32_t* ids,float* routing) {
  constexpr int experts=256,topk=8;
  constexpr float scale=2.8284271247461903f;
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  if(tid<experts) {
    const float logit=scores[row*experts+tid];
    scores[row*experts+tid]=1.0f/(1.0f+expf(-logit));
  }
  __syncthreads();
  const float* correction=bias;
  float candidate=tid<experts?scores[row*experts+tid]+correction[tid]:-CUDART_INF_F;
  __shared__ float warp_value[16],selected[8];__shared__ uint32_t warp_index[16],winner_index;
  for(int rank=0;rank<topk;++rank) {
    float v=candidate;uint32_t i=tid<experts?uint32_t(tid):UINT32_MAX;
    for(int offset=16;offset;offset>>=1) {
      const float ov=__shfl_down_sync(0xffffffffu,v,offset);
      const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
      if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
    }
    if(lane==0) {warp_value[warp]=v;warp_index[warp]=i;}
    __syncthreads();
    if(warp==0) {
      v=lane<16?warp_value[lane]:-CUDART_INF_F;i=lane<16?warp_index[lane]:UINT32_MAX;
      for(int offset=16;offset;offset>>=1) {
        const float ov=__shfl_down_sync(0xffffffffu,v,offset);
        const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
        if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
      }
      if(lane==0) {winner_index=i;ids[row*topk+rank]=i;selected[rank]=scores[row*experts+i];}
    }
    __syncthreads();
    if(uint32_t(tid)==winner_index) candidate=-CUDART_INF_F;
  }
  __syncthreads();
  if(tid<topk) {
    // CUDA torch.topk(sorted=false), 256 inputs: first all scores above
    // the kth in source order, then kth ties in source order (ATen sbtopk).
    constexpr unsigned mask = 0xff;
    const uint32_t id = ids[row*8+tid];
    const float score = selected[tid];
    const float corrected = score + correction[id];
    const float kth = __shfl_sync(mask, corrected, 7);
    const bool tie = corrected == kth;
    unsigned slot = 0;
    for (int j=0; j<8; ++j) {
      const unsigned other_id = __shfl_sync(mask, id, j);
      const bool other_tie = __shfl_sync(mask, int(tie), j);
      slot += (tie && !other_tie) || (tie == other_tie && other_id < id);
    }
    __syncwarp(mask);
    selected[slot] = score;
    ids[row*8+slot] = id;
    __syncwarp(mask);
    float sum = selected[tid];
    for (int offset=4; offset>0; offset>>=1) sum += __shfl_down_sync(mask, sum, offset, 8);
    const float total = __shfl_sync(mask, sum, 0);
    const float weight = (score/(total+1e-20f))*scale;
    routing[row*8+slot] = __bfloat162float(__float2bfloat16_rn(weight));
  }
}
bool span(const void* p,uint64_t n,int alignment) {
  auto a=reinterpret_cast<uintptr_t>(p);return a && a%alignment==0 && a<=UINTPTR_MAX-n;
}
bool disjoint(const void* a,uint64_t n,const void* b,uint64_t m) {
  auto x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);return x+n<=y || y+m<=x;
}
}
extern "C" int32_t cuteafd_v41_router(const uint16_t* hidden,const uint16_t* weight,
    const float* bias,const float* bias_vl,const uint8_t* image_mask,float* scores,
    uint32_t* ids,float* routing,int32_t rows,int32_t experts,void* stream) {
  if(rows<1 || rows>4096 || (experts!=128 && experts!=384)) return cudaErrorInvalidValue;
  const int topk=experts==128?3:6;
  const void* p[]={hidden,weight,bias,bias_vl,image_mask,scores,ids,routing};
  const uint64_t n[]={uint64_t(rows)*10240,uint64_t(experts)*10240,uint64_t(experts)*4,
      image_mask?uint64_t(experts)*4:0,image_mask?uint64_t(rows):0,uint64_t(rows)*experts*4,
      uint64_t(rows)*topk*4,uint64_t(rows)*topk*4};
  for(int i=0;i<8;++i) if(n[i] && !span(p[i],n[i],i<2?2:i==4?1:4)) return cudaErrorInvalidValue;
  for(int i=5;i<8;++i) for(int j=0;j<i;++j) if(n[j] && !disjoint(p[i],n[i],p[j],n[j])) return cudaErrorInvalidValue;
  auto s=reinterpret_cast<cudaStream_t>(stream);
#ifdef CUTEAFD_HAVE_V41_ROUTER_AOT
  if(reinterpret_cast<uintptr_t>(hidden)%16 || reinterpret_cast<uintptr_t>(weight)%16 ||
      reinterpret_cast<uintptr_t>(scores)%16) return cudaErrorInvalidValue;
  auto status=cuteafd_v41_router_scores_aot(hidden,weight,scores,rows,experts,stream);
  if(status)return status;
  // Skinny writes activated scores; the wider MMA route still writes logits.
  // Must match V41_ROUTER_SKINNY_MAX_ROWS in third_party/sparkinfer/b12x/moe/_shared/v41_router.py
  // (guarded by scripts/tests/test_expert_router.py::test_v41_router_skinny_cap_matches_fork_constant).
  if(rows<=256)
    select_fast_kernel<false><<<rows,512,0,s>>>(scores,bias,bias_vl,image_mask,ids,routing,experts,topk);
  else
    select_fast_kernel<true><<<rows,512,0,s>>>(scores,bias,bias_vl,image_mask,ids,routing,experts,topk);
  return cudaGetLastError();
#else
  return cudaErrorNotSupported;
#endif
}
extern "C" int32_t cuteafd_v41_router_select_logits(float* scores,const float* bias,
    const float* bias_vl,const uint8_t* image_mask,uint32_t* ids,float* routing,
    int32_t rows,int32_t experts,void* stream) {
  // 128: V4.1 dSpark (top-3); 256: DeepSeek V4 Flash; 384: V4.1 and V4 Pro.
  if(rows<1 || rows>4096 || (experts!=128 && experts!=256 && experts!=384)) return cudaErrorInvalidValue;
  const int topk=experts==128?3:6;
  const void* p[]={bias,bias_vl,image_mask,scores,ids,routing};
  const uint64_t n[]={uint64_t(experts)*4,image_mask?uint64_t(experts)*4:0,
      image_mask?uint64_t(rows):0,uint64_t(rows)*experts*4,
      uint64_t(rows)*topk*4,uint64_t(rows)*topk*4};
  for(int i=0;i<6;++i) if(n[i] && !span(p[i],n[i],i==2?1:4)) return cudaErrorInvalidValue;
  for(int i=3;i<6;++i) for(int j=0;j<i;++j)
    if(n[j] && !disjoint(p[i],n[i],p[j],n[j])) return cudaErrorInvalidValue;
  select_fast_kernel<true><<<rows,512,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      scores,bias,bias_vl,image_mask,ids,routing,experts,topk);
  return cudaGetLastError();
}
extern "C" int32_t cuteafd_dsv4_router_select(float* logits,const float* bias,const int32_t* tid2eid,
    const uint32_t* tokens,uint32_t* ids,float* routing,int32_t rows,int32_t experts,int32_t topk,
    float route_scale,void* stream) {
  return cuteafd_router_select(logits,bias,tid2eid,tokens,ids,routing,rows,experts,topk,route_scale,0,stream);
}
extern "C" int32_t cuteafd_router_select(float* logits,const float* bias,const int32_t* tid2eid,
    const uint32_t* tokens,uint32_t* ids,float* routing,int32_t rows,int32_t experts,int32_t topk,
    float route_scale,int32_t sigmoid,void* stream) {
  if(rows<1 || rows>4096 || experts<1 || experts>1024 || topk<1 || topk>16 || topk>experts ||
      (tid2eid==nullptr)==(bias==nullptr) || (tid2eid && !tokens)) return cudaErrorInvalidValue;
  const void* p[]={logits,ids,routing};
  const uint64_t n[]={uint64_t(rows)*experts*4,uint64_t(rows)*topk*4,uint64_t(rows)*topk*4};
  for(int i=0;i<3;++i) if(!span(p[i],n[i],4)) return cudaErrorInvalidValue;
  for(int i=1;i<3;++i) for(int j=0;j<i;++j) if(!disjoint(p[i],n[i],p[j],n[j])) return cudaErrorInvalidValue;
  auto s=reinterpret_cast<cudaStream_t>(stream);
  if(tid2eid && (sigmoid || experts>512 || topk>8)) return cudaErrorInvalidValue;
  if(tid2eid) {
    select_hash_kernel<<<rows,32,0,s>>>(logits,tid2eid,tokens,ids,routing,experts,topk,route_scale);
  } else if(experts>512 || topk>8) {
    if(sigmoid) {
      select_wide_kernel<true><<<rows,1024,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale);
    } else {
      select_wide_kernel<false><<<rows,1024,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale);
    }
  } else if(sigmoid) {
    select_fast_kernel<true,true><<<rows,512,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale);
  } else {
    select_fast_kernel<true><<<rows,512,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale);
  }
  return cudaGetLastError();
}
extern "C" int32_t cuteafd_ergo_router_select(float* logits,const float* bias,uint32_t* ids,
    float* weights,int32_t rows,void* stream) {
  if (!logits || !bias || !ids || !weights || rows<=0 || rows>4096) return cudaErrorInvalidValue;
  // Ergo applies the BF16 rounding after both normalization and the 2*sqrt(2) gain.
  select_ergo_kernel<<<rows,512,0,reinterpret_cast<cudaStream_t>(stream)>>>(logits,bias,ids,weights);
  return cudaGetLastError();
}
extern "C" int32_t cuteafd_router_select_softmax(const float* logits,uint32_t* ids,float* routing,
    int32_t rows,int32_t experts,int32_t topk,float route_scale,int32_t round_bf16,void* stream) {
  if(rows<1 || rows>65536 || experts<1 || experts>512 || topk<1 || topk>kSoftmaxTopkMax || topk>experts)
    return cudaErrorInvalidValue;
  const void* p[]={logits,ids,routing};
  const uint64_t n[]={uint64_t(rows)*experts*4,uint64_t(rows)*topk*4,uint64_t(rows)*topk*4};
  for(int i=0;i<3;++i) if(!span(p[i],n[i],4)) return cudaErrorInvalidValue;
  for(int i=1;i<3;++i) for(int j=0;j<i;++j) if(!disjoint(p[i],n[i],p[j],n[j])) return cudaErrorInvalidValue;
  softmax_select_kernel<<<rows,512,0,reinterpret_cast<cudaStream_t>(stream)>>>(logits,ids,routing,experts,topk,
      route_scale,round_bf16);
  return cudaGetLastError();
}
// softmax_select_kernel (one 512-thread block per row, round_bf16 = 1) reading FoldScores' logits
// from the Qwen4 MoE split-K router partials: each logit is the Splits FP32 parts summed in
// increasing order and rounded once to BF16, so ids and weights equal FoldScores followed by
// cuteafd_router_select_softmax. A copy, defined outside the pinned selector region
// (test_expert_router.py), so the retained softmax_select_kernel stays byte-identical.
template<int Splits>
__global__ void __launch_bounds__(512) softmax_fold_select_kernel(const float* partials,int64_t part_stride,
    uint32_t* ids,float* routing,int experts,int topk,float scale) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  float logit=-CUDART_INF_F;
  if(tid<experts) {
    float acc=partials[row*experts+tid];
    #pragma unroll
    for(int part=1;part<Splits;++part) acc=__fadd_rn(acc,partials[int64_t(part)*part_stride+row*experts+tid]);
    logit=__bfloat162float(__float2bfloat16_rn(acc));
  }
  __shared__ float warp_value[16],selected[kSoftmaxTopkMax],warp_sum[16];
  __shared__ uint32_t warp_index[16],winner_index;
  float candidate=logit;
  for(int rank=0;rank<topk;++rank) {
    float v=candidate;uint32_t i=tid<experts?uint32_t(tid):UINT32_MAX;
    for(int offset=16;offset;offset>>=1) {
      const float ov=__shfl_down_sync(0xffffffffu,v,offset);
      const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
      if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
    }
    if(lane==0) {warp_value[warp]=v;warp_index[warp]=i;}
    __syncthreads();
    if(warp==0) {
      v=lane<16?warp_value[lane]:-CUDART_INF_F;i=lane<16?warp_index[lane]:UINT32_MAX;
      for(int offset=16;offset;offset>>=1) {
        const float ov=__shfl_down_sync(0xffffffffu,v,offset);
        const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
        if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
      }
      if(lane==0) {winner_index=i;ids[row*topk+rank]=i;selected[rank]=v;}
    }
    __syncthreads();
    if(uint32_t(tid)==winner_index) candidate=-CUDART_INF_F;
  }
  const float top=selected[0];
  float e=tid<experts?expf(logit-top):0.0f;
  for(int offset=16;offset;offset>>=1) e+=__shfl_down_sync(0xffffffffu,e,offset);
  if(lane==0) warp_sum[warp]=e;
  __syncthreads();
  if(tid<topk) {
    float z=0;for(int w=0;w<16;++w) z+=warp_sum[w];
    float total=0;for(int j=0;j<topk;++j) total+=expf(selected[j]-top)/z;
    float weight=(expf(selected[tid]-top)/z)/total;
    weight=__bfloat162float(__float2bfloat16_rn(weight));
    routing[row*topk+tid]=weight*scale;
  }
}
// Qwen4 MoE decode (#552 stage 3): FoldScores of the split-K router partials ([splits, part_rows,
// experts] FP32) fused into the block select. Bit-identical to FoldScores then
// cuteafd_router_select_softmax with round_bf16 = 1.
extern "C" int32_t cuteafd_router_fold_select_softmax(const float* partials,int32_t splits,int32_t part_rows,
    uint32_t* ids,float* routing,int32_t rows,int32_t experts,int32_t topk,float route_scale,void* stream) {
  if(splits!=4 || rows<1 || rows>65536 || part_rows<rows || experts<1 || experts>512 || topk<1
      || topk>kSoftmaxTopkMax || topk>experts)
    return cudaErrorInvalidValue;
  const void* p[]={partials,ids,routing};
  const uint64_t n[]={uint64_t(splits)*uint64_t(part_rows)*experts*4,uint64_t(rows)*topk*4,uint64_t(rows)*topk*4};
  for(int i=0;i<3;++i) if(!span(p[i],n[i],4)) return cudaErrorInvalidValue;
  for(int i=1;i<3;++i) for(int j=0;j<i;++j) if(!disjoint(p[i],n[i],p[j],n[j])) return cudaErrorInvalidValue;
  softmax_fold_select_kernel<4><<<rows,512,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      partials,int64_t(part_rows)*experts,ids,routing,experts,topk,route_scale);
  return cudaGetLastError();
}
namespace {
// Dedicated *_live router kernels keep all existing non-live specializations
// and their PTX/SASS byte-identical while masking padded bucket rows on device.
__device__ __forceinline__ bool inactive_live_row(uint64_t row,int tid,int topk,
    const uint32_t* live_rows_ptr,uint32_t* ids,float* routing) {
  if(live_rows_ptr && row>=*live_rows_ptr) {
    if(tid<topk) {ids[row*topk+tid]=UINT32_MAX;routing[row*topk+tid]=0.0f;}
    return true;
  }
  return false;
}
__device__ __forceinline__ void warp_argmax_reduce(float& v,uint32_t& i) {
  for(int offset=16;offset;offset>>=1) {
    const float ov=__shfl_down_sync(0xffffffffu,v,offset);
    const uint32_t oi=__shfl_down_sync(0xffffffffu,i,offset);
    if(ov>v || (ov==v && oi<i)) {v=ov;i=oi;}
  }
}
template<bool TransformLogits = false,bool Sigmoid = false>
__global__ void __launch_bounds__(512) select_fast_live_kernel(float* scores,const float* bias,const float* bias_vl,
    const uint8_t* image_mask,uint32_t* ids,float* routing,int experts,int topk,float scale,
    const uint32_t* live_rows_ptr) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  if(inactive_live_row(row,tid,topk,live_rows_ptr,ids,routing)) return;
  if constexpr (TransformLogits) {
    if(tid<experts) {
      const float logit=scores[row*experts+tid];
      scores[row*experts+tid]=Sigmoid?1.0f/(1.0f+expf(-logit)):sqrtf(logit>20.0f?logit:log1pf(expf(logit)));
    }
    __syncthreads();
  }
  const float* correction=image_mask && image_mask[row]?bias_vl:bias;
  float candidate=tid<experts?scores[row*experts+tid]+correction[tid]:-CUDART_INF_F;
  __shared__ float warp_value[16],selected[8];__shared__ uint32_t warp_index[16],winner_index;
  for(int rank=0;rank<topk;++rank) {
    float v=candidate;uint32_t i=tid<experts?uint32_t(tid):UINT32_MAX;
    warp_argmax_reduce(v,i);
    if(lane==0) {warp_value[warp]=v;warp_index[warp]=i;}
    __syncthreads();
    if(warp==0) {
      v=lane<16?warp_value[lane]:-CUDART_INF_F;i=lane<16?warp_index[lane]:UINT32_MAX;
      warp_argmax_reduce(v,i);
      if(lane==0) {winner_index=i;ids[row*topk+rank]=i;selected[rank]=scores[row*experts+i];}
    }
    __syncthreads();
    if(uint32_t(tid)==winner_index) candidate=-CUDART_INF_F;
  }
  __syncthreads();
  if(tid<topk) {
    float total=0;for(int j=0;j<topk;++j) total+=selected[j];
    routing[row*topk+tid]=(selected[tid]/(total+1e-20f))*scale;
  }
}
__global__ void select_hash_live_kernel(const float* logits,const int32_t* tid2eid,const uint32_t* tokens,
    uint32_t* ids,float* routing,int experts,int topk,float scale,const uint32_t* live_rows_ptr) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;
  if(inactive_live_row(row,tid,topk,live_rows_ptr,ids,routing)) return;
  __shared__ float selected[8];
  if(tid<topk) {
    const uint32_t id=uint32_t(tid2eid[uint64_t(tokens[row])*topk+tid]);
    const float logit=logits[row*experts+id];
    selected[tid]=sqrtf(logit>20.0f?logit:log1pf(expf(logit)));
    ids[row*topk+tid]=id;
  }
  __syncthreads();
  if(tid<topk) {
    float total=0;for(int j=0;j<topk;++j) total+=selected[j];
    routing[row*topk+tid]=(selected[tid]/(total+1e-20f))*scale;
  }
}
template<bool Sigmoid>
__global__ void __launch_bounds__(1024) select_wide_live_kernel(float* scores,const float* bias,const float* bias_vl,
    const uint8_t* image_mask,uint32_t* ids,float* routing,int experts,int topk,float scale,
    const uint32_t* live_rows_ptr) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  if(inactive_live_row(row,tid,topk,live_rows_ptr,ids,routing)) return;
  if(tid<experts) {
    const float logit=scores[row*experts+tid];
    scores[row*experts+tid]=Sigmoid?1.0f/(1.0f+expf(-logit)):sqrtf(logit>20.0f?logit:log1pf(expf(logit)));
  }
  __syncthreads();
  const float* correction=image_mask && image_mask[row]?bias_vl:bias;
  float candidate=tid<experts?scores[row*experts+tid]+correction[tid]:-CUDART_INF_F;
  __shared__ float warp_value[32],selected[16];__shared__ uint32_t warp_index[32],winner_index;
  uint32_t index=tid<experts?uint32_t(tid):UINT32_MAX;
  for(int rank=0;rank<topk;++rank) {
    float v=candidate;uint32_t i=index;
    warp_argmax_reduce(v,i);
    if(lane==0) {warp_value[warp]=v;warp_index[warp]=i;}
    __syncthreads();
    if(warp==0) {
      v=lane<32?warp_value[lane]:-CUDART_INF_F;i=lane<32?warp_index[lane]:UINT32_MAX;
      warp_argmax_reduce(v,i);
      if(lane==0) {winner_index=i;ids[row*topk+rank]=i;selected[rank]=scores[row*experts+i];}
    }
    __syncthreads();
    if(uint32_t(tid)==winner_index) {candidate=-CUDART_INF_F;index=UINT32_MAX;}
  }
  __syncthreads();
  if(tid<topk) {
    float total=0;for(int j=0;j<topk;++j) total+=selected[j];
    routing[row*topk+tid]=(selected[tid]/(total+1e-20f))*scale;
  }
}
__global__ void __launch_bounds__(512) softmax_select_live_kernel(const float* logits,uint32_t* ids,float* routing,
    int experts,int topk,float scale,int round_bf16,const uint32_t* live_rows_ptr) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  if(inactive_live_row(row,tid,topk,live_rows_ptr,ids,routing)) return;
  float logit=-CUDART_INF_F;
  if(tid<experts) {
    logit=logits[row*experts+tid];
    if(round_bf16) logit=__bfloat162float(__float2bfloat16_rn(logit));
  }
  __shared__ float warp_value[16],selected[kSoftmaxTopkMax],warp_sum[16];
  __shared__ uint32_t warp_index[16],winner_index;
  float candidate=logit;
  for(int rank=0;rank<topk;++rank) {
    float v=candidate;uint32_t i=tid<experts?uint32_t(tid):UINT32_MAX;
    warp_argmax_reduce(v,i);
    if(lane==0) {warp_value[warp]=v;warp_index[warp]=i;}
    __syncthreads();
    if(warp==0) {
      v=lane<16?warp_value[lane]:-CUDART_INF_F;i=lane<16?warp_index[lane]:UINT32_MAX;
      warp_argmax_reduce(v,i);
      if(lane==0) {winner_index=i;ids[row*topk+rank]=i;selected[rank]=v;}
    }
    __syncthreads();
    if(uint32_t(tid)==winner_index) candidate=-CUDART_INF_F;
  }
  const float top=selected[0];
  float e=tid<experts?expf(logit-top):0.0f;
  for(int offset=16;offset;offset>>=1) e+=__shfl_down_sync(0xffffffffu,e,offset);
  if(lane==0) warp_sum[warp]=e;
  __syncthreads();
  if(tid<topk) {
    float z=0;for(int w=0;w<16;++w) z+=warp_sum[w];
    float total=0;for(int j=0;j<topk;++j) total+=expf(selected[j]-top)/z;
    float weight=(expf(selected[tid]-top)/z)/total;
    if(round_bf16) weight=__bfloat162float(__float2bfloat16_rn(weight));
    routing[row*topk+tid]=weight*scale;
  }
}
// `select_ergo_kernel` for bucketed decode graphs: rows at or above
// `*live_rows_ptr` get ids = UINT32_MAX and routing = 0 before reading logits
// or bias. Live rows run the identical arithmetic, so their bits match.
__global__ void __launch_bounds__(512) select_ergo_live_kernel(float* scores,const float* bias,
    uint32_t* ids,float* routing,const uint32_t* live_rows_ptr) {
  constexpr int experts=256,topk=8;
  constexpr float scale=2.8284271247461903f;
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  if(inactive_live_row(row,tid,topk,live_rows_ptr,ids,routing)) return;
  if(tid<experts) {
    const float logit=scores[row*experts+tid];
    scores[row*experts+tid]=1.0f/(1.0f+expf(-logit));
  }
  __syncthreads();
  const float* correction=bias;
  float candidate=tid<experts?scores[row*experts+tid]+correction[tid]:-CUDART_INF_F;
  __shared__ float warp_value[16],selected[8];__shared__ uint32_t warp_index[16],winner_index;
  for(int rank=0;rank<topk;++rank) {
    float v=candidate;uint32_t i=tid<experts?uint32_t(tid):UINT32_MAX;
    warp_argmax_reduce(v,i);
    if(lane==0) {warp_value[warp]=v;warp_index[warp]=i;}
    __syncthreads();
    if(warp==0) {
      v=lane<16?warp_value[lane]:-CUDART_INF_F;i=lane<16?warp_index[lane]:UINT32_MAX;
      warp_argmax_reduce(v,i);
      if(lane==0) {winner_index=i;ids[row*topk+rank]=i;selected[rank]=scores[row*experts+i];}
    }
    __syncthreads();
    if(uint32_t(tid)==winner_index) candidate=-CUDART_INF_F;
  }
  __syncthreads();
  if(tid<topk) {
    // CUDA torch.topk(sorted=false) order, as in `select_ergo_kernel`.
    constexpr unsigned mask = 0xff;
    const uint32_t id = ids[row*8+tid];
    const float score = selected[tid];
    const float corrected = score + correction[id];
    const float kth = __shfl_sync(mask, corrected, 7);
    const bool tie = corrected == kth;
    unsigned slot = 0;
    for (int j=0; j<8; ++j) {
      const unsigned other_id = __shfl_sync(mask, id, j);
      const bool other_tie = __shfl_sync(mask, int(tie), j);
      slot += (tie && !other_tie) || (tie == other_tie && other_id < id);
    }
    __syncwarp(mask);
    selected[slot] = score;
    ids[row*8+slot] = id;
    __syncwarp(mask);
    float sum = selected[tid];
    for (int offset=4; offset>0; offset>>=1) sum += __shfl_down_sync(mask, sum, offset, 8);
    const float total = __shfl_sync(mask, sum, 0);
    const float weight = (score/(total+1e-20f))*scale;
    routing[row*8+slot] = __bfloat162float(__float2bfloat16_rn(weight));
  }
}
bool valid_live_router_buffers(const void* logits,const void* ids,const void* routing,
    int32_t rows,int32_t experts,int32_t topk,const uint32_t* live_rows_ptr) {
  if(!span(live_rows_ptr,4,4)) return false;
  const void* p[]={logits,ids,routing};
  const uint64_t n[]={uint64_t(rows)*experts*4,uint64_t(rows)*topk*4,uint64_t(rows)*topk*4};
  for(int i=0;i<3;++i) if(!span(p[i],n[i],4)) return false;
  for(int i=1;i<3;++i) for(int j=0;j<i;++j) if(!disjoint(p[i],n[i],p[j],n[j])) return false;
  return true;
}
}
extern "C" int32_t cuteafd_router_select_live(float* logits,const float* bias,const int32_t* tid2eid,
    const uint32_t* tokens,uint32_t* ids,float* routing,int32_t rows,int32_t experts,int32_t topk,
    float route_scale,int32_t sigmoid,const uint32_t* live_rows_ptr,void* stream) {
  if(!live_rows_ptr) {
    return cuteafd_router_select(logits,bias,tid2eid,tokens,ids,routing,rows,experts,topk,route_scale,sigmoid,stream);
  }
  if(rows<1 || rows>4096 || experts<1 || experts>1024 || topk<1 || topk>16 || topk>experts ||
      (tid2eid==nullptr)==(bias==nullptr) || (tid2eid && !tokens) ||
      !valid_live_router_buffers(logits,ids,routing,rows,experts,topk,live_rows_ptr))
    return cudaErrorInvalidValue;
  auto s=reinterpret_cast<cudaStream_t>(stream);
  if(tid2eid && (sigmoid || experts>512 || topk>8)) return cudaErrorInvalidValue;
  if(tid2eid) {
    select_hash_live_kernel<<<rows,32,0,s>>>(logits,tid2eid,tokens,ids,routing,experts,topk,route_scale,live_rows_ptr);
  } else if(experts>512 || topk>8) {
    if(sigmoid) {
      select_wide_live_kernel<true><<<rows,1024,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale,live_rows_ptr);
    } else {
      select_wide_live_kernel<false><<<rows,1024,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale,live_rows_ptr);
    }
  } else if(sigmoid) {
    select_fast_live_kernel<true,true><<<rows,512,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale,live_rows_ptr);
  } else {
    select_fast_live_kernel<true,false><<<rows,512,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale,live_rows_ptr);
  }
  return cudaGetLastError();
}
extern "C" int32_t cuteafd_router_select_softmax_live(const float* logits,uint32_t* ids,float* routing,
    int32_t rows,int32_t experts,int32_t topk,float route_scale,int32_t round_bf16,
    const uint32_t* live_rows_ptr,void* stream) {
  if(!live_rows_ptr) {
    return cuteafd_router_select_softmax(logits,ids,routing,rows,experts,topk,route_scale,round_bf16,stream);
  }
  if(rows<1 || rows>65536 || experts<1 || experts>512 || topk<1 || topk>kSoftmaxTopkMax || topk>experts ||
      !valid_live_router_buffers(logits,ids,routing,rows,experts,topk,live_rows_ptr))
    return cudaErrorInvalidValue;
  softmax_select_live_kernel<<<rows,512,0,reinterpret_cast<cudaStream_t>(stream)>>>(logits,ids,routing,experts,topk,
      route_scale,round_bf16,live_rows_ptr);
  return cudaGetLastError();
}
extern "C" int32_t cuteafd_ergo_router_select_live(float* logits,const float* bias,uint32_t* ids,
    float* weights,int32_t rows,const uint32_t* live_rows_ptr,void* stream) {
  if(!live_rows_ptr) return cuteafd_ergo_router_select(logits,bias,ids,weights,rows,stream);
  if(!bias || rows<=0 || rows>4096 || !valid_live_router_buffers(logits,ids,weights,rows,256,8,live_rows_ptr))
    return cudaErrorInvalidValue;
  select_ergo_live_kernel<<<rows,512,0,reinterpret_cast<cudaStream_t>(stream)>>>(logits,bias,ids,weights,live_rows_ptr);
  return cudaGetLastError();
}

namespace {
__global__ void split_routes_by_bitset_kernel(
    const uint32_t* __restrict__ route_ids,
    const uint64_t* __restrict__ resident_bitset,
    int32_t* __restrict__ rtx_ids,
    uint32_t* __restrict__ cold_masks,
    int32_t rows,
    int32_t topk,
    int32_t experts) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  uint32_t cold_mask = 0u;
  const int base = row * topk;
  for (int k = 0; k < topk; ++k) {
    const uint32_t eid = route_ids[base + k];
    const bool is_hot = (eid < static_cast<uint32_t>(experts)) &&
        (((resident_bitset[eid >> 6] >> (eid & 63u)) & 1ull) != 0ull);
    if (is_hot) {
      rtx_ids[base + k] = static_cast<int32_t>(eid);
    } else {
      rtx_ids[base + k] = -1;
      cold_mask |= (1u << k);
    }
  }
  cold_masks[row] = cold_mask;
}
}  // namespace

// Split `[rows, topk]` canonical route IDs against a `ceil(experts / 64)`-word
// residency bitset (#1520): hot resident routes copy into `rtx_ids` (cold -> -1),
// and per-row `cold_masks[row]` bit `k` is set iff slot `k` must run on Sparks.
extern "C" int32_t cuteafd_split_routes_by_bitset(
    const uint32_t* route_ids,
    const uint64_t* resident_bitset,
    int32_t* rtx_ids,
    uint32_t* cold_masks,
    int32_t rows,
    int32_t topk,
    int32_t experts,
    void* stream) {
  if (rows < 1 || rows > 4096 || topk < 1 || topk > 16 || experts < 1 || experts > 1024 ||
      topk > experts) {
    return cudaErrorInvalidValue;
  }
  const uint64_t route_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(topk) * 4ull;
  const uint64_t bitset_bytes = static_cast<uint64_t>((experts + 63) / 64) * 8ull;
  const uint64_t mask_bytes = static_cast<uint64_t>(rows) * 4ull;
  if (!span(route_ids, route_bytes, 4) || !span(resident_bitset, bitset_bytes, 8) ||
      !span(rtx_ids, route_bytes, 4) || !span(cold_masks, mask_bytes, 4)) {
    return cudaErrorInvalidValue;
  }
  if (!disjoint(rtx_ids, route_bytes, cold_masks, mask_bytes) ||
      !disjoint(rtx_ids, route_bytes, route_ids, route_bytes) ||
      !disjoint(rtx_ids, route_bytes, resident_bitset, bitset_bytes) ||
      !disjoint(cold_masks, mask_bytes, route_ids, route_bytes) ||
      !disjoint(cold_masks, mask_bytes, resident_bitset, bitset_bytes)) {
    return cudaErrorInvalidValue;
  }
  constexpr int kBlock = 64;
  const int grid = (rows + kBlock - 1) / kBlock;
  split_routes_by_bitset_kernel<<<grid, kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      route_ids, resident_bitset, rtx_ids, cold_masks, rows, topk, experts);
  return cudaGetLastError();
}

namespace {
__global__ void expert_slots_kernel(const int32_t* logical, const int32_t* map,
    int32_t* physical, uint32_t* error, int pairs, int experts, int slots) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pairs) return;
  const int e = logical[i];
  const int slot = (unsigned(e) < unsigned(experts)) ? map[e] : -1;
  const bool resident = unsigned(slot) < unsigned(slots);
  // A missing *selected* expert is a broken epoch, never a successful zero contribution.
  if (!resident && e != -1) atomicOr(error, 1u);
  physical[i] = resident ? slot : -1;
}
}

extern "C" int32_t cuteafd_expert_slots(const int32_t* logical, const int32_t* map,
    int32_t* physical, uint32_t* error, int32_t rows, int32_t topk, int32_t experts,
    int32_t slots, void* stream) {
  if (rows < 1 || rows > 65536 || topk < 1 || topk > 16 || topk > experts ||
      experts > 1024 || slots < 1 || slots > experts) return cudaErrorInvalidValue;
  const int pairs = rows * topk;
  const uint64_t routes = 4ull * pairs, table = 4ull * experts;
  if (!span(logical, routes, 4) || !span(map, table, 4) || !span(physical, routes, 4) ||
      !span(error, 4, 4) || !disjoint(logical, routes, physical, routes) ||
      !disjoint(map, table, physical, routes) || !disjoint(error, 4, logical, routes) ||
      !disjoint(error, 4, map, table) || !disjoint(error, 4, physical, routes))
    return cudaErrorInvalidValue;
  constexpr int threads = 128;
  expert_slots_kernel<<<(pairs + threads - 1) / threads, threads, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(logical, map, physical, error, pairs, experts, slots);
  return cudaGetLastError();
}
