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
template<bool TransformLogits = false,bool Sigmoid = false,bool LiveGuard = false>
__global__ void __launch_bounds__(512) select_fast_kernel(float* scores,const float* bias,const float* bias_vl,
    const uint8_t* image_mask,uint32_t* ids,float* routing,int experts,int topk,float scale=1.5f,
    const uint32_t* live_rows_ptr=nullptr) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  if constexpr (LiveGuard) {
    if(live_rows_ptr && row>=*live_rows_ptr) {
      if(tid<topk) {ids[row*topk+tid]=UINT32_MAX;routing[row*topk+tid]=0.0f;}
      return;
    }
  }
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
template<bool LiveGuard = false>
__global__ void select_hash_kernel(const float* logits,const int32_t* tid2eid,const uint32_t* tokens,
    uint32_t* ids,float* routing,int experts,int topk,float scale,const uint32_t* live_rows_ptr=nullptr) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;
  if constexpr (LiveGuard) {
    if(live_rows_ptr && row>=*live_rows_ptr) {
      if(tid<topk) {ids[row*topk+tid]=UINT32_MAX;routing[row*topk+tid]=0.0f;}
      return;
    }
  }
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
template<bool LiveGuard = false>
__global__ void __launch_bounds__(512) softmax_select_kernel(const float* logits,uint32_t* ids,float* routing,
    int experts,int topk,float scale,int round_bf16,const uint32_t* live_rows_ptr=nullptr) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  if constexpr (LiveGuard) {
    if(live_rows_ptr && row>=*live_rows_ptr) {
      if(tid<topk) {ids[row*topk+tid]=UINT32_MAX;routing[row*topk+tid]=0.0f;}
      return;
    }
  }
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
template<bool Sigmoid,bool LiveGuard = false>
__global__ void __launch_bounds__(1024) select_wide_kernel(float* scores,const float* bias,const float* bias_vl,
    const uint8_t* image_mask,uint32_t* ids,float* routing,int experts,int topk,float scale,
    const uint32_t* live_rows_ptr=nullptr) {
  const uint64_t row=blockIdx.x;const int tid=threadIdx.x;const int lane=tid&31,warp=tid>>5;
  if constexpr (LiveGuard) {
    if(live_rows_ptr && row>=*live_rows_ptr) {
      if(tid<topk) {ids[row*topk+tid]=UINT32_MAX;routing[row*topk+tid]=0.0f;}
      return;
    }
  }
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
extern "C" int32_t cuteafd_router_select_live(float* logits,const float* bias,const int32_t* tid2eid,
    const uint32_t* tokens,uint32_t* ids,float* routing,int32_t rows,int32_t experts,int32_t topk,
    float route_scale,int32_t sigmoid,const uint32_t* live_rows_ptr,void* stream) {
  if(!live_rows_ptr) {
    return cuteafd_router_select(logits,bias,tid2eid,tokens,ids,routing,rows,experts,topk,route_scale,sigmoid,stream);
  }
  if(rows<1 || rows>4096 || experts<1 || experts>1024 || topk<1 || topk>16 || topk>experts ||
      (tid2eid==nullptr)==(bias==nullptr) || (tid2eid && !tokens) || !span(live_rows_ptr,4,4))
    return cudaErrorInvalidValue;
  const void* p[]={logits,ids,routing};
  const uint64_t n[]={uint64_t(rows)*experts*4,uint64_t(rows)*topk*4,uint64_t(rows)*topk*4};
  for(int i=0;i<3;++i) if(!span(p[i],n[i],4)) return cudaErrorInvalidValue;
  for(int i=1;i<3;++i) for(int j=0;j<i;++j) if(!disjoint(p[i],n[i],p[j],n[j])) return cudaErrorInvalidValue;
  auto s=reinterpret_cast<cudaStream_t>(stream);
  if(tid2eid && (sigmoid || experts>512 || topk>8)) return cudaErrorInvalidValue;
  if(tid2eid) {
    select_hash_kernel<true><<<rows,32,0,s>>>(logits,tid2eid,tokens,ids,routing,experts,topk,route_scale,live_rows_ptr);
  } else if(experts>512 || topk>8) {
    if(sigmoid) {
      select_wide_kernel<true,true><<<rows,1024,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale,live_rows_ptr);
    } else {
      select_wide_kernel<false,true><<<rows,1024,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale,live_rows_ptr);
    }
  } else if(sigmoid) {
    select_fast_kernel<true,true,true><<<rows,512,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale,live_rows_ptr);
  } else {
    select_fast_kernel<true,false,true><<<rows,512,0,s>>>(logits,bias,bias,nullptr,ids,routing,experts,topk,route_scale,live_rows_ptr);
  }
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
extern "C" int32_t cuteafd_router_select_softmax_live(const float* logits,uint32_t* ids,float* routing,
    int32_t rows,int32_t experts,int32_t topk,float route_scale,int32_t round_bf16,
    const uint32_t* live_rows_ptr,void* stream) {
  if(!live_rows_ptr) {
    return cuteafd_router_select_softmax(logits,ids,routing,rows,experts,topk,route_scale,round_bf16,stream);
  }
  if(rows<1 || rows>65536 || experts<1 || experts>512 || topk<1 || topk>kSoftmaxTopkMax || topk>experts ||
      !span(live_rows_ptr,4,4))
    return cudaErrorInvalidValue;
  const void* p[]={logits,ids,routing};
  const uint64_t n[]={uint64_t(rows)*experts*4,uint64_t(rows)*topk*4,uint64_t(rows)*topk*4};
  for(int i=0;i<3;++i) if(!span(p[i],n[i],4)) return cudaErrorInvalidValue;
  for(int i=1;i<3;++i) for(int j=0;j<i;++j) if(!disjoint(p[i],n[i],p[j],n[j])) return cudaErrorInvalidValue;
  softmax_select_kernel<true><<<rows,512,0,reinterpret_cast<cudaStream_t>(stream)>>>(logits,ids,routing,experts,topk,
      route_scale,round_bf16,live_rows_ptr);
  return cudaGetLastError();
}
