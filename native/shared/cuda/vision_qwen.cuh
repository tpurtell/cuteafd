// Qwen's BF16 tower arithmetic; the legacy MiMo path is deliberately separate.
// Ling shares the ViT through the per-patch merger LayerNorm. Its external
// linear_proj uses exact GELU like Qwen's merger, with a narrower hidden layer.
constexpr uint32_t LING_STILL = 8;
constexpr uint32_t LING33_POSITION = 1;   // geometry_reserved bit 0 on Ling only
constexpr uint32_t LING33_FITQ2_FQ6 = 2;  // geometry_reserved bit 1: native #1405 packed fq6 GEMMs
enum class PositionMode { Qwen, Ling32, Ling33 };
bool qwen_style(const cuteafd_vision_spec& s) {
  return s.abi_version==2 && (s.reserved==2 || s.reserved==LING_STILL);
}
bool ling33_has_fq6(const cuteafd_vision_spec& s) {
  return s.abi_version==2 && s.reserved==LING_STILL &&
         (s.geometry_reserved & LING33_POSITION)!=0 && (s.geometry_reserved & LING33_FITQ2_FQ6)!=0;
}
bool ling33_fq6_bit(const cuteafd_vision_spec& s, int idx) {
  if(!ling33_has_fq6(s) || idx<0 || idx>=110)return false;
  const uint64_t word = idx<64 ? s.merger_extra[0] : s.merger_extra[1];
  return ((word >> (idx<64 ? idx : idx-64)) & 1ULL)!=0;
}
size_t ling33_fq6_scratch_bytes(size_t max_tokens) {
  const size_t block_rows = std::min(max_tokens * 4, size_t(CHUNK));
  const size_t proj_rows = std::min(max_tokens, size_t(CHUNK));
  size_t peak = 0;
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(block_rows, 1152, 3456));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(block_rows, 1152, 1152));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(block_rows, 1152, 4304));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(block_rows, 4304, 1152));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(proj_rows, 4608, 4096));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(proj_rows, 4096, 4096));
  return peak;
}
int projector_hidden(const cuteafd_vision_spec& s) {
  return s.reserved==LING_STILL ? 4096 : 4608;
}
bool valid_qwen(const cuteafd_vision_spec& s) {
  const bool output_ok=s.reserved==LING_STILL ? s.output_width==4096 :
      (s.output_width==2560 || s.output_width==2048);
  const bool geom_ok=s.geometry_reserved==0 || (s.reserved==LING_STILL &&
      (s.geometry_reserved==LING33_POSITION || s.geometry_reserved==(LING33_POSITION|LING33_FITQ2_FQ6)));
  if(!qwen_style(s) || !output_ok || s.max_tokens==0 || s.max_tokens>4096 ||
     s.hidden!=1152 || s.depth!=27 || s.heads!=16 || s.kv_heads!=16 || s.head_dim!=72 ||
     s.intermediate!=4304 || s.patch_size!=16 || s.merger_width!=4608 ||
     s.norm_eps!=1e-6f || !geom_ok ||
     !s.weight_bytes || s.weight_bytes>(2ULL<<30)) return false;
  if(ling33_has_fq6(s)) {
    if((s.merger_extra[1] >> 46)!=0 || (s.merger_extra[0] | s.merger_extra[1])==0)return false;
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
    if(!cuteafd_vision_attention_has_entry(72, 0, "fitq2_ling33"))return false;
#else
    return false;
#endif
  }
  const uint64_t offsets[]={s.patch,s.patch_bias,s.pos_embed,s.merger_norm,s.merger_norm_bias,
    s.merger_fc1,s.merger_fc1_bias,s.merger_fc2,s.merger_fc2_bias,s.inv_freq};
  const size_t mid=projector_hidden(s);
  const size_t fc1_bytes=ling33_fq6_bit(s,108)?fq6_vision_region_bytes(4608,mid):mid*4608*2;
  const size_t fc2_bytes=ling33_fq6_bit(s,109)?fq6_vision_region_bytes(mid,s.output_width):size_t(s.output_width)*mid*2;
  const size_t bytes[]={1152ULL*1536*2,1152*4,2304ULL*1152*2,1152*4,1152*4,
    fc1_bytes,mid*4,fc2_bytes,size_t(s.output_width)*4,18*4};
  for(int i=0;i<10;++i)if(!extent(s,offsets[i],bytes[i]))return false;
  for(int i=0;i<27;++i) {
    const auto& b=s.blocks[i];
    const uint64_t off[]={b.qkv,b.qkv_bias,b.proj,b.proj_bias,b.gate_up,b.gate_up_bias,
      b.down,b.down_bias,b.norm1,b.norm2,s.norm1_bias[i],s.norm2_bias[i]};
    const size_t len[]={
      ling33_fq6_bit(s,4*i+0)?fq6_vision_region_bytes(1152,3456):3456ULL*1152*2,3456*4,
      ling33_fq6_bit(s,4*i+1)?fq6_vision_region_bytes(1152,1152):1152ULL*1152*2,1152*4,
      ling33_fq6_bit(s,4*i+2)?fq6_vision_region_bytes(1152,4304):4304ULL*1152*2,4304*4,
      ling33_fq6_bit(s,4*i+3)?fq6_vision_region_bytes(4304,1152):1152ULL*4304*2,1152*4,
      1152*4,1152*4,1152*4,1152*4};
    for(int j=0;j<12;++j)if(!extent(s,off[j],len[j]))return false;
    if(b.window || b.column_order || b.key0_bias!=UINT64_MAX)return false;
  }
  return true;
}
size_t scratch_qwen(Owner* o) {
  const size_t max_tokens=o->spec.max_tokens,output_width=o->spec.output_width;
  const size_t mid=projector_hidden(o->spec);
  size_t cursor=0,n=max_tokens*4;
  auto take=[&](auto& ptr,size_t bytes) {
    using P=typename std::remove_reference<decltype(ptr)>::type;
    ptr=o->arena?reinterpret_cast<P>(o->arena+cursor):nullptr;
    cursor+=aligned(bytes);
  };
  o->xt_bytes=n*1152*sizeof(float);
  take(o->x,n*1152*4);take(o->xt,o->xt_bytes);take(o->norm,n*1152*2);
  take(o->patches,n*1536*2);take(o->q,n*1152*2);take(o->k,n*1152*2);
  take(o->v,n*1152*2);take(o->attn,n*1152*2);take(o->output,max_tokens*output_width*2);
  take(o->qkv,CHUNK*3456ULL*4);take(o->proj,CHUNK*1152ULL*4);take(o->gu,CHUNK*4304ULL*4);
  take(o->mlp,CHUNK*4304ULL*2);take(o->fc1,CHUNK*mid*4);take(o->gelu,CHUNK*mid*2);
  take(o->fc2,CHUNK*output_width*4ULL);take(o->rgb,n*16*16*3);take(o->lut,3*256*4);
  take(o->hw_row,n*2*4);take(o->pos_indices,n*4*4);take(o->pos_weights,n*4*4);
  // AOT strides are capacity-based, even when the admission cap is smaller.
  take(o->lse,16384*16*4);take(o->cu_seqlens,2*4);
  if(ling33_has_fq6(o->spec))take(o->fitq2_scratch,ling33_fq6_scratch_bytes(max_tokens));
  take(o->workspace,BLAS_BYTES);
  return cursor;
}
int qwen_linear(Owner* o,const uint16_t* x,uint64_t offset,int rows,int n,int k,
                float* y,int bit,const char* prog) {
  if(!ling33_fq6_bit(o->spec,bit))return gemm(o,x,offset,rows,n,k,y);
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  return cuteafd_vision_fitq2_fq6_launch(o->attention,prog,const_cast<uint16_t*>(x),
    o->weights+offset+fq6_vision_suh_offset(k,n),o->weights+offset,
    o->fitq2_scratch,y,rows,o->stream);
#else
  return cudaErrorNotSupported;
#endif
}
__device__ float from_bf16(uint16_t x) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&x));
}
__device__ float round_bf16(float x) { return from_bf16(bf16_bits(x)); }
// Ling-3.3 dc830a57 fast_pos_embed_interpolate uses torch.linspace and
// constructs the other three weights by subtraction from the last corner.
__host__ __device__ inline float ling33_coordinate(int i,int n) {
#ifdef __CUDA_ARCH__
  float step=__fdiv_rn(47.f,float(n-1));
#else
  float step=47.f/float(n-1);
#endif
  return i<n/2 ? i*step : fmaf(float(i+1-n),step,47.f);
}
__host__ __device__ inline void ling33_weights(float dy,float dx,float* weights) {
#ifdef __CUDA_ARCH__
  float w11=__fmul_rn(dy,dx);  // materialized before subtraction
#else
  float w11=dy*dx;
#endif
  weights[3]=w11;
  weights[2]=dy-w11;
  weights[1]=dx-w11;
  weights[0]=(1.f-dy)-weights[1];
}
__global__ void qwen_grid(int32_t* hw,int32_t* indices,float* weights,int gh,int gw,bool ling33) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=gh*gw)return;
  int unit=p/4,r=p%4,y=(unit/(gw/2))*2+r/2,x=(unit%(gw/2))*2+r%2;
  hw[p*2]=y;hw[p*2+1]=x;
  float sy=ling33 ? ling33_coordinate(y,gh) : __fdiv_rn(float(y)*47.f,float(gh-1));
  float sx=ling33 ? ling33_coordinate(x,gw) : __fdiv_rn(float(x)*47.f,float(gw-1));
  int fy=int(floorf(sy)),fx=int(floorf(sx));
  if(ling33)ling33_weights(sy-fy,sx-fx,weights+p*4);
  for(int j=0;j<4;++j) {
    int dy=j/2,dx=j%2;
    indices[p*4+j]=min(47,fy+dy)*48+min(47,fx+dx);
    if(!ling33)weights[p*4+j]=fmaxf(0.f,1.f-fabsf(sy-float(fy)-float(dy)))*
      fmaxf(0.f,1.f-fabsf(sx-float(fx)-float(dx)));
  }
}
// Ling-3.2 fast_pos_embed_interpolate casts coefficients to the table dtype,
// rounds each product, then adds the four corners left to right without FMA.
__host__ __device__ inline __nv_bfloat16 ling_position_tap(
    __nv_bfloat16 sum, __nv_bfloat16 value, float weight) {
  return __hadd_rn(sum, __hmul_rn(value, __float2bfloat16_rn(weight)));
}
// Ling-3.3 uses embeds *= weights followed by embeds.sum(dim=0).
// BF16 products accumulate in FP32 and round just once at the end.
__host__ __device__ inline float ling33_position_tap(float sum,__nv_bfloat16 value,float weight) {
  return sum+__bfloat162float(__hmul_rn(value,__float2bfloat16_rn(weight)));
}
__global__ void qwen_patch_position(float* x,const float* bias,const uint16_t* table,
  const int32_t* indices,const float* weights,size_t count,PositionMode mode=PositionMode::Qwen) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x) {
    int p=i/1152,c=i%1152;
    float pos=0.f;
    if(mode==PositionMode::Ling33) {
      for(int j=0;j<4;++j) {
        const auto value=__ushort_as_bfloat16(table[size_t(indices[p*4+j])*1152+c]);
        pos=ling33_position_tap(pos,value,weights[p*4+j]);
      }
    } else if(mode==PositionMode::Ling32) {
      auto sum=__float2bfloat16_rn(0.f);
      for(int j=0;j<4;++j) {
        const auto value=__ushort_as_bfloat16(table[size_t(indices[p*4+j])*1152+c]);
        sum=ling_position_tap(sum,value,weights[p*4+j]);
      }
      pos=__bfloat162float(sum);
    } else {
      for(int j=0;j<4;++j)pos+=from_bf16(table[size_t(indices[p*4+j])*1152+c])*weights[p*4+j];
    }
    x[i]=round_bf16(round_bf16(x[i]+bias[c])+round_bf16(pos));
  }
}
__global__ void qwen_rope(const float* qkv,const float* bias,const int32_t* hw,
  const float* inv,int row0,uint16_t* q,uint16_t* k,uint16_t* v,int rows) {
  int row=blockIdx.x;if(row>=rows)return;
  int global=row0+row;
  for(int i=threadIdx.x;i<1152;i+=blockDim.x) {
    int d=i%72,pair=d%36;
    float angle=float(hw[global*2+pair/18])*inv[pair%18];
    float co=cosf(angle),si=sinf(angle);
    int other=i+(d<36?36:-36);float sign=d<36?-1.f:1.f;
    const float* src=qkv+size_t(row)*3456;
    // Linear+bias is rounded before the official FP32 rotary multiply/add.
    q[size_t(global)*1152+i]=bf16_bits(round_bf16(src[i]+bias[i])*co+
      sign*round_bf16(src[other]+bias[other])*si);
    k[size_t(global)*1152+i]=bf16_bits(round_bf16(src[1152+i]+bias[1152+i])*co+
      sign*round_bf16(src[1152+other]+bias[1152+other])*si);
    v[size_t(global)*1152+i]=bf16_bits(src[2304+i]+bias[2304+i]);
  }
}
__global__ void qwen_residual(float* x,const float* y,const float* bias,size_t count) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x)
    x[i]=round_bf16(x[i]+round_bf16(y[i]+bias[i%1152]));
}
__global__ void qwen_biased_gelu(const float* x,const float* bias,uint16_t* out,size_t count,int width,bool tanh_mode) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x) {
    float a=round_bf16(x[i]+bias[i%width]);
    float y=tanh_mode ? 0.5f*a*(1.f+tanhf(0.7978845608028654f*(a+0.044715f*a*a*a))) :
      0.5f*a*(1.f+erff(a*0.7071067811865475f));
    out[i]=bf16_bits(y);
  }
}
__global__ void qwen_biased_cast(const float* x,const float* bias,uint16_t* y,size_t count,int width) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x)
    y[i]=bf16_bits(x[i]+bias[i%width]);
}
__global__ void qwen_cast_float(const uint16_t* x,float* y,size_t count) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x)
    y[i]=from_bf16(x[i]);
}
int encode_qwen(Owner* o,const uint8_t* rgb,uint64_t rgb_bytes,const float* lut,int gh,int gw,
  uint16_t* output,uint64_t output_bytes,cuteafd_vision_observer cb,void* ctx,bool paired=false) {
  const auto& s=o->spec;int64_t count=int64_t(gh)*gw;
  const int width=s.output_width,mid=projector_hidden(s);
  if(!o->uploaded || gh<2 || gw<2 || gh%2 || gw%2 || count>int64_t(s.max_tokens)*4 ||
     (paired && rgb_bytes>o->xt_bytes) ||
     rgb_bytes!=uint64_t(count)*16*16*3*(paired?2:1) || output_bytes!=uint64_t(count/4)*width*2)return cudaErrorInvalidValue;
  int e=device_ok(o);if(e)return e;
  int n=int(count),units=n/4;auto stream=o->stream;
#define Q_RUN(expr) do { int rc=int(expr);if(rc)return drain(o,rc); } while(0)
#define Q_LAUNCH(expr) do { expr;Q_RUN(cudaGetLastError()); } while(0)
  // xt is only live for the post-merger observer, later on this same stream.
  // Reuse it for the two source frames without changing still admission.
  static_assert(2*16*16*3<=1152*sizeof(float));
  auto* input=paired?reinterpret_cast<uint8_t*>(o->xt):o->rgb;
  Q_RUN(cudaMemcpyAsync(input,rgb,rgb_bytes,cudaMemcpyHostToDevice,stream));
  Q_RUN(cudaMemcpyAsync(o->lut,lut,768*4,cudaMemcpyHostToDevice,stream));
  const PositionMode mode=s.reserved!=LING_STILL ? PositionMode::Qwen :
      (s.geometry_reserved & LING33_POSITION)!=0 ? PositionMode::Ling33 : PositionMode::Ling32;
  Q_LAUNCH((qwen_grid<<<(n+255)/256,256,0,stream>>>(o->hw_row,o->pos_indices,o->pos_weights,gh,gw,mode==PositionMode::Ling33)));
  const int blocks=(n*PATCH+255)/256;
  if(paired) {
    Q_LAUNCH((rgb_patches<true><<<blocks,256,0,stream>>>(input,o->lut,o->patches,gh,gw)));
  } else {
    Q_LAUNCH((rgb_patches<<<blocks,256,0,stream>>>(input,o->lut,o->patches,gh,gw)));
  }
  for(int r=0;r<n;r+=CHUNK)Q_RUN(gemm(o,o->patches+size_t(r)*1536,s.patch,std::min(CHUNK,n-r),1152,1536,o->x+size_t(r)*1152));
  auto w=[&](uint64_t off){return reinterpret_cast<const float*>(o->weights+off);};
  Q_LAUNCH((qwen_patch_position<<<grid_for(long(n)*1152),256,0,stream>>>(o->x,w(s.patch_bias),
    reinterpret_cast<const uint16_t*>(o->weights+s.pos_embed),o->pos_indices,o->pos_weights,size_t(n)*1152,mode)));
  Q_RUN(observe(o,cb,ctx,0,o->x,n,1152,false));
  for(int i=0;i<27;++i) {
    const auto& b=s.blocks[i];
    Q_LAUNCH((layernorm_bf16_kernel<<<n,256,0,stream>>>(o->x,w(b.norm1),w(s.norm1_bias[i]),o->norm,1152,1e-6f)));
    for(int r=0;r<n;r+=CHUNK) {
      int rows=std::min(CHUNK,n-r);
      Q_RUN(qwen_linear(o,o->norm+size_t(r)*1152,b.qkv,rows,3456,1152,o->qkv,4*i+0,
        "vision_fitq2_fq6_vision_k1152_n3456_r128_a8_f32_nobias"));
      Q_LAUNCH((qwen_rope<<<rows,256,0,stream>>>(o->qkv,w(b.qkv_bias),o->hw_row,w(s.inv_freq),r,o->q,o->k,o->v,rows)));
    }
    Q_RUN(mha_attention(o,n));
    for(int r=0;r<n;r+=CHUNK) {
      int rows=std::min(CHUNK,n-r);
      Q_RUN(qwen_linear(o,o->attn+size_t(r)*1152,b.proj,rows,1152,1152,o->proj,4*i+1,
        "vision_fitq2_fq6_vision_k1152_n1152_r128_a8_f32_nobias"));
      Q_LAUNCH((qwen_residual<<<grid_for(long(rows)*1152),256,0,stream>>>(o->x+size_t(r)*1152,o->proj,w(b.proj_bias),size_t(rows)*1152)));
    }
    Q_LAUNCH((layernorm_bf16_kernel<<<n,256,0,stream>>>(o->x,w(b.norm2),w(s.norm2_bias[i]),o->norm,1152,1e-6f)));
    for(int r=0;r<n;r+=CHUNK) {
      int rows=std::min(CHUNK,n-r);
      Q_RUN(qwen_linear(o,o->norm+size_t(r)*1152,b.gate_up,rows,4304,1152,o->gu,4*i+2,
        "vision_fitq2_fq6_vision_k1152_n4304_r128_a8_f32_nobias"));
      Q_LAUNCH((qwen_biased_gelu<<<grid_for(long(rows)*4304),256,0,stream>>>(o->gu,w(b.gate_up_bias),o->mlp,size_t(rows)*4304,4304,true)));
      Q_RUN(qwen_linear(o,o->mlp,b.down,rows,1152,4304,o->proj,4*i+3,
        "vision_fitq2_fq6_vision_k4304_n1152_r16_a8_f32_nobias"));
      Q_LAUNCH((qwen_residual<<<grid_for(long(rows)*1152),256,0,stream>>>(o->x+size_t(r)*1152,o->proj,w(b.down_bias),size_t(rows)*1152)));
    }
    if((i+1)%4==0 || i==26)Q_RUN(observe(o,cb,ctx,i+1,o->x,n,1152,false));
  }
  Q_LAUNCH((layernorm_bf16_kernel<<<n,256,0,stream>>>(o->x,w(s.merger_norm),w(s.merger_norm_bias),o->norm,1152,1e-6f)));
  if(cb) {
    Q_LAUNCH((qwen_cast_float<<<grid_for(long(n)*1152),256,0,stream>>>(o->norm,o->xt,size_t(n)*1152)));
    Q_RUN(observe(o,cb,ctx,29,o->xt,n,1152,false));
  }
  for(int u=0;u<units;u+=CHUNK) {
    int rows=std::min(CHUNK,units-u);
    Q_RUN(qwen_linear(o,o->norm+size_t(u)*4608,s.merger_fc1,rows,mid,4608,o->fc1,108,
      "vision_fitq2_fq6_vision_k4608_n4096_r128_a8_f32_nobias"));
    Q_LAUNCH((qwen_biased_gelu<<<grid_for(long(rows)*mid),256,0,stream>>>(o->fc1,w(s.merger_fc1_bias),o->gelu,size_t(rows)*mid,mid,false)));
    Q_RUN(qwen_linear(o,o->gelu,s.merger_fc2,rows,width,mid,o->fc2,109,
      "vision_fitq2_fq6_vision_k4096_n4096_r128_a8_f32_nobias"));
    Q_LAUNCH((qwen_biased_cast<<<grid_for(long(rows)*width),256,0,stream>>>(o->fc2,w(s.merger_fc2_bias),o->output+size_t(u)*width,size_t(rows)*width,width)));
  }
  Q_RUN(observe(o,cb,ctx,30,o->output,units,width,false));
  Q_RUN(cudaMemcpyAsync(output,o->output,output_bytes,cudaMemcpyDeviceToHost,stream));
  Q_RUN(cudaStreamSynchronize(stream));++o->ledger.encodes;
#undef Q_LAUNCH
#undef Q_RUN
  return 0;
}
