// The official BF16 towers of GLM 5.3 Flash and GLM-5.4: the same 24 blocks, with a
// merger as wide as the LM (4096 / 6144) and SwiGLU clamped / not clamped.
// Included after the shared Owner/toolkit.
// Coordinates are merge-block order; downsample gathers channel,kh,kw order.
constexpr int GLM_HIDDEN=1024, GLM_HEADS=16, GLM_INTER=4096;
constexpr int GLM_PATCH=1176, GLM_CONV=4*GLM_HIDDEN, GLM_MERGER_INTER=10240;
constexpr int GLM_MERGER_CHUNK=1024;
constexpr uint32_t GLM_UNCLAMPED_SWIGLU=1;  // geometry_reserved bit 0
constexpr uint32_t GLM_FITQ2_FQ6=2;         // geometry_reserved bit 1: native #1405 packed fq6 GEMMs
// GLM-5.4 admits 8000 tokens. Its attention takes the row count at launch; Flash
// keeps the program compiled for 16384 patches.
// Keep in sync with VisionSpec::is_glm54 in cuteafd-ffi.
bool glm54(const cuteafd_vision_spec& s) {
  return s.abi_version==2 && s.reserved==3 && s.patch_size==14 &&
         s.merger_width==6144 && s.output_width==6144 &&
         (s.geometry_reserved & ~GLM_FITQ2_FQ6)==GLM_UNCLAMPED_SWIGLU;
}
bool glm54_has_fq6(const cuteafd_vision_spec& s) {
  return glm54(s) && (s.geometry_reserved & GLM_FITQ2_FQ6)!=0;
}
bool glm54_fq6_bit(const cuteafd_vision_spec& s, int idx) {
  if(!glm54_has_fq6(s) || idx<0 || idx>=124)return false;
  const uint64_t word = idx<64 ? s.merger_extra[5] : s.merger_extra[7];
  return ((word >> (idx<64 ? idx : idx-64)) & 1ULL)!=0;
}
size_t glm54_fq6_scratch_bytes(size_t max_tokens) {
  const size_t block_rows = std::min(max_tokens * 4, size_t(CHUNK));
  const size_t merger_rows = std::min(max_tokens, size_t(GLM_MERGER_CHUNK));
  size_t peak = 0;
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(block_rows, 1024, 3072));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(block_rows, 1024, 1024));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(block_rows, 1024, 4096));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(block_rows, 4096, 1024));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(merger_rows, 6144, 6144));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(merger_rows, 6144, 10240));
  peak = std::max(peak, fq6_vision_scratch_bytes_a8(merger_rows, 10240, 6144));
  return peak;
}

size_t scratch_glm(Owner* o, size_t max_tokens, int output_width) {
  size_t cursor=0,n=max_tokens*4;
  auto take=[&](auto& ptr,size_t bytes) {
    using P=typename std::remove_reference<decltype(ptr)>::type;
    ptr=o->arena ? reinterpret_cast<P>(o->arena+cursor) : nullptr;
    cursor+=aligned(bytes);
  };
  const bool large=glm54(o->spec);
  take(o->x,n*GLM_HIDDEN*4);
  if(large)o->xt=o->x;  // observer only, after the last read of x
  else take(o->xt,n*GLM_HIDDEN*4);
  take(o->norm,n*GLM_HIDDEN*2);
  take(o->patches,n*GLM_PATCH*2);
  take(o->q,n*GLM_HIDDEN*2);take(o->k,n*GLM_HIDDEN*2);take(o->v,n*GLM_HIDDEN*2);
  take(o->attn,n*GLM_HIDDEN*2);take(o->output,max_tokens*output_width*2);
  take(o->qkv,CHUNK*GLM_HIDDEN*3*4);take(o->proj,CHUNK*GLM_HIDDEN*4);
  take(o->gu,std::max(CHUNK*2*GLM_INTER,GLM_MERGER_CHUNK*2*GLM_MERGER_INTER)*4);
  take(o->mlp,std::max(CHUNK*GLM_INTER,GLM_MERGER_CHUNK*GLM_MERGER_INTER)*2);
  // The merger runs in GLM_MERGER_CHUNK rows; Flash's admitted planes hold CHUNK.
  const size_t merger_rows=large?GLM_MERGER_CHUNK:CHUNK,merged=o->spec.merger_width;
  take(o->fc1,merger_rows*merged*4);take(o->gelu,merger_rows*merged*2);
  take(o->fc2,merger_rows*output_width*4);
  take(o->rgb,n*14*14*3);take(o->lut,3*256*4);
  take(o->hw_row,n*2*4);take(o->hw_col,n*2*4);take(o->col,max_tokens*4);take(o->inverse,max_tokens*4);
  // LSE strides: live rows for GLM-5.4, else fixed at the program's 16K patch capacity.
  take(o->lse,(large?n:size_t(16384))*GLM_HEADS*4);take(o->cu_seqlens,2*4);
  if(glm54_has_fq6(o->spec))take(o->fitq2_scratch,glm54_fq6_scratch_bytes(max_tokens));
  take(o->workspace,BLAS_BYTES);return cursor;
}

bool valid_glm(const cuteafd_vision_spec& s) {
  if(s.abi_version!=2 || s.reserved!=3 || !s.max_tokens ||
     s.hidden!=1024 || s.depth!=24 || s.heads!=16 || s.kv_heads!=16 || s.head_dim!=64 ||
     s.intermediate!=4096 || s.patch_size!=14 || s.output_width!=s.merger_width ||
     s.norm_eps!=1e-5f || !s.weight_bytes || s.weight_bytes>(2ULL<<30))return false;
  if(glm54(s) ? s.max_tokens>8000
              : s.merger_width!=4096 || s.geometry_reserved || s.max_tokens>4096)return false;
  if(glm54_has_fq6(s)) {
    if((s.merger_extra[7] >> 60)!=0 || (s.merger_extra[5] | s.merger_extra[7])==0)return false;
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
    if(!cuteafd_vision_attention_has_entry(64, 0, "fitq2_glm54"))return false;
#else
    return false;
#endif
  }
  const size_t width=s.merger_width;
  if(!extent(s,s.patch,1024*1176*2) || !extent(s,s.patch_bias,1024*4) ||
     !extent(s,s.inv_freq,16*4) || !extent(s,s.merger_norm,1024*4) ||
     !extent(s,s.merger_norm_bias,width*4))return false;
  const size_t m_proj=glm54_fq6_bit(s,120)?fq6_vision_region_bytes(width,width):width*width*2;
  const size_t m_gate=glm54_fq6_bit(s,121)?fq6_vision_region_bytes(width,10240):10240*width*2;
  const size_t m_up=glm54_fq6_bit(s,122)?fq6_vision_region_bytes(width,10240):10240*width*2;
  const size_t m_down=glm54_fq6_bit(s,123)?fq6_vision_region_bytes(10240,width):width*10240*2;
  const size_t mb[]={width*GLM_CONV*2,width*4,m_proj,width*4,m_gate+m_up,0,m_down,0};
  for(int i=0;i<8;++i)if(mb[i] && !extent(s,s.merger_extra[i],mb[i]))return false;
  for(int i=0;i<24;++i) {
    const auto& b=s.blocks[i];
    const uint64_t offsets[]={b.qkv,b.qkv_bias,b.proj,b.proj_bias,b.gate_up,b.gate_up_bias,
      b.down,b.down_bias,b.norm1,b.norm2,s.q_norm[i],s.k_norm[i]};
    const size_t b_gate=glm54_fq6_bit(s,5*i+2)?fq6_vision_region_bytes(1024,4096):4096ULL*1024*2;
    const size_t b_up=glm54_fq6_bit(s,5*i+3)?fq6_vision_region_bytes(1024,4096):4096ULL*1024*2;
    const size_t bytes[]={
      glm54_fq6_bit(s,5*i+0)?fq6_vision_region_bytes(1024,3072):3072ULL*1024*2,3072*4,
      glm54_fq6_bit(s,5*i+1)?fq6_vision_region_bytes(1024,1024):1024ULL*1024*2,1024*4,
      b_gate+b_up,8192*4,
      glm54_fq6_bit(s,5*i+4)?fq6_vision_region_bytes(4096,1024):1024ULL*4096*2,1024*4,
      1024*4,1024*4,64*4,64*4};
    for(int j=0;j<12;++j)if(!extent(s,offsets[j],bytes[j]))return false;
    if(b.window || b.column_order || b.key0_bias!=UINT64_MAX)return false;
  }
  return true;
}
__global__ void swiglu_split_bias_bf16_kernel(const float* __restrict__ gate,const float* __restrict__ up,
                                              const float* __restrict__ b,uint16_t* __restrict__ y,
                                              long rows,int inter,float clamp) {
  const long n=rows*inter;
  for(long i=blockIdx.x*(long)blockDim.x+threadIdx.x;i<n;i+=(long)gridDim.x*blockDim.x) {
    const int c=(int)(i%inter);
    float g=gate[i]+(b?b[c]:0.f);
    float u=up[i]+(b?b[inter+c]:0.f);
    if(clamp>0.f){g=fminf(g,clamp);u=fmaxf(-clamp,fminf(u,clamp));}
    y[i]=bf16_bits(g/(1.f+expf(-g))*u);
  }
}
int glm_linear(Owner* o,const uint16_t* x,uint64_t offset,int rows,int n,int k,
               float* y,int bit,const char* prog) {
  if(!glm54_fq6_bit(o->spec,bit))return gemm(o,x,offset,rows,n,k,y);
#ifdef CUTEAFD_HAVE_VISION_ATTENTION_AOT
  return cuteafd_vision_fitq2_fq6_launch(o->attention,prog,const_cast<uint16_t*>(x),
    o->weights+offset+fq6_vision_suh_offset(k,n),o->weights+offset,
    o->fitq2_scratch,y,rows,o->stream);
#else
  return cudaErrorNotSupported;
#endif
}

// Conv3D reads [channel, time, y, x]. A still fills both time slices
// from one raster. A video pair streams its two rasters through the same
// scratch buffer, with each launch writing a disjoint half of the patches.
template<int Frame = -1>
__global__ void glm_rgb_patches(const uint8_t* rgb,const float* lut,uint16_t* out,int gh,int gw) {
  constexpr int stride=Frame<0 ? GLM_PATCH : GLM_PATCH/2;
  size_t total=size_t(gh)*gw*stride;
  for(size_t j=size_t(blockIdx.x)*blockDim.x+threadIdx.x;j<total;j+=size_t(gridDim.x)*blockDim.x) {
    size_t i=Frame<0 ? j : (2*(j/196)+Frame)*196+j%196;
    int p=i/GLM_PATCH,d=i%GLM_PATCH,c=d/(2*196),pixel=d%196,u=p/4,r=p%4;
    int y=(u/(gw/2))*28+(r/2)*14+pixel/14,x=(u%(gw/2))*28+(r%2)*14+pixel%14;
    out[i]=bf16_bits(lut[c*256+rgb[(size_t(y)*gw*14+x)*3+c]]);
  }
}
__global__ void glm_bias(float* x,const float* bias,size_t n,int width) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)
    x[i]+=bias[i%width];
}
// One warp handles each q/k head's RMS reduction; head weights are shared.
__global__ void glm_rope_qkv(const float* qkv,const float* bias,const float* qw,const float* kw,
  const int32_t* hw,const float* freq,int r0,uint16_t* q,uint16_t* k,uint16_t* v) {
  int row=blockIdx.x,t=r0+row,head=threadIdx.x/32,lane=threadIdx.x%32;
  const float* source=qkv+size_t(row)*3072;
  for(int h=head;h<32;h+=blockDim.x/32) {
    int base=h*64;
    float a=source[base+lane]+bias[base+lane],b=source[base+lane+32]+bias[base+lane+32];
    float square=a*a+b*b;
    for(int d=16;d;d/=2)square+=__shfl_xor_sync(0xffffffff,square,d);
    float inv=rsqrtf(square/64.f+1e-5f);
    const float* weight=h<16?qw:kw;
    a=a*inv*weight[lane];b=b*inv*weight[lane+32];
    float angle=float(hw[2*t+(lane>=16)])*freq[lane%16];
    float c=cosf(angle),s=sinf(angle);
    uint16_t* dst=h<16?q+(size_t(t)*16+h)*64:k+(size_t(t)*16+h-16)*64;
    dst[lane]=bf16_bits(__fadd_rn(__fmul_rn(a,c),__fmul_rn(-b,s)));
    dst[lane+32]=bf16_bits(__fadd_rn(__fmul_rn(b,c),__fmul_rn(a,s)));
  }
  for(int i=threadIdx.x;i<1024;i+=blockDim.x)v[size_t(t)*1024+i]=bf16_bits(source[2048+i]+bias[2048+i]);
}
// The input norm rows are [unit,kh,kw,c], Conv2d weights use [out,c,kh,kw].
__global__ void glm_conv_gather(const uint16_t* norm,uint16_t* output,int units) {
  size_t total=size_t(units)*4096;
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<total;i+=size_t(gridDim.x)*blockDim.x) {
    int u=i/4096,d=i%4096;
    output[i]=norm[size_t(u)*4096+(d%4)*1024+d/4];
  }
}

int encode_glm(Owner* o,const uint8_t* rgb,uint64_t rgb_bytes,const float* lut,int gh,int gw,
  uint16_t* output,uint64_t output_bytes,cuteafd_vision_observer cb,void* ctx) {
  const auto& s=o->spec;const int width=s.merger_width;
  const float clamp=s.geometry_reserved&GLM_UNCLAMPED_SWIGLU ? 0.f : 10.f;
  int64_t count=int64_t(gh)*gw;
  const uint64_t raster=uint64_t(count)*14*14*3;
  const bool pair=glm54(s) && rgb_bytes==2*raster;
  if(!o->uploaded || !rgb || !lut || !output || gh<2 || gw<2 || gh%2 || gw%2 ||
     count>int64_t(s.max_tokens)*4 || (!pair && rgb_bytes!=raster) ||
     output_bytes!=uint64_t(count/4)*width*2)return cudaErrorInvalidValue;
  int e=device_ok(o);if(e)return e;
  int n=int(count),units=n/4;auto stream=o->stream;
#define GLM_RUN(expr) do { int rc=int(expr);if(rc)return drain(o,rc); } while(0)
#define GLM_LAUNCH(expr) do { expr;GLM_RUN(cudaGetLastError()); } while(0)
  GLM_RUN(cudaMemcpyAsync(o->rgb,rgb,raster,cudaMemcpyHostToDevice,stream));
  GLM_RUN(cudaMemcpyAsync(o->lut,lut,768*4,cudaMemcpyHostToDevice,stream));
  GLM_LAUNCH((prepare_grid<<<(units+255)/256,256,0,stream>>>(o->hw_row,o->hw_col,o->col,o->inverse,gh,gw)));
  if(pair) {
    int blocks=(n*(GLM_PATCH/2)+255)/256;
    GLM_LAUNCH((glm_rgb_patches<0><<<blocks,256,0,stream>>>(o->rgb,o->lut,o->patches,gh,gw)));
    GLM_RUN(cudaMemcpyAsync(o->rgb,rgb+raster,raster,cudaMemcpyHostToDevice,stream));
    GLM_LAUNCH((glm_rgb_patches<1><<<blocks,256,0,stream>>>(o->rgb,o->lut,o->patches,gh,gw)));
  } else {
    GLM_LAUNCH((glm_rgb_patches<><<<(size_t(n)*GLM_PATCH+255)/256,256,0,stream>>>(o->rgb,o->lut,o->patches,gh,gw)));
  }
  auto w=[&](uint64_t offset){return reinterpret_cast<const float*>(o->weights+offset);};
  for(int r0=0;r0<n;r0+=CHUNK)GLM_RUN(gemm(o,o->patches+size_t(r0)*1176,s.patch,std::min(CHUNK,n-r0),1024,1176,o->x+size_t(r0)*1024));
  GLM_LAUNCH((glm_bias<<<(size_t(n)*1024+255)/256,256,0,stream>>>(o->x,w(s.patch_bias),size_t(n)*1024,1024)));
  GLM_RUN(observe(o,cb,ctx,0,o->x,n,1024,false));
  for(int i=0;i<24;++i) {
    const auto& b=s.blocks[i];
    GLM_LAUNCH((rmsnorm_bf16_kernel<<<n,256,0,stream>>>(o->x,w(b.norm1),o->norm,1024,1e-5f)));
    for(int r0=0;r0<n;r0+=CHUNK) {
      int rows=std::min(CHUNK,n-r0);
      GLM_RUN(glm_linear(o,o->norm+size_t(r0)*1024,b.qkv,rows,3072,1024,o->qkv,5*i+0,
        "vision_fitq2_fq6_vision_k1024_n3072_r128_a8_f32_nobias"));
      GLM_LAUNCH((glm_rope_qkv<<<rows,256,0,stream>>>(o->qkv,w(b.qkv_bias),w(s.q_norm[i]),w(s.k_norm[i]),
        o->hw_row,w(s.inv_freq),r0,o->q,o->k,o->v)));
    }
    GLM_RUN(glm54(s) ? mha_dynamic_attention(o,n) : mha_attention(o,n));
    for(int r0=0;r0<n;r0+=CHUNK) {
      int rows=std::min(CHUNK,n-r0);
      GLM_RUN(glm_linear(o,o->attn+size_t(r0)*1024,b.proj,rows,1024,1024,o->proj,5*i+1,
        "vision_fitq2_fq6_vision_k1024_n1024_r128_a8_f32_nobias"));
      GLM_LAUNCH((add_bias_residual_kernel<<<grid_for(long(rows)*1024),256,0,stream>>>(o->x+size_t(r0)*1024,o->proj,w(b.proj_bias),long(rows)*1024,1024)));
    }
    GLM_LAUNCH((rmsnorm_bf16_kernel<<<n,256,0,stream>>>(o->x,w(b.norm2),o->norm,1024,1e-5f)));
    for(int r0=0;r0<n;r0+=CHUNK) {
      int rows=std::min(CHUNK,n-r0);
      if(glm54_fq6_bit(s,5*i+2) || glm54_fq6_bit(s,5*i+3)) {
        const size_t gate_bytes=glm54_fq6_bit(s,5*i+2)?fq6_vision_region_bytes(1024,4096):4096ULL*1024*2;
        float* up_out=o->gu+size_t(rows)*4096;
        GLM_RUN(glm_linear(o,o->norm+size_t(r0)*1024,b.gate_up,rows,4096,1024,o->gu,5*i+2,
          "vision_fitq2_fq6_vision_k1024_n4096_r128_a8_f32_nobias"));
        GLM_RUN(glm_linear(o,o->norm+size_t(r0)*1024,b.gate_up+gate_bytes,rows,4096,1024,up_out,5*i+3,
          "vision_fitq2_fq6_vision_k1024_n4096_r128_a8_f32_nobias"));
        GLM_LAUNCH((swiglu_split_bias_bf16_kernel<<<grid_for(long(rows)*4096),256,0,stream>>>(
          o->gu,up_out,w(b.gate_up_bias),o->mlp,rows,4096,clamp)));
      } else {
        GLM_RUN(gemm(o,o->norm+size_t(r0)*1024,b.gate_up,rows,8192,1024,o->gu));
        GLM_LAUNCH((swiglu_bias_bf16_kernel<<<grid_for(long(rows)*4096),256,0,stream>>>(o->gu,w(b.gate_up_bias),o->mlp,rows,4096,clamp)));
      }
      GLM_RUN(glm_linear(o,o->mlp,b.down,rows,1024,4096,o->proj,5*i+4,
        "vision_fitq2_fq6_vision_k4096_n1024_r128_a8_f32_nobias"));
      GLM_LAUNCH((add_bias_residual_kernel<<<grid_for(long(rows)*1024),256,0,stream>>>(o->x+size_t(r0)*1024,o->proj,w(b.down_bias),long(rows)*1024,1024)));
    }
    if((i+1)%4==0)GLM_RUN(observe(o,cb,ctx,i+1,o->x,n,1024,false));
  }
  GLM_LAUNCH((rmsnorm_bf16_kernel<<<n,256,0,stream>>>(o->x,w(s.merger_norm),o->norm,1024,1e-5f)));
  if(cb) {
    GLM_LAUNCH((cast_float<<<(size_t(n)*1024+255)/256,256,0,stream>>>(o->norm,o->xt,size_t(n)*1024)));
    GLM_RUN(observe(o,cb,ctx,25,o->xt,n,1024,false));
  }
  // Patches are no longer used: reuse their larger admitted extent for Conv2d gathering.
  GLM_LAUNCH((glm_conv_gather<<<(size_t(units)*GLM_CONV+255)/256,256,0,stream>>>(o->norm,o->patches,units)));
  for(int u0=0;u0<units;u0+=GLM_MERGER_CHUNK) {
    int rows=std::min(GLM_MERGER_CHUNK,units-u0);
    GLM_RUN(gemm(o,o->patches+size_t(u0)*GLM_CONV,s.merger_extra[0],rows,width,GLM_CONV,o->fc1));
    GLM_LAUNCH((glm_bias<<<(size_t(rows)*width+255)/256,256,0,stream>>>(o->fc1,w(s.merger_extra[1]),size_t(rows)*width,width)));
    GLM_LAUNCH((cast_bf16<<<(size_t(rows)*width+255)/256,256,0,stream>>>(o->fc1,o->gelu,size_t(rows)*width)));
    GLM_RUN(glm_linear(o,o->gelu,s.merger_extra[2],rows,width,width,o->fc1,120,
      "vision_fitq2_fq6_vision_k6144_n6144_r128_a8_f32_nobias"));
    GLM_LAUNCH((layernorm_bf16_kernel<<<rows,256,0,stream>>>(o->fc1,w(s.merger_extra[3]),w(s.merger_norm_bias),o->gelu,width,1e-5f)));
    GLM_LAUNCH((cast_float<<<(size_t(rows)*width+255)/256,256,0,stream>>>(o->gelu,o->fc1,size_t(rows)*width)));
    GLM_LAUNCH((gelu_bf16_kernel<<<grid_for(long(rows)*width),256,0,stream>>>(o->fc1,o->gelu,long(rows)*width,0)));
    if(glm54_fq6_bit(s,121) || glm54_fq6_bit(s,122)) {
      const size_t gate_bytes=glm54_fq6_bit(s,121)?fq6_vision_region_bytes(width,10240):size_t(10240)*width*2;
      float* up_out=o->gu+size_t(rows)*10240;
      GLM_RUN(glm_linear(o,o->gelu,s.merger_extra[4],rows,10240,width,o->gu,121,
        "vision_fitq2_fq6_vision_k6144_n10240_r128_a8_f32_nobias"));
      GLM_RUN(glm_linear(o,o->gelu,s.merger_extra[4]+gate_bytes,rows,10240,width,up_out,122,
        "vision_fitq2_fq6_vision_k6144_n10240_r128_a8_f32_nobias"));
      GLM_LAUNCH((swiglu_split_bias_bf16_kernel<<<grid_for(long(rows)*10240),256,0,stream>>>(
        o->gu,up_out,nullptr,o->mlp,rows,10240,clamp)));
    } else {
      GLM_RUN(gemm(o,o->gelu,s.merger_extra[4],rows,20480,width,o->gu));
      GLM_LAUNCH((swiglu_bias_bf16_kernel<<<grid_for(long(rows)*10240),256,0,stream>>>(o->gu,nullptr,o->mlp,rows,10240,clamp)));
    }
    GLM_RUN(glm_linear(o,o->mlp,s.merger_extra[6],rows,width,10240,o->fc2,123,
      "vision_fitq2_fq6_vision_k10240_n6144_r128_a8_f32_nobias"));
    GLM_LAUNCH((cast_bf16<<<(size_t(rows)*width+255)/256,256,0,stream>>>(o->fc2,o->output+size_t(u0)*width,size_t(rows)*width)));
  }
  GLM_RUN(observe(o,cb,ctx,26,o->output,units,width,false));
  GLM_RUN(cudaMemcpyAsync(output,o->output,output_bytes,cudaMemcpyDeviceToHost,stream));
  GLM_RUN(cudaStreamSynchronize(stream));++o->ledger.encodes;
#undef GLM_LAUNCH
#undef GLM_RUN
  return 0;
}
