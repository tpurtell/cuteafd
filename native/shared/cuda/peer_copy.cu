// SM-issued peer reads keep lane-local waits off the shared DMA copy queue.
#include "cuteafd_peer_copy.h"
#include "peer_copy_internal.h"
#include "live_rows.cuh"
#include <cuda_runtime.h>
#include <stdint.h>
namespace {
cudaError_t inspected(cudaError_t status) {
  if (status != cudaSuccess) (void)cudaGetLastError();
  return status;
}
int sm_count(cuteafd::PeerAttributeQuery query) {
  int device = 0, sms = 0;
  // Optional launch sizing must not poison the kernel's launch-status check.
  if (inspected(cudaGetDevice(&device)) != cudaSuccess ||
      inspected(query(&sms, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess || sms <= 0)
    return 64;
  return sms;
}
__global__ void peer_copy(uint8_t* destination,const uint8_t* source,uint64_t bytes) {
  const uint64_t tid=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
  if(((reinterpret_cast<uintptr_t>(destination)|reinterpret_cast<uintptr_t>(source)|bytes)&15)==0) {
    for(uint64_t i=tid;i<bytes/16;i+=stride)
      reinterpret_cast<uint4*>(destination)[i]=reinterpret_cast<const uint4*>(source)[i];
  } else if(((reinterpret_cast<uintptr_t>(destination)|reinterpret_cast<uintptr_t>(source)|bytes)&3)==0) {
    for(uint64_t i=tid;i<bytes/4;i+=stride)
      reinterpret_cast<uint32_t*>(destination)[i]=reinterpret_cast<const uint32_t*>(source)[i];
  } else {
    for(uint64_t i=tid;i<bytes;i+=stride)destination[i]=source[i];
  }
}
template<class T> __global__ void copy_rows(T* destination,const T* source,uint64_t width,
    uint64_t rows,uint64_t destination_pitch,uint64_t source_pitch) {
  const uint64_t tid=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
  for(uint64_t i=tid;i<rows*width;i+=stride) {
    const uint64_t row=i/width,col=i%width;
    destination[row*destination_pitch+col]=source[row*source_pitch+col];
  }
}
// Zero-waste bucketed-graph rows: a capture records the rung, every replay moves
// only `min(rows, *live_rows_ptr)` rows. A null source writes zeros. Same-device
// data, so no system fence (`copy_rows_live` is the one a peer flag may follow).
template<class T> __global__ void rows_live(T* destination,const T* source,uint64_t width,
    uint64_t rows,uint64_t destination_pitch,uint64_t source_pitch,const uint32_t* live_rows_ptr) {
  const uint64_t header=cuteafd::held_load(live_rows_ptr);
  const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
  uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=rows*width)return;
  uint64_t row=i/width,col=i%width;
  T value=source?cuteafd::held_load(source+row*source_pitch+col):T{};
  const uint64_t total=(header<rows?header:rows)*width;
  if(i>=total)return;
  destination[row*destination_pitch+col]=value;
  while((i+=stride)<total) {
    row=i/width;col=i%width;
    destination[row*destination_pitch+col]=source?source[row*source_pitch+col]:T{};
  }
}
template<class T> __global__ void copy_rows_live(T* destination,const T* source,uint64_t width,
    uint64_t rows,uint64_t destination_pitch,uint64_t source_pitch,const uint32_t* live_rows_ptr) {
  const uint64_t live=live_rows_ptr?(*live_rows_ptr<rows?uint64_t(*live_rows_ptr):rows):rows;
  const uint64_t total=live*width;
  const uint64_t tid=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
  for(uint64_t i=tid;i<total;i+=stride) {
    const uint64_t row=i/width,col=i%width;
    destination[row*destination_pitch+col]=source[row*source_pitch+col];
  }
  // System-scope visibility before a following stream-ordered peer flag publish.
  if(total>0)__threadfence_system();
}
// Local intra-GPU fused gate/up interleave: no peer consumers, so no system fence.
template<class T> __global__ void interleave_rows_live(T* destination,const T* gate,const T* up,
    uint64_t row_units,uint64_t rows,const uint32_t* live_rows_ptr) {
  const uint64_t header=live_rows_ptr?uint64_t(cuteafd::held_load(live_rows_ptr)):rows;
  const uint64_t dst_pitch=row_units*2;
  const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
  const auto at=[&](uint64_t i) {
    const uint64_t row=i/dst_pitch,col=i%dst_pitch;
    return col>=row_units?up+row*row_units+(col-row_units):gate+row*row_units+col;
  };
  uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=rows*dst_pitch)return;
  const T first=cuteafd::held_load(at(i));
  const uint64_t total=(header<rows?header:rows)*dst_pitch;
  if(i>=total)return;
  destination[i]=first;
  while((i+=stride)<total)destination[i]=*at(i);
}
bool extent(uint64_t width,uint64_t rows,uint64_t pitch,uint64_t& bytes) {
  if(!width || width>(1ull<<40) || !rows || rows>4096 || pitch<width ||
      (rows>1 && pitch>((1ull<<40)-width)/(rows-1)))return false;
  bytes=(rows-1)*pitch+width;return true;
}
template<class T> int32_t dispatch_rows(void* destination,const void* source,uint64_t width,
    uint64_t rows,uint64_t destination_pitch,uint64_t source_pitch,void* stream, cuteafd::PeerAttributeQuery query) {
  const uint64_t blocks=(width/sizeof(T)*rows+255)/256;
  const int sms=sm_count(query);
  const uint64_t cap=sms/8>8?uint64_t(sms/8):8;
  copy_rows<T><<<unsigned(blocks<cap?blocks:cap),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<T*>(destination),static_cast<const T*>(source),width/sizeof(T),rows,
      destination_pitch/sizeof(T),source_pitch/sizeof(T));
  return cudaGetLastError();
}
template<class T> int32_t dispatch_local_rows_live(void* destination,const void* source,uint64_t width,
    uint64_t rows,uint64_t destination_pitch,uint64_t source_pitch,const uint32_t* live_rows_ptr,void* stream) {
  // Sized for the rung; threads past the live rows exit at once.
  const uint64_t blocks=(width/sizeof(T)*rows+255)/256;
  const int sms=sm_count(cudaDeviceGetAttribute);
  const uint64_t cap=sms/8>8?uint64_t(sms/8):8;
  rows_live<T><<<unsigned(blocks<cap?blocks:cap),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<T*>(destination),static_cast<const T*>(source),width/sizeof(T),rows,
      destination_pitch/sizeof(T),source_pitch/sizeof(T),live_rows_ptr);
  return cudaGetLastError();
}
int32_t rows_live_checked(void* destination,const void* source,uint64_t width,uint64_t rows,
    uint64_t destination_pitch,uint64_t source_pitch,const uint32_t* live_rows_ptr,void* stream) {
  uint64_t dst_bytes=0,src_bytes=0;
  const auto dst=reinterpret_cast<uintptr_t>(destination),src=reinterpret_cast<uintptr_t>(source);
  if(!stream || !dst || !live_rows_ptr || reinterpret_cast<uintptr_t>(live_rows_ptr)%4 ||
      !extent(width,rows,destination_pitch,dst_bytes) || dst>UINTPTR_MAX-dst_bytes)
    return cudaErrorInvalidValue;
  const auto live=reinterpret_cast<uintptr_t>(live_rows_ptr);
  if(live>UINTPTR_MAX-sizeof(uint32_t) || !(dst+dst_bytes<=live || live+sizeof(uint32_t)<=dst))
    return cudaErrorInvalidValue;
  if(src && (!extent(width,rows,source_pitch,src_bytes) || src>UINTPTR_MAX-src_bytes ||
      !(dst+dst_bytes<=src || src+src_bytes<=dst)))
    return cudaErrorInvalidValue;
  const auto alignment=dst|src|width|destination_pitch|(src?source_pitch:0);
  if((alignment&15)==0)return dispatch_local_rows_live<uint4>(destination,source,width,rows,destination_pitch,source_pitch,live_rows_ptr,stream);
  if((alignment&3)==0)return dispatch_local_rows_live<uint32_t>(destination,source,width,rows,destination_pitch,source_pitch,live_rows_ptr,stream);
  return dispatch_local_rows_live<uint8_t>(destination,source,width,rows,destination_pitch,source_pitch,live_rows_ptr,stream);
}
template<class T> int32_t dispatch_rows_live(void* destination,const void* source,uint64_t width,
    uint64_t rows,uint64_t destination_pitch,uint64_t source_pitch,const uint32_t* live_rows_ptr,
    void* stream, cuteafd::PeerAttributeQuery query) {
  const uint64_t blocks=(width/sizeof(T)*rows+255)/256;
  const int sms=sm_count(query);
  const uint64_t cap=sms/8>8?uint64_t(sms/8):8;
  copy_rows_live<T><<<unsigned(blocks<cap?blocks:cap),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<T*>(destination),static_cast<const T*>(source),width/sizeof(T),rows,
      destination_pitch/sizeof(T),source_pitch/sizeof(T),live_rows_ptr);
  return cudaGetLastError();
}
template<class T> int32_t dispatch_interleave_live(void* destination,const void* gate,const void* up,
    uint64_t row_bytes,uint64_t rows,const uint32_t* live_rows_ptr,void* stream,
    cuteafd::PeerAttributeQuery query) {
  const uint64_t row_units=row_bytes/sizeof(T);
  const uint64_t blocks=(row_units*rows*2+255)/256;
  const int sms=sm_count(query);
  const uint64_t cap=sms/8>8?uint64_t(sms/8):8;
  interleave_rows_live<T><<<unsigned(blocks<cap?blocks:cap),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<T*>(destination),static_cast<const T*>(gate),static_cast<const T*>(up),
      row_units,rows,live_rows_ptr);
  return cudaGetLastError();
}

}
extern "C" int32_t cuteafd_peer_copy_initialize() {
  cudaFuncAttributes attributes{};
  auto status=inspected(cudaFuncGetAttributes(&attributes,peer_copy));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,copy_rows<uint4>));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,copy_rows<uint32_t>));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,copy_rows<uint8_t>));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,rows_live<uint4>));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,rows_live<uint32_t>));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,rows_live<uint8_t>));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,copy_rows_live<uint4>));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,copy_rows_live<uint32_t>));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,copy_rows_live<uint8_t>));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,interleave_rows_live<uint4>));
  if(status!=cudaSuccess)return status;
  status=inspected(cudaFuncGetAttributes(&attributes,interleave_rows_live<uint32_t>));
  if(status!=cudaSuccess)return status;
  return inspected(cudaFuncGetAttributes(&attributes,interleave_rows_live<uint16_t>));
}
// Source peer access must be enabled on the stream's destination device.
// Both buffers remain live and disjoint until completion; no allocation/wait.
int32_t cuteafd::peer_copy_with_query(void* destination,const void* source,
    uint64_t bytes,void* stream, PeerAttributeQuery query) {
  const auto dst=reinterpret_cast<uintptr_t>(destination),src=reinterpret_cast<uintptr_t>(source);
  if(!stream || !dst || !src || bytes==0 || bytes>(1ull<<40) ||
      dst>UINTPTR_MAX-bytes || src>UINTPTR_MAX-bytes || !(dst+bytes<=src || src+bytes<=dst))
    return cudaErrorInvalidValue;
  const uint64_t units=((dst|src|bytes)&15)==0?bytes/16:(((dst|src|bytes)&3)==0?bytes/4:bytes);
  // Bandwidth-bound: an eighth of this device's SMs (at least 8 blocks) saturate
  // a peer link and leave the rest to the compute it overlaps (RTX PRO 6000 and
  // 5090 alike; queried at runtime, never baked in).
  const int sms=sm_count(query);
  const uint64_t cap=sms/8>8?uint64_t(sms/8):8;
  const unsigned blocks=unsigned((units+255)/256<cap?(units+255)/256:cap);
  peer_copy<<<blocks,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<uint8_t*>(destination),static_cast<const uint8_t*>(source),bytes);
  return cudaGetLastError();
}

int32_t cuteafd::peer_copy_rows_with_query(void* destination,const void* source,
    uint64_t width,uint64_t rows,uint64_t destination_pitch,uint64_t source_pitch,void* stream, PeerAttributeQuery query) {
  uint64_t dst_bytes=0,src_bytes=0;
  const auto dst=reinterpret_cast<uintptr_t>(destination),src=reinterpret_cast<uintptr_t>(source);
  if(!stream || !dst || !src || !extent(width,rows,destination_pitch,dst_bytes) ||
      !extent(width,rows,source_pitch,src_bytes) || dst>UINTPTR_MAX-dst_bytes ||
      src>UINTPTR_MAX-src_bytes || !(dst+dst_bytes<=src || src+src_bytes<=dst))
    return cudaErrorInvalidValue;
  const auto alignment=dst|src|width|destination_pitch|source_pitch;
  if((alignment&15)==0)return dispatch_rows<uint4>(destination,source,width,rows,destination_pitch,source_pitch,stream,query);
  if((alignment&3)==0)return dispatch_rows<uint32_t>(destination,source,width,rows,destination_pitch,source_pitch,stream,query);
  return dispatch_rows<uint8_t>(destination,source,width,rows,destination_pitch,source_pitch,stream,query);
}

int32_t cuteafd::peer_copy_rows_live_with_query(void* destination,const void* source,
    uint64_t width,uint64_t rows,uint64_t destination_pitch,uint64_t source_pitch,
    const uint32_t* live_rows_ptr,void* stream, PeerAttributeQuery query) {
  if(!live_rows_ptr) {
    return cuteafd::peer_copy_rows_with_query(destination,source,width,rows,
        destination_pitch,source_pitch,stream,query);
  }
  uint64_t dst_bytes=0,src_bytes=0;
  const auto dst=reinterpret_cast<uintptr_t>(destination),src=reinterpret_cast<uintptr_t>(source);
  const auto live=reinterpret_cast<uintptr_t>(live_rows_ptr);
  if(!stream || !dst || !src || (live&3)!=0 || live>UINTPTR_MAX-sizeof(uint32_t) ||
      !extent(width,rows,destination_pitch,dst_bytes) ||
      !extent(width,rows,source_pitch,src_bytes) || dst>UINTPTR_MAX-dst_bytes ||
      src>UINTPTR_MAX-src_bytes || !(dst+dst_bytes<=src || src+src_bytes<=dst) ||
      !(dst+dst_bytes<=live || live+sizeof(uint32_t)<=dst))
    return cudaErrorInvalidValue;
  const auto alignment=dst|src|width|destination_pitch|source_pitch;
  if((alignment&15)==0)return dispatch_rows_live<uint4>(destination,source,width,rows,destination_pitch,source_pitch,live_rows_ptr,stream,query);
  if((alignment&3)==0)return dispatch_rows_live<uint32_t>(destination,source,width,rows,destination_pitch,source_pitch,live_rows_ptr,stream,query);
  return dispatch_rows_live<uint8_t>(destination,source,width,rows,destination_pitch,source_pitch,live_rows_ptr,stream,query);
}

int32_t cuteafd::interleave_bf16_live_with_query(void* destination,const void* gate,
    const void* up,uint64_t row_bytes,uint64_t rows,const uint32_t* live_rows_ptr,
    void* stream, PeerAttributeQuery query) {
  const auto dst=reinterpret_cast<uintptr_t>(destination);
  const auto g=reinterpret_cast<uintptr_t>(gate);
  const auto u=reinterpret_cast<uintptr_t>(up);
  if(!stream || !dst || !g || !u || !rows || rows>4096 || !row_bytes || (row_bytes&1) ||
      row_bytes>(1ull<<39) || ((dst|g|u)&1))
    return cudaErrorInvalidValue;
  if(rows>((1ull<<40)/2)/row_bytes)return cudaErrorInvalidValue;
  const uint64_t plane_bytes=rows*row_bytes;
  const uint64_t dst_bytes=plane_bytes*2;
  if(dst>UINTPTR_MAX-dst_bytes || g>UINTPTR_MAX-plane_bytes || u>UINTPTR_MAX-plane_bytes ||
      !(dst+dst_bytes<=g || g+plane_bytes<=dst) ||
      !(dst+dst_bytes<=u || u+plane_bytes<=dst) ||
      !(g+plane_bytes<=u || u+plane_bytes<=g))
    return cudaErrorInvalidValue;
  if(live_rows_ptr) {
    const auto live=reinterpret_cast<uintptr_t>(live_rows_ptr);
    if((live&3)!=0 || live>UINTPTR_MAX-sizeof(uint32_t) ||
        !(dst+dst_bytes<=live || live+sizeof(uint32_t)<=dst))
      return cudaErrorInvalidValue;
  }
  const auto alignment=dst|g|u|row_bytes;
  if((alignment&15)==0)return dispatch_interleave_live<uint4>(destination,gate,up,row_bytes,rows,live_rows_ptr,stream,query);
  if((alignment&3)==0)return dispatch_interleave_live<uint32_t>(destination,gate,up,row_bytes,rows,live_rows_ptr,stream,query);
  return dispatch_interleave_live<uint16_t>(destination,gate,up,row_bytes,rows,live_rows_ptr,stream,query);
}

extern "C" int32_t cuteafd_peer_copy_async(void* destination, const void* source,
    uint64_t bytes, void* stream) {
  return cuteafd::peer_copy_with_query(destination, source, bytes, stream, cudaDeviceGetAttribute);
}
extern "C" int32_t cuteafd_peer_copy_rows_async(void* destination, const void* source,
    uint64_t width, uint64_t rows, uint64_t destination_pitch, uint64_t source_pitch, void* stream) {
  return cuteafd::peer_copy_rows_with_query(destination, source, width, rows,
      destination_pitch, source_pitch, stream, cudaDeviceGetAttribute);
}
extern "C" int32_t cuteafd_peer_copy_rows_live_async(void* destination, const void* source,
    uint64_t width, uint64_t rows, uint64_t destination_pitch, uint64_t source_pitch,
    const uint32_t* live_rows_ptr, void* stream) {
  return cuteafd::peer_copy_rows_live_with_query(destination, source, width, rows,
      destination_pitch, source_pitch, live_rows_ptr, stream, cudaDeviceGetAttribute);
}
extern "C" int32_t cuteafd_copy_rows_live_async(void* destination, const void* source,
    uint64_t width, uint64_t rows, uint64_t destination_pitch, uint64_t source_pitch,
    const uint32_t* live_rows_ptr, void* stream) {
  if (!source) return cudaErrorInvalidValue;
  return rows_live_checked(destination, source, width, rows, destination_pitch, source_pitch,
      live_rows_ptr, stream);
}
extern "C" int32_t cuteafd_zero_rows_live_async(void* destination, uint64_t width, uint64_t rows,
    uint64_t pitch, const uint32_t* live_rows_ptr, void* stream) {
  return rows_live_checked(destination, nullptr, width, rows, pitch, 0, live_rows_ptr, stream);
}
extern "C" int32_t cuteafd_interleave_bf16_live_async(void* destination, const void* gate,
    const void* up, uint64_t row_bytes, uint64_t rows,
    const uint32_t* live_rows_ptr, void* stream) {
  return cuteafd::interleave_bf16_live_with_query(destination, gate, up, row_bytes, rows,
      live_rows_ptr, stream, cudaDeviceGetAttribute);
}
