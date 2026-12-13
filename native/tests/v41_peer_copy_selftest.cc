#include "cuteafd_peer_copy.h"
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <iostream>
static void Check(cudaError_t e) { if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e)); }
// Pageable H2D cudaMemcpy can return after host staging before the device DMA
// completes, and stream-0 cudaMemcpy/cudaMemset do not synchronize with
// cudaStreamNonBlocking or peer-device streams.
static void UploadSync(void* dst, const void* src, size_t bytes) {
  Check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
  Check(cudaDeviceSynchronize());
}
static void FillSync(void* dst, int value, size_t bytes) {
  Check(cudaMemset(dst, value, bytes));
  Check(cudaDeviceSynchronize());
}
int main() {
  int devices=0;Check(cudaGetDeviceCount(&devices));
  if(devices<2) { std::cout<<"Requires two CUDA devices"<<std::endl;return 77; }
  for(int device=0;device<2;++device) { Check(cudaSetDevice(device));Check(cudaDeviceEnablePeerAccess(1-device,0)); }
  int checks=0;
  for(int source_device=0;source_device<2;++source_device) {
    const int destination_device=1-source_device;
    Check(cudaSetDevice(source_device));
    for(size_t bytes: {size_t(1),3ul,4ul,8ul,15ul,16ul,257ul,65536ul})for(size_t offset: {0ul,1ul,4ul}) {
      const size_t capacity=bytes+32;
      uint8_t *source,*destination;
      Check(cudaMalloc(&source,capacity));
      std::vector<uint8_t> host(capacity),actual(capacity);
      for(size_t i=0;i<capacity;++i)host[i]=uint8_t(i*17+19);
      UploadSync(source,host.data(),capacity);
      Check(cudaSetDevice(destination_device));
      Check(cudaMalloc(&destination,capacity));FillSync(destination,0xcd,capacity);
      Check(static_cast<cudaError_t>(cuteafd_peer_copy_initialize()));
      cudaStream_t stream;Check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
      if(cuteafd_peer_copy_async(destination,source,0,stream)!=cudaErrorInvalidValue ||
         cuteafd_peer_copy_async(destination,destination,bytes,stream)!=cudaErrorInvalidValue)
        throw std::runtime_error("invalid peer copy accepted");
      cudaGraph_t graph;cudaGraphExec_t executable;
      Check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
      Check(static_cast<cudaError_t>(cuteafd_peer_copy_async(destination+offset,source+offset,bytes,stream)));
      Check(cudaStreamEndCapture(stream,&graph));Check(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
      for(int replay=0;replay<2;++replay) {
        Check(cudaGraphLaunch(executable,stream));Check(cudaStreamSynchronize(stream));
        Check(cudaMemcpy(actual.data(),destination,capacity,cudaMemcpyDeviceToHost));
        for(size_t i=0;i<capacity;++i)
          if(actual[i]!=(i>=offset && i<offset+bytes?host[i]:uint8_t(0xcd)))
            throw std::runtime_error("peer copy payload or guard mismatch");
        Check(cudaSetDevice(source_device));
        for(auto& value:host)value^=0x55;
        UploadSync(source,host.data(),capacity);
        Check(cudaSetDevice(destination_device));
      }
      Check(cudaGraphExecDestroy(executable));Check(cudaGraphDestroy(graph));
      Check(cudaStreamDestroy(stream));Check(cudaFree(destination));
      Check(cudaSetDevice(source_device));Check(cudaFree(source));++checks;
    }
  }

  for(int owner=0;owner<2;++owner)for(size_t width:{7ul,12ul,32ul,32768ul})for(size_t rows:{1ul,7ul,64ul}) {
    const int peer=1-owner;const size_t bytes=rows*width*2;
    uint8_t *source,*joined,*half[2];cudaStream_t stream[2];
    Check(cudaSetDevice(owner));Check(cudaMalloc(&source,bytes));Check(cudaMalloc(&joined,bytes+32));
    Check(cudaStreamCreateWithFlags(&stream[owner],cudaStreamNonBlocking));
    Check(static_cast<cudaError_t>(cuteafd_peer_copy_initialize()));
    std::vector<uint8_t> input(bytes),output(bytes+32);
    for(size_t i=0;i<bytes;++i)input[i]=uint8_t((i%width)*17+(i/width)*31+9);
    UploadSync(source,input.data(),bytes);FillSync(joined,0xcd,bytes+32);
    Check(cudaSetDevice(peer));Check(cudaMalloc(&half[0],rows*width));Check(cudaMalloc(&half[1],rows*width));
    Check(cudaStreamCreateWithFlags(&stream[peer],cudaStreamNonBlocking));
    Check(static_cast<cudaError_t>(cuteafd_peer_copy_initialize()));
    if(cuteafd_peer_copy_rows_async(half[0],source,width,rows,width-1,2*width,stream[peer])!=cudaErrorInvalidValue ||
       cuteafd_peer_copy_rows_async(half[0],source,width,4097,width,2*width,stream[peer])!=cudaErrorInvalidValue)
      throw std::runtime_error("invalid pitched span accepted");
    cudaGraph_t graph;cudaGraphExec_t executable;
    Check(cudaStreamBeginCapture(stream[peer],cudaStreamCaptureModeThreadLocal));
    for(int rank=0;rank<2;++rank)Check(static_cast<cudaError_t>(cuteafd_peer_copy_rows_async(
        half[rank],source+rank*width,width,rows,width,2*width,stream[peer])));
    Check(cudaStreamEndCapture(stream[peer],&graph));Check(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
    for(int replay=0;replay<2;++replay) {
      Check(cudaGraphLaunch(executable,stream[peer]));Check(cudaStreamSynchronize(stream[peer]));
      Check(cudaSetDevice(owner));
      for(int rank=0;rank<2;++rank)Check(static_cast<cudaError_t>(cuteafd_peer_copy_rows_async(
          joined+rank*width,half[rank],width,rows,2*width,width,stream[owner])));
      Check(cudaStreamSynchronize(stream[owner]));Check(cudaMemcpy(output.data(),joined,bytes+32,cudaMemcpyDeviceToHost));
      for(size_t i=0;i<bytes+32;++i)if(output[i]!=(i<bytes?input[i]:uint8_t(0xcd)))
        throw std::runtime_error("pitched split/gather payload or guard mismatch");
      for(auto& value:input)value^=0x5a;
      UploadSync(source,input.data(),bytes);Check(cudaSetDevice(peer));
    }
    Check(cudaGraphExecDestroy(executable));Check(cudaGraphDestroy(graph));
    Check(cudaFree(half[0]));Check(cudaFree(half[1]));Check(cudaStreamDestroy(stream[peer]));
    Check(cudaSetDevice(owner));
    uint8_t* local;Check(cudaMalloc(&local,rows*width));
    Check(static_cast<cudaError_t>(cuteafd_peer_copy_rows_async(local,source+width,width,rows,width,2*width,stream[owner])));
    Check(cudaStreamSynchronize(stream[owner]));
    std::vector<uint8_t> local_output(rows*width);Check(cudaMemcpy(local_output.data(),local,rows*width,cudaMemcpyDeviceToHost));
    for(size_t row=0;row<rows;++row)for(size_t col=0;col<width;++col)
      if(local_output[row*width+col]!=input[row*2*width+width+col])throw std::runtime_error("local head split differs");
    Check(cudaFree(local));Check(cudaFree(source));Check(cudaFree(joined));Check(cudaStreamDestroy(stream[owner]));
    ++checks;
  }

  // Zero-waste `*live_rows_ptr` pitched copy: inactive rows `>= *live_rows_ptr`
  // must stay untouched across CUDA graph replay as `*live_rows_ptr` varies,
  // including count 0 (all sentinel rows unchanged) and count > bucket (clamped
  // to `bucket` with a trailing guard row unchanged).
  {
    Check(cudaSetDevice(0));
    Check(static_cast<cudaError_t>(cuteafd_peer_copy_initialize()));
    const size_t width=32,bucket=8,guard_rows=bucket+1;
    uint8_t *gate,*up,*dst;uint32_t *live_rows;
    cudaStream_t stream;
    Check(cudaMalloc(&gate,guard_rows*width));Check(cudaMalloc(&up,guard_rows*width));
    Check(cudaMalloc(&dst,guard_rows*2*width));Check(cudaMalloc(&live_rows,sizeof(uint32_t)));
    Check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    std::vector<uint8_t> h_gate(guard_rows*width),h_up(guard_rows*width),h_dst(guard_rows*2*width);
    for(size_t i=0;i<guard_rows*width;++i) {
      uint8_t g=uint8_t((i*13+7)&0xff),u=uint8_t((i*29+11)&0xff);
      if(g==0xa5)g^=0x11;
      if(u==0xa5)u^=0x11;
      h_gate[i]=g;h_up[i]=u;
    }
    UploadSync(gate,h_gate.data(),h_gate.size());
    UploadSync(up,h_up.data(),h_up.size());
    // The fenced peer entry and the same-device entry move the same bytes.
    for(const auto copy_live: {cuteafd_peer_copy_rows_live_async,cuteafd_copy_rows_live_async}) {
      if(copy_live(dst,gate,width,bucket,2*width,width,
             reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(live_rows)+1),stream)!=cudaErrorInvalidValue)
        throw std::runtime_error("unaligned live_rows_ptr accepted");
      cudaGraph_t graph;cudaGraphExec_t executable;
      Check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
      Check(static_cast<cudaError_t>(copy_live(dst,gate,width,bucket,2*width,width,live_rows,stream)));
      Check(static_cast<cudaError_t>(copy_live(dst+width,up,width,bucket,2*width,width,live_rows,stream)));
      Check(cudaStreamEndCapture(stream,&graph));Check(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
      for(uint32_t live: {0u,1u,5u,8u,9u}) {
        FillSync(dst,0xa5,guard_rows*2*width);
        UploadSync(live_rows,&live,sizeof(uint32_t));
        Check(cudaGraphLaunch(executable,stream));Check(cudaStreamSynchronize(stream));
        Check(cudaMemcpy(h_dst.data(),dst,h_dst.size(),cudaMemcpyDeviceToHost));
        const size_t copied=size_t(live)<bucket?size_t(live):bucket;
        for(size_t row=0;row<guard_rows;++row)for(size_t col=0;col<width;++col) {
          const uint8_t want_gate=row<copied?h_gate[row*width+col]:uint8_t(0xa5);
          const uint8_t want_up=row<copied?h_up[row*width+col]:uint8_t(0xa5);
          if(h_dst[row*2*width+col]!=want_gate || h_dst[row*2*width+width+col]!=want_up)
            throw std::runtime_error("live pitched interleave payload or inactive/guard-row mismatch");
        }
      }
      Check(cudaGraphExecDestroy(executable));Check(cudaGraphDestroy(graph));
    }
    if(cuteafd_copy_rows_live_async(dst,nullptr,width,bucket,2*width,width,live_rows,stream)!=cudaErrorInvalidValue ||
       cuteafd_copy_rows_live_async(dst,gate,width,bucket,2*width,width,nullptr,stream)!=cudaErrorInvalidValue ||
       cuteafd_copy_rows_live_async(dst,gate,width,bucket,2*width,width,reinterpret_cast<uint32_t*>(dst),stream)!=cudaErrorInvalidValue)
      throw std::runtime_error("invalid same-device live copy accepted");
    // Byte, word and 16-byte element widths, and more elements than one pass of the launch grid holds.
    for(const size_t unit: {size_t(1),size_t(4),size_t(16)}) {
      const size_t wide=unit==1?3001:unit*4096,span=wide+unit;
      uint8_t *src,*out;Check(cudaMalloc(&src,bucket*span));Check(cudaMalloc(&out,guard_rows*span));
      std::vector<uint8_t> h_src(bucket*span),h_out(guard_rows*span);
      for(size_t i=0;i<h_src.size();++i)h_src[i]=uint8_t((i*31+i/251)%0xa5);
      UploadSync(src,h_src.data(),h_src.size());
      for(uint32_t live: {0u,1u,5u,8u,9u})for(const bool zero: {false,true}) {
        FillSync(out,0xa5,h_out.size());UploadSync(live_rows,&live,sizeof(uint32_t));
        Check(static_cast<cudaError_t>(zero?cuteafd_zero_rows_live_async(out,wide,bucket,span,live_rows,stream)
            :cuteafd_copy_rows_live_async(out,src,wide,bucket,span,span,live_rows,stream)));
        Check(cudaStreamSynchronize(stream));
        Check(cudaMemcpy(h_out.data(),out,h_out.size(),cudaMemcpyDeviceToHost));
        const size_t copied=size_t(live)<bucket?size_t(live):bucket;
        for(size_t row=0;row<guard_rows;++row)for(size_t col=0;col<span;++col) {
          const uint8_t want=row<copied && col<wide?(zero?uint8_t(0):h_src[row*span+col]):uint8_t(0xa5);
          if(h_out[row*span+col]!=want)throw std::runtime_error("same-device live rows mismatch");
        }
      }
      Check(cudaFree(src));Check(cudaFree(out));
    }
    // Single-launch fused fence-free `cuteafd_interleave_bf16_live_async`:
    // verify uint4/uint32/uint16 widths across graph replay with guard row.
    if(cuteafd_interleave_bf16_live_async(dst,gate,up,width,bucket,
           reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(live_rows)+1),stream)!=cudaErrorInvalidValue ||
       cuteafd_interleave_bf16_live_async(dst,gate,up,width+1,bucket,live_rows,stream)!=cudaErrorInvalidValue ||
       cuteafd_interleave_bf16_live_async(dst,dst,up,width,bucket,live_rows,stream)!=cudaErrorInvalidValue)
      throw std::runtime_error("invalid fused live interleave accepted");
    cudaGraph_t graph;cudaGraphExec_t executable;
    Check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    Check(static_cast<cudaError_t>(cuteafd_interleave_bf16_live_async(dst,gate,up,width,bucket,live_rows,stream)));
    Check(cudaStreamEndCapture(stream,&graph));Check(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
    for(uint32_t live: {0u,1u,5u,8u,9u}) {
      FillSync(dst,0xa5,guard_rows*2*width);
      UploadSync(live_rows,&live,sizeof(uint32_t));
      Check(cudaGraphLaunch(executable,stream));Check(cudaStreamSynchronize(stream));
      Check(cudaMemcpy(h_dst.data(),dst,h_dst.size(),cudaMemcpyDeviceToHost));
      const size_t copied=size_t(live)<bucket?size_t(live):bucket;
      for(size_t row=0;row<guard_rows;++row)for(size_t col=0;col<width;++col) {
        const uint8_t want_gate=row<copied?h_gate[row*width+col]:uint8_t(0xa5);
        const uint8_t want_up=row<copied?h_up[row*width+col]:uint8_t(0xa5);
        if(h_dst[row*2*width+col]!=want_gate || h_dst[row*2*width+width+col]!=want_up)
          throw std::runtime_error("fused live interleave payload or inactive/guard-row mismatch");
      }
    }
    Check(cudaGraphExecDestroy(executable));Check(cudaGraphDestroy(graph));
    Check(cudaStreamDestroy(stream));Check(cudaFree(live_rows));
    Check(cudaFree(dst));Check(cudaFree(up));Check(cudaFree(gate));
    ++checks;
  }
  std::cout<<"Peer copy alignment, guards and replay checks passed: "<<checks<<std::endl;
}
