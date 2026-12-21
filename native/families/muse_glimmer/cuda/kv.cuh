// Included inside text.cu's anonymous namespace. K1 rows are [K codes,
// V codes, K scales, V scales, K zeros, V zeros, padding]. BMS adds
// four 16-row headers after the page's 64 records.
template<int F> constexpr bool mixed = F == 4 || F == 6 || F == 8;
template<int F> constexpr bool bms = F >= 5;
template<int F> constexpr bool rotated = F >= 7;

struct IntRow {
  int heads, key_bytes, key_zps, scales, zeros, used, stride, plane, planes;

  __host__ __device__ constexpr IntRow(int n, bool split, bool means)
    : heads(n), key_bytes(split ? D : D/2), key_zps(split ? 2 : 1),
      scales(n * (key_bytes + D/2)), zeros(scales + 8*n),
      used(zeros + n*(key_zps + 1)), stride((used + 15) & ~15),
      plane((n*(D/2 + 2) + 15) & ~15), planes(means ? (split ? 1 : 2) : 0) {}

  __host__ __device__ constexpr int page() const { return 64*stride + 4*planes*plane; }
  __device__ int codes(int h) const { return min(h, heads)*key_bytes + max(0,h-heads)*(D/2); }
  __device__ int zp(int h) const { return zeros + min(h, heads)*key_zps + max(0,h-heads); }
  __device__ int header(int block, int h) const {
    return 64*stride + (block*planes + h/heads - (2-planes))*plane;
  }
  template<int bits>
  __device__ void write(uint8_t* row, int h, const float (&v)[4]) const {
    cuteafd::draft_kv::store_int_fields<D,bits>(row + codes(h),
      reinterpret_cast<__half*>(row + scales) + 2*h, row + zp(h), v);
    int lane = threadIdx.x % 32;
    if (!h && used + lane < stride) row[used + lane] = 0;
  }
};

static_assert(IntRow(2,false,true).page() == 64*288 + 8*144);
static_assert(IntRow(1,false,true).page() == 64*144 + 8*80);
static_assert(IntRow(2,true,true).page() == 64*416 + 4*144);
static_assert(IntRow(1,true,true).page() == 64*208 + 4*80);

// RHT-128 strided32 layout. The warp owns i + 32*j. Use the same
// butterfly order for forward and inverse, applying signs on opposite sides.
template<bool inverse>
__device__ void transform(float (&x)[4], const uint32_t* signs) {
  int i = threadIdx.x;
  float factor[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    factor[j] = __uint_as_float(0x3db504f3u | (((signs[j] >> i) & 1u) << 31));
    if constexpr (!inverse) x[j] = __fmul_rn(x[j], factor[j]);
  }
#pragma unroll
  for (int bit = 1; bit <= 2; bit *= 2) {
#pragma unroll
    for (int j = 0; j < 4; ++j) if (!(j & bit)) {
      float a = x[j], b = x[j+bit];
      x[j] = __fadd_rn(a,b);
      x[j+bit] = __fsub_rn(a,b);
    }
  }
#pragma unroll
  for (int bit = 1; bit < 32; bit *= 2) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float other = __shfl_xor_sync(0xffffffff, x[j], bit);
      x[j] = (i & bit) ? __fsub_rn(other,x[j]) : __fadd_rn(x[j],other);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
    x[j] = float(B(inverse ? __fmul_rn(x[j],factor[j]) : x[j]));
}

__device__ float rotate_head(float value, const uint32_t* signs) {
  __shared__ float head[D];
  int i = threadIdx.x;
  head[i] = value;
  __syncthreads();
  if (i < 32) {
    float x[4] = {head[i], head[i+32], head[i+64], head[i+96]};
    transform<false>(x, signs);
    for (int j = 0; j < 4; ++j) head[i+32*j] = x[j];
  }
  __syncthreads();
  float result = head[i];
  __syncthreads();
  return result;
}

template<int F>
__device__ void write_row(Batch b, Row row, void* pool, size_t at, int h, float value) {
  int i = threadIdx.x;
  IntRow layout(b.kv_heads, mixed<F>, bms<F>);
  auto page = static_cast<uint8_t*>(pool) + (at/64)*layout.page();
  auto dst = page + (at%64)*layout.stride;
  if constexpr (bms<F>) {
    // Opening a reused pool page must discard all its old means.
    if (at%64 == 0 && h == 0)
      for (int j = i; j < 4*layout.planes*layout.plane; j += D)
        page[64*layout.stride + j] = 0;
    int staged_head = h - (mixed<F> ? b.kv_heads : 0);
    if (staged_head >= 0)
      b.staged[row.slot*b.slot_elements + ((at%64)*layout.planes*b.kv_heads + staged_head)*D+i] = B(value);
  }
  __shared__ float values[D];
  values[i] = value;
  __syncthreads();
  if (i < 32) {
    const float lane[4] = {values[i], values[i+32], values[i+64], values[i+96]};
    if (mixed<F> && h < b.kv_heads) layout.write<8>(dst, h, lane);
    else layout.write<4>(dst, h, lane);
  }
  __syncthreads();
}

template<int F>
__device__ float read_row(Batch b, const void* pool, size_t at, int h, int i) {
  IntRow layout(b.kv_heads, mixed<F>, bms<F>);
  auto page = static_cast<const uint8_t*>(pool) + (at/64)*layout.page();
  auto src = page + (at%64)*layout.stride;
  int group = i / 64;
  float scale = float(reinterpret_cast<const __half*>(src + layout.scales)[2*h + group]);
  auto codes = src + layout.codes(h);
  auto zp = src + layout.zp(h);
  if (mixed<F> && h < b.kv_heads) return float(B((int(codes[i]) - zp[group])*scale));
  int code = (codes[i/2] >> (4*(i%2))) & 15;
  int zero = (*zp >> (4*group)) & 15;
  float mean = 0;
  if constexpr (bms<F>) {
    auto plane = page + layout.header((at%64)/16, h);
    int head = h % b.kv_heads;
    int nibble = (plane[head*64+i/2] >> (4*(i%2))) & 15;
    mean = float((nibble ^ 8) - 8) * float(reinterpret_cast<const __half*>(plane + b.kv_heads*64)[head]);
  }
  return float(B(__fmaf_rn(float(code-zero), scale, mean)));
}

// One CTA per head and 16-token block. Mixed pages retain the K1 keys.
// The pairwise mean and decoded header subtraction follow sealkv_i4.
template<bool split>
__global__ void seal_page(int heads, const B* src, uint8_t* page) {
  IntRow layout(heads, split, true);
  int h = blockIdx.x + (split ? heads : 0), block = blockIdx.y;
  int i = threadIdx.x, lane = i%32;
  __shared__ float x[16][D], mu[D], maxima[4];
  float tree[16];
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    x[t][i] = cuteafd::draft_kv::int_sanitize(float(src[((16*block+t)*layout.planes*heads+blockIdx.x)*D+i]));
    tree[t] = __fmul_rn(x[t][i], 0.0625f);
  }
#pragma unroll
  for (int step = 1; step < 16; step *= 2)
    for (int t = 0; t < 16; t += 2*step)
      tree[t] = __fadd_rn(tree[t], tree[t+step]);
  float mean = cuteafd::draft_kv::int_sanitize(tree[0]);
  float m = maximum(fabsf(mean));
  if (!lane) maxima[i/32] = m;
  __syncthreads();
  m = maximum(lane < 4 ? maxima[lane] : 0.f);
  __half s = m == 0 ? __float2half_rn(0.f) :
    __float2half_ru(fminf(fmaxf(__fdiv_rn(m,7.f),0x1p-24f),65504.f));
  int q = m == 0 ? 0 : __float2int_rn(fminf(7.f, fmaxf(-7.f,__fdiv_rn(mean,float(s)))));
  mu[i] = q * float(s);
  auto header = page + layout.header(block,h);
  int odd = __shfl_xor_sync(0xffffffff,q,1);
  if (!(i%2)) header[(h%heads)*64+i/2] = (q&15) | ((odd&15)<<4);
  if (i == 0) reinterpret_cast<__half*>(header + 64*heads)[h%heads] = s;
  if (h%heads == 0 && 66*heads+i < layout.plane) header[66*heads+i] = 0;
  __syncthreads();
  for (int t = i/32; t < 16; t += 4) {
    float residual[4];
    for (int j = 0; j < 4; ++j)
      residual[j] = __fsub_rn(x[t][lane+32*j], mu[lane+32*j]);
    layout.write<4>(page + (16*block+t)*layout.stride, h, residual);
  }
}
