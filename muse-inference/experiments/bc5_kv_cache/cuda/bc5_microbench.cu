// Phase 2 micro-benchmark: FP16 load / INT4 sw decode / BC5 sw decode / BC5 hw decode (tex2D<float2> on a BC5 CUDA array).
// NOT RUN in this repo's environment (no NVIDIA GPU/driver present); compile-checked only. See ../README.md.
// Usage: ./bc5_microbench <MiB-of-compressed-data> <contiguous|random> [reps]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while (0)

// ---- BC4 (one channel) software decode, UNORM; identical rules to experiments/bc5_kv_cache/bc5.py
__host__ __device__ inline void bc4_palette(uint32_t e0, uint32_t e1, float p[8]) {
  float a = e0 / 255.f, b = e1 / 255.f; p[0] = a; p[1] = b;
  if (e0 > e1) { for (int k = 2; k < 8; k++) p[k] = ((8 - k) * a + (k - 1) * b) / 7.f; }
  else { for (int k = 2; k < 6; k++) p[k] = ((6 - k) * a + (k - 1) * b) / 5.f; p[6] = 0.f; p[7] = 1.f; }
}
__host__ __device__ inline float bc4_texel(const uint8_t* blk, int t) {
  uint64_t bits = 0; for (int j = 0; j < 6; j++) bits |= (uint64_t)blk[2 + j] << (8 * j);
  float p[8]; bc4_palette(blk[0], blk[1], p); return p[(bits >> (3 * t)) & 7];
}
// one BC5 block = 16 bytes: R block (8 B), G block (8 B); texel t = y*4+x
// ---- kernels: each thread consumes TEXELS_PER_THREAD float2 (R,G) and accumulates; results reduced to avoid dead-code elimination
template <int MODE> __global__ void k_sum(const void* data, cudaTextureObject_t tex, const uint32_t* blk_order, int nblocks, int w_blocks, float* out) {
  // one thread per BC5 block (16 texels = 32 values). blk_order==nullptr -> contiguous, else random block ids (sparse-attention-like)
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nblocks) return;
  uint32_t b = blk_order ? blk_order[i] : i; float acc = 0.f;
  if (MODE == 0) {          // FP16: 32 values = 64 B per block-equivalent
    const uint4* p = reinterpret_cast<const uint4*>(data) + (size_t)b * 4;
    for (int j = 0; j < 4; j++) { uint4 v = __ldg(p + j); const __half2* h = reinterpret_cast<const __half2*>(&v);
      for (int q = 0; q < 4; q++) { float2 f = __half22float2(h[q]); acc += f.x + f.y; } }
  } else if (MODE == 1) {   // INT4 software decode: 32 values = 16 B of nibbles; FP16 scale per 64 values amortised -> 1 half2 per 2 blocks (same bytes as BC5 +0.25 bpv)
    uint4 v = __ldg(reinterpret_cast<const uint4*>(data) + b); const uint8_t* q = reinterpret_cast<const uint8_t*>(&v);
    float sc = 0.01f; for (int j = 0; j < 16; j++) { acc += ((int)(q[j] & 15) - 8) * sc; acc += ((int)(q[j] >> 4) - 8) * sc; }
  } else if (MODE == 2) {   // BC5 software decode: load 16 B, decode 16 R + 16 G
    uint4 v = __ldg(reinterpret_cast<const uint4*>(data) + b); const uint8_t* q = reinterpret_cast<const uint8_t*>(&v);
    for (int t = 0; t < 16; t++) acc += bc4_texel(q, t) + bc4_texel(q + 8, t);
  } else {                  // BC5 hardware decode: tex2D<float2> point sampling, 16 texels of the 4x4 block
    int bx = b % w_blocks, by = b / w_blocks;
    for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { float2 f = tex2D<float2>(tex, bx * 4 + x + 0.5f, by * 4 + y + 0.5f); acc += f.x + f.y; }
  }
  atomicAdd(out + (threadIdx.x & 31), acc * 1e-6f);
}
__global__ void k_dump_hw(cudaTextureObject_t tex, int w, int h, float2* out) {   // correctness: every texel through the texture unit
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y; if (x < w && y < h) out[y * w + x] = tex2D<float2>(tex, x + 0.5f, y + 0.5f);
}
int main(int argc, char** argv) {
  size_t mib = argc > 1 ? atol(argv[1]) : 64; bool rnd = argc > 2 && argv[2][0] == 'r'; int reps = argc > 3 ? atoi(argv[3]) : 20;
  size_t nblocks = mib * 1024 * 1024 / 16; int w_blocks = 1024; nblocks = (nblocks / w_blocks) * w_blocks; int h_blocks = nblocks / w_blocks;
  int W = w_blocks * 4, H = h_blocks * 4;
  std::vector<uint8_t> host(nblocks * 16); srand(1); for (auto& c : host) c = rand() & 255;   // random bytes are valid BC5 blocks
  // --- BC5 CUDA array (UNORM) + resource view
  cudaChannelFormatDesc cd = cudaCreateChannelDesc(0, 0, 0, 0, cudaChannelFormatKindUnsignedBlockCompressed5);
  cudaArray_t arr; CK(cudaMallocArray(&arr, &cd, W, H));
  CK(cudaMemcpy2DToArray(arr, 0, 0, host.data(), w_blocks * 16, w_blocks * 16, h_blocks, cudaMemcpyHostToDevice));
  cudaResourceDesc rd = {}; rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
  cudaTextureDesc td = {}; td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp; td.filterMode = cudaFilterModePoint; td.readMode = cudaReadModeElementType; td.normalizedCoords = 0;
  cudaResourceViewDesc vd = {}; vd.format = cudaResViewFormatUnsignedBlockCompressed5; vd.width = W; vd.height = H; vd.depth = 0; vd.firstMipmapLevel = vd.lastMipmapLevel = 0; vd.firstLayer = vd.lastLayer = 0;
  cudaTextureObject_t tex; CK(cudaCreateTextureObject(&tex, &rd, &td, &vd));
  // --- correctness vs CPU reference (all texels)
  float2* d_dump; CK(cudaMalloc(&d_dump, (size_t)W * H * sizeof(float2)));
  k_dump_hw<<<dim3((W + 127) / 128, H), 128>>>(tex, W, H, d_dump); CK(cudaDeviceSynchronize());
  std::vector<float2> hw((size_t)W * H); CK(cudaMemcpy(hw.data(), d_dump, hw.size() * sizeof(float2), cudaMemcpyDeviceToHost));
  double maxerr = 0; for (int by = 0; by < h_blocks; by++) for (int bx = 0; bx < w_blocks; bx++) { const uint8_t* blk = &host[((size_t)by * w_blocks + bx) * 16];
    for (int t = 0; t < 16; t++) { int x = bx * 4 + (t & 3), y = by * 4 + (t >> 2); float2 g = hw[(size_t)y * W + x];
      maxerr = fmax(maxerr, fmax(fabs(g.x - bc4_texel(blk, t)), fabs(g.y - bc4_texel(blk + 8, t)))); } }
  printf("correctness: texture unit vs CPU reference, %zu texels, max abs err %.3g (hardware may round differently; 1/255 = %.3g)\n", (size_t)W * H, maxerr, 1 / 255.);
  // --- data buffers
  void *d_fp16, *d_int4, *d_bc5; CK(cudaMalloc(&d_fp16, nblocks * 64)); CK(cudaMalloc(&d_int4, nblocks * 16)); CK(cudaMalloc(&d_bc5, nblocks * 16));
  CK(cudaMemset(d_fp16, 0x3c, nblocks * 64)); CK(cudaMemcpy(d_int4, host.data(), nblocks * 16, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_bc5, host.data(), nblocks * 16, cudaMemcpyHostToDevice));
  std::vector<uint32_t> order(nblocks); for (size_t i = 0; i < nblocks; i++) order[i] = i; if (rnd) for (size_t i = nblocks - 1; i > 0; i--) std::swap(order[i], order[(size_t)(((uint64_t)rand() << 20) ^ rand()) % (i + 1)]);
  uint32_t* d_order; CK(cudaMalloc(&d_order, nblocks * 4)); CK(cudaMemcpy(d_order, order.data(), nblocks * 4, cudaMemcpyHostToDevice));
  float* d_out; CK(cudaMalloc(&d_out, 32 * 4)); cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  const char* names[4] = {"fp16_load", "int4_sw", "bc5_sw", "bc5_hw_tex"}; double bytes_per_block[4] = {64, 16, 16, 16};
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
  printf("device %s  L2 %d MiB  pattern %s  working set %zu MiB compressed (%zu MiB fp16)\n", pr.name, pr.l2CacheSize >> 20, rnd ? "random-block" : "contiguous", mib, mib * 4);
  printf("csv,mode,pattern,ws_mib_compressed,ms_median,effective_GBps_of_stored_bytes,regs,occupancy_blocks_per_sm\n");
  int BS = 256, grid = (nblocks + BS - 1) / BS;
  auto run = [&](int mode) {
    auto launch = [&]() { const uint32_t* o = rnd ? d_order : nullptr; const void* dp = mode == 0 ? d_fp16 : mode == 1 ? d_int4 : d_bc5;
      if (mode == 0) k_sum<0><<<grid, BS>>>(dp, tex, o, nblocks, w_blocks, d_out); else if (mode == 1) k_sum<1><<<grid, BS>>>(dp, tex, o, nblocks, w_blocks, d_out);
      else if (mode == 2) k_sum<2><<<grid, BS>>>(dp, tex, o, nblocks, w_blocks, d_out); else k_sum<3><<<grid, BS>>>(dp, tex, o, nblocks, w_blocks, d_out); };
    for (int i = 0; i < 3; i++) launch(); CK(cudaDeviceSynchronize());
    std::vector<float> ms; for (int r = 0; r < reps; r++) { cudaEventRecord(e0); launch(); cudaEventRecord(e1); cudaEventSynchronize(e1); float m; cudaEventElapsedTime(&m, e0, e1); ms.push_back(m); }
    std::sort(ms.begin(), ms.end()); float med = ms[ms.size() / 2];
    cudaFuncAttributes fa; int occ = 0;
    if (mode == 0) { CK(cudaFuncGetAttributes(&fa, k_sum<0>)); CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_sum<0>, BS, 0)); }
    if (mode == 1) { CK(cudaFuncGetAttributes(&fa, k_sum<1>)); CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_sum<1>, BS, 0)); }
    if (mode == 2) { CK(cudaFuncGetAttributes(&fa, k_sum<2>)); CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_sum<2>, BS, 0)); }
    if (mode == 3) { CK(cudaFuncGetAttributes(&fa, k_sum<3>)); CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_sum<3>, BS, 0)); }
    printf("csv,%s,%s,%zu,%.4f,%.1f,%d,%d\n", names[mode], rnd ? "random" : "contiguous", mib, med, nblocks * bytes_per_block[mode] / (med * 1e-3) / 1e9, fa.numRegs, occ);
  };
  for (int m = 0; m < 4; m++) run(m);
  printf("NOTE: Texture throughput and DRAM traffic need Nsight Compute (ncu), not available here; they are NOT reported.\n");
  return 0;
}
