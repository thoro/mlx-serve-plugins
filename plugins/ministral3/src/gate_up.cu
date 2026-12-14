// copied_from: mlx-serve src/kernels/linear/gemm_bf16_cuda_header.cu at cf1ab5a9.
// Gate and up use separate checkpoint arrays. Interleave them in shared memory only.
#include <cuda_bf16.h>

namespace ministral {
__device__ __forceinline__ unsigned smem_u32(const void *p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// MLX can hand us a contiguous slice with an unaligned starting address.
template <bool aligned>
__device__ __forceinline__ void stage(unsigned dst, const __nv_bfloat16 *src, bool pred, unsigned long long policy) {
  if constexpr (aligned) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2, %3;\n"
                 :: "r"(dst), "l"(src), "r"(sz), "l"(policy));
  } else {
    auto out = reinterpret_cast<unsigned short *>(__cvta_shared_to_generic(dst));
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = pred ? __bfloat16_as_ushort(src[i]) : 0;
  }
}

__device__ __forceinline__ unsigned long long policy_evict_last() {
  unsigned long long p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ unsigned long long policy_evict_first() {
  unsigned long long p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(unsigned addr, unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float *c, const unsigned *a, const unsigned *b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Byte offset of 16 B chunk c in 64 B row r. XOR spreads ldmatrix's eight rows over eight bank groups.
__device__ __forceinline__ unsigned swz(int r, int c) {
  return r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
}

template <bool aligned>
__device__ __forceinline__ void project(
    const __nv_bfloat16 *x, const __nv_bfloat16 *gate, const __nv_bfloat16 *up,
    const __nv_bfloat16 *sig, __nv_bfloat16 *y, int M, unsigned char *smem) {
  constexpr int BM = 128, BN = 256, STAGES = 4;
  constexpr int K = 4096, N = 2 * 14336;
  constexpr int WARPS_M = BM / 64, WARPS_N = BN / 64;
  constexpr int BK = 32, CH = BK / 8, KK = BK / 16;  // 16 B chunks per row, k16 steps per stage
  constexpr int NT = WARPS_M * WARPS_N * 32;
  constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
  constexpr int FM = WM / 16, FN = WN / 8;
  static_assert(FN % 2 == 0, "WN must be a multiple of 16");
  constexpr int A_BYTES = BM * BK * 2, B_BYTES = BN * BK * 2, STAGE_BYTES = A_BYTES + B_BYTES;
  constexpr int A_CH = BM * CH / NT, B_CH = BN * CH / NT;  // 16 B chunks per thread per stage
  static_assert(BM * CH % NT == 0 && BN * CH % NT == 0, "chunk split");

  // Keep up to 2048 activation rows in L2 while streaming the gate and up weights.
  constexpr int group = 16, tiles_n = N / BN;
  const int block = blockIdx.x / (group * tiles_n);
  const int within = blockIdx.x % (group * tiles_n);
  const int count = min(group, (M + BM - 1) / BM - block * group);
  const int m0 = (block * group + within % count) * BM;
  const int n0 = (within / count) * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WARPS_N, wn = warp % WARPS_N;
  const unsigned sbase = smem_u32(smem);

  const __nv_bfloat16 *a_src[A_CH];
  unsigned a_dst[A_CH];
  bool a_ok[A_CH];
#pragma unroll
  for (int i = 0; i < A_CH; i++) {
    int id = tid + i * NT, row = id / CH, ch = id % CH;
    int gr = m0 + row;
    a_ok[i] = gr < M;
    a_src[i] = x + (size_t)(a_ok[i] ? gr : 0) * K + ch * 8;
    a_dst[i] = swz(row, ch);
  }
  const __nv_bfloat16 *b_src[B_CH];
  unsigned b_dst[B_CH];
#pragma unroll
  for (int i = 0; i < B_CH; i++) {
    int id = tid + i * NT, row = id / CH, ch = id % CH;

    // Each group of 16 adjacent accumulator columns pairs eight gate and eight up rows.
    int source_row = n0 / 2 + (row / 16) * 8 + row % 8;
    b_src[i] = ((row & 8) ? up : gate) + (size_t)source_row * K + ch * 8;
    b_dst[i] = A_BYTES + swz(row, ch);
  }

  constexpr int KT = K / BK;
  const auto pol_a = policy_evict_last(), pol_b = policy_evict_first();
  auto load_stage = [&](int kt, int slot) {
    if (kt < KT) {
      unsigned s = sbase + slot * STAGE_BYTES;
      int ko = kt * BK;
#pragma unroll
      for (int i = 0; i < A_CH; i++) stage<aligned>(s + a_dst[i], a_src[i] + ko, a_ok[i], pol_a);
#pragma unroll
      for (int i = 0; i < B_CH; i++) stage<aligned>(s + b_dst[i], b_src[i] + ko, true, pol_b);
    }
    cp_commit();
  };

  // ldmatrix lane addressing (row within the fragment, chunk half).
  // A (x4): lane -> row lane%16, chunk 2kk + lane/16.
  // B (x4, two n8 frags): lane -> n (lane%8) + (lane/16)*8, chunk 2kk + (lane/8)%2.
  const int a_row = wm * WM + (lane & 15), a_hi = lane >> 4;
  const int b_row = wn * WN + (lane & 7) + ((lane >> 4) << 3), b_hi = (lane >> 3) & 1;

  float acc[FM][FN][4];
#pragma unroll
  for (int i = 0; i < FM; i++)
#pragma unroll
    for (int j = 0; j < FN; j++)
#pragma unroll
      for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;

  unsigned af[2][FM][4], bfr[2][FN][2];
  auto load_frags = [&](int buf, int slot, int kk) {
    unsigned s = sbase + slot * STAGE_BYTES;
#pragma unroll
    for (int i = 0; i < FM; i++)
      ldsm_x4(s + swz(a_row + i * 16, 2 * kk + a_hi), af[buf][i][0], af[buf][i][1], af[buf][i][2], af[buf][i][3]);
#pragma unroll
    for (int j = 0; j < FN; j += 2)
      ldsm_x4(s + A_BYTES + swz(b_row + j * 8, 2 * kk + b_hi), bfr[buf][j][0], bfr[buf][j][1], bfr[buf][j + 1][0],
              bfr[buf][j + 1][1]);
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) load_stage(s, s);
  cp_wait<STAGES - 2>();
  __syncthreads();
  load_frags(0, 0, 0);
  int rslot = 0, wslot = STAGES - 1;

  for (int kt = 0; kt < KT; kt++) {
#pragma unroll
    for (int kk = 0; kk < KK; kk++) {
      if (kk == KK - 1) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        rslot = (rslot + 1 == STAGES) ? 0 : rslot + 1;
      }
      load_frags((kk + 1) & 1, rslot, (kk + 1) % KK);
      if (kk == 0) {
        load_stage(kt + STAGES - 1, wslot);
        wslot = (wslot + 1 == STAGES) ? 0 : wslot + 1;
      }
#pragma unroll
      for (int i = 0; i < FM; i++)
#pragma unroll
        for (int j = 0; j < FN; j++) mma_bf16(acc[i][j], af[kk & 1][i], bfr[kk & 1][j]);
    }
  }
  cp_wait<0>();

  // The extra 16 B per shared row keep the fragment writes free of bank conflicts.
  // Fragment c0,c1 at (row lane/4, cols 2*(lane%4)+{0,1}); c2,c3 at row + 8.
  __syncthreads();

  constexpr int SROW = BN + 16;
  const int er = lane >> 2, ec = (lane & 3) * 2;
#pragma unroll
  for (int i = 0; i < FM; i++) {
    int lrow = wm * WM + i * 16 + er;
#pragma unroll
    for (int j = 0; j < FN; j += 2) {
      int col = (wn * WN) / 2 + (j / 2) * 8 + ec;
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const int q = 2 * pair;
        auto a = __floats2bfloat162_rn(acc[i][j][q], acc[i][j][q + 1]);
        auto b = __floats2bfloat162_rn(acc[i][j + 1][q], acc[i][j + 1][q + 1]);
        auto f = __halves2bfloat162(sig[__bfloat16_as_ushort(a.x)], sig[__bfloat16_as_ushort(a.y)]);
        *reinterpret_cast<__nv_bfloat162 *>(smem + (lrow + 8 * pair) * SROW + col * 2) =
            __hmul2(__hmul2(a, f), b);
      }
    }
  }
  __syncthreads();
  constexpr int CPR = BN / 16;
  const int col0 = n0 / 2;
#pragma unroll 4
  for (int c = tid; c < BM * CPR; c += NT) {
    int lrow = c / CPR, ch = c % CPR, grow = m0 + lrow;
    if (grow >= M) continue;
    uint4 v = *reinterpret_cast<const uint4 *>(smem + lrow * SROW + ch * 16);
    *reinterpret_cast<uint4 *>(y + (size_t)grow * (N / 2) + col0 + ch * 8) = v;
  }
}

}  // namespace ministral
