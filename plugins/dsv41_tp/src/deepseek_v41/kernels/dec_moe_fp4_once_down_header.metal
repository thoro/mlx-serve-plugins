// dec_moe_fp4_once_down: what one simdgroup sums. `sl`: slots of the picks (slot s = row s / TOPK, pick s % TOPK). `part` has a sum for each row,
// column and slot of the threadgroup's NC columns: (row * NC + column) * (TOPK + 1) + pick, the shared expert last.

// The m (1..M) slots `sl` through the expert whose down row for the group's first column is `row0`.
template <int M, int K, int NC, int TOPK, typename T>
inline void dec_once_down_slots(const device uint32_t* w, const device uint8_t* sc, size_t row0, const device T* x, thread const uint* sl, uint lane, uint m, threadgroup float* part) {
  if (m == uint(M)) {
    uint xr[M];
#pragma unroll
    for (int i = 0; i < M; ++i) xr[i] = sl[i] / TOPK * (TOPK + 1) + sl[i] % TOPK;
    float acc[M][1];
    dec_twin_down_routed<M, 1, K, NC, T>(w, sc, row0, x, xr, lane, acc);
    if (lane < uint(NC)) {
#pragma unroll
      for (int i = 0; i < M; ++i) part[(sl[i] / TOPK * NC + lane) * (TOPK + 1) + sl[i] % TOPK] = acc[i][0];
    }
  } else if constexpr (M > 1) {
    dec_once_down_slots<M - 1, K, NC, TOPK, T>(w, sc, row0, x, sl, lane, m, part);
  }
}

// The shared expert over the rows r0 .. r0 + M - 1.
template <int M, int K, int NC, int TOPK, typename T>
inline void dec_once_down_shared(const device uint32_t* sw, const device uint8_t* ss, uint d0, const device T* x, uint r0, uint lane, threadgroup float* part) {
  uint xr[M];
#pragma unroll
  for (int i = 0; i < M; ++i) xr[i] = (r0 + i) * (TOPK + 1) + TOPK;
  float acc[M][1];
  dec_twin_down_shared<M, 1, K, NC, T>(sw, ss, d0, x, xr, lane, acc);
  if (lane < uint(NC)) {
#pragma unroll
    for (int i = 0; i < M; ++i) part[((r0 + i) * NC + lane) * (TOPK + 1) + TOPK] = acc[i][0];
  }
}
