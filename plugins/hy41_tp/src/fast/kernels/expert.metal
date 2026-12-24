// expert: one of the two products of the routed experts, over a plan (expert_plan.metal). A simdgroup's item is a pass, up to 16 slots
// of one expert, and 32 of the expert's outputs: its weights are read once for all of the pass.
// GATED: x [R, K] is the rows' latent input, `w` [E, 2 N, K] an expert's gate rows and then its up rows, and slot (r, j) of
// `out` [S, N] holds silu(min(gate, l)) * clamp(up, -l, l). Else: x [S, K] holds a row a slot, `w` is [E, N, K].
// Weights are packed at BITS (4, 5, 6, 8) in groups of 64 with a scale and a bias: sum_k x_k (s c_k + b) = s (x . c) + b sum_k x_k. Codes of 4
// and 8 bits go into the matrix unit from the buffer, 5 and 6 are widened to bytes on the way.
// PULL: a simdgroup takes its next item from the plan's counter, so the cores finish together. Else the grid holds one an item.
constexpr int GS = 64, KG = K / GS, BLOCKS = N / 32, TILES = GATED ? 2 : 1;
constexpr bool WIDEN = BITS != 4 && BITS != 8;
constexpr int WPG = GS * BITS / 32;
const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
const uint S = ids_shape[0] * TOPK, V = plan[0];
threadgroup bfloat rows_all[2 * 16 * GS];
threadgroup uint wide_all[WIDEN ? 2 * 32 * (GS / 4) : 1];
threadgroup bfloat* rows = rows_all + sg * (16 * GS);
threadgroup uint* wide = wide_all + (WIDEN ? sg * 32 * (GS / 4) : 0);
constexpr auto desc = matmul2d_descriptor(16, 32, GS, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(rows, dextents<int32_t, 2>(GS, 16));

// MLX takes the plan for an input. Each of the two products has a word of its own, zero before it and after it.
device atomic_uint* next = (device atomic_uint*)(plan + 3 + 2 * S - uint(GATED));
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + sg;
for (;; item += sgs) {
  if (PULL) item = simd_broadcast_first(lane == 0 ? atomic_fetch_add_explicit(next, 1u, memory_order_relaxed) : 0u);
  if (item >= V * BLOCKS) {
    // Every simdgroup draws once in vain: the last of them leaves the counter at zero for the plan's next use.
    if (PULL && lane == 0 && item + 1 == V * BLOCKS + sgs) atomic_store_explicit(next, 0u, memory_order_relaxed);
    break;
  }
  const uint v = item / BLOCKS, n0 = (item % BLOCKS) * 32;
  const uint s0 = plan[1 + v], held = plan[2 + v] - s0;
  const device uint* slots = plan + 2 + S + s0;
  size_t w0[TILES];
  for (int t = 0; t < TILES; ++t) w0[t] = size_t(ids[slots[0]]) * (TILES * N) + t * N + n0;

  // This lane's half of a staged row.
  const uint m = lane >> 1, half_at = (lane & 1) * (GS / 2);
  const bool live = m < held;
  const uint slot = slots[live ? m : 0];
  const device bfloat* xrow = x + size_t(GATED ? slot / TOPK : slot) * K + half_at;
  float C[TILES][16];
  for (int t = 0; t < TILES; ++t) for (int e = 0; e < 16; ++e) C[t][e] = 0.0f;
  for (int k = 0; k < KG; ++k) {
    float sum = 0.0f;
    for (int i = 0; i < GS / 8; ++i) {
      const vec<bfloat, 4> y = live ? *(const device vec<bfloat, 4>*)(xrow + k * GS + 4 * i) : vec<bfloat, 4>(bfloat(0.0f));
      *(threadgroup vec<bfloat, 4>*)(rows + m * GS + half_at + 4 * i) = y;
      sum += (float(y[0]) + float(y[1])) + (float(y[2]) + float(y[3]));
    }
    const float other = simd_shuffle_xor(sum, ushort(1));
    sum = (lane & 1) ? other + sum : sum + other;
    const float xs[2] = {simd_shuffle(sum, ushort(2 * fm)), simd_shuffle(sum, ushort(2 * (fm + 8)))};
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < TILES; ++t) {
      float prod[16];
      if constexpr (BITS == 4) {
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> codes((device uchar*)w + w0[t] * (K / 2), dextents<int32_t, 2>(K, 32));
        auto bk = codes.slice(k * GS, 0);
        auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bk), float>();
        op.run(a, bk, P);
        for (int e = 0; e < 16; ++e) prod[e] = P[e];
      } else if constexpr (BITS == 8) {
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> codes((device uint8_t*)w + w0[t] * K, dextents<int32_t, 2>(K, 32));
        auto bk = codes.slice(k * GS, 0);
        auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bk), float>();
        op.run(a, bk, P);
        for (int e = 0; e < 16; ++e) prod[e] = P[e];
      } else {
        // Lane l widens weight row l. A group is one little-endian bit stream; a word takes 4 values.
        const device uint* packed = (const device uint*)w + (w0[t] + lane) * (KG * WPG) + k * WPG;
        uint bits[WPG + 1];
        for (int i = 0; i < WPG; ++i) bits[i] = packed[i];
        bits[WPG] = 0;
        for (int c = 0; c < GS / 4; ++c) {
          const int bit = 4 * BITS * c, i = bit >> 5, sh = bit & 31;
          uint word = bits[i] >> sh;
          if (sh + 4 * BITS > 32) word |= bits[i + 1] << (32 - sh);
          word = (word & ((1u << (2 * BITS)) - 1u)) | (((word >> (2 * BITS)) & ((1u << (2 * BITS)) - 1u)) << 16);
          wide[lane * (GS / 4) + c] = (word & ((0x10001u << BITS) - 0x10001u)) | (((word >> BITS) & ((0x10001u << BITS) - 0x10001u)) << 8);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup uint8_t, dextents<int32_t, 2>, tensor_inline> bk((threadgroup uint8_t*)wide, dextents<int32_t, 2>(GS, 32));
        auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bk), float>();
        op.run(a, bk, P);
        simdgroup_barrier(mem_flags::mem_threadgroup);  // the op has read the codes
        for (int e = 0; e < 16; ++e) prod[e] = P[e];
      }
      // Outputs e = 8 f + 4 r + j: slot fm + 8 r, weight row 16 f + fn + j.
      for (int f = 0; f < 2; ++f)
        for (int j = 0; j < 4; ++j) {
          const size_t at = (w0[t] + 16 * f + fn + j) * KG + k;
          const float sv = float(s[at]), bv = float(b[at]);
          for (int r = 0; r < 2; ++r) {
            const int e = 8 * f + 4 * r + j;
            C[t][e] = fma(sv, prod[e], fma(bv, xs[r], C[t][e]));
          }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);  // the op has read the rows
  }
  for (int r = 0; r < 2; ++r) {
    const uint h = fm + 8 * r;
    if (h >= held) continue;
    device bfloat* y = out + size_t(slots[h]) * N + n0 + fn;
    for (int f = 0; f < 2; ++f)
      for (int j = 0; j < 4; ++j) {
        const int e = 8 * f + 4 * r + j;
        float o = C[0][e];
        if constexpr (GATED) {
          const float l = lim[0], g = metal::min(o, l);
          o = g / (1.0f + metal::precise::exp(-g)) * metal::clamp(C[1][e], -l, l);
        }
        y[16 * f + j] = bfloat(o);
      }
  }
}
