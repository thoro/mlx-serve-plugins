// route_row: one row's router in one launch: the E logits x @ w^T in F32 from BF16 numbers, the 16 best by sigmoid + bias, their weights, and
// their ids doubled, which name the experts' gates among the gate and up rows.
// The sums are those of MLX's F32 matrix by vector product (gemv.h: 4 rows a simdgroup, a lane takes 4 inputs of each 128, the lanes are
// added in halves); BF16 numbers are the same in F32. The picks are the statements of the kit's router (router.fmt.metal, sigmoid_bias).
// A threadgroup is 4 simdgroups; the last of the E / 16 to count itself in picks.
#pragma METAL fp contract(off)
constexpr int NT = E / 16, EACH = E / 32, PICKS = 16;
const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup), tid = int(thread_index_in_threadgroup);
const int e0 = (int(threadgroup_position_in_grid.x) * 4 + sg) * 4;
float acc[4];
for (int r = 0; r < 4; ++r) acc[r] = 0.0f;
for (int k = lane * 4; k < D; k += 128) {
  const float4 v = float4(*(const device vec<bfloat, 4>*)(x + k));
  for (int r = 0; r < 4; ++r) {
    const float4 c = float4(*(const device vec<bfloat, 4>*)(w + size_t(e0 + r) * D + k));
    for (int j = 0; j < 4; ++j) acc[r] = metal::fma(c[j], v[j], acc[r]);
  }
}
for (int r = 0; r < 4; ++r) {
  float s = acc[r];
  for (int n = 0; n < 5; ++n) s = s + simd_shuffle_xor(s, ushort(16 >> n));
  if (lane == 0) atomic_store_explicit((device atomic_float*)logits + e0 + r, s, memory_order_relaxed);
}
// What another threadgroup reads goes as atomics: a plain load can hit another core's stale cache.
atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
threadgroup_barrier(mem_flags::mem_device);
threadgroup bool last[1];
if (tid == 0) last[0] = atomic_fetch_add_explicit((device atomic_uint*)counter, 1u, memory_order_relaxed) == uint(NT - 1);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!last[0]) return;
atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

threadgroup float key[E];
threadgroup float raw[E];
threadgroup uint best[PICKS];
for (int e = tid; e < E; e += 128) {
  const float l = atomic_load_explicit((device atomic_float*)logits + e, memory_order_relaxed);
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(l)));
  const float s = l < 0.0f ? y : 1.0f - y;
  key[e] = s + bias[e];
  raw[e] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
float mine[EACH];
for (int i = 0; i < EACH; ++i) mine[i] = key[lane + 32 * i];
for (int r = 0; r < PICKS; ++r) {
  float top = -INFINITY;
  uint at = 0xFFFFFFFFu;
  for (int i = 0; i < EACH; ++i) {
    if (mine[i] > top) {
      top = mine[i];
      at = uint(i);
    }
  }
  // Of equal keys the lowest expert.
  const float most = simd_max(top);
  const uint pick = metal::min(simd_min(top == most ? uint(lane) + 32u * at : 0xFFFFFFFFu), uint(E - 1));
  if (int(pick % 32u) == lane) mine[pick / 32u] = -INFINITY;
  if (lane == 0) best[r] = pick;
}
simdgroup_barrier(mem_flags::mem_threadgroup);
const uint pick = lane < PICKS ? best[lane] : 0u;
float share = lane < PICKS ? raw[pick] : 0.0f;
float total = 0.0f;
for (int j = 0; j < PICKS; ++j) total = total + simd_shuffle(share, ushort(j));
share = share / (total + 1e-20f);
share = share * scale[0];
if (lane < PICKS) {
  ids[lane] = pick;
  twice[lane] = 2u * pick;
  weights[lane] = share;
}
