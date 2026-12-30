// hc_once: hc_close.metal's work inside hc_mix.metal's launch, behind that text. The last of a tile's NT threadgroups to count itself in on the
// tile's word closes the eight rows at once. A launch of its own finds the streams of more than about 1,000 rows no longer in the cache. Same words
// as the two launches: like hc_row_one.metal it makes the new streams a second time from `stream_in` and `y`, so it reads nothing the other
// threadgroups wrote but their sums, and `stream` must not share `stream_in`'s buffer.
constexpr int EACH = D / 4 / (SG * 32);
atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
threadgroup_barrier(mem_flags::mem_device);
threadgroup bool last;
if (tid == 0) last = atomic_fetch_add_explicit((device atomic_uint*)counter + tile, 1u, memory_order_relaxed) == uint(NT - 1);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!last) return;

atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
threadgroup float mixed[72], squares[8][SG];
if (tid < 72) {
  float t = 0.0f;
  for (int q = 0; q < NT; ++q) t += atomic_load_explicit((device atomic_float*)parts + size_t(tile * NT + q) * 72 + tid, memory_order_relaxed);
  mixed[tid] = t;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int e = 0; e < 8 && r0 + e < rows; ++e) {
  const size_t row = r0 + e;
  const threadgroup float* m = mixed + e * 9;
  const float inv = metal::precise::rsqrt(m[8] / float(K) + eps[0]);
  float p[HC];
  for (int i = 0; i < HC; ++i) p[i] = 1.0f / (1.0f + metal::precise::exp(-(m[i] * inv * scale[0] + base[i]))) + eps[1];
  const device float4* prior = (const device float4*)(stream_in + row * K);
  float4 sum[EACH];
  float sq = 0.0f;
  #pragma clang loop unroll(full)
  for (int u = 0; u < EACH; ++u) {
    const int d = u * SG * 32 + tid;
    const float4 ny = ((const device float4*)y_norm)[d] * (float4(((const device bfloat4*)(y + row * D))[d]) * yinv[e]);
    sum[u] = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < HC; ++i) sum[u] = fma(float4(p[i]), fma(float4(gates_in[row * 8 + HC + i]), ny, prior[i * (D / 4) + d]), sum[u]);
    sq += dot(sum[u], sum[u]);
  }
  sq = simd_sum(sq);
  if (lane == 0) squares[e][sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sq = 0.0f;
  for (int q = 0; q < SG; ++q) sq += squares[e][q];
  const float xinv = metal::precise::rsqrt(sq / float(D) + eps[0]);
  #pragma clang loop unroll(full)
  for (int u = 0; u < EACH; ++u) {
    const int d = u * SG * 32 + tid;
    ((device bfloat4*)(x + row * D))[d] = bfloat4(((const device float4*)x_norm)[d] * (sum[u] * xinv));
  }
  if (tid < 8) gates[row * 8 + tid] = tid < HC ? p[tid] : tid < MIX ? eps[2] / (1.0f + metal::precise::exp(-(m[tid] * inv * scale[1] + base[tid]))) + eps[1] : 0.0f;
}
