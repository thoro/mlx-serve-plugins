// t_h is either the group's copy or the compact stage's output.
// Keep all 160 products of a lane in the same order, including across strips.
const int E = gw_shape[0];
const int e0 = (int(role) - MIX - 1) * GE + int(sg);
if (int(sg) < GE) {
  float acc = 0.0f;
  #pragma clang loop unroll_count(8)
  for (int p = int(lane) * 2; p < DD; p += 64) {
    const bfloat2 a = *(const threadgroup bfloat2*)(t_h + p);
    const bfloat2 b = *(const device bfloat2*)(gw + e0 * DD + p);
    acc += float(a.x) * float(b.x);
    acc += float(a.y) * float(b.y);
  }
  const float v0 = metal::simd_sum(acc);
  if (lane == 0) metal::atomic_store_explicit((device metal::atomic_float*)logits + e0, v0, metal::memory_order_relaxed);
}
