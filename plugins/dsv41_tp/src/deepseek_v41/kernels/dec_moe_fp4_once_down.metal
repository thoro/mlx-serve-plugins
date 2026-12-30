// dec_moe_fp4_once_down: `dec_moe_fp4_down` for the R rows of a call at once, each routed expert read once. A threadgroup is NC adjacent output
// columns of every row: a simdgroup for each of the R * TOPK picks, then one for every two rows of the shared expert. An expert's first pick sums
// all rows that chose it, the simdgroups of the other picks have nothing to do. No plan runs before it. The same sums in the same order, so the
// same words.
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
constexpr uint S = uint(R) * uint(TOPK);
const uint d0 = threadgroup_position_in_grid.x * NC;
threadgroup float part[R * NC * (TOPK + 1)];
if (sgi >= S) {
  const uint r0 = 2 * (sgi - S);
  if (r0 + 1 < uint(R)) {
    dec_once_down_shared<2, K, NC, TOPK, T>(sw, sscales, d0, x, r0, lane, part);
  } else {
    dec_once_down_shared<1, K, NC, TOPK, T>(sw, sscales, d0, x, r0, lane, part);
  }
} else {
  const uint id = inds[sgi];
  bool first = true;
  for (uint s = 0; s < sgi; ++s) first = first && inds[s] != id;
  if (first) {
    // A row picks an expert once, so one pass takes them all; a list that repeats itself within a row takes further passes.
    for (uint s = sgi; s < S;) {
      uint sl[R];
      uint m = 0;
      for (; s < S && m < uint(R); ++s) if (inds[s] == id) sl[m++] = s;
      if (m == 0) break;
      dec_once_down_slots<R, K, NC, TOPK, T>(w, scales, size_t(id) * N + d0, x, sl, lane, m, part);
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgi < uint(R) && lane < uint(NC * HC)) {
  const uint r = sgi;
  const uint cc = lane / HC;
  const uint h = lane % HC;
  const uint d = d0 + cc;
  float s = 0.0f;
  for (int j = 0; j <= TOPK; ++j) s += part[(r * NC + cc) * (TOPK + 1) + j];
  const float y = float(T(s));
  float a = 0.0f;
  for (int j = 0; j < HC; ++j) a = metal::fma(comb[(r * HC + j) * HC + h], float(res[(r * HC + j) * N + d]), a);
  out[(r * HC + h) * N + d] = T(metal::fma(post[r * HC + h], y, a));
}
