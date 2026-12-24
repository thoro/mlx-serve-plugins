// hc_tile: hc_row.metal's work for any number of rows, a threadgroup of 8 simdgroups for each 8 of them, so the mixes' weights are read
// once for the eight. The mixes are products of 8 x 8 simdgroup matrices, each simdgroup with a slice of the streams.
// copied_from: the hy4f community plugin's hc_onepass.metal, after mlx-serve's glm5_next; edits: the output norm of `y`, one stream
// form, the head by MIX alone.
constexpr int HC = 4, K = HC * D, SG = 8, KS = K / SG;
const int rows = y_shape[0], r0 = int(threadgroup_position_in_grid.x) * 8;
const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup), tid = sg * 32 + lane;
// This lane's row and first two columns of an 8 x 8 matrix.
const int qid = lane >> 2, mr = (qid & 4) | ((lane >> 1) & 3), mc = ((qid & 2) | (lane & 1)) * 2;

threadgroup float yinv[8];
{
  float ss = 0.0f;
  if (r0 + sg < rows) for (int d = lane; d < D; d += 32) {
    const float v = float(y[size_t(r0 + sg) * D + d]);
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  if (lane == 0) yinv[sg] = metal::precise::rsqrt(ss / float(D) + eps[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const bool live = r0 + mr < rows;
const size_t r = live ? r0 + mr : 0;
simdgroup_matrix<float, 8, 8> a, b, c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
float ss = 0.0f;
for (int k0 = sg * KS; k0 < (sg + 1) * KS; k0 += 8) {
  float2 v = float2(0.0f), w = float2(0.0f);
  if (live) for (int j = 0; j < 2; ++j) {
    const int k = k0 + mc + j, d = k % D;
    v[j] = fma(gates_in[r * 8 + HC + k / D], y_norm[d] * (float(y[r * D + d]) * yinv[mr]), stream_in[r * K + k]);
    stream[r * K + k] = v[j];
  }
  // The weights transposed: a column a mix.
  for (int j = 0; j < 2; ++j) if (mc + j < MIX) w[j] = fn[size_t(mc + j) * K + k0 + mr];
  ss = fma(v[0], v[0], fma(v[1], v[1], ss));
  reinterpret_cast<thread float2&>(a.thread_elements()) = v;
  reinterpret_cast<thread float2&>(b.thread_elements()) = w;
  simdgroup_multiply_accumulate(c, a, b, c);
}
// A row's squares lie in the four lanes that share its mr.
ss += simd_shuffle_xor(ss, ushort(1));
ss += simd_shuffle_xor(ss, ushort(8));
threadgroup float part[SG][8][9];
const float2 cv = reinterpret_cast<thread float2&>(c.thread_elements());
part[sg][mr][mc] = cv[0];
part[sg][mr][mc + 1] = cv[1];
if (mc == 0) part[sg][mr][8] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float mixed[8][9];
if (tid < 72) {
  float t = 0.0f;
  for (int q = 0; q < SG; ++q) t += part[q][tid / 9][tid % 9];
  mixed[tid / 9][tid % 9] = t;
}
// The streams this threadgroup wrote, too.
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

threadgroup float squares[SG];
constexpr int EACH = D / 4 / (SG * 32);
for (int t = 0; t < 8 && r0 + t < rows; ++t) {
  const size_t row = r0 + t;
  const float inv = metal::precise::rsqrt(mixed[t][8] / float(K) + eps[0]);
  float p[HC];
  for (int i = 0; i < HC; ++i) p[i] = 1.0f / (1.0f + metal::precise::exp(-(mixed[t][i] * inv * scale[0] + base[i]))) + eps[1];
  float4 sum[EACH];
  float sq = 0.0f;
  for (int u = 0; u < EACH; ++u) {
    const device float4* h = (const device float4*)(stream + row * K) + (u * SG * 32 + tid);
    sum[u] = 0.0f;
    for (int i = 0; i < HC; ++i) sum[u] = fma(float4(p[i]), h[i * (D / 4)], sum[u]);
    sq += dot(sum[u], sum[u]);
  }
  sq = simd_sum(sq);
  if (lane == 0) squares[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sq = 0.0f;
  for (int q = 0; q < SG; ++q) sq += squares[q];
  const float xinv = metal::precise::rsqrt(sq / float(D) + eps[0]);
  for (int u = 0; u < EACH; ++u) {
    const int d = 4 * (u * SG * 32 + tid);
    for (int j = 0; j < 4; ++j) x[row * D + d + j] = bfloat(x_norm[d + j] * (sum[u][j] * xinv));
  }
  if (tid < 8) gates[row * 8 + tid] = tid < HC ? p[tid] : tid < MIX ? eps[2] / (1.0f + metal::precise::exp(-(mixed[t][tid] * inv * scale[1] + base[tid]))) + eps[1] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
